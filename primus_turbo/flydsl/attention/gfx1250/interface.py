###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Host entry points of the gfx1250 flash-attention forward and backward.

Both take BSHD tensors on one device: q/o/do [B, Sq, Hq, D], k/v [B, Skv, Hkv, D], bf16 and
contiguous, with Hq a multiple of Hkv (GQA). The forward returns lse as [B, Hq, Sq] fp32 in
natural log, which is exactly what the backward consumes. causal is bottom-right: query i
attends keys j <= i + (Skv - Sq). ``window_left >= 0`` (causal only) adds a sliding window:
query i attends keys [i + (Skv - Sq) - window_left, i + (Skv - Sq)], flash-attn's
``window_size=(window_left, 0)``.

Both take an optional attention sink: contiguous fp32 [Hq] logits, one per q head, that join every
query's softmax with no value row (the scores' scale: softmax_scale does not multiply them). The
forward's O and lse then include the sink, the backward's dq / dk / dv follow from that lse with no
change, and the backward also returns the sink's gradient.

The supported range is ``unsupported_reason``'s: head_dim in ``HEAD_DIMS``, Hq / Hkv in
``GQA_RATIOS``, Sq a multiple of 64 and Skv of 32, no empty dimension, q and k each at most
1 GiB (``MAX_TENSOR_BYTES``) and within the launch grid (``MAX_GRID_YZ``), Sq <= Skv when
causal, and a window only with causal. Both entry points raise ValueError outside it.

Importing this module raises ImportError unless flydsl satisfies
``flydsl_version.FLYDSL_REQUIREMENT`` (``>=0.3.4.1,<0.3.5``).
"""

import math
from typing import Optional

import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.logger import logger

from .flydsl_version import require_flydsl

require_flydsl()

from . import flash_attn_bwd_fused_kernel as _fused
from . import flash_attn_bwd_kernel as _bwd
from . import flash_attn_fwd_kernel as _fwd
from .flash_attn_utils import _run_compiled
from .sched import bwd as _sched
from .sched import fwd as _sched_fwd

HEAD_DIMS = _bwd.HEAD_DIMS
if _fwd.HEAD_DIMS != HEAD_DIMS:
    raise ImportError(f"forward head_dims {_fwd.HEAD_DIMS} != backward head_dims {HEAD_DIMS}")
# The dQ kernels consume query tiles of BLOCK_Q (k_dq_sp) / DQ_BQW (k_dqg) and launch
# sq // tile of them, so a remainder would leave a tile uncomputed and write past the end;
# k_dkdv streams query pairs of 32 rows. k_dkdv owns kv tiles of BLOCK_KV and the dQ
# kernels step over kv in blocks of KV_STEP.
SEQLEN_Q_MULTIPLE = max(_bwd.BLOCK_Q, _bwd.DQ_BQW)
SEQLEN_KV_MULTIPLE = max(_bwd.BLOCK_KV, _bwd.KV_STEP)
# The forward packs the G = Hq / Hkv query heads of a kv head into the rows of one tile, so
# a wave's 32 rows must hold whole head groups (G | 32) and the 16-row output tile at least
# one sequence position (G <= 16).
GQA_RATIOS = (1, 2, 4, 8, 16)
# k_dqg and k_dq_sp take no batch count, so their q/k/v/do buffer descriptors (and k_dqg's dq)
# carry a flat 1 GiB extent: past it, loads would read zeros and stores would be dropped.
# k_dq_sp's fp32 dq workspace has its true extent.
MAX_TENSOR_BYTES = 1 << 30
# The launches put B, Hkv, Sq / SEQLEN_Q_MULTIPLE and Skv / SEQLEN_KV_MULTIPLE on grid.y or grid.z,
# which are 16-bit on gfx1250: 65536 of either launches no workgroup, silently.
MAX_GRID_YZ = (1 << 16) - 1


def unsupported_reason(q_shape, k_shape, v_shape, dtype, causal, window_left=-1) -> Optional[str]:
    """Why the gfx1250 kernels cannot run a BSHD problem, or None when they can.

    Covers forward AND backward: the autograd path always needs both. ``window_left >= 0`` is
    a sliding window (flash-attn ``window_size=(window_left, 0)``), which needs ``causal``.
    """
    if dtype != torch.bfloat16:
        return f"dtype must be bfloat16, got {dtype}"
    if len(q_shape) != 4 or len(k_shape) != 4:
        return f"q and k must be 4-D [B, S, H, D], got q {tuple(q_shape)} / k {tuple(k_shape)}"
    if 0 in (*q_shape, *k_shape):
        # An empty problem would launch zero-size grids.
        return f"q {tuple(q_shape)} and k {tuple(k_shape)} must have no empty dimension"
    b, sq, hq, d = q_shape
    bk, skv, hkv, dk = k_shape
    if tuple(v_shape) != tuple(k_shape) or bk != b:
        return f"k {tuple(k_shape)} and v {tuple(v_shape)} must match, with q's batch {b}"
    if d not in HEAD_DIMS or dk != d:
        return f"head_dim must be one of {HEAD_DIMS} (q and k alike), got q {d} / k {dk}"
    if hq % hkv or hq // hkv not in GQA_RATIOS:
        return f"heads_q / heads_kv must be one of {GQA_RATIOS}, got {hq} / {hkv}"
    if sq % SEQLEN_Q_MULTIPLE:
        return f"seqlen_q must be a multiple of {SEQLEN_Q_MULTIPLE}, got {sq}"
    if skv % SEQLEN_KV_MULTIPLE:
        return f"seqlen_kv must be a multiple of {SEQLEN_KV_MULTIPLE}, got {skv}"
    nbytes = 2 * d * max(b * sq * hq, b * skv * hkv)
    if nbytes > MAX_TENSOR_BYTES:
        return f"q and k must each fit in {MAX_TENSOR_BYTES} bytes, got {nbytes}"
    if causal and sq > skv:
        # Bottom-right causal leaves the first sq - skv queries with no key at all.
        return f"causal needs seqlen_q <= seqlen_kv, got {sq} > {skv}"
    if max(b, hkv, sq // SEQLEN_Q_MULTIPLE, skv // SEQLEN_KV_MULTIPLE) > MAX_GRID_YZ:
        return (
            f"batch, heads_kv, seqlen_q / {SEQLEN_Q_MULTIPLE} and seqlen_kv / {SEQLEN_KV_MULTIPLE} must each "
            f"be under 65536 (16-bit launch grid), got {b}, {hkv}, {sq} and {skv}"
        )
    if int(window_left) >= 0 and not causal:
        return f"a sliding window (window_left {int(window_left)}) needs causal"
    return None


def _window(window_left, skv):
    """The effective left window: -1 (none) for a negative one or one that covers every key.

    Under bottom-right causal query i sees keys [i + Skv - Sq - wl, i + Skv - Sq]; the last
    query's band starts at Skv - 1 - wl, so wl >= Skv - 1 cuts nothing for any query and the
    unwindowed kernels compute exactly the same thing.
    """
    wl = int(window_left)
    return -1 if wl < 0 or wl >= skv - 1 else wl


def _check(q, k, v, causal, do=None, o=None, lse=None, window_left=-1):
    """Raise ValueError unless the kernels can take these tensors.

    The backward passes do, o and lse too. The kernels address every tensor from its base
    pointer with the shapes taken from q and k (the dQ kernels through flat 1 GiB buffer
    descriptors), so a smaller do / o / lse would be read past its end instead of failing.
    """
    bf16 = {"q": q, "k": k, "v": v} if do is None else {"do": do, "q": q, "k": k, "v": v, "o": o}
    named = bf16 if lse is None else {**bf16, "lse": lse}
    for name, t in named.items():
        if t.device != q.device:
            raise ValueError(
                f"all tensors must be on one device, got q on {q.device} and {name} on {t.device}"
            )
    for name, t in bf16.items():
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous bfloat16 tensor")
    reason = unsupported_reason(q.shape, k.shape, v.shape, q.dtype, causal, window_left)
    if reason is not None:
        raise ValueError(reason)
    for name, t in (("do", do), ("o", o)):
        if t is not None and t.shape != q.shape:
            raise ValueError(f"{name} must have q's shape {tuple(q.shape)}, got {tuple(t.shape)}")
    if lse is not None:
        b, sq, hq, _ = q.shape
        if lse.dtype != torch.float32 or tuple(lse.shape) != (b, hq, sq):
            raise ValueError(
                f"lse must be float32 of shape {(b, hq, sq)}, got {lse.dtype} {tuple(lse.shape)}"
            )


def _check_sink(sink, q):
    """Raise ValueError unless ``sink`` is None or contiguous fp32 [Hq] logits on q's device.

    The forward kernel reads ``sink[h]`` for every q head h of the problem, so a shorter one
    would be read past its end.
    """
    if sink is None:
        return
    hq = q.shape[2]
    if sink.device != q.device:
        raise ValueError(f"all tensors must be on one device, got q on {q.device} and sink on {sink.device}")
    if sink.dtype != torch.float32 or tuple(sink.shape) != (hq,) or not sink.is_contiguous():
        raise ValueError(
            f"sink must be a contiguous float32 tensor of shape {(hq,)}, got {sink.dtype} {tuple(sink.shape)}"
        )


def _dsink(sink, lse, rows, weight):
    """The gradient of the sink logits, [Hq] fp32.

    The sink takes the probability P_sink = exp(sink[h] - lse[b, h, i]) of query (b, h, i) and
    has no value row, so dL/dsink[h] = -sum_{b, i} P_sink * delta with delta = rowsum(dO * O),
    the row constant every backward here computes first. ``rows`` is that [B, Hq, Sq] fp32
    delta with ``weight`` -1, or the sched backward's ND = -scale * delta with 1 / scale.
    """
    p = torch.sub(sink.view(1, -1, 1), lse).exp_()
    return p.mul_(rows).sum((0, 2)).mul_(weight)


_NUM_CU = {}
_TOTAL_MEMORY = {}


def _num_cu(device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_CU:
        _NUM_CU[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_CU[idx]


def _total_memory(device) -> float:
    """Bytes of ``device``'s memory (no bound for one that is not a CUDA device)."""
    if device.type != "cuda":
        return math.inf
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _TOTAL_MEMORY:
        _TOTAL_MEMORY[idx] = torch.cuda.get_device_properties(idx).total_memory
    return _TOTAL_MEMORY[idx]


# The forward on generated tile schedules (sched.fwd: 256-row q blocks on persistent workgroups where the grid allows
# them, the tile math generated) takes every causal problem of head dim 128 without a sliding window inside its shape
# rules: it measured faster than the kernels below at every size and grid kind tried on MI455X (1.04x to 1.21x, 22
# shapes from b1 s128 to b4 s8192).
FWD_SCHED = True


def _sched_fwd_ok(b, sq, skv, hq, hkv, d, causal, wl):
    return (
        FWD_SCHED
        and bool(causal)
        and wl < 0
        and d == _sched_fwd.D_QK
        and _sched_fwd.shape_unsupported_reason(b, sq, skv, hq, hkv) is None
    )


def flash_attn_fwd(q, k, v, softmax_scale=None, causal=True, window_left=-1, sink=None):
    """Returns (o [B, Sq, Hq, D] bf16, lse [B, Hq, Sq] fp32 natural log).

    A causal problem of head dim 128 without a sliding window and without a sink, inside the sched forward's shape
    rules (_sched_fwd_ok: Skv a multiple of 64 too), runs on it; anything else on flash_attn_fwd_kernel's tilings,
    which fold a ``sink`` (fp32 [Hq], see the module docstring) into the softmax."""
    _check(q, k, v, causal, window_left=window_left)
    _check_sink(sink, q)
    b, sq, hq, d = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    wl = _window(window_left, skv)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)
    if sink is None and _sched_fwd_ok(b, sq, skv, hq, hkv, d, causal, wl):
        return _sched_fwd.flash_attn_fwd(q, k, v, float(softmax_scale))
    # An under-filled grid is bound by its heaviest workgroup's latency; the small-grid
    # tiling uses 64-row workgroups (BLOCK_M 64 instead of 256) to spread the work.
    grid = -(-sq * (hq // hkv) // _fwd.DEFAULT.block_m) * hkv * b
    if grid < _num_cu(q.device):
        tiling = _fwd.SMALL_GRID
    else:
        tiling = _fwd.HD64 if d == 64 else _fwd.DEFAULT
    return _fwd.flash_attn_fwd(
        q, k, v, tiling, softmax_scale=float(softmax_scale), causal=bool(causal), window_left=wl, sink=sink
    )


def _launch(name, launcher, args):
    """One backward launch, through the package's compiled-function cache (_run_compiled).

    ``name`` labels the launch for the tests that replace this function to record the
    backward's launch plan.
    """
    _run_compiled(launcher, *args)


# Split-K over k_dq_sp's kv loop is capped at 8: at 16 the per-split loop is about one
# trip, so the prologue and the fp32 partial store stop being amortised (measured 4/8/16 on
# gfx1250; 8 is the interior optimum). k_dkdv_sp's q loop is longer and splits up to 16 ways.
_NSP_Q_CAP = 8
_NSP_KV_CAP = 16
# Enough workgroups for two dispatch waves: one wave ends when its longest (most causal
# work) workgroup ends; two let the dispatcher balance the causal skew. (Two waves at head dim
# 128; at head dim 64 a CU holds 8 of these workgroups and this is one wave: higher targets
# measured 2-10% slower there.)
_TARGET_WGS = 2048


def _split(wgs, cap):
    nsp = 1
    while wgs * nsp < _TARGET_WGS and nsp < cap:
        nsp *= 2
    return nsp


# The dQ chain (k_dqg, or k_dq_sp + k_redsp_q) runs on a side stream, concurrently with the
# dK/dV chain (k_dkdv, or k_dkdv_sp + k_redsp) on the caller's stream, so the dQ workgroups
# can fill the dispatch slots the causal tail of k_dkdv leaves idle. Issuing the dQ chain
# after the dK/dV chain on one stream measured about 0.9% slower on MI455X (gfx1250) at
# b4 s8192 hq32 hkv8 causal. Both chains only read q/k/v/do/lse/delta and write disjoint
# outputs, so the results are bitwise the same either way.
_SIDE_STREAMS = {}


def _side_stream(device):
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = _SIDE_STREAMS[device] = torch.cuda.Stream(device=device)
    return stream


# The fused backward (flash_attn_bwd_fused_kernel: dQ inside the dK/dV kernel, 5 GEMMs per unit
# instead of 7) covers causal problems of head dim 128 with Sq a multiple of 64 and Skv of 128,
# without a sliding window. It adds dQ with fp32 atomics, so dQ is not bitwise reproducible;
# deterministic=True keeps the two-kernel path. Head dim 64 takes the two-kernel path as well:
# its single-wave kernels run two waves per SIMD there (flash_attn_bwd_kernel._at), which the
# fused kernel's 4-wave workgroups (one K/V image of 128 kv rows in LDS each) do not reach, and
# that outweighs the two GEMMs saved (MI455X, b1 s4096 hq128 hkv16 full causal: 0.58 ms against
# 1.05 for a fused kernel built for head dim 64, which is why there is none).
# Its split-K over the q loop aims at two dispatch waves of the 4-wave workgroups (one per CU).
_FUSED_TARGET_WGS = 512
_FUSED_NSP_CAP = 16


def _fused_ok(sq, skv, d, causal, wl):
    return (
        bool(causal)
        and wl < 0
        and d == _fused.HEAD_DIM
        and sq % _fused.SEQLEN_Q_MULTIPLE == 0
        and skv % _fused.SEQLEN_KV_MULTIPLE == 0
    )


def _flash_attn_bwd_fused(do, q, k, v, o, lse, scale, stream, sink=None):
    b, sq, hq, d = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    g = hq // hkv
    n_rows = b * sq * hq
    delta = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
    _launch("delta", _bwd.launch_delta, (do, o, delta, sq, hq, n_rows, n_rows // _bwd.ROWS_DELTA, d, stream))
    # fp32 dQ accumulator in the kernel's WMMA C-fragment order (k_dq_cvt de-swizzles it)
    dqa = torch.zeros((b, hq, sq, d), device=q.device, dtype=torch.float32)
    nblk = skv // _fused.W4_BKV
    nsp = 1
    while nblk * hkv * b * nsp < _FUSED_TARGET_WGS and nsp < _FUSED_NSP_CAP:
        nsp *= 2
    dk = torch.empty((b, skv, hkv, d), device=k.device, dtype=k.dtype)
    dv = torch.empty_like(dk)
    if nsp == 1:
        _launch(
            "dkdv_fused",
            _fused.launch_dkdv_fused,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dv,
                dk,
                dqa,
                scale,
                sq,
                skv,
                hq,
                hkv,
                sq // 16,
                skv - sq,
                1,
                nblk,
                hkv,
                b,
                g,
                stream,
            ),
        )
    else:
        dkp = torch.empty((nsp, b, skv, hkv, d), device=k.device, dtype=torch.float32)
        dvp = torch.empty_like(dkp)
        _launch(
            "dkdv_fused_sp",
            _fused.launch_dkdv_fused_sp,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dvp,
                dkp,
                dqa,
                scale,
                sq,
                skv,
                hq,
                hkv,
                sq // 16,
                skv - sq,
                1,
                nblk,
                hkv,
                b,
                nsp,
                hkv * nsp,
                g,
                stream,
            ),
        )
        n_vec = dk.numel() // _bwd.RED_VEC
        _launch(
            "redsp", _bwd.launch_redsp, (dkp, dvp, dk, dv, n_vec, nsp, -(-n_vec // _bwd.RED_THREADS), stream)
        )
    dq = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
    _launch("dq_cvt", _fused.launch_dq_cvt, (dqa, dq, sq, hq, b * hq * (sq // 32), scale, stream))
    if sink is not None:
        return dq, dk, dv, _dsink(sink, lse, delta, -1.0)
    return dq, dk, dv


# The backward on generated tile schedules (sched: k_dkdv computes S and dP once and stores dS^T into a scratch,
# k_dqds computes dQ from it; no atomics, bitwise reproducible) takes the causal problems of head dim 128 without a
# sliding window whose kv blocks fill the machine: its persistent workgroups (one per CU) run whole items, a kv block
# with all the q heads of its kv head, so a smaller problem would leave CUs idle that the kernels below fill with one
# workgroup per tile. The same holds for the chunks of kv heads a large problem runs in (sched.ds_chunkings): only
# the plans whose chunks in flight fill the machine are run (_sched_plans). A call left without a plan, or one the
# device has no memory for (the sched backward's buffers and the smallest plan's dS scratch), keeps the dispatch it
# had before these kernels: _sched_bwd. So does every ``deterministic`` call: the two families differ in rounding,
# and which one a deterministic call runs must not depend on the memory the device has left.
BWD_SCHED = True
SCHED_MIN_ITEMS_PER_CU = 1  # kv blocks in flight per CU from which the sched backward runs


def _sched_plans(b, sq, skv, hq, hkv, d, causal, wl, device):
    """The chunk plans the sched backward may run the call on, largest scratch first ((kv heads per chunk, streams,
    scratch bytes): sched.ds_chunkings' within the dS budget whose chunks in flight hold SCHED_MIN_ITEMS_PER_CU kv
    blocks per CU and whose scratch the device's memory could hold at all); empty when the call is not that
    backward's."""
    if not (BWD_SCHED and causal) or wl >= 0 or d != _sched.D:
        return []
    if _sched.shape_unsupported_reason(b, sq, skv, hq, hkv) is not None:
        return []
    items = b * _sched.kv_blocks(skv)  # kv blocks of one kv head
    fill = SCHED_MIN_ITEMS_PER_CU * _num_cu(device)
    if hkv * items < fill:
        return []
    budget = envs.PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB << 20
    plans = [p for p in _sched.ds_chunkings(b, sq, skv, hq, hkv, budget) if p[0] * p[1] * items >= fill]
    if not plans:
        logger.warning(
            f"attention backward: within the dS scratch budget of {budget} bytes (PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB) "
            f"the kernels on tile schedules would run chunks of kv heads too small to fill {device} at batch {b}, "
            f"seqlen {sq} / {skv}, heads {hq} / {hkv} (as the kernels see the call): the per-tile kernels run.",
            once=True,
        )
        return plans
    total = _total_memory(device)
    if plans[0][2] > total:  # no allocation is tried that cannot succeed
        least = plans[-1][2]
        plans = [p for p in plans if p[2] <= total]
        if not plans:
            logger.warning(
                f"attention backward: the kernels on tile schedules would hold a dS scratch of {least} bytes at "
                f"batch {b}, seqlen {sq} / {skv}, heads {hq} / {hkv} (as the kernels see the call), more than the "
                f"{total} bytes of {device}: the per-tile kernels run.",
                once=True,
            )
    return plans


def _sched_bwd(do, q, k, v, o, lse, scale, plans, sink=None):
    """The sched backward's (dq, dk, dv), with the gradient of ``sink`` behind them when there is one (from the
    backward's row constant ND = -scale * rowsum(dO * O)), on the first of ``plans`` with memory, or None when the
    device has no memory for it (the dS scratch of the last plan; its other buffers; its item tables): the caller
    then goes on with the dispatch the call had before these kernels, whose own buffers may not fit either (the
    fused backward's fp32 dQ accumulator is twice q). Every allocation of the sched backward comes before its
    launches, but for k_delta_bshd, which writes buffers of that backward's own: a call that ends here has written
    nothing the caller sees. (The sink's gradient is reduced after the launches; without the memory for its
    [B, Hq, Sq] fp32 temporary that reduction raises.) sched.scratch_unavailable keeps the later calls from failing
    the same way while this process holds as much memory (one in sched.RETRY_AFTER is tried all the same)."""
    b, sq, hq, _ = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    least = plans[-1][2]
    if not _sched.scratch_unavailable(q.device, b, sq, skv, hq, hkv, least):
        grads, rows = None, None if sink is None else []
        try:
            grads = _sched.flash_attn_bwd(do, q, k, v, o, lse, scale, plans, rows)
        except torch.cuda.OutOfMemoryError:
            pass
        if grads is not None:
            return grads if sink is None else (*grads, _dsink(sink, lse, rows[1], 1.0 / scale))
        # past the handler: inside it the exception still holds the sched backward's frames, and they its buffers
        _sched.no_memory(q.device, b, sq, skv, hq, hkv, least)
    logger.warning(
        f"attention backward: no memory on {q.device} for the kernels on tile schedules at batch {b}, seqlen {sq} / "
        f"{skv}, heads {hq} / {hkv} (as the kernels see the call): they hold a dS scratch, {least} bytes at least "
        "here. The per-tile kernels take the call, and the later ones while this process holds as much memory (one "
        f"in {_sched.RETRY_AFTER} is tried again); their gradients differ from the other kernels' in rounding, and "
        "they need memory of their own (the fused backward an fp32 dQ accumulator twice the size of q): "
        "torch.OutOfMemoryError when that is not there either.",
        once=True,
    )
    return None


def flash_attn_bwd(
    do, q, k, v, o, lse, softmax_scale=None, causal=True, deterministic=False, window_left=-1, sink=None
):
    """Returns (dq, dk, dv) in q/k/v's dtype and layout; dk/dv have Hkv heads. With a ``sink``
    (the forward's fp32 [Hq] logits; o and lse are that forward's) it returns (dq, dk, dv, dsink),
    dsink fp32 [Hq]: the kernels and their dispatch are the same with and without one (but at a
    softmax_scale of 0, or below 1e-20 in magnitude, where a sink keeps the call off the sched
    backward), since dq / dk / dv depend on the sink only through lse, and dsink is a reduction
    over lse and the row sums of dO * O that every path computes first (_dsink).

    A ``deterministic`` call, and every call that is not causal, of head dim 64 or with a
    sliding window: the GQA reduction happens inside k_dkdv (one workgroup streams every q
    head of its kv head), so every output element is written exactly once: deterministic, no
    atomics.

    The other calls (causal, head dim 128, no window): a problem large enough to fill the
    machine with kv blocks, also in the chunks of kv heads its dS scratch budget leaves
    (_sched_plans), takes the backward on generated tile schedules (sched.bwd), which writes
    every output element once as well. One that is smaller, or that the device has no memory
    for (that backward's buffers and dS scratch: _sched_bwd), takes the fused backward
    (_flash_attn_bwd_fused) when Sq is a multiple of 64 and Skv of 128: its dQ is summed with
    fp32 atomics, so dK/dV are bitwise reproducible and dQ only to rounding. The rest take
    the kernels of the first paragraph.

    Streams: the dQ chain runs on a side stream (see _SIDE_STREAMS) that first waits for the
    caller's current stream, and the current stream waits for the side stream before this
    returns, so the call is ordered like single-stream work on the caller's current stream.
    Tensor.record_stream is not needed: everything the side stream touches is an input or
    was allocated here on the current stream before the fork, and stays referenced until
    the join is enqueued, so a freed block can only be reused by work ordered after the
    join -- for an input from another stream, through the ordering the caller already needs
    to use it on its current stream. record_stream would only hold those blocks (about
    1.1 GiB per call at b4 s8192 hq32) until the side stream's work is seen complete, which
    raises peak memory while the host runs ahead.
    """
    _check(q, k, v, causal, do=do, o=o, lse=lse, window_left=window_left)
    _check_sink(sink, q)
    b, sq, hq, d = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    wl = _window(window_left, skv)
    win = int(wl >= 0)
    lse = lse.contiguous()
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)
    scale = float(softmax_scale)
    g = hq // hkv
    cz = int(bool(causal))
    stream = torch.cuda.current_stream()
    # (the sched backward keeps -scale * rowsum(dO * O) in fp32: a sink's gradient cannot be had from it at scale 0,
    # nor at a scale so small that the product, or 1 / scale, leaves fp32's range)
    sched = not deterministic and (sink is None or abs(scale) >= 1e-20)
    plans = _sched_plans(b, sq, skv, hq, hkv, d, causal, wl, q.device) if sched else []
    if plans:
        grads = _sched_bwd(do, q, k, v, o, lse, scale, plans, sink)
        if grads is not None:
            return grads
    if not deterministic and _fused_ok(sq, skv, d, causal, wl):
        return _flash_attn_bwd_fused(do, q, k, v, o, lse, scale, stream, sink)
    wl = max(wl, 0)  # read by the kernels only when win
    n_rows = b * sq * hq

    delta = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
    _launch("delta", _bwd.launch_delta, (do, o, delta, sq, hq, n_rows, n_rows // _bwd.ROWS_DELTA, d, stream))

    # Split-K over the dQ kv loop when the dQ grid ((Sq/BLOCK_Q)*Hq*B workgroups, one wave32
    # each) is too small to fill the machine twice; k_redsp_q folds the partials in a fixed
    # order. The unsplit case takes k_dqg. The dQ chain's buffers are allocated before the
    # fork, on the caller's stream.
    nsp_q = _split(sq // _bwd.BLOCK_Q * hq * b, _NSP_Q_CAP)
    dq = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
    dqp = torch.empty((nsp_q, b, sq, hq, d), device=q.device, dtype=torch.float32) if nsp_q > 1 else None

    # Fork: the side stream waits for everything already issued on the caller's stream (the
    # inputs, k_delta_bshd) but not for the dK/dV chain issued next.
    side = _side_stream(q.device)
    side.wait_stream(stream)

    # dK/dV chain, on the caller's stream. Split-K over k_dkdv's q loop when its grid
    # ((Skv/BLOCK_KV)*Hkv*B workgroups) is too small to fill the machine twice; k_redsp
    # folds the partials in a fixed order, so the result stays deterministic.
    nsp = _split(skv // _bwd.BLOCK_KV * hkv * b, _NSP_KV_CAP)
    dk = torch.empty((b, skv, hkv, d), device=k.device, dtype=k.dtype)
    dv = torch.empty_like(dk)
    if nsp == 1:
        _launch(
            "dkdv",
            _bwd.launch_dkdv,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dv,
                dk,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                sq // 16,
                skv - sq,
                cz,
                skv // _bwd.BLOCK_KV,
                hkv,
                b,
                wl,
                d,
                win,
                stream,
            ),
        )
    else:
        dkp = torch.empty((nsp, b, skv, hkv, d), device=k.device, dtype=torch.float32)
        dvp = torch.empty_like(dkp)
        _launch(
            "dkdv_sp",
            _bwd.launch_dkdv_sp,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dvp,
                dkp,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                sq // 16,
                skv - sq,
                cz,
                skv // _bwd.BLOCK_KV,
                hkv,
                b,
                nsp,
                hkv * nsp,
                wl,
                d,
                win,
                stream,
            ),
        )
        n_vec = dk.numel() // _bwd.RED_VEC
        _launch(
            "redsp",
            _bwd.launch_redsp,
            (dkp, dvp, dk, dv, n_vec, nsp, -(-n_vec // _bwd.RED_THREADS), stream),
        )

    # dQ chain, on the side stream.
    if nsp_q == 1:
        _launch(
            "dqg",
            _bwd.launch_dqg,
            (
                q,
                k,
                v,
                do,
                o,
                lse,
                delta,
                dq,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                skv // _bwd.KV_STEP,
                skv - sq,
                cz,
                sq // _bwd.DQ_BQW,
                hq,
                b,
                wl,
                d,
                win,
                side,
            ),
        )
    else:
        _launch(
            "dq_sp",
            _bwd.launch_dq_sp,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dqp,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                skv // _bwd.KV_STEP,
                skv - sq,
                cz,
                sq // _bwd.BLOCK_Q,
                hq,
                b,
                nsp_q,
                hq * nsp_q,
                wl,
                d,
                win,
                side,
            ),
        )
        n_vec = dq.numel() // _bwd.RED_VEC
        _launch(
            "redsp_q",
            _bwd.launch_redsp_q,
            (dqp, dq, n_vec, nsp_q, -(-n_vec // _bwd.RED_THREADS), side),
        )

    try:
        # The sink's gradient, on the caller's stream behind the dK/dV chain, while the dQ chain runs.
        dsink = None if sink is None else _dsink(sink, lse, delta, -1.0)
    finally:
        # Join: whatever the caller issues next on its stream is ordered after the dQ chain. Also when the
        # reduction above raises (it allocates): the dQ chain's buffers are released behind the join only.
        stream.wait_stream(side)
    if sink is not None:
        return dq, dk, dv, dsink
    return dq, dk, dv
