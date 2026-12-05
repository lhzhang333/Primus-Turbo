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

"""Host side of the gfx1250 head-dim-128 flash-attention backward on generated tile schedules: shape rules, launch
plan, entry point. The plan of the MLA backward (gfx1250_mla.bwd) with GQA:

k_delta_bshd (the MLA package's: the row constants NL / ND), then per chunk of kv heads k_dkdv (bwd_dkdv_kernel: dK
and dV over 192-row kv blocks, the G = Hq / Hkv q heads of a kv head one after the other on the same accumulators, and
every bf16 dS^T tile also into a scratch) and k_dqds (bwd_dq_kernel: dQ = dS K from that scratch), so S and dP are
computed once and nothing is added with atomics: every output element is written once, the gradients are bitwise
reproducible.

The whole dS^T scratch is about batch * heads_q * seqlen_q * seqlen_kv bytes under the causal mask when the two
sequence lengths are equal (8.0 GiB at b4 s8192 hq32; ds_scratch_bytes is the exact size). The backward runs all
heads on one scratch when that is within PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB; over the budget it runs the kv heads in
chunks, alternating between the current stream and a side stream with a scratch each (ds_chunkings). The least it
runs on is one kv head's scratch, also when that is over the budget; the caller may narrow the plans (``plans`` of
flash_attn_bwd: interface.py leaves out the chunks too small to fill the device). Without the memory for the
smallest plan the backward raises ScratchUnavailable, and interface.flash_attn_bwd gives the call to the kernels
that store no dS (as it does when this backward's other buffers find no memory).

A plan that found no memory is remembered as a total (_NO_ROOM: the bytes this process held then, plus the scratch).
A plan whose total would come within its margin of that again is not tried: a failed allocation makes torch give its
cached blocks back to the device, which a training step should not pay at every layer. The record is dropped when
the process holds as much as the record itself (what failed then fits now), and once it has kept RETRY_AFTER plans
or whole calls from being tried: what made it (memory of another process, a pool in pieces) may have passed.
"""

import contextlib
import inspect
import math
from typing import List, Optional, Tuple

import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.logger import logger
from primus_turbo.flydsl.attention.gfx1250_mla import bwd_delta_kernel as _delta
from primus_turbo.flydsl.attention.gfx1250_mla.bwd import _head_group
from primus_turbo.flydsl.attention.gfx1250_mla.common import num_cus

from ..flash_attn_utils import _run_compiled
from . import bwd_dkdv_items as _items
from . import bwd_dkdv_kernel as _dkdv
from . import bwd_dq_kernel as _dq

D = _dkdv.D_QK  # head dim of q, k and v
RETRY_AFTER = 1024  # plans and whole calls a record keeps from being tried before it is dropped
_NO_ROOM = {}  # device -> the smallest (bytes this process held + dS scratch) that found no memory there
_REFUSED = {}  # device -> the plans and whole calls its record has kept from being tried
_SIDE_STREAMS = {}  # (device index, caller stream) -> the side stream of its chunked backwards
_PARAMS = {}  # launcher -> its parameter names


class ScratchUnavailable(torch.cuda.OutOfMemoryError):
    """No memory for the dS scratch and item tables of the smallest plan (one kv head's, unless the caller gave the
    plans): the least this backward runs the call on. Only k_delta_bshd was launched: it wrote buffers of this
    backward's own, nothing the caller sees."""


def shape_unsupported_reason(
    batch: int, seqlen_q: int, seqlen_kv: int, heads_q: int, heads_kv: int
) -> Optional[str]:
    """Why this backward cannot run these sizes, or None."""
    if batch <= 0 or heads_q <= 0 or heads_kv <= 0 or heads_q % heads_kv:
        return f"batch and heads must be positive, heads_q a multiple of heads_kv, got {batch} / {heads_q} / {heads_kv}"
    if batch * heads_q >= 1 << 16:  # a dimension of k_delta_bshd's launch grid
        return f"batch * heads_q must be under 65536, got {batch} * {heads_q}"
    if seqlen_q <= 0 or seqlen_q % 64 or seqlen_kv <= 0 or seqlen_kv % 64:
        return f"seqlen_q and seqlen_kv must be positive multiples of 64, got {seqlen_q} / {seqlen_kv}"
    if seqlen_q > seqlen_kv:
        return f"causal needs seqlen_q <= seqlen_kv, got {seqlen_q} > {seqlen_kv}"
    # 32-bit byte offsets of q / dq (k_dqds, k_dkdv's Q and dO tiles) and of k / dk
    if batch * max(heads_q * seqlen_q, heads_kv * seqlen_kv) * D * 2 >= 1 << 31:
        return (
            "q and k must be under 2 GiB each (the kernels' 32-bit byte offsets), got batch * seqlen * heads = "
            f"{batch} * {seqlen_q} * {heads_q} / {batch} * {seqlen_kv} * {heads_kv} rows of {D * 2} bytes"
        )
    # k_dkdv leaves the dK / dV stores of the last kv block's rows past seqlen_kv to the buffer range check: their
    # 32-bit offsets must not wrap back into range
    padded_kv = _items.nblk_kv(seqlen_kv) * _items.ROWS_B
    if batch * heads_kv * padded_kv * D * 2 >= 1 << 32:
        return f"k padded to k_dkdv's {_items.ROWS_B}-row kv blocks must be under 4 GiB, got {batch} * {padded_kv} * {heads_kv} rows"
    return None


def kv_blocks(seqlen_kv: int) -> int:
    """k_dkdv's kv blocks of one (batch, kv head): its items."""
    return _items.nblk_kv(seqlen_kv)


def ds_scratch_bytes(batch: int, seqlen_q: int, seqlen_kv: int, heads_q: int) -> int:
    """Bytes of the whole dS^T scratch (chunked, the backward holds two chunks of it)."""
    return batch * heads_q * _items.ds_blocks_per_head(seqlen_q, seqlen_kv) * _items.DSL_BLK_B


def ds_chunkings(
    batch: int, seqlen_q: int, seqlen_kv: int, heads_q: int, heads_kv: int, budget: int
) -> List[Tuple[int, int, int]]:
    """[(kv heads per chunk, streams, scratch bytes)] the backward tries in order (gfx1250_mla.bwd.ds_chunkings with
    kv heads, each with its heads_q / heads_kv q heads, as the unit)."""
    per_head = ds_scratch_bytes(batch, seqlen_q, seqlen_kv, heads_q // heads_kv)
    opts, hc = [(heads_kv, 1, per_head * heads_kv)], heads_kv
    while hc > 1:
        hc = -(-hc // 2)
        opts.append((hc, 2, per_head * hc * 2))
    opts.append((1, 1, per_head))
    tries = []
    for opt in opts:
        if opt[2] <= budget and (not tries or opt[2] < tries[-1][2]):
            tries.append(opt)
    return tries or opts[-1:]


def _in_use(device) -> int:
    """Bytes of ``device`` the tensors of this process hold."""
    return torch.cuda.memory_allocated(device) if device.type == "cuda" else 0


def _margin(nbytes: int) -> int:
    """How far below a total that found no memory a scratch of ``nbytes`` must stay to be tried: an eighth of it.
    The plan below one that failed has four fifths of its scratch or less (ds_chunkings: 5 kv heads on one scratch,
    then 2 + 2 on two), so it stays in reach, with a tenth of the failed scratch to spare for what the process
    holds more by then (the item tables the call before left in their cache)."""
    return nbytes >> 3


def _no_room(device, in_use: int, nbytes: int) -> bool:
    """A scratch of ``nbytes`` on top of ``in_use`` bytes held comes within _margin of a total that found no memory
    on ``device``."""
    return in_use + nbytes + _margin(nbytes) > _NO_ROOM.get(device, math.inf)


def _record(device, total: int) -> None:
    """``total`` bytes (held by this process, plus a scratch) found no memory on ``device``."""
    if total < _NO_ROOM.get(device, math.inf):
        _NO_ROOM[device] = total


def _forget(device) -> None:
    _NO_ROOM.pop(device, None)
    _REFUSED.pop(device, None)


def _refuse(device) -> bool:
    """Counts one more plan (or whole call) the record of ``device`` keeps from being tried. False, and the record
    dropped, once it has kept RETRY_AFTER of them: this one is tried."""
    refused = _REFUSED.get(device, 0)
    if refused >= RETRY_AFTER:
        _forget(device)
        return False
    _REFUSED[device] = refused + 1
    return True


def _own_bytes(batch: int, seqlen_q: int, seqlen_kv: int, heads_q: int, heads_kv: int) -> int:
    """Bytes of the backward's buffers but the scratch and the item tables (a few MiB)."""
    out_bytes = batch * (seqlen_q * heads_q + 2 * seqlen_kv * heads_kv) * D * 2  # dq, dk, dv
    return out_bytes + 2 * batch * heads_q * seqlen_q * 4  # NL, ND


def scratch_unavailable(
    device,
    batch: int,
    seqlen_q: int,
    seqlen_kv: int,
    heads_q: int,
    heads_kv: int,
    nbytes: Optional[int] = None,
) -> bool:
    """With what this process holds on ``device`` now, the backward's buffers and a dS scratch of ``nbytes`` (the
    smallest the call would run on; one kv head's when None) come to a total that found no memory there before: the
    backward would fail again, after a launch of k_delta_bshd for nothing and a failed allocation. False, and the
    record dropped, when the process holds as much as the record itself, or once the record has kept RETRY_AFTER
    plans or calls from being tried: this call then tries again."""
    record = _NO_ROOM.get(device)
    if record is None:
        return False
    in_use = _in_use(device)
    if in_use >= record:
        _forget(device)
        return False
    if nbytes is None:
        nbytes = ds_scratch_bytes(batch, seqlen_q, seqlen_kv, heads_q // heads_kv)
    if not _no_room(device, in_use + _own_bytes(batch, seqlen_q, seqlen_kv, heads_q, heads_kv), nbytes):
        return False
    return _refuse(device)


def no_memory(
    device,
    batch: int,
    seqlen_q: int,
    seqlen_kv: int,
    heads_q: int,
    heads_kv: int,
    nbytes: Optional[int] = None,
) -> None:
    """The backward of these sizes, on a smallest scratch of ``nbytes`` (one kv head's when None), raised
    torch.OutOfMemoryError on ``device``: recorded as the total scratch_unavailable compares, so that the next such
    call is refused while this process holds as much. For the caller that caught the error, once it has left the
    handler: until then the exception holds the backward's frames, and they its buffers."""
    if nbytes is None:
        nbytes = ds_scratch_bytes(batch, seqlen_q, seqlen_kv, heads_q // heads_kv)
    _record(device, _in_use(device) + _own_bytes(batch, seqlen_q, seqlen_kv, heads_q, heads_kv) + nbytes)


def _alloc_scratch(nbytes: int, device) -> torch.Tensor:
    return torch.empty((nbytes // 2,), device=device, dtype=torch.bfloat16)


def _side_stream(device, stream):
    key = (device.index, stream.cuda_stream)
    side = _SIDE_STREAMS.get(key)
    if side is None:
        side = _SIDE_STREAMS[key] = torch.cuda.Stream(device=device)
    return side


def _positional(launcher, **kwargs):
    """``launcher``'s arguments in its parameter order (FlyDSL's compiled call takes them positionally)."""
    names = _PARAMS.get(launcher)
    if names is None:
        names = _PARAMS[launcher] = tuple(inspect.signature(launcher.func).parameters)
    if len(kwargs) != len(names):
        raise TypeError(f"{launcher.func.__name__} takes {names}, got {tuple(kwargs)}")
    return tuple(kwargs[n] for n in names)


def _launch(launcher, args):
    _run_compiled(launcher, *args)


def _delta_launch(dout, q, k, v, out, lse, softmax_scale, stream):
    """The k_delta_bshd launch and the buffers of the whole backward but the scratch: (NL, ND, dq, dk, dv)."""
    b, sq, hq, _ = q.shape
    nl = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)  # -LOG2E * lse
    nd = torch.empty_like(nl)  # -scale * rowsum(dO * O)
    bufs = (nl, nd, q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape))
    launch = _positional(
        _delta.launch_delta,
        DO=dout,
        O=out,
        LSE=lse,
        NL=nl,
        ND=nd,
        scale=float(softmax_scale),
        S=sq,
        H=hq,
        n_rows=b * sq * hq,
        nsblk=-(-sq // _delta.ROWS_DELTA),
        nbh=b * hq,
        stream=stream,
    )
    return (_delta.launch_delta, launch), bufs


def _chunk_launches(dout, q, k, v, softmax_scale, stream, bufs, plans=None):
    """The dS scratch, the item tables (the backward's last allocations) and the k_dkdv / k_dqds launches of each
    chunk of kv heads, in issue order, on the first of ``plans`` (ds_chunkings' within the budget when None) that
    finds its memory; a plan the record of the device speaks against is passed over (_no_room; one in RETRY_AFTER
    is tried all the same), but for the last. ScratchUnavailable when not even the last one's scratch and tables
    can be allocated."""
    nl, nd, dq, dk, dv = bufs
    b, sq, hq, _ = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    g = hq // hkv
    ncu = num_cus(q.device)
    budget = envs.PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB << 20
    tries = ds_chunkings(b, sq, skv, hq, hkv, budget) if plans is None else plans
    in_use = _in_use(q.device) if q.device in _NO_ROOM else 0  # with this backward's buffers
    for i, (hc, streams, nbytes) in enumerate(tries):
        last = i == len(tries) - 1
        if not last and _no_room(q.device, in_use, nbytes) and _refuse(q.device):
            continue
        ds = None
        try:
            # the scratch first: a plan without the memory for it leaves no table on the device
            ds = _alloc_scratch(nbytes, q.device)
            tables = [
                _items.item_table(b, sq, skv, hq, hkv, h0, min(hc, hkv - h0), ncu, q.device)
                for h0 in range(0, hkv, hc)
            ]
            break
        except torch.cuda.OutOfMemoryError as e:
            ds = None  # a scratch whose tables found no memory: freed before the next plan asks for its own
            in_use = _in_use(q.device)
            _record(q.device, in_use + nbytes)
            if last:
                raise ScratchUnavailable(
                    f"attention backward: no memory on {q.device} for a dS scratch of {nbytes} bytes ({hc} kv heads "
                    f"per chunk, {streams} in flight) and its item tables at batch {b}, seqlen {sq} / {skv}, heads "
                    f"{hq} / {hkv}: the least the backward on tile schedules runs this call on. {e}"
                ) from e
            logger.warning(
                f"attention backward: no memory on {q.device} for a {nbytes}-byte dS scratch and its item tables; "
                "smaller head chunks are tried",
                once=True,
            )
    if 0 < budget < nbytes:
        logger.warning(
            f"attention backward: one kv head's dS scratch, {nbytes} bytes, is over the {budget}-byte budget "
            "(PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB); the kv heads run one at a time, each on that much scratch",
            once=True,
        )
    scale = float(softmax_scale)
    q_off, nhead, ntile = _dq.dq_split(sq)
    ds_blocks = _items.ds_blocks_per_head(sq, skv)
    scratches = ds.view(streams, -1)
    side = stream if streams == 1 or q.device.type != "cuda" else _side_stream(q.device, stream)
    launches = []
    for i, h0 in enumerate(range(0, hkv, hc)):
        nh, st, ds_c = min(hc, hkv - h0), (stream, side)[i % 2], scratches[i % streams]
        nhq = nh * g  # the chunk's q heads [h0 * g, h0 * g + nhq)
        hg_q = _head_group(nhq, _dq.HEAD_GROUP)
        table, nwg, nslot = tables[i]
        dkdv = _positional(
            _dkdv.launch_dkdv,
            Q=q,
            K=k,
            V=v,
            DO=dout,
            NL=nl,
            ND=nd,
            DV_=dv,
            DK=dk,
            DS=ds_c.view(-1, _items.DSL_BLK_B // 2),
            TBL=table,
            scale=scale,
            Hq=hq,
            Hkv=hkv,
            nl_bytes=b * hq * sq * 4,
            nslot=nslot,
            nwg=nwg,
            stream=st,
        )
        dqds = _positional(
            _dq.launch_dqds,
            DS=ds_c.data_ptr(),
            K=k,
            DQ=dq,
            Sq=sq,
            Skv=skv,
            Hq=hq,
            Hkv=hkv,
            G=g,
            nkvt=skv // _dq.KV32,
            cshift=skv - sq,
            causal=1,
            q_off=q_off,
            ntile=ntile,
            HG=hg_q,
            nblk=ds_blocks,
            dq_bytes=b * sq * hq * D * 2,
            H0=h0 * g,
            HC=nhq,
            ny=ntile + nhead,
            ngz=b * nhq // hg_q,
            stream=st,
        )
        launches += [(_dkdv.launch_dkdv, dkdv), (_dq.launch_dqds, dqds)]
    return launches


@contextlib.contextmanager
def _joined(stream, side):
    """Around the launches of a backward that also runs on ``side`` (None: it does not): ``side`` starts after what
    ``stream`` has issued, and ``stream`` goes on after ``side``, also when a launch raised."""
    if side is None:
        yield
        return
    side.wait_stream(stream)
    try:
        yield
    finally:
        stream.wait_stream(side)


def flash_attn_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    plans: Optional[List[Tuple[int, int, int]]] = None,
    row_consts: Optional[list] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients (dq, dk, dv) of causal flash attention at head dim 128 on gfx1250, laid out like q, k, v.

    q / out / dout [B, Sq, Hq, 128], k / v [B, Skv, Hkv, 128] (Hq a multiple of Hkv), contiguous bf16 on one device;
    lse [B, Hq, Sq] fp32 natural log, as the forward returns it. The mask is bottom-right causal. ``plans``: the
    (kv heads per chunk, streams, scratch bytes) to try in order, a non-empty part of ds_chunkings' (all of them
    within the budget when None). ``row_consts``: a list that receives k_delta_bshd's two [B, Hq, Sq] fp32 outputs,
    NL = -LOG2E * lse and ND = -softmax_scale * rowsum(dO * O), for a caller that needs the row sums too (the
    gradient of an attention sink).
    """
    b, sq, hq, _ = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    reason = shape_unsupported_reason(b, sq, skv, hq, hkv)
    if reason is not None:
        raise ValueError(reason)
    lse = lse.contiguous().float()
    stream = torch.cuda.current_stream()
    # k_delta_bshd (the row constants every later launch reads) goes out first: the chunks' host work, the scratch
    # allocation included, then overlaps it
    delta_launch, bufs = _delta_launch(dout, q, k, v, out, lse, softmax_scale, stream)
    _launch(*delta_launch)
    launches = _chunk_launches(dout, q, k, v, softmax_scale, stream, bufs, plans)
    streams = {args[_PARAMS[launcher].index("stream")] for launcher, args in launches} - {stream}
    with _joined(stream, streams.pop() if streams else None):
        for launcher, args in launches:
            _launch(launcher, args)
    if row_consts is not None:
        row_consts.extend(bufs[:2])
    return bufs[2:]
