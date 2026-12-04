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

"""Fused QKV RoPE for gfx1250: the I/O contract of ``rope_kernel`` (packed ``[S, B, NG, (NPG + 2) * D]`` QKV to
contiguous q / k / v, rotate-half RoPE on q and k, v copied; and the transposed backward), as one kernel launch
per direction that moves the data once, at the rate the memory delivers it.

What differs from ``rope_kernel``:

- cos / sin come from a table the host builds once per rotary table (``[S, D]`` fp32: cos of the D / 2 angles, then
  their sin; fp64 evaluation rounded once) instead of being evaluated in the kernel for every element. Megatron
  hands the same rotary table to every layer, so the table is built once per run.
- One 64-thread workgroup per packed row, or per group of rows of one position. Its threads are 8 head slots x 8
  chunks of 8 elements: a 128-bit load per thread reads the halves of 8 heads at once, a row's q / k / v slots are
  read back to back, and the loads of the next row are issued before the current row is rotated and stored, so a
  wave always has a row in flight.
- q, k and v go out in the same launch (the backward packs all three in one launch), through a compiled launcher
  that is resolved once per shape class instead of at every call.

The rotation is the same fp32 expression, rounded once to bf16:
    forward   out_lo = lo * cos - hi * sin      out_hi = hi * cos + lo * sin
    backward  d_lo   = g_lo * cos + g_hi * sin  d_hi   = g_hi * cos - g_lo * sin
"""

from __future__ import annotations

import hashlib
import pathlib
import weakref

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith, range_constexpr
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops

_raw = arith._to_raw

_D = 128  # head dim
_HALF = _D // 2
_EPL = 8  # bf16 elements per thread and half: one 128-bit buffer load / store
_NCH = _HALF // _EPL  # 8 threads cover one head's half
_NSL = 8  # head slots a workgroup moves at once
_THREADS = _NCH * _NSL
_MAX_ROWS_PER_BLOCK = 4  # rows of one position a workgroup takes (it loads that position's cos / sin once)
_MAX_ELEMENTS = 1 << 30  # byte offsets and the buffer descriptors' byte counts stay below 2**31
# Slot groups per row (_units). A wave holds two rows of loads, about 17 registers per group: 182 for the 6 groups
# of 8 KV heads x 4 q heads, 290 at 12 groups (32 heads without GQA); wider rows are left to rope_kernel.
_MAX_UNITS = 12

# FlyDSL's disk-cache key covers the launcher and what its own code names, not the helpers the kernels reach
# through nested functions or in another directory: the launcher reads this digest of the files they come from.
_SOURCE_DIGEST = hashlib.sha256(
    b"".join(path.read_bytes() for path in (pathlib.Path(__file__), pathlib.Path(buffer_ops.__file__)))
).hexdigest()


def rows_per_block(B: int) -> int:
    """Rows one workgroup takes: the largest divisor of B up to ``_MAX_ROWS_PER_BLOCK`` (they share a position)."""
    return max(r for r in range(1, _MAX_ROWS_PER_BLOCK + 1) if B % r == 0)


def unit_count(NG: int, npg: int) -> int:
    """Slot groups of a row: the q heads, the k heads and the v heads, each in groups of ``_NSL``."""
    return -(-NG * npg // _NSL) + 2 * -(-NG // _NSL)


def supports(S: int, B: int, NG: int, npg: int, q_freqs: torch.Tensor, k_freqs: torch.Tensor) -> bool:
    """Whether these kernels take the shape ``rope_kernel`` would be called with: a non-empty packed tensor below
    the offset limit, at most ``_MAX_UNITS`` slot groups per row, one row of fp32 angles per position."""
    return (
        npg >= 1
        and 0 < S * B * NG * (npg + 2) * _D < _MAX_ELEMENTS
        and unit_count(NG, npg) <= _MAX_UNITS
        and q_freqs.numel() == S * _D
        and k_freqs.numel() == S * _D
        and q_freqs.dtype == torch.float32
        and k_freqs.dtype == torch.float32
    )


# One table per device, stream and role. Same-stream ordering makes the asynchronous fill safe to reuse; another
# stream builds its own. The oldest goes past _MAX_TABLES (a process that keeps making streams).
_TABLE_CACHE = {}
_MAX_TABLES = 16


def _build_table(freqs: torch.Tensor) -> torch.Tensor:
    angles = freqs.reshape(-1, _D)[:, :_HALF].double()
    return torch.cat([angles.cos(), angles.sin()], dim=1).float()


def cos_sin_table(freqs: torch.Tensor, stream, role: str = "q") -> torch.Tensor:
    """``[S, D]`` fp32, cos of the first D / 2 angles then their sin (``freqs`` repeats each angle in both halves).
    Cached while ``freqs`` is the same, unmodified tensor, as its version counter tells (like autograd, it does
    not see a write the counter misses, e.g. through ``.data``)."""
    if freqs.is_inference():
        return _build_table(freqs)  # no version counter: a change could not be seen, so nothing is cached
    if freqs.is_cuda and torch.cuda.is_current_stream_capturing():
        # Built inside the CUDA graph, in its memory: a replay makes the table again from what freqs then holds,
        # and reads no address of a cached table that may be gone by then.
        return _build_table(freqs)
    key = (freqs.device.index, stream.cuda_stream, role)
    hit = _TABLE_CACHE.get(key)
    if hit is not None and hit[0]() is freqs and hit[1] == freqs._version:
        return hit[2]
    table = _build_table(freqs)
    _TABLE_CACHE.pop(key, None)
    while len(_TABLE_CACHE) >= _MAX_TABLES:
        del _TABLE_CACHE[next(iter(_TABLE_CACHE))]
    _TABLE_CACHE[key] = (weakref.ref(freqs), freqs._version, table)
    return table


def _f32x8(rsrc, offset):
    """8 contiguous fp32 as two 128-bit loads."""
    a = buffer_ops.buffer_load(rsrc, offset, vec_width=4, dtype=fx.Float32)
    b = buffer_ops.buffer_load(rsrc, offset + fx.Int32(4), vec_width=4, dtype=fx.Float32)
    return [fx.Float32(Vec(a)[t]) for t in range_constexpr(4)] + [
        fx.Float32(Vec(b)[t]) for t in range_constexpr(4)
    ]


def _bf16x8(rsrc, offset):
    return buffer_ops.buffer_load(rsrc, offset, vec_width=_EPL, dtype=fx.BFloat16)


def _rotated(lo, hi, cos, sin, forward: bool):
    """The two rotated halves of one lane's 8 pairs, as bf16 vectors."""
    xl = [Vec(lo)[t].to(fx.Float32) for t in range_constexpr(_EPL)]
    xh = [Vec(hi)[t].to(fx.Float32) for t in range_constexpr(_EPL)]
    out_lo, out_hi = [], []
    for t in range_constexpr(_EPL):
        if forward:
            out_lo.append((xl[t] * cos[t] - xh[t] * sin[t]).to(fx.BFloat16))
            out_hi.append((xh[t] * cos[t] + xl[t] * sin[t]).to(fx.BFloat16))
        else:
            out_lo.append((xl[t] * cos[t] + xh[t] * sin[t]).to(fx.BFloat16))
            out_hi.append((xh[t] * cos[t] - xl[t] * sin[t]).to(fx.BFloat16))
    return _raw(Vec.from_elements(out_lo, fx.BFloat16)), _raw(Vec.from_elements(out_hi, fx.BFloat16))


def _units(slot, chunk, NG: int, npg: int):
    """The slot groups a row is moved in: ``(role, packed column, split column)`` per group, columns in elements
    for this thread. A group is 8 head slots of one role (q heads, the k heads, the v heads); a thread past the
    last slot repeats it (the same bytes written twice)."""

    def clamped(first, count):
        idx = fx.Int32(first) + slot
        return idx if first + _NSL <= count else arith.select(idx < fx.Int32(count), idx, fx.Int32(count - 1))

    width = (npg + 2) * _D
    units = []
    for first in range(0, NG * npg, _NSL):
        head = clamped(first, NG * npg)
        packed = (head // fx.Int32(npg)) * fx.Int32(width) + (head % fx.Int32(npg)) * fx.Int32(_D) + chunk
        units.append(("q", packed, head * fx.Int32(_D) + chunk))
    for role, column in (("k", npg * _D), ("v", (npg + 1) * _D)):
        for first in range(0, NG, _NSL):
            group = clamped(first, NG)
            units.append(
                (role, group * fx.Int32(width) + fx.Int32(column) + chunk, group * fx.Int32(_D) + chunk)
            )
    return units


def _body(
    forward: bool, PACKED, Q_CS, K_CS, Q, K, V, rows, B: int, NG: int, npg: int, rpb: int, one_table: bool
):
    """Forward: PACKED is read and Q / K / V written; backward: the reverse, with the rotation transposed.
    ``rows`` = S * B bounds every buffer: an access past a tensor reads zeros or is dropped."""
    lane = fx.Int32(fx.thread_idx.x)
    row0 = fx.Int32(fx.block_idx.x) * fx.Int32(rpb)
    slot = lane // fx.Int32(_NCH)
    chunk = (lane % fx.Int32(_NCH)) * fx.Int32(_EPL)

    def resource(tensor, row_elements, element_bytes=2):
        return buffer_ops.create_buffer_resource(
            tensor, num_records_bytes=rows * fx.Int32(row_elements * element_bytes)
        )

    split_stride = {"q": NG * npg * _D, "k": NG * _D, "v": NG * _D}
    packed_stride = NG * (npg + 2) * _D
    packed_rsrc = resource(PACKED, packed_stride)
    split_rsrc = {
        "q": resource(Q, split_stride["q"]),
        "k": resource(K, split_stride["k"]),
        "v": resource(V, split_stride["v"]),
    }

    # this position's cos / sin for the thread's 8 pairs (all rows of the workgroup share the position)
    def table(tensor):
        rsrc = buffer_ops.create_buffer_resource(
            tensor, num_records_bytes=(rows // fx.Int32(B)) * fx.Int32(_D * 4)
        )
        offset = (row0 // fx.Int32(B)) * fx.Int32(_D) + chunk
        return _f32x8(rsrc, offset), _f32x8(rsrc, offset + fx.Int32(_HALF))

    trig = {"q": table(Q_CS)}
    trig["k"] = trig["q"] if one_table else table(K_CS)

    units = _units(slot, chunk, NG, npg)

    def offsets(j, role, packed_col, split_col):
        row = row0 + fx.Int32(j)
        packed = row * fx.Int32(packed_stride) + packed_col
        split = row * fx.Int32(split_stride[role]) + split_col
        return (
            (packed_rsrc, packed, split_rsrc[role], split)
            if forward
            else (split_rsrc[role], split, packed_rsrc, packed)
        )

    def issue(j):
        loaded = []
        for role, packed_col, split_col in units:
            src_rsrc, src, _, _ = offsets(j, role, packed_col, split_col)
            loaded.append((_bf16x8(src_rsrc, src), _bf16x8(src_rsrc, src + fx.Int32(_HALF))))
        return loaded

    def finish(j, loaded):
        for (role, packed_col, split_col), (lo, hi) in zip(units, loaded):
            _, _, dst_rsrc, dst = offsets(j, role, packed_col, split_col)
            if role != "v":
                lo, hi = _rotated(lo, hi, trig[role][0], trig[role][1], forward)
            buffer_ops.buffer_store(lo, dst_rsrc, dst)
            buffer_ops.buffer_store(hi, dst_rsrc, dst + fx.Int32(_HALF))

    pending = issue(0)
    for j in range_constexpr(rpb):
        following = issue(j + 1) if j + 1 < rpb else None
        finish(j, pending)
        pending = following


def _make_kernel(forward: bool, B: int, NG: int, npg: int, rpb: int, one_table: bool):
    if forward:

        @flyc.kernel(name="rope_qkv_fwd_gfx1250", known_block_size=[_THREADS, 1, 1])
        def rope_kernel(
            PACKED: fx.Tensor,
            Q_CS: fx.Tensor,
            K_CS: fx.Tensor,
            Q: fx.Tensor,
            K: fx.Tensor,
            V: fx.Tensor,
            rows: fx.Int32,
        ):
            _body(True, PACKED, Q_CS, K_CS, Q, K, V, rows, B, NG, npg, rpb, one_table)

    else:

        @flyc.kernel(name="rope_qkv_bwd_gfx1250", known_block_size=[_THREADS, 1, 1])
        def rope_kernel(
            PACKED: fx.Tensor,
            Q_CS: fx.Tensor,
            K_CS: fx.Tensor,
            Q: fx.Tensor,
            K: fx.Tensor,
            V: fx.Tensor,
            rows: fx.Int32,
        ):
            _body(False, PACKED, Q_CS, K_CS, Q, K, V, rows, B, NG, npg, rpb, one_table)

    return rope_kernel


@flyc.jit
def _launch_rope_gfx1250(
    PACKED,
    Q_CS,
    K_CS,
    Q,
    K,
    V,
    rows: fx.Int32,
    blocks: fx.Int32,
    forward: fx.Constexpr[int],
    B: fx.Constexpr[int],
    NG: fx.Constexpr[int],
    npg: fx.Constexpr[int],
    rpb: fx.Constexpr[int],
    one_table: fx.Constexpr[int],
    stream: fx.Stream,
):
    _ = _SOURCE_DIGEST  # FlyDSL disk-cache key
    kernel = _make_kernel(bool(forward), B, NG, npg, rpb, bool(one_table))
    kernel(PACKED, Q_CS, K_CS, Q, K, V, rows).launch(
        grid=(blocks, 1, 1), block=(_THREADS, 1, 1), stream=stream
    )


_COMPILED = {}  # (device index, the launcher's constexpr values) -> its compiled function


def _launch(forward: bool, packed, q, k, v, q_freqs, k_freqs, S: int, B: int, NG: int, npg: int):
    stream = torch.cuda.current_stream()
    q_table = cos_sin_table(q_freqs, stream, "q")
    one_table = k_freqs is q_freqs
    k_table = q_table if one_table else cos_sin_table(k_freqs, stream, "k")
    rpb = rows_per_block(B)
    variant = (int(forward), B, NG, npg, rpb, int(one_table))
    args = (packed, q_table, k_table, q, k, v, S * B, S * B // rpb, *variant, stream)
    # A plain flyc.jit call derives FlyDSL's whole cache key at every launch; the compiled function only takes the
    # new arguments. Every tensor here has a fixed dtype and rank, so the variant and the device identify it.
    key = (packed.device.index, variant)
    compiled = _COMPILED.get(key)
    if compiled is not None:
        compiled(*args)
        return
    compiled = flyc.compile(_launch_rope_gfx1250, *args)  # compiles (or loads) and issues this launch
    if compiled is not None:  # None under COMPILE_ONLY
        _COMPILED[key] = compiled


def qkv_rope_forward_gfx1250(qkv, q_freqs, k_freqs, qkv_split_arg_list):
    """``flydsl_qkv_rope_forward`` for gfx1250: (q ``[S, B, NG * NPG, D]``, k and v ``[S, B, NG, D]``)."""
    S, B, NG, _ = qkv.shape
    npg = qkv_split_arg_list[0] // _D
    q = torch.empty((S, B, NG * npg, _D), dtype=torch.bfloat16, device=qkv.device)
    k = torch.empty((S, B, NG, _D), dtype=torch.bfloat16, device=qkv.device)
    v = torch.empty((S, B, NG, _D), dtype=torch.bfloat16, device=qkv.device)
    _launch(True, qkv, q, k, v, q_freqs, k_freqs, S, B, NG, npg)
    return q, k, v


def qkv_rope_backward_gfx1250(dq, dk, dv, q_freqs, k_freqs, qkv_split_arg_list):
    """``flydsl_qkv_rope_backward`` for gfx1250: the packed ``[S, B, NG, (NPG + 2) * D]`` gradient."""
    S, B, NG = dk.shape[0], dk.shape[1], dk.shape[2]
    npg = qkv_split_arg_list[0] // _D
    dqkv = torch.empty((S, B, NG, (npg + 2) * _D), dtype=torch.bfloat16, device=dq.device)
    _launch(False, dqkv, dq, dk, dv, q_freqs, k_freqs, S, B, NG, npg)
    return dqkv
