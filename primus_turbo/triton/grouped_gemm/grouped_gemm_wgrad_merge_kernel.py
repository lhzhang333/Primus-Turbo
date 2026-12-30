###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Copy several micro-batches' units to their places in a merged wgrad operand (``pytorch/ops/wgrad_merge.py``),
and build the plans of those places, each in one launch."""

import torch
import triton
import triton.language as tl

__all__ = ["merge_units", "build_rows_plan", "build_mx_plan", "ROWS_PLAN_MAX_K"]

# The micro-batches one launch takes (the sources of a copy, the rows of a plan).
ROWS_PLAN_MAX_K = 8

# Units and words per program: 16 KiB of each operand, whether the units are 256-byte MX blocks or 8 / 16 KiB
# BF16 rows.
_UNITS = 64
_WORDS = 32

_SIZES = ["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"]


@triton.jit(do_not_specialize=["nb", "Bd", "W", "G"] + _SIZES)
def _merge_units_kernel(
    dst,  # [A, Bd, W] int64 words
    s0,  # the sources [A, b_i, W]: the first K are read
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    ends,  # [K, G] int64: where each expert's units end in source i
    shifts,  # [K, G + 1] int64: unit b of expert g of source i goes to b + shifts[i, g]; [i, G]: behind the last expert
    b0,  # the units of each source
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    nb,  # programs per a: the most units of a source / BU, rounded up
    Bd,
    W,
    G,
    K: tl.constexpr,
    BU: tl.constexpr,
    BW: tl.constexpr,
    GP: tl.constexpr,
    SKIP_ODD: tl.constexpr,
):
    pid = tl.program_id(0)
    a = (pid // nb).to(tl.int64)
    b = (pid % nb) * BU + tl.arange(0, BU)
    g = tl.arange(0, GP)
    for i in tl.static_range(K):
        if i == 0:
            src = s0
            B = b0
        elif i == 1:
            src = s1
            B = b1
        elif i == 2:
            src = s2
            B = b2
        elif i == 3:
            src = s3
            B = b3
        elif i == 4:
            src = s4
            B = b4
        elif i == 5:
            src = s5
            B = b5
        elif i == 6:
            src = s6
            B = b6
        else:
            src = s7
            B = b7
        mb = b < B
        end = tl.where(g < G, tl.load(ends + i * G + g, mask=g < G, other=0), B)
        # the experts whose units end at or before b: b's expert, G for a unit behind the last one
        expert = tl.sum((end[None, :] <= b[:, None]).to(tl.int32), axis=1)
        if SKIP_ODD:
            # the odd runs are padding that no merged unit reads: neither read nor written
            mb = mb & (expert % 2 == 0)
        d = b + tl.load(shifts + i * (G + 1) + expert, mask=mb, other=0)
        src_row = src + (a * B + b[:, None].to(tl.int64)) * W
        dst_row = dst + (a * Bd + d[:, None]) * W
        if SKIP_ODD:
            # the padded layout's longer search (2G - 1 bounds) is done once per BU units, which then move whole,
            # BW words at a time (the unpadded merge keeps one program per BU units x BW words, faster there)
            for w0 in tl.range(0, W, BW):
                w = w0 + tl.arange(0, BW)
                mask = mb[:, None] & (w < W)[None, :]
                tl.store(dst_row + w[None, :], tl.load(src_row + w[None, :], mask=mask), mask=mask)
        else:
            w = tl.program_id(1) * BW + tl.arange(0, BW)
            mask = mb[:, None] & (w < W)[None, :]
            tl.store(dst_row + w[None, :], tl.load(src_row + w[None, :], mask=mask), mask=mask)


def merge_units(
    dst: torch.Tensor, srcs, ends: torch.Tensor, shifts: torch.Tensor, skip_odd: bool = False
) -> None:
    """``dst[a, b + shifts[i, e], :] = srcs[i][a, b, :]`` for every source i, e = the number of ``ends[i]`` at or
    before b; with ``skip_odd`` only for even e (the odd runs are left where they are, unread). One launch per
    ``ROWS_PLAN_MAX_K`` sources.

    ``dst [A, Bd, W]`` / ``srcs[i] [A, B_i, W]``: contiguous int64 views; ``ends [k, G]`` / ``shifts [k, G + 1]``:
    contiguous int64, on the device.
    """
    A, _, W = dst.shape
    G = ends.shape[1]
    BW = min(_WORDS, triton.next_power_of_2(W))
    for i0 in range(0, len(srcs), ROWS_PLAN_MAX_K):
        part = list(srcs[i0 : i0 + ROWS_PLAN_MAX_K])
        k = len(part)
        sizes = [src.shape[1] for src in part]
        nb = triton.cdiv(max(sizes), _UNITS)
        if A == 0 or nb == 0 or W == 0:
            continue
        pad = ROWS_PLAN_MAX_K - k
        _merge_units_kernel[(A * nb, 1 if skip_odd else triton.cdiv(W, BW))](
            dst,
            *part,
            *([part[0]] * pad),
            ends[i0 : i0 + k],
            shifts[i0 : i0 + k],
            *sizes,
            *([0] * pad),
            nb,
            dst.shape[1],
            W,
            G,
            K=k,
            BU=_UNITS,
            BW=BW,
            GP=triton.next_power_of_2(G),
            SKIP_ODD=skip_odd,
        )


@triton.jit(do_not_specialize=["G", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"])
def _rows_plan_kernel(
    lens,  # [K, G] int64: every micro-batch's units per expert, the experts without gaps
    out_lens,  # [G]
    out_offs,  # [G + 1]
    out_ends,  # [K, G]
    out_shifts,  # [K, G + 1]
    G,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    K: tl.constexpr,
    KP: tl.constexpr,
    GP: tl.constexpr,
):
    i = tl.arange(0, KP)
    g = tl.arange(0, GP)
    mi = i < K
    m = mi[:, None] & (g < G)[None, :]
    ln = tl.load(lens + i[:, None] * G + g[None, :], mask=m, other=0)
    tot = tl.sum(ln, axis=0)
    offs = tl.cumsum(tot, axis=0)
    starts = tl.cumsum(ln, axis=1) - ln
    ends = starts + ln
    shifts = (offs - tot)[None, :] + (tl.cumsum(ln, axis=0) - ln) - starts
    # units behind a micro-batch's last expert go behind the merged experts, in micro-batch order
    used = tl.sum(ln, axis=1)
    size = tl.where(
        i == 0,
        s0,
        tl.where(
            i == 1,
            s1,
            tl.where(
                i == 2,
                s2,
                tl.where(i == 3, s3, tl.where(i == 4, s4, tl.where(i == 5, s5, tl.where(i == 6, s6, s7)))),
            ),
        ),
    ).to(tl.int64)
    spare_d = tl.where(mi, size - used, 0)
    spare = tl.sum(tot, axis=0) + tl.cumsum(spare_d, axis=0) - spare_d
    gm = g < G
    tl.store(out_lens + g, tot, mask=gm)
    tl.store(out_offs + 1 + g, offs, mask=gm)
    tl.store(out_offs + g, tl.zeros_like(offs), mask=g == 0)
    tl.store(out_ends + i[:, None] * G + g[None, :], ends, mask=m)
    tl.store(out_shifts + i[:, None] * (G + 1) + g[None, :], shifts, mask=m)
    tl.store(out_shifts + i * (G + 1) + G, spare - used, mask=mi)


def build_rows_plan(lens: torch.Tensor, sizes):
    """``(lens.sum(0), its exclusive prefix sum [G + 1], ends [K, G], shifts [K, G + 1])`` of ``wgrad_merge._Plan``
    for ``lens [K, G]`` (contiguous int64 on the device, starts = the exclusive prefix sums of its rows) and the
    micro-batches' unit counts ``sizes`` (K ints, K <= ROWS_PLAN_MAX_K)."""
    k, groups = lens.shape
    assert 1 <= k <= ROWS_PLAN_MAX_K and len(sizes) == k
    out_lens = lens.new_empty(groups)
    out_offs = lens.new_empty(groups + 1)
    ends = lens.new_empty(k, groups)
    shifts = lens.new_empty(k, groups + 1)
    s = list(sizes) + [0] * (ROWS_PLAN_MAX_K - k)
    _rows_plan_kernel[(1,)](
        lens,
        out_lens,
        out_offs,
        ends,
        shifts,
        groups,
        *s,
        K=k,
        KP=triton.next_power_of_2(k),
        GP=triton.next_power_of_2(groups),
    )
    return out_lens, out_offs, ends, shifts


_OFFS = ["o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7"]


@triton.jit(do_not_specialize=["G"] + _SIZES)
def _mx_plan_kernel(
    out,  # int64: lens [G] and offs [G + 1] in columns, then in 128-column groups and again in 16-column blocks:
    # lens [G], offs [G + 1], ends [K, G], shifts [K, G + 1]
    o0,  # every micro-batch's group_offs [G + 1] (columns, multiples of 128): the first K are read
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    b0,  # every micro-batch's 128-column groups
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    G,
    K: tl.constexpr,
    GP: tl.constexpr,
):
    g = tl.arange(0, GP)
    gm = g < G
    tot = tl.zeros([GP], dtype=tl.int64)
    for i in tl.static_range(K):
        if i == 0:
            o = o0
        elif i == 1:
            o = o1
        elif i == 2:
            o = o2
        elif i == 3:
            o = o3
        elif i == 4:
            o = o4
        elif i == 5:
            o = o5
        elif i == 6:
            o = o6
        else:
            o = o7
        tot += tl.load(o + 1 + g, mask=gm, other=0) // 128 - tl.load(o + g, mask=gm, other=0) // 128
    offs = tl.cumsum(tot, axis=0)
    zero = tl.zeros_like(offs)
    tl.store(out + g, tot * 128, mask=gm)
    tl.store(out + G + g, zero, mask=g == 0)
    tl.store(out + G + 1 + g, offs * 128, mask=gm)
    groups = out + 2 * G + 1
    blocks = groups + (K + 1) * (2 * G + 1)
    tl.store(groups + g, tot, mask=gm)
    tl.store(groups + G + g, zero, mask=g == 0)
    tl.store(groups + G + 1 + g, offs, mask=gm)
    tl.store(blocks + g, tot * 8, mask=gm)
    tl.store(blocks + G + g, zero, mask=g == 0)
    tl.store(blocks + G + 1 + g, offs * 8, mask=gm)
    ends1 = groups + 2 * G + 1
    shifts1 = ends1 + K * G
    ends8 = blocks + 2 * G + 1
    shifts8 = ends8 + K * G
    # a micro-batch's groups behind its last expert go behind the merged experts, in micro-batch order
    spare = tl.sum(tot, axis=0)
    before = zero
    for i in tl.static_range(K):
        if i == 0:
            o = o0
            size = b0
        elif i == 1:
            o = o1
            size = b1
        elif i == 2:
            o = o2
            size = b2
        elif i == 3:
            o = o3
            size = b3
        elif i == 4:
            o = o4
            size = b4
        elif i == 5:
            o = o5
            size = b5
        elif i == 6:
            o = o6
            size = b6
        else:
            o = o7
            size = b7
        start = tl.load(o + g, mask=gm, other=0) // 128
        end = tl.load(o + 1 + g, mask=gm, other=0) // 128
        shift = (offs - tot) + before - start
        before += end - start
        used = tl.load(o + G) // 128
        tail = tl.where(g == 0, spare - used, 0)
        spare += size - used
        tl.store(ends1 + i * G + g, end, mask=gm)
        tl.store(shifts1 + i * (G + 1) + g, shift, mask=gm)
        tl.store(shifts1 + i * (G + 1) + G + g, tail, mask=g == 0)
        tl.store(ends8 + i * G + g, end * 8, mask=gm)
        tl.store(shifts8 + i * (G + 1) + g, shift * 8, mask=gm)
        tl.store(shifts8 + i * (G + 1) + G + g, tail * 8, mask=g == 0)


def build_mx_plan(offs, sizes):
    """The plans of ``wgrad_merge.merge_mx_columns`` from one launch, for the micro-batches' ``group_offs``
    (``offs[i] [G + 1]``: contiguous int64 on the device, columns in multiples of 128, the experts without gaps) and
    their 128-column group counts ``sizes`` (at most ROWS_PLAN_MAX_K of them): ``(group_lens [G], group_offs [G + 1])``
    of the merged operands in columns, then ``(lens [G], offs [G + 1], ends [K, G], shifts [K, G + 1])`` of
    ``wgrad_merge._Plan`` in 128-column groups, and the same in 16-column blocks. Views of one buffer."""
    k, groups = len(offs), offs[0].numel() - 1
    assert 1 <= k <= ROWS_PLAN_MAX_K and len(sizes) == k
    pad = ROWS_PLAN_MAX_K - k
    row = 2 * groups + 1
    out = offs[0].new_empty((2 * k + 3) * row)
    _mx_plan_kernel[(1,)](
        out,
        *offs,
        *([offs[0]] * pad),
        *sizes,
        *([0] * pad),
        groups,
        K=k,
        GP=triton.next_power_of_2(groups),
    )
    plans = []
    for at in (row, row + (k + 1) * row):
        ends = at + row
        shifts = ends + k * groups
        plans.append(
            (
                out[at : at + groups],
                out[at + groups : ends],
                out[ends:shifts].view(k, groups),
                out[shifts : shifts + k * (groups + 1)].view(k, groups + 1),
            )
        )
    return out[:groups], out[groups:row], plans[0], plans[1]
