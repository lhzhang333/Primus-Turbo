###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The operands of several micro-batches' expert wgrads as the operands of one.

A fused expert wgrad contracts each expert's rows of one micro-batch and adds the result into
``main_grad``. Over k micro-batches that reads and writes ``main_grad`` k times. The same sum
comes out of one GEMM whose expert g contracts its rows of all k micro-batches, once they sit
next to each other: this module builds those operands (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``,
``core.grad_ownership.merge_writes``).

Every operand is a run of units along one axis, each micro-batch's units grouped by expert in
expert order without gaps: rows of a BF16 ``[M, K]`` activation or gradient, or 16-column blocks
of gfx1250's MXFP8 column copies (128-column groups of their packed scales). The merged operand
keeps expert order, and within an expert the micro-batch order. Everything is computed on the
device: no length is read back, so merging never waits for the GPU. Where the units go is worked
out once for the operands that share their group lengths (an expert MLP's two wgrads) in one kernel
launch, and one launch per operand moves the units of all its micro-batches.

A dense wgrad's merged operands need no moving (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE``): the column
copies of gfx1250's MX GEMM operands are ``[rows, tokens]``, so k micro-batches' copies side by side
along the tokens are the operands of the GEMM over all of them. ``dense_mx_slot`` hands each
micro-batch its tokens of such a pair of operands before it is quantized, the quantizers write the
column copies there, and ``merged_dense_mx_wgrad`` runs one GEMM over the tokens written.
"""

from typing import Callable, List, Optional, Sequence, Tuple

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core import grad_ownership

__all__ = [
    "dense_merge_group",
    "merge_group",
    "merge_grouped_rows",
    "merge_mx_columns",
    "merge_padded_rows",
    "dense_mx_columns",
    "dense_mx_slot",
    "merged_dense_mx_wgrad",
]

# gfx1250's MX GEMMs may read one K step past an operand whose K ends in a half step (see
# ``_tail_safe`` in flydsl/gemm/gfx1250/gemm_mxfp8_kernel.py); its quantizers allocate the same.
_MX_STORAGE_SLACK = 4096

# The last plan and what it was made for: an expert MLP's wgrads are merged one after the other over
# the same group lengths. The tensors are kept so that their addresses stay theirs.
_last_plan = None


def merge_group() -> int:
    """The most micro-batches merged into one wgrad (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``; 1: no merging)."""
    return max(envs.PRIMUS_TURBO_WGRAD_ACCUM_MERGE, 1)


def dense_merge_group() -> int:
    """The most micro-batches merged into one dense MXFP8 wgrad (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE``; 1: no
    merging)."""
    return max(envs.PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE, 1)


class _Plan:
    """Where the units of k micro-batches go in the merged operand.

    ``lens`` / ``starts`` ``[k, G]``: every micro-batch's units per expert and where they start (the
    experts follow each other without gaps); ``sizes``: the units each micro-batch's operand holds.
    Unit u of expert g in micro-batch i goes to ``u + shifts[i, g]``, behind g's units of the earlier
    micro-batches, and a unit behind the micro-batch's last expert (``shifts[i, G]``) goes behind the
    merged experts. ``ends [k, G]`` tells a unit's expert: the number of ends at or before it.
    """

    def __init__(self, lens: torch.Tensor, starts: torch.Tensor, sizes: Sequence[int]):
        k, groups = lens.shape
        self.sizes = tuple(sizes)
        self.lens = lens.sum(0)
        self.offs = lens.new_zeros(groups + 1)
        self.offs[1:] = self.lens.cumsum(0)
        self.ends = starts + lens
        self.shifts = lens.new_empty(k, groups + 1)
        self.shifts[:, :groups] = self.offs[:groups] + (lens.cumsum(0) - lens) - starts
        spare = self.offs[groups]
        for i in range(k):
            self.shifts[i, groups] = spare - self.ends[i, -1]
            spare = spare + (sizes[i] - self.ends[i, -1])

    @classmethod
    def of(cls, sizes: Sequence[int], lens, offs, ends, shifts) -> "_Plan":
        """The plan with these fields."""
        plan = object.__new__(cls)
        plan.sizes, plan.lens, plan.offs, plan.ends, plan.shifts = tuple(sizes), lens, offs, ends, shifts
        return plan

    @classmethod
    def of_rows(cls, lens: torch.Tensor, sizes: Sequence[int]) -> "_Plan":
        """``_Plan(lens, lens.cumsum(1) - lens, sizes)``: on the GPU from one launch."""
        from primus_turbo.triton.grouped_gemm.grouped_gemm_wgrad_merge_kernel import (
            ROWS_PLAN_MAX_K,
            build_rows_plan,
        )

        if not (lens.is_cuda and lens.dtype == torch.int64 and lens.shape[0] <= ROWS_PLAN_MAX_K):
            return cls(lens, lens.cumsum(1) - lens, sizes)
        return cls.of(sizes, *build_rows_plan(lens.contiguous(), tuple(sizes)))

    @classmethod
    def of_mx_columns(cls, offs: Sequence[torch.Tensor], sizes: Sequence[int]) -> tuple:
        """For the micro-batches' ``group_offs [G + 1]`` in columns (128-padded experts without gaps) and their
        128-column group counts ``sizes``: ``(the plan in 128-column groups, the plan in 16-column blocks, the merged
        operands' group_lens [G] and group_offs [G + 1] in columns)``; on the GPU from one launch."""
        from primus_turbo.triton.grouped_gemm.grouped_gemm_wgrad_merge_kernel import (
            ROWS_PLAN_MAX_K,
            build_mx_plan,
        )

        if len(offs) <= ROWS_PLAN_MAX_K and all(
            o.is_cuda and o.dtype == torch.int64 and o.is_contiguous() for o in offs
        ):
            group_lens, group_offs, groups, blocks = build_mx_plan(offs, tuple(sizes))
            return (
                cls.of(sizes, *groups),
                cls.of([size * 8 for size in sizes], *blocks),
                group_lens,
                group_offs,
            )
        steps = torch.stack(list(offs)) // 128
        groups = cls(steps[:, 1:] - steps[:, :-1], steps[:, :-1], sizes)
        return groups, groups.finer(8), groups.lens * 128, groups.offs * 128

    def finer(self, by: int) -> "_Plan":
        """The plan of the same units cut into ``by`` equal pieces each."""
        return _Plan.of(
            [size * by for size in self.sizes],
            self.lens * by,
            self.offs * by,
            self.ends * by,
            self.shifts * by,
        )

    def destinations(self) -> List[torch.Tensor]:
        """The place of every unit of every micro-batch (int64 ``[sizes[i]]``)."""
        dests = []
        for i, size in enumerate(self.sizes):
            unit = torch.arange(size, device=self.ends.device)
            dests.append(unit + self.shifts[i][torch.searchsorted(self.ends[i], unit, right=True)])
        return dests


def _shared_plan(tensors: Sequence[torch.Tensor], sizes: Tuple[int, ...], build: Callable):
    """``build()``, or the last plan when it was made for these length tensors and operand sizes."""
    global _last_plan
    key = (tuple((t.data_ptr(), t.numel(), t._version) for t in tensors), sizes)
    if _last_plan is None or _last_plan[0] != key:
        _last_plan = (key, tuple(tensors), build())
    return _last_plan[2]


def _words(t: torch.Tensor, shape: Tuple[int, ...]):
    """``t`` as int64 words ``[*shape, words]``, or None where it cannot be viewed so."""
    if not t.is_cuda or not t.is_contiguous():
        return None
    try:
        return t.view(torch.uint8).view(*shape, -1).view(torch.int64)
    except RuntimeError:  # the unit is no whole number of words, or the view starts inside one
        return None


def _merge_units(
    parts: Sequence[torch.Tensor], plan: _Plan, rows: int, unit: int, slack: int = 0
) -> torch.Tensor:
    """``parts[i]`` as ``[rows, sizes[i], unit bytes]`` -> uint8 ``[rows, sum(sizes), unit]`` with every unit at
    its place of ``plan``, in a buffer with ``slack`` bytes behind it."""
    total = sum(plan.sizes)
    out = torch.empty(rows * total * unit + slack, dtype=torch.uint8, device=parts[0].device)
    merged = out[: rows * total * unit].view(rows, total, unit)
    words = [_words(part, (rows, size)) for part, size in zip(parts, plan.sizes)]
    if unit % 8 == 0 and all(w is not None for w in words):
        from primus_turbo.triton.grouped_gemm.grouped_gemm_wgrad_merge_kernel import (
            merge_units,
        )

        merge_units(merged.view(torch.int64), words, plan.ends, plan.shifts)
        return merged
    for dest, part in zip(plan.destinations(), parts):
        merged.index_copy_(1, dest, part.contiguous().view(torch.uint8).view(rows, -1, unit))
    return merged


def merge_grouped_rows(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M_i, K], grad_out [M_i, N], group_lens [G]), ...]`` (each expert's rows behind the one
    before) -> ``(a, grad_out, group_lens, group_offs)`` of all the micro-batches' rows, each expert's
    next to each other."""
    sizes = tuple(s[0].shape[0] for s in sets)

    def build():
        return _Plan.of_rows(torch.stack([s[2] for s in sets]), sizes)

    plan = _shared_plan([s[2] for s in sets], sizes, build)
    merged = []
    for which in (0, 1):
        first = sets[0][which]
        out = _merge_units([s[which] for s in sets], plan, 1, first.shape[1] * first.element_size())
        merged.append(out.view(first.dtype).view(sum(sizes), first.shape[1]))
    return merged[0], merged[1], plan.lens, plan.offs


def merge_padded_rows(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], pad: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M_i, K], grad_out [M_i, N], group_offs [G + 1], group_lens [G]), ...]`` in a padded pool layout
    (expert g's rows from ``group_offs[g]``, then fewer than ``pad`` rows outside its contraction up to
    ``group_offs[g + 1]``, and ``M_i = group_offs[G]``) -> ``(a, grad_out, group_lens, group_offs)`` of all the
    micro-batches' contracted rows, each expert's next to each other, without the padding."""
    sizes = tuple(s[0].shape[0] for s in sets)
    total = sum(sizes)

    def build():
        starts = torch.stack([s[2][:-1] for s in sets])
        counts = torch.stack([s[3] for s in sets])
        k, groups = counts.shape
        lens = counts.sum(0)
        offs = lens.new_zeros(groups + 1)
        offs[1:] = lens.cumsum(0)
        ends = starts + counts
        # the units alternate between an expert's rows and the padding behind them (2G - 1 bounds); the padding
        # runs (the odd ones) are not moved, and would go to a scratch run of `pad` rows behind the merged ones
        bounds = torch.cat(
            [torch.stack([ends[:, :-1], starts[:, 1:]], dim=2).reshape(k, -1), ends[:, -1:]], dim=1
        )
        shifts = lens.new_empty(k, 2 * groups)
        shifts[:, 0::2] = offs[:-1] + (counts.cumsum(0) - counts) - starts
        shifts[:, 1::2] = total - ends
        return lens, offs, bounds.contiguous(), shifts.contiguous()

    lens, offs, bounds, shifts = _shared_plan([s[2] for s in sets] + [s[3] for s in sets], sizes, build)
    merged = []
    for which in (0, 1):
        first = sets[0][which]
        unit = first.shape[1] * first.element_size()
        out = torch.empty((total + pad) * unit, dtype=torch.uint8, device=first.device)
        target = out.view(1, total + pad, unit)
        words = [_words(s[which], (1, size)) for s, size in zip(sets, sizes)]
        if unit % 8 == 0 and all(w is not None for w in words):
            from primus_turbo.triton.grouped_gemm.grouped_gemm_wgrad_merge_kernel import (
                merge_units,
            )

            merge_units(target.view(torch.int64), words, bounds, shifts, skip_odd=True)
        else:
            for i, (s, size) in enumerate(zip(sets, sizes)):
                row = torch.arange(size, device=first.device)
                dest = row + shifts[i][torch.searchsorted(bounds[i], row, right=True)]
                target.index_copy_(1, dest, s[which].contiguous().view(torch.uint8).view(1, size, unit))
        merged.append(out.view(first.dtype).view(total + pad, first.shape[1])[:total])
    return merged[0], merged[1], lens, offs


def merge_mx_columns(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M, T_i], a_scale, b [N, T_i], b_scale, group_offs [G + 1]), ...]`` in gfx1250's MX GEMM layout
    (16x16 blocks of codes, scales packed ``[rows / 32, T_i / 128, 32, 4]``, each expert's columns padded to
    128) -> ``(a, a_scale, b, b_scale, group_lens, group_offs)`` over all the micro-batches' columns, each
    expert's 128-padded runs next to each other."""
    sizes = tuple(s[0].shape[1] // 128 for s in sets)

    def build():
        return _Plan.of_mx_columns([s[4] for s in sets], sizes)

    # the scales' plan, in 128-column groups, and the codes', in blocks of 16 columns
    groups, blocks, group_lens, group_offs = _shared_plan([s[4] for s in sets], sizes, build)
    merged = []
    for which in range(4):
        first = sets[0][which]
        parts = [s[which] for s in sets]
        if which in (1, 3):  # packed scales: 128 bytes per (32 rows, 128 columns)
            out = _merge_units(parts, groups, first.shape[0], 128)
            merged.append(out.view(first.shape[0], -1, 32, 4).view(first.dtype))
        else:  # codes: 256 bytes per 16 x 16 block
            assert first.shape[0] % 16 == 0, "MX codes come in whole 16-row blocks"
            out = _merge_units(parts, blocks, first.shape[0] // 16, 256, _MX_STORAGE_SLACK)
            merged.append(out.view(first.shape[0], -1).view(first.dtype))
    return merged[0], merged[1], merged[2], merged[3], group_lens, group_offs


# ---- dense MXFP8 wgrads (gfx1250): the micro-batches' column copies side by side


class _DenseColumns:
    """The operands of one merged dense MXFP8 wgrad into a ``main_grad [N, K]``: ``x [K, T]`` (X^T) and
    ``g [N, T]`` (dY^T) with their packed scales, in gfx1250's MX GEMM layout, T the tokens of the micro-batches it
    takes. ``used``: the tokens handed out, ``left``: those whose wgrad has not run. ``g`` is allocated by the first
    backward, and both are dropped once every token's wgrad ran."""

    __slots__ = ("rows", "tokens", "used", "left", "serial", "device", "x", "x_scale", "g", "g_scale")

    def __init__(self, n: int, k: int, tokens: int, device, serial: int):
        from primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel import column_buffers

        self.rows, self.tokens, self.used, self.left = (n, k), tokens, 0, tokens
        self.serial, self.device = serial, device
        self.x, self.x_scale = column_buffers(k, tokens, device)
        self.g = self.g_scale = None


class DenseSlot:
    """One micro-batch's tokens ``[t0, t1)`` of a merged dense wgrad's operands."""

    __slots__ = ("columns", "t0", "t1")

    def __init__(self, columns: _DenseColumns, t0: int, t1: int):
        self.columns, self.t0, self.t1 = columns, t0, t1

    def x_at(self) -> tuple:
        """Where the activation's column copy goes: the quantizer's ``cols_at``."""
        return self.columns.x, self.columns.x_scale, self.t0

    def g_at(self) -> tuple:
        """Where the output gradient's column copy goes: the quantizer's ``cols_at``."""
        c = self.columns
        if c.x is None:
            raise RuntimeError(
                "gemm_fp8: the merged wgrad of this micro-batch already ran and released its operands "
                "(PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE): a forward takes one backward"
            )
        if c.g is None:
            from primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel import column_buffers

            c.g, c.g_scale = column_buffers(c.rows[0], c.tokens, c.device)
        return c.g, c.g_scale, self.t0


# Per ``main_grad`` slice: the operands its forwards of the current step are filling, and how many of the step's
# micro-batches got their tokens ([the step, the count]).
_dense_open: dict = {}
_dense_seen: dict = {}


def dense_mx_slot(main_grad: torch.Tensor, n: int, k: int, tokens: int) -> Optional[DenseSlot]:
    """Room for one micro-batch's column copies (``tokens`` of them, a multiple of 128) in the operands of a merged
    wgrad into ``main_grad [n, k]``, or None: its wgrad runs on its own (no merging in this step, one micro-batch
    left, or operands the 16x16 layout does not take side by side).

    Called by the forward that quantizes the activation; its backward quantizes the output gradient into the same
    tokens and hands the slot to ``grad_ownership.merge_writes``. The operands are laid out for the micro-batches a
    merged write takes (``grad_ownership.merge_capacity``) of this one's token count; a micro-batch of more tokens
    than are left opens the next ones."""
    merge = dense_merge_group()
    if merge <= 1 or tokens <= 0 or tokens % 128 or n % 16 or k % 16:
        return None
    key = (main_grad.data_ptr(), main_grad.numel(), main_grad.dtype)
    serial = grad_ownership.step_serial()
    seen = _dense_seen.get(key)
    if seen is None or seen[0] != serial:
        seen = _dense_seen[key] = [serial, 0]
    columns = _dense_open.get(key)
    stale = (
        columns is None
        or columns.serial != serial
        or columns.x is None
        or columns.rows != (n, k)
        or columns.used + tokens > columns.tokens
    )
    if stale:
        capacity = grad_ownership.merge_capacity(merge, seen[1])
        if capacity <= 1:
            _dense_open.pop(key, None)
            seen[1] += 1
            return None
        columns = _dense_open[key] = _DenseColumns(n, k, capacity * tokens, main_grad.device, serial)
    seen[1] += 1
    slot = DenseSlot(columns, columns.used, columns.used + tokens)
    columns.used = slot.t1
    return slot


def merged_dense_mx_wgrad(main_grad: torch.Tensor, held: Sequence[tuple], gemm: Callable) -> None:
    """The wgrad of the held micro-batches (``(slot,)`` each, their column copies written) into ``main_grad``: one
    GEMM per run of adjacent tokens, which is one for the slots of a merged write. ``gemm(g, g_scale, x, x_scale,
    cols, tokens)`` contracts the operands' columns ``cols`` and adds the result into ``main_grad``, with the kernel
    config of a micro-batch of ``tokens``."""
    slots = sorted((h[0] for h in held), key=lambda s: (id(s.columns), s.t0))
    i = 0
    while i < len(slots):
        first = last = slots[i]
        i += 1
        while i < len(slots) and slots[i].columns is first.columns and slots[i].t0 == last.t1:
            last = slots[i]
            i += 1
        c = first.columns
        gemm(c.g, c.g_scale, c.x, c.x_scale, (first.t0, last.t1), first.t1 - first.t0)
        c.left -= last.t1 - first.t0
        if c.left <= 0:  # every micro-batch's wgrad ran: the operands go back to the allocator now
            c.x = c.x_scale = c.g = c.g_scale = None


def dense_mx_columns(
    codes: torch.Tensor, scale: torch.Tensor, t0: int, t1: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The columns ``[t0, t1)`` (multiples of 128) of an operand in gfx1250's MX GEMM layout (codes ``[rows, T]`` in
    16x16 blocks, rows a multiple of 16, packed scales) as an operand of their own: a copy."""
    from primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel import column_buffers

    rows, groups = codes.shape[0], scale.shape[0]
    q, s = column_buffers(rows, t1 - t0, codes.device)
    blocks = codes.view(torch.uint8).view(rows // 16, -1, 256)[:, t0 // 16 : t1 // 16]
    q.view(torch.uint8).view(rows // 16, -1, 256).copy_(blocks)
    steps = scale.view(torch.uint8).view(groups, -1, 128)[:, t0 // 128 : t1 // 128]
    s.view(torch.uint8).view(groups, -1, 128).copy_(steps)
    return q, s
