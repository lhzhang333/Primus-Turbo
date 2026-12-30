###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Several micro-batches' expert wgrads as one (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``): the merged operands of
``ops/wgrad_merge.py`` (on the host, and on the device where its copy kernel runs) and the holding of
``core.grad_ownership.merge_writes``; and the tokens a dense MXFP8 wgrad's micro-batches get in the operands of one
GEMM (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE``)."""

import pytest
import torch

from primus_turbo.common import envs
from primus_turbo.pytorch.ops.wgrad_merge import (
    merge_grouped_rows,
    merge_mx_columns,
    merge_padded_rows,
)
from tests.pytorch.ref.mxfp8_ref import pack_scales, preshuffle_b16, unpreshuffle_b16

pytestmark = pytest.mark.gfx1250  # on gfx1250 too: that is where the merged wgrad runs

FP8 = torch.float8_e4m3fn
# host tensors take the torch fallback, device tensors the copy kernel
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")),
]


def _expert_major(sets, which, starts, lens):
    """Expert by expert, every micro-batch's units ``[starts[i][e], +lens[i][e])`` of operand ``which``."""
    runs = [
        s[which][..., starts[i][e] : starts[i][e] + lens[i][e]]
        for e in range(len(lens[0]))
        for i, s in enumerate(sets)
    ]
    return torch.cat(runs, dim=-1)


@pytest.mark.parametrize("device", DEVICES)
def test_merge_grouped_rows(device):
    """Three micro-batches' rows (empty experts included): each expert's rows next to each other, in micro-batch
    order; a second operand pair over the same group lengths goes by the same plan. Rows of 12 bytes are no whole
    words: they take the fallback on the device too."""
    lens = ([3, 0, 5, 2], [1, 4, 0, 2], [0, 0, 6, 1])
    starts = [[sum(n[:e]) for e in range(4)] for n in lens]
    group_lens = [torch.tensor(n, device=device) for n in lens]
    for seed, widths in ((0, (8, 12)), (1, (6, 4))):
        g = torch.Generator().manual_seed(seed)
        sets = [
            tuple(torch.randn(sum(n), w, generator=g).bfloat16().to(device) for w in widths) + (group_len,)
            for n, group_len in zip(lens, group_lens)
        ]
        a, grad_out, merged_lens, merged_offs = merge_grouped_rows(sets)
        assert merged_lens.tolist() == [4, 4, 11, 5] and merged_offs.tolist() == [0, 4, 8, 19, 24]
        by_column = [(s[0].t(), s[1].t()) for s in sets]  # (the helper cuts the last axis)
        assert torch.equal(a.t(), _expert_major(by_column, 0, starts, lens))
        assert torch.equal(grad_out.t(), _expert_major(by_column, 1, starts, lens))
    group_lens[1][0] += 0  # an in-place write: the plan of these tensors is no longer trusted
    assert merge_grouped_rows(sets)[3].tolist() == [0, 4, 8, 19, 24]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("k", [1, 2, 3, 6, 8])
@pytest.mark.parametrize("groups", [4, 64, 100])
def test_rows_plan_from_one_launch_matches_the_host_plan(k, groups):
    """The device plan of ``merge_grouped_rows`` (one launch) against the host ``_Plan``: empty experts, and spare
    rows behind each micro-batch's last expert (operands allocated for the worst case)."""
    from primus_turbo.pytorch.ops.wgrad_merge import _Plan

    g = torch.Generator().manual_seed(k * 1000 + groups)
    lens = torch.randint(0, 40, (k, groups), generator=g)
    lens[:, ::7] = 0
    sizes = [int(n) + int(torch.randint(0, 30, (1,), generator=g)) for n in lens.sum(1)]
    ref = _Plan(lens, lens.cumsum(1) - lens, sizes)
    got = _Plan.of_rows(lens.cuda(), sizes)
    assert got.sizes == ref.sizes
    for name in ("lens", "offs", "ends", "shifts"):
        assert torch.equal(getattr(got, name).cpu(), getattr(ref, name)), name


@pytest.mark.parametrize("device", DEVICES)
def test_merge_padded_rows(device):
    """Two micro-batches in a padded pool layout (each expert's rows padded to 4, empty experts included, rows past
    an expert's count outside the contraction): each expert's contracted rows next to each other, in micro-batch
    order, the padding left out. Rows of 12 bytes take the fallback on the device too."""
    counts = ([3, 0, 5, 2], [1, 4, 0, 4])
    padded = [[(c + 3) // 4 * 4 for c in n] for n in counts]
    starts = [[sum(p[:e]) for e in range(4)] for p in padded]
    for seed, widths in ((0, (8, 12)), (1, (6, 4))):
        g = torch.Generator().manual_seed(seed)
        sets = [
            tuple(torch.randn(sum(p), w, generator=g).bfloat16().to(device) for w in widths)
            + (torch.tensor([*st, sum(p)], device=device), torch.tensor(n, device=device))
            for n, p, st in zip(counts, padded, starts)
        ]
        a, grad_out, merged_lens, merged_offs = merge_padded_rows(sets, 4)
        assert merged_lens.tolist() == [4, 4, 5, 6] and merged_offs.tolist() == [0, 4, 8, 13, 19]
        by_column = [(s[0].t(), s[1].t()) for s in sets]  # (the helper cuts the last axis)
        # as many rows as the micro-batches have (no length is read back); the GEMM reads the first offs[-1]
        assert a.shape[0] == grad_out.shape[0] == 28
        assert torch.equal(a[:19].t(), _expert_major(by_column, 0, starts, counts))
        assert torch.equal(grad_out[:19].t(), _expert_major(by_column, 1, starts, counts))


@pytest.mark.parametrize("device", DEVICES)
def test_merge_mx_columns(device):
    """Two micro-batches' column copies in gfx1250's MX GEMM layout (the second with spare columns past its
    experts): each expert's 128-padded runs next to each other, codes and scales, with the storage slack the GEMM
    reads into."""
    rows = (32, 64)  # a's and b's
    pads = ([128, 0, 256], [256, 128, 0])
    spare = (0, 128)
    g = torch.Generator().manual_seed(1)
    plain, sets, starts = [], [], []
    for n, extra in zip(pads, spare):
        T = sum(n) + extra
        codes = [torch.randint(0, 255, (r, T), generator=g, dtype=torch.uint8).to(device) for r in rows]
        scales = [
            torch.randint(0, 255, (r, T // 32), generator=g, dtype=torch.uint8).to(device) for r in rows
        ]
        offs = torch.tensor([0, *torch.tensor(n).cumsum(0).tolist()], device=device)
        plain.append((codes[0], scales[0], codes[1], scales[1]))
        packed = [preshuffle_b16(c.view(FP8)) for c in codes]
        sets.append((packed[0], pack_scales(scales[0]), packed[1], pack_scales(scales[1]), offs))
        starts.append(offs[:-1].tolist())
    a, a_scale, b, b_scale, merged_lens, merged_offs = merge_mx_columns(sets)
    assert merged_offs.tolist() == [0, 384, 512, 768] and merged_lens.tolist() == [384, 128, 256]
    used = int(merged_offs[-1])
    for codes, scale, which, r in ((a, a_scale, 0, rows[0]), (b, b_scale, 2, rows[1])):
        assert codes.dtype == FP8 and codes.shape == (r, used + sum(spare)) and codes.is_contiguous()
        assert codes.untyped_storage().nbytes() - codes.numel() >= 2048
        assert torch.equal(
            unpreshuffle_b16(codes).view(torch.uint8)[:, :used], _expert_major(plain, which, starts, pads)
        )
        raw = scale.permute(0, 2, 1, 3).reshape(r, -1)  # pack_scales' inverse
        blocks = [[x // 32 for x in row] for row in starts], [[x // 32 for x in row] for row in pads]
        assert torch.equal(raw[:, : used // 32], _expert_major(plain, which + 1, *blocks))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("k", [1, 2, 6, 8])
@pytest.mark.parametrize("groups", [4, 64, 100])
def test_mx_plans_from_one_launch_match_the_host_plans(k, groups):
    """The device plans of ``merge_mx_columns`` (128-column groups and 16-column blocks, one launch) against the
    host ``_Plan``s: empty experts, and spare columns behind each micro-batch's last expert."""
    from primus_turbo.pytorch.ops.wgrad_merge import _Plan

    g = torch.Generator().manual_seed(k * 1000 + groups)
    steps = torch.randint(0, 5, (k, groups), generator=g)
    steps[:, ::7] = 0
    offs = torch.zeros(k, groups + 1, dtype=torch.int64)
    offs[:, 1:] = steps.cumsum(1) * 128
    sizes = [int(n) + int(torch.randint(0, 3, (1,), generator=g)) for n in steps.sum(1)]
    ref = _Plan.of_mx_columns(list(offs), sizes)
    got = _Plan.of_mx_columns([o.cuda() for o in offs], sizes)
    for plan, want in zip(got[:2], ref[:2]):
        assert plan.sizes == want.sizes
        for name in ("lens", "offs", "ends", "shifts"):
            assert torch.equal(getattr(plan, name).cpu(), getattr(want, name)), name
    assert torch.equal(got[2].cpu(), ref[2]) and torch.equal(got[3].cpu(), ref[3])


def _dense_step(own, main_grad, tokens, drop=()):
    """One step of a dense layer, micro-batch by micro-batch (forward, then backward unless in ``drop``): the slots,
    and what ran in order: a merged GEMM as (its columns, the config's tokens, the operands' tokens), a micro-batch
    without a slot as its index."""
    from primus_turbo.pytorch.ops import wgrad_merge

    ran, slots = [], []

    def flush(grad, held):
        def gemm(g, g_scale, x, x_scale, cols, tokens):
            assert g.shape[1] == x.shape[1] == x_scale.shape[1] * 128
            ran.append((cols, tokens, x.shape[1]))

        wgrad_merge.merged_dense_mx_wgrad(grad, held, gemm)

    for i, t in enumerate(tokens):
        slot = wgrad_merge.dense_mx_slot(main_grad, *main_grad.shape, t)
        slots.append(slot)
        if slot is None:
            ran.append(i)
        elif i not in drop:
            assert slot.x_at()[2] == slot.g_at()[2] == slot.t0
            held = own.merge_writes(main_grad, (slot,), flush, wgrad_merge.dense_merge_group())
            if held is not None:
                flush(main_grad, held)
    own.flush_held()
    return slots, ran


def test_dense_slots_lay_the_micro_batches_side_by_side(grad_ownership_log, monkeypatch):
    """``dense_mx_slot`` under ``PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE=3``: each micro-batch gets the next tokens of
    operands laid out for the micro-batches a merged write takes, which run as one GEMM and are released; the rest
    of a step (one micro-batch left, a longer one than fits) runs on its own."""
    pytest.importorskip("primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel")
    own, main_grad, T = grad_ownership_log, torch.empty(64, 32), 256
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE", "3")
    assert _dense_step(own, main_grad, [T, T])[1] == [0, 1]  # no consumer: nothing is merged
    own.begin_step(writes_per_step=7)
    slots, ran = _dense_step(own, main_grad, [T] * 7)
    assert ran == [((0, 3 * T), T, 3 * T)] * 2 + [6]
    assert slots[0].columns is slots[2].columns is not slots[3].columns
    assert slots[0].columns.x is None and slots[0].columns.g is None  # released with their GEMM
    with pytest.raises(RuntimeError, match="takes one backward"):
        slots[0].g_at()
    own.begin_step(writes_per_step=5)  # 3 + 2: the second operands are laid out for the two that are left
    assert _dense_step(own, main_grad, [T] * 5)[1] == [((0, 3 * T), T, 3 * T), ((0, 2 * T), T, 2 * T)]
    own.begin_step(writes_per_step=3)  # a forward whose backward never runs: the tokens on either side of it
    assert _dense_step(own, main_grad, [T] * 3, drop=(1,))[1] == [
        ((0, T), T, 3 * T),
        ((2 * T, 3 * T), T, 3 * T),
    ]
    own.begin_step(writes_per_step=3)  # a longer micro-batch takes what is left; the next finds no room
    assert _dense_step(own, main_grad, [T, 2 * T, T])[1] == [2, ((0, 3 * T), T, 3 * T)]
    own.begin_step(writes_per_step=2)  # operands the 16 x 16 block layout does not take side by side
    assert (
        _dense_step(own, torch.empty(24, 32), [T, T])[1]
        == _dense_step(own, main_grad, [100, 100])[1]
        == [0, 1]
    )
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_MERGE_DENSE", "1")
    envs.reset_cache()
    own.begin_step(writes_per_step=2)
    assert _dense_step(own, main_grad, [T, T])[1] == [0, 1]


def test_merge_writes_holds_until_the_last_write_or_a_full_group(grad_ownership_log):
    own, main_grad, ran = grad_ownership_log, torch.empty(4), []

    def flush(grad, held):
        ran.append((grad, held))

    assert own.merge_writes(main_grad, ("a",), flush, 4) == [("a",)]  # no consumer: nothing is held
    own.begin_step(writes_per_step=3)
    assert own.merge_writes(main_grad, ("a",), flush, 2) is None
    assert own.merge_writes(main_grad, ("b",), flush, 2) == [("a",), ("b",)]  # a full group
    assert own.merge_writes(main_grad, ("c",), flush, 2) == [("c",)]  # the step's last write
    own.begin_step(writes_per_step=3)
    assert own.merge_writes(main_grad, ("a",), flush, 4) is None
    own.flush_held([(0, 4, torch.float32)])  # the consumer reads another buffer
    assert ran == []
    own.flush_held([own._key(main_grad)])  # this one, before the step's last write
    assert ran == [(main_grad, [("a",)])]
    own.flush_held()
    assert len(ran) == 1
    assert own.merge_writes(main_grad, ("b",), flush, 4) is None
    own.begin_step(writes_per_step=3)  # a step that never read its buffers: dropped with it
    own.flush_held()
    assert len(ran) == 1


def test_merge_writes_refuses_a_reused_operand_buffer(grad_ownership_log):
    main_grad, operand = torch.empty(4), torch.empty(8)
    grad_ownership_log.begin_step(writes_per_step=2)
    assert grad_ownership_log.merge_writes(main_grad, (operand,), None, 2) is None
    with pytest.raises(RuntimeError, match="reuses that buffer"):
        grad_ownership_log.merge_writes(main_grad, (operand,), None, 2)
