###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch

from primus_turbo.flydsl.rope.rope_kernel import ROPE_HEAD_DIM as _D
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.ops.rope import fused_qkv_rope
from tests.pytorch.test_utils import get_tolerances

# fused_qkv_rope runs on gfx1250 on its own kernels (primus_turbo/flydsl/rope/rope_kernel_gfx1250.py).
pytestmark = pytest.mark.gfx1250


def _rope_ref(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE over ``[S, B, heads, D]`` given per-position angles ``[S, D]``.

    The first half of a head pairs with the second; ``angles[s, p]`` turns the pair
    ``(x[..., p], x[..., p + D // 2])``.
    """
    half = x.shape[-1] // 2
    ang = angles[:, :half].to(torch.float32)
    cos = ang.cos()[:, None, None, :]
    sin = ang.sin()[:, None, None, :]
    lo, hi = x[..., :half].float(), x[..., half:].float()
    return torch.cat([lo * cos - hi * sin, hi * cos + lo * sin], dim=-1)


def _split_ref(qkv, q_freqs, k_freqs, qkv_split_arg_list):
    """Reference for the whole op: rotate q and k, pass v through.

    ``qkv`` packs one KV group per row as ``[q heads..., k, v]``; the op hands back
    the heads split out, so q is ``[S, B, groups * q_per_group, D]`` and k and v are
    ``[S, B, groups, D]``.
    """
    q_size, k_size, v_size = qkv_split_arg_list
    q, k, v = qkv.split([q_size, k_size, v_size], dim=-1)
    S, B, NG = qkv.shape[:3]
    q = _rope_ref(q.reshape(S, B, -1, _D), q_freqs.reshape(S, _D))
    k = _rope_ref(k.reshape(S, B, NG, _D), k_freqs.reshape(S, _D))
    return q.to(qkv.dtype), k.to(qkv.dtype), v.reshape(S, B, NG, _D).clone()


def _inputs(S, B, n_q_heads, n_kv_heads=1, seed=0, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    q_size = n_q_heads * _D
    k_size = v_size = n_kv_heads * _D
    qkv = torch.randn(
        S, B, 1, q_size + k_size + v_size, generator=gen, device=device, dtype=torch.float32
    ).bfloat16()
    q_freqs = torch.randn(S, 1, 1, _D, generator=gen, device=device, dtype=torch.float32)
    k_freqs = torch.randn(S, 1, 1, _D, generator=gen, device=device, dtype=torch.float32)
    return qkv, q_freqs, k_freqs, [q_size, k_size, v_size]


@pytest.mark.parametrize("S,B", [(4, 1), (8, 4), (16, 2), (64, 4)])
@pytest.mark.parametrize("n_q_heads", [1, 4, 8])
def test_fused_qkv_rope_forward(S, B, n_q_heads):
    qkv, q_freqs, k_freqs, split = _inputs(S, B, n_q_heads)
    q, k, v = fused_qkv_rope(qkv, q_freqs, k_freqs, split)
    q_ref, k_ref, v_ref = _split_ref(qkv, q_freqs, k_freqs, split)
    tol = get_tolerances(torch.bfloat16)
    torch.testing.assert_close(q, q_ref, **tol)
    torch.testing.assert_close(k, k_ref, **tol)
    # v is a copy, so it has to come back untouched.
    torch.testing.assert_close(v, v_ref, rtol=0, atol=0)


@pytest.mark.parametrize("S,B", [(4, 1), (8, 4)])
@pytest.mark.parametrize("n_q_heads", [1, 4])
def test_fused_qkv_rope_backward(S, B, n_q_heads):
    qkv, q_freqs, k_freqs, split = _inputs(S, B, n_q_heads, seed=1)
    qkv = qkv.requires_grad_()
    qkv_ref = qkv.detach().clone().requires_grad_()

    q, k, v = fused_qkv_rope(qkv, q_freqs, k_freqs, split)
    q_ref, k_ref, v_ref = _split_ref(qkv_ref, q_freqs, k_freqs, split)

    gen = torch.Generator(device="cuda").manual_seed(7)
    gq, gk, gv = (
        torch.randn(t.shape, generator=gen, device="cuda", dtype=torch.float32).bfloat16() for t in (q, k, v)
    )
    torch.autograd.backward([q, k, v], [gq, gk, gv])
    torch.autograd.backward([q_ref, k_ref, v_ref], [gq.float(), gk.float(), gv.float()])

    torch.testing.assert_close(qkv.grad, qkv_ref.grad.to(qkv.dtype), **get_tolerances(torch.bfloat16))


def _grouped_inputs(S, B, groups, q_per_group, seed=0, device="cuda"):
    """Packed QKV with several KV groups per row (GQA) and one rotary table, as Megatron passes it for q and k."""
    gen = torch.Generator(device=device).manual_seed(seed)
    qkv = torch.randn(S, B, groups, (q_per_group + 2) * _D, generator=gen, device=device).bfloat16()
    freqs = torch.randn(S, 1, 1, _D, generator=gen, device=device, dtype=torch.float32)
    return qkv, freqs, [q_per_group * _D, _D, _D]


@pytest.mark.parametrize("S,B,groups,q_per_group", [(8, 4, 8, 4), (4, 3, 2, 3), (8, 2, 9, 1)])
def test_fused_qkv_rope_groups(S, B, groups, q_per_group):
    qkv, freqs, split = _grouped_inputs(S, B, groups, q_per_group)
    qkv = qkv.requires_grad_()
    qkv_ref = qkv.detach().clone().requires_grad_()
    out = fused_qkv_rope(qkv, freqs, freqs, split)
    ref = _split_ref(qkv_ref, freqs, freqs, split)
    tol = get_tolerances(torch.bfloat16)
    torch.testing.assert_close(out[0], ref[0], **tol)
    torch.testing.assert_close(out[1], ref[1], **tol)
    torch.testing.assert_close(out[2], ref[2], rtol=0, atol=0)

    gen = torch.Generator(device="cuda").manual_seed(7)
    grads = [torch.randn(t.shape, generator=gen, device="cuda", dtype=torch.float32).bfloat16() for t in out]
    torch.autograd.backward(out, grads)
    torch.autograd.backward(ref, [g.float() for g in grads])
    torch.testing.assert_close(qkv.grad, qkv_ref.grad.to(qkv.dtype), **tol)


def test_fused_qkv_rope_follows_the_table():
    """Every layer passes the same rotary table; when its angles change in place the outputs follow."""
    qkv, freqs, split = _grouped_inputs(8, 4, 2, 4, seed=3)
    for _ in range(2):
        fused_qkv_rope(qkv, freqs, freqs, split)
    freqs.add_(0.5)
    q, k, _ = fused_qkv_rope(qkv, freqs, freqs, split)
    q_ref, k_ref, _ = _split_ref(qkv, freqs, freqs, split)
    tol = get_tolerances(torch.bfloat16)
    torch.testing.assert_close(q, q_ref, **tol)
    torch.testing.assert_close(k, k_ref, **tol)


_GFX1250_ONLY = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()), reason="the cos / sin table is the gfx1250 kernels'"
)


@_GFX1250_ONLY
def test_fused_qkv_rope_under_a_cuda_graph():
    """A graph captured after an eager call (which cached the cos / sin table) follows the inputs and the rotary
    table of its replay: the table is made again inside the graph."""
    qkv, freqs, split = _grouped_inputs(8, 4, 2, 4, seed=5)
    fused_qkv_rope(qkv, freqs, freqs, split)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, k, v = fused_qkv_rope(qkv, freqs, freqs, split)
    qkv.mul_(-0.5)
    freqs.add_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    q_ref, k_ref, v_ref = _split_ref(qkv, freqs, freqs, split)
    tol = get_tolerances(torch.bfloat16)
    torch.testing.assert_close(q, q_ref, **tol)
    torch.testing.assert_close(k, k_ref, **tol)
    torch.testing.assert_close(v, v_ref, rtol=0, atol=0)


@_GFX1250_ONLY
def test_fused_qkv_rope_with_inference_tensors():
    """A rotary table made under ``torch.inference_mode()`` has no version counter (Megatron's inference caches
    such a table): the op takes it and follows an in-place change of it."""
    tol = get_tolerances(torch.bfloat16)
    with torch.inference_mode():
        qkv, freqs, split = _grouped_inputs(8, 4, 2, 4, seed=7)
        for _ in range(2):
            q, k, v = fused_qkv_rope(qkv, freqs, freqs, split)
            q_ref, k_ref, v_ref = _split_ref(qkv, freqs, freqs, split)
            torch.testing.assert_close(q, q_ref, **tol)
            torch.testing.assert_close(k, k_ref, **tol)
            torch.testing.assert_close(v, v_ref, rtol=0, atol=0)
            freqs.add_(0.5)


@_GFX1250_ONLY
def test_gfx1250_kernels_leave_other_calls_to_the_generic_ones():
    from primus_turbo.flydsl.rope import rope_kernel_gfx1250
    from primus_turbo.pytorch.kernels.rope.rope_impl import _gfx1250_kernels

    qkv, freqs, split = _grouped_inputs(8, 4, 8, 4)
    assert _gfx1250_kernels(qkv, split[0], freqs, freqs) is rope_kernel_gfx1250
    assert _gfx1250_kernels(qkv, split[0], freqs, freqs.cpu()) is None  # an angle tensor on another device
    assert _gfx1250_kernels(qkv[:0], split[0], freqs[:0], freqs[:0]) is None  # nothing to move
    wide = torch.empty(8, 4, 40, 3 * _D, device="cuda", dtype=torch.bfloat16)  # 15 slot groups per row
    assert rope_kernel_gfx1250.unit_count(40, 1) == 15
    assert _gfx1250_kernels(wide, _D, freqs, freqs) is None


@pytest.mark.parametrize(
    "mutate",
    [
        # S*B must miss the row group, which needs B itself to miss it -- with B=4
        # every S lands on a multiple.
        pytest.param(
            lambda a: (a[0][:3], a[1][:3], a[2][:3], a[3]),
            id="S*B not a multiple of the row group",
        ),
        pytest.param(lambda a: (a[0].float(), *a[1:]), id="dtype is not bfloat16"),
        pytest.param(lambda a: (a[0], a[1], a[2], [a[3][0], 64, 64]), id="k/v are not one 128-wide head"),
        pytest.param(lambda a: (a[0][:, :, :, :-1], *a[1:]), id="last dim does not match the split"),
    ],
)
def test_unsupported_inputs_are_rejected(mutate):
    """Shapes the kernels were not built for must raise, not read out of bounds."""
    args = mutate(_inputs(8, 1, 4))
    with pytest.raises(ValueError, match="unsupported input"):
        fused_qkv_rope(*args)
