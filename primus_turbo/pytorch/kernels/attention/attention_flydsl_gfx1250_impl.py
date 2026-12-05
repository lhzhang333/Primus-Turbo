###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL flash-attention forward/backward for gfx1250 (MI455X), dense [b, s, h, d] tensors.

bf16, head_dim 64 or 128, GQA (Hq / Hkv of 1, 2, 4, 8 or 16), Sq a multiple of 64 and Skv of
32, q and k each at most 1 GiB, bottom-right causal (optionally with a sliding window on the
left: flash-attn ``window_size=(window_left, 0)``, query i attends keys
[i + Skv - Sq - window_left, i + Skv - Sq]) or full attention, with or without an attention
sink (fp32, one logit per q head), no dropout / bias / alibi; ``interface.unsupported_reason``
of the kernel package has the exact rules. The kernels
address BSHD. Contiguous SBHD storage (what Megatron passes) of batch > 1 is handed over without
a copy, as [1, s, b * h, d]: a head's attention involves no other head, and q head b * Hq + h
reads kv head (b * Hq + h) // (Hq / Hkv) = b * Hkv + h // (Hq / Hkv) (and the sink logit of
head h: the sink is repeated per batch); any other byte order is
made contiguous first. Mirrors the ``attention_triton_impl`` layer -- dispatch and autograd
wiring belong to the caller.

The kernels need a flydsl that satisfies ``FLYDSL_REQUIREMENT`` (``>=0.3.4.1,<0.3.5``, in
``primus_turbo/flydsl/attention/gfx1250/flydsl_version.py``). Under any other flydsl the gate
declines every call before any kernel module is imported, and it also declines every call
when the kernel package fails to import; either reason is logged once. A declined call goes
to the dispatcher's fallback, which on gfx1250 tries AITER first, and AITER's CK backward
fails there: a training call this gate declines needs the TRITON backend pinned
(``PRIMUS_TURBO_ATTN_BACKEND=TRITON``).
"""

from typing import Optional

import torch

from primus_turbo.common.logger import logger
from primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx1250_mla_impl import (
    _from_kernel_layout,
    _to_kernel_layout,
)
from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (
    _eager_custom_op,
)

# The kernel package's interface module once imported or, when it cannot be, the reason (a
# str); None until the first gate call. Resolved once: Python does not cache a failed import,
# so a broken flydsl would otherwise be imported again on every attention call.
_INTERFACE = None


def _import_interface():
    # Imported on first use: the package is wave32 WMMA code for gfx1250 only.
    from primus_turbo.flydsl.attention.gfx1250 import interface

    return interface


def _load_interface():
    """The interface module, or why the kernels cannot be used (a str); never raises."""
    try:
        # A stdlib-only module: asking it imports no kernel code.
        from primus_turbo.flydsl.attention.gfx1250.flydsl_version import (
            flydsl_unavailable_reason,
        )

        reason = flydsl_unavailable_reason()
        return _import_interface() if reason is None else reason
    except Exception as exc:  # noqa: BLE001 -- a flydsl that cannot load the kernels is a decline
        return f"the gfx1250 attention kernels failed to import: {type(exc).__name__}: {exc}"


@torch.compiler.assume_constant_result
def _unavailable_reason() -> Optional[str]:
    """None when the kernels are importable, else why not; resolved on the first call.

    Marked constant for torch.compile, whose Dynamo then calls it instead of tracing it (the
    gate runs inside compiled regions): the answer cannot change within a process, and the
    import, its failure and the log line are not traceable.
    """
    global _INTERFACE
    if _INTERFACE is None:
        _INTERFACE = _load_interface()
        if isinstance(_INTERFACE, str):
            logger.warning(f"gfx1250 FlyDSL attention is disabled: {_INTERFACE}", once=True)
    return _INTERFACE if isinstance(_INTERFACE, str) else None


def _interface():
    """The kernel package's interface module; ImportError with the reason when it cannot load."""
    reason = _unavailable_reason()
    if reason is not None:
        raise ImportError(reason)
    return _INTERFACE


def flydsl_gfx1250_unsupported_reason(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, window_left: int = -1
) -> Optional[str]:
    """Why the gfx1250 kernels cannot take these [b, s, h, d]-shaped tensors, or None.

    ``window_left >= 0`` asks for the sliding window (causal only). A missing flydsl, one
    outside ``flydsl_version.FLYDSL_REQUIREMENT`` (found before any kernel module is imported)
    or a kernel package that fails to import is a reason too: the gate declines, it never
    raises.
    """
    reason = _unavailable_reason()
    if reason is not None:
        return reason
    return _INTERFACE.unsupported_reason(q.shape, k.shape, v.shape, q.dtype, causal, window_left)


def flydsl_gfx1250_sink_unsupported_reason(sink: Optional[torch.Tensor], q: torch.Tensor) -> Optional[str]:
    """Why the gfx1250 kernels cannot take this attention sink with the [b, s, h, d]-shaped q, or
    None (also for no sink): they read fp32 [Hq] logits, one per q head, on q's device."""
    if sink is None:
        return None
    if sink.dtype != torch.float32 or tuple(sink.shape) != (q.shape[2],) or sink.device != q.device:
        return (
            f"sink must be float32 of shape ({q.shape[2]},), one logit per q head, on q's device, got "
            f"{sink.dtype} {tuple(sink.shape)} on {sink.device}"
        )
    return None


@_eager_custom_op("primus_turbo::flash_attn_flydsl_gfx1250_forward")
def _forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    window_left: int,
    sink: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    return _interface().flash_attn_fwd(q, k, v, softmax_scale, causal, window_left, sink)


@_forward.register_fake
def _(q, k, v, softmax_scale, causal, window_left, sink):
    b, sq, hq, _ = q.shape
    return q.new_empty((b, sq, hq, v.shape[-1])), q.new_empty((b, hq, sq), dtype=torch.float32)


@_eager_custom_op("primus_turbo::flash_attn_flydsl_gfx1250_backward")
def _backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
    window_left: int,
    sink: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dq, dk, dv, dsink); dsink is empty without a sink (an op's outputs are a fixed list)."""
    grads = _interface().flash_attn_bwd(
        dout, q, k, v, out, lse, softmax_scale, causal, deterministic, window_left, sink
    )
    return grads if sink is not None else (*grads, lse.new_empty((0,)))


@_backward.register_fake
def _(dout, q, k, v, out, lse, softmax_scale, causal, deterministic, window_left, sink):
    dsink = lse.new_empty((0,) if sink is None else sink.shape)
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), dsink


def _scale(softmax_scale: Optional[float], head_dim: int) -> float:
    return float(head_dim**-0.5 if softmax_scale is None else softmax_scale)


def flash_attn_flydsl_gfx1250_forward_impl(
    q, k, v, softmax_scale=None, causal=True, window_left=-1, sink=None
):
    """Returns (out [b, sq, hq, d], lse [b, hq, sq] fp32 natural log, saved).

    ``window_left >= 0`` (causal only) is the sliding window of flash-attn's
    ``window_size=(window_left, 0)``. ``sink``: None, or fp32 [hq] logits, one per q head, on
    q's device; out and lse then include it. ``saved`` is the kernel-layout
    (q, k, v, out, lse) the backward impl takes, with the kernel-layout sink behind them when
    there is one; out and lse are views of its fourth and fifth (out a [b, s, h, d] view of
    SBHD storage when the batch was folded into the heads).
    """
    b, sq, hq, d = q.shape
    # (b * hq is then a 16-bit dimension of the kernels' launch grids)
    fold = b > 1 and b * hq < 1 << 16 and q.transpose(0, 1).is_contiguous()
    qk, kk, vk = (_to_kernel_layout(t, fold) for t in (q, k, v))
    if sink is not None:
        # one logit per q head of the kernel's problem: folded head b * hq + h is head h
        sink = sink.repeat(b) if fold else sink.contiguous()
    out, lse = _forward(qk, kk, vk, _scale(softmax_scale, d), bool(causal), int(window_left), sink)
    saved = (qk, kk, vk, out, lse) if sink is None else (qk, kk, vk, out, lse, sink)
    return _from_kernel_layout(out, b), lse.view(b, hq, sq), saved


def flash_attn_flydsl_gfx1250_backward_impl(
    dout, q, k, v, out, lse, softmax_scale=None, causal=True, deterministic=False, window_left=-1, sink=None
):
    """Returns (dq, dk, dv) shaped like the forward's q/k/v ([b, s, h, d]; dk/dv have k's head
    count), and with a ``sink`` (dq, dk, dv, dsink), dsink fp32 [hq].

    q/k/v/out/lse and ``sink`` are the forward impl's ``saved``, and ``window_left`` the window
    it used; dout is [b, sq, hq, d] in any byte order. Unless ``deterministic``, dq may be summed
    with fp32 atomics (not bitwise reproducible).
    """
    batch = dout.shape[0]
    fold = q.shape[0] != batch  # the forward folded the batch into the heads
    dq, dk, dv, dsink = _backward(
        _to_kernel_layout(dout, fold),
        q,
        k,
        v,
        out,
        lse,
        _scale(softmax_scale, q.shape[-1]),
        bool(causal),
        bool(deterministic),
        int(window_left),
        sink,
    )
    grads = tuple(_from_kernel_layout(g, batch) for g in (dq, dk, dv))
    if sink is None:
        return grads
    # a folded problem has one sink entry per (batch, head)
    return (*grads, dsink.view(batch, -1).sum(0) if fold else dsink)
