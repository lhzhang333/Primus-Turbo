###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL dense attention on gfx1250 (MI455X): gate, routing, backward launches, packaging and
numerics.

The gate, routing, launch and packaging tests patch the arch probe, the streams or the launches
(the version-gate tests also the flydsl module) and use meta / CPU tensors, so they run no GPU
kernels; importing primus_turbo still needs a GPU host. Tests that need the gate to accept a
call need a flydsl that satisfies the kernels' FLYDSL_REQUIREMENT (>=0.3.4.1,<0.3.5) and skip
under any other release. The numeric tests
need a gfx1250 card; their fp32 reference runs on the CPU.
"""

import contextlib
import importlib
import math
import os
import re
import subprocess
import sys
import types

import pytest
import torch

import primus_turbo.pytorch.ops.attention.flash_attn_interface as flash_attn_interface
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.attention import attention_impl
from primus_turbo.pytorch.kernels.attention.attention_impl import (
    resolve_flash_attn_backend,
)
from primus_turbo.pytorch.ops import flash_attn_func
from tests.pytorch.test_utils import compute_snr, pinned_backend_takes

_PKG = "primus_turbo.flydsl.attention.gfx1250"


def _gfx1250_modules():
    return sorted(m for m in sys.modules if m == _PKG or m.startswith(_PKG + "."))


# Taken before this module imports the package below: importing primus_turbo must not.
_GFX1250_MODULES_AT_IMPORT = _gfx1250_modules()


def _flydsl_reason():
    from primus_turbo.flydsl.attention.gfx1250.flydsl_version import (
        flydsl_unavailable_reason,
    )

    return flydsl_unavailable_reason()


_FLYDSL_REASON = _flydsl_reason()
# Tests that need the gate to accept a call, i.e. a flydsl that satisfies FLYDSL_REQUIREMENT. Under
# another flydsl the gate declines every call, which test_gate_declines_without_flydsl_0_3_4
# covers.
needs_flydsl = pytest.mark.skipif(_FLYDSL_REASON is not None, reason=str(_FLYDSL_REASON))
_ON_GFX1250 = torch.cuda.is_available() and is_gfx1250()
needs_gfx1250 = pytest.mark.skipif(
    not _ON_GFX1250 or _FLYDSL_REASON is not None,
    reason="gfx1250 FlyDSL attention kernels: needs a gfx1250 card and flydsl>=0.3.4.1,<0.3.5",
)

D = 128


def _meta(b, sq, skv, hq, hkv, d=D, dtype=torch.bfloat16):
    q = torch.empty(b, sq, hq, d, dtype=dtype, device="meta")
    k = torch.empty(b, skv, hkv, d, dtype=dtype, device="meta")
    return q, k, torch.empty_like(k)


def _gate(monkeypatch, q, k, v, **kwargs):
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)
    kwargs.setdefault("causal", True)
    return attention_impl.DenseAttnFwdFlydslBackend.can_handle(q, k=k, v=v, **kwargs)


class _LogRecorder:
    """Stands in for a module's logger: records (message, once) of each warning."""

    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args, once=False, **kwargs):
        self.warnings.append((msg, once))


def _unresolved_adapter(monkeypatch, import_interface, record_log=True):
    """The gfx1250 adapter with its kernel-package import not yet resolved, so the next gate
    call resolves it again (under whatever flydsl the test fakes), importing the package
    through ``import_interface`` and, with ``record_log``, logging to a recorder."""
    from primus_turbo.pytorch.kernels.attention import (
        attention_flydsl_gfx1250_impl as gfx1250_impl,
    )

    log = _LogRecorder()
    monkeypatch.setattr(gfx1250_impl, "_INTERFACE", None)
    monkeypatch.setattr(gfx1250_impl, "_import_interface", import_interface)
    if record_log:
        monkeypatch.setattr(gfx1250_impl, "logger", log)
    return gfx1250_impl, log


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


@needs_flydsl
@pytest.mark.parametrize(
    "shape",
    [
        (4, 8192, 8192, 32, 8),
        (1, 64, 64, 1, 1),
        (2, 1024, 2048, 8, 2),
        (1, 256, 256, 64, 64),
        (1, 256, 256, 64, 4),
        (1, 131072, 131072, 32, 8),
        (1, 4096, 4096, 128, 16, 64),
    ],
    ids=["llama3.1-8b", "smallest", "sq_lt_skv", "mha", "gqa16", "q_1gib", "muse_spark_d64"],
)
@pytest.mark.parametrize("causal", [True, False])
def test_gate_accepts(monkeypatch, shape, causal):
    q, k, v = _meta(*shape)
    assert _gate(monkeypatch, q, k, v, causal=causal) is True


@needs_flydsl
def test_gate_accepts_causal_spelled_as_a_window(monkeypatch):
    q, k, v = _meta(1, 256, 256, 4, 2)
    assert _gate(monkeypatch, q, k, v, window_size=(-1, 0)) is True


@needs_flydsl
@pytest.mark.parametrize(
    "window_size",
    [(0, 0), (128, -1)],
    ids=["self_only", "right_unbounded_under_causal"],
)
def test_gate_accepts_a_causal_sliding_window(monkeypatch, window_size):
    """window_size (left, 0); causal makes a right bound of -1 a 0, as in flash-attn."""
    q, k, v = _meta(1, 4096, 4096, 128, 16, 64)
    assert _gate(monkeypatch, q, k, v, window_size=window_size) is True


@needs_flydsl
def test_gate_accepts_an_attention_sink(monkeypatch):
    """fp32 [Hq], one logit per q head, on q's device (GPT-OSS: head dim 64, every other layer windowed)."""
    q, k, v = _meta(8, 4096, 4096, 64, 8, 64)
    assert _gate(monkeypatch, q, k, v, window_size=(128, 0), sink=torch.empty(64, device="meta")) is True


@needs_flydsl
@pytest.mark.parametrize(
    ("shape", "kwargs"),
    [
        ((1, 256, 256, 4, 2, 128, torch.float16), {}),
        ((0, 256, 256, 4, 2), {}),
        ((1, 256, 256, 4, 2, 96), {}),
        ((1, 256, 256, 4, 2, 256), {}),
        ((1, 256, 256, 6, 4), {}),
        ((1, 256, 256, 28, 4), {}),
        ((1, 256, 256, 32, 1), {}),
        ((1, 96, 96, 4, 2), {}),
        ((1, 256, 240, 4, 2), {}),
        ((1, 512, 256, 4, 2), {}),
        ((2, 131072, 131072, 32, 8), {}),
        ((1, 64, 1048576, 8, 8), {}),
        ((1, 64, 2097152, 4, 1, 64), {}),
        ((1, 256, 256, 4, 2), {"dropout_p": 0.1}),
        ((1, 256, 256, 4, 2), {"bias": torch.empty(1)}),
        ((1, 256, 256, 4, 2), {"alibi_slopes": torch.empty(4)}),
        ((1, 256, 256, 4, 2), {"sink": torch.empty(4, dtype=torch.bfloat16, device="meta")}),
        ((1, 256, 256, 4, 2), {"sink": torch.empty(1, 4, 1, device="meta")}),
        ((1, 256, 256, 4, 2), {"sink": torch.empty(4)}),
        ((1, 256, 256, 4, 2), {"window_size": (128, 64)}),
        ((1, 256, 256, 4, 2), {"window_size": (128, -1), "causal": False}),
        ((1, 256, 256, 4, 2), {"window_size": (-1, 0), "causal": False}),
        ((1, 256, 256, 4, 2), {"return_softmax": True}),
        ((1, 256, 256, 4, 2), {"softmax_scale": True}),
    ],
    ids=[
        "fp16",
        "empty_batch",
        "d96",
        "d256",
        "hq_not_multiple_of_hkv",
        "gqa_7",
        "gqa_32",
        "sq_not_multiple_of_64",
        "skv_not_multiple_of_32",
        "causal_sq_gt_skv",
        "q_over_1gib",
        "k_over_1gib",
        "launch_grid_over_16_bits",
        "dropout",
        "bias",
        "alibi",
        "bf16_sink",
        "sink_not_1d",
        "sink_on_another_device",
        "window_on_the_right",
        "sliding_window_without_causal",
        "window_without_causal",
        "return_softmax",
        "bool_scale",
    ],
)
def test_gate_refuses(monkeypatch, shape, kwargs):
    q, k, v = _meta(*shape)
    assert _gate(monkeypatch, q, k, v, **kwargs) is False


def test_gate_refuses_missing_kv(monkeypatch):
    q, k, v = _meta(1, 256, 256, 4, 2)
    assert _gate(monkeypatch, q, None, v) is False
    assert _gate(monkeypatch, q, k, None) is False


def test_gfx950_kernels_are_not_offered_to_other_archs(monkeypatch):
    """gfx1250 compares greater than gfx950; the gfx950 gate used to accept it."""
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: False)
    monkeypatch.setattr(attention_impl, "get_device_compute_capability", lambda: (12, 5))
    q, k, v = (t.permute(1, 0, 2, 3) for t in _meta(1, 256, 256, 4, 2))  # sbhd bytes
    backend = attention_impl.DenseAttnFwdFlydslBackend
    assert backend.can_handle(q, k=k, v=v, causal=True, qkv_format="sbhd") is False


# ---------------------------------------------------------------------------
# Dispatch and routing
# ---------------------------------------------------------------------------


def _resolve_kwargs(q, k, v, causal=True, window_size=(-1, -1)):
    return dict(q=q, k=k, v=v, causal=causal, window_size=window_size, qkv_format="bshd", needs_backward=True)


@needs_flydsl
@pytest.mark.parametrize(
    ("shape", "window_size"),
    [((4, 8192, 8192, 32, 8), (-1, -1)), ((1, 4096, 4096, 128, 16, 64), (2047, 0))],
    ids=["llama3.1-8b", "muse_spark_sliding"],
)
def test_unpinned_gfx1250_call_resolves_to_flydsl(monkeypatch, shape, window_size):
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)
    q, k, v = _meta(*shape)
    kwargs = _resolve_kwargs(q, k, v, window_size=window_size)
    assert resolve_flash_attn_backend(False, None, **kwargs) == BackendType.FLYDSL


@needs_flydsl
def test_pinned_flydsl_refuses_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)
    q, k, v = _meta(1, 96, 96, 4, 2)  # sq not a multiple of 64
    assert pinned_backend_takes(BackendType.FLYDSL, **_resolve_kwargs(q, k, v)) is False


def test_dense_dispatcher_key_tells_apart_what_decides_eligibility():
    """The autotune cache key holds Skv, dropout, bias, alibi and a sink's dtype, shape and device:
    FlyDSL and Triton refuse some of these calls, so an entry tuned without them would replay a
    backend that cannot take the call."""
    make_key = attention_impl.FlashAttnDenseDispatcher.make_key
    q, k, v = _meta(1, 256, 256, 4, 2)
    _, k_longer, v_longer = _meta(1, 256, 512, 4, 2)
    base = dict(q=q, k=k, v=v, causal=True, window_size=(-1, -1), qkv_format="bshd")
    key = make_key(**base)
    assert make_key(**base) == key
    changes = {
        "skv": {"k": k_longer, "v": v_longer},
        "dropout": {"dropout_p": 0.1},
        "bias": {"bias": torch.empty(1)},
        "alibi": {"alibi_slopes": torch.empty(4)},
    }
    for name, change in changes.items():
        assert make_key(**{**base, **change}) != key, name
    sinks = [torch.empty(4, device="meta"), torch.empty(4, dtype=torch.bfloat16, device="meta")]
    sinks += [torch.empty(2, device="meta"), torch.empty(4)]  # another shape, another device than q's
    keys = [key] + [make_key(**base, sink=sink) for sink in sinks]
    assert len(set(keys)) == len(keys)


@needs_flydsl
@pytest.mark.parametrize(
    ("layout", "batch", "fold", "window_size", "window_left", "with_sink"),
    [
        ("sbhd", 2, True, (-1, -1), -1, False),
        ("sbhd", 1, False, (-1, -1), -1, False),
        ("bshd", 2, False, (-1, -1), -1, False),
        ("bhsd", 2, False, (-1, -1), -1, False),
        ("sbhd", 2, True, (100, 0), 100, False),
        ("bshd", 2, False, (100, -1), 100, False),
        ("sbhd", 2, True, (100, 0), 100, True),
        ("bshd", 2, False, (-1, -1), -1, True),
    ],
    ids=[
        "sbhd",
        "sbhd_b1",
        "bshd",
        "bhsd",
        "sbhd_sliding",
        "bshd_sliding_right_unbounded",
        "sbhd_sliding_sink",
        "bshd_sink",
    ],
)
def test_forward_and_backward_route_to_the_gfx1250_kernels(
    monkeypatch, layout, batch, fold, window_size, window_left, with_sink
):
    """FlashAttnFunc on "gfx1250": the gfx1250 kernels' entries get contiguous tensors and lse [B, Hq, Sq] in the
    kernels' layout, the backward with the forward's window, and the gfx950 sbhd impls are never reached. Contiguous
    SBHD storage of batch > 1 is handed over as [1, s, b * h, d] without a copy (the batch folded into the heads), any
    other byte order as contiguous BSHD; the gradients come back shaped like q / k / v, in the storage order the
    kernels were given. An attention sink reaches both entries as fp32 [Hq of the kernels' problem] (repeated per batch
    when the batch is folded), and its gradient comes back summed over the batch, also when no other input asks for
    one."""
    from primus_turbo.pytorch.kernels.attention import attention_flydsl_gfx1250_impl as adapter

    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)
    monkeypatch.setattr(flash_attn_interface, "is_gfx1250", lambda: True)
    monkeypatch.setattr(adapter, "_unavailable_reason", lambda: None)
    b, sq, skv, hq, hkv = batch, 128, 256, 4, 2
    kb, kh = (1, b) if fold else (b, 1)  # the kernels' batch, and their heads per head of the call
    calls, base, sinks = [], {}, []

    def fwd(q, k, v, softmax_scale, causal, window_left, sink):
        sinks.append(sink)
        calls.append(
            (
                "fwd",
                tuple(q.shape),
                tuple(k.shape),
                tuple(v.shape),
                q.is_contiguous(),
                k.is_contiguous(),
                window_left,
            )
        )
        calls.append(("copy", q.data_ptr() != base["q"], k.data_ptr() != base["k"]))
        return torch.zeros_like(q), torch.zeros(kb, kh * hq, sq)

    def bwd(dout, q, k, v, out, lse, softmax_scale, causal, deterministic, window_left, sink):
        calls.append(
            ("bwd", tuple(dout.shape), dout.is_contiguous(), tuple(lse.shape), deterministic, window_left)
        )
        sinks.append(sink)
        dsink = torch.empty(0) if sink is None else torch.arange(1.0, sink.numel() + 1)
        return torch.ones_like(q), torch.ones_like(k), torch.ones_like(v), dsink

    def forbidden(*args, **kwargs):
        raise AssertionError("gfx950 FlyDSL impl reached on gfx1250")

    monkeypatch.setattr(adapter, "_forward", fwd)
    monkeypatch.setattr(adapter, "_backward", bwd)
    monkeypatch.setattr(flash_attn_interface, "flydsl_gfx1250_unsupported_reason", lambda *a: None)
    monkeypatch.setattr(flash_attn_interface, "flash_attn_sbhd_flydsl_forward_impl", forbidden)
    monkeypatch.setattr(flash_attn_interface, "flash_attn_sbhd_flydsl_backward_impl", forbidden)

    def make(s, h):
        if layout == "sbhd":
            return torch.randn(s, b, h, D, dtype=torch.bfloat16).permute(1, 0, 2, 3)
        if layout == "bhsd":
            return torch.randn(b, h, s, D, dtype=torch.bfloat16).transpose(1, 2)
        return torch.randn(b, s, h, D, dtype=torch.bfloat16)

    q, k, v = (make(s, h).requires_grad_() for s, h in ((sq, hq), (skv, hkv), (skv, hkv)))
    sink = torch.arange(float(hq)).requires_grad_() if with_sink else None
    alone = torch.arange(float(hq)).requires_grad_()  # a sink can be the only input that asks for a gradient
    base.update(q=q.data_ptr(), k=k.data_ptr())
    GlobalBackendManager.set_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        out, lse = flash_attn_func(q, k, v, causal=True, window_size=window_size, return_lse=True, sink=sink)
        out.sum().backward()
        if with_sink:
            detached = (t.detach() for t in (q, k, v))
            flash_attn_func(*detached, causal=True, window_size=window_size, sink=alone).sum().backward()
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)

    assert calls[0] == (
        "fwd",
        (kb, sq, kh * hq, D),
        (kb, skv, kh * hkv, D),
        (kb, skv, kh * hkv, D),
        True,
        True,
        window_left,
    )
    # contiguous storage in the kernels' order is not copied: SBHD when it folds (and at batch 1), BSHD as is
    assert calls[1] == ("copy", *2 * (layout == "bhsd",))
    # deterministic=False is flash_attn_func's default
    assert calls[2] == ("bwd", (kb, sq, kh * hq, D), True, (kb, kh * hq, sq), False, window_left)
    assert out.shape == (b, sq, hq, D) and lse.shape == (b, hq, sq)
    assert q.grad.shape == (b, sq, hq, D) and torch.all(q.grad == 1)
    assert k.grad.shape == (b, skv, hkv, D) and torch.all(k.grad == 1)
    if with_sink:
        for got in sinks:  # kernel head n is head n % hq of the call
            assert got.is_contiguous() and torch.equal(got, torch.arange(float(hq)).repeat(kh))
        assert [c[0] for c in calls[3:]] == ["fwd", "copy", "bwd"]
        for grad in (sink.grad, alone.grad):
            assert torch.equal(grad, torch.arange(1.0, kh * hq + 1).view(kh, hq).sum(0))
    else:
        assert sinks == [None, None]


@needs_flydsl
@pytest.mark.parametrize(
    ("dynamic", "with_sink"), [(False, False), (True, False), (True, True)], ids=["static", "dynamic", "sink"]
)
@pytest.mark.parametrize("first_call", [False, True], ids=["resolved", "first_call"])
def test_torch_compile_traces_the_custom_ops(monkeypatch, dynamic, with_sink, first_call):
    """torch.compile(fullgraph) of FlashAttnFunc on meta tensors: the gate, flydsl version check
    included, traces without a graph break -- also as the process's first gate call, which
    imports the kernel package -- and the forward and backward AOT graphs each hold the gfx1250
    custom op once, whose fake impls give the eager shapes. No kernel runs."""
    from functorch.compile import make_boxed_func
    from torch._dynamo.backends.common import aot_autograd

    if first_call:
        from primus_turbo.pytorch.kernels.attention import (
            attention_flydsl_gfx1250_impl as gfx1250_impl,
        )

        monkeypatch.setattr(gfx1250_impl, "_INTERFACE", None)
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)
    monkeypatch.setattr(flash_attn_interface, "is_gfx1250", lambda: True)
    b, sq, skv, hq, hkv = 2, 128, 256, 4, 2
    seen = {"fw": [], "bw": []}

    def record(kind):
        def compiler(gm, example_inputs):
            seen[kind] += [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
            return make_boxed_func(gm.forward)

        return compiler

    q, k, v = (t.requires_grad_() for t in _meta(b, sq, skv, hq, hkv))
    sink = torch.empty(hq, device="meta").requires_grad_() if with_sink else None
    backend = aot_autograd(fw_compiler=record("fw"), bw_compiler=record("bw"))

    @torch.compile(fullgraph=True, dynamic=dynamic, backend=backend)
    def fn(q, k, v, sink):
        return flash_attn_func(q, k, v, causal=True, return_lse=True, sink=sink)

    torch._dynamo.reset()
    try:
        with _pinned_flydsl():
            out, lse = fn(q, k, v, sink)
            (out.float().sum() + lse.sum()).backward()
    finally:
        torch._dynamo.reset()
    ops = {kind: [t for t in targets if t.startswith("primus_turbo.")] for kind, targets in seen.items()}
    assert ops == {
        "fw": ["primus_turbo.flash_attn_flydsl_gfx1250_forward.default"],
        "bw": ["primus_turbo.flash_attn_flydsl_gfx1250_backward.default"],
    }
    assert out.shape == (b, sq, hq, D) and out.dtype == torch.bfloat16
    assert lse.shape == (b, hq, sq) and lse.dtype == torch.float32
    for x, ref in ((q.grad, q), (k.grad, k), (v.grad, v)) + (((sink.grad, sink),) if with_sink else ()):
        assert x.shape == ref.shape and x.dtype == ref.dtype


# ---------------------------------------------------------------------------
# Packaging: lazy import and the flydsl version gate
# ---------------------------------------------------------------------------


def test_importing_primus_turbo_does_not_import_the_gfx1250_package():
    """The package is imported on the first gfx1250 gate call, never by ``import primus_turbo``:
    it is wave32 code for one arch and needs flydsl>=0.3.4.1,<0.3.5."""
    assert _GFX1250_MODULES_AT_IMPORT == []


def test_flydsl_version_module_imports_only_the_standard_library():
    """The gate asks flydsl_version before anything else, so loading it must not import flydsl
    or torch; checked in a fresh interpreter that loads the file by path."""
    from primus_turbo.flydsl.attention.gfx1250 import flydsl_version

    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('flydsl_version', {flydsl_version.__file__!r})\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "print(sorted(m for m in ('flydsl', 'torch') if m in sys.modules))\n"
    )
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "[]", run.stdout + run.stderr


def _fake_flydsl(monkeypatch, version):
    """Make ``import flydsl`` fail (version None) or find a flydsl reporting ``version``."""
    if version is None:
        monkeypatch.setitem(sys.modules, "flydsl", None)
    else:
        fake = types.ModuleType("flydsl")
        fake.__version__ = version
        monkeypatch.setitem(sys.modules, "flydsl", fake)


@pytest.mark.parametrize("packaging", [True, False], ids=["packaging", "no_packaging"])
@pytest.mark.parametrize(
    ("version", "ok"),
    [
        ("0.3.4.1", True),
        ("0.3.4.1+g1234567", True),
        ("0.3.4.2", True),
        ("0.3.4", False),
        ("0.3.4.post1", False),
        (None, False),
        ("0.2.4", False),
        ("0.3.3", False),
        ("0.3.5", False),
        ("0.4.0", False),
        ("unknown", False),
    ],
)
def test_flydsl_version_requirement(monkeypatch, version, ok, packaging):
    from primus_turbo.flydsl.attention.gfx1250 import flydsl_version as ver

    if not packaging:  # the release-number fallback
        monkeypatch.setitem(sys.modules, "packaging.specifiers", None)
        monkeypatch.setattr(ver, "_version_ok", ver._satisfies)  # uncached
    _fake_flydsl(monkeypatch, version)
    reason = ver.flydsl_unavailable_reason()
    assert (reason is None) == ok, reason
    if ok:
        ver.require_flydsl()
    else:
        assert f"flydsl{ver.FLYDSL_REQUIREMENT}" in reason
        with pytest.raises(ImportError, match=r"flydsl>=0\.3\.4\.1,<0\.3\.5"):
            ver.require_flydsl()


def test_setup_py_flydsl_requirement_agrees_with_the_gate():
    """setup.py's flydsl requirement and FLYDSL_REQUIREMENT must stay reconciled.

    setup.py deliberately admits releases these kernels decline -- it is a range, not a pin,
    so that installing Primus-Turbo cannot downgrade a co-installed consumer's flydsl (see the
    comment there); the gate then simply falls back for gfx1250 attention. What must stay true
    is that the two windows still meet:

      1. setup.py's FLOOR is a release the kernels accept, so raising it past the validated
         0.3.4.x line cannot go unnoticed, and
      2. the gate's own floor is installable under setup.py's requirement, so the gate cannot
         come to demand a release the package refuses to install.
    """
    specifiers = pytest.importorskip("packaging.specifiers")
    from packaging.version import Version

    from primus_turbo.flydsl.attention.gfx1250 import flydsl_version as ver

    setup_py = os.path.join(os.path.dirname(__file__), "..", "..", "..", "setup.py")
    if not os.path.isfile(setup_py):
        pytest.skip("no setup.py next to the tests")
    with open(setup_py) as f:
        # an operator right after the name, so a bare "flydsl" elsewhere is not a match
        reqs = re.findall(r"""["']flydsl([<>=!~][^"']*)["']""", f.read())
    assert reqs, "setup.py declares no flydsl requirement"

    gate_floor = ".".join(str(part) for part in ver._MIN)
    for req in reqs:
        spec = specifiers.SpecifierSet(req)
        floors = [s.version for s in spec if s.operator in (">=", "==", "~=")]
        assert floors, f"flydsl{req} in setup.py has no lower bound"
        floor = min(floors, key=Version)
        assert ver._satisfies(floor), (
            f"setup.py admits flydsl{req}, whose floor {floor} is outside the gfx1250 attention "
            f"kernels' FLYDSL_REQUIREMENT {ver.FLYDSL_REQUIREMENT}: check the kernels on that "
            "release, then update flydsl_version.py"
        )
        assert spec.contains(Version(gate_floor), prereleases=True), (
            f"the gfx1250 kernels accept flydsl {gate_floor}, but setup.py's flydsl{req} would "
            "not install it: reconcile FLYDSL_REQUIREMENT with setup.py"
        )


@pytest.mark.parametrize("version", ["0.3.4.dev1", "0.3.4.1.dev0", "0.3.4.1rc1", "0.3.5rc1"])
def test_flydsl_version_requirement_excludes_prereleases_outside(monkeypatch, version):
    pytest.importorskip("packaging")
    from primus_turbo.flydsl.attention.gfx1250 import flydsl_version as ver

    _fake_flydsl(monkeypatch, version)
    assert ver.flydsl_unavailable_reason() is not None


@pytest.mark.parametrize(
    "version", [None, "0.2.4", "0.3.4", "0.3.5"], ids=["missing", "0.2.4", "0.3.4", "0.3.5"]
)
def test_gate_declines_without_flydsl_0_3_4(monkeypatch, version):
    """Without a flydsl that satisfies FLYDSL_REQUIREMENT the gate gives that as the reason before
    importing any kernel module and logs it once, FlyDSL declines the call, and an unpinned call
    resolves to another backend."""

    def forbidden():
        raise AssertionError("gfx1250 kernel module imported without a supported flydsl")

    gfx1250_impl, log = _unresolved_adapter(monkeypatch, forbidden)
    _fake_flydsl(monkeypatch, version)
    q, k, v = _meta(4, 8192, 8192, 32, 8)
    reason = gfx1250_impl.flydsl_gfx1250_unsupported_reason(q, k, v, True)
    assert reason is not None and "flydsl>=0.3.4.1,<0.3.5" in reason, reason
    assert _gate(monkeypatch, q, k, v) is False
    assert pinned_backend_takes(BackendType.FLYDSL, **_resolve_kwargs(q, k, v)) is False
    assert resolve_flash_attn_backend(False, None, **_resolve_kwargs(q, k, v)) != BackendType.FLYDSL
    assert len(log.warnings) == 1 and reason in log.warnings[0][0] and log.warnings[0][1] is True


def test_gate_declines_when_the_kernel_package_fails_to_import(monkeypatch):
    """A flydsl that passes the version check but cannot load the kernels (here an
    AttributeError, as from an API renamed in a patch release) makes the gate decline instead of
    raising from can_handle or the backend resolution. The import is tried once and its reason
    logged once; the kernel entry points raise ImportError with it."""
    tries = []

    def broken():
        tries.append(None)
        raise AttributeError("module 'flydsl.expr' has no attribute 'renamed_api'")

    gfx1250_impl, log = _unresolved_adapter(monkeypatch, broken)
    _fake_flydsl(monkeypatch, "0.3.4.1")
    q, k, v = _meta(4, 8192, 8192, 32, 8)
    for _ in range(3):
        reason = gfx1250_impl.flydsl_gfx1250_unsupported_reason(q, k, v, True)
        assert reason is not None and "AttributeError" in reason and "renamed_api" in reason, reason
    assert _gate(monkeypatch, q, k, v) is False
    assert pinned_backend_takes(BackendType.FLYDSL, **_resolve_kwargs(q, k, v)) is False
    assert resolve_flash_attn_backend(False, None, **_resolve_kwargs(q, k, v)) != BackendType.FLYDSL
    with pytest.raises(ImportError, match="renamed_api"):
        gfx1250_impl._interface()
    assert len(tries) == 1
    assert len(log.warnings) == 1 and reason in log.warnings[0][0] and log.warnings[0][1] is True


@pytest.mark.parametrize(
    ("version", "expected"),
    [("0.2.4", "found flydsl 0.2.4"), ("0.3.4.1", "AttributeError")],
    ids=["old_flydsl", "broken_import"],
)
def test_gate_declines_inside_torch_compile(monkeypatch, version, expected):
    """torch.compile(fullgraph) through a gate whose import is not resolved yet and fails, with
    the library's own logger: the resolution and its log line run outside Dynamo's tracer, so
    the decline traces without a graph break."""

    def broken():
        raise AttributeError("module 'flydsl.expr' has no attribute 'renamed_api'")

    gfx1250_impl, _ = _unresolved_adapter(monkeypatch, broken, record_log=False)
    _fake_flydsl(monkeypatch, version)
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)

    @torch.compile(fullgraph=True, backend="eager")
    def fn(q, k, v):
        taken = attention_impl.DenseAttnFwdFlydslBackend.can_handle(q, k=k, v=v, causal=True)
        return q * 2 if taken else q * 3

    q = torch.ones(1, 64, 1, D, dtype=torch.bfloat16)
    k = torch.ones(1, 64, 1, D, dtype=torch.bfloat16)
    torch._dynamo.reset()
    try:
        out = fn(q, k, k)
    finally:
        torch._dynamo.reset()
    assert torch.equal(out, q * 3)
    reason = gfx1250_impl._INTERFACE
    assert isinstance(reason, str) and expected in reason, reason


@pytest.mark.parametrize(
    "module",
    [
        "interface",
        "flash_attn_utils",
        "buffer_ops",
        "flash_attn_fwd_utils",
        "flash_attn_fwd_kernel",
        "flash_attn_bwd_kernel",
    ],
)
def test_package_modules_refuse_import_without_flydsl_0_3_4(monkeypatch, module):
    """Under another flydsl every module of the package that imports flydsl raises an ImportError
    naming the requirement before it loads anything (what the gate's fallback and a direct
    import see)."""
    flydsl = pytest.importorskip("flydsl")
    for m in _gfx1250_modules():
        if m not in (_PKG, f"{_PKG}.flydsl_version"):
            monkeypatch.delitem(sys.modules, m)
    monkeypatch.setattr(flydsl, "__version__", "0.2.4")
    with pytest.raises(ImportError, match=r"flydsl>=0\.3\.4\.1,<0\.3\.5, found flydsl 0\.2\.4"):
        importlib.import_module(f"{_PKG}.{module}")
    left = [m for m in _gfx1250_modules() if m not in (_PKG, f"{_PKG}.flydsl_version")]
    assert left == [], left


@needs_flydsl
def test_kernel_modules_import():
    """With flydsl 0.3.4.1 the whole package imports, building no kernel, and interface exposes
    the shape rules the gate asks."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    for m in ("flash_attn_fwd_kernel", "flash_attn_bwd_kernel"):
        assert f"{_PKG}.{m}" in sys.modules
    assert interface.HEAD_DIMS == (64, 128)
    assert (interface.SEQLEN_Q_MULTIPLE, interface.SEQLEN_KV_MULTIPLE) == (64, 32)


# ---------------------------------------------------------------------------
# Interface argument checks
# ---------------------------------------------------------------------------


@needs_flydsl
@pytest.mark.parametrize(
    ("q_shape", "k_shape"),
    [
        ((0, 256, 4, D), (0, 256, 2, D)),
        ((1, 0, 4, D), (1, 256, 2, D)),
        ((1, 256, 0, D), (1, 256, 2, D)),
        ((1, 256, 4, 0), (1, 256, 2, 0)),
        ((1, 256, 4, D), (1, 0, 2, D)),
        ((1, 256, 4, D), (1, 256, 0, D)),
        ((256, 4, D), (256, 2, D)),
    ],
    ids=["batch", "seqlen_q", "heads_q", "head_dim", "seqlen_kv", "heads_kv", "3d"],
)
def test_empty_or_non_4d_problems_are_refused(q_shape, k_shape):
    """Every dimension must be non-empty (an empty batch would launch zero-size grids) and q / k
    4-D: unsupported_reason says so, and the forward raises it before launching anything."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    reason = interface.unsupported_reason(q_shape, k_shape, k_shape, torch.bfloat16, True)
    assert reason is not None and ("empty dimension" in reason or "4-D" in reason), reason
    q = torch.empty(q_shape, dtype=torch.bfloat16, device="meta")
    k = torch.empty(k_shape, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="empty dimension|4-D"):
        interface.flash_attn_fwd(q, k, k)


@needs_flydsl
def test_forward_refuses_tensors_on_two_devices():
    """flash_attn_fwd checks that q, k and v share a device before launching anything."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    q, _, v = _meta(1, 256, 256, 4, 2)
    k = torch.empty(1, 256, 2, D, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one device"):
        interface.flash_attn_fwd(q, k, v)


@needs_flydsl
@pytest.mark.parametrize(
    ("name", "make", "match"),
    [
        (
            "do",
            lambda: torch.empty(1, 128, 4, D, dtype=torch.bfloat16, device="meta"),
            "do must have q's shape",
        ),
        (
            "o",
            lambda: torch.empty(1, 256, 2, D, dtype=torch.bfloat16, device="meta"),
            "o must have q's shape",
        ),
        ("lse", lambda: torch.empty(1, 256, 4, device="meta"), "lse must be float32 of shape"),
        ("lse", lambda: torch.empty(1, 4, 256, dtype=torch.bfloat16, device="meta"), "lse must be float32"),
        ("lse", lambda: torch.empty(1, 4, 256), "one device"),
        ("do", lambda: torch.empty(1, 256, 4, D, dtype=torch.bfloat16), "one device"),
        ("o", lambda: torch.empty(1, 256, 4, D, dtype=torch.float16, device="meta"), "contiguous bfloat16"),
        ("sink", lambda: torch.empty(2, device="meta"), "sink must be a contiguous float32 tensor of shape"),
        ("sink", lambda: torch.empty(4), "one device"),
    ],
    ids=[
        "do_shape",
        "o_shape",
        "lse_seq_major",
        "lse_bf16",
        "lse_on_cpu",
        "do_on_cpu",
        "o_fp16",
        "sink_per_kv_head",
        "sink_on_cpu",
    ],
)
def test_backward_refuses_mismatched_tensors(monkeypatch, name, make, match):
    """flash_attn_bwd checks do / o / lse (and a sink, as flash_attn_fwd does) against q before
    launching anything: the kernels take every shape from q and k, so a smaller tensor would be
    read past its end."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    def forbidden(*args):
        raise AssertionError("launched despite a mismatched tensor")

    monkeypatch.setattr(interface, "_launch", forbidden)
    q, k, v = _meta(1, 256, 256, 4, 2)
    tensors = {
        "do": torch.empty_like(q),
        "o": torch.empty_like(q),
        "lse": torch.empty(1, 4, 256, device="meta"),
    }
    tensors[name] = make()
    sink = tensors.get("sink")
    with pytest.raises(ValueError, match=match):
        interface.flash_attn_bwd(tensors["do"], q, k, v, tensors["o"], tensors["lse"], causal=True, sink=sink)
    if sink is not None:
        with pytest.raises(ValueError, match=match):
            interface.flash_attn_fwd(q, k, v, causal=True, sink=sink)


# ---------------------------------------------------------------------------
# Launches and streams
# ---------------------------------------------------------------------------


@needs_flydsl
def test_compiled_launchers_are_cached_per_launcher_device_and_signature(monkeypatch):
    """_run_compiled, the launch path of every forward and backward kernel, with flyc.compile
    faked: the first launch per launcher, device and tensor (dtype, rank) compiles (and, in
    flydsl, launches), later ones go through the cached function; a compile-only build is
    never cached, and a failed compile is re-raised with the MLIR context it left open closed."""
    from primus_turbo.flydsl.attention.gfx1250 import flash_attn_utils as utils

    calls, mode = [], {"compile": "ok"}

    def compile(exe, *args):
        calls.append(("compile", exe))
        if mode["compile"] == "fail":
            utils.ir.Context().__enter__()  # as a failed flyc.compile leaves it
            raise RuntimeError("compile failed")
        if mode["compile"] == "compile_only":
            return None
        return lambda *args: calls.append(("cached", exe))

    monkeypatch.setattr(utils, "_COMPILED", {})
    monkeypatch.setattr(utils.flyc, "compile", compile)

    def run(exe, *args):
        calls.clear()
        utils._run_compiled(exe, *args)
        return calls[:]

    bf16 = torch.empty(2, 8, dtype=torch.bfloat16, device="meta")
    assert run("a", bf16, 3) == [("compile", "a")]
    assert run("a", torch.empty(4, 4, dtype=torch.bfloat16, device="meta"), 5) == [("cached", "a")]
    assert run("b", bf16, 3) == [("compile", "b")]
    on_cpu = torch.empty(2, 8, dtype=torch.bfloat16)
    fp32 = torch.empty(2, 8, device="meta")
    rank3 = torch.empty(2, 2, 8, dtype=torch.bfloat16, device="meta")
    for other in (on_cpu, fp32, rank3):  # another device, dtype, rank
        assert run("a", other, 3) == [("compile", "a")]
    mode["compile"] = "compile_only"
    assert run("c", bf16) == [("compile", "c")]
    assert run("c", bf16) == [("compile", "c")]
    mode["compile"] = "fail"
    with pytest.raises(RuntimeError, match="compile failed"):
        utils._run_compiled("d", bf16)
    assert utils.ir.Context.current is None
    mode["compile"] = "ok"
    assert run("d", bf16) == [("compile", "d")]
    assert run("d", bf16) == [("cached", "d")]


@needs_flydsl
def test_compiled_launchers_are_cached_per_constexpr_value(monkeypatch):
    """A launcher's fx.Constexpr arguments key _run_compiled's cache: the fused backward's
    launchers take the GQA group size as one, and a function compiled for one group size run
    on another group's tensors would address the wrong q heads (past the end for a larger one)."""
    import flydsl.expr as fx

    from primus_turbo.flydsl.attention.gfx1250 import flash_attn_bwd_fused_kernel as fused
    from primus_turbo.flydsl.attention.gfx1250 import flash_attn_utils as utils

    def launcher(x: torch.Tensor, n: int, group: fx.Constexpr[int], stream):
        pass

    class Exe:  # a flyc.jit launcher keeps the Python function in .func
        func = staticmethod(launcher)

    exe, calls = Exe(), []
    monkeypatch.setattr(utils, "_COMPILED", {})
    monkeypatch.setattr(utils, "_CONSTEXPR_POS", {})
    monkeypatch.setattr(
        utils.flyc,
        "compile",
        lambda e, *args: calls.append(("compile", args[2])) or (lambda *a: calls.append(("cached", a[2]))),
    )
    t = torch.empty(2, 8, dtype=torch.bfloat16, device="meta")
    for group, n, expect in (
        (2, 5, "compile"),
        (4, 5, "compile"),
        (2, 7, "cached"),
        (4, 9, "cached"),
        (8, 5, "compile"),
    ):
        calls.clear()
        utils._run_compiled(exe, t, n, group, None)
        assert calls == [(expect, group)], (group, n)
    # the real fused launchers declare the group as fx.Constexpr (position 20 / 22 of their arguments)
    assert utils._constexpr_values(fused.launch_dkdv_fused, list(range(22))) == (20,)
    assert utils._constexpr_values(fused.launch_dkdv_fused_sp, list(range(24))) == (22,)


@pytest.fixture
def tile_kernels_backward(monkeypatch):
    """The backward of the per-tile kernels (two-kernel or fused) at every size: what a causal problem below the
    sched backward's size, a non-causal one or one outside the sched backward's shape rules runs."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    monkeypatch.setattr(interface, "BWD_SCHED", False)


@pytest.fixture
def tile_kernels_forward(monkeypatch):
    """The forward of flash_attn_fwd_kernel's tilings at every size: what a non-causal problem or a causal one outside
    the sched forward's shape rules (seqlen_kv a multiple of 32 only) runs."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    monkeypatch.setattr(interface, "FWD_SCHED", False)


@needs_flydsl
@pytest.mark.parametrize(
    ("shape", "dkdv_chain", "dq_chain"),
    [
        ((4, 8192, 8192, 32, 8), ["dkdv"], ["dqg"]),
        ((1, 1024, 1024, 8, 2), ["dkdv_sp", "redsp"], ["dq_sp", "redsp_q"]),
        ((1, 512, 4096, 16, 16), ["dkdv"], ["dq_sp", "redsp_q"]),
        ((2, 2048, 2048, 32, 8), ["dkdv_sp", "redsp"], ["dqg"]),
        ((2, 1024, 1024, 64, 32), ["dkdv"], ["dqg"]),
    ],
    ids=["llama3.1-8b", "small_grid", "dkdv_unsplit", "dq_unsplit", "gqa2_unsplit"],
)
def test_backward_kernels_and_streams(monkeypatch, tile_kernels_backward, shape, dkdv_chain, dq_chain):
    """deterministic=True: flash_attn_bwd on meta tensors with the launches and streams faked, so
    no GPU kernel runs:
    k_delta_bshd on the caller's stream, the fork, the dK/dV chain on the caller's stream and
    the dQ chain on the side stream, then the join; no record_stream. The grid sizes pick each
    chain's kernels.

    Without record_stream, the side stream is safe only if every tensor its launches use is an
    input or was allocated (on the caller's stream) before the fork: a block allocated after
    the fork can be one that caller-stream work issued after the fork still uses, and the side
    stream does not wait for that work."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    b, sq, skv, hq, hkv = shape
    q, k, v = _meta(b, sq, skv, hq, hkv)
    lse = torch.empty(b, hq, sq, device="meta")
    events, allocated = [], []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(("wait", self.name, other.name))

    def logged(alloc):
        def wrapper(*args, **kwargs):
            t = alloc(*args, **kwargs)
            allocated.append(t)  # kept alive, so no later tensor can reuse its id
            events.append(("alloc", id(t)))
            return t

        return wrapper

    def launch(name, launcher, args):
        tensors = {id(a) for a in args if isinstance(a, torch.Tensor)}
        events.append(("launch", name, args[-1].name, tensors))

    caller = FakeStream("caller")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: FakeStream("side"))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: events.append(("record", s.name)))
    monkeypatch.setattr(torch, "empty", logged(torch.empty))
    monkeypatch.setattr(torch, "empty_like", logged(torch.empty_like))
    monkeypatch.setattr(interface, "_SIDE_STREAMS", {})
    monkeypatch.setattr(interface, "_launch", launch)
    dq, dk, dv = interface.flash_attn_bwd(q, q, k, v, q, lse, causal=True, deterministic=True)
    assert [e[:3] for e in events if e[0] != "alloc"] == [
        ("launch", "delta", "caller"),
        ("wait", "side", "caller"),
        *[("launch", name, "caller") for name in dkdv_chain],
        *[("launch", name, "side") for name in dq_chain],
        ("wait", "caller", "side"),
    ]
    fork = events.index(("wait", "side", "caller"))
    before_fork = {id(t) for t in (q, k, v, lse)} | {e[1] for e in events[:fork] if e[0] == "alloc"}
    for e in events:
        if e[0] == "launch" and e[2] == "side":
            assert e[3] <= before_fork, f"{e[1]} on the side stream uses a tensor allocated after the fork"
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)
    assert dq.dtype == dk.dtype == dv.dtype == torch.bfloat16

    def no_memory(*args):
        raise RuntimeError("the sink's reduction cannot allocate")

    # with a sink, its gradient is reduced between the dQ chain's launches and the join, which a raise must not skip
    monkeypatch.setattr(interface, "_dsink", no_memory)
    events.clear()
    with pytest.raises(RuntimeError, match="cannot allocate"):
        sink = torch.empty(hq, device="meta")
        interface.flash_attn_bwd(q, q, k, v, q, lse, causal=True, deterministic=True, sink=sink)
    assert events[-1] == ("wait", "caller", "side")


# ---------------------------------------------------------------------------
# Numerics (gfx1250)
# ---------------------------------------------------------------------------


def _inputs(b, sq, skv, hq, hkv, d=D, layout="bshd", seed=0):
    """[b, s, h, d]-shaped bf16 tensors whose bytes are in ``layout`` order."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def make(s, h):
        if layout == "bshd":
            t = torch.randn(b, s, h, d, generator=g)
        elif layout == "sbhd":
            t = torch.randn(s, b, h, d, generator=g).permute(1, 0, 2, 3)
        else:  # bhsd
            t = torch.randn(b, h, s, d, generator=g).transpose(1, 2)
        return t.to(torch.bfloat16)

    return make(sq, hq), make(skv, hkv), make(skv, hkv), make(sq, hq)


def _reference(q, k, v, dout, causal, window_left=-1, sink=None, scale=None):
    """fp32 attention and its gradients on the CPU; bottom-right causal, with a sliding window of
    ``window_left`` keys left of the diagonal when >= 0; returns lse too. ``sink``: one logit per
    q head that joins every softmax with no value row; its gradient is then returned last."""
    q, k, v = (t.detach().float().requires_grad_() for t in (q, k, v))
    sq, skv, g = q.shape[1], k.shape[1], q.shape[2] // k.shape[2]
    s = torch.einsum("bqhd,bkhd->bhqk", q, k.repeat_interleave(g, 2))
    s = s / math.sqrt(q.shape[-1]) if scale is None else s * scale
    if causal:
        mask = torch.ones(sq, skv, dtype=torch.bool).triu(skv - sq + 1)
        if window_left >= 0:
            mask |= torch.ones(sq, skv, dtype=torch.bool).tril(skv - sq - window_left - 1)
        s = s.masked_fill(mask, float("-inf"))
    if sink is not None:
        sink = sink.detach().float().requires_grad_()
        s = torch.cat([s, sink.view(1, -1, 1, 1).expand(*s.shape[:3], 1)], -1)
    lse = torch.logsumexp(s, -1)
    out = torch.einsum("bhqk,bkhd->bqhd", s.softmax(-1)[..., :skv], v.repeat_interleave(g, 2))
    out.backward(dout.float())
    grads = (q.grad, k.grad, v.grad) if sink is None else (q.grad, k.grad, v.grad, sink.grad)
    return (out.detach(), lse.detach(), *grads)


@contextlib.contextmanager
def _pinned_flydsl():
    """Pin FLYDSL, so a refusal raises instead of quietly running another backend."""
    GlobalBackendManager.set_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        yield
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)


def _run(q, k, v, dout, causal, **kwargs):
    q, k, v = (t.to("cuda").requires_grad_() for t in (q, k, v))
    sink = kwargs.get("sink")
    if sink is not None:
        kwargs["sink"] = sink = sink.to("cuda").requires_grad_()
    with _pinned_flydsl():
        out, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True, **kwargs)
    out.backward(dout.to("cuda"))
    grads = (q.grad, k.grad, v.grad) if sink is None else (q.grad, k.grad, v.grad, sink.grad)
    return (out, lse, *grads)


def _check(got, ref, min_db=40.0):
    assert len(got) == len(ref)
    for name, x, r in zip(("out", "lse", "dq", "dk", "dv", "dsink"), got, ref):
        assert x.shape == r.shape, (name, x.shape, r.shape)
        x = x.float().cpu()
        assert torch.isfinite(x).all(), f"{name} has non-finite values"
        snr = compute_snr(r, x)
        assert snr > min_db, f"{name}: {snr:.1f} dB"


@needs_flydsl
@pytest.mark.parametrize(
    ("shape", "causal", "deterministic", "window_left", "chain"),
    [
        ((4, 8192, 8192, 32, 8), True, False, -1, ["delta", "dkdv_fused", "dq_cvt"]),
        ((1, 1024, 1024, 8, 2), True, False, -1, ["delta", "dkdv_fused_sp", "redsp", "dq_cvt"]),
        ((1, 512, 4096, 16, 16), True, False, -1, ["delta", "dkdv_fused", "dq_cvt"]),
        ((4, 8192, 8192, 32, 8), False, False, -1, None),
        ((1, 1024, 1088, 8, 2), True, False, -1, None),
        ((4, 8192, 8192, 32, 8), True, True, -1, None),
        ((1, 4096, 4096, 128, 16, 64), True, False, -1, None),
        ((4, 8192, 8192, 32, 8), True, False, 2047, None),
        ((4, 8192, 8192, 32, 8), True, False, 8191, ["delta", "dkdv_fused", "dq_cvt"]),
    ],
    ids=[
        "llama3.1-8b",
        "small_grid",
        "sq_lt_skv",
        "non_causal",
        "skv_not_x128",
        "deterministic",
        "head_dim_64",
        "sliding_window",
        "window_covering_every_key",
    ],
)
def test_fused_backward_launch_plan(
    monkeypatch, tile_kernels_forward, tile_kernels_backward, shape, causal, deterministic, window_left, chain
):
    """Which calls take the fused backward (dQ inside the dK/dV kernel, fp32 dQ atomics): causal, head dim 128,
    no sliding window (one that covers every key is none), Skv a multiple of 128 (Sq is always one of 64 here) and
    not deterministic. Its launches all go to the caller's stream, in order; chain None means the two-kernel path
    (it forks a side stream), whose launchers get the head dim and the window mode as fx.Constexpr arguments."""
    from primus_turbo.flydsl.attention.gfx1250 import flash_attn_utils as utils
    from primus_turbo.flydsl.attention.gfx1250 import interface

    q, k, v = _meta(*shape)
    b, sq, hq, d = q.shape
    lse = torch.empty(b, hq, sq, device="meta")
    launches = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            pass

    caller = FakeStream("caller")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: FakeStream("side"))
    monkeypatch.setattr(interface, "_SIDE_STREAMS", {})
    monkeypatch.setattr(
        interface, "_launch", lambda name, launcher, args: launches.append((name, launcher, args))
    )
    dq, dk, dv = interface.flash_attn_bwd(
        q, q, k, v, q, lse, causal=causal, deterministic=deterministic, window_left=window_left
    )
    if chain is None:
        assert not {"dkdv_fused", "dkdv_fused_sp", "dq_cvt"} & {name for name, _, _ in launches}
        # the dK/dV and the dQ launch end in (wl, head dim, window mode, stream)
        tail = (max(window_left, 0), d, int(window_left >= 0))
        kernels = [(exe, args) for name, exe, args in launches if name in ("dkdv", "dkdv_sp", "dqg", "dq_sp")]
        assert len(kernels) == 2
        for exe, args in kernels:
            assert args[-4:-1] == tail and utils._constexpr_values(exe, args) == tail[1:]
    else:
        assert [(name, args[-1].name) for name, _, args in launches] == [(name, "caller") for name in chain]
    # the forward gets the same effective window: none for one that covers every key
    seen = {}
    monkeypatch.setattr(interface, "_num_cu", lambda device: 256)
    monkeypatch.setattr(
        interface._fwd, "flash_attn_fwd", lambda q, k, v, tiling, **kwargs: seen.update(kwargs)
    )
    interface.flash_attn_fwd(q, k, v, causal=causal, window_left=window_left)
    assert seen["window_left"] == (-1 if chain else window_left)
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)
    assert dq.dtype == dk.dtype == dv.dtype == torch.bfloat16


# (b, sq, skv, hq, hkv) of test_matches_reference, causal and not. Together they reach both
# forward tilings at every GQA ratio and every backward path, which
# test_numeric_shapes_reach_every_kernel_variant checks without a GPU kernel.
_NUMERIC_SHAPES = {
    "toy": (1, 128, 128, 2, 1),
    "gqa4": (2, 256, 256, 8, 2),
    "mha": (1, 512, 512, 4, 4),
    "sq_lt_skv": (1, 256, 512, 8, 2),
    "gqa16": (2, 256, 256, 16, 1),
    "gqa8_small_grid": (1, 256, 256, 64, 8),
    "llama_heads_small_grid": (1, 1024, 1024, 32, 8),
    "llama_heads_large_grid": (2, 2048, 2048, 32, 8),
    "gqa2_large_grid": (2, 1024, 1024, 64, 32),
    "gqa8_large_grid": (1, 2048, 2048, 64, 8),
    "gqa16_large_grid": (1, 1024, 1024, 128, 8),
    "dkdv_unsplit": (1, 512, 4096, 16, 16),
    "both_unsplit": (1, 1024, 1024, 128, 128),
}


@needs_flydsl
def test_numeric_shapes_reach_every_kernel_variant(monkeypatch, tile_kernels_forward, tile_kernels_backward):
    """The shapes of test_matches_reference reach both forward tilings at every GQA ratio (the
    tiling picked for a device of 256 CUs), split and unsplit dK/dV, split and grouped dQ, and
    the fused backward split and unsplit.
    Checked with the kernels and streams faked, so no GPU kernel runs."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    class Stream:
        def wait_stream(self, other):
            pass

    forward, backward = set(), set()

    def fwd(q, k, v, tiling, **kwargs):
        forward.add((tiling.kernel_name, q.shape[2] // k.shape[2]))

    monkeypatch.setattr(interface, "_num_cu", lambda device: 256)
    monkeypatch.setattr(interface._fwd, "flash_attn_fwd", fwd)
    monkeypatch.setattr(interface, "_launch", lambda name, launcher, args: backward.add(name))
    monkeypatch.setattr(interface, "_SIDE_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: Stream())
    for b, sq, skv, hq, hkv in _NUMERIC_SHAPES.values():
        q, k, v = _meta(b, sq, skv, hq, hkv)
        interface.flash_attn_fwd(q, k, v, causal=True)
        for deterministic in (True, False):
            lse = torch.empty(b, hq, sq, device="meta")
            interface.flash_attn_bwd(q, q, k, v, q, lse, causal=True, deterministic=deterministic)
    tilings = (interface._fwd.DEFAULT, interface._fwd.SMALL_GRID)
    assert forward == {(t.kernel_name, g) for t in tilings for g in interface.GQA_RATIOS}
    assert backward == {
        "delta",
        "dkdv",
        "dkdv_sp",
        "redsp",
        "dqg",
        "dq_sp",
        "redsp_q",
        "dkdv_fused",
        "dkdv_fused_sp",
        "dq_cvt",
    }


@needs_gfx1250
@pytest.mark.parametrize("shape", list(_NUMERIC_SHAPES.values()), ids=list(_NUMERIC_SHAPES))
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("deterministic", [False, True], ids=["fast", "deterministic"])
def test_matches_reference(tile_kernels_forward, tile_kernels_backward, shape, causal, deterministic):
    """Covers both forward variants (grid below / above the CU count) at every GQA ratio and the
    backward's split-K (small grids), grouped dQ (large grids) and unsplit dK/dV (dkdv_unsplit,
    whose Skv/32 * Hkv * B = 2048 kv tiles fill the machine twice; gqa2_large_grid) paths.
    both_unsplit and gqa2_large_grid run k_dkdv and k_dqg concurrently on two streams, the
    combination of the Llama-3.1-8B training shape. Causal calls run twice: the default takes
    the fused backward wherever the shape allows it, deterministic=True the two-kernel one."""
    if deterministic and not causal:
        pytest.skip("non-causal calls take the two-kernel backward either way")
    q, k, v, dout = _inputs(*shape)
    _check(_run(q, k, v, dout, causal, deterministic=deterministic), _reference(q, k, v, dout, causal))


@needs_gfx1250
@pytest.mark.parametrize(
    ("shape", "d", "causal", "window_left"),
    [
        ("llama_heads_small_grid", 64, True, -1),
        ("both_unsplit", 64, True, -1),
        ("gqa16", 64, False, -1),
        ("llama_heads_small_grid", 64, True, 31),
        ("both_unsplit", 64, True, 500),
        ("sq_lt_skv", 64, True, 100),
        ("llama_heads_small_grid", 128, True, 100),
        ("both_unsplit", 128, True, 20),
    ],
)
def test_matches_reference_at_head_dim_64_and_with_a_sliding_window(shape, d, causal, window_left):
    """Head dim 64 and the causal sliding window (window_size (window_left, 0)) on the split-K
    kernels of a small grid (SMALL_GRID forward, k_dkdv_sp, k_dq_sp) and the unsplit ones of a
    large grid (DEFAULT forward, k_dkdv, k_dqg): windows narrower than a tile (every tile they
    touch runs masked), windows wide enough to leave unmasked tiles inside the band, and Sq < Skv
    (the last kv tiles are in no query's window)."""
    q, k, v, dout = _inputs(*_NUMERIC_SHAPES[shape], d=d)
    window_size = (window_left, 0) if window_left >= 0 else (-1, -1)
    got = _run(q, k, v, dout, causal, window_size=window_size)
    _check(got, _reference(q, k, v, dout, causal, window_left))


@needs_gfx1250
@pytest.mark.parametrize(
    ("shape", "d", "causal", "window_left", "layout", "sched"),
    [
        ("gqa8_small_grid", 64, True, -1, "bshd", False),
        ("gqa8_large_grid", 64, True, 128, "bshd", False),
        ("gqa4", 64, True, 100, "sbhd", False),
        ("llama_heads_large_grid", 128, True, -1, "bshd", False),
        ("gqa4", 128, True, -1, "bshd", True),
        ("gqa16", 128, False, -1, "bshd", False),
    ],
    ids=["d64_small_grid", "d64_sliding", "d64_sliding_folded", "d128_fused", "d128_sched", "d128_full"],
)
def test_matches_reference_with_a_sink(monkeypatch, shape, d, causal, window_left, layout, sched):
    """An attention sink, one logit per q head from far below the scores to far above them (so the
    running max leads some rows' softmax and the sink others'): O, lse, dq / dk / dv and the
    sink's own gradient on every forward tiling and backward path (two-kernel, fused, sched), with
    the batch folded into the heads (the sink repeated per batch, its gradient summed), with the
    sliding window and without a mask. At a softmax_scale of 0, or below fp32's range, the sched
    backward's row constant cannot hold the sink's gradient: such a call takes another path."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    # the sched backward at this size, or never: which of the two a size takes follows the device's CU count
    if sched:
        monkeypatch.setattr(interface, "SCHED_MIN_ITEMS_PER_CU", 0)
    else:
        monkeypatch.setattr(interface, "BWD_SCHED", False)
    q, k, v, dout = _inputs(*_NUMERIC_SHAPES[shape], d=d, layout=layout)
    sink = torch.linspace(-6.0, 6.0, q.shape[2])
    window_size = (window_left, 0) if window_left >= 0 else (-1, -1)
    got = _run(q, k, v, dout, causal, window_size=window_size, sink=sink)
    _check(got, _reference(q, k, v, dout, causal, window_left, sink))
    if sched:
        assert not interface._sched._NO_ROOM, "no memory for a dS scratch: another backward ran instead"
    for scale in (0.0, 1e-39) if sched else ():
        got = _run(q, k, v, dout, causal, window_size=window_size, sink=sink, softmax_scale=scale)
        ref = _reference(q, k, v, dout, causal, window_left, sink, scale=scale)
        assert all(torch.isfinite(x).all() for x in got)
        assert compute_snr(ref[-1], got[-1].cpu()) > 40.0


@needs_gfx1250
def test_matches_reference_with_more_queries_than_keys():
    """Non-causal sq > skv, which the gate accepts (causal refuses it: the first sq - skv
    queries would see no key)."""
    q, k, v, dout = _inputs(1, 512, 256, 8, 2)
    _check(_run(q, k, v, dout, False), _reference(q, k, v, dout, False))


@needs_gfx1250
@pytest.mark.parametrize("layout", ["sbhd", "bhsd"])
def test_matches_reference_in_other_byte_orders(layout):
    q, k, v, dout = _inputs(2, 256, 256, 8, 2, layout=layout)
    _check(_run(q, k, v, dout, True), _reference(q, k, v, dout, True))


@needs_gfx1250
def test_explicit_softmax_scale():
    """The scale is a runtime argument, not baked in: scale c on q equals 1/sqrt(D) on
    q * c * sqrt(D), whose dq is the true dq divided by c * sqrt(D)."""
    c = 0.05 * math.sqrt(D)
    q, k, v, dout = _inputs(1, 256, 256, 4, 2)
    got = _run(q, k, v, dout, True, softmax_scale=0.05)
    out, lse, dq, dk, dv = _reference(q.float() * c, k, v, dout, True)
    _check(got, (out, lse, dq * c, dk, dv))


@needs_gfx1250
@pytest.mark.deterministic
@pytest.mark.parametrize(("d", "window_size"), [(128, (-1, -1)), (64, (300, 0))], ids=["d128", "d64_sliding"])
def test_backward_is_deterministic(d, window_size):
    q, k, v, dout = _inputs(2, 1024, 1024, 32, 8, d=d)
    first = _run(q, k, v, dout, True, deterministic=True, window_size=window_size)
    for _ in range(3):
        again = _run(q, k, v, dout, True, deterministic=True, window_size=window_size)
        for a, b in zip(first, again):
            assert torch.equal(a, b)


@needs_gfx1250
@pytest.mark.parametrize("shape", [(2, 1024, 1024, 32, 8), (2, 4096, 4096, 32, 8)], ids=["split", "unsplit"])
def test_fused_backward_repeats(tile_kernels_backward, shape):
    """The fused backward sums dQ with fp32 atomics in no fixed order: out, lse, dK and dV are
    still bitwise reproducible, dQ to rounding only."""
    q, k, v, dout = _inputs(*shape)
    first = _run(q, k, v, dout, True)
    for _ in range(3):
        again = _run(q, k, v, dout, True)
        for name, a, b in zip(("out", "lse", "dq", "dk", "dv"), first, again):
            if name == "dq":
                assert compute_snr(a.float().cpu(), b.float().cpu()) > 70.0
            else:
                assert torch.equal(a, b), name


@needs_gfx1250
def test_runs_on_a_side_stream():
    q, k, v, dout = _inputs(1, 256, 256, 4, 2)
    ref = _reference(q, k, v, dout, True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        got = _run(q, k, v, dout, True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    _check(got, ref)


@needs_gfx1250
def test_torch_compile_fullgraph():
    q, k, v, dout = _inputs(1, 256, 256, 4, 2)
    ref = _reference(q, k, v, dout, True)

    @torch.compile(fullgraph=True)
    def fn(q, k, v):
        return flash_attn_func(q, k, v, causal=True, return_lse=True)

    q_, k_, v_ = (t.to("cuda").requires_grad_() for t in (q, k, v))
    with _pinned_flydsl():
        out, lse = fn(q_, k_, v_)
    out.backward(dout.to("cuda"))
    _check((out, lse, q_.grad, k_.grad, v_.grad), ref)


# ---------------------------------------------------------------------------
# The forward on generated tile schedules (interface._sched_fwd)
# ---------------------------------------------------------------------------
@needs_flydsl
@pytest.mark.parametrize(
    ("shape", "causal", "taken", "grid"),
    [
        ((4, 8192, 8192, 32, 8), True, True, (256, 32)),  # persistent workgroups, one per CU
        ((1, 2048, 2048, 32, 8), True, True, (0, 8)),  # an odd number of steps: one workgroup per q block
        ((1, 448, 448, 16, 1), True, True, (0, 2)),  # not whole q blocks
        ((1, 256, 512, 8, 2), True, True, (0, 1)),  # seqlen_q < seqlen_kv
        ((1, 128, 128, 2, 1), True, True, (0, 1)),  # no size rule
        ((4, 8192, 8192, 32, 8), False, False, None),
        ((1, 256, 288, 8, 2), True, False, None),  # seqlen_kv not a multiple of 64
    ],
    ids=["llama3.1-8b", "odd_steps", "seq_448", "sq_lt_skv", "toy", "non_causal", "skv_x32"],
)
def test_sched_forward_dispatch(monkeypatch, shape, causal, taken, grid):
    """Which calls take the sched forward (every causal one inside its shape rules), with which launch grid
    (workgroups of the persistent schedule or 0, q blocks) on a device of 256 CUs."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    b, sq, skv, hq, hkv = shape
    q, k, v = _meta(b, sq, skv, hq, hkv)
    calls = []
    monkeypatch.setattr(interface, "_num_cu", lambda device: 256)
    monkeypatch.setattr(interface._fwd, "flash_attn_fwd", lambda *a, **kw: calls.append("tile"))
    monkeypatch.setattr(interface._sched_fwd, "flash_attn_fwd", lambda *a, **kw: calls.append("sched"))
    interface.flash_attn_fwd(q, k, v, causal=causal)
    assert calls == ["sched" if taken else "tile"]
    if taken:
        assert interface._sched_fwd.launch_grid(q, k) == grid


@needs_gfx1250
@pytest.mark.parametrize(
    "shape", [(2, 1024, 1024, 64, 32), (1, 1024, 1024, 32, 8)], ids=["persistent_grid", "block_per_workgroup"]
)
def test_sched_forward_matches_reference(shape):
    """The default dispatch of two grids the sched backward's cases do not reach: persistent workgroups (with the
    sched backward) and one workgroup per q block over several q blocks (with the per-tile backward kernels);
    against the fp32 reference, out and lse bitwise the same when repeated."""
    q, k, v, dout = _inputs(*shape)
    first = _run(q, k, v, dout, True)
    _check(first, _reference(q, k, v, dout, True))
    for name, a, b in zip(("out", "lse"), first, _run(q, k, v, dout, True)):
        assert torch.equal(a, b), f"{name} differs between two runs"


# ---------------------------------------------------------------------------
# The backward on generated tile schedules (interface._sched)
# ---------------------------------------------------------------------------
def _sched_backward_on_host(monkeypatch):
    """(interface, events, log): the backward's launches on meta tensors are recorded instead of issued, ("tile",
    name) for the per-tile kernels, (launcher, stream name) for the sched backward, ("wait", stream, other) for a
    join; the warnings of both hosts go to ``log``."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    sched = interface._sched
    events, log = [], _LogRecorder()

    class FakeStream:
        cuda_stream = 0

        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(("wait", self.name, other.name))

    caller = FakeStream("caller")
    monkeypatch.setattr(interface, "_num_cu", lambda device: 256)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: FakeStream("side"))
    monkeypatch.setattr(interface, "_SIDE_STREAMS", {})
    monkeypatch.setattr(sched, "_SIDE_STREAMS", {})
    monkeypatch.setattr(sched, "_NO_ROOM", {})
    monkeypatch.setattr(sched, "_REFUSED", {})
    monkeypatch.setattr(interface, "logger", log)
    monkeypatch.setattr(sched, "logger", log)
    monkeypatch.setattr(interface, "_launch", lambda name, launcher, args: events.append(("tile", name)))
    monkeypatch.setattr(
        sched, "_launch", lambda launcher, args: events.append((launcher.func.__name__, args[-1].name))
    )
    monkeypatch.setattr(sched._items, "item_table", lambda *a: (torch.empty(1, device="meta"), 256, 2))
    return interface, events, log


class _Held:
    """``nbytes`` of device memory, counted in ``mem.own`` until what holds this object is collected."""

    def __init__(self, mem, nbytes):
        self.mem, self.nbytes = mem, nbytes
        mem.own += nbytes

    def __del__(self):
        self.mem.own -= self.nbytes


def _sched_host_memory(monkeypatch, sched, held, room):
    """The device memory of the sched backward on meta tensors, as sched._in_use and sched._alloc_scratch see it:
    the process holds ``mem.held`` bytes, and on top the buffers and the dS scratch of a backward for as long as
    something refers to them (the backward's frames; the traceback of an error while it is handled); a dS scratch
    finds memory up to ``mem.room`` bytes; ``mem.asked`` lists the scratch sizes asked for."""
    mem = types.SimpleNamespace(held=held, room=room, own=0, asked=[])
    delta_launch, alloc = sched._delta_launch, sched._alloc_scratch

    def buffers(*args):
        launch, bufs = delta_launch(*args)
        bufs[0].held = _Held(mem, sum(t.numel() * t.element_size() for t in bufs))
        return launch, bufs

    def scratch(nbytes, device):
        mem.asked.append(nbytes)
        if nbytes > mem.room:
            raise torch.cuda.OutOfMemoryError(f"no memory for {nbytes} bytes")
        ds = alloc(nbytes, device)
        ds.held = _Held(mem, nbytes)
        return ds

    monkeypatch.setattr(sched, "_in_use", lambda device: mem.held + mem.own)
    monkeypatch.setattr(sched, "_delta_launch", buffers)
    monkeypatch.setattr(sched, "_alloc_scratch", scratch)
    return mem


def _sched_launches(interface, events, shape, deterministic=False):
    """The launches of one backward on meta tensors of ``shape``, in order: the sched backward's by launcher name,
    the per-tile kernels' by kernel name."""
    b, sq, skv, hq, hkv = shape
    q, k, v = _meta(b, sq, skv, hq, hkv)
    lse = torch.empty(b, hq, sq, device="meta")
    events.clear()
    dq, dk, dv = interface.flash_attn_bwd(q, q, k, v, q, lse, deterministic=deterministic)
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)
    return [e[1] if e[0] == "tile" else e[0] for e in events if e[0] != "wait"]


def _sched_plans(interface, shape):
    """The chunk plans interface.flash_attn_bwd gives the sched backward for a causal call of ``shape``."""
    return interface._sched_plans(*shape, D, True, -1, torch.device("meta"))


_LLAMA = (4, 8192, 8192, 32, 8)
# the per-tile kernels of _LLAMA: the fused backward, and the two-kernel one of a deterministic call
_PER_TILE = {False: ["delta", "dkdv_fused", "dq_cvt"], True: ["delta", "dkdv", "dqg"]}
_SCHED_CHUNK = ["launch_dkdv", "launch_dqds"]


@needs_flydsl
@pytest.mark.parametrize(
    ("shape", "causal", "taken"),
    [
        ((4, 8192, 8192, 32, 8), True, True),  # 4 * 8 * 43 kv blocks on 256 CUs
        ((2, 1024, 1024, 64, 32), True, True),
        ((2, 2048, 2048, 32, 8), True, False),  # 176 kv blocks: under one per CU
        ((4, 8192, 8192, 32, 8), False, False),
        ((4, 8192, 8224, 32, 8), True, False),  # seqlen_kv not a multiple of 64
    ],
    ids=["llama3.1-8b", "gqa2", "small", "non_causal", "skv_x32"],
)
def test_sched_backward_launch_plan(monkeypatch, shape, causal, taken):
    """Which calls take the sched backward (never a deterministic one: the kernels it runs must not depend on the
    memory the device has left), and its launches: k_delta_bshd, then k_dkdv and k_dqds per chunk of kv heads within
    the scratch budget (meta tensors: all on the caller's stream; on a device the chunks alternate between it and a
    side stream)."""
    interface, events, log = _sched_backward_on_host(monkeypatch)
    sched = interface._sched
    b, sq, skv, hq, hkv = shape
    q, k, v = _meta(b, sq, skv, hq, hkv)
    lse = torch.empty(b, hq, sq, device="meta")
    for deterministic in (False, True):
        events.clear()
        dq, dk, dv = interface.flash_attn_bwd(q, q, k, v, q, lse, causal=causal, deterministic=deterministic)
        assert (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)
        if not taken or deterministic:
            assert events and all(e[0] in ("tile", "wait") for e in events)
            continue
        chunks = -(-hkv // sched.ds_chunkings(b, sq, skv, hq, hkv, 5120 << 20)[0][0])
        assert events == [("launch_delta", "caller")] + chunks * [
            ("launch_dkdv", "caller"),
            ("launch_dqds", "caller"),
        ]


@needs_flydsl
def test_sched_backward_with_a_sink(monkeypatch):
    """A sink leaves the backward's dispatch alone, and its gradient comes from the row constant of the path taken:
    the sched backward's ND = -softmax_scale * rowsum(dO * O), fp32, with weight 1 / softmax_scale. At a scale ND
    cannot hold the gradient at (0, or below fp32's range) the per-tile kernels take the call, with their delta."""
    interface, events, _ = _sched_backward_on_host(monkeypatch)
    b, sq, _, hq, _ = _LLAMA
    q, k, v = _meta(*_LLAMA)
    lse, sink = torch.empty(b, hq, sq, device="meta"), torch.empty(hq, device="meta")
    weights, dsink = [], interface._dsink
    monkeypatch.setattr(interface, "_dsink", lambda *a: weights.append(a[3]) or dsink(*a))
    for scale, taken in ((0.125, True), (0.0, False), (1e-39, False)):
        events.clear()
        grads = interface.flash_attn_bwd(q, q, k, v, q, lse, softmax_scale=scale, sink=sink)
        assert [g.shape for g in grads] == [q.shape, k.shape, v.shape, sink.shape]
        assert (("launch_dkdv", "caller") in events) == taken and (("tile", "dkdv_fused") in events) != taken
    assert weights == [8.0, -1.0, -1.0]


@needs_flydsl
def test_sched_backward_without_scratch_memory(monkeypatch):
    """No memory for the dS scratch of any plan: the call keeps the dispatch it had (the fused backward), and so do
    the next calls while the process holds as much memory, without another try; a smaller problem still takes the
    sched backward, and the same one again once the process holds less by the margin."""
    interface, events, log = _sched_backward_on_host(monkeypatch)
    sched = interface._sched
    held = 8 << 30
    mem = _sched_host_memory(monkeypatch, sched, held, room=0)
    own = sched._own_bytes(*_LLAMA)
    plans = [nbytes for _, _, nbytes in _sched_plans(interface, _LLAMA)]
    least = plans[-1]
    assert len(plans) == 2 and least == 2 * sched.ds_scratch_bytes(4, 8192, 8192, 4)

    # every plan is asked for once; k_delta_bshd went out before
    assert _sched_launches(interface, events, _LLAMA) == ["launch_delta"] + _PER_TILE[False]
    assert mem.asked == plans
    assert sched._NO_ROOM == {torch.device("meta"): held + own + least}
    assert _sched_launches(interface, events, _LLAMA) == _PER_TILE[False]
    assert mem.asked == plans and sched._REFUSED == {torch.device("meta"): 1}

    mem.room = 1 << 40
    small = (2, 1024, 1024, 64, 32)
    assert _sched_launches(interface, events, small) == ["launch_delta"] + _SCHED_CHUNK
    assert mem.asked == plans + [sched.ds_chunkings(*small, 5120 << 20)[0][2]]
    mem.held = held - sched._margin(least) + 1
    assert _sched_launches(interface, events, _LLAMA) == _PER_TILE[False]
    mem.held = held - sched._margin(least)
    # the larger plan would still pass the record: one kv head per chunk, two in flight
    assert _sched_launches(interface, events, _LLAMA) == ["launch_delta"] + 8 * _SCHED_CHUNK
    assert mem.asked[-1] == least and len(mem.asked) == len(plans) + 2
    fell_back = [msg for msg, _ in log.warnings if "as the kernels see the call" in msg]
    assert len(fell_back) == 3 and "torch.OutOfMemoryError" in fell_back[0]
    assert all(once for _, once in log.warnings)


@needs_flydsl
def test_sched_backward_leaves_deterministic_calls_alone(monkeypatch):
    """A deterministic call runs the two-kernel backward whatever memory the device has: no scratch is asked for, no
    record made or read."""
    interface, events, log = _sched_backward_on_host(monkeypatch)
    sched = interface._sched
    mem = _sched_host_memory(monkeypatch, sched, held=8 << 30, room=1 << 40)
    assert _sched_launches(interface, events, _LLAMA, deterministic=True) == _PER_TILE[True]
    mem.room = 0
    assert _sched_launches(interface, events, _LLAMA) == ["launch_delta"] + _PER_TILE[False]
    refused = dict(sched._REFUSED)
    assert _sched_launches(interface, events, _LLAMA, deterministic=True) == _PER_TILE[True]
    assert len(mem.asked) == 2 and sched._REFUSED == refused


@needs_flydsl
def test_sched_backward_takes_smaller_chunks_without_memory(monkeypatch):
    """A plan whose dS scratch finds no memory gives way to the next smaller one, on the sched kernels. The next
    calls do not ask for the plan that failed, until the record has kept RETRY_AFTER plans from being tried or the
    process holds less by the plan's margin."""
    interface, events, log = _sched_backward_on_host(monkeypatch)
    sched = interface._sched
    dev, held = torch.device("meta"), 8 << 30
    mem = _sched_host_memory(monkeypatch, sched, held, room=3 << 30)
    monkeypatch.setattr(sched, "RETRY_AFTER", 2)
    own = sched._own_bytes(*_LLAMA)
    plans = _sched_plans(interface, _LLAMA)
    (large, small), record = (nbytes for _, _, nbytes in plans), held + own + plans[0][2]
    assert large > mem.room > small and plans[1][:2] == (1, 2)
    smaller, whole = ["launch_delta"] + 8 * _SCHED_CHUNK, ["launch_delta"] + 4 * _SCHED_CHUNK

    assert _sched_launches(interface, events, _LLAMA) == smaller
    assert mem.asked == [large, small] and sched._NO_ROOM == {dev: record} and not sched._REFUSED
    for refused in (1, 2):  # the plan that failed is passed over
        assert _sched_launches(interface, events, _LLAMA) == smaller
        assert mem.asked == [large, small] + refused * [small] and sched._REFUSED == {dev: refused}
    assert _sched_launches(interface, events, _LLAMA) == smaller  # tried again: it fails again
    assert mem.asked[-2:] == [large, small] and len(mem.asked) == 6
    assert sched._NO_ROOM == {dev: record} and not sched._REFUSED
    assert [msg for msg, _ in log.warnings] == 2 * [
        f"attention backward: no memory on meta for a {large}-byte dS scratch and its item tables; "
        "smaller head chunks are tried"
    ]

    mem.room = 1 << 40  # the record is a total, not a size: the plan is back once the process holds less
    mem.held = held - sched._margin(large) + 1
    assert _sched_launches(interface, events, _LLAMA) == smaller and mem.asked[-1] == small
    mem.held = held - sched._margin(large)
    assert _sched_launches(interface, events, _LLAMA) == whole and mem.asked[-1] == large
    assert sched._NO_ROOM == {dev: record}


@needs_flydsl
@pytest.mark.parametrize("failing", ["buffers", "tables", "tables_of_the_first_plan"])
def test_sched_backward_without_memory_for_its_buffers_or_tables(monkeypatch, failing):
    """torch.OutOfMemoryError from the sched backward's own buffers, or from the item tables of every plan, ends
    like one from the scratch: the per-tile kernels run, and the next call is not tried. The record is made of what
    the process holds once the failed backward's buffers are gone. Tables that fail for the first plan only leave
    the call to the next plan, with that plan's scratch out of the recorded level."""
    interface, events, log = _sched_backward_on_host(monkeypatch)
    sched = interface._sched
    mem = _sched_host_memory(monkeypatch, sched, held=8 << 30, room=1 << 40)
    own = sched._own_bytes(*_LLAMA)
    plans = _sched_plans(interface, _LLAMA)
    tried, table = [], sched._items.item_table

    def no_buffers(*args):
        tried.append("buffers")
        got = _Held(mem, 64 << 20)  # what the backward holds when a buffer of its own finds no memory
        raise torch.cuda.OutOfMemoryError(f"no memory for the buffers after the first {got.nbytes} bytes")

    def no_tables(b, sq, skv, hq, hkv, h0, hc, ncu, device):
        tried.append(hc)
        if failing == "tables" or hc == plans[0][0]:
            raise torch.cuda.OutOfMemoryError("no memory for a table")
        return table(b, sq, skv, hq, hkv, h0, hc, ncu, device)

    if failing == "buffers":
        monkeypatch.setattr(sched, "_delta_launch", no_buffers)
    else:
        monkeypatch.setattr(sched._items, "item_table", no_tables)
    first = _sched_launches(interface, events, _LLAMA)
    assert mem.own == 0
    if failing == "tables_of_the_first_plan":
        assert first == ["launch_delta"] + 8 * _SCHED_CHUNK
        assert mem.asked == [plans[0][2], plans[1][2]] and tried == [plans[0][0]] + 8 * [plans[1][0]]
        assert sched._NO_ROOM == {torch.device("meta"): mem.held + own + plans[0][2]}
        return
    assert first == (["launch_delta"] if failing == "tables" else []) + _PER_TILE[False]
    assert mem.asked == ([nbytes for _, _, nbytes in plans] if failing == "tables" else [])
    assert sched._NO_ROOM == {torch.device("meta"): mem.held + own + plans[-1][2]}
    attempts = len(tried)
    assert _sched_launches(interface, events, _LLAMA) == _PER_TILE[False]
    assert len(tried) == attempts
    assert sum("as the kernels see the call" in msg for msg, _ in log.warnings) == 2


@needs_flydsl
def test_sched_backward_no_room_record(monkeypatch):
    """The record of a total that found no memory on a device: it refuses a call whose least need (its buffers and
    its smallest scratch: one kv head's unless given) comes within the margin of it, only a smaller total replaces
    it, and it is dropped once the process holds as much as the record or after RETRY_AFTER refused calls. The
    margin leaves the plan below a failed one in reach, with room to spare."""
    from primus_turbo.flydsl.attention.gfx1250.sched import bwd as sched

    dev, held = torch.device("meta"), [0]
    monkeypatch.setattr(sched, "_in_use", lambda device: held[0])
    monkeypatch.setattr(sched, "_NO_ROOM", {})
    monkeypatch.setattr(sched, "_REFUSED", {})
    monkeypatch.setattr(sched, "RETRY_AFTER", 3)
    own, per_head = sched._own_bytes(*_LLAMA), sched.ds_scratch_bytes(4, 8192, 8192, 4)
    assert own == 4 * 8192 * (32 + 2 * 8) * D * 2 + 2 * 4 * 32 * 8192 * 4
    record = 16 << 30
    edge = (
        record - own - per_head - sched._margin(per_head)
    )  # the most the process holds for the call to be tried

    assert not sched.scratch_unavailable(dev, *_LLAMA)
    sched._record(dev, record)
    sched._record(dev, record + 1)
    assert sched._NO_ROOM == {dev: record}
    held[0] = edge
    assert not sched.scratch_unavailable(dev, *_LLAMA) and not sched._REFUSED
    assert not sched.scratch_unavailable(dev, *_LLAMA, per_head)
    assert sched.scratch_unavailable(dev, *_LLAMA, 2 * per_head) and sched._REFUSED.pop(dev) == 1
    held[0] = edge + 1
    for _ in range(3):
        assert sched.scratch_unavailable(dev, *_LLAMA)
    assert sched._NO_ROOM == {dev: record} and sched._REFUSED == {dev: 3}
    assert not sched.scratch_unavailable(torch.device("cpu"), *_LLAMA)  # another device's record
    assert not sched.scratch_unavailable(dev, *_LLAMA)  # the call after RETRY_AFTER refused ones tries again
    assert not sched._NO_ROOM and not sched._REFUSED

    for nbytes in (None, 2 * per_head):  # what a failed call leaves: refused at the same level
        least = per_head if nbytes is None else nbytes
        sched.no_memory(dev, *_LLAMA, nbytes)
        assert sched._NO_ROOM == {dev: held[0] + own + least}
        assert sched.scratch_unavailable(dev, *_LLAMA, nbytes)
        held[0] += own + least  # the process holds what found no memory
        assert not sched.scratch_unavailable(dev, *_LLAMA, nbytes)
        assert not sched._NO_ROOM and not sched._REFUSED

    assert [sched._margin(n) for n in (1 << 30, 64 << 20, 8 << 20, 1024)] == [1 << 27, 8 << 20, 1 << 20, 128]
    # ds_chunkings' plans step down by a fifth at least (5 kv heads: 5 on one scratch, then 2 + 2 on two), so the
    # plan below one that failed stays outside the margin of the failed total, also when the process holds a tenth
    # of that plan more by then
    steps = [
        a[2] / b[2]
        for hkv in range(1, 70)
        for plans in [sched.ds_chunkings(1, 256, 256, hkv, hkv, 1 << 40)]
        for a, b in zip(plans, plans[1:])
    ]
    assert min(steps) == 1.25
    for nbytes in (1024, 4 << 20, 63 << 20, 65 << 20, 1 << 30):
        sched._NO_ROOM[dev] = nbytes + nbytes // 4
        assert not sched._no_room(dev, nbytes // 10, nbytes) and sched._no_room(dev, 0, nbytes + nbytes // 4)


@needs_flydsl
@pytest.mark.parametrize(
    ("shape", "budget_mb", "plans"),
    [
        (_LLAMA, 5120, [(2, 2), (1, 2)]),  # one kv head alone is 4 * 43 kv blocks: under one per CU
        (_LLAMA, 2100, [(1, 2)]),
        (_LLAMA, 1100, []),
        ((1, 8192, 8192, 128, 32), 5120, [(8, 2), (4, 2)]),  # Megatron's fold: 43 kv blocks per kv head
        ((1, 8192, 8192, 128, 32), 1100, []),
        (
            (1, 65536, 65536, 4, 1),
            5120,
            [(1, 1)],
        ),  # 342 kv blocks: the one kv head runs, 16 GiB over the budget
    ],
    ids=["llama", "llama_2g", "llama_1g", "fold", "fold_1g", "long"],
)
def test_sched_backward_runs_chunks_that_fill_the_machine(monkeypatch, shape, budget_mb, plans):
    """Of the chunk plans within the dS budget, the sched backward gets those whose chunks in flight hold a kv block
    per CU; a call left without one keeps the per-tile kernels, and the log says why."""
    import primus_turbo.common.envs as envs

    interface, events, log = _sched_backward_on_host(monkeypatch)
    envs.set_env("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", str(budget_mb))
    try:
        assert [p[:2] for p in _sched_plans(interface, shape)] == plans
        launches = _sched_launches(interface, events, shape)
    finally:
        envs.set_env("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", None)
    if plans:
        chunks = -(-shape[4] // plans[0][0])
        assert launches == ["launch_delta"] + chunks * _SCHED_CHUNK
    else:
        assert "launch_delta" not in launches and launches[0] == "delta"
        assert all("too small to fill" in msg and once for msg, once in log.warnings) and log.warnings


@needs_flydsl
def test_sched_backward_asks_for_no_scratch_larger_than_the_device(monkeypatch):
    """A dS scratch the memory of the device could not hold at all is not asked for: the per-tile kernels run."""
    interface, events, log = _sched_backward_on_host(monkeypatch)
    long = (1, 65536, 65536, 4, 1)  # one kv head: 16 GiB of dS
    assert [p[:2] for p in _sched_plans(interface, long)] == [(1, 1)]
    monkeypatch.setattr(interface, "_total_memory", lambda device: 12 << 30)
    assert _sched_plans(interface, long) == []
    launches = _sched_launches(interface, events, long)
    assert "launch_delta" not in launches and launches[0] == "delta"
    assert log.warnings and all("more than the" in msg and once for msg, once in log.warnings)


@needs_flydsl
def test_sched_backward_joins_its_side_stream_when_a_launch_raises():
    """The caller's stream waits for the side stream also when a launch raised: the kernels the side stream already
    runs still write the backward's buffers."""
    from primus_turbo.flydsl.attention.gfx1250.sched import bwd as sched

    calls = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            calls.append((self.name, other.name))

    main, side = Stream("main"), Stream("side")
    with pytest.raises(RuntimeError, match="launch"), sched._joined(main, side):
        raise RuntimeError("launch")
    assert calls == [("side", "main"), ("main", "side")]
    calls.clear()
    with sched._joined(main, None):
        pass
    assert calls == []


@needs_flydsl
def test_sched_backward_scratch_chunks():
    """The dS scratch of the Llama-3.1-8B training shape is 8.0 GiB: whole within a 10 GiB budget, two kv heads per
    chunk on two streams within the default 5 GiB, one kv head at a time when not even two fit."""
    from primus_turbo.flydsl.attention.gfx1250.sched import bwd

    whole = bwd.ds_scratch_bytes(4, 8192, 8192, 32)
    assert 8 << 30 < whole < 9 << 30
    assert bwd.ds_chunkings(4, 8192, 8192, 32, 8, 10 << 30)[0] == (8, 1, whole)
    assert bwd.ds_chunkings(4, 8192, 8192, 32, 8, 5120 << 20)[0] == (2, 2, whole // 2)
    assert bwd.ds_chunkings(4, 8192, 8192, 32, 8, 1 << 30) == [(1, 1, whole // 8)]


_SCHED_SHAPES = {
    "gqa4": (2, 256, 256, 8, 2),
    "mha": (1, 512, 512, 4, 4),
    "sq_lt_skv": (1, 256, 512, 8, 2),
    "gqa16_idle_rows": (1, 448, 448, 16, 1),  # the last kv block's rows past seqlen_kv
    "three_kv_heads": (3, 640, 832, 12, 3),
}


@needs_gfx1250
@pytest.mark.parametrize("shape", list(_SCHED_SHAPES.values()), ids=list(_SCHED_SHAPES))
def test_sched_backward_matches_reference(monkeypatch, shape):
    """The sched backward at every size (the size rule lifted): against the fp32 reference, and bitwise the same when
    repeated, with one kv head per chunk as on one scratch, and with those chunks on two streams in turn."""
    import primus_turbo.common.envs as envs
    from primus_turbo.flydsl.attention.gfx1250 import interface

    sched = interface._sched
    monkeypatch.setattr(interface, "SCHED_MIN_ITEMS_PER_CU", 0)
    q, k, v, dout = _inputs(*shape)
    first = _run(q, k, v, dout, True)
    _check(first, _reference(q, k, v, dout, True))
    arms = {"two runs": _run(q, k, v, dout, True)}
    envs.set_env("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", "0")
    try:
        arms["one scratch and one kv head per chunk"] = _run(q, k, v, dout, True)
    finally:
        envs.set_env("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", None)
    if shape[4] > 1:  # a scratch per stream: the kv heads on the caller's stream and a side stream in turn
        sides, side_stream = [], sched._side_stream

        def two_streams(b, sq, skv, hq, hkv, *rest):
            return [(1, 2, 2 * sched.ds_scratch_bytes(b, sq, skv, hq // hkv))]

        def side(device, stream):
            sides.append(side_stream(device, stream))
            return sides[-1]

        monkeypatch.setattr(interface, "_sched_plans", two_streams)
        monkeypatch.setattr(sched, "_side_stream", side)
        arms["one scratch and one kv head per chunk on two streams"] = _run(q, k, v, dout, True)
        assert sides, "the chunks did not run on two streams"
    for what, other in arms.items():
        for name, a, b in zip(("out", "lse", "dq", "dk", "dv"), first, other):
            assert torch.equal(a, b), f"{name} differs between {what}"
    assert not sched._NO_ROOM, "no memory for a dS scratch: other plans or kernels ran instead"


@needs_gfx1250
@pytest.mark.parametrize("failing", ["scratch", "buffers", "tables"])
def test_sched_backward_without_memory_matches_reference(monkeypatch, failing):
    """On the card, a call the sched backward finds no memory for (here: every allocation of its scratch, of its own
    buffers or of its item tables fails): the gradients of the per-tile kernels, against the fp32 reference and
    against those kernels' own (bitwise but dQ, which the fused backward sums with atomics). The record is made at
    the level the process held before the try: nothing of the failed backward is allocated any more."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    sched = interface._sched
    log, tried, levels = _LogRecorder(), [], []

    def no_memory(*args):
        tried.append(failing)
        raise torch.cuda.OutOfMemoryError(f"no memory for the {failing} (the test's)")

    def at(fn):
        def wrapped(device, *args):
            levels.append(torch.cuda.memory_allocated(device))
            return fn(device, *args)

        return wrapped

    owner, name = {
        "scratch": (sched, "_alloc_scratch"),
        "buffers": (sched, "_delta_launch"),
        "tables": (sched._items, "item_table"),
    }[failing]
    monkeypatch.setattr(interface, "SCHED_MIN_ITEMS_PER_CU", 0)
    monkeypatch.setattr(interface, "logger", log)
    monkeypatch.setattr(sched, "logger", log)
    monkeypatch.setattr(sched, "_NO_ROOM", {})
    monkeypatch.setattr(sched, "_REFUSED", {})
    monkeypatch.setattr(owner, name, no_memory)
    monkeypatch.setattr(sched, "scratch_unavailable", at(sched.scratch_unavailable))
    monkeypatch.setattr(sched, "no_memory", at(sched.no_memory))
    q, k, v, dout = _inputs(*_SCHED_SHAPES["gqa4"])
    got = _run(q, k, v, dout, True)
    _check(got, _reference(q, k, v, dout, True))
    assert tried and sched._NO_ROOM, "the sched backward was not tried"
    assert any("as the kernels see the call" in msg for msg, _ in log.warnings)
    assert len(levels) == 2 and levels[0] == levels[1], (
        f"bytes allocated at the try and at the record: {levels}"
    )
    monkeypatch.setattr(interface, "BWD_SCHED", False)
    for name, a, b in zip(("out", "lse", "dq", "dk", "dv"), got, _run(q, k, v, dout, True)):
        if name == "dq":
            assert compute_snr(a.float().cpu(), b.float().cpu()) > 70.0
        else:
            assert torch.equal(a, b), f"{name} differs from the per-tile kernels'"


@needs_gfx1250
def test_sched_backward_on_smaller_chunks_matches_the_whole_scratch(monkeypatch):
    """On the card, the larger plan's scratch finds no memory once: the next plan runs (one kv head per chunk on two
    streams), with the gradients of the backward on one scratch, bitwise."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    sched = interface._sched
    monkeypatch.setattr(interface, "SCHED_MIN_ITEMS_PER_CU", 0)
    monkeypatch.setattr(sched, "_NO_ROOM", {})
    monkeypatch.setattr(sched, "_REFUSED", {})
    q, k, v, dout = _inputs(*_SCHED_SHAPES["mha"])
    whole = _run(q, k, v, dout, True)
    asked, alloc = [], sched._alloc_scratch

    def plans(b, sq, skv, hq, hkv, *rest):
        per_head = sched.ds_scratch_bytes(b, sq, skv, hq // hkv)
        return [(2, 2, 4 * per_head), (1, 2, 2 * per_head)]

    def once_without(nbytes, device):
        asked.append(nbytes)
        if len(asked) == 1:
            raise torch.cuda.OutOfMemoryError(f"no memory for {nbytes} bytes (the test's)")
        return alloc(nbytes, device)

    monkeypatch.setattr(interface, "_sched_plans", plans)
    monkeypatch.setattr(sched, "_alloc_scratch", once_without)
    got = _run(q, k, v, dout, True)
    assert len(asked) == 2 and asked[0] == 2 * asked[1] and sched._NO_ROOM
    for name, a, b in zip(("out", "lse", "dq", "dk", "dv"), whole, got):
        assert torch.equal(a, b), f"{name} differs between one scratch and the smaller chunks"


@needs_gfx1250
@pytest.mark.deterministic
def test_deterministic_backward_keeps_the_two_kernel_path(monkeypatch):
    """A deterministic call of a shape the sched backward takes: the gradients of the two-kernel backward, bitwise."""
    from primus_turbo.flydsl.attention.gfx1250 import interface

    monkeypatch.setattr(interface, "SCHED_MIN_ITEMS_PER_CU", 0)
    q, k, v, dout = _inputs(*_SCHED_SHAPES["gqa4"])
    got = _run(q, k, v, dout, True, deterministic=True)
    monkeypatch.setattr(interface, "BWD_SCHED", False)
    for name, a, b in zip(
        ("out", "lse", "dq", "dk", "dv"), got, _run(q, k, v, dout, True, deterministic=True)
    ):
        assert torch.equal(a, b), f"{name} differs from the two-kernel backward's"


@needs_gfx1250
@pytest.mark.skipif(
    os.environ.get("PRIMUS_TURBO_TEST_LARGE") != "1",
    reason="model training shapes; set PRIMUS_TURBO_TEST_LARGE=1 (about a minute of CPU reference each)",
)
@pytest.mark.parametrize(
    ("shape", "window_left"),
    [((4, 8192, 8192, 32, 8), -1), ((1, 4096, 4096, 128, 16, 64), -1), ((1, 4096, 4096, 128, 16, 64), 2047)],
    ids=["llama3.1-8b", "muse_spark_full", "muse_spark_sliding"],
)
def test_model_training_shapes(shape, window_left):
    """Llama-3.1-8B (b4 s8192 hq32 hkv8) and Muse Spark Open (b1 s4096 hq128 hkv16, head dim 64;
    its layers alternate three sliding-window layers -- HF sliding_window 2048 keys including the
    query, i.e. window_size (2047, 0) -- and one full causal layer): every output finite on the
    card; batch 0, kv head 0 (the q heads of its group, whose dk/dv depend on nothing else)
    against the CPU reference."""
    q, k, v, dout = _inputs(*shape)
    window_size = (window_left, 0) if window_left >= 0 else (-1, -1)
    got = _run(q, k, v, dout, True, window_size=window_size)
    for x in got:
        assert torch.isfinite(x).all()
    g = q.shape[2] // k.shape[2]
    sub = (q[:1, :, :g], k[:1, :, :1], v[:1, :, :1], dout[:1, :, :g])
    ref = _reference(*sub, True, window_left)
    out, lse, dq, dk, dv = got
    _check((out[:1, :, :g], lse[:1, :g], dq[:1, :, :g], dk[:1, :, :1], dv[:1, :, :1]), ref)
    from primus_turbo.flydsl.attention.gfx1250 import interface

    assert not interface._sched._NO_ROOM, "no memory for a dS scratch: other plans or kernels ran instead"


@needs_gfx1250
@pytest.mark.deterministic
@pytest.mark.skipif(
    os.environ.get("PRIMUS_TURBO_TEST_LARGE") != "1",
    reason="forward repeatability at seq 8192; set PRIMUS_TURBO_TEST_LARGE=1",
)
@pytest.mark.parametrize("causal", [True, False])
def test_forward_repeats_bitwise_at_seq_8192(tile_kernels_forward, causal):
    """The forward is built in expert scheduling mode 2 (ENABLE_SCHED_MODE2 of
    flash_attn_fwd_kernel), under which the upstream kernel's notes report a rare failure at
    seq 8192, non-causal. 500 forwards of the Llama-3.1-8B training shape: every output finite
    and bitwise equal to the first."""
    q, k, v, _ = _inputs(4, 8192, 8192, 32, 8)
    q, k, v = (t.to("cuda") for t in (q, k, v))
    with _pinned_flydsl():
        first = flash_attn_func(q, k, v, causal=causal, return_lse=True)
        for x in first:
            assert torch.isfinite(x).all()
        for i in range(500):
            again = flash_attn_func(q, k, v, causal=causal, return_lse=True)
            for a, b in zip(first, again):
                assert torch.equal(a, b), f"forward {i + 1} differs from the first"
