"""Qualification plumbing, not simulated CUDA execution."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection
from omni_core.native_device_residency import NativeModuleResidencyUnavailable


def _source():
    layout = MiniLayout(3, 7, (1, 1))
    path = MiniPath((1.,) * 3, (.5,) * 7, (1.,), (-1, 1, -1), (1,) * 7)
    return PackedMiniProjection(layout, pack_payload(layout, (path, path)))


def _unqualified_fixture(directory):
    name = "omni_mini_littlebit_cuda_f64.so"
    binary = directory / name
    data = b"temporary fixture only; never mapped as a device library"
    binary.write_bytes(data)
    source = hashlib.sha256()
    kernels = Path(__file__).resolve().parents[2] / "engine/omni_core/kernels"
    for short in ("mini_littlebit_cuda_arithmetic.h", "mini_littlebit_cuda_f64.cu", "mini_littlebit_cuda_windows_budget.h"):
        source.update(short.encode("ascii") + b"\0")
        source.update((kernels / short).read_bytes())
    manifest = directory / "mini-cuda-f64-manifest.json"
    manifest.write_text(json.dumps({"format": "omni-mini-cuda-f64-kernel", "abi": 1, "version": 1,
        "backend": "cuda", "platform": "linux", "architecture": "arm64", "file": name, "sm": "89",
        "operations": ["mini-littlebit-ordered-f64"], "sourceSha256": source.hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(), "compiler": "isolated non-executable fixture",
        "deviceQualificationPerformed": False, "kernelDynamicDeviceAllocations": False}), encoding="utf8")
    return binary


def test_mini_cuda_charges_real_packed_source_and_each_f64_tensor():
    from omni_core.mini_cuda_packed_runtime import mini_cuda_allocation

    request = mini_cuda_allocation(_source(), 3)
    assert request.packed_bytes == 48
    assert request.input_elements == 21 and request.output_elements == 9 and request.scratch_elements == 48
    assert request.device_tensor_bytes == 676
    assert request.device_window_bytes >= request.device_tensor_bytes
    with pytest.raises(ValueError, match="batch"):
        mini_cuda_allocation(_source(), 33)
    with pytest.raises(TypeError, match="packed"):
        mini_cuda_allocation(_source().layout, 3)


def test_mini_cuda_artifact_stays_unqualified_and_refuses_changed_or_linked_bytes(tmp_path):
    from omni_core.mini_cuda_packed_runtime import inspect_mini_cuda_artifact

    binary = _unqualified_fixture(tmp_path)
    accepted = inspect_mini_cuda_artifact(tmp_path, target_platform="linux", target_architecture="arm64")
    assert accepted.binary == binary and accepted.manifest["deviceQualificationPerformed"] is False
    external = tmp_path / "other.so"
    external.write_bytes(binary.read_bytes())
    binary.unlink()
    binary.symlink_to(external)
    with pytest.raises(ValueError, match="plain|linked"):
        inspect_mini_cuda_artifact(tmp_path, target_platform="linux", target_architecture="arm64")
    binary.unlink()
    binary.write_bytes(b"changed in place")
    with pytest.raises(ValueError, match="digest"):
        inspect_mini_cuda_artifact(tmp_path, target_platform="linux", target_architecture="arm64")


def test_mini_cuda_dispatch_never_loads_or_allocates_without_a_real_scope(tmp_path):
    from omni_core.mini_cuda_packed_runtime import qualify_mini_cuda_window

    x = torch.ones((3, 7), dtype=torch.float64)
    with acceleration_scope(False):
        assert qualify_mini_cuda_window(_source(), x, module_owner=None) is None
    with acceleration_scope(True), pytest.raises(NativeModuleResidencyUnavailable, match="genuine"):
        qualify_mini_cuda_window(_source(), x, module_owner=object())


def test_mini_cuda_build_check_does_not_probe_a_driver_before_allocation(monkeypatch):
    from omni_core import mini_cuda_packed_runtime as runtime

    def driver_probe():
        pytest.fail("unowned build check tried to inspect the CUDA driver")

    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.cuda, "is_available", driver_probe)
    assert runtime._cuda_backend_available()
    monkeypatch.setattr(torch.version, "cuda", None)
    assert not runtime._cuda_backend_available()


def test_training_table_signed_bounds_and_original_adjoints():
    from omni_core.mini_cuda_learning import _contract, _exact_signed_sum, _GatherProduct

    scales = torch.tensor([.5, 2., 2.**-10, -.25])
    assert _exact_signed_sum(scales)
    assert not _exact_signed_sum(torch.tensor([1., 2.**-24]))
    left = (torch.tensor([[1., 1., -1., 1.], [-1., 1., 1., -1.]]) * scales).requires_grad_()
    right = torch.tensor([[-1., 1., 1.], [1., 1., -1.], [-1., -1., 1.], [1., -1., -1.]], requires_grad=True)
    with torch.no_grad():
        product = _contract(left, right, 1)
    result = _GatherProduct.apply(left, right, product)
    stock = left @ right
    gradient = torch.tensor([[1., -.5, 2.], [3., .1, 0.]])
    assert torch.equal(result.view(torch.int32), stock.view(torch.int32))
    actual = torch.autograd.grad(result, (left, right), gradient)
    expected = torch.autograd.grad(stock, (left, right), gradient)
    assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(actual, expected))


def test_training_cuda_never_probes_driver_when_off_or_ungranted(monkeypatch):
    from omni_core.mini_cuda_learning import qat_signed_product
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unowned driver probe"))
    for accelerated in (False, True):
        with acceleration_scope(accelerated):
            result = qat_signed_product(object(), torch.ones(2, 4), torch.ones(4, 3), latent=torch.ones(4))
            assert torch.equal(result, torch.full((2, 3), 4.))


def test_training_signed_contraction_exact_grid_and_fallback(monkeypatch):
    from omni_core import mini_cuda_learning as training

    calls = []
    class Window:
        def keep(self, value):
            return value

    def cpu_operator_fixture(_payer, amount, operation):
        calls.append(amount)
        with torch.no_grad():
            return operation(Window(), "cpu")

    monkeypatch.setattr(training, "_run", cpu_operator_fixture)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    left = torch.arange(128 * 16, dtype=torch.float32).reshape(1, 128, 16).remainder(8).requires_grad_()
    factor = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16).remainder(3).sign().mul_(2).sub_(1).requires_grad_()
    result = training.qat_signed_product(object(), left, factor.T)
    expected = left @ factor.T
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32)) and len(calls) == 1
    error = torch.linspace(-.5, .5, expected.numel()).reshape_as(expected)
    for a, b in zip(torch.autograd.grad(result, (left, factor), error), torch.autograd.grad(expected, (left, factor), error)):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    with torch.no_grad():
        left[0, -1, -1] = 2.**-24
    assert torch.equal(training.qat_signed_product(object(), left, factor.T), left @ factor.T)
    assert len(calls) == 1
