# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise committed QuickReduce policy methods with explicit CPU doubles."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

SOURCE = (Path(__file__).resolve().parents[2] /
          "vllm/distributed/device_communicators/quick_all_reduce.py")
METHODS = {"_gather_objects", "_all_ranks_match", "_rocm_arch_available",
           "create_shared_buffer", "should_quick_allreduce", "quick_all_reduce", "close"}


@pytest.fixture
def policy():
    cls = next(node for node in ast.parse(SOURCE.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "QuickAllReduce")
    body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
    assert {node.name for node in body} == METHODS
    ops = Mock()
    dist = Mock()
    env = dict(torch=torch, ops=ops, dist=dist, logger=Mock(),
               current_platform=SimpleNamespace(is_rocm=lambda: True))
    cls.body = body
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(SOURCE), "exec"), env)
    qr = env[cls.name]()
    qr.world_size = 2
    qr.group = object()
    qr.device = torch.device("cpu")
    qr.disabled = False
    qr._ptr = 123
    qr._flydsl_int4 = None
    qr._use_flydsl_pcie = False
    qr._SUPPORTED_DTYPES = [torch.float16, torch.bfloat16]
    qr.use_fp16_kernels = False
    qr.qr_min_size = 0
    qr.qr_max_size = 128
    qr._use_flydsl_int4 = lambda _: False
    qr._get_qr_quant_level = lambda _: 0
    return qr, ops, dist


@pytest.mark.parametrize("local,peer,expected", [(True, True, True), (True, None, False),
                                                (None, None, False), ((1, 2), (1, 3), False)])
def test_startup_agreement(policy, local, peer, expected):
    qr, _, dist = policy
    dist.all_gather_object.side_effect = lambda result, value, group: result.__setitem__(slice(None), [value, peer])
    assert qr._all_ranks_match(local) is expected
    dist.all_gather_object.assert_called_once()


@pytest.mark.parametrize("failure", [None, "local_export", "peer_export", "local_open", "peer_open"])
def test_ipc_setup_agrees_before_cleanup(policy, failure):
    qr, ops, dist = policy
    ops.qr_get_handle.return_value = b"local"
    if failure == "local_export":
        ops.qr_get_handle.side_effect = RuntimeError("export")
    if failure == "local_open":
        ops.qr_open_handles.side_effect = RuntimeError("open")
    calls = []

    def gather(result, value, group):
        calls.append(value)
        peer = (None if failure == "peer_export" else b"peer") if len(calls) == 1 else (None if failure == "peer_open" else True)
        result[:] = [value, peer]

    dist.all_gather_object.side_effect = gather
    assert qr.create_shared_buffer() is (failure is None)
    if failure in ("local_export", "peer_export"):
        ops.qr_open_handles.assert_not_called()
        assert len(calls) == 1
    else:
        ops.qr_open_handles.assert_called_once_with(123, [b"local", b"peer"])
        assert len(calls) == 2


def test_partial_init_close_is_idempotent(policy):
    qr, ops, _ = policy
    qr.disabled = True
    qr.close()
    qr.close()
    ops.qr_destroy.assert_called_once_with(123)
    assert qr._ptr == 0 and qr.disabled


def test_close_still_destroys_native_if_flydsl_close_raises(policy):
    qr, ops, _ = policy
    qr._flydsl_int4 = SimpleNamespace(close=Mock(side_effect=RuntimeError("close")))
    with pytest.raises(RuntimeError, match="close"):
        qr.close()
    ops.qr_destroy.assert_called_once_with(123)
    assert qr._ptr == 0 and qr.disabled


@pytest.mark.parametrize("arch,expected", [("gfx942", True), ("gfx950", True), ("gfx90a", False), ("unknown-gfx950", False)])
def test_arch_probe_uses_bound_device(policy, monkeypatch, arch, expected):
    qr, _, _ = policy
    qr.device = torch.device("cuda:1")
    props = Mock(return_value=SimpleNamespace(gcnArchName=arch))
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    assert qr._rocm_arch_available() is expected
    props.assert_called_once_with(qr.device)


@pytest.mark.parametrize("case", ["valid", "empty", "over_capacity", "unaligned", "transpose", "wrong_dtype", "wrong_device"])
def test_selector_tensor_contract(policy, case):
    qr, _, _ = policy
    x = torch.empty(64, dtype=torch.float16)
    if case == "empty":
        x = x[:0]
    elif case == "over_capacity":
        x = torch.empty(72, dtype=x.dtype)
    elif case == "unaligned":
        x = torch.empty(65, dtype=x.dtype)[1:]
    elif case == "transpose":
        x = x.view(8, 8).T
    elif case == "wrong_dtype":
        x = x.float()
    elif case == "wrong_device":
        qr.device = torch.device("cuda:1")
    assert qr.should_quick_allreduce(x) is (case == "valid")


@pytest.mark.parametrize("case", ["same", "overlap", "shape", "dtype", "unaligned"])
def test_direct_call_rejects_invalid_output(policy, case):
    qr, ops, _ = policy
    x = torch.empty(64, dtype=torch.float16)
    if case == "same":
        out = x
    elif case == "overlap":
        arena = torch.empty(72, dtype=x.dtype)
        x, out = arena[:64], arena[8:]
    elif case == "shape":
        out = torch.empty((8, 8), dtype=x.dtype)
    elif case == "dtype":
        out = torch.empty_like(x, dtype=torch.bfloat16)
    else:
        out = torch.empty(65, dtype=x.dtype)[1:]
    with pytest.raises(ValueError, match="QuickReduce output"):
        qr.quick_all_reduce(x, out=out)
    ops.qr_all_reduce.assert_not_called()


def test_direct_valid_out_of_place_call(policy):
    qr, ops, _ = policy
    x = torch.empty(64, dtype=torch.float16)
    result = qr.quick_all_reduce(x)
    assert result.shape == x.shape and result.data_ptr() != x.data_ptr()
    ops.qr_all_reduce.assert_called_once_with(123, x, result, 0, False)


def test_direct_over_capacity_rejected_before_output_allocation(policy, monkeypatch):
    qr, ops, _ = policy
    x = torch.empty(72, dtype=torch.float16)
    allocation = Mock(side_effect=AssertionError("unexpected allocation"))
    monkeypatch.setattr(torch, "empty_like", allocation)
    with pytest.raises(ValueError, match="byte capacity"):
        qr.quick_all_reduce(x)
    allocation.assert_not_called()
    ops.qr_all_reduce.assert_not_called()
