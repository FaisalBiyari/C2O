# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual runner's C2O decision block without initializing GPUs."""

import importlib.util
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "vllm"
SPEC = importlib.util.spec_from_file_location("c2o_config", ROOT / "c2o_config.py")
assert SPEC is not None and SPEC.loader is not None
config = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(config)


def decision(*, runner, batch, num_reqs=1, profile=False, eligible=True):
    source = (ROOT / "v1/worker/gpu/model_runner.py").read_text()
    start = source.index("        c2o_force_eager = False\n")
    end = source.index("        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(", start)
    env = dict(self=runner, batch_req_state=batch, num_reqs=num_reqs,
               is_profile=profile, np=np,
               c2o_is_gfx90a=lambda *_args, **_kwargs: eligible,
               c2o_eager_context_threshold=config.c2o_eager_context_threshold)
    exec(compile(textwrap.dedent(source[start:end]), "runner-c2o-decision", "exec"), env)
    return env["c2o_force_eager"]


@pytest.mark.parametrize("value", [None, "", "0"])
def test_disabled_override_never_reads_request_metadata(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("C2O_EAGER_LCTX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("C2O_EAGER_LCTX_TOKENS", value)
    # No req_states or batch fields: any indexing would raise.
    assert decision(runner=SimpleNamespace(device=0), batch=object()) is False


@pytest.mark.parametrize("overrides", [{"profile": True}, {"num_reqs": 0}, {"eligible": False}, {"batch": None}])
def test_ineligible_batches_do_not_parse_or_read_metadata(monkeypatch, overrides):
    monkeypatch.setenv("C2O_EAGER_LCTX_TOKENS", "invalid")
    args = dict(runner=SimpleNamespace(device=0), batch=object())
    args.update(overrides)
    assert decision(**args) is False


@pytest.mark.parametrize("threshold,computed,scheduled,expected", [
    (65536, [20, 65535, 999999], [1, 1], False),
    (65536, [20, 65535, 999999], [2, 1], True),
    (2**31 - 1, [20, 2**31 - 1, 0], [1, 1], True),
])
def test_batch_order_boundary_and_widened_sum(monkeypatch, threshold, computed, scheduled, expected):
    monkeypatch.setenv("C2O_EAGER_LCTX_TOKENS", str(threshold))
    runner = SimpleNamespace(device=0, req_states=SimpleNamespace(num_computed_tokens_np=np.array(computed, dtype=np.int32)))
    batch = SimpleNamespace(idx_mapping_np=np.array([1, 0], dtype=np.intp), num_scheduled_tokens=np.array(scheduled, dtype=np.int32))
    assert decision(runner=runner, batch=batch, num_reqs=2) is expected


def test_invalid_enabled_threshold_fails_before_request_metadata(monkeypatch):
    monkeypatch.setenv("C2O_EAGER_LCTX_TOKENS", "-1")
    with pytest.raises(ValueError, match="C2O_EAGER_LCTX_TOKENS"):
        decision(runner=SimpleNamespace(device=0), batch=object())
