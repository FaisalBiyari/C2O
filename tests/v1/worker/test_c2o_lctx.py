# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.v1.worker.gpu.c2o_lctx import c2o_eager_threshold, c2o_force_eager


def test_c2o_lctx_default_off(monkeypatch):
    monkeypatch.delenv("C2O_EAGER_LCTX_TOKENS", raising=False)
    assert c2o_eager_threshold() == 0
    assert not c2o_force_eager(
        c2o_eager_threshold(), np.array([240000]), np.array([0]), np.array([3])
    )


@pytest.mark.parametrize(
    ("threshold", "expected"), [(64, True), (65, False), (66, False), (0, False)]
)
def test_c2o_lctx_threshold_uses_only_active_requests(threshold, expected):
    # Inactive slot 1 is huge; active slots are out of physical index order.
    # The conservative historical bound is max(60, 10) + max(2, 5) == 65.
    assert (
        c2o_force_eager(
            threshold, np.array([10, 240000, 60]), np.array([2, 0]), np.array([2, 5])
        )
        is expected
    )


def test_c2o_lctx_empty_batch():
    assert not c2o_force_eager(
        64, np.array([240000]), np.array([], dtype=np.intp), np.array([])
    )
