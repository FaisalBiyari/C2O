# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C2O long-context CUDA/HIP graph bypass policy."""

import os

import numpy as np


def c2o_eager_threshold() -> int:
    return int(os.environ.get("C2O_EAGER_LCTX_TOKENS", "0"))


def c2o_force_eager(
    threshold: int,
    num_computed_tokens: np.ndarray,
    idx_mapping: np.ndarray,
    num_scheduled_tokens: np.ndarray,
) -> bool:
    """Use the historical conservative bound, from host request state only."""
    return bool(
        threshold > 0
        and idx_mapping.size
        and int(num_computed_tokens[idx_mapping].max())
        + int(num_scheduled_tokens.max())
        > threshold
    )
