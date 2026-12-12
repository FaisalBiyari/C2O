# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validated C2O tuning settings; no accelerator dependencies."""

import os


def c2o_int_option(
    name: str,
    *,
    default: int | None = None,
    choices: tuple[int, ...] | None = None,
    minimum: int = 1,
    maximum: int = 2**31 - 1,
) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not minimum <= value <= maximum or (
        choices is not None and value not in choices
    ):
        raise ValueError(
            f"{name}={value} outside supported range/choices: "
            f"{minimum}..{maximum}, {choices}"
        )
    return value


def c2o_segment_count(eligible: bool) -> int:
    """Keep upstream's 16-segment constant independent of the CDNA2 setting."""
    if not eligible:
        return 16
    value = c2o_int_option(
        "C2O_ATTN_SEGMENTS",
        default=256,
        choices=(16, 32, 64, 128, 256, 512, 1024),
    )
    assert value is not None
    return value


def c2o_context_requires_eager(max_context: int) -> bool:
    threshold = c2o_int_option("C2O_EAGER_LCTX_TOKENS", default=0, minimum=0)
    assert threshold is not None
    return threshold > 0 and max_context > threshold
