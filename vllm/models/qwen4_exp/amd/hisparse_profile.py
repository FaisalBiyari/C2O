# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target-only long-context configuration for the C2O gfx90a profile."""

from copy import deepcopy

ORIGINAL_CONTEXT = 262144
TARGET_CONTEXT = 524288


def configure_512k_rope(text_config):
    """Extend only the known Flash Next MRoPE geometry to 512 Ki tokens."""
    if text_config.max_position_embeddings not in (ORIGINAL_CONTEXT, TARGET_CONTEXT):
        raise ValueError("Unexpected Flash Next original context capacity")
    params = deepcopy(text_config.rope_parameters)
    if (
        not isinstance(params, dict)
        or params.get("mrope_section") != [11, 11, 10]
        or params.get("mrope_interleaved") is not True
        or params.get("partial_rotary_factor") != 0.25
        or params.get("rope_theta") != 10000000
        or params.get("rope_type", "default") not in ("default", "yarn")
    ):
        raise ValueError("Unexpected Flash Next MRoPE geometry")
    if params.get("rope_type") == "yarn" and (
        params.get("factor") != 2.0
        or params.get("original_max_position_embeddings") != ORIGINAL_CONTEXT
    ):
        raise ValueError("Unexpected existing Flash Next YaRN scaling")
    params.update(
        rope_type="yarn",
        factor=2.0,
        original_max_position_embeddings=ORIGINAL_CONTEXT,
    )
    text_config.rope_parameters = params
    text_config.max_position_embeddings = TARGET_CONTEXT


def apply_512k_override(hf_config):
    """Importable HF override, used by the native vLLM API launcher."""
    from transformers import PreTrainedConfig

    from vllm.transformers_utils.config import get_hf_text_config

    # The HF parser calls overrides on an empty discovery sentinel before
    # loading the model-specific config class. Leave that sentinel untouched.
    if (
        type(hf_config) is PreTrainedConfig
        and hf_config.architectures == [""]
        and hf_config.model_type.startswith("dummy_")
    ):
        return hf_config
    if hf_config.architectures != ["Qwen4ExpForConditionalGeneration"]:
        # MTP draft path: with
        # speculative decoding on, SpeculativeConfig validation rewrites
        # architectures to ["Qwen4ExpMTP"] (speculative.hf_config_override)
        # and re-runs user hf_overrides on the draft config. The draft MTP
        # module carries its own rope (config.mtp.rope_theta), so no YaRN
        # rewrite is applied on the draft side.
        if list(hf_config.architectures) == ["Qwen4ExpMTP"]:
            return hf_config
        raise ValueError("C2O 512K YaRN requires the Flash Next target architecture")
    configure_512k_rope(get_hf_text_config(hf_config))
    return hf_config
