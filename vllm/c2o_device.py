# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C2O architecture checks use the actual operand or builder device."""

from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def _is_gfx90a(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    arch = getattr(props, "gcnArchName", "")
    return isinstance(arch, str) and arch.split(":", 1)[0] == "gfx90a"


def c2o_is_gfx90a(device: torch.device | str, *, require_current: bool = False) -> bool:
    if torch.version.hip is None:
        return False
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = device.index
    if index is None:
        index = torch.accelerator.current_device_index()
    elif require_current and index != torch.accelerator.current_device_index():
        return False
    return _is_gfx90a(index)
