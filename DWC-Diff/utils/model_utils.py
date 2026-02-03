from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict

import torch
import torch.nn as nn


def should_use_data_parallel(device: torch.device | None = None) -> bool:
    """
    Use DataParallel only when multiple CUDA devices exist.
    """
    if device is not None and str(device) != "cuda":
        return False
    return torch.cuda.is_available() and torch.cuda.device_count() > 1


def unwrap_model(m: nn.Module) -> nn.Module:
    """
    Return underlying module for DataParallel-wrapped models.
    """
    return m.module if hasattr(m, "module") else m


def maybe_data_parallel(m: nn.Module, device: torch.device | None = None) -> nn.Module:
    """
    Conditionally wrap model in DataParallel.
    """
    if should_use_data_parallel(device=device):
        return nn.DataParallel(m)
    return m


def strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Strip 'module.' prefix from keys (common when saving DataParallel state_dict()).
    """
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    out = OrderedDict()
    for k, v in state_dict.items():
        out[k[7:] if k.startswith("module.") else k] = v
    return out

