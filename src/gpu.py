"""Optional CUDA discovery without making PyTorch mandatory."""
from __future__ import annotations
from dataclasses import dataclass
@dataclass(frozen=True)
class GPUInfo: available: bool; name: str = "CPU"
def get_gpu_info() -> GPUInfo:
    try:
        import torch
        if torch.cuda.is_available(): return GPUInfo(True, torch.cuda.get_device_name(0))
    except ImportError: pass
    return GPUInfo(False)
