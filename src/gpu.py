"""Optional CUDA discovery without making PyTorch mandatory."""
from __future__ import annotations
from dataclasses import dataclass
import subprocess

@dataclass(frozen=True)
class GPUInfo: available: bool; name: str = "CPU"

def get_gpu_info() -> GPUInfo:
    try:
        import torch
        if torch.cuda.is_available(): return GPUInfo(True, torch.cuda.get_device_name(0))
    except ImportError: pass
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if result.returncode == 0 and result.stdout.strip():
            return GPUInfo(True, result.stdout.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return GPUInfo(False)
