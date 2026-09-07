"""Local adapter for the upstream Big-LaMa TorchScript model.

Model contract: https://github.com/enesmsahin/simple-lama-inpainting
The neural inpainting algorithm and weights are upstream, not reimplemented.
"""
from pathlib import Path

import cv2
import numpy as np

from .utils import AppError


class LamaBackend:
    name = "Big-LaMa (local neural inpainting)"

    def __init__(self, config):
        path = Path(config.lama_model_path)
        if not path.is_file():
            raise AppError(f"LaMa weights not found: {path}. See AI_TRAINING_STATUS.md.")
        try:
            import torch
        except ImportError as exc:
            raise AppError("LaMa requires PyTorch. Start with the .venv-ai environment.") from exc
        self.torch = torch
        self.device = config.lama_device
        if self.device == "auto":
            self.device = "cuda:0" if config.use_gpu and torch.cuda.is_available() else "cpu"
        self.context = max(16, config.lama_context)
        self.max_size = max(64, config.lama_max_size)
        try:
            self.model = torch.jit.load(str(path), map_location=self.device).eval()
        except (RuntimeError, ValueError, OSError) as exc:
            raise AppError(f"Cannot load LaMa on {self.device}: {exc}") from exc

    def inpaint(self, frame, mask):
        if not cv2.countNonZero(mask):
            return frame
        x, y, width, height = cv2.boundingRect(mask)
        x1, y1 = max(0, x-self.context), max(0, y-self.context)
        x2, y2 = min(frame.shape[1], x+width+self.context), min(frame.shape[0], y+height+self.context)
        crop = frame[y1:y2, x1:x2]
        crop_mask = mask[y1:y2, x1:x2]
        scale = min(1.0, self.max_size / max(crop.shape[:2]))
        size = (max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale)))
        rgb = cv2.cvtColor(cv2.resize(crop, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        binary = cv2.resize(crop_mask, size, interpolation=cv2.INTER_NEAREST)
        pad = ((0, (-size[1]) % 8), (0, (-size[0]) % 8))
        rgb = np.pad(rgb, (*pad, (0, 0)), mode="symmetric")
        binary = np.pad(binary, pad, mode="symmetric")
        image_tensor = self.torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(self.device) / 255
        mask_tensor = self.torch.from_numpy((binary > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
        try:
            with self.torch.inference_mode(), self.torch.jit.optimized_execution(False):
                prediction = self.model(image_tensor, mask_tensor)[0].permute(1, 2, 0).cpu().numpy()
        except RuntimeError as exc:
            raise AppError(f"LaMa inference failed; reduce processing.lama_max_size or use CPU: {exc}") from exc
        prediction = np.clip(prediction[:size[1], :size[0]] * 255, 0, 255).astype(np.uint8)
        prediction = cv2.cvtColor(prediction, cv2.COLOR_RGB2BGR)
        prediction = cv2.resize(prediction, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        result = frame.copy()
        target = result[y1:y2, x1:x2]
        target[crop_mask > 0] = prediction[crop_mask > 0]
        return result
