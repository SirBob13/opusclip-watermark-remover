import numpy as np
import pytest

from src.config import ProcessingConfig
from src.lama_backend import LamaBackend
from src.utils import AppError


def test_lama_missing_weights_never_silently_falls_back(tmp_path):
    with pytest.raises(AppError, match="LaMa weights not found"):
        LamaBackend(ProcessingConfig(lama_model_path=str(tmp_path / "missing.pt")))


def test_lama_padding_resize_and_compositing_preserve_unmasked_pixels(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    weights = tmp_path / "model.pt"
    weights.touch()

    class FakeModel:
        def eval(self):
            return self

        def __call__(self, image, mask):
            assert image.shape[2] % 8 == 0 and image.shape[3] % 8 == 0
            assert image.shape[2] <= 64 and image.shape[3] <= 64
            assert mask.shape[1] == 1
            return torch.zeros_like(image)

    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: FakeModel())
    backend = LamaBackend(ProcessingConfig(lama_model_path=str(weights), lama_device="cpu", lama_max_size=64))
    frame = np.full((71, 93, 3), 123, np.uint8)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[:20, 3:18] = 255
    result = backend.inpaint(frame, mask)
    assert result.shape == frame.shape
    assert np.array_equal(frame[mask == 0], result[mask == 0])
    assert result[mask > 0].sum() == 0
    assert backend.inpaint(frame, np.zeros_like(mask)) is frame
