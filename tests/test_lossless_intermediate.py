import cv2
import numpy as np


def test_ffv1_chunks_roundtrip_exact_pixels(tmp_path):
    path = tmp_path / "chunk_000000.mkv"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 12, (64, 48))
    assert writer.isOpened(), "OpenCV needs FFV1 support for lossless intermediate mode"
    rng = np.random.default_rng(12)
    frames = [rng.integers(0, 256, (48, 64, 3), dtype=np.uint8) for _ in range(3)]
    for frame in frames:
        writer.write(frame)
    writer.release()
    capture = cv2.VideoCapture(str(path))
    try:
        for expected in frames:
            ok, decoded = capture.read()
            assert ok
            assert np.array_equal(expected, decoded)
        assert not capture.read()[0]
    finally:
        capture.release()
