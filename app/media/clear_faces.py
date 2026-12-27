"""Find faces that captions should not cover. Cropping keeps its own detector.

Uses OpenCV's YuNet model, which also finds turned and partly hidden faces that the Haar cascades miss.
"""
from functools import lru_cache
from pathlib import Path
import threading

MODEL = Path(__file__).with_name("models") / "yunet.onnx"
CONFIDENCE = .7
SIDE = 640  # Longest side while detecting. Faces that matter to a caption are still over 40 pixels.
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _detector():
    import cv2
    return cv2.FaceDetectorYN.create(str(MODEL), "", (SIDE, SIDE), CONFIDENCE)


def face_boxes(image_path):
    """Return (left, top, right, bottom) for each face, as parts of the picture."""
    import cv2
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    height, width = image.shape[:2]
    scale = SIDE / max(width, height)
    size = max(16, round(width * scale)), max(16, round(height * scale))
    with _lock:
        detector = _detector()
        detector.setInputSize(size)
        _, found = detector.detect(cv2.resize(image, size))
    return [(float(x / size[0]), float(y / size[1]), float((x + w) / size[0]), float((y + h) / size[1]))
            for x, y, w, h in (row[:4] for row in (found if found is not None else ()))]
