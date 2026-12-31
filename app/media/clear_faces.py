"""Find faces with OpenCV's YuNet model, for placing captions and for cropping new clips.

It also finds turned and partly hidden faces that the Haar cascades miss. Older crops keep their own detector.
"""
from functools import lru_cache
from pathlib import Path
import threading

MODEL = Path(__file__).with_name("models") / "yunet.onnx"
CONFIDENCE = .7
SIDE = 640  # Longest side while detecting. Faces that matter to a caption are still over 40 pixels.
_lock = threading.Lock()


@lru_cache(maxsize=4)
def _detector(size):
    """One detector for each picture size, because changing the size of one costs time in every picture."""
    import cv2
    return cv2.FaceDetectorYN.create(str(MODEL), "", size, CONFIDENCE)


def find_faces(image, side=SIDE):
    """Return (left, top, right, bottom, confidence) for each face, with the edges as parts of the picture."""
    import cv2
    height, width = image.shape[:2]
    scale = side / max(width, height)
    size = max(16, round(width * scale)), max(16, round(height * scale))
    with _lock:
        _, found = _detector(size).detect(image if size == (width, height) else cv2.resize(image, size))
    return [(float(x / size[0]), float(y / size[1]), float((x + w) / size[0]), float((y + h) / size[1]), float(row[-1]))
            for row in (found if found is not None else ()) for x, y, w, h in (row[:4],)]


def face_boxes(image_path):
    """Return (left, top, right, bottom) for each face in a saved picture."""
    import cv2
    image = cv2.imread(str(image_path))
    return [] if image is None else [face[:4] for face in find_faces(image)]
