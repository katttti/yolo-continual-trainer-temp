from pathlib import Path

from facenet_pytorch import MTCNN
from PIL import Image


class MTCNNFaceDetector:
    name = "mtcnn"

    def __init__(self, device: str = "cpu") -> None:
        self._detector = MTCNN(keep_all=False, device=device)

    def detect_box(self, image_path: Path) -> tuple[float, float, float, float] | None:
        image = Image.open(image_path).convert("RGB")
        boxes, _ = self._detector.detect(image)
        if boxes is None or len(boxes) == 0:
            return None

        x1, y1, x2, y2 = boxes[0]
        return float(x1), float(y1), float(x2), float(y2)
