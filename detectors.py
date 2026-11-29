"""The two socket-trained Plug to Place detectors."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen


MODEL_DIR = Path(__file__).resolve().parent / ".models"
WEIGHTS_URL = (
    "https://raw.githubusercontent.com/markscanlonucd/plugtoplace/"
    "3a6a13982d823a368e5b6e58008d2a31e456afb9/"
    "1.%20Socket%20detection/Yolo%20weights/"
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    asset: str
    sha256: str


MODELS = (
    ModelSpec(
        "YOLO11 Small",
        "Socket detector tuned for a faster live preview.",
        "PlugSocket_yolo11s_e200_k5.pt",
        "a282ef6f59464ad2110433e7a9a35e1f4680447b86cf8f911ec6454f126f3666",
    ),
    ModelSpec(
        "YOLOv8 Medium",
        "A larger socket detector with a slower inference rate.",
        "PlugSocket_v8m_2328_e233.pt",
        "95f5b77bc69e431f82fa880271da8683e5e7d3c0513f84c5326c30192f69bbed",
    ),
)


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    score: float
    caption: str = "Socket"

    @property
    def center(self):
        x1, y1, x2, y2 = self.xyxy
        return round((x1 + x2) / 2), round((y1 + y2) / 2)


def cached_weights(spec):
    return cached_model(spec.asset, spec.sha256, WEIGHTS_URL + spec.asset)


def cached_model(asset, sha256, url):
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / asset
    if path.is_file():
        with path.open("rb") as current:
            if hashlib.file_digest(current, "sha256").hexdigest() == sha256:
                return path

    temp = None
    try:
        request = Request(url, headers={"User-Agent": "Socket Tracker/1.0"})
        with urlopen(request, timeout=25) as response:
            with tempfile.NamedTemporaryFile(dir=MODEL_DIR, suffix=".part", delete=False) as target:
                temp = Path(target.name)
                digest = hashlib.sha256()
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    target.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError("The downloaded checkpoint failed its checksum.")
        temp.replace(path)
        return path
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_runtime():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(MODEL_DIR / "settings"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "true")

    import torch
    import torchvision  # Preload the native NMS operator before starting the Qt application.
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    SETTINGS.update({"sync": False})
    return torch, YOLO


class SocketDetector:
    def __init__(self, spec):
        path = cached_weights(spec)
        torch, YOLO = load_runtime()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.model = YOLO(path, task="detect")
        self.socket_class = next(
            class_id for class_id, name in self.model.names.items() if name.lower() == "socket"
        )

    def predict(self, image, confidence, *, image_size=640):
        result = self.model.predict(
            image, device=self.device, imgsz=image_size, conf=confidence, iou=0.45,
            classes=[self.socket_class], max_det=15, verbose=False,
        )[0]
        rows = result.boxes.data.cpu().tolist()
        detections = [Detection(tuple(row[:4]), row[4]) for row in rows]
        return tuple(sorted(detections, key=lambda detection: detection.score, reverse=True))
