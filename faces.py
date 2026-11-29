"""Local YuNet face detection and SFace recognition for the camera preview."""

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Condition, Thread
from time import perf_counter

import cv2
import numpy as np

from detectors import Detection, cached_model
from live import Frame


FACE_DIR = Path(__file__).resolve().parent / "faces"
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FACE_DETECTOR = (
    "face_detection_yunet",
    "face_detection_yunet_2023mar.onnx",
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)
FACE_RECOGNIZER = (
    "face_recognition_sface",
    "face_recognition_sface_2021dec.onnx",
    "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
)
FACE_FRAME_SIZE = 640
GALLERY_REFRESH_SECONDS = 2
MATCH_THRESHOLD = 0.48
MATCH_MARGIN = 0.05


def _weights(model):
    folder, asset, digest = model
    return str(cached_model(asset, digest, f"{ZOO}{folder}/{asset}"))


class FaceRecognizer:
    def __init__(self, directory=FACE_DIR):
        self.directory = directory
        self.detector = cv2.FaceDetectorYN.create(_weights(FACE_DETECTOR), "", (320, 320), 0.75, 0.3, 500)
        self.recognizer = None
        self.model_load = None
        self.warning = ""
        self.files = {}
        self.names = np.array([], dtype=str)
        self.embeddings = np.empty((0, 128), dtype=np.float32)
        self.next_scan = 0.0
        self.message = ""

    @staticmethod
    def _load_name_model(result):
        try:
            model = cv2.FaceRecognizerSF.create(_weights(FACE_RECOGNIZER), "")
            result.put((model, ""))
        except Exception as error:
            logging.exception("Face name model failed to load")
            result.put((None, str(error) or type(error).__name__))

    def _name_model_ready(self):
        if self.recognizer is not None:
            return True
        if self.warning:
            return False
        if self.model_load is None:
            self.model_load = SimpleQueue()
            Thread(target=self._load_name_model, args=(self.model_load,), name="face-name-model", daemon=True).start()
        try:
            self.recognizer, self.warning = self.model_load.get_nowait()
        except Empty:
            return False
        return self.recognizer is not None

    def _detect(self, image):
        height, width = image.shape[:2]
        factor = min(1.0, FACE_FRAME_SIZE / max(height, width))
        scaled_width, scaled_height = round(width * factor), round(height * factor)
        if min(scaled_width, scaled_height) < 32:
            return ()
        scaled = image if factor == 1 else cv2.resize(
            image, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA,
        )
        self.detector.setInputSize((scaled_width, scaled_height))
        _, faces = self.detector.detect(scaled)
        if faces is None:
            return ()
        faces[:, :14:2] *= width / scaled_width
        faces[:, 1:14:2] *= height / scaled_height
        return faces

    def _embedding(self, image, face):
        try:
            aligned = self.recognizer.alignCrop(image, face)
            vector = self.recognizer.feature(aligned).flatten()
        except cv2.error:
            return None
        norm = np.linalg.norm(vector)
        return vector / norm if np.isfinite(norm) and norm > 0 else None

    def _reference(self, path):
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            faces = self._detect(image)
            if len(faces) == 1:
                return self._embedding(image, faces[0])
        except (OSError, cv2.error):
            return None
        return None

    def _refresh_gallery(self):
        now = perf_counter()
        if now < self.next_scan:
            return
        self.next_scan = now + GALLERY_REFRESH_SECONDS
        self.directory.mkdir(exist_ok=True)
        photos = [path for path in sorted(self.directory.iterdir())
                  if path.suffix.lower() in PHOTO_EXTENSIONS and path.is_file()]
        if photos and not self._name_model_ready():
            self.message = "Names unavailable. Toggle to retry." if self.warning else "Loading name-matching model…"
            if not self.warning:
                self.next_scan = now + 0.25
            return
        files = {}
        for path in photos:
            try:
                stat = path.stat()
            except OSError:
                continue
            stamp = (stat.st_mtime_ns, stat.st_size)
            previous = self.files.get(path)
            files[path] = previous if previous is not None and previous[0] == stamp else (stamp, self._reference(path))
        self.files = files
        indexed = [(path.stem, vector) for path, (_, vector) in files.items() if vector is not None]
        self.names = np.array([name for name, _ in indexed], dtype=str)
        self.embeddings = np.stack([vector for _, vector in indexed]) if indexed else np.empty((0, 128), dtype=np.float32)
        names = len(set(self.names.tolist()))
        self.message = f"{names} {'name' if names == 1 else 'names'} indexed"
        if skipped := len(files) - len(indexed):
            self.message += f" · {skipped} {'photo' if skipped == 1 else 'photos'} skipped"

    def _name(self, image, face):
        if self.names.size:
            vector = self._embedding(image, face)
            if vector is not None:
                scores = self.embeddings @ vector
                best = int(np.argmax(scores))
                label = self.names[best]
                if scores[best] >= MATCH_THRESHOLD and not np.any(
                    (self.names != label) & (scores > scores[best] - MATCH_MARGIN)
                ):
                    return str(label)
        return "Unknown"

    def recognize(self, image):
        self._refresh_gallery()
        height, width = image.shape[:2]
        detections = []
        for face in self._detect(image):
            x, y, w, h = (float(value) for value in face[:4])
            x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(width, x + w), min(height, y + h)
            if x2 > x1 and y2 > y1:
                detections.append(Detection((x1, y1, x2, y2), float(face[-1]), self._name(image, face)))
        return tuple(detections)


@dataclass(frozen=True)
class PreviewFrame:
    order: int
    frame: Frame
    detections: tuple[Detection, ...]
    show_confidence: bool
    target_angle: float | None


@dataclass(frozen=True)
class FaceResult:
    preview: PreviewFrame
    detections: tuple[Detection, ...]


@dataclass(frozen=True)
class FaceState:
    result: FaceResult | None = None
    ready: bool = False
    message: str = "Preparing face models…"
    error: str = ""
    warning: str = ""


class FaceWorker:
    """Analyze the latest preview frame without blocking socket inference."""

    def __init__(self):
        self._condition = Condition()
        self._generation = 0
        self._job = None
        self._state = FaceState()
        self._closed = False
        self._reload_models = False
        self._thread = Thread(target=self._run, name="face-recognition", daemon=True)
        self._thread.start()

    def submit(self, preview):
        with self._condition:
            if not self._closed and not self._state.error:
                self._job = (self._generation, preview)
                self._condition.notify()

    def snapshot(self):
        with self._condition:
            return self._state

    def clear(self, *, retry=False):
        with self._condition:
            self._generation += 1
            self._job = None
            if retry and (self._state.error or self._state.warning):
                self._reload_models = True
                self._state = FaceState()
            else:
                self._state = replace(self._state, result=None)

    def close(self):
        with self._condition:
            self._closed = True
            self._job = None
            self._condition.notify()
        self._thread.join(timeout=0.5)

    def _run(self):
        recognizer = None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._job is not None)
                if self._closed:
                    return
                generation, preview = self._job
                self._job = None
                if self._reload_models:
                    recognizer = None
                    self._reload_models = False
            try:
                if recognizer is None:
                    recognizer = FaceRecognizer()
                detections = recognizer.recognize(preview.frame.image)
                count = len(detections)
                face_message = f"{count} {'face' if count == 1 else 'faces'}" if count else "No face detected"
                state = FaceState(
                    FaceResult(preview, detections), True, f"{face_message} · {recognizer.message}",
                    warning=recognizer.warning,
                )
            except Exception as error:
                logging.exception("Face preview failed")
                recognizer = None
                state = FaceState(
                    message="Face recognition unavailable. Toggle to retry.",
                    error=str(error) or type(error).__name__,
                )
            with self._condition:
                if generation == self._generation and not self._closed:
                    self._state = state
                    if state.error:
                        self._job = None
