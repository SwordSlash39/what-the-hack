"""Capture and inference workers. Each keeps only its newest frame or request."""

import logging
from dataclasses import dataclass, field
from threading import Condition, Thread
from time import perf_counter, sleep

import cv2
from cv2_enumerate_cameras import enumerate_cameras
from numpy import ndarray

from detectors import Detection, ModelSpec, SocketDetector


@dataclass(frozen=True)
class Camera:
    key: str
    name: str
    endpoints: tuple[tuple[int, int], ...]


def find_cameras():
    cameras = {}
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        for info in enumerate_cameras(backend):
            # Both Windows APIs append their own GUID to the same device path.
            key = info.path.casefold().split("#{", 1)[0] if info.path else f"{backend}:{info.index}"
            previous = cameras.get(key)
            endpoints = previous.endpoints if previous else ()
            cameras[key] = Camera(key, info.name, (*endpoints, (info.index, backend)))
    return sorted(cameras.values(), key=lambda camera: (not camera.key.startswith("\\"), camera.name.casefold()))


@dataclass(frozen=True)
class Frame:
    sequence: int
    image: ndarray
    captured_at: float = field(default_factory=perf_counter)


@dataclass(frozen=True)
class CameraState:
    status: str
    frame: Frame | None = None


class CameraStream:
    def __init__(self):
        self._condition = Condition()
        self._generation = 0
        self._camera = None
        self._state = CameraState("idle")
        self._closed = False
        self._thread = Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def select(self, camera):
        with self._condition:
            self._generation += 1
            self._camera = camera
            self._state = CameraState("opening" if camera else "idle")
            self._condition.notify()

    def snapshot(self):
        with self._condition:
            return self._state

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join(timeout=0.5)

    def _current(self, generation):
        with self._condition:
            return not self._closed and self._generation == generation

    def _publish(self, generation, state):
        with self._condition:
            if self._generation == generation and not self._closed:
                self._state = state

    def _run(self):
        generation = 0
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._generation != generation)
                if self._closed:
                    return
                generation, camera = self._generation, self._camera
            if camera is not None:
                self._capture(camera, generation)

    def _capture(self, camera, generation):
        sequence = 0
        for index, backend in camera.endpoints:
            if not self._current(generation):
                return
            capture = cv2.VideoCapture()
            try:
                if not capture.open(index, backend):
                    continue
                failures = 0
                while self._current(generation):
                    ok, image = capture.read()
                    if ok and image is not None and image.size:
                        sequence += 1
                        failures = 0
                        self._publish(generation, CameraState("live", Frame(sequence, image)))
                    else:
                        failures += 1
                        if failures == 8:
                            break
                        sleep(0.04)
            except cv2.error:
                logging.exception("Could not read from %s", camera.name)
            finally:
                capture.release()
        self._publish(generation, CameraState("unavailable"))


@dataclass(frozen=True)
class InferenceJob:
    run: int
    frame: Frame
    spec: ModelSpec
    confidence: float


@dataclass(frozen=True)
class Prediction:
    job: InferenceJob
    detections: tuple[Detection, ...] = ()
    ms: int = 0
    error: str = ""


class Inference:
    def __init__(self):
        self._condition = Condition()
        self._pending = None
        self._result = None
        self._closed = False
        self._thread = Thread(target=self._run, name="inference", daemon=True)
        self._thread.start()

    def submit(self, job):
        with self._condition:
            self._pending = job
            self._condition.notify()

    def snapshot(self):
        with self._condition:
            return self._result

    def clear(self):
        with self._condition:
            self._pending = self._result = None

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join(timeout=0.5)

    def _predict(self, job, model):
        started = perf_counter()
        detections = model.predict(job.frame.image, job.confidence)
        return Prediction(job, detections, round((perf_counter() - started) * 1000))

    def _run(self):
        models = {}
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                job, self._pending = self._pending, None
            try:
                if job.spec not in models:
                    models[job.spec] = SocketDetector(job.spec)
                    with self._condition:
                        if self._closed:
                            return
                        if self._pending is not None:
                            if self._pending.run != job.run:
                                continue
                            job, self._pending = self._pending, None
                result = self._predict(job, models[job.spec])
            except Exception as error:
                logging.exception("Prediction failed for %s", job.spec.name)
                result = Prediction(job, error=str(error) or type(error).__name__)
            with self._condition:
                self._result = result
                if result.error and self._pending is not None and self._pending.run == job.run:
                    self._pending = None
