"""Socket Tracker's fisheye, port selection and distance edition."""

import sys
from dataclasses import dataclass, replace
from time import perf_counter

import cv2
from numpy import ndarray
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QDialog, QDoubleSpinBox, QFrame, QHBoxLayout, QPushButton,
    QSpinBox, QVBoxLayout,
)

from app import STYLE, Selector, SocketTracker, label, main
from calibration_dialog import CalibrationDialog
from detectors import MODELS
from fisheye_lens import Lens, Rectifier, load_lens, save_lens
from live import Frame, Inference, InferenceJob, Prediction
from socket_geometry import Target, TargetTemplate, estimate_range, horizontal_turn, locate_target


FISHEYE_STYLE = STYLE + """
QDoubleSpinBox, QSpinBox {
    background: #24313a; border: 1px solid #3b4d5a; border-radius: 7px;
    padding: 5px 8px; min-height: 23px;
}
QDoubleSpinBox:focus, QSpinBox:focus { border-color: #91e8bf; }
QCheckBox { background: transparent; spacing: 7px; }
QCheckBox::indicator {
    width: 15px; height: 15px; border-radius: 4px;
    background: #24313a; border: 1px solid #719087;
}
QCheckBox::indicator:checked { background: #91e8bf; border: 2px solid #3c6556; }
QCheckBox:focus { outline: 1px solid #91e8bf; }
"""

PORTS = ("Left socket", "Right socket", "Full faceplate")
PIN_REFERENCE_SECONDS = 0.75
TRACK_DROPOUT_SECONDS = 3.0


@dataclass(frozen=True)
class FisheyeJob(InferenceJob):
    lens: Lens = Lens()


@dataclass(frozen=True)
class FisheyePrediction(Prediction):
    corrected: Frame | None = None
    target: Target | None = None
    raw_target: Target | None = None
    intrinsics: ndarray | None = None
    correction_ms: float = 0.0
    tracked: bool = False


class FisheyeInference(Inference):
    def __init__(self):
        self._lens_key = None
        self._rectifier = None
        self._pin_reference = None
        self._target_reference = None
        super().__init__()

    def _predict(self, job, model):
        started = perf_counter()
        image = job.frame.image
        size = image.shape[1::-1]
        key = (size, job.lens)
        if key != self._lens_key:
            self._rectifier = Rectifier(size, job.lens)
            self._lens_key = key
        rectifier = self._rectifier
        corrected = rectifier.correct(image)
        correction_ms = (perf_counter() - started) * 1000
        detections = model.predict(corrected, job.confidence, image_size=512)
        previous = None
        if self._pin_reference is not None:
            run, lens_key, observed, reference = self._pin_reference
            if run == job.run and lens_key == key and started - observed <= PIN_REFERENCE_SECONDS:
                previous = reference
        target = locate_target(corrected, detections, previous)
        if target is not None and target.localized_ports:
            self._pin_reference = (job.run, key, started, target)
        now = perf_counter()
        tracked = False
        if target is not None:
            template = TargetTemplate.capture(corrected, target)
            self._target_reference = (job.run, key, now, template) if template is not None else None
        elif self._target_reference is not None:
            run, lens_key, observed, template = self._target_reference
            if run == job.run and lens_key == key and now - observed <= TRACK_DROPOUT_SECONDS:
                matched = template.match(corrected)
                if matched is not None:
                    target = matched.target
                    tracked = True
                    self._target_reference = (run, lens_key, observed, matched)
            if not tracked:
                self._target_reference = None
        raw_target = None
        if target is not None:
            raw_target = replace(
                target,
                left=replace(target.left, xyxy=rectifier.raw_box(target.left.xyxy)),
                right=replace(target.right, xyxy=rectifier.raw_box(target.right.xyxy)),
                plate=replace(target.plate, xyxy=rectifier.raw_box(target.plate.xyxy)),
            )
        return FisheyePrediction(
            job, detections, round((perf_counter() - started) * 1000),
            corrected=replace(job.frame, image=corrected), target=target,
            raw_target=raw_target, intrinsics=rectifier.pinhole, correction_ms=correction_ms, tracked=tracked,
        )


class FisheyeTracker(SocketTracker):
    title = "Socket Tracker Fisheye"
    subtitle = "Singapore Type G dual sockets · 14.7 × 8.5 cm faceplate"

    def __init__(self):
        self.active_profile = None
        self.lens = Lens()
        super().__init__(inference=FisheyeInference())
        self.resize(1152, 706)
        self.setMinimumSize(825, 605)

    @staticmethod
    def _card():
        card, layout = SocketTracker._card()
        card.setFixedWidth(329)
        return card, layout

    def _build(self):
        super()._build()
        self.preview.sharpen_edges = True
        self.preview.show_aim_guide = True
        self.results_card.hide()
        self.model_info.hide()

        setup, controls = self._card()
        self.sidebar.insertWidget(1, setup)
        self.port = Selector()
        self.port.setAccessibleName("Target socket")
        self.port.addItems(PORTS)
        controls.addWidget(label("Target socket", "label"))
        controls.addWidget(self.port)

        lens_row = QHBoxLayout()
        self.correction = QCheckBox("Correct fisheye")
        self.correction.setChecked(True)
        self.correction.setToolTip("Show the corrected view or the original fisheye camera feed.")
        self.lens_button = QPushButton("Lens settings…")
        self.lens_button.setToolTip("Start the camera to adjust its field of view or calibrate with a checkerboard.")
        self.lens_button.setEnabled(False)
        self.lens_button.clicked.connect(self.configure_lens)
        lens_row.addWidget(self.correction)
        lens_row.addStretch()
        lens_row.addWidget(self.lens_button)
        controls.addLayout(lens_row)
        self.lens_info = label(self.lens.description, "muted", wrap=True)
        controls.addWidget(self.lens_info)

        self.camera_height = QDoubleSpinBox()
        self.camera_height.setRange(0, 600)
        self.camera_height.setDecimals(1)
        self.camera_height.setSuffix(" cm")
        self.camera_height.setSpecialValueText("Unset")
        self.camera_height.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.camera_height.setKeyboardTracking(False)
        self.camera_height.setAccessibleName("Camera height above the floor in centimetres")
        self.camera_height.setToolTip("Measure from the floor to the center of the camera lens.")
        self.camera_tilt = QSpinBox()
        self.camera_tilt.setRange(-60, 60)
        self.camera_tilt.setSuffix("°")
        self.camera_tilt.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.camera_tilt.setKeyboardTracking(False)
        self.camera_tilt.setAccessibleName("Camera tilt in degrees, positive is up")
        self.camera_tilt.setToolTip("Enter 0 for a level camera. Positive angles point upward.")
        pose = QHBoxLayout()
        pose.addLayout(self._input("Camera height", self.camera_height), 1)
        pose.addLayout(self._input("Tilt (+ up)", self.camera_tilt), 1)
        controls.addSpacing(3)
        controls.addLayout(pose)

        metrics = QFrame()
        metrics.setObjectName("card")
        metric_row = QHBoxLayout(metrics)
        metric_row.setContentsMargins(16, 11, 16, 11)
        metric_row.setSpacing(12)
        self.distance, self.distance_detail = self._metric(metric_row, "Distance to target")
        self.target_position, self.target_detail = self._metric(metric_row, "Target center")
        self.target_height, self.height_detail = self._metric(metric_row, "Height above floor")
        self.preview_column.addWidget(metrics)
        self._clear_metrics("Waiting for the camera.")

        self.port.currentIndexChanged.connect(self.redisplay)
        self.correction.toggled.connect(self.redisplay)
        self.camera_height.valueChanged.connect(self.redisplay)
        self.camera_tilt.valueChanged.connect(self.redisplay)

    @staticmethod
    def _input(title, control):
        layout = QVBoxLayout()
        layout.setSpacing(4)
        layout.addWidget(label(title, "label"))
        layout.addWidget(control)
        return layout

    @staticmethod
    def _metric(row, title):
        layout = QVBoxLayout()
        layout.setSpacing(2)
        layout.addWidget(label(title, "label"))
        value = label("—", "metric")
        detail = label("", "muted", wrap=True)
        detail.setMinimumHeight(35)
        layout.addWidget(value)
        layout.addWidget(detail)
        row.addLayout(layout, 1)
        return value, detail

    def _clear_metrics(self, message):
        for metric in (self.distance, self.target_position, self.target_height):
            metric.setText("—")
        self.distance_detail.setText(message)
        self.target_detail.setText("")
        self.height_detail.setText("")

    def _reset_prediction(self):
        super()._reset_prediction()
        self._clear_metrics("Waiting for a prediction." if self.running else "Waiting for the camera.")

    def make_job(self, frame):
        self.set_active_lens(frame)
        return FisheyeJob(
            self.run, frame, MODELS[self.model.currentIndex()], self.threshold.value() / 100, self.lens,
        )

    def set_active_lens(self, frame):
        camera = self.selected_camera()
        key = (camera.key, frame.image.shape[1::-1])
        if self.active_profile != key:
            self.active_profile = key
            self.lens = load_lens(*key)
            self.lens_info.setText(self.lens.description)

    def tick(self):
        super().tick()
        state = self.stream.snapshot()
        self.lens_button.setEnabled(self.running and state.frame is not None)
        if self.failed:
            self._clear_metrics("Detector unavailable.")

    def configure_lens(self):
        frame = self.stream.snapshot().frame
        if frame is None:
            return
        self.set_active_lens(frame)
        key = self.active_profile
        dialog = CalibrationDialog(lambda: self.stream.snapshot().frame, key[1], self.lens, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.lens = dialog.lens
        try:
            save_lens(*key, self.lens)
        except OSError:
            self.lens_info.setText(f"{self.lens.description} · Session only")
        else:
            self.lens_info.setText(self.lens.description)
        self._reset_prediction()

    def redisplay(self):
        self.displayed = None
        self.preview.reset_faces()
        prediction = self.inference.snapshot()
        if self.running and prediction and prediction.job.run == self.run and not prediction.error:
            self.show_prediction(prediction)

    def show_prediction(self, prediction):
        stamp = ("prediction", prediction.job.frame.sequence)
        if self.displayed == stamp:
            return
        self.displayed = stamp
        corrected = self.correction.isChecked()
        frame = prediction.corrected if corrected else prediction.job.frame
        target = prediction.target
        mode = "Corrected view" if corrected else "Raw view"
        self.detail.setToolTip("")
        self.detail.setText(f"{self.selected_camera().name}   ·   {mode}")
        self.performance.setText(f"{prediction.ms} ms per analyzed frame")
        self.performance.setToolTip(f"Fisheye correction: {prediction.correction_ms:.1f} ms")
        if target is None:
            self.preview.show_frame(frame)
            message = "Keep both sockets in view." if prediction.detections else "No socket detected."
            self._clear_metrics(message)
            return

        side = self.port.currentIndex()
        selected = target.pick(side)
        overlay = selected if corrected else prediction.raw_target.pick(side)
        estimated = side < 2 and not target.localized_ports
        caption = PORTS[side]
        if prediction.tracked:
            caption += " (tracking)"
        elif estimated:
            caption += " (est.)"
        overlay = replace(overlay, caption=caption)
        angle = horizontal_turn(selected, prediction.intrinsics, prediction.corrected.image.shape[1])
        self.preview.show_frame(frame, (overlay,), show_confidence=not prediction.tracked, target_angle=angle)
        x, y = overlay.center
        self.target_position.setText(f"({x}, {y}) px")
        if prediction.tracked:
            self.target_detail.setText("Tracking between detections")
        elif estimated:
            self.target_detail.setText("Estimated pin opening")
        else:
            self.target_detail.setText(f"{PORTS[side]} · {overlay.score:.0%} YOLO")
        camera_height = self.camera_height.value() or None
        result = estimate_range(target.plate, selected, prediction.intrinsics, camera_height, self.camera_tilt.value())
        self.distance.setText(f"≈ {result.distance:.0f} cm")
        source = prediction.job.lens.range_source
        self.distance_detail.setText(f"{target.plate_source} · {source}")
        if result.height is None:
            self.target_height.setText("—")
            self.height_detail.setText("Enter the camera height")
        else:
            self.target_height.setText(f"≈ {result.height:.0f} cm")
            self.height_detail.setText("From entered height and tilt")


def run():
    cv2.setNumThreads(2)
    return main(FisheyeTracker, FISHEYE_STYLE)


if __name__ == "__main__":
    sys.exit(run())
