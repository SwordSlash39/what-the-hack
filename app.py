"""Windows desktop app for live Type G wall-socket detection."""

import logging
import sys
from collections import Counter
from math import hypot

import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

from detectors import MODELS
from live import CameraStream, Inference, InferenceJob, find_cameras


STYLE = """
QWidget { background: #11171c; color: #e9eff2; font-family: 'Segoe UI'; font-size: 14px; }
QLabel { background: transparent; }
QLabel#title { font-size: 32px; font-weight: 700; }
QLabel#muted { color: #a7b7c1; }
QLabel#label { color: #deeaef; font-weight: 600; }
QLabel#metric { color: #e9eff2; font-size: 23px; font-weight: 600; }
QLabel#live { color: #8cecc0; font-weight: 600; }
QLabel#idle { color: #a7b7c1; font-weight: 600; }
QLabel#error { color: #ffbe9c; font-weight: 600; }
QFrame#card { background: #192229; border: 1px solid #2c3a45; border-radius: 12px; }
QComboBox, QPushButton {
    background: #24313a; border: 1px solid #3b4d5a; border-radius: 7px;
    padding: 7px 10px; min-height: 22px;
}
QComboBox { padding-right: 23px; }
QComboBox::drop-down { border: 0; width: 22px; }
QComboBox QAbstractItemView {
    color: #e9eff2; background: #24313a; selection-background-color: #395457;
    selection-color: #ffffff; outline: 0;
}
QPushButton:hover, QComboBox:hover { background: #2d3e49; }
QPushButton:focus, QComboBox:focus, QSlider:focus { border: 1px solid #91e8bf; }
QPushButton:disabled, QComboBox:disabled { color: #a7b7c1; background: #1c272e; }
QPushButton#start {
    background: #91e8bf; color: #10251e; font-weight: 700;
    border-color: #91e8bf; min-height: 28px;
}
QPushButton#start:hover { background: #aff5d3; }
QPushButton#start:focus { border-color: #ffffff; }
QPushButton#start:disabled { background: #344744; border-color: #344744; color: #b6c6c1; }
QSlider { background: transparent; border: 1px solid transparent; border-radius: 5px; }
QSlider::groove:horizontal { height: 5px; border-radius: 2px; background: #3d515d; }
QSlider::sub-page:horizontal { background: #64cba1; border-radius: 2px; }
QSlider::handle:horizontal { background: #a5efcb; width: 14px; margin: -5px 0; border-radius: 7px; }
"""


def label(text="", style="", *, wrap=False):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setWordWrap(wrap)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


class Selector(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#afc1ca"), 1.6))
        x, y = self.width() - 15, self.height() / 2
        painter.drawLine(QPointF(x - 4, y - 2), QPointF(x, y + 2))
        painter.drawLine(QPointF(x, y + 2), QPointF(x + 4, y - 2))


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(390, 320)
        self.setAccessibleName("Live camera preview with socket prediction boxes")
        self.image = QImage()
        self.detections = ()
        self.show_confidence = True
        self.message = "Start the camera to begin"
        self.sharpen_edges = False
        self.show_aim_guide = False
        self.target_angle = None

    def show_waiting(self, message):
        self.image = QImage()
        self.detections = ()
        self.message = message
        self.update()

    def show_frame(self, frame, detections=(), *, show_confidence=True, target_angle=None):
        pixels = frame.image
        if self.sharpen_edges:
            softened = cv2.GaussianBlur(pixels, (3, 3), 0.8)
            pixels = cv2.addWeighted(pixels, 1.45, softened, -0.45, 0)
        height, width = pixels.shape[:2]
        self.image = QImage(
            pixels.data, width, height, pixels.strides[0], QImage.Format.Format_BGR888,
        ).copy()
        self.detections = detections
        self.show_confidence = show_confidence
        self.target_angle = target_angle
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QColor("#2c3a45"))
        painter.setBrush(QColor("#0a1015"))
        painter.drawRoundedRect(bounds, 12, 12)
        if self.image.isNull():
            center = bounds.center() - QPointF(0, 24)
            painter.setPen(QPen(QColor("#668b84"), 2))
            for x, y in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                corner = center + QPointF(20 * x, 20 * y)
                painter.drawLine(corner, corner - QPointF(10 * x, 0))
                painter.drawLine(corner, corner - QPointF(0, 10 * y))
            painter.setPen(QColor("#c8d6df"))
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(
                QRectF(12, center.y() + 32, self.width() - 24, 60),
                Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap, self.message,
            )
            return

        content = bounds.adjusted(8, 8, -8, -8)
        scale = min(content.width() / self.image.width(), content.height() / self.image.height())
        width, height = self.image.width() * scale, self.image.height() * scale
        frame_rect = QRectF(content.center() - QPointF(width / 2, height / 2), content.size())
        frame_rect.setWidth(width)
        frame_rect.setHeight(height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(frame_rect, self.image)
        painter.setClipRect(frame_rect)
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        if self.show_aim_guide:
            target = self._display_box(frame_rect, scale, self.detections[0]).center() if self.detections else None
            self._draw_aim_guide(painter, frame_rect.center(), target, self.target_angle)
        for detection in reversed(self.detections):
            box = self._display_box(frame_rect, scale, detection)
            self._draw_detection(painter, frame_rect, box, detection, self.show_confidence)

    @staticmethod
    def _display_box(frame, scale, detection):
        x1, y1, x2, y2 = detection.xyxy
        left, top = frame.left() + x1 * scale, frame.top() + y1 * scale
        return QRectF(left, top, (x2 - x1) * scale, (y2 - y1) * scale)

    @staticmethod
    def _draw_cross(painter, center, arm):
        painter.drawLine(center - QPointF(arm, 0), center + QPointF(arm, 0))
        painter.drawLine(center - QPointF(0, arm), center + QPointF(0, arm))

    @staticmethod
    def _draw_aim_guide(painter, center, target, angle):
        dark = QColor("#10251e")
        mint = QColor("#9bffd0")
        if target is not None:
            painter.setPen(QPen(dark, 4))
            painter.drawLine(center, target)
            painter.setPen(QPen(mint, 1.5))
            painter.drawLine(center, target)

        painter.setPen(QPen(dark, 4))
        Preview._draw_cross(painter, center, 9)
        painter.setPen(QPen(QColor("#f3faf7"), 2))
        Preview._draw_cross(painter, center, 9)

        if target is None or angle is None:
            return
        delta = target - center
        length = hypot(delta.x(), delta.y())
        rounded = round(angle, 1)
        text = f"{rounded:+.1f}°" if rounded else "0.0°"
        width = painter.fontMetrics().horizontalAdvance(text) + 14
        midpoint = center + delta * 0.5
        if length < 0.5:
            midpoint -= QPointF(0, 23)
        elif length < width + 22:
            # Keep the two crosses visible when the target is close to the center.
            midpoint += QPointF(-delta.y(), delta.x()) * ((width / 2 + 10) / length)
        tag = QRectF(midpoint.x() - width / 2, midpoint.y() - 11, width, 22)
        painter.fillRect(tag, dark)
        painter.setPen(mint)
        painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _draw_detection(painter, frame, box, detection, show_confidence):
        mint = QColor("#9bffd0")
        painter.setPen(QPen(QColor("#0c211a"), 5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(box)
        painter.setPen(QPen(mint, 2))
        painter.drawRect(box)
        Preview._draw_cross(painter, box.center(), 5)
        text = f"{detection.caption} {detection.score:.0%}" if show_confidence else detection.caption
        width = painter.fontMetrics().horizontalAdvance(text) + 14
        left = max(frame.left(), min(box.left(), frame.right() - width))
        top = box.top() - 23 if box.top() >= frame.top() + 23 else box.top() + 2
        tag = QRectF(left, top, width, 22)
        painter.fillRect(tag, mint)
        painter.setPen(QColor("#10251e"))
        painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)


class SocketTracker(QMainWindow):
    title = "Socket Tracker"
    subtitle = "Singapore Type G wall sockets"

    def __init__(self, *, inference=None):
        super().__init__()
        self.setWindowTitle(self.title)
        self.resize(1130, 710)
        self.setMinimumSize(760, 550)
        self.stream = CameraStream()
        self.inference = inference if inference is not None else Inference()
        self.cameras = []
        self.running = False
        self.run = 0
        self.submitted = 0
        self.displayed = None
        self.failed = False
        self._build()
        self.refresh_cameras()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(30)

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(26, 20, 26, 20)
        layout.setSpacing(15)

        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(2)
        heading.addWidget(label(self.title, "title"))
        heading.addWidget(label(self.subtitle, "muted"))
        header.addLayout(heading)
        header.addStretch()
        self.status = label("○  Camera off", "idle")
        header.addWidget(self.status)
        layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)
        self.preview = Preview()
        self.preview_column = QVBoxLayout()
        self.preview_column.addWidget(self.preview, 1)
        body.addLayout(self.preview_column, 1)
        sidebar = QVBoxLayout()
        self.sidebar = sidebar
        sidebar.setSpacing(13)
        body.addLayout(sidebar)
        layout.addLayout(body, 1)

        controls, fields = self._card()
        sidebar.addWidget(controls)
        self.camera = Selector()
        self.camera.setAccessibleName("Camera")
        self.camera.currentIndexChanged.connect(self.change_camera)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_cameras)
        camera_row = QHBoxLayout()
        camera_row.setSpacing(7)
        camera_row.addWidget(self.camera, 1)
        camera_row.addWidget(refresh)
        fields.addWidget(label("Camera", "label"))
        fields.addLayout(camera_row)
        fields.addSpacing(6)

        self.model = Selector()
        self.model.setAccessibleName("Detector")
        self.model.addItems([spec.name for spec in MODELS])
        self.model.currentIndexChanged.connect(self.change_model)
        self.model_info = label(MODELS[0].description, "muted", wrap=True)
        fields.addWidget(label("Detector", "label"))
        fields.addWidget(self.model)
        fields.addWidget(self.model_info)
        fields.addSpacing(6)

        threshold = QHBoxLayout()
        threshold.addWidget(label("Minimum confidence", "label"))
        threshold.addStretch()
        self.threshold_value = label("30%", "muted")
        threshold.addWidget(self.threshold_value)
        self.threshold = QSlider(Qt.Orientation.Horizontal)
        self.threshold.setRange(5, 95)
        self.threshold.setValue(30)
        self.threshold.setTracking(False)
        self.threshold.setAccessibleName("Minimum confidence percentage")
        self.threshold.sliderMoved.connect(self.show_threshold)
        self.threshold.valueChanged.connect(self.change_threshold)
        fields.addLayout(threshold)
        fields.addWidget(self.threshold)
        fields.addSpacing(6)
        self.start = QPushButton("Start camera")
        self.start.setObjectName("start")
        self.start.clicked.connect(self.toggle_camera)
        fields.addWidget(self.start)

        results, readings = self._card()
        self.results_card = results
        sidebar.addWidget(results)
        readings.addWidget(label("Best prediction", "label"))
        self.position = label("—", "metric")
        readings.addWidget(self.position)
        self.summary = label("Waiting for the camera.", "muted", wrap=True)
        readings.addWidget(self.summary)
        sidebar.addStretch()

        footer = QHBoxLayout()
        self.detail = label("Select a camera and detector to begin.", "muted", wrap=True)
        self.performance = label("", "muted")
        footer.addWidget(self.detail, 1)
        footer.addWidget(self.performance)
        layout.addLayout(footer)

    @staticmethod
    def _card():
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(294)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 15, 16, 15)
        layout.setSpacing(7)
        return card, layout

    def selected_camera(self):
        index = self.camera.currentIndex()
        return self.cameras[index] if index >= 0 else None

    def refresh_cameras(self):
        selected = self.selected_camera()
        try:
            cameras = find_cameras()
        except Exception:
            logging.exception("Could not enumerate Windows cameras")
            self.detail.setText("Camera discovery failed. Try Refresh again.")
            return
        self.camera.blockSignals(True)
        self.camera.clear()
        self.cameras = cameras
        names = Counter(camera.name for camera in cameras)
        for index, camera in enumerate(cameras):
            name = f"{camera.name} ({index + 1})" if names[camera.name] > 1 else camera.name
            self.camera.addItem(name)
        if cameras:
            index = next((i for i, camera in enumerate(cameras) if selected and camera.key == selected.key), 0)
            self.camera.setCurrentIndex(index)
        self.camera.blockSignals(False)
        self.camera.setEnabled(bool(cameras))
        self.camera.setPlaceholderText("No cameras found" if not cameras else "")
        self.start.setEnabled(bool(cameras))
        if self.running and self.selected_camera() != selected:
            if cameras:
                self.change_camera()
            else:
                self.stop_camera()
        if not self.running:
            message = "Select a camera and detector to begin." if cameras else "Connect a camera, then click Refresh."
            self.detail.setText(message)
            self.preview.show_waiting("Start the camera to begin" if cameras else "Connect a camera to begin")

    def _set_status(self, text, style):
        if self.status.objectName() != style:
            self.status.setObjectName(style)
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)
        self.status.setText(text)

    def _reset_prediction(self):
        self.run += 1
        self.submitted = 0
        self.displayed = None
        self.failed = False
        self.inference.clear()
        self.position.setText("—")
        self.summary.setText("Waiting for a prediction." if self.running else "Waiting for the camera.")
        self.performance.clear()

    def change_camera(self):
        if self.running:
            self.stream.select(self.selected_camera())
            self._reset_prediction()
            self._set_status("○  Opening camera", "idle")
            self.preview.show_waiting("Opening camera…")
            self.detail.setText("Waiting for the first camera frame.")

    def change_model(self, index):
        self.model_info.setText(MODELS[index].description)
        self._reset_prediction()

    def show_threshold(self, value):
        self.threshold_value.setText(f"{value}%")

    def change_threshold(self, value):
        self.show_threshold(value)
        self._reset_prediction()

    def toggle_camera(self):
        if self.running:
            self.stop_camera()
        elif self.selected_camera() is not None:
            self.running = True
            self.start.setText("Stop camera")
            self.change_camera()

    def stop_camera(self):
        self.running = False
        self.stream.select(None)
        self._reset_prediction()
        self.start.setText("Start camera")
        self.preview.show_waiting("Start the camera to begin")
        self._set_status("○  Camera off", "idle")
        self.detail.setText("Camera stopped.")

    def tick(self):
        if not self.running:
            return
        state = self.stream.snapshot()
        if state.status == "unavailable":
            self.stop_camera()
            self.preview.show_waiting("Camera unavailable")
            self._set_status("○  Camera unavailable", "error")
            self.detail.setText("Reconnect the camera or close other apps using it, then try again.")
            return
        if state.frame is None:
            return
        self._set_status("●  Camera live", "live")
        prediction = self.inference.snapshot()
        if prediction and prediction.job.run == self.run:
            if prediction.error:
                self.failed = True
                self.position.setText("—")
                self.performance.clear()
                self.summary.setText("Detector unavailable.")
                self.detail.setText(f"{prediction.job.spec.name} failed. Switch detectors or restart the camera to retry.")
                self.detail.setToolTip(prediction.error)
            else:
                self.show_prediction(prediction)
        else:
            self.detail.setToolTip("")
            self.detail.setText(f"Preparing {MODELS[self.model.currentIndex()].name}…")
        if prediction is None or prediction.job.run != self.run or self.failed:
            stamp = ("preview", state.frame.sequence)
            if self.displayed != stamp:
                self.preview.show_frame(state.frame)
                self.displayed = stamp

        if not self.failed and state.frame.sequence > self.submitted:
            self.submitted = state.frame.sequence
            self.inference.submit(self.make_job(state.frame))

    def make_job(self, frame):
        return InferenceJob(self.run, frame, MODELS[self.model.currentIndex()], self.threshold.value() / 100)

    def show_prediction(self, prediction):
        stamp = ("prediction", prediction.job.frame.sequence)
        if self.displayed == stamp:
            return
        self.displayed = stamp
        self.preview.show_frame(prediction.job.frame, prediction.detections)
        self.detail.setToolTip("")
        height, width = prediction.job.frame.image.shape[:2]
        self.detail.setText(f"{self.selected_camera().name}   ·   {width} × {height}")
        self.performance.setText(f"{prediction.ms} ms inference")
        count = len(prediction.detections)
        if count:
            best = prediction.detections[0]
            x, y = best.center
            self.position.setText(f"({x}, {y}) px")
            self.summary.setText(f"{best.score:.0%} confidence · {count} {'socket' if count == 1 else 'sockets'}")
        else:
            self.position.setText("—")
            self.summary.setText("No socket detected.")

    def closeEvent(self, event):
        self.timer.stop()
        self.inference.close()
        self.stream.close()
        super().closeEvent(event)


def main(window_type=SocketTracker, stylesheet=STYLE):
    logging.basicConfig(level=logging.INFO)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(stylesheet)
    window = window_type()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
