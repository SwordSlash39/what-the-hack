"""Capture raw checkerboard views and fit a camera's fisheye lens."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout,
)

from app import Preview, label
from fisheye_lens import Lens, MIN_VIEWS, find_board, fit_lens, make_checkerboard, similar_view


class CalibrationDialog(QDialog):
    def __init__(self, get_frame, size, lens, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fisheye lens settings")
        self.resize(850, 490)
        self.get_frame = get_frame
        self.size = size
        self.lens = lens
        self.samples = []
        self.sequence = None
        self.captured_sequence = None
        self.pending = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration")
        self.finished.connect(self.close_worker)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(16)
        self.preview = Preview()
        self.preview.setMinimumSize(330, 245)
        self.preview.show_waiting("Waiting for a raw camera frame…")
        layout.addWidget(self.preview, 2)
        controls = QVBoxLayout()
        controls.setSpacing(8)
        layout.addLayout(controls, 1)
        controls.addWidget(label(lens.description, "label", wrap=True))
        controls.addWidget(label("Estimated horizontal field of view", "muted", wrap=True))
        self.fov = QSpinBox()
        self.fov.setRange(40, 175)
        self.fov.setSuffix("°")
        self.fov.setValue(lens.fov)
        self.fov.setAccessibleName("Estimated horizontal field of view")
        button_text = "Apply FOV" if lens.model == "division" else "Use estimated FOV"
        estimated = QPushButton(button_text)
        if lens.model == "division":
            estimated.setToolTip("Adjust distance estimates using the fitted photo correction.")
        estimated.clicked.connect(self.use_estimate)
        row = QHBoxLayout()
        row.addWidget(self.fov)
        row.addWidget(estimated)
        controls.addLayout(row)
        controls.addSpacing(7)
        controls.addWidget(label("Calibrate with a checkerboard", "label"))
        controls.addWidget(label(
            "Print the board and keep it flat. Capture it at different angles and distances, "
            "including near each edge. Keep the whole grid visible.",
            "muted", wrap=True,
        ))
        print_board = QPushButton("Save printable checkerboard…")
        print_board.clicked.connect(self.save_board)
        controls.addWidget(print_board)
        self.capture_button = QPushButton("Capture view")
        self.capture_button.clicked.connect(self.capture)
        controls.addWidget(self.capture_button)
        self.fit_button = QPushButton("Fit and save lens")
        self.fit_button.setObjectName("start")
        self.fit_button.clicked.connect(self.fit)
        controls.addWidget(self.fit_button)
        self.message = label(f"0 of {MIN_VIEWS} views captured. Aim for 12.", "muted", wrap=True)
        self.message.setMinimumHeight(44)
        controls.addWidget(self.message)
        controls.addStretch()
        close = QPushButton("Cancel")
        close.clicked.connect(self.reject)
        controls.addWidget(close)
        self.fit_button.setEnabled(False)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_view)
        self.timer.start(85)
        self.update_view()

    def _frame(self):
        frame = self.get_frame()
        if frame is not None and frame.image.shape[1::-1] == self.size:
            return frame
        return None

    def update_view(self):
        frame = self._frame()
        if frame is not None and frame.sequence != self.sequence:
            self.sequence = frame.sequence
            self.preview.show_frame(frame)
        busy = self.pending is not None
        self.capture_button.setEnabled(frame is not None and not busy)
        self.fit_button.setEnabled(not busy and len(self.samples) >= MIN_VIEWS)
        if not busy or not self.pending.done():
            return
        future, self.pending = self.pending, None
        try:
            result = future.result()
        except (ValueError, cv2.error) as error:
            self.message.setText(str(error).splitlines()[0])
            return
        if isinstance(result, Lens):
            self.lens = result
            self.accept()
            return
        if result is None:
            self.message.setText("Grid not found. Hold the full board in view and capture again.")
        elif similar_view(result, self.samples, self.size):
            self.message.setText("That view matches a previous one. Move or tilt the board.")
        else:
            self.samples.append(result)
            self.message.setText(f"{len(self.samples)} views accepted. Minimum {MIN_VIEWS}, aim for 12.")

    def capture(self):
        frame = self._frame()
        if frame is None or self.pending is not None:
            return
        if self.captured_sequence == frame.sequence:
            self.message.setText("Waiting for a fresh camera frame.")
            return
        self.captured_sequence = frame.sequence
        self.pending = self.worker.submit(find_board, frame.image)
        self.message.setText("Finding checkerboard corners…")
        self.update_view()

    def fit(self):
        if self.pending is not None:
            return
        self.pending = self.worker.submit(fit_lens, list(self.samples), self.size, self.fov.value())
        self.message.setText("Fitting the camera lens…")
        self.update_view()

    def use_estimate(self):
        self.lens = self.lens.with_estimated_fov(self.fov.value())
        self.accept()

    def save_board(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save checkerboard", "Fisheye checkerboard.png", "PNG image (*.png)")
        if path:
            try:
                _, png = cv2.imencode(".png", make_checkerboard())
                Path(path).write_bytes(png.tobytes())
            except OSError:
                self.message.setText("Could not write the checkerboard to that location.")

    def close_worker(self):
        self.timer.stop()
        self.worker.shutdown(wait=False, cancel_futures=True)
