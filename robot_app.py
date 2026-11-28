"""Live fisheye socket tracking with opt-in ESP32 robot approach."""

import sys
from math import isfinite
from time import perf_counter

import cv2
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QAbstractSpinBox, QFrame, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout

from app import label, main
from fisheye_app import FISHEYE_STYLE, FisheyeTracker
from robot_drive import Approach, DriveSettings, Observation
from robot_link import RobotLink
from socket_geometry import ground_position


MAX_FRAME_AGE = 0.65
ROBOT_STYLE = FISHEYE_STYLE + """
QPushButton#stopRobot {
    background: #723a39; border-color: #b77571; color: #fff1ee; font-weight: 700;
}
QPushButton#stopRobot:hover { background: #884743; }
"""


class RobotTracker(FisheyeTracker):
    title = "Socket Robot"
    subtitle = "Live camera and approach to a selected Type G socket"

    def __init__(self, *, link_factory=RobotLink):
        self.approach = None
        self.motion = None
        self.frames_after = 0.0
        self.last_sequence = 0
        super().__init__()
        self.link = link_factory(self)
        self.link.status_changed.connect(self._show_link)
        self.link.completed.connect(self._movement_ended)
        self.link.fault.connect(self._link_fault)
        self._show_link(self.link.status)
        self.resize(1152, 800)
        self.setMinimumSize(940, 680)

    def _build(self):
        super()._build()
        self.port.removeItem(2)

        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(7)
        self.robot_status = label("", "muted", wrap=True)
        self.drive_status = label("Start the camera and bring the socket into view.", "label", wrap=True)
        layout.addWidget(self.robot_status)
        layout.addWidget(self.drive_status)

        self.standoff = self._drive_input(30, 300, 50, " cm", "Minimum estimated floor distance to the socket.")
        self.speed = self._drive_input(5, 150, 25, " cm/s", "Measure how far the robot drives in one second.")
        self.turn_rate = self._drive_input(20, 360, 90, "°/s", "Measure how far the robot rotates in one second.")
        fields = QHBoxLayout()
        fields.addLayout(self._input("Stop distance", self.standoff), 1)
        fields.addLayout(self._input("Drive speed", self.speed), 1)
        fields.addLayout(self._input("Turn speed", self.turn_rate), 1)
        layout.addLayout(fields)

        buttons = QHBoxLayout()
        self.start_drive = QPushButton("Start approach")
        self.start_drive.setObjectName("start")
        self.start_drive.setEnabled(False)
        self.start_drive.clicked.connect(self._start_approach)
        stop = QPushButton("Stop robot  ·  Esc")
        stop.setObjectName("stopRobot")
        stop.clicked.connect(self._operator_stop)
        self.stop_shortcut = QShortcut(QKeySequence("Escape"), self)
        self.stop_shortcut.activated.connect(self._operator_stop)
        buttons.addWidget(self.start_drive, 1)
        buttons.addWidget(stop)
        layout.addLayout(buttons)
        self.preview_column.addWidget(card)

        self.port.currentIndexChanged.connect(self._settings_changed)
        for control in (self.camera_height, self.camera_tilt, self.standoff, self.speed, self.turn_rate):
            control.valueChanged.connect(self._settings_changed)

    @staticmethod
    def _drive_input(minimum, maximum, initial, unit, description):
        field = QSpinBox()
        field.setRange(minimum, maximum)
        field.setValue(initial)
        field.setSuffix(unit)
        field.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        field.setKeyboardTracking(False)
        field.setAccessibleDescription(description)
        field.setToolTip(description)
        return field

    def _show_link(self, message):
        self.robot_status.setText(message)
        self._enable_start()

    def _enable_start(self):
        self.start_drive.setEnabled(self.link.ready and self.running and self.approach is None)

    def _disarm(self, message, *, send_stop=True):
        self.approach = None
        self.motion = None
        if send_stop:
            self.link.stop()
        self.drive_status.setText(message)
        self._enable_start()

    def _operator_stop(self):
        self._disarm("Approach stopped.")

    def _settings_changed(self):
        if self.approach is not None:
            self._disarm("Settings changed. Start the approach again when ready.")

    def _reset_prediction(self):
        self._settings_changed()
        super()._reset_prediction()

    def configure_lens(self):
        self._settings_changed()
        super().configure_lens()

    def _link_fault(self, message):
        if self.approach is not None:
            self._disarm(message, send_stop=False)

    def _fresh_prediction(self, now):
        camera = self.stream.snapshot()
        if (not self.running or camera.status != "live" or camera.frame is None
                or now - camera.frame.captured_at > MAX_FRAME_AGE):
            return None
        prediction = self.inference.snapshot()
        if (prediction is None or prediction.job.run != self.run or prediction.error
                or now - prediction.job.frame.captured_at > MAX_FRAME_AGE):
            return None
        return prediction

    def _observation(self, prediction):
        target = prediction.target
        if target is None:
            return None
        frame = prediction.corrected
        x1, y1, x2, y2 = target.plate.xyxy
        width, height = frame.image.shape[1::-1]
        # A clipped plate provides the wrong scale for a forward move.
        if not (2 < x1 < x2 < width - 3 and 2 < y1 < y2 < height - 3):
            return None
        position = ground_position(
            target.plate, target.pick(self.port.currentIndex()), prediction.intrinsics,
            (width, height), self.camera_tilt.value(),
        )
        if position is None or not all(isfinite(value) for value in position):
            return None
        return Observation(*position, tracked=prediction.tracked)

    def _start_approach(self):
        if not self.link.ready or self.approach is not None:
            return
        prediction = self._fresh_prediction(perf_counter())
        observation = self._observation(prediction) if prediction is not None else None
        if observation is None or observation.tracked:
            self.drive_status.setText("Wait for YOLO to detect the complete faceplate before starting.")
            return
        settings = DriveSettings(self.standoff.value(), self.speed.value(), self.turn_rate.value())
        self.approach = Approach(observation, settings)
        self.last_sequence = 0
        self.frames_after = 0.0
        self.drive_status.setText(f"Approaching the {self.port.currentText().lower()}…")
        self._enable_start()

    def _movement_ended(self, move_id):
        if self.motion is None or self.motion[0] != move_id:
            return
        pulse = self.motion[1]
        self.motion = None
        self.frames_after = perf_counter()
        self.approach.completed(pulse, self.frames_after)

    def tick(self):
        super().tick()
        now = perf_counter()
        self.link.poll(now)
        self._enable_start()
        if self.approach is None:
            return
        prediction = self._fresh_prediction(now)
        if prediction is None:
            self._disarm("Camera or detector feed stalled. Approach stopped.")
            return
        frame = prediction.job.frame
        if frame.sequence <= self.last_sequence or frame.captured_at <= self.frames_after:
            return
        self.last_sequence = frame.sequence
        observation = self._observation(prediction)
        if self.motion is not None:
            if self.motion[1].direction == "forward":
                self._check_forward(observation, now)
            return
        decision = self.approach.decide(observation, now)
        if decision.finished:
            self._disarm(decision.status)
        else:
            self.drive_status.setText(decision.status)
            if decision.pulse is not None:
                move_id = self.link.move(decision.pulse)
                if move_id is not None:
                    self.motion = (move_id, decision.pulse)

    def _check_forward(self, observation, now):
        if not self.approach.matches_target(observation):
            self.motion = None
            self.frames_after = now
            self.link.stop()
            if self.approach is not None:
                self.drive_status.setText("Socket lost. Pausing forward motion to recover.")
        elif not observation.tracked and observation.distance <= self.approach.settings.standoff + 2:
            self._disarm("Reached the estimated stop distance.")

    def closeEvent(self, event):
        self.timer.stop()
        self.approach = None
        self.motion = None
        self.link.close()
        super().closeEvent(event)


def run():
    cv2.setNumThreads(2)
    return main(RobotTracker, ROBOT_STYLE)


if __name__ == "__main__":
    sys.exit(run())
