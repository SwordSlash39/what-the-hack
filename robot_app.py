"""Live fisheye socket tracking with opt-in ESP32 robot approach."""

import sys
from math import isfinite
from time import perf_counter

import cv2
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication, QAbstractSpinBox, QCheckBox, QFrame, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout

from app import label, main
from fisheye_app import FISHEYE_STYLE, FisheyeTracker
from robot_drive import Approach, DriveSettings, LIFT_TOLERANCE_CM, Observation, Pulse
from robot_link import RobotLink
from socket_geometry import ground_position


MAX_FRAME_AGE = 0.65
FORWARD_BEARING_LIMIT = 9.0
AUTO_MIN_PULSE_MS = 800  # Avoid very short motor starts; never overrides an emergency stop.
AUTO_MAX_PULSE_MS = 3000  # Requires matching ESP32 firmware MAX_MOVE_MS.
AUTO_FAR_DISTANCE_CM = 200  # At or beyond this distance, use the longest pulse.
AUTO_MAX_FORWARD_MS = 20000  # Maximum forward travel per activation; re-arm manually.
AUTO_MAX_TURN_MS = 6000
MIN_SAFE_CLEARANCE_CM = 10  # A zero requested standoff is not a collision sensor.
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
        self.held_direction = None
        self.auto_waiting = False
        self.auto_retry_at = 0.0
        self.auto_last_attempt = 0.0
        self.auto_forward_ms = 0
        self.auto_turn_ms = 0
        self.auto_last_frame = -1
        super().__init__()
        self.link = link_factory(self)
        self.camera_height.setValue(40.0)
        self.link.status_changed.connect(self._show_link)
        self.link.completed.connect(self._movement_ended)
        self.link.fault.connect(self._link_fault)
        self._show_link(self.link.status)
        QApplication.instance().installEventFilter(self)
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

        self.standoff = self._drive_input(0, 300, 0, " cm", "Estimated floor distance, not physical clearance. Calibrate carefully; use Stop/Esc if too close.")
        self.speed = self._drive_input(5, 150, 10, " cm/s", "Starting speed. Updated from fresh camera detections during the approach.")
        self.turn_rate = self._drive_input(20, 360, 90, "°/s", "Starting turn rate. Left and right are updated separately during the approach.")
        fields = QHBoxLayout()
        fields.addLayout(self._input("Stop distance", self.standoff), 1)
        fields.addLayout(self._input("Drive speed", self.speed), 1)
        fields.addLayout(self._input("Turn speed", self.turn_rate), 1)
        layout.addLayout(fields)

        lift = QHBoxLayout()
        self.align_lift = QCheckBox("Align height at stop distance")
        self.align_lift.setChecked(True)
        self.align_lift.setToolTip("Align camera to the socket earth pinhole after approaching, then apply the extra lift offset.")
        self.lift_offset = self._drive_input(
            -100, 100, 0, " cm", "Height of the tool center relative to the lens. Positive means the tool is above the lens.",
        )
        self.lift_up = QPushButton("Lift up")
        self.lift_down = QPushButton("Lift down")
        self.lift_up.clicked.connect(lambda: self._jog_lift("up"))
        self.lift_down.clicked.connect(lambda: self._jog_lift("down"))
        lift.addWidget(self.align_lift, 1)
        lift.addLayout(self._input("Tool offset", self.lift_offset), 1)
        lift.addWidget(self.lift_up)
        lift.addWidget(self.lift_down)
        layout.addLayout(lift)
        self.extra_lift = self._drive_input(0, 2000, 400, " ms", "Extra upward lift after camera reaches the earth pinhole height. Tune for the plug below the camera.")
        offset_row = QHBoxLayout()
        offset_row.addLayout(self._input("Extra lift after alignment", self.extra_lift), 1)
        offset_row.addWidget(label("Hold arrow keys to drive manually; release to stop.", "muted", wrap=True), 2)
        layout.addLayout(offset_row)
        self.lift_detail = label("Height alignment requires a visible faceplate.", "muted", wrap=True)
        layout.addWidget(self.lift_detail)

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
        self.keep_approaching = QCheckBox("Keep auto approach on")
        self.keep_approaching.setToolTip("Virtual held arrow: continuously steer toward a freshly detected socket. Stops if tracking is lost or travel limit is reached.")
        self.keep_approaching.toggled.connect(self._auto_toggled)
        buttons.addWidget(self.keep_approaching)
        buttons.addWidget(self.start_drive, 1)
        buttons.addWidget(stop)
        layout.addLayout(buttons)
        self.preview_column.addWidget(card)

        self.port.currentIndexChanged.connect(self._settings_changed)
        self.align_lift.toggled.connect(self._settings_changed)
        for control in (self.camera_height, self.camera_tilt, self.standoff, self.speed, self.turn_rate, self.lift_offset, self.extra_lift):
            control.valueChanged.connect(self._settings_changed)
        self.lift_offset.valueChanged.connect(self.redisplay)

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
        idle = self.link.ready and self.approach is None and self.motion is None and self.link.pending is None
        self.start_drive.setEnabled(idle and self.running and self.held_direction is None and not self.auto_waiting)
        self.align_lift.setEnabled(self.link.supports_lift)
        self.lift_offset.setEnabled(self.link.supports_lift)
        self.lift_up.setEnabled(idle and self.link.supports_lift)
        self.lift_down.setEnabled(idle and self.link.supports_lift)

    def _disarm(self, message, *, send_stop=True):
        self.auto_waiting = False
        self.approach = None
        self.motion = None
        if send_stop:
            self.link.stop()
        self.drive_status.setText(message)
        self._enable_start()

    def _operator_stop(self):
        self.keep_approaching.setChecked(False)
        self.held_direction = None
        self._disarm("Robot stopped.")

    def _auto_toggled(self, checked):
        self.auto_waiting = False
        if not checked:
            self.link.stop()
            self.motion = None
            self._enable_start()
            return
        if not self.link.ready or not self.running:
            self.keep_approaching.setChecked(False)
            return
        # Continuous mode is a virtual held arrow, not repeated Start approach calls.
        self.approach = None
        self.motion = None
        self.link.stop()
        self.held_direction = None
        self.auto_forward_ms = 0
        self.auto_turn_ms = 0
        self.auto_last_frame = -1
        self.drive_status.setText("Auto steering active: looking for socket...")

    def _auto_steer(self, now):
        if not self.link.ready or not self.running:
            self.keep_approaching.setChecked(False)
            self._disarm("Auto stopped: camera or ESP32 disconnected.")
            return
        prediction = self._fresh_prediction(now)
        observation = self._observation(prediction) if prediction is not None else None
        # Never keep moving on stale or missing detections.
        if observation is None or observation.tracked:
            if self.motion is not None or self.link.pending is not None:
                self.link.stop()
                self.motion = None
            self.drive_status.setText("Auto paused: waiting for a fresh complete socket detection.")
            return
        if prediction.job.frame.sequence == self.auto_last_frame:
            return
        self.auto_last_frame = prediction.job.frame.sequence
        if self.motion is not None or self.link.pending is not None:
            return
        if abs(observation.bearing) > FORWARD_BEARING_LIMIT:
            direction = "left" if observation.bearing < 0 else "right"
            if self.auto_turn_ms >= AUTO_MAX_TURN_MS:
                self.keep_approaching.setChecked(False)
                self._disarm("Auto stopped: turning travel limit reached.")
                return
            duration = min(
                max(AUTO_MIN_PULSE_MS, int(abs(observation.bearing) / 35.0 * AUTO_MAX_PULSE_MS)),
                AUTO_MAX_PULSE_MS, AUTO_MAX_TURN_MS - self.auto_turn_ms,
            )
        else:
            direction = "forward"
            if observation.distance <= max(MIN_SAFE_CLEARANCE_CM, self.standoff.value()):
                self.keep_approaching.setChecked(False)
                self._disarm("Auto stopped: estimated clearance reached.")
                return
            if self.auto_forward_ms >= AUTO_MAX_FORWARD_MS:
                self.keep_approaching.setChecked(False)
                self._disarm("Auto stopped: forward travel limit reached.")
                return
            # Scale from the minimum pulse near the stopping distance to the
            # firmware's maximum pulse when the socket is far away.
            remaining_cm = max(0.0, observation.distance - self.standoff.value())
            fraction = min(1.0, remaining_cm / max(1.0, AUTO_FAR_DISTANCE_CM - self.standoff.value()))
            distance_timing_ms = round(1000.0 * remaining_cm / max(1.0, self.speed.value()))
            requested_ms = min(AUTO_MAX_PULSE_MS, max(AUTO_MIN_PULSE_MS,
                min(distance_timing_ms, round(AUTO_MIN_PULSE_MS + fraction * (AUTO_MAX_PULSE_MS - AUTO_MIN_PULSE_MS)))))
            duration = min(requested_ms, AUTO_MAX_FORWARD_MS - self.auto_forward_ms)
            if duration < AUTO_MIN_PULSE_MS:
                self.keep_approaching.setChecked(False)
                self._disarm("Auto stopped: remaining travel budget is shorter than minimum motor pulse.")
                return
        if duration < AUTO_MIN_PULSE_MS:
            self.keep_approaching.setChecked(False)
            self._disarm("Auto stopped: movement budget exhausted.")
            return
        pulse = Pulse(direction, duration)
        move_id = self.link.move(pulse)
        if move_id is not None:
            self.motion = (move_id, pulse)
            if direction == "forward":
                self.auto_forward_ms += duration
            else:
                self.auto_turn_ms += duration
            self.drive_status.setText(f"Auto {direction}: {duration} ms (camera-guided)")

    def _retry_or_stop(self, message):
        # A missing detection or stalled detector is not a reason to turn off
        # continuous mode. Wait without moving until a fresh detection returns.
        transient = ("Socket lost" in message or "feed stalled" in message)
        if transient and self.keep_approaching.isChecked() and self.link.ready and self.running:
            self.link.stop()
            self.approach = None
            self.motion = None
            self.auto_waiting = True
            self.auto_retry_at = perf_counter() + 0.35
            self.drive_status.setText("Auto: waiting for a fresh socket detection...")
            return
        # Never automatically restart after hitting distance, motion, or
        # alignment safety limits.
        self.keep_approaching.setChecked(False)
        self._disarm(message)

    def _jog_lift(self, direction):
        if not self.link.supports_lift or self.approach is not None or self.motion is not None:
            return
        pulse = Pulse(direction, 60 if direction == "up" else 40)
        move_id = self.link.move(pulse)
        if move_id is not None:
            self.motion = (move_id, pulse)
            self.drive_status.setText(f"Jogging lift {direction}…")
            self._enable_start()

    def _settings_changed(self):
        if self.approach is not None:
            self.keep_approaching.setChecked(False)
            self._disarm("Settings changed. Start the approach again when ready.")

    def _reset_prediction(self):
        self._settings_changed()
        super()._reset_prediction()
        self.lift_detail.setText("Height alignment requires a visible faceplate.")

    def configure_lens(self):
        self._settings_changed()
        super().configure_lens()

    def _link_fault(self, message):
        if self.approach is not None or self.motion is not None or self.auto_waiting:
            self.keep_approaching.setChecked(False)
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
        bearing, distance, height = position
        return Observation(bearing, distance, prediction.tracked, height - self.lift_offset.value())

    def show_prediction(self, prediction):
        if self.displayed == ("prediction", prediction.job.frame.sequence):
            return
        super().show_prediction(prediction)
        observation = self._observation(prediction)
        if observation is None or observation.tracked:
            self.lift_detail.setText("Height alignment requires a visible faceplate.")
        else:
            error = observation.height_error
            if abs(error) <= LIFT_TOLERANCE_CM:
                self.lift_detail.setText("Tool and socket heights aligned.")
            else:
                direction = "up" if error > 0 else "down"
                self.lift_detail.setText(f"Lift {direction} ≈ {abs(error):.1f} cm to align.")

    def _start_approach(self):
        if not self.link.ready or self.approach is not None or self.motion is not None:
            return
        prediction = self._fresh_prediction(perf_counter())
        observation = self._observation(prediction) if prediction is not None else None
        if observation is None or observation.tracked:
            self.drive_status.setText("Auto: waiting for a fresh complete socket detection...")
            return
        settings = DriveSettings(
            self.standoff.value(), self.speed.value(), self.turn_rate.value(),
            lift_enabled=self.link.supports_lift and self.align_lift.isChecked(),
            lift_extra_ms=self.extra_lift.value(),
        )
        self.auto_waiting = False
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
        if self.approach is None:
            if self.held_direction is None:
                self.drive_status.setText("Manual movement stopped.")
            self._enable_start()
        else:
            self.approach.completed(pulse, self.frames_after)

    def tick(self):
        super().tick()
        now = perf_counter()
        self.link.poll(now)
        self._enable_start()
        if self.held_direction is not None:
            if not self.link.ready:
                self.held_direction = None
            elif self.motion is None and self.link.pending is None:
                pulse = Pulse(self.held_direction, 800)
                move_id = self.link.move(pulse)
                if move_id is not None:
                    self.motion = (move_id, pulse)
            return
        if self.keep_approaching.isChecked():
            self._auto_steer(now)
            return
        if self.auto_waiting:
            if not self.link.ready or not self.running:
                self.keep_approaching.setChecked(False)
                self._disarm("Auto approach stopped: disconnected or camera stopped.")
                return
            if now >= self.auto_retry_at and self.motion is None and self.link.pending is None:
                prediction = self._fresh_prediction(now)
                observation = self._observation(prediction) if prediction is not None else None
                if observation is not None and not observation.tracked:
                    self._start_approach()
                    if self.approach is not None:
                        self.auto_waiting = False
                else:
                    self.drive_status.setText("Auto: scanning camera for a complete socket...")
            return
        if self.approach is None:
            return
        prediction = self._fresh_prediction(now)
        if prediction is None:
            self._retry_or_stop("Camera or detector feed stalled. Approach stopped.")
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
            self._retry_or_stop(decision.status)
        else:
            self.drive_status.setText(decision.status)
            if decision.pulse is not None:
                move_id = self.link.move(decision.pulse)
                if move_id is not None:
                    self.approach.started(decision.pulse, observation)
                    self.motion = (move_id, decision.pulse)

    def _check_forward(self, observation, now):
        if not self.approach.matches_target(observation):
            message = "Socket lost. Pausing forward motion to recover."
        elif observation.tracked:
            return
        elif observation.distance <= self.approach.settings.standoff + 2:
            if not self.approach.settings.lift_enabled:
                self._disarm("Reached the estimated stop distance.")
                return
            message = "At stop distance. Checking final alignment."
        elif self.approach.settings.lift_enabled and abs(observation.height_error) > LIFT_TOLERANCE_CM + 1:
            message = "Socket height changed. Pausing to align the lift."
        elif abs(observation.bearing) > FORWARD_BEARING_LIMIT:
            message = "Socket moved off center. Pausing to realign."
        else:
            return
        self.motion = None
        self.frames_after = now
        self.link.stop()
        if self.approach is not None:
            self.drive_status.setText(message)

    def eventFilter(self, obj, event):
        keymap = {Qt.Key.Key_Up: "forward", Qt.Key.Key_Down: "backward",
                  Qt.Key.Key_Left: "left", Qt.Key.Key_Right: "right"}
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            direction = keymap.get(event.key())
            if direction is not None and not event.isAutoRepeat():
                if event.type() == QEvent.Type.KeyPress:
                    if self.link.ready and self.held_direction != direction:
                        self.keep_approaching.setChecked(False)
                        self._disarm("Manual arrow control.")
                        self.held_direction = direction
                        self.drive_status.setText(f"Holding {direction}…")
                elif self.held_direction == direction:
                    self.held_direction = None
                    self.link.stop()
                    self.motion = None
                    self.drive_status.setText("Arrow released. Stopped.")
                return True
        if event.type() == QEvent.Type.ApplicationDeactivate and self.held_direction is not None:
            self.held_direction = None
            self.link.stop()
            self.motion = None
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        self.timer.stop()
        self.approach = None
        self.auto_waiting = False
        self.motion = None
        self.link.close()
        super().closeEvent(event)


def run():
    cv2.setNumThreads(2)
    return main(RobotTracker, ROBOT_STYLE)


if __name__ == "__main__":
    sys.exit(run())
