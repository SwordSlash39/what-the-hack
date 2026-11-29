"""Live fisheye socket tracking with opt-in ESP32 robot approach."""

import sys
from collections import deque
from dataclasses import replace
from math import isfinite
from statistics import median
from time import perf_counter

import cv2
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication, QAbstractSpinBox, QCheckBox, QFrame, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout

from app import label, main
from fisheye_app import FISHEYE_STYLE, FisheyeTracker
from robot_drive import Approach, DriveSettings, LIFT_DIRECTIONS, LIFT_TOLERANCE_CM, MAX_MOVE_MS, MIN_LIFT_MS, Observation, Pulse
from robot_link import RobotLink
from socket_geometry import ground_position


MAX_FRAME_AGE = 0.65
FORWARD_BEARING_LIMIT = 9.0
AUTO_MIN_PULSE_MS = 800  # Avoid very short motor starts; never overrides an emergency stop.
AUTO_FAR_DISTANCE_CM = 200  # At or beyond this distance, use the longest pulse.
AUTO_MAX_FORWARD_MS = 20000  # Maximum forward travel per activation; re-arm manually.
AUTO_MAX_TURN_MS = 6000
MIN_SAFE_CLEARANCE_CM = 10  # A zero requested standoff is not a collision sensor.
DEFAULT_TOOL_OFFSET_CM = -10  # The payload is about 10 cm below the camera.
LEGACY_LIFT_JOG_MS = {"up": 60, "down": 40}
MANUAL_KEYS = {
    Qt.Key.Key_Up: "forward", Qt.Key.Key_Down: "backward",
    Qt.Key.Key_Left: "left", Qt.Key.Key_Right: "right",
    Qt.Key.Key_W: "up", Qt.Key.Key_S: "down",
}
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
        self.auto_forward_ms = 0
        self.auto_turn_ms = 0
        self.auto_last_frame = -1
        self.recent_ranges = deque(maxlen=3)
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

        self.standoff = self._drive_input(0, 300, 0, " cm", "Estimated floor distance. Automatic approach uses at least 10 cm.")
        self.speed = self._drive_input(5, 150, 10, " cm/s", "Starting speed. Updated from fresh camera detections during the approach.")
        self.turn_rate = self._drive_input(20, 360, 90, "°/s", "Starting turn rate. Left and right are updated separately during the approach.")
        fields = QHBoxLayout()
        fields.addLayout(self._input("Stop distance", self.standoff), 1)
        fields.addLayout(self._input("Drive speed", self.speed), 1)
        fields.addLayout(self._input("Turn speed", self.turn_rate), 1)
        layout.addLayout(fields)

        lift = QHBoxLayout()
        self.align_lift = QCheckBox("Align height first")
        self.align_lift.setChecked(True)
        self.align_lift.setToolTip("Align height from the socket detection before turning or driving.")
        self.lift_offset = self._drive_input(
            -100, 100, DEFAULT_TOOL_OFFSET_CM, " cm",
            "Height of the payload center relative to the lens. Use −10 cm when the payload is 10 cm below the camera.",
        )
        self.lift_up = QPushButton("Up (W)")
        self.lift_down = QPushButton("Down (S)")
        self.lift_up.setAccessibleName("Lift up (W)")
        self.lift_down.setAccessibleName("Lift down (S)")
        self.lift_up.setToolTip("Click for a lift pulse. Hold W for repeated pulses, and release to stop.")
        self.lift_down.setToolTip("Click for a lift pulse. Hold S for repeated pulses, and release to stop.")
        self.lift_up.clicked.connect(lambda: self._jog_lift("up"))
        self.lift_down.clicked.connect(lambda: self._jog_lift("down"))
        lift.addWidget(self.align_lift, 1)
        lift.addLayout(self._input("Tool offset", self.lift_offset), 1)
        self.extra_lift = self._drive_input(
            0, 2000, 0, " ms", "Optional upward adjustment at the stop distance. The updated firmware uses pulses of at least 500 ms.",
        )
        self.extra_lift.setSingleStep(MIN_LIFT_MS)
        lift.addLayout(self._input("Extra lift", self.extra_lift), 1)
        layout.addLayout(lift)

        self.servo_lock = QPushButton("Lock")
        self.servo_open = QPushButton("Unlock")
        self.servo_lock.setAccessibleName("Lock servo")
        self.servo_open.setAccessibleName("Unlock servo")
        self.servo_lock.clicked.connect(lambda: self._set_servo(locked=True))
        self.servo_open.clicked.connect(lambda: self._set_servo(locked=False))
        for button, key in ((self.servo_lock, "K"), (self.servo_open, "O")):
            button.setToolTip(f"Press {key} to {button.text().lower()} the servo.")
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(button.click)
        manual = QHBoxLayout()
        for button in (self.lift_up, self.lift_down, self.servo_lock, self.servo_open):
            manual.addWidget(button, 1)
        layout.addLayout(manual)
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
        self.keep_approaching.setToolTip("Begin as soon as the camera detects the socket. Uses height-first alignment when enabled.")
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

    def _idle(self):
        return (self.link.ready and self.approach is None and self.motion is None and self.link.pending is None
                and self.held_direction is None and not self.keep_approaching.isChecked())

    def _enable_start(self):
        idle = self._idle()
        self.start_drive.setEnabled(idle and self.running)
        self.align_lift.setEnabled(self.link.supports_lift)
        self.lift_offset.setEnabled(self.link.supports_lift)
        self.lift_up.setEnabled(idle and self.link.supports_lift)
        self.lift_down.setEnabled(idle and self.link.supports_lift)
        self.servo_lock.setEnabled(idle and self.link.supports_servo)
        self.servo_open.setEnabled(idle and self.link.supports_servo)

    def _disarm(self, message, *, send_stop=True):
        signals_blocked = self.keep_approaching.blockSignals(True)
        self.keep_approaching.setChecked(False)
        self.keep_approaching.blockSignals(signals_blocked)
        self.approach = None
        self.motion = None
        self.held_direction = None
        self.recent_ranges.clear()
        if send_stop:
            self.link.stop()
        self.drive_status.setText(message)
        self._enable_start()

    def _operator_stop(self):
        self._disarm("Robot stopped.")

    def _auto_toggled(self, checked):
        if not checked:
            self._disarm("Auto approach stopped.")
            return
        if not self.link.ready or not self.running:
            self._disarm("Start the camera and connect the ESP32 before enabling auto approach.")
            return
        self.approach = None
        self.motion = None
        self.link.stop()
        self.frames_after = perf_counter()
        self.held_direction = None
        self.auto_forward_ms = 0
        self.auto_turn_ms = 0
        self.auto_last_frame = -1
        self.recent_ranges.clear()
        self.drive_status.setText("Auto steering active: looking for socket...")
        self._enable_start()

    def _auto_steer(self, now):
        if not self.link.ready or not self.running:
            self._disarm("Auto stopped: camera or ESP32 disconnected.")
            return
        prediction = self._fresh_prediction(now)
        if prediction is not None and prediction.job.frame.captured_at <= self.frames_after:
            return
        observation = self._drive_observation(prediction)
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
        stop_distance = max(MIN_SAFE_CLEARANCE_CM, self.standoff.value())
        if self.motion is not None or self.link.pending is not None:
            if self.motion is not None and self.motion[1].direction == "forward" and self._near_stop(observation, stop_distance):
                self._pause_motion("Close range reading. Rechecking before moving.", now)
            return
        if abs(observation.bearing) > FORWARD_BEARING_LIMIT:
            direction = "left" if observation.bearing < 0 else "right"
            if self.auto_turn_ms >= AUTO_MAX_TURN_MS:
                self._disarm("Auto stopped: turning travel limit reached.")
                return
            duration = min(
                max(AUTO_MIN_PULSE_MS, int(abs(observation.bearing) / 35.0 * MAX_MOVE_MS)),
                MAX_MOVE_MS, AUTO_MAX_TURN_MS - self.auto_turn_ms,
            )
        else:
            direction = "forward"
            if self._near_stop(observation, stop_distance):
                if self._stop_confirmed(stop_distance):
                    self._disarm("Auto stopped: estimated clearance reached.")
                else:
                    self.drive_status.setText("Close range reading. Rechecking before moving.")
                return
            if self.auto_forward_ms >= AUTO_MAX_FORWARD_MS:
                self._disarm("Auto stopped: forward travel limit reached.")
                return
            # Scale from the minimum pulse near the stopping distance to the
            # firmware's maximum pulse when the socket is far away.
            remaining_cm = observation.distance - stop_distance
            fraction = min(1.0, remaining_cm / max(1.0, AUTO_FAR_DISTANCE_CM - stop_distance))
            distance_timing_ms = round(1000.0 * remaining_cm / max(1.0, self.speed.value()))
            requested_ms = min(MAX_MOVE_MS, max(AUTO_MIN_PULSE_MS,
                min(distance_timing_ms, round(AUTO_MIN_PULSE_MS + fraction * (MAX_MOVE_MS - AUTO_MIN_PULSE_MS)))))
            duration = min(requested_ms, AUTO_MAX_FORWARD_MS - self.auto_forward_ms)
            if duration < AUTO_MIN_PULSE_MS:
                self._disarm("Auto stopped: remaining travel budget is shorter than minimum motor pulse.")
                return
        if duration < AUTO_MIN_PULSE_MS:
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

    def _jog_lift(self, direction):
        if not self.link.supports_lift or not self._idle():
            return
        pulse = Pulse(direction, self._manual_duration(direction))
        move_id = self.link.move(pulse)
        if move_id is not None:
            self.motion = (move_id, pulse)
            self.drive_status.setText(f"Jogging lift {direction}…")
            self._enable_start()

    def _manual_duration(self, direction):
        if direction in LIFT_DIRECTIONS:
            return MIN_LIFT_MS if self.link.supports_long_lift else LEGACY_LIFT_JOG_MS[direction]
        return 800

    def _set_servo(self, *, locked):
        if not self._idle():
            return
        command = self.link.lock if locked else self.link.open
        if command():
            self.drive_status.setText("Servo lock commanded (0°)." if locked else "Servo unlock commanded (180°).")

    def _settings_changed(self):
        if self.approach is not None or self.keep_approaching.isChecked():
            self._disarm("Settings changed. Start the approach again when ready.")

    def _reset_prediction(self):
        self._settings_changed()
        super()._reset_prediction()
        self.recent_ranges.clear()
        self.lift_detail.setText("Height alignment requires a visible faceplate.")

    def configure_lens(self):
        self._settings_changed()
        super().configure_lens()

    def _link_fault(self, message):
        if (self.approach is not None or self.motion is not None or self.held_direction is not None
                or self.keep_approaching.isChecked()):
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

    def _drive_observation(self, prediction):
        observation = self._observation(prediction) if prediction is not None else None
        if observation is None or observation.tracked:
            self.recent_ranges.clear()
            return observation
        frame = prediction.job.frame
        if self.recent_ranges:
            sequence, captured_at, bearing, _ = self.recent_ranges[-1]
            if frame.sequence == sequence:
                return replace(observation, distance=median(sample[3] for sample in self.recent_ranges))
            if frame.captured_at - captured_at > MAX_FRAME_AGE or abs(observation.bearing - bearing) > FORWARD_BEARING_LIMIT:
                self.recent_ranges.clear()
        self.recent_ranges.append((frame.sequence, frame.captured_at, observation.bearing, observation.distance))
        return replace(observation, distance=median(sample[3] for sample in self.recent_ranges))

    def _near_stop(self, observation, threshold):
        latest_distance = self.recent_ranges[-1][3]
        return min(latest_distance, observation.distance) <= threshold

    def _stop_confirmed(self, threshold):
        return sum(sample[3] <= threshold for sample in self.recent_ranges) >= 2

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

    def _lift_enabled(self):
        return self.link.supports_lift and self.align_lift.isChecked()

    def _start_approach(self):
        if not self.link.ready or self.approach is not None or self.motion is not None:
            return
        prediction = self._fresh_prediction(perf_counter())
        observation = self._drive_observation(prediction)
        if observation is None or observation.tracked:
            self.drive_status.setText("Auto: waiting for a fresh complete socket detection...")
            return
        settings = DriveSettings(
            max(MIN_SAFE_CLEARANCE_CM, self.standoff.value()), self.speed.value(), self.turn_rate.value(),
            lift_enabled=self._lift_enabled(),
            lift_extra_ms=self.extra_lift.value(),
            lift_min_ms=MIN_LIFT_MS if self.link.supports_long_lift else 30,
            lift_max_ms=self.link.lift_limit_ms,
        )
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
            if self.held_direction is None and not self.keep_approaching.isChecked():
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
                pulse = Pulse(self.held_direction, self._manual_duration(self.held_direction))
                move_id = self.link.move(pulse)
                if move_id is not None:
                    self.motion = (move_id, pulse)
            return
        if self.keep_approaching.isChecked():
            if not self.link.ready or not self.running:
                self._disarm("Auto approach stopped: disconnected or camera stopped.")
                return
            if not self._lift_enabled():
                self._auto_steer(now)
                return
            if self.approach is None:
                self._start_approach()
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
        observation = self._drive_observation(prediction)
        if self.motion is not None:
            if self.motion[1].direction == "forward":
                self._check_forward(observation, now)
            elif self.motion[1].direction in LIFT_DIRECTIONS:
                self._check_lift(observation, now)
            return
        threshold = self.approach.settings.standoff + 2
        if (self.approach.final_lift_remaining is None and observation is not None and not observation.tracked
                and self._near_stop(observation, threshold) and not self._stop_confirmed(threshold)):
            self.drive_status.setText("Close range reading. Rechecking before moving.")
            return
        decision = self.approach.decide(observation, now)
        if decision.finished:
            self._disarm(decision.status)
        else:
            self.drive_status.setText(decision.status)
            if decision.pulse is not None:
                move_id = self.link.move(decision.pulse)
                if move_id is not None:
                    self.approach.started(decision.pulse, observation)
                    self.motion = (move_id, decision.pulse)

    def _check_lift(self, observation, now):
        if self.approach.matches_target(observation) and not observation.tracked:
            if self.approach.final_lift_remaining is None and observation.height_error is not None:
                error = observation.height_error
                direction = self.motion[1].direction
                if abs(error) <= LIFT_TOLERANCE_CM or (error < 0 if direction == "up" else error > 0):
                    self._pause_motion("Lift reached target height. Rechecking.", now)
            return
        if self.approach.final_lift_remaining is not None:
            self._disarm("Final lift stopped when the socket left view.")
        else:
            self._pause_motion("Socket lost. Pausing height alignment.", now)

    def _check_forward(self, observation, now):
        if not self.approach.matches_target(observation):
            message = "Socket lost. Pausing forward motion to recover."
        elif observation.tracked:
            return
        elif self._near_stop(observation, self.approach.settings.standoff + 2):
            message = "Close range reading. Rechecking before moving."
        elif self.approach.settings.lift_enabled and abs(observation.height_error) > LIFT_TOLERANCE_CM + 1:
            message = "Socket height changed. Pausing to align the lift."
        elif abs(observation.bearing) > FORWARD_BEARING_LIMIT:
            message = "Socket moved off center. Pausing to realign."
        else:
            return
        self._pause_motion(message, now)

    def _pause_motion(self, message, now):
        self.motion = None
        self.frames_after = now
        self.link.stop()
        if self.approach is not None or self.keep_approaching.isChecked():
            self.drive_status.setText(message)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            direction = MANUAL_KEYS.get(event.key())
            if direction is not None:
                if event.isAutoRepeat():
                    return True
                if event.type() == QEvent.Type.KeyPress:
                    modifiers = Qt.KeyboardModifier
                    if event.modifiers() & (modifiers.ControlModifier | modifiers.AltModifier | modifiers.MetaModifier):
                        return super().eventFilter(obj, event)
                    available = direction not in LIFT_DIRECTIONS or self.link.supports_lift
                    if self.link.ready and available and self.held_direction != direction:
                        self._disarm("Manual control.")
                        self.held_direction = direction
                        self.drive_status.setText(f"Holding {direction}…")
                        self._enable_start()
                elif self.held_direction == direction:
                    self._disarm("Manual movement stopped.")
                return True
        if event.type() == QEvent.Type.ApplicationDeactivate and self.held_direction is not None:
            self._disarm("Manual movement stopped.")
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        QApplication.instance().removeEventFilter(self)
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
