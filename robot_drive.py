"""Plan timed approach pulses from fresh socket observations."""

from dataclasses import dataclass
from math import isfinite


MAX_MOVE_MS = 2000  # Compatible with earlier timed firmware that capped drive pulses at 2000 ms.
MIN_LIFT_MS = 500
MAX_LIFT_MS = 1000  # Also enforced by control.ino.
LEGACY_MAX_LIFT_MS = 160
LIFT_DIRECTIONS = ("up", "down")
MIN_FORWARD_MS = 40
MIN_TURN_MS = 15
ALIGNMENT_TOLERANCE = 3.5
LIFT_TOLERANCE_CM = 2.0
MAX_LIFT_ATTEMPTS = 4
MAX_ALIGNMENT_TURNS = 6
MAX_APPROACH_MOVES = 32
LOOK_SECONDS = 0.16
REACQUIRE_SECONDS = 0.36
# Relative turns that visit +9°, -9°, +18°, -18°, and the starting heading.
SEARCH_TURNS = (9, -18, 27, -36, 18)


@dataclass(frozen=True)
class Observation:
    bearing: float
    distance: float
    tracked: bool
    height_error: float | None = None


@dataclass(frozen=True)
class DriveSettings:
    standoff: float
    speed: float
    turn_rate: float
    lift_enabled: bool = False
    lift_extra_ms: int = 0
    lift_min_ms: int = MIN_LIFT_MS
    lift_max_ms: int = MAX_LIFT_MS


@dataclass(frozen=True)
class Pulse:
    direction: str
    ms: int
    rotation: float = 0.0
    travel: float = 0.0
    scanning: bool = False


@dataclass(frozen=True)
class Decision:
    status: str
    pulse: Pulse | None = None
    finished: bool = False


def _duration(amount, rate, minimum, limit=MAX_MOVE_MS):
    return min(limit, max(minimum, round(abs(amount) * 1000 / rate)))


def _turn(degrees, rate, *, scanning=False, limit=MAX_MOVE_MS):
    ms = _duration(degrees, rate, MIN_TURN_MS, limit)
    sign = 1 if degrees > 0 else -1
    return Pulse("right" if sign == 1 else "left", ms, rotation=sign * rate * ms / 1000, scanning=scanning)


def _updated_rate(current, sample, minimum, maximum):
    measured = min(maximum, max(minimum, sample))
    return current * 0.4 + measured * 0.6


class Approach:
    def __init__(self, first: Observation, settings: DriveSettings):
        self.settings = settings
        self.speed = settings.speed
        self.turn_rates = {"left": settings.turn_rate, "right": settings.turn_rate}
        self.lift_rates = {"up": 8.0, "down": 16.0}
        self.final_lift_remaining = None
        self.lift_aligned = not settings.lift_enabled
        self.lift_attempts = 0
        self.best_lift_error = float("inf")
        self.last_lift = None
        self.expected_bearing = first.bearing
        self.expected_distance = first.distance
        self.bearing_tolerance = 18.0
        self.allow_closer = False
        self.search_side = 1 if first.bearing >= 0 else -1
        self.search_step = 0
        self.look_until = 0.0
        self.lost_since = None
        self.turn_attempts = 0
        self.last_turn = None
        self.total_moves = 0
        self.before_move = None
        self.motion_sample = None

    def matches_target(self, observation):
        if observation is None:
            return False
        if not isfinite(observation.bearing) or not isfinite(observation.distance) or observation.distance <= 0:
            return False
        difference = observation.distance - self.expected_distance
        tolerance = max(25, 0.45 * self.expected_distance)
        return (abs(observation.bearing - self.expected_bearing) <= self.bearing_tolerance
                and difference <= tolerance and (self.allow_closer or difference >= -tolerance))

    def started(self, pulse, observation):
        self.total_moves += 1
        self.motion_sample = None
        self.before_move = observation if observation is not None and not observation.tracked else None
        if pulse.direction in LIFT_DIRECTIONS:
            self.lift_attempts += 1
            self.last_lift = pulse.direction
        elif pulse.direction == "forward":
            self.allow_closer = True
            self.turn_attempts = 0
            self.last_turn = None
        elif not pulse.scanning:
            self.turn_attempts += 1
            self.last_turn = pulse.direction

    def completed(self, pulse, now):
        if self.final_lift_remaining is not None and pulse.direction == "up":
            self.final_lift_remaining -= pulse.ms
        self.expected_bearing -= pulse.rotation
        self.bearing_tolerance = 18 + min(36, 0.9 * abs(pulse.rotation))
        if self.before_move is not None and not pulse.scanning:
            self.motion_sample = (pulse, self.before_move)
        self.before_move = None
        if pulse.scanning:
            self.look_until = now + LOOK_SECONDS

    def _learn(self, observation):
        if self.motion_sample is None:
            return
        pulse, before = self.motion_sample
        self.motion_sample = None
        closing_distance = before.distance - observation.distance
        bearing_change = before.bearing - observation.bearing
        seconds = pulse.ms / 1000
        if pulse.direction == "forward":
            if closing_distance >= 2 and abs(bearing_change) <= 8:
                self.speed = _updated_rate(self.speed, closing_distance / seconds, 3, 200)
        elif pulse.direction in LIFT_DIRECTIONS:
            if (before.height_error is not None and observation.height_error is not None
                    and abs(closing_distance) <= max(12, 0.2 * before.distance) and abs(bearing_change) <= 8):
                change = before.height_error - observation.height_error
                if pulse.direction == "down":
                    change = -change
                if change >= 0.5:
                    current = self.lift_rates[pulse.direction]
                    self.lift_rates[pulse.direction] = _updated_rate(current, change / seconds, 1, 75)
        elif abs(closing_distance) <= max(12, 0.2 * before.distance):
            degrees = bearing_change if pulse.direction == "right" else -bearing_change
            if degrees >= 2:
                current = self.turn_rates[pulse.direction]
                self.turn_rates[pulse.direction] = _updated_rate(current, degrees / seconds, 12, 420)

    def decide(self, observation, now):
        if self.final_lift_remaining == 0:
            return Decision("Final camera-to-plug lift completed.", finished=True)
        matched = self.matches_target(observation)
        if (not self.settings.lift_enabled and matched and not observation.tracked
                and observation.distance <= self.settings.standoff + 2):
            return Decision("Reached the estimated stop distance.", finished=True)
        if self.total_moves >= MAX_APPROACH_MOVES:
            return Decision("Approach move limit reached. Robot stopped.", finished=True)
        if matched and not observation.tracked:
            if self.final_lift_remaining is not None:
                return self._final_lift()
            self._learn(observation)
            self.expected_bearing, self.expected_distance = observation.bearing, observation.distance
            self.bearing_tolerance = 18.0
            self.allow_closer = False
            self.search_side = 1 if observation.bearing >= 0 else -1
            self.search_step = 0
            self.lost_since = None
            if self.settings.lift_enabled:
                error = observation.height_error
                if error is None or not isfinite(error):
                    return Decision("Socket height unavailable. Stopped.", finished=True)
                self.lift_aligned = abs(error) <= LIFT_TOLERANCE_CM
                if not self.lift_aligned:
                    return self._align_lift(error)
                self.lift_attempts = 0
                self.best_lift_error = float("inf")
                self.last_lift = None
                if (self.settings.lift_extra_ms > 0 and observation.distance <= self.settings.standoff + 2
                        and abs(observation.bearing) <= ALIGNMENT_TOLERANCE):
                    self.final_lift_remaining = max(self.settings.lift_extra_ms, self.settings.lift_min_ms)
                    return self._final_lift()
            return self._approach(observation)

        if self.lost_since is None:
            self.lost_since = now
        if now - self.lost_since < REACQUIRE_SECONDS:
            if (self.final_lift_remaining is None and self.lift_aligned and matched
                    and abs(observation.bearing) > ALIGNMENT_TOLERANCE
                    and observation.distance > self.settings.standoff + 10):
                self.expected_bearing = observation.bearing
                return self._align(observation.bearing, tracked=True)
            return Decision("Waiting for a fresh socket detection")
        if self.final_lift_remaining is not None or not self.lift_aligned:
            return Decision("Socket lost during height alignment. Approach stopped.", finished=True)
        if now < self.look_until:
            return Decision("Checking the new view")
        if self.search_step >= len(SEARCH_TURNS):
            return Decision("Socket lost after the search. Approach stopped.", finished=True)
        sweep_scale = min(1.0, min(self.turn_rates.values()) * MAX_MOVE_MS / 1000 / max(map(abs, SEARCH_TURNS)))
        angle = self.search_side * sweep_scale * SEARCH_TURNS[self.search_step]
        self.search_step += 1
        pulse = _turn(angle, self.turn_rates["right" if angle > 0 else "left"], scanning=True)
        return Decision(f"Searching · turn {pulse.direction} for {pulse.ms} ms", pulse)

    def _final_lift(self):
        remaining = self.final_lift_remaining
        if remaining <= self.settings.lift_max_ms:
            ms = remaining
        else:
            ms = min(self.settings.lift_max_ms, remaining - self.settings.lift_min_ms)
        return Decision(f"Final lift offset: {ms} ms ({remaining} ms remaining)", Pulse("up", ms))

    def _align_lift(self, error):
        magnitude = abs(error)
        if magnitude <= self.best_lift_error - 0.8:
            self.best_lift_error = magnitude
            self.lift_attempts = 0
        elif self.lift_attempts >= MAX_LIFT_ATTEMPTS:
            return Decision("Lift could not reach socket height. Approach stopped.", finished=True)
        direction = "up" if error > 0 else "down"
        reversing = self.last_lift is not None and self.last_lift != direction
        ms = _duration(
            magnitude * (0.4 if reversing else 0.7), self.lift_rates[direction],
            self.settings.lift_min_ms, self.settings.lift_max_ms,
        )
        return Decision(f"Lift {direction} {ms} ms · {magnitude:.1f} cm to align", Pulse(direction, ms))

    def _align(self, bearing, *, tracked=False):
        if self.turn_attempts >= MAX_ALIGNMENT_TURNS:
            return Decision("Could not align with the socket. Approach stopped.", finished=True)
        direction = "right" if bearing > 0 else "left"
        if self.last_turn is not None and self.last_turn != direction:
            bearing *= 0.55
        pulse = _turn(bearing, self.turn_rates[direction], limit=160 if tracked else MAX_MOVE_MS)
        prefix = "Tracking · " if tracked else ""
        return Decision(f"{prefix}Turn {pulse.direction} for {pulse.ms} ms", pulse)

    def _approach(self, observation):
        remaining = observation.distance - self.settings.standoff
        if remaining <= 2:
            if abs(observation.bearing) > ALIGNMENT_TOLERANCE:
                return self._align(observation.bearing)
            return Decision("Reached the estimated stop distance and aligned with the socket.", finished=True)
        if abs(observation.bearing) > ALIGNMENT_TOLERANCE:
            return self._align(observation.bearing)
        ms = _duration(remaining / 2, self.speed, MIN_FORWARD_MS)
        pulse = Pulse("forward", ms, travel=self.speed * ms / 1000)
        return Decision(f"Forward {ms} ms · {observation.distance:.0f} cm to socket", pulse)
