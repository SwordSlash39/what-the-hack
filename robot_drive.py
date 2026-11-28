"""Plan timed approach pulses from fresh socket observations."""

from dataclasses import dataclass
from math import isfinite


MAX_MOVE_MS = 500  # Also enforced by control.ino.
MIN_FORWARD_MS = 40
MIN_TURN_MS = 15
ALIGNMENT_TOLERANCE = 3.5
LOOK_SECONDS = 0.16
REACQUIRE_SECONDS = 0.36
# Relative turns that visit +9°, -9°, +18°, -18°, and the starting heading.
SEARCH_TURNS = (9, -18, 27, -36, 18)


@dataclass(frozen=True)
class Observation:
    bearing: float
    distance: float
    tracked: bool


@dataclass(frozen=True)
class DriveSettings:
    standoff: float
    speed: float
    turn_rate: float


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


class Approach:
    def __init__(self, first: Observation, settings: DriveSettings):
        self.settings = settings
        self.expected_bearing = first.bearing
        self.expected_distance = first.distance
        self.bearing_tolerance = 18.0
        self.search_side = 1 if first.bearing >= 0 else -1
        self.search_step = 0
        self.look_until = 0.0
        self.lost_since = None
        self.progress_distance = first.distance
        self.commanded_travel = 0.0

    def matches_target(self, observation):
        if observation is None:
            return False
        if not isfinite(observation.bearing) or not isfinite(observation.distance):
            return False
        return (abs(observation.bearing - self.expected_bearing) <= self.bearing_tolerance
                and abs(observation.distance - self.expected_distance) <= max(25, 0.45 * self.expected_distance))

    def completed(self, pulse, now):
        self.expected_bearing -= pulse.rotation
        self.expected_distance = max(self.settings.standoff, self.expected_distance - pulse.travel)
        self.commanded_travel += pulse.travel
        self.bearing_tolerance = 18 + min(12, 0.4 * abs(pulse.rotation))
        if pulse.scanning:
            self.look_until = now + LOOK_SECONDS

    def decide(self, observation, now):
        if self.matches_target(observation) and not observation.tracked:
            self.expected_bearing, self.expected_distance = observation.bearing, observation.distance
            self.bearing_tolerance = 18.0
            self.search_side = 1 if observation.bearing >= 0 else -1
            self.search_step = 0
            self.lost_since = None
            return self._approach(observation)

        if self.lost_since is None:
            self.lost_since = now
        if now - self.lost_since < REACQUIRE_SECONDS:
            if (self.matches_target(observation) and abs(observation.bearing) > ALIGNMENT_TOLERANCE
                    and observation.distance > self.settings.standoff + 10):
                self.expected_bearing = observation.bearing
                pulse = _turn(observation.bearing, self.settings.turn_rate, limit=160)
                return Decision(f"Tracking · turn {pulse.direction} for {pulse.ms} ms", pulse)
            return Decision("Waiting for a fresh socket detection")
        if now < self.look_until:
            return Decision("Checking the new view")
        if self.search_step >= len(SEARCH_TURNS):
            return Decision("Socket lost after the search. Approach stopped.", finished=True)
        sweep_scale = min(1.0, self.settings.turn_rate * MAX_MOVE_MS / 1000 / max(map(abs, SEARCH_TURNS)))
        angle = self.search_side * sweep_scale * SEARCH_TURNS[self.search_step]
        self.search_step += 1
        pulse = _turn(angle, self.settings.turn_rate, scanning=True)
        return Decision(f"Searching · turn {pulse.direction} for {pulse.ms} ms", pulse)

    def _approach(self, observation):
        remaining = observation.distance - self.settings.standoff
        if remaining <= 2:
            return Decision("Reached the estimated stop distance.", finished=True)
        if observation.distance < self.progress_distance - 6:
            self.progress_distance = observation.distance
            self.commanded_travel = 0.0
        elif self.commanded_travel >= 35:
            return Decision("Distance is not decreasing. Approach stopped.", finished=True)
        if abs(observation.bearing) > ALIGNMENT_TOLERANCE:
            pulse = _turn(observation.bearing, self.settings.turn_rate)
            return Decision(f"Turn {pulse.direction} for {pulse.ms} ms", pulse)
        ms = _duration(remaining * 0.75, self.settings.speed, MIN_FORWARD_MS)
        pulse = Pulse("forward", ms, travel=self.settings.speed * ms / 1000)
        return Decision(f"Forward {ms} ms · {observation.distance:.0f} cm to socket", pulse)
