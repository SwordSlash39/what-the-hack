"""Localize the two Type G receptacles and estimate distance from image scale."""

from dataclasses import dataclass, replace
from math import atan2, ceil, cos, degrees, floor, hypot, radians, sin, sqrt

import cv2
import numpy as np

from detectors import Detection


PLATE_WIDTH = 14.7  # cm
PLATE_HEIGHT = 8.5
PIN_PITCH = 2.22
DISTANCE_SCALE = 1.463


@dataclass(frozen=True)
class Slot:
    x: float
    y: float
    w: int
    h: int
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class Port:
    slots: frozenset[int]
    x: float
    y: float
    pitch: float
    rise: float
    box: tuple[float, float, float, float]
    error: float


@dataclass(frozen=True)
class Target:
    plate: Detection
    left: Detection
    right: Detection
    plate_source: str
    localized_ports: bool

    def pick(self, side):
        return (self.left, self.right, self.plate)[side]


@dataclass(frozen=True)
class TargetTemplate:
    """A small part of the last confirmed faceplate, used during short dropouts."""

    target: Target
    x: int
    y: int
    gray: np.ndarray

    @classmethod
    def capture(cls, image, target):
        height, width = image.shape[:2]
        left, top, right, bottom = target.plate.xyxy
        x0, y0 = max(0, floor(left)), max(0, floor(top))
        x1, y1 = min(width, ceil(right)), min(height, ceil(bottom))
        if min(x1 - x0, y1 - y0) < 10:
            return None
        patch_width, patch_height = min(256, x1 - x0), min(192, y1 - y0)
        x = (x0 + x1 - patch_width) // 2
        y = (y0 + y1 - patch_height) // 2
        gray = cv2.cvtColor(image[y:y + patch_height, x:x + patch_width], cv2.COLOR_BGR2GRAY)
        if cv2.meanStdDev(gray)[1].item() < 6:
            return None
        return cls(target, x, y, gray)

    def match(self, image):
        height, width = image.shape[:2]
        patch_height, patch_width = self.gray.shape
        margin = max(6, min(24, max(patch_width, patch_height) // 5))
        x0, y0 = max(0, self.x - margin), max(0, self.y - margin)
        x1 = min(width, self.x + patch_width + margin)
        y1 = min(height, self.y + patch_height + margin)
        scene = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(scene, self.gray, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, (mx, my) = cv2.minMaxLoc(scores)
        if not confidence >= 0.86:
            return None
        dx, dy = x0 + mx - self.x, y0 + my - self.y
        plate, left, right = (
            replace(box, xyxy=tuple(value + offset for value, offset in zip(box.xyxy, (dx, dy, dx, dy))))
            for box in (self.target.plate, self.target.left, self.target.right)
        )
        if not _unclipped(plate.xyxy, width, height):
            return None
        target = replace(self.target, plate=plate, left=left, right=right)
        return replace(self, target=target, x=x0 + mx, y=y0 + my)


@dataclass(frozen=True)
class Range:
    distance: float
    height: float | None


def horizontal_turn(target, intrinsics, frame_width):
    left, _, right, _ = target.xyxy
    focal, principal = intrinsics[0, 0], intrinsics[0, 2]
    target_yaw = atan2((left + right) / 2 - principal, focal)
    center_yaw = atan2(frame_width / 2 - principal, focal)
    return degrees(target_yaw - center_yaw)


def _camera_position(plate, selected, intrinsics):
    x1, y1, x2, y2 = plate.xyxy
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    depth_x = PLATE_WIDTH * fx / (x2 - x1)
    depth_y = PLATE_HEIGHT * fy / (y2 - y1)
    depth = sqrt(depth_x * depth_y)
    left, top, right, bottom = selected.xyxy
    x = ((left + right) / 2 - intrinsics[0, 2]) * depth / fx
    y = ((top + bottom) / 2 - intrinsics[1, 2]) * depth / fy
    return x, y, depth


def estimate_range(plate, selected, intrinsics, camera_height=None, tilt=0.0):
    x, y, depth = _camera_position(plate, selected, intrinsics)
    angle = radians(tilt)
    height = None if camera_height is None else camera_height + depth * sin(angle) - y * cos(angle)
    return Range(hypot(depth, x, y) * DISTANCE_SCALE, height)


def ground_position(plate, selected, intrinsics, frame_size, tilt):
    """Return steering angle, level distance and height relative to the lens."""
    x, y, depth = _camera_position(plate, selected, intrinsics)
    pitch = radians(tilt)
    forward = depth * cos(pitch) + y * sin(pitch)
    if forward <= 0:
        return None
    width, height = frame_size
    center_x = (width / 2 - intrinsics[0, 2]) / intrinsics[0, 0]
    center_y = (height / 2 - intrinsics[1, 2]) / intrinsics[1, 1]
    center_forward = cos(pitch) + center_y * sin(pitch)
    bearing = degrees(atan2(x, forward) - atan2(center_x, center_forward))
    height = depth * sin(pitch) - y * cos(pitch)
    return bearing, hypot(x, forward) * DISTANCE_SCALE, height * DISTANCE_SCALE


def _slots(gray):
    height, width = gray.shape
    if width < 19 or height < 19:
        return []
    block = max(9, min(49, (min(width, height) // 9) | 1))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    mask = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, block, 13)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    ranked = []
    for (left, top, w, h, area), (x, y) in zip(stats[1:].tolist(), centers[1:]):
        if min(w, h) < 2 or w > 0.14 * width or h > 0.20 * height:
            continue
        if area < 5 or area < 0.46 * w * h or not 0.23 <= w / h <= 4.0:
            continue
        if left == 0 or top == 0 or left + w == width or top + h == height:
            continue
        patch = blurred[top:top + h, left:left + w]
        local = blurred[max(0, top - h):top + 2 * h, max(0, left - w):left + 2 * w]
        contrast = float(local.mean() - patch.mean())
        if contrast >= 10:
            ranked.append((contrast, Slot(x, y, w, h, (left, top, left + w, top + h))))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [slot for _, slot in ranked[:40]]


def _ports(slots, width):
    horizontal = [(i, hole) for i, hole in enumerate(slots) if hole.w >= 0.83 * hole.h]
    vertical = [(i, hole) for i, hole in enumerate(slots) if hole.h >= hole.w]
    ports = []
    for i, left in horizontal:
        for j, right in horizontal:
            dx, dy = right.x - left.x, right.y - left.y
            if not 6 <= dx <= width * 0.32 or abs(dy) > 0.34 * dx:
                continue
            pitch = hypot(dx, dy)
            if not all(0.10 * pitch <= slot.w <= 0.52 * pitch and 0.07 * pitch <= slot.h <= 0.36 * pitch
                       for slot in (left, right)):
                continue
            mid_x, mid_y = (left.x + right.x) / 2, (left.y + right.y) / 2
            for k, earth in vertical:
                if k in (i, j) or not 0.075 * pitch <= earth.w <= 0.38 * pitch:
                    continue
                if not 0.13 * pitch <= earth.h <= 0.68 * pitch:
                    continue
                ex, ey = earth.x - mid_x, earth.y - mid_y
                lateral = (ex * dx + ey * dy) / pitch
                rise = (ex * dy - ey * dx) / pitch
                if abs(lateral) > 0.25 * pitch or not 0.59 * pitch <= rise <= 1.48 * pitch:
                    continue
                boxes = [slot.box for slot in (left, right, earth)]
                pad = 0.14 * pitch
                box = (min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad,
                       max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad)
                error = (abs(lateral) / pitch + 0.7 * abs(rise / pitch - 1)
                         + 0.3 * abs(left.w - right.w) / max(left.w, right.w))
                ports.append(Port(frozenset((i, j, k)), (mid_x + earth.x) / 2, (mid_y + earth.y) / 2,
                                  pitch, rise, box, error))
    return sorted(ports, key=lambda p: p.error)[:36]


def _contains(box, x, y, padding=0.0):
    left, top, right, bottom = box
    return left - padding <= x <= right + padding and top - padding <= y <= bottom + padding


def _unclipped(box, width, height):
    left, top, right, bottom = box
    return left > 2 and top > 2 and right < width - 3 and bottom < height - 3


def _estimate_openings(plate, previous):
    left, top, right, bottom = plate.xyxy
    width, height = right - left, bottom - top
    if previous is not None:
        old_left, old_top, old_right, old_bottom = previous.plate.xyxy
        old_width, old_height = old_right - old_left, old_bottom - old_top
        intersection = (
            max(0, min(right, old_right) - max(left, old_left))
            * max(0, min(bottom, old_bottom) - max(top, old_top))
        )
        union = width * height + old_width * old_height - intersection
        if intersection >= 0.65 * union:
            # Anchor the last confirmed pin boxes to the current plate.
            sx, sy = width / old_width, height / old_height
            boxes = []
            for opening in (previous.left, previous.right):
                x1, y1, x2, y2 = opening.xyxy
                boxes.append(Detection((
                    left + (x1 - old_left) * sx, top + (y1 - old_top) * sy,
                    left + (x2 - old_left) * sx, top + (y2 - old_top) * sy,
                ), plate.score))
            return tuple(boxes)

    # Typical Type G opening size, including padding around the three slots.
    half_width = 0.78 * PIN_PITCH / PLATE_WIDTH * width
    half_height = 0.78 * PIN_PITCH / PLATE_HEIGHT * height
    cy = top + 0.60 * height
    return tuple(
        Detection((cx - half_width, cy - half_height, cx + half_width, cy + half_height), plate.score)
        for cx in (left + 0.29 * width, left + 0.71 * width)
    )


def locate_target(image, detections, previous=None):
    if not detections:
        return None

    height, width = image.shape[:2]
    candidates = detections[:5]
    margin_x, margin_y = 0.80, 0.35
    # A detection of either half is sufficient to search for its neighbor.
    x1 = max(0, int(min(b.xyxy[0] - margin_x * (b.xyxy[2] - b.xyxy[0]) for b in candidates)))
    y1 = max(0, int(min(b.xyxy[1] - margin_y * (b.xyxy[3] - b.xyxy[1]) for b in candidates)))
    x2 = min(width, int(max(b.xyxy[2] + margin_x * (b.xyxy[2] - b.xyxy[0]) for b in candidates)) + 1)
    y2 = min(height, int(max(b.xyxy[3] + margin_y * (b.xyxy[3] - b.xyxy[1]) for b in candidates)) + 1)
    roi = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 680 / max(roi.shape))
    if scale < 1:
        roi = cv2.resize(roi, (round(roi.shape[1] * scale), round(roi.shape[0] * scale)),
                         interpolation=cv2.INTER_AREA)

    ports = _ports(_slots(roi), roi.shape[1])
    best = None
    best_error = float("inf")
    for left in ports:
        for right in ports:
            separation = right.x - left.x
            pitch = (left.pitch + right.pitch) / 2
            if not 2.08 * pitch <= separation <= 4.3 * pitch or left.slots & right.slots:
                continue
            vertical_gap = abs(left.y - right.y)
            if vertical_gap > 0.40 * pitch + 0.20 * separation:
                continue
            if not 0.66 <= left.pitch / right.pitch <= 1.52:
                continue
            anchors = [
                b for b in candidates if any(_contains(b.xyxy, x1 + p.x / scale, y1 + p.y / scale,
                                                       0.23 * pitch / scale) for p in (left, right))
            ]
            if not anchors:
                continue
            cx = x1 + (left.x + right.x) / (2 * scale)
            cy = y1 + (left.y + right.y) / (2 * scale)
            pitch /= scale
            rise = (left.rise + right.rise) / (2 * scale)
            expected_w = PLATE_WIDTH / PIN_PITCH * pitch
            expected_h = PLATE_HEIGHT / PIN_PITCH * rise
            cy -= 0.25 * rise
            plate = None
            plate_error = float("inf")
            for b in anchors:
                l, t, r, d = b.xyxy
                w, h = r - l, d - t
                if not (_unclipped(b.xyxy, width, height) and 0.78 <= w / expected_w <= 1.26
                        and 0.73 <= h / expected_h <= 1.36):
                    continue
                if abs((l + r) / 2 - cx) > 0.60 * pitch or abs((t + d) / 2 - cy) > 0.78 * rise:
                    continue
                if not all(_contains(b.xyxy, x1 + p.x / scale, y1 + p.y / scale) for p in (left, right)):
                    continue
                error = abs(w / expected_w - 1) + abs(h / expected_h - 1) - 0.12 * b.score
                if error < plate_error:
                    plate, plate_error = b, error

            score = max(b.score for b in anchors)
            error = (left.error + right.error + 0.22 * abs(separation / scale / pitch - 3.05)
                     + 0.3 * vertical_gap / separation + 0.55 * abs(left.pitch - right.pitch) / max(left.pitch, right.pitch)
                     - 0.32 * score - 0.22 * (plate is not None))
            if error >= best_error:
                continue
            best_error = error
            source = "Faceplate box"
            if plate is None:
                plate = Detection((cx - expected_w / 2, cy - expected_h / 2,
                                   cx + expected_w / 2, cy + expected_h / 2), score)
                source = "Slot spacing"
            a, b = (Detection(tuple(origin + v / scale for v, origin in zip(p.box, (x1, y1, x1, y1))),
                              score) for p in (left, right))
            best = Target(plate, a, b, source, True)

    if best is not None:
        return best

    # Use pin-sized estimates when only the full plate can be detected.
    for plate in candidates:
        left, top, right, bottom = plate.xyxy
        w, h = right - left, bottom - top
        if not (_unclipped(plate.xyxy, width, height) and min(w, h) > 10 and 1.43 <= w / h <= 2.10):
            continue
        a, b = _estimate_openings(plate, previous)
        return Target(plate, a, b, "Faceplate box", False)
    return None
