"""Lens calibration, rectification and projection for Socket Tracker."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import radians, tan
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


BOARD = (9, 6)  # Inner corners of a 10 × 7 square checkerboard.
MIN_VIEWS = 8
DEFAULT_FOV = 120
PROFILE_DIR = Path(__file__).resolve().parent / ".calibration"


@dataclass(frozen=True)
class Lens:
    fov: int = DEFAULT_FOV
    matrix: tuple[float, ...] = ()
    coefficients: tuple[float, ...] = ()
    rms: float | None = None
    model: str = "fisheye"

    @property
    def fitted(self):
        return self.rms is not None

    @property
    def description(self):
        if self.model == "division":
            return f"Photo-fitted correction · ~{self.fov}° horizontal FOV"
        if self.fitted:
            return f"Calibrated lens · {self.rms:.2f} px fit error"
        return f"Estimated lens · {self.fov}° horizontal FOV"

    @property
    def range_source(self):
        if self.model == "division":
            return "Estimated focal length"
        return "Calibrated lens" if self.fitted else "Estimated lens"

    def with_estimated_fov(self, fov):
        if self.model != "division":
            return Lens(fov)
        # Change the distance scale while preserving the fitted warp in pixel coordinates.
        scale = tan(radians(self.fov / 2)) / tan(radians(fov / 2))
        matrix = list(self.matrix)
        matrix[0] *= scale
        matrix[4] *= scale
        return replace(self, fov=fov, matrix=tuple(matrix),
                       coefficients=(self.coefficients[0] * scale ** 2,))


def profile_path(camera_key, size):
    width, height = size
    key = sha256(camera_key.encode()).hexdigest()[:16]
    return PROFILE_DIR / f"{key}-{width}x{height}.json"


def load_lens(camera_key, size):
    try:
        data = json.loads(profile_path(camera_key, size).read_text(encoding="utf-8"))
        lens = Lens(int(data["fov"]), tuple(data["matrix"]), tuple(data["coefficients"]), data["rms"],
                    data.get("model", "fisheye"))
        if not 40 <= lens.fov <= 175:
            return Lens()
        if not lens.fitted:
            return Lens(lens.fov)
        values = (*lens.matrix, *lens.coefficients, lens.rms)
        coefficient_count = {"fisheye": 4, "division": 1}.get(lens.model)
        if len(lens.matrix) == 9 and len(lens.coefficients) == coefficient_count and np.isfinite(values).all():
            if lens.matrix[0] > 0 and lens.matrix[4] > 0 and lens.rms >= 0:
                if lens.model == "fisheye" or lens.coefficients[0] <= 0:
                    return lens
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return Lens()


def save_lens(camera_key, size, lens):
    path = profile_path(camera_key, size)
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(asdict(lens), indent=2)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            file.write(data)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def estimated_intrinsics(size, fov):
    width, height = size
    focal = width / radians(fov)
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]],
                    dtype=np.float64)


class Rectifier:
    def __init__(self, size, lens):
        self.size = size
        self.model = lens.model
        self.raw = (
            np.array(lens.matrix, dtype=np.float64).reshape(3, 3)
            if lens.fitted else estimated_intrinsics(size, lens.fov)
        )
        self.distortion = np.array(lens.coefficients if lens.fitted else [0.0] * 4, dtype=np.float64)
        if self.model == "division":
            self.pinhole = self.raw.copy()
            width, height = size
            ys, xs = np.ogrid[:height, :width]
            fx, fy = self.raw.diagonal()[:2]
            cx, cy = self.raw[:2, 2]
            x, y = (xs - cx) / fx, (ys - cy) / fy
            factor = self._division_scale(x, y)
            raw_x = np.asarray(cx + fx * x * factor, dtype=np.float32)
            raw_y = np.asarray(cy + fy * y * factor, dtype=np.float32)
            self.maps = cv2.convertMaps(raw_x, raw_y, cv2.CV_16SC2)
            return

        rotation = np.eye(3)
        self.pinhole = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            self.raw, self.distortion, size, rotation, balance=0.25,
        )
        if not np.isfinite(self.pinhole).all() or min(self.pinhole[0, 0], self.pinhole[1, 1]) <= 1:
            raise ValueError("The lens fit could not produce a usable corrected image.")
        self.maps = cv2.fisheye.initUndistortRectifyMap(
            self.raw, self.distortion, rotation, self.pinhole, size, cv2.CV_16SC2,
        )

    def correct(self, image):
        return cv2.remap(image, *self.maps, cv2.INTER_LINEAR)

    def _division_scale(self, x, y):
        # Invert r_corrected = r_raw / (1 + k * r_raw²) to sample the raw frame.
        return 2 / (1 + np.sqrt(1 - 4 * self.distortion[0] * (x * x + y * y)))

    def raw_box(self, box):
        # Sample the perimeter because straight corrected edges can curve in the raw view.
        left, top, right, bottom = box
        xs, ys = np.linspace(left, right, 9), np.linspace(top, bottom, 9)
        points = np.column_stack((
            np.r_[xs, xs, np.full(9, left), np.full(9, right)],
            np.r_[np.full(9, top), np.full(9, bottom), ys, ys],
        ))
        rays = (points - self.pinhole[:2, 2]) / self.pinhole.diagonal()[:2]
        if self.model == "division":
            factor = self._division_scale(*rays.T)
            raw = rays * factor[:, None] * self.raw.diagonal()[:2] + self.raw[:2, 2]
        else:
            raw = cv2.fisheye.distortPoints(rays.reshape(-1, 1, 2), self.raw, self.distortion).reshape(-1, 2)
        low = np.clip(raw.min(axis=0), 0, np.array(self.size) - 1)
        high = np.clip(raw.max(axis=0), 0, np.array(self.size) - 1)
        return (*low, *high)


def make_checkerboard():
    across, down = BOARD[0] + 1, BOARD[1] + 1
    squares = np.indices((down, across)).sum(axis=0) % 2 * 255
    board = cv2.resize(squares.astype(np.uint8), (across * 200, down * 200),
                       interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(board, 110, 110, 110, 110, cv2.BORDER_CONSTANT, value=255)


def find_board(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = min(1.0, 960 / max(height, width))
    if scale < 1:
        gray = cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(gray, BOARD, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if found:
        return corners.astype(np.float64) * np.array([width / gray.shape[1], height / gray.shape[0]])
    return None


def similar_view(corners, samples, size):
    threshold = 0.026 * min(size)
    for sample in samples:
        for ordered in (corners, corners[::-1]):
            if np.sqrt(np.square(ordered - sample).sum(axis=2).mean()) < threshold:
                return True
    return False


def fit_lens(samples, size, fov):
    if len(samples) < MIN_VIEWS:
        raise ValueError(f"Capture at least {MIN_VIEWS} views.")
    coverage = np.concatenate(samples).reshape(-1, 2)
    if (np.ptp(coverage, axis=0) / size < (0.68, 0.62)).any():
        raise ValueError("Move the checkerboard toward each frame edge and capture more views.")
    grid = np.zeros((BOARD[0] * BOARD[1], 1, 3), dtype=np.float64)
    grid[:, 0, :2] = np.indices(BOARD).T.reshape(-1, 2)
    flags = (cv2.fisheye.CALIB_USE_INTRINSIC_GUESS | cv2.fisheye.CALIB_FIX_SKEW
             | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)
    error_message = "The lens fit did not converge. Try more varied views near the frame edges."
    theta2 = np.linspace(0.0, 1.53, 100) ** 2
    # If the captured views do not support four terms, retry with two radial terms.
    for constraints in (0, cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4):
        try:
            rms, matrix, distortion, _, _ = cv2.fisheye.calibrate(
                [grid] * len(samples), samples, size, estimated_intrinsics(size, fov),
                np.zeros((4, 1)), flags=flags | constraints,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 70, 1e-7),
            )
        except cv2.error:
            continue
        coefficients = distortion.ravel()
        derivative = np.polynomial.polynomial.polyval(theta2, np.r_[1.0, coefficients * [3, 5, 7, 9]])
        if not (derivative > 0).all():
            continue
        try:
            return _validated_fit(rms, matrix, coefficients, size, fov)
        except ValueError as error:
            error_message = str(error)
    raise ValueError(error_message)


def _validated_fit(rms, matrix, coeffs, size, fov):
    if not np.isfinite(matrix).all() or not np.isfinite(coeffs).all() or not np.isfinite(rms):
        raise ValueError("The lens fit returned invalid values. Try more varied views.")
    if rms > max(1.4, min(size) / 400):
        raise ValueError(f"The fit error was {rms:.2f} px. Try sharper views with the board held flat.")
    if not (0.1 * size[0] < matrix[0, 0] < 3 * size[0] and 0.75 < matrix[0, 0] / matrix[1, 1] < 1.3):
        raise ValueError("The lens fit is inconsistent. Capture the board at different angles and distances.")
    lens = Lens(fov, tuple(matrix.ravel()), tuple(coeffs), float(rms))
    Rectifier(size, lens)
    return lens
