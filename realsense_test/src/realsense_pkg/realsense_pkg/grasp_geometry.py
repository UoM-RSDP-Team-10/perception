"""Fit a square top face from aligned depth in a platform coordinate frame."""

from dataclasses import dataclass
from math import atan2, ceil, cos, sin

import cv2
import numpy as np


@dataclass
class GraspEstimate:
    """Top-centre position in metres and one edge-axis yaw in radians."""

    centre: tuple
    yaw: float


class DepthFrame:
    """Provide depth samples in the original colour-image coordinates."""

    def __init__(self, image, encoding):
        """Read a metric ROS depth image in either standard representation."""
        self.image = image
        self.scale = {'16UC1': 0.001, '32FC1': 1.0}[encoding]

    def distance(self, box):
        """Return the median valid depth near the candidate centre in metres."""
        x, y, width, height = box
        inner = self.image[
            y + height // 4:y + ceil(height * 0.75):3,
            x + width // 4:x + ceil(width * 0.75):3,
        ]
        valid = inner[np.isfinite(inner) & (inner > 0)]
        if valid.size < 4:
            return None
        return float(np.median(valid)) * self.scale

    def top_face(self, frame, box, bounds, calibration, top_z, side, tolerance):
        """Return the outline pose only when a square patch exists at the expected height."""
        platform, grid_y, grid_x, shape = self._block_samples(frame, box, bounds, calibration)
        on_top = np.abs(platform[:, 2] - top_z) <= tolerance
        points = _connected_top(platform, grid_y, grid_x, shape, on_top)
        return _fit_square(points, top_z, side)

    def automatic_top_face(
        self, frame, box, bounds, calibration, extent, side, height, tolerance, lower=None,
    ):
        """Infer an on-platform block's top height and dense square outline."""
        positions, grid_y, grid_x, shape = self._block_samples(frame, box, bounds, calibration)
        # Permit slight quantisation of the measured reference plane and edges.
        xy = positions[:, :2]
        lower = np.zeros(2) if lower is None else lower
        within = ((xy >= lower - 0.016) & (xy <= extent + 0.016)).all(axis=1)
        z = positions[:, 2]
        positive = within & (z > 0.012) & (z < 0.18)
        if np.count_nonzero(positive) < 16:
            return None, 'need on-platform depth'
        if height:
            peaks = [height]
        else:
            bins = np.linspace(0.012, 0.18, 43)
            counts, _ = np.histogram(z[positive], bins)
            peaks = []
            support = np.convolve(counts, [1, 1, 1], mode='same')
            for i in np.argsort(-support):
                if support[i] < 12 or len(peaks) >= 3:
                    break
                candidate = (bins[i] + bins[i + 1]) / 2
                if all(abs(candidate - prev) >= 0.012 for prev in peaks):
                    peaks.append(candidate)
        tolerance = max(tolerance, 0.009)
        for peak in peaks:
            on_top = positive & (np.abs(z - peak) <= tolerance)
            points = _connected_top(positions, grid_y, grid_x, shape, on_top)
            if len(points) < 16:
                continue
            top_z = float(np.median(points[:, 2]))
            if float(np.ptp(np.percentile(points[:, 2], [10, 90]))) > 0.014:
                continue
            estimate = _fit_square(points, top_z, side)
            if estimate is not None:
                return estimate, 'confirming'
        estimate = _fit_vertical_face(positions[positive], calibration[3][:2], side, height)
        if estimate is not None:
            xy = np.asarray(estimate.centre[:2])
            if ((xy >= lower - 0.016) & (xy <= extent + 0.016)).all():
                return estimate, 'side'
        return None, 'need clear top or side'

    def _block_samples(self, frame, box, bounds, calibration):
        x, y, width, height = box
        step = max(1, ceil(max(width, height) / 48))
        x1, y1 = x + width, y + height
        hsv = cv2.cvtColor(frame[y:y1:step, x:x1:step], cv2.COLOR_BGR2HSV)
        depth = self.image[y:y1:step, x:x1:step]
        mask = (cv2.inRange(hsv, *bounds) > 0) & np.isfinite(depth) & (depth > 0)
        ys, xs = np.nonzero(mask)
        if len(xs) < 16:
            return np.empty((0, 3)), ys[:0], xs[:0], depth.shape
        pixels = np.column_stack((x + step * xs, y + step * ys))
        matrix, distortion, rotation, translation = calibration
        rays = cv2.undistortPoints(pixels.astype(np.float32), matrix, distortion)
        z = depth[ys, xs].astype(np.float32) * self.scale
        camera_points = np.column_stack((rays.reshape(-1, 2) * z[:, None], z))
        return camera_points @ rotation.T + translation, ys, xs, depth.shape


def _connected_top(platform, ys, xs, shape, on_top):
    if np.count_nonzero(on_top) < 16:
        return platform[:0]
    mask = np.zeros(shape, np.uint8)
    mask[ys[on_top], xs[on_top]] = 1
    # Use closing for connectivity, then fit only the measured samples.
    connected = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
    if count < 2:
        return platform[:0]
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return platform[on_top & (labels[ys, xs] == largest)]


def _fit_square(points, top_z, side):
    if len(points) < 16:
        return None
    footprint = np.ascontiguousarray(points[:, :2], dtype=np.float32)
    hull = cv2.convexHull(footprint)
    if not side:
        _, (width, height), _ = cv2.minAreaRect(hull)
        side = (width + height) / 2
        if not 0.015 < side < 0.16 or not 0.45 * side < top_z < 2.2 * side:
            return None
    outline = cv2.approxPolyDP(hull, 0.045 * side, True).reshape(-1, 2)
    edges = np.roll(outline, -1, axis=0) - outline
    lengths = np.linalg.norm(edges, axis=1)
    long_edges = lengths >= 0.40 * side
    if np.count_nonzero(long_edges) < 2:
        return None
    axes = edges[long_edges] / lengths[long_edges, None]
    angles = 4 * np.arctan2(axes[:, 1], axes[:, 0])
    weights = lengths[long_edges]
    # Consider the dominant orthogonal edges, excluding a diagonal from a depth hole.
    agreement = np.cos(angles[:, None] - angles) > 0.63
    group = agreement[int(np.argmax(agreement @ weights))]
    alignments = np.abs(axes[group] @ axes[group].T)
    if not np.any(alignments < 0.30):
        return None
    horizontal = np.average(np.cos(angles[group]), weights=weights[group])
    vertical = np.average(np.sin(angles[group]), weights=weights[group])
    yaw = atan2(vertical, horizontal) / 4
    basis = np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])
    oriented = footprint @ basis
    low, high = np.percentile(oriented, [1, 99], axis=0)
    a, b = high - low
    if min(a, b) < 0.70 * side or max(a, b) > 1.25 * side or min(a, b) < 0.66 * max(a, b):
        return None
    if cv2.contourArea(hull) < 0.68 * a * b:
        return None
    cx, cy = ((low + high) / 2) @ basis.T
    return GraspEstimate((float(cx), float(cy), float(top_z)), yaw)


def _fit_vertical_face(points, camera_xy, known_side, known_height):
    # A visible vertical cube face can supply yaw when grazing incidence
    # leaves too few valid depth pixels on the top.
    if len(points) < 28 or float(np.ptp(points[:, 2])) < 0.019:
        return None
    xy = points[:, :2]
    span = np.arange(0, len(points), max(1, len(points) // 14))
    pairs = xy[span]
    diffs = (pairs[:, None] - pairs).reshape(-1, 2)
    lengths = np.linalg.norm(diffs, axis=1)
    normals = diffs[lengths > 0.018, ::-1] * [-1., 1.]
    if len(normals) == 0:
        return None
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    angles = np.arctan2(normals[:, 1], normals[:, 0]) % np.pi
    _, unique = np.unique(np.round(angles / 0.07), return_index=True)
    candidates = []
    for normal in normals[unique]:
        distance = xy @ normal
        bins = np.floor((distance - distance.min()) / 0.005).astype(int)
        largest = int(np.argmax(np.bincount(bins)))
        layer = bins == largest
        on_face = np.abs(distance - np.median(distance[layer])) <= 0.0055
        support = np.count_nonzero(on_face)
        if support >= max(24, 0.27 * len(points)):
            candidates.append((support, points[on_face]))
    for _, face in sorted(candidates, key=lambda item: item[0], reverse=True)[:4]:
        centre = face[:, :2].mean(axis=0)
        deviations = face[:, :2] - centre
        _, axes = np.linalg.eigh(deviations.T @ deviations)
        normal, tangent = axes.T
        low, high = np.percentile(deviations @ tangent, [2, 98])
        bottom, top = np.percentile(face[:, 2], [8, 98])
        width = high - low
        height = known_height or float(top + 0.001)
        side = known_side or float(width)
        if not (0.021 < height < 0.18 and 0.018 < side < 0.16):
            continue
        if not (0.67 * side <= width <= 1.17 * side
                and 0.65 * height <= top <= 1.12 * height
                and bottom < 0.47 * height and top - bottom > 0.36 * height):
            continue
        if not known_side and not 0.66 * height <= width <= 1.19 * height:
            continue
        if abs((centre - camera_xy) @ normal) < 0.04:
            continue
        if (centre - camera_xy) @ normal < 0:
            normal = -normal
        cx, cy = centre + 0.5 * ((high + low) * tangent + side * normal)
        return GraspEstimate((float(cx), float(cy), height),
                             atan2(tangent[1], tangent[0]))
    return None


def quaternion_from_rotation(matrix):
    """Convert a proper rotation matrix to an ROS (x, y, z, w) quaternion."""
    vector = cv2.Rodrigues(matrix.astype(np.float64))[0].ravel()
    angle = np.linalg.norm(vector)
    xyz = vector * (sin(angle / 2) / angle) if angle > 1e-10 else np.zeros(3)
    return (*xyz, cos(angle / 2))


def camera_intrinsics(info, frame_id, shape):
    """Return OpenCV intrinsics for a matching colour frame."""
    if (info is None or (info.height, info.width) != shape
            or info.header.frame_id != frame_id
            or info.distortion_model not in ('plumb_bob', 'rational_polynomial')):
        return None
    matrix = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(info.d, dtype=np.float64)
    if (matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.isfinite(matrix).all()
            or not np.isfinite(distortion).all()
            or distortion.size not in (0, 4, 5, 8, 12, 14)):
        return None
    return matrix, distortion


def platform_pose(pixels, width, height, matrix, distortion):
    """Find the platform's pose in the colour frame from four rectangle corners."""
    image_points = np.asarray(pixels, dtype=np.float64).reshape(4, 2)
    corners = np.asarray(image_points, dtype=np.float32)
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners, oriented=True) > -800:
        raise ValueError('Click O, +X, +X+Y, +Y in counter-clockwise order on a clear rectangle.')
    reference = np.array([
        [0.0, 0.0, 0.0], [width, 0.0, 0.0],
        [width, height, 0.0], [0.0, height, 0.0],
    ])
    success, rotation, translation = cv2.solvePnP(
        reference, image_points, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise ValueError('Platform fit failed. Check the corner placement and paper dimensions.')
    orientation = cv2.Rodrigues(rotation)[0]
    projected, _ = cv2.projectPoints(reference, rotation, translation, matrix, distortion)
    errors = np.linalg.norm(projected.reshape(4, 2) - image_points, axis=1)
    camera_height = (-orientation.T @ translation)[2, 0]
    if (np.max(errors) > 4.0 or not 0.05 < camera_height
            or np.min((reference @ orientation.T + translation.ravel())[:, 2]) <= 0):
        raise ValueError('Platform fit has high error. Recheck the clicks and camera angle.')
    angle = np.linalg.norm(rotation)
    xyz = rotation.ravel() * (sin(angle / 2) / angle) if angle > 1e-10 else np.zeros(3)
    return translation.ravel(), (*xyz, cos(angle / 2)), float(np.max(errors))


def rotation_matrix(quaternion):
    """Convert an ROS (x, y, z, w) quaternion to a rotation matrix."""
    q = np.asarray(quaternion, dtype=np.float64)
    length = np.linalg.norm(q)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError('Invalid camera transform quaternion.')
    x, y, z, w = q / length
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])
