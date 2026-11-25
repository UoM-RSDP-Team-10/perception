"""Recover a fixed platform frame from a rectangular RealSense depth surface."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

from .grasp_geometry import quaternion_from_rotation


PLANE_TOLERANCE = 0.009
KERNEL = np.ones((3, 3), np.uint8)
CAMERA_UP = np.array([0.0, -0.8, -0.6], dtype=np.float32)


@dataclass
class Platform:
    """A depth-measured plane, origin and orthonormal axes in the optical frame."""

    origin: np.ndarray
    rotation: np.ndarray  # Rows are the platform axes in optical coordinates.
    extent: np.ndarray
    pixels: np.ndarray
    support: tuple
    lower: np.ndarray
    origin_pixel: np.ndarray
    front_only: bool = False
    support_axis: int = 2

    def agrees_with(self, other):
        """Check that successive measurements use the same physical corner and axes."""
        return (self.front_only == other.front_only
                and np.linalg.norm(self.origin - other.origin) < 0.045
                and np.min(np.diag(self.rotation @ other.rotation.T)) > 0.993)


class PlatformTracker:
    """Search at startup, then validate the locked plane against sparse depth."""

    def __init__(self, intrinsics, shape, roi):
        """Precompute camera rays for a subsampled image."""
        self.intrinsics = intrinsics
        self.step = max(3, ceil(shape[1] / 144))
        y, x = np.mgrid[:shape[0]:self.step, :shape[1]:self.step]
        pixels = np.stack((x, y), axis=-1)
        rays = cv2.undistortPoints(
            pixels.reshape(-1, 2).astype(np.float32), *intrinsics,
        ).reshape(*x.shape, 2)
        self.rays = np.dstack((rays, np.ones_like(x, dtype=np.float32)))
        self.search = ((x >= roi[0] * shape[1]) & (x < roi[2] * shape[1])
                       & (y >= roi[1] * shape[0]) & (y < roi[3] * shape[0]))
        self.shape = shape
        self.rng = np.random.default_rng(261)
        self.platform = None
        self.candidate = None
        self.hits = 0
        self.candidate_misses = 0
        self.next_check = 0.0
        self.failures = 0
        self.status = 'Platform: finding depth plane'
        self.quaternion = None

    def update(self, depth, now, frame=None):
        """Return an active frame after confirmation and occasional revalidation."""
        if now < self.next_check:
            return self.platform if self.failures == 0 else None
        self.next_check = now + 0.35
        z = depth.image[::self.step, ::self.step].astype(np.float32) * depth.scale
        if self.platform is not None:
            if self._still_in_place(z):
                self.failures = 0
                self.status = self._lock_label(self.platform)
                return self.platform
            self.failures += 1
            self.status = 'Platform: rechecking visible surface'
            if self.failures < 3:
                return None
            self.platform = self.candidate = None
            self.quaternion = None
            self.failures = self.hits = 0

        fit, self.status = self._find_platform(z, frame)
        if fit is None:
            self.candidate_misses += 1
            if self.candidate_misses >= 3:
                self.candidate = None
                self.hits = 0
            return None
        self.candidate_misses = 0
        self.hits = self.hits + 1 if self.candidate is not None and fit.agrees_with(
            self.candidate
        ) else 1
        self.candidate = fit
        self.status = f'Platform: confirming edges {self.hits}/3'
        if self.hits >= 3:
            self.platform = fit
            self.quaternion = quaternion_from_rotation(fit.rotation.T)
            self.status = self._lock_label(fit)
        return self.platform

    @staticmethod
    def _lock_label(platform):
        if platform.support_axis == 1:
            return 'Front face locked'
        return 'Front edge locked' if platform.front_only else 'Platform locked'

    def _still_in_place(self, z):
        yy, xx = self.platform.support
        normal = self.platform.rotation[self.platform.support_axis]
        projected = np.einsum('ij,j->i', self.rays[yy, xx], normal) * z[yy, xx]
        offset = self.platform.origin @ normal
        return np.count_nonzero(np.abs(projected - offset) < 0.018) >= 0.5 * xx.size

    def _find_platform(self, z, frame=None):
        valid = (z > 0.17) & (z < 3.5)
        grid = self.rays * np.where(valid, z, 0)[..., None]
        indices = np.flatnonzero(valid & self.search)
        if frame is not None and self.candidate is not None and self.candidate.support_axis == 1:
            front, status = self._from_front_face(grid, valid, frame)
            if front is not None and front.agrees_with(self.candidate):
                return front, ''
        else:
            front, status = None, ''
        if indices.size < 160:
            if frame is not None and not status:
                front, status = self._from_front_face(grid, valid, frame)
            return front, status or 'Platform: too little valid depth'
        sampled = grid.reshape(-1, 3)[indices]
        test = sampled[::max(1, ceil(len(sampled) / 3500))]
        triplets = sampled[self.rng.integers(0, len(sampled), (72, 3))]
        normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        candidates = []
        if self.candidate is not None and self.candidate.support_axis == 2:
            n = self.candidate.rotation[2]
            candidates.append((float('inf'), n, n @ self.candidate.origin))
        for n, length, point in zip(normals, lengths, triplets[:, 0]):
            if length < 0.006:
                continue
            n = n / length
            n = -n if n @ point > 0 else n
            if n @ CAMERA_UP < 0.54:
                continue
            offset = n @ point
            on_plane = np.abs(np.einsum('ij,j->i', test, n) - offset) < PLANE_TOLERANCE
            count = np.count_nonzero(on_plane)
            if count < max(100, 0.13 * len(test)):
                continue
            depth_score = 1.0 + 0.85 / (0.45 + float(np.median(test[on_plane, 2])))
            score = count * depth_score
            candidates.append((score, n, offset))

        tried = []
        edge_fit = None
        for _, normal, offset in sorted(candidates, key=lambda item: item[0], reverse=True):
            if any(normal @ n > 0.994 and abs(offset - d) < 0.025 for n, d in tried):
                continue
            if len(tried) >= 5:
                break
            tried.append((normal, offset))
            platform = self._fit_rectangle(grid, valid, normal, offset, frame)
            if platform is None:
                continue
            if not platform.front_only:
                return platform, ''
            edge_fit = platform
            break
        if frame is not None and not status and front is None:
            front, status = self._from_front_face(grid, valid, frame)
        if front is not None:
            # The verified front panel identifies the actual work edge.
            # Keep the top fit if both methods agree on the rim height and axis.
            if (edge_fit is not None
                    and np.max(np.abs((edge_fit.origin - front.origin) @ front.rotation[1:].T))
                    < .028
                    and np.min(np.diag(edge_fit.rotation @ front.rotation.T)) > .982):
                return edge_fit, ''
            return front, ''
        if edge_fit is not None:
            return edge_fit, ''
        return None, status or ('Platform: show front edge' if tried
                                else 'Platform: no flat surface')

    def _fit_rectangle(self, grid, valid, normal, offset, frame):
        distance = np.einsum('ijk,k->ij', grid, normal) - offset
        seed = grid[valid & self.search & (np.abs(distance) < PLANE_TOLERANCE)]
        if len(seed) < 100:
            return None
        centre = seed.mean(axis=0)
        deviations = seed - centre
        _, vectors = np.linalg.eigh(deviations.T @ deviations)
        refined = vectors[:, 0]
        normal = -refined if refined @ normal < 0 else refined
        distance = np.einsum('ijk,k->ij', grid, normal) - centre @ normal
        mask = valid & (np.abs(distance) < PLANE_TOLERANCE)
        connected = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL)
        count, labels = cv2.connectedComponents(connected)
        if count < 2:
            return None
        sizes = np.bincount(labels[mask & self.search], minlength=count)
        sizes[0] = 0
        largest = int(np.argmax(sizes))
        observed = mask & (labels == largest)
        points = grid[observed]
        if sizes[largest] < 100 or len(points) < 160:
            return None
        if frame is not None and normal[1] > -0.57:
            blue, _ = self._panel_colours(frame)
            if np.mean(blue[observed]) > 0.63:
                return None

        centre = points.mean(axis=0)
        diffs = points - centre
        _, vectors = np.linalg.eigh(diffs.T @ diffs)
        refined = vectors[:, 0]
        normal = -refined if refined @ normal < 0 else refined
        inliers = np.abs(diffs @ normal) < PLANE_TOLERANCE
        point_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        basis_x = point_x - (point_x @ normal) * normal
        basis_x /= np.linalg.norm(basis_x)
        basis_y = np.cross(normal, basis_x)
        basis = np.stack((basis_x, basis_y))
        coords = np.ascontiguousarray(diffs[inliers] @ basis.T, dtype=np.float32)
        if len(coords) < 160:
            return None
        hull = cv2.convexHull(coords)
        outline = cv2.approxPolyDP(hull, 0.012, True).reshape(-1, 2)
        rect = self._axes_and_bounds(coords, outline, centre, basis, hull)
        front_only = rect is None
        if front_only:
            front = self._front_edge(grid, valid, observed, centre, normal, basis, frame)
            if front is None:
                return None
            axis, front_centre = front
            axes = np.array([axis, [-axis[1], axis[0]]])
            oriented = coords @ axes.T
            low, high = np.percentile(oriented, [1, 99], axis=0)
            low[1] = front_centre @ axes[1]
            if high[1] - low[1] < 0.14:
                return None
            along_edge = 0.5 * (low[0] + high[0])
            reference = np.array([along_edge, low[1]])
        else:
            axes, low, high = rect
            reference = low

        rotation = np.vstack((axes @ basis, normal))
        origin = centre + reference @ rotation[:2]
        lower, upper = low - reference, high - reference
        world_outline = np.array([
            lower, [upper[0], lower[1]], upper, [lower[0], upper[1]],
        ])
        projection = self._project(
            np.vstack((origin + world_outline @ rotation[:2], origin))
        )
        yy, xx = np.nonzero(observed)
        xy = diffs[inliers] @ rotation[:2].T
        margin = 0.04 * (high - low)
        inside = ((xy > low + margin) & (xy < high - margin)).all(axis=1)
        support_y = yy[inliers][inside][::3]
        support_x = xx[inliers][inside][::3]
        if support_x.size < 50:
            return None
        return Platform(
            origin, rotation, upper, projection[:4], (support_y, support_x), lower,
            projection[4], front_only,
        )

    def _front_edge(self, grid, valid, observed, centre, normal, basis, frame):
        # Find depth steps with the same connected plane above them. A colour
        # seam can also locate the face when stereo depth erodes at the edge.
        core = cv2.morphologyEx(observed.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL) > 0
        distance = np.einsum('ijk,k->ij', grid, normal) - centre @ normal
        interior = core[:-5] & core[1:-4]
        drop = valid[4:-1] & (distance[4:-1] < -0.024)
        edge = interior & ~core[2:-3] & drop
        rgb_edge = self._blue_front_seam(frame, core) if frame is not None else None
        if rgb_edge is not None:
            # A coloured stripe on the same plane, or a distant wall visible
            # past the top, is not the face directly below this seam.
            yy, xx = np.nonzero(rgb_edge[:-4])
            below = (yy + 4, xx)
            step = distance[below]
            rim_z = (centre @ normal) / np.minimum(-0.02, self.rays[yy, xx] @ normal)
            dz = np.abs(grid[below][:, 2] - rim_z)
            contradicted = valid[below] & ((step >= -0.013) | (dz > 0.21))
            rgb_edge[yy[contradicted], xx[contradicted]] = False
        for mask, offset in ((rgb_edge, 0), (edge, 2)):
            if mask is None:
                continue
            yy, xx = np.nonzero(mask)
            good = (xx >= 4) & (xx < core.shape[1] - 4)
            yy, xx = yy[good] + offset, xx[good]
            if len(xx) < 14:
                continue
            rays = self.rays[yy, xx]
            denominator = rays @ normal
            below_horizon = denominator < -0.02
            z = (centre @ normal) / denominator[below_horizon]
            good_depth = (z > 0.15) & (z < 3.5)
            points = (rays[below_horizon][good_depth] * z[good_depth, None] - centre) @ basis.T
            line = _fit_front_line(points, xx[below_horizon][good_depth])
            if line is not None:
                return line
        return None

    def _panel_colours(self, frame):
        hsv = cv2.cvtColor(frame[::self.step, ::self.step], cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, (88, 65, 18), (142, 255, 215)) > 0
        pale = (hsv[..., 1] < 72) & (hsv[..., 2] > 86)
        return blue, pale

    def _blue_front_seam(self, frame, core):
        blue, light = self._panel_colours(frame)
        seam = np.zeros_like(core)
        if core.shape[0] < 11:
            return seam
        nearby_plane = np.zeros_like(core[8:-2])
        for offset in (2, 4, 6, 8):
            nearby_plane |= core[8 - offset:-2 - offset] & core[9 - offset:-1 - offset]
        seam[8:-2] = (nearby_plane & light[6:-4] & light[7:-3]
                      & blue[8:-2] & blue[9:-1] & blue[10:])
        return seam

    def _from_front_face(self, grid, valid, frame):
        """Recover the top plane from a raised front panel and its measured rim."""
        blue, pale = self._panel_colours(frame)
        if blue.shape[0] < 12:
            return None, ''
        panel = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(panel)
        rim = pale[:-4] & pale[1:-3] & blue[2:-2] & blue[3:-1] & blue[4:]
        yy, xx = np.nonzero(rim & self.search[2:-2])
        yy = yy + 2
        ids = labels[yy + 1, xx]
        hypotheses = []
        status = ''
        for label in np.argsort(-stats[:, cv2.CC_STAT_AREA]):
            if label == 0 or stats[label, cv2.CC_STAT_AREA] < 100:
                continue
            selected = ids == label
            if np.count_nonzero(selected) < 16 or np.ptp(xx[selected]) < 18:
                continue
            platform, evidence = self._face_geometry(
                grid, valid, pale, labels, label, yy[selected], xx[selected],
            )
            if platform is not None:
                hypotheses.append(platform)
            elif not status:
                status = evidence
        # The work platform is the near raised box in the configured work area.
        return min(hypotheses, key=lambda item: item.origin[2], default=None), status

    def _face_geometry(self, grid, valid, pale, labels, label, rim_y, rim_x):
        # RealSense can miss the narrow band at the lip. Recover samples from
        # farther down the same connected blue panel before fitting its plane.
        near_rows = rim_y[:, None] + np.array([2, 3, 4, 6, 8, 11, 15, 20, 26])
        near_rows = np.minimum(near_rows, grid.shape[0] - 1)
        rows, cols = np.unique(
            np.stack((near_rows, np.broadcast_to(rim_x[:, None], near_rows.shape)), axis=-1)
            .reshape(-1, 2), axis=0,
        ).T
        usable = valid[rows, cols] & (labels[rows, cols] == label)
        rows, cols = rows[usable], cols[usable]
        points = grid[rows, cols]
        depth_status = 'Platform: weak blue-face depth'
        if len(points) < 40:
            return None, depth_status

        near = np.abs(points[:, 2] - np.median(points[:, 2])) < 0.24
        points, rows, cols = points[near], rows[near], cols[near]
        if len(points) < 40:
            return None, depth_status
        triplets = points[self.rng.integers(0, len(points), (36, 3))]
        normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        on_face = np.zeros(len(points), dtype=bool)
        best = 0
        for source, normal, length in zip(triplets[:, 0], normals, lengths):
            if length < 0.002:
                continue
            normal = normal / length
            if abs(normal[2]) < 0.63 or abs(normal[1]) > 0.57:
                continue
            close = np.abs(points @ normal - source @ normal) < 0.009
            count = np.count_nonzero(close)
            if count > best:
                on_face, best = close, count
        if best < max(36, 0.70 * len(points)):
            return None, depth_status
        face = points[on_face]
        centre = face.mean(axis=0)
        diff = face - centre
        values, vectors = np.linalg.eigh(diff.T @ diff / len(face))
        if values[1] < 0.00042:
            return None, depth_status
        refined = vectors[:, 0]
        normal = -refined if refined @ centre > 0 else refined
        right = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
        right /= np.linalg.norm(right)
        down = np.cross(right, normal)
        basis = np.stack((right, down))
        rays = self.rays[rim_y, rim_x]
        denom = rays @ normal
        good = denom < -0.20
        z = (centre @ normal) / denom[good]
        rim_y, rim_x = rim_y[good], rim_x[good]
        edge_points = rays[good] * z[:, None]
        line = _fit_front_line((edge_points - centre) @ basis.T, rim_x, min_span=.17)
        if line is None:
            return None, 'Platform: rim geometry unclear'
        axis, anchor = line
        edge_axis = axis @ basis
        if abs(edge_axis[1]) > 0.46:
            return None, 'Platform: rim geometry unclear'
        into = -normal
        up = np.cross(edge_axis, into)
        rotation = np.vstack((edge_axis, into, up))
        origin = centre + anchor @ basis
        coordinates = (edge_points - origin) @ rotation.T
        on_rim = np.abs(coordinates[:, 2]) < 0.013
        rim_y, rim_x, z = rim_y[on_rim], rim_x[on_rim], z[on_rim]
        if len(rim_x) < 16:
            return None, 'Platform: rim geometry unclear'
        x_low, x_high = np.percentile(coordinates[on_rim, 0], [2, 98])
        panel_z = (face - origin) @ up
        if x_high - x_low < 0.175 or np.percentile(panel_z, 30) > -0.020:
            return None, 'Platform: rim geometry unclear'

        above_y = rim_y[:, None] - np.arange(1, 5)
        above_x = rim_x[:, None]
        above = grid[above_y, above_x]
        supported = valid[above_y, above_x] & pale[above_y, above_x]
        raised = supported & (above[..., 2] > z[:, None] + 0.035)
        raised_count = np.count_nonzero(raised.any(axis=1))
        if raised_count < max(12, 0.28 * len(rim_x)) and not self._has_corner_depth(
            grid, valid, labels == label, rim_y, origin, rotation, (x_low, x_high),
        ):
            return None, 'Platform: need depth at rim or side'
        # For a square platform the visible front width supplies a conservative
        # working extent. Retain measured top support extending beyond that.
        width = x_high - x_low
        top = grid[valid & pale & self.search] - origin
        top_xy = top @ rotation.T
        reachable = ((np.abs(top_xy[:, 2]) < 0.018) & (top_xy[:, 0] >= x_low)
                     & (top_xy[:, 0] <= x_high) & (top_xy[:, 1] <= 1.45 * width))
        reach = np.percentile(top_xy[reachable, 1], 95) if np.any(reachable) else 0.0
        upper = np.array([x_high, np.clip(max(width, reach), 0.17, 1.5)])
        lower = np.array([x_low, 0.0])
        outline = np.array([lower, [upper[0], 0.0], upper, [lower[0], upper[1]], [0., 0.]])
        pixels = self._project(origin + outline @ rotation[:2])
        return Platform(
            origin, rotation, upper, pixels[:4], (rows[on_face][::2], cols[on_face][::2]),
            lower, pixels[4], front_only=True, support_axis=1,
        ), ''

    def _has_corner_depth(self, grid, valid, panel, rim_y, origin, rotation, limits):
        # At least one side must depart from the fitted face, at a consistent
        # vertical line connected to the rim. A blue stripe on a wall fails.
        start_row = int(np.median(rim_y)) + 4
        end_row = min(panel.shape[0], int(rim_y.max()) + 34)
        rows = np.arange(start_row, end_row, 2)
        rows = rows[np.count_nonzero(panel[rows], axis=1) >= 12]
        if len(rows) < 5:
            return False
        for edge_id, sign in enumerate((-1, 1)):
            border = panel[rows] if sign < 0 else panel[rows, ::-1]
            cols = np.argmax(border, axis=1)
            if sign > 0:
                cols = panel.shape[1] - 1 - cols
            inside = cols[:, None] - sign * np.array([1, 2, 3, 4])
            outside = cols[:, None] + sign * np.array([1, 2, 3, 5])
            band = np.concatenate((inside, outside), axis=1)
            limits_ok = ((band >= 0) & (band < panel.shape[1])).all(axis=1)
            yy = rows[limits_ok, None]
            inside, outside = inside[limits_ok], outside[limits_ok]
            side = rotation[1]
            on_face = valid[yy, inside] & (np.abs((grid[yy, inside] - origin) @ side) < .017)
            behind = valid[yy, outside] & (((grid[yy, outside] - origin) @ side) > .035)
            good = (on_face.sum(axis=1) >= 1) & (behind.sum(axis=1) >= 1)
            if np.count_nonzero(good) < 5:
                continue
            side_rays = self.rays[rows[limits_ok][good], cols[limits_ok][good]]
            intersection = side_rays * ((origin @ side) / (side_rays @ side))[:, None]
            local = (intersection - origin) @ rotation.T
            side_x = local[:, 0]
            side_z = local[:, 2]
            if (abs(np.median(side_x) - limits[edge_id]) < .095
                    and np.ptp(np.percentile(side_x, [10, 90])) < .045
                    and np.ptp(side_z) > .055):
                return True
        return False

    def _axes_and_bounds(self, coords, outline, centre, basis, hull):
        edges = np.roll(outline, -1, axis=0) - outline
        lengths = np.linalg.norm(edges, axis=1)
        mid = outline + edges / 2
        probes = np.stack((mid - 0.27 * edges, mid + 0.27 * edges), axis=1)
        pixels = self._project(centre + probes.reshape(-1, 2) @ basis).reshape(-1, 2, 2)
        margin = 2.0 * self.step
        limits = np.array(self.shape[::-1]) - margin
        inside = ((pixels > margin) & (pixels < limits)).all(axis=(1, 2))
        long = (lengths > 0.105) & inside
        area = cv2.contourArea(hull)
        for i in np.argsort(-lengths):
            if not long[i]:
                continue
            axis = edges[i] / lengths[i]
            if abs(axis[0]) < abs(axis[1]):
                axis = np.array([-axis[1], axis[0]])
            if axis[0] < 0:
                axis = -axis
            axes = np.array([axis, [-axis[1], axis[0]]])
            oriented = coords @ axes.T
            low, high = np.percentile(oriented, [0.8, 99.2], axis=0)
            extent = high - low
            if not (0.16 <= min(extent) and max(extent) <= 2.4):
                continue
            if area < 0.77 * np.prod(extent):
                continue
            directions = edges[long] @ axes.T
            centres = mid[long] @ axes.T
            parallel = np.abs(directions[:, 1]) < 0.14 * np.abs(directions[:, 0])
            perpendicular = np.abs(directions[:, 0]) < 0.14 * np.abs(directions[:, 1])
            front = parallel & (np.abs(centres[:, 1] - low[1]) < 0.027)
            side = perpendicular & (np.abs(centres[:, 0] - low[0]) < 0.027)
            if front.any() and side.any():
                # Place the origin on the two actual edges, beyond sample percentiles.
                low = np.array([np.median(centres[side, 0]), np.median(centres[front, 1])])
                return axes, low, high
        return None

    def _project(self, points):
        pixels, _ = cv2.projectPoints(
            points.astype(np.float64), np.zeros(3), np.zeros(3), *self.intrinsics,
        )
        return pixels.reshape(-1, 2)


def _fit_front_line(points, columns, min_span=.20):
    """Fit a wide sideways metric line with robust support across the image."""
    if len(columns) < 14 or np.ptp(columns) < 18:
        return None
    order = np.argsort(columns)
    points, columns = points[order], columns[order]
    if len(points) > 320:
        keep = np.linspace(0, len(points) - 1, 320, dtype=int)
        points, columns = points[keep], columns[keep]
    sample = points[np.linspace(0, len(points) - 1, min(22, len(points)), dtype=int)]
    first, second = np.triu_indices(len(sample), 1)
    edges = sample[second] - sample[first]
    candidates = (np.abs(edges[:, 0]) >= 0.13) & (
        np.abs(edges[:, 1]) <= 0.67 * np.abs(edges[:, 0])
    )
    if not candidates.any():
        return None
    first = first[candidates]
    edges = edges[candidates]
    normals = edges[:, ::-1] * [-1.0, 1.0]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = np.sum(normals * sample[first], axis=1)
    distances = points @ normals.T - offsets
    support = np.abs(distances) < 0.012
    option = support[:, np.argmax(np.count_nonzero(support, axis=0))]
    if np.count_nonzero(option) < 14 or np.ptp(columns[option]) < 18:
        return None
    inliers = points[option]
    anchor = inliers.mean(axis=0)
    deviations = inliers - anchor
    _, vectors = np.linalg.eigh(deviations.T @ deviations)
    axis = vectors[:, 1]
    if axis[0] < 0:
        axis = -axis
    if np.ptp(inliers @ axis) < min_span:
        return None
    return axis, anchor
