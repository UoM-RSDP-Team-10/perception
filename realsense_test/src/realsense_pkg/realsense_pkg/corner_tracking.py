"""Stabilise block measurements across consecutive frames."""

from collections import deque
from dataclasses import dataclass
from math import dist, hypot, pi, radians
from statistics import median
from time import monotonic

from .grasp_geometry import GraspEstimate


@dataclass
class _Corner:
    x: float
    y: float
    hits: int = 1
    missed: int = 0
    observations: int = 1
    confirmed: bool = False


class BlockTrack:
    """Match corners in block-relative coordinates and stabilise square yaw."""

    def __init__(self, stabilise=False):
        """Start without any confirmed measurements."""
        self.stabilise = stabilise
        self.smooth_box = None
        self.corners = []
        self.image_yaw = None
        self.reset_grasp()
        self.last_box = None
        self.pending_box = None
        self.last_seen = None

    def reset_grasp(self):
        """Discard physical pose history when the reference or target changes."""
        self.grasp = None
        self.grasp_hits = 0
        self.last_grasp_seen = None
        self.grasp_history = deque(maxlen=5)
        self.pending_grasps = deque(maxlen=3)

    def prior_box(self, now=None):
        """Return a recent box for candidate ranking after a brief dropout."""
        now = monotonic() if now is None else now
        if self.last_seen is None or now - self.last_seen > 0.15:
            return None
        return self.last_box

    def accepts(self, box, now):
        """Require a second frame before switching to a different same-colour object."""
        prior = self.prior_box(now)
        if box is None or prior is None or _same_target(prior, box):
            self.pending_box = None
            return box is not None
        pending = self.pending_box
        self.pending_box = box
        return pending is not None and _same_target(pending, box)

    def update(self, block):
        """Return current confirmed corners and yaw for a visible block."""
        now = monotonic()
        prior = self.prior_box(now)
        if prior is None or not _same_target(prior, block.box):
            self.corners.clear()
            self.smooth_box = None
            self.image_yaw = None
            self.reset_grasp()
        self.last_seen = now
        self.last_box = block.box
        self.pending_box = None
        x, y, width, height = self._filtered_box(block.box)
        centre_x, centre_y = x + width / 2, y + height / 2
        size = min(width, height)
        observations = [
            ((px - centre_x) / width, (py - centre_y) / height) for px, py in block.corners
        ]
        limit = max(3.0, 0.12 * size)
        points = self._update_corners(observations, centre_x, centre_y, width, height, limit)
        self.image_yaw = _smooth_yaw(self.image_yaw, block.image_yaw)

        current = block.grasp
        expiry = 0.16 if self.stabilise else 0.12
        if self.last_grasp_seen is not None and now - self.last_grasp_seen > expiry:
            self.reset_grasp()
        if self.stabilise:
            grasp = self._stable_grasp(current, now)
        else:
            if current is not None:
                previous = self.grasp.yaw if self.grasp is not None else None
                self.grasp = GraspEstimate(current.centre, _smooth_yaw(previous, current.yaw))
                self.grasp_hits += 1
                self.last_grasp_seen = now
            grasp = self.grasp if current is not None and self.grasp_hits >= 3 else None
        return points, self.image_yaw, grasp if len(points) >= 3 else None

    def _stable_grasp(self, current, now):
        if current is None:
            self.pending_grasps.clear()
            return None

        if self.grasp is not None and not _agrees(self.grasp, current):
            # Do not let one frame from a different apparent face change the
            # pose. Promote repeated consistent changes so true motion follows.
            if self.pending_grasps and not _agrees(self.pending_grasps[-1], current):
                self.pending_grasps.clear()
            self.pending_grasps.append(current)
            if len(self.pending_grasps) < 3:
                return None
            self.grasp_history.clear()
            self.grasp_history.extend(self.pending_grasps)
        else:
            self.grasp_history.append(current)
        self.pending_grasps.clear()
        if self.grasp is None:
            support = max(
                ([sample for sample in self.grasp_history if _agrees(sample, anchor)]
                 for anchor in self.grasp_history),
                key=len,
            )
            if len(support) < 4:
                self.last_grasp_seen = now
                return None
            anchor = support[0].yaw
        else:
            support = self.grasp_history
            anchor = self.grasp.yaw

        target_yaw = anchor + median(_yaw_delta(sample.yaw, anchor) for sample in support)
        target_centre = tuple(median(axis) for axis in zip(*(sample.centre for sample in support)))
        if self.grasp is not None:
            delta = _yaw_delta(target_yaw, self.grasp.yaw)
            jump = not _agrees(self.grasp, current)
            alpha = 0.72 if jump else 0.28
            if abs(delta) < radians(0.45):
                delta = 0.0
            target_yaw = self.grasp.yaw + alpha * delta
            target_centre = tuple(
                old + alpha * (new - old) for old, new in zip(self.grasp.centre, target_centre)
            )
        else:
            target_yaw = _yaw_delta(target_yaw, 0.0)
        self.grasp = GraspEstimate(target_centre, target_yaw)
        self.last_grasp_seen = now
        return self.grasp

    def preview_grasp(self, now):
        """Return a recent pose for labelled preview continuity only."""
        if (self.grasp is not None and self.last_grasp_seen is not None
                and now - self.last_grasp_seen <= 0.11):
            return self.grasp
        return None

    def _filtered_box(self, box):
        if not self.stabilise:
            return box
        if self.smooth_box is None:
            self.smooth_box = box
        else:
            x, y, w, h = box
            px, py, pw, ph = self.smooth_box
            movement = hypot(x + w / 2 - px - pw / 2, y + h / 2 - py - ph / 2)
            alpha = 0.82 if movement > 3.0 else 0.24
            self.smooth_box = tuple(
                previous + alpha * (current - previous) if abs(current - previous) > 0.85
                else previous for previous, current in zip(self.smooth_box, box)
            )
        return self.smooth_box

    def _update_corners(self, observations, centre_x, centre_y, width, height, limit):
        # Associate the shortest pairs first so a weak corner cannot claim a
        # sample closer to another established vertex.
        if self.stabilise:
            limit *= 1.25
        pairs = sorted(
            (hypot((px - corner.x) * width, (py - corner.y) * height), i, j)
            for i, corner in enumerate(self.corners)
            for j, (px, py) in enumerate(observations)
        )
        matches, used = {}, set()
        for distance, i, j in pairs:
            if distance > limit:
                break
            if i not in matches and j not in used:
                matches[i] = j
                used.add(j)
        confirmed = sum(corner.confirmed for corner in self.corners)
        for i, corner in enumerate(self.corners):
            corner.observations = ((corner.observations << 1) | (i in matches)) & 0xFF
            if i in matches:
                px, py = observations[matches[i]]
                delta = hypot((px - corner.x) * width, (py - corner.y) * height)
                if not self.stabilise or delta > 0.85:
                    alpha = 0.55 if self.stabilise and delta > 3.5 else 0.32
                    corner.x += alpha * (px - corner.x)
                    corner.y += alpha * (py - corner.y)
                corner.hits += 1
                corner.missed = 0
                if self.stabilise:
                    needed = 4 if confirmed < 3 else 6
                    if not corner.confirmed and corner.observations.bit_count() >= needed:
                        corner.confirmed = True
                        confirmed += 1
                else:
                    corner.confirmed = corner.hits >= 2
            else:
                corner.missed += 1

        confirmed_hold = 6 if self.stabilise else 2
        self.corners = [
            corner for corner in self.corners
            if corner.missed <= (confirmed_hold if corner.confirmed else int(self.stabilise))
        ]
        self.corners.extend(
            _Corner(px, py) for i, (px, py) in enumerate(observations) if i not in used
        )
        points = []
        separation = max(2.0, 0.075 * min(width, height))
        for corner in self.corners:
            if not corner.confirmed:
                continue
            x, y = round(centre_x + width * corner.x), round(centre_y + height * corner.y)
            if self.stabilise and any(hypot(x - px, y - py) < separation for px, py in points):
                continue
            points.append((x, y))
        return points[:7]


def _same_target(previous, current):
    px, py, pw, ph = previous
    x, y, w, h = current
    old_size, size = min(pw, ph), min(w, h)
    distance = hypot(x + w / 2 - px - pw / 2, y + h / 2 - py - ph / 2)
    return distance <= 0.65 * max(size, old_size) and 0.65 <= size / old_size <= 1.55


def _yaw_delta(current, reference):
    return (current - reference + pi / 4) % (pi / 2) - pi / 4


def _agrees(previous, current):
    return (abs(_yaw_delta(current.yaw, previous.yaw)) <= radians(12)
            and dist(previous.centre, current.centre) <= 0.022)


def _smooth_yaw(previous, current):
    if previous is None:
        return _yaw_delta(current, 0.0)
    return previous + 0.35 * _yaw_delta(current, previous)
