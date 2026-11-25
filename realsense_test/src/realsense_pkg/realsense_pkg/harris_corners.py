"""Detect visible Harris corners on coloured blocks in a BGR image."""

from dataclasses import dataclass
from math import atan2, ceil, pi, radians, sqrt

import cv2
import numpy as np

from .grasp_geometry import GraspEstimate


COLOUR_RANGES = {
    'yellow': ((17, 110, 90), (35, 255, 255)),
    'blue': ((90, 50, 35), (135, 255, 255)),
    'green': ((45, 65, 45), (89, 255, 255)),
}
KERNEL = np.ones((3, 3), dtype=np.uint8)
MAX_REGION_SIDE = 88
MAX_VISIBLE_CORNERS = 7


@dataclass
class BlockDetection:
    """One candidate block, described in the original image coordinates."""

    box: tuple[int, int, int, int]
    corners: list[tuple[int, int]]
    image_yaw: float
    grasp: GraspEstimate | None = None


def detect_block_corners(
    frame, min_block_area=150.0, max_box_fraction=0.10, search_width=320
):
    """Return visible corners for callers that need only the pixel coordinates."""
    detections = detect_blocks(frame, min_block_area, max_box_fraction, search_width)
    return {colour: block.corners for colour, block in detections.items()}


def detect_blocks(
    frame, min_block_area=150.0, max_box_fraction=0.06, search_width=320,
    workspace=(0.0, 0.0, 1.0, 1.0), depth=None, fit_grasp=None, previous_boxes=None,
    block_side=0.0, focal_lengths=None, platform_outline=None,
):
    """Find blocks throughout the image and estimate a grasp when depth supports it."""
    height, width = frame.shape[:2]
    search = frame
    if width > search_width:
        search_height = max(1, round(height * search_width / width))
        search = cv2.resize(
            frame, (search_width, search_height), interpolation=cv2.INTER_LINEAR
        )
    search_height, search_width = search.shape[:2]
    scale_x, scale_y = width / search_width, height / search_height
    scale_area = scale_x * scale_y
    min_area = min_block_area / scale_area
    max_box_area = max_box_fraction * width * height / scale_area
    search_hsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
    detections = {}

    max_metric_span = 2.2 * block_side if block_side else 0.0
    if not max_metric_span and platform_outline is not None:
        max_metric_span = 0.23
    check_metric = bool(depth is not None and max_metric_span and focal_lengths is not None)
    for colour, bounds in COLOUR_RANGES.items():
        candidates = []
        prior = (previous_boxes or {}).get(colour)
        prior_search = (
            tuple(v / scale for v, scale in zip(prior, (scale_x, scale_y) * 2))
            if prior is not None else None
        )
        for score, box, outline in _candidate_boxes(
            search_hsv, bounds, min_area, max_box_area, workspace, prior_search,
            check_metric,
        ):
            x, y, w, h = box
            left, top = round(x * scale_x), round(y * scale_y)
            right = min(width, ceil((x + w) * scale_x))
            bottom = min(height, ceil((y + h) * scale_y))
            full_box = (left, top, right - left, bottom - top)
            metres = depth.distance(full_box) if depth is not None else None
            if (metres is None and box[2] * box[3] > max_box_area
                    and (prior_search is None or _box_overlap(box, prior_search) < 0.40)):
                continue
            if platform_outline is not None:
                centre = (left + 0.5 * full_box[2], top + 0.5 * full_box[3])
                if cv2.pointPolygonTest(platform_outline, centre, False) >= 0:
                    score += 0.36
            if metres is not None and check_metric:
                fx, fy = focal_lengths
                span = max(full_box[2] / fx, full_box[3] / fy) * metres
                if span > max_metric_span:
                    continue
                # This is a loose size check. Clipped and oblique faces may look smaller.
                if 0.55 * block_side <= span <= 1.8 * block_side:
                    score += 0.28
            candidates.append((score, metres, full_box, outline))

        nearest = min((item[1] for item in candidates if item[1] is not None), default=None)
        if nearest is not None:
            # A missing sample is neutral. A farther candidate cannot win merely
            # because its depth came through while the foreground depth dropped out.
            candidates = [
                (score - min(0.65, 0.8 * max(0.0, metres - nearest - 0.04))
                 if metres is not None else score, metres, box, outline)
                for score, metres, box, outline in candidates
            ]
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, _, box, outline in candidates:
            x, y, w, h = box
            padding_x, padding_y = ceil(4 * scale_x), ceil(4 * scale_y)
            left, top = max(0, x - padding_x), max(0, y - padding_y)
            right, bottom = min(width, x + w + padding_x), min(height, y + h + padding_y)
            centre = (x + w / 2 - left, y + h / 2 - top)
            points = _visible_corners(
                frame[top:bottom, left:right], bounds, centre, min(w, h), min_block_area
            )
            if points:
                corners = [(left + px, top + py) for px, py in points]
                grasp = fit_grasp(frame, box, bounds) if fit_grasp is not None else None
                image_yaw = _outline_yaw(outline, scale_x, scale_y)
                detections[colour] = BlockDetection(box, corners, image_yaw, grasp)
                break

    return detections


def _colour_contours(hsv, bounds):
    mask = cv2.inRange(hsv, *bounds)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _candidate_boxes(hsv, bounds, min_area, max_box_area, workspace, prior, check_metric_size):
    height, width = hsv.shape[:2]
    for contour in _colour_contours(hsv, bounds):
        x, y, w, h = cv2.boundingRect(contour)
        box_area = w * h
        if box_area < min_area:
            continue
        overlap = _box_overlap((x, y, w, h), prior) if prior is not None else 0.0
        # Let a tracked cube grow as it moves towards the camera.
        area_limit = max_box_area
        if overlap >= 0.40:
            area_limit = max(area_limit, min(0.35 * width * height, 2.0 * prior[2] * prior[3]))
        if box_area > area_limit and (not check_metric_size or box_area > 0.28 * width * height):
            continue
        area = cv2.contourArea(contour)
        if area < min_area or area < 0.38 * box_area:
            continue
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        (_, _), (side_a, side_b), angle = cv2.minAreaRect(contour)
        short, long = min(side_a, side_b), max(side_a, side_b)
        min_ratio = 0.74 if box_area > 0.03 * width * height and overlap < 0.40 else 0.52
        if short < 4 or short < min_ratio * long or area < 0.80 * hull_area:
            continue
        fill = area / (short * long)
        if fill < 0.58:
            continue
        centre_x, centre_y = (x + w / 2) / width, (y + h / 2) / height
        preferred = workspace[0] <= centre_x <= workspace[2] and (
            workspace[1] <= centre_y <= workspace[3]
        )
        size_score = 0.30 * min(1.0, short / 10)
        score = (0.55 * fill + 0.30 * short / long + size_score
                 + 0.20 * centre_y - 0.20 * sqrt(box_area / area_limit)
                 + 0.12 * preferred + 0.65 * overlap)
        vertices = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
        yield score, (x, y, w, h), (vertices.reshape(-1, 2), radians(angle))


def _outline_yaw(outline, scale_x, scale_y):
    vertices, fallback = outline
    edges = (np.roll(vertices, -1, axis=0) - vertices) * (scale_x, scale_y)
    lengths = np.linalg.norm(edges, axis=1)
    long = lengths >= 0.45 * lengths.max()
    angles = np.arctan2(edges[long, 1], edges[long, 0])
    weights = lengths[long] ** 2
    # Choose the strongest set of parallel or perpendicular outline edges.
    agreement = np.abs((angles[:, None] - angles + pi / 4) % (pi / 2) - pi / 4)
    supported = agreement < radians(14)
    group = supported[int(np.argmax(supported @ weights))]
    if np.count_nonzero(group) < 2:
        return fallback
    heading = 4 * angles[group]
    return atan2(weights[group] @ np.sin(heading), weights[group] @ np.cos(heading)) / 4


def _box_overlap(box, prior):
    x, y, w, h = box
    px, py, pw, ph = prior
    overlap_w = max(0, min(x + w, px + pw) - max(x, px))
    overlap_h = max(0, min(y + h, py + ph) - max(y, py))
    shared = overlap_w * overlap_h
    return shared / (w * h + pw * ph - shared)


def _visible_corners(region, bounds, centre, size, min_area):
    height, width = region.shape[:2]
    if max(height, width) > MAX_REGION_SIDE:
        scale = MAX_REGION_SIDE / max(height, width)
        region = cv2.resize(
            region, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    scale_x, scale_y = width / region.shape[1], height / region.shape[0]
    centre = (centre[0] / scale_x, centre[1] / scale_y)
    min_area /= scale_x * scale_y
    size /= max(scale_x, scale_y)

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    contours = _colour_contours(hsv, bounds)
    contour = max(
        (item for item in contours if cv2.contourArea(item) >= min_area),
        key=lambda item: cv2.pointPolygonTest(item, centre, True),
        default=None,
    )
    if contour is None:
        return []

    shape = region.shape[:2]
    silhouette = np.zeros(shape, np.uint8)
    cv2.drawContours(silhouette, [contour], 0, 255, cv2.FILLED)
    hull = cv2.convexHull(contour)
    vertices = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    distance = max(4, round(0.12 * size))
    window = max(4, min(10, distance))
    candidates = np.zeros_like(silhouette)
    for vertex in vertices.reshape(-1, 2):
        cv2.circle(candidates, tuple(vertex), window, 255, cv2.FILLED)
    candidates[:2] = candidates[-2:] = 0
    candidates[:, :2] = candidates[:, -2:] = 0

    # A colour silhouette also gives a corner when block and background have
    # similar brightness. OpenCV suppresses nearby peaks before returning them.
    outline = cv2.goodFeaturesToTrack(
        cv2.GaussianBlur(silhouette, (3, 3), 0), maxCorners=MAX_VISIBLE_CORNERS,
        qualityLevel=0.009, minDistance=distance, mask=candidates,
        blockSize=5, useHarrisDetector=True, k=0.04,
    )
    points = [] if outline is None else [
        (int(px), int(py)) for px, py in outline.reshape(-1, 2)
    ]
    if len(points) < MAX_VISIBLE_CORNERS:
        _add_image_corners(region, silhouette, candidates, points, distance)
    return [
        (round((x + 0.5) * scale_x - 0.5), round((y + 0.5) * scale_y - 0.5))
        for x, y in points
    ]


def _add_image_corners(region, silhouette, near_vertices, points, distance):
    # Intensity can reveal a face junction or a weak silhouette vertex.
    grey = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    response = cv2.cornerHarris(grey, blockSize=7, ksize=3, k=0.04)
    reference = cv2.dilate(silhouette, KERNEL, iterations=2)
    _, strongest, _, _ = cv2.minMaxLoc(response, mask=reference)
    threshold = max(1e-7, strongest * 0.012)

    interior = cv2.erode(silhouette, KERNEL, iterations=3)
    near_outline = cv2.bitwise_and(near_vertices, reference)
    eligible = cv2.bitwise_or(interior, near_outline)
    peaks = cv2.compare(response, cv2.dilate(response, KERNEL), cv2.CMP_EQ)
    candidates = cv2.bitwise_and(eligible, peaks)
    candidates[:2] = candidates[-2:] = 0
    candidates[:, :2] = candidates[:, -2:] = 0
    for point in points:
        cv2.circle(candidates, point, distance, 0, cv2.FILLED)

    while len(points) < MAX_VISIBLE_CORNERS:
        _, score, _, point = cv2.minMaxLoc(response, mask=candidates)
        if score < threshold:
            break
        points.append(point)
        cv2.circle(candidates, point, distance, 0, cv2.FILLED)
