"""Detect visible Harris corners on coloured blocks in a BGR image."""

from math import ceil

import cv2
import numpy as np


COLOUR_RANGES = {
    'yellow': ((17, 110, 90), (35, 255, 255)),
    'blue': ((90, 50, 35), (135, 255, 255)),
    'green': ((45, 65, 45), (89, 255, 255)),
}
KERNEL = np.ones((3, 3), dtype=np.uint8)
MAX_REGION_SIDE = 88
MAX_VISIBLE_CORNERS = 7


def detect_block_corners(
    frame, min_block_area=150.0, max_box_fraction=0.10, search_width=320
):
    """Return the visible corner positions for each detected colour."""
    height, width = frame.shape[:2]
    search = frame
    if width > search_width:
        search_height = max(1, round(height * search_width / width))
        search = cv2.resize(
            frame, (search_width, search_height), interpolation=cv2.INTER_AREA
        )
    search_height, search_width = search.shape[:2]
    scale_x, scale_y = width / search_width, height / search_height
    min_area = min_block_area / (scale_x * scale_y)
    max_box_area = max_box_fraction * search_width * search_height
    search_hsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
    corners = {}

    for colour, bounds in COLOUR_RANGES.items():
        for x, y, w, h in _candidate_boxes(search_hsv, bounds, min_area, max_box_area):
            left = max(0, int((x - 4) * scale_x))
            top = max(0, int((y - 4) * scale_y))
            right = min(width, ceil((x + w + 4) * scale_x))
            bottom = min(height, ceil((y + h + 4) * scale_y))
            region = frame[top:bottom, left:right]
            centre = ((x + w / 2) * scale_x - left, (y + h / 2) * scale_y - top)
            size = min(w * scale_x, h * scale_y)
            points = _visible_corners(region, bounds, centre, size, min_block_area)
            if points:
                corners[colour] = [(left + px, top + py) for px, py in points]
                break

    return corners


def _colour_contours(hsv, bounds):
    mask = cv2.inRange(hsv, *bounds)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _candidate_boxes(hsv, bounds, min_area, max_box_area):
    contours = _colour_contours(hsv, bounds)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < min_area:
            break
        x, y, width, height = cv2.boundingRect(contour)
        box_area = width * height
        if (box_area <= max_box_area and area >= 0.45 * box_area
                and 0.45 <= width / height <= 2.2):
            yield x, y, width, height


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
    for point in points:
        cv2.circle(candidates, point, distance, 0, cv2.FILLED)

    while len(points) < MAX_VISIBLE_CORNERS:
        _, score, _, point = cv2.minMaxLoc(response, mask=candidates)
        if score < threshold:
            break
        points.append(point)
        cv2.circle(candidates, point, distance, 0, cv2.FILLED)
