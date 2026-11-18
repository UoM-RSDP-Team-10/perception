"""Find one Harris corner per coloured block in a BGR image."""

import cv2
import numpy as np


COLOUR_RANGES = {
    'yellow': ((17, 110, 90), (35, 255, 255)),
    'blue': ((90, 50, 35), (135, 255, 255)),
    'green': ((45, 65, 45), (89, 255, 255)),
}
MASK_KERNEL = np.ones((5, 5), dtype=np.uint8)
PEAK_KERNEL = np.ones((3, 3), dtype=np.uint8)


def detect_block_corners(frame, min_block_area=150.0, max_box_fraction=0.10):
    """Return image-pixel (x, y) positions keyed by detected block colour."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    frame_height, frame_width = grey.shape
    max_box_area = max_box_fraction * frame_width * frame_height
    corners = {}

    for colour, (lower, upper) in COLOUR_RANGES.items():
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MASK_KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MASK_KERNEL)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < min_block_area:
                break
            x, y, width, height = cv2.boundingRect(contour)
            box_area = width * height
            if box_area > max_box_area or area < 0.45 * box_area:
                continue
            if not 0.45 <= width / height <= 2.2:
                continue
            if (x == 0 or y == 0 or x + width == frame_width
                    or y + height == frame_height):
                continue

            corner = _strongest_boundary_corner(grey, contour, x, y, width, height)
            if corner is not None:
                corners[colour] = corner
                break

    return corners


def _strongest_boundary_corner(grey, contour, x, y, width, height):
    padding = 5
    frame_height, frame_width = grey.shape
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(frame_width, x + width + padding)
    bottom = min(frame_height, y + height + padding)

    crop = cv2.GaussianBlur(grey[top:bottom, left:right], (3, 3), 0)
    response = cv2.cornerHarris(crop, blockSize=3, ksize=3, k=0.04)

    block = np.zeros_like(crop)
    cv2.drawContours(
        block, [contour], 0, 255, cv2.FILLED, offset=(-left, -top)
    )
    boundary = cv2.morphologyEx(block, cv2.MORPH_GRADIENT, MASK_KERNEL)

    # Restrict the search to contour bends so texture along an edge cannot win.
    tolerance = 0.02 * cv2.arcLength(contour, True)
    vertices = cv2.approxPolyDP(contour, tolerance, True).reshape(-1, 2)
    vertex_regions = np.zeros_like(crop)
    radius = max(4, min(10, round(0.08 * min(width, height))))
    for vx, vy in vertices:
        cv2.circle(vertex_regions, (vx - left, vy - top), radius, 255, cv2.FILLED)

    local_maxima = response == cv2.dilate(response, PEAK_KERNEL)
    eligible = np.uint8(
        local_maxima & (boundary != 0) & (vertex_regions != 0) & (response > 0)
    )
    _, score, _, (corner_x, corner_y) = cv2.minMaxLoc(response, mask=eligible)
    if score <= 0:
        return None
    return left + corner_x, top + corner_y
