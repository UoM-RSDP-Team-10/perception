"""Check that Harris detection returns corners of the coloured blocks."""

import cv2
import numpy as np
from realsense_pkg.harris_corners import detect_block_corners


def test_returns_a_vertex_for_each_small_block():
    """Return one corner per colour in a scene with a larger blue platform."""
    image = np.full((300, 480, 3), 210, dtype=np.uint8)
    cv2.rectangle(image, (20, 160), (459, 290), (200, 70, 20), cv2.FILLED)
    blocks = {
        'yellow': ((60, 55), (0, 230, 255)),
        'blue': ((210, 55), (200, 70, 20)),
        'green': ((365, 55), (0, 170, 15)),
    }
    for (x, y), bgr in blocks.values():
        cv2.rectangle(image, (x, y), (x + 40, y + 40), bgr, cv2.FILLED)

    corners = detect_block_corners(image)

    assert corners.keys() == blocks.keys()
    for colour, ((x, y), _) in blocks.items():
        cx, cy = corners[colour]
        assert min(abs(cx - x), abs(cx - x - 40)) <= 3
        assert min(abs(cy - y), abs(cy - y - 40)) <= 3


def test_missing_blue_block_does_not_use_platform():
    """Leave blue absent when only the large blue platform is visible."""
    image = np.full((300, 480, 3), 210, dtype=np.uint8)
    cv2.rectangle(image, (150, 120), (330, 280), (200, 70, 20), cv2.FILLED)
    cv2.rectangle(image, (75, 50), (115, 90), (0, 230, 255), cv2.FILLED)

    assert detect_block_corners(image).keys() == {'yellow'}


def test_plain_frame_has_no_corners():
    """Return an empty result on a frame with no blocks."""
    image = np.full((300, 480, 3), 210, dtype=np.uint8)

    assert detect_block_corners(image) == {}
