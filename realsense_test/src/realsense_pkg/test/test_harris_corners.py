"""Check that Harris detection returns corners of the coloured blocks."""

import cv2
import numpy as np
from realsense_pkg.harris_corners import detect_block_corners


def test_returns_each_small_block_vertex_at_1080p():
    """Return four distinct vertices per block when searching a smaller image."""
    image = np.full((300, 480, 3), 210, dtype=np.uint8)
    cv2.rectangle(image, (20, 160), (459, 290), (200, 70, 20), cv2.FILLED)
    blocks = {
        'yellow': ((60, 55), (0, 230, 255)),
        'blue': ((210, 55), (200, 70, 20)),
        'green': ((365, 55), (0, 170, 15)),
    }
    for (x, y), bgr in blocks.values():
        cv2.rectangle(image, (x, y), (x + 40, y + 40), bgr, cv2.FILLED)

    image = cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    corners = detect_block_corners(image)

    assert corners.keys() == blocks.keys()
    for colour, ((x, y), _) in blocks.items():
        expected = [
            (4 * px, round(3.6 * py))
            for px in (x, x + 40)
            for py in (y, y + 40)
        ]
        assert len(corners[colour]) == 4
        for px, py in expected:
            assert any(abs(cx - px) <= 6 and abs(cy - py) <= 6
                       for cx, cy in corners[colour])


def test_visible_face_junction_and_six_outline_vertices():
    """Detect all seven visible vertices of a cuboid with three exposed faces."""
    image = np.full((320, 480, 3), 210, dtype=np.uint8)
    vertices = np.array(
        [(80, 35), (130, 60), (130, 116), (80, 143), (30, 116), (30, 60), (80, 86)],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(image, vertices[[0, 1, 6, 5]], (15, 235, 15))
    cv2.fillConvexPoly(image, vertices[[5, 6, 3, 4]], (15, 110, 15))
    cv2.fillConvexPoly(image, vertices[[6, 1, 2, 3]], (15, 170, 15))

    corners = detect_block_corners(image)['green']

    assert len(corners) == 7
    for x, y in vertices:
        assert any(abs(cx - x) <= 3 and abs(cy - y) <= 3 for cx, cy in corners)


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
