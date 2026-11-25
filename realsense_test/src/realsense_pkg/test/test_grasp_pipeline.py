"""Regression checks for target selection, corner stability and planar grasp yaw."""

from functools import partial
from math import cos, pi, radians, sin

import cv2
import numpy as np
import pytest

from realsense_pkg.corner_tracking import BlockTrack
from realsense_pkg.grasp_geometry import DepthFrame, GraspEstimate, platform_pose, rotation_matrix
from realsense_pkg.harris_corners import BlockDetection, COLOUR_RANGES, detect_blocks


def test_near_blue_block_beats_a_larger_blue_display():
    """Find the block with a blue display in frame and ignore it outside the workspace."""
    image = np.full((480, 640, 3), 180, np.uint8)
    cv2.rectangle(image, (260, 50), (406, 150), (200, 70, 20), cv2.FILLED)
    cv2.rectangle(image, (160, 285), (212, 335), (200, 70, 20), cv2.FILLED)
    blocks = detect_blocks(image)
    assert len(blocks['blue'].corners) >= 3
    assert all(150 < x < 222 and 275 < y < 345 for x, y in blocks['blue'].corners)

    workspace = (0.05, 0.48, 0.95, 0.90)
    image[270:] = 180
    assert 'blue' not in detect_blocks(image, workspace=workspace)


def test_nearer_aligned_depth_takes_precedence_over_the_image_prior():
    """Select the closer of two geometrically plausible blue objects."""
    image = np.full((300, 480, 3), 180, np.uint8)
    depth = np.full(image.shape[:2], 2000, np.uint16)
    cv2.rectangle(image, (120, 70), (170, 120), (200, 70, 20), cv2.FILLED)
    cv2.rectangle(image, (260, 160), (312, 212), (200, 70, 20), cv2.FILLED)
    depth[70:121, 120:171] = 700

    block = detect_blocks(image, depth=DepthFrame(depth, '16UC1'))['blue']

    assert 118 <= block.box[0] <= 122


def test_off_platform_blocks_remain_visible_without_a_grasp_fit():
    """Recognise all three colours in the full image with an empty height fit."""
    image = np.full((300, 480, 3), 185, np.uint8)
    colours = ((0, 230, 255), (200, 70, 20), (0, 170, 15))
    for x, bgr in zip((45, 200, 355), colours):
        cv2.rectangle(image, (x, 30), (x + 40, 70), bgr, cv2.FILLED)

    blocks = detect_blocks(
        image, workspace=(0.05, 0.50, 0.95, 0.95),
        fit_grasp=lambda image, box, bounds: None,
    )

    assert blocks.keys() == COLOUR_RANGES.keys()
    assert all(len(block.corners) >= 3 and block.grasp is None for block in blocks.values())


def test_tracked_block_remains_visible_when_it_gets_close_and_touches_image_edge():
    """Retain a growing block and ignore corners made by the image border."""
    image = np.full((300, 480, 3), 185, np.uint8)
    old_boxes = {}
    for side in (60, 80, 100, 120):
        image[:] = 185
        cv2.rectangle(image, (max(0, 55 - side // 2), 145 - side // 2),
                      (55 + side // 2, 145 + side // 2), (200, 70, 20), cv2.FILLED)
        block = detect_blocks(image, previous_boxes=old_boxes)['blue']
        old_boxes['blue'] = block.box
        assert len(block.corners) >= (2 if side == 120 else 3)
        assert all(x >= 2 for x, _ in block.corners)


def test_temporal_confirmation_and_pose_expiration():
    """Suppress one-frame corners and withhold pose immediately on lost depth."""
    box = (20, 30, 70, 70)
    five = [(24, 35), (84, 35), (84, 95), (24, 95), (52, 49)]
    six = five + [(58, 77)]
    first = GraspEstimate((0.2, -0.1, 0.04), radians(44))
    second = GraspEstimate((0.2, -0.1, 0.04), radians(-45))
    tracker = BlockTrack()
    assert tracker.update(BlockDetection(box, five, first.yaw, first))[0] == []
    assert len(tracker.update(BlockDetection(box, five, first.yaw, first))[0]) == 5

    points, angle, pose = tracker.update(BlockDetection(box, six, second.yaw, second))

    assert len(points) == 5
    assert pose is not None
    assert abs(pose.yaw - first.yaw) < radians(2)
    assert abs(angle - first.yaw) < radians(2)

    # Confirm the sixth corner, retain it across one brief miss, then drop it.
    assert len(tracker.update(BlockDetection(box, six, second.yaw, second))[0]) == 6
    assert tracker.update(BlockDetection(box, five, second.yaw))[2] is None
    assert len(tracker.update(BlockDetection(box, five, second.yaw))[0]) == 6
    assert len(tracker.update(BlockDetection(box, five, second.yaw))[0]) == 5


def test_track_resets_on_switch_to_a_different_position():
    """Keep points attached to a moving block and reset on a large jump."""
    tracker = BlockTrack()
    for shift in (0, 3, 6):
        box = (20 + shift, 30, 50, 50)
        expected = [(23 + shift, 34), (65 + shift, 34), (65 + shift, 74)]
        points, _, _ = tracker.update(BlockDetection(box, expected, 0.0))
    assert points == expected
    points, _, pose = tracker.update(BlockDetection(
        (200, 200, 50, 50), [(201, 201), (245, 202), (244, 246)], 0.0
    ))
    assert points == []
    assert pose is None


@pytest.mark.parametrize(('tilt', 'camera_roll', 'yaw', 'encoding'), [
    (0, 0, 26, '16UC1'), (24, 38, 26, '32FC1'), (37, -32, 26, '16UC1'),
    (24, 42, 43, '32FC1'), (37, 17, -31, '16UC1'),
])
def test_recovers_platform_yaw_with_perspective(tilt, camera_roll, yaw, encoding):
    """Recover a known physical square pose from a perspective depth image."""
    shape = (480, 640)
    fy = fx = 575.0
    cx, cy = 320.0, 240.0
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    pitch = pi + radians(tilt)
    rotation = rotation_matrix((sin(pitch / 2), 0.0, 0.0, cos(pitch / 2)))
    roll = radians(camera_roll) / 2
    rotation = rotation @ rotation_matrix((0.0, 0.0, sin(roll), cos(roll)))
    translation = np.array([0.0, -0.65 * np.tan(radians(tilt)), 0.65])
    ys, xs = np.indices(shape, dtype=np.float64)
    rays = np.stack(((xs - cx) / fx, (ys - cy) / fy, np.ones(shape)), axis=-1)
    world_rays = rays @ rotation.T
    top_height = 0.045
    top_depth = (top_height - translation[2]) / world_rays[..., 2]
    floor_depth = -translation[2] / world_rays[..., 2]
    xy = world_rays[..., :2] * top_depth[..., None] + translation[:2]
    centre = np.array([0.015, -0.020])
    angle = radians(yaw)
    turn = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
    side = 0.045
    top = (np.abs((xy - centre) @ turn) <= side / 2).all(axis=-1)
    image = np.full((*shape, 3), 180, np.uint8)
    image[top] = (200, 70, 20)
    true_depth = np.where(top, top_depth, floor_depth)
    if encoding == '16UC1':
        depth_image = np.rint(true_depth * 1000).astype(np.uint16)
    else:
        depth_image = true_depth.astype(np.float32)
    depth = DepthFrame(depth_image, encoding)
    fit = partial(
        depth.top_face, calibration=(matrix, None, rotation, translation), top_z=top_height,
        side=side, tolerance=0.005,
    )

    block = detect_blocks(image, depth=depth, fit_grasp=fit)['blue']

    assert block.grasp is not None
    assert np.allclose(block.grasp.centre, (*centre, top_height), atol=0.002)
    delta = (block.grasp.yaw - angle + pi / 4) % (pi / 2) - pi / 4
    assert abs(delta) < radians(3)
    assert depth.top_face(
        image, block.box, COLOUR_RANGES['blue'], (matrix, None, rotation, translation),
        top_height + 0.02, side, 0.005,
    ) is None


def test_blue_track_survives_depth_dropout_beside_background_display():
    """Keep the foreground even when only the farther background has depth."""
    image = np.full((480, 640, 3), 180, np.uint8)
    blue = (190, 70, 20)
    cv2.rectangle(image, (100, 230), (158, 282), blue, cv2.FILLED)
    cv2.rectangle(image, (420, 55), (483, 118), blue, cv2.FILLED)
    depth = np.full(image.shape[:2], 1800, np.uint16)
    depth[230:283, 100:159] = 0

    block = detect_blocks(
        image, depth=DepthFrame(depth, '16UC1'),
        previous_boxes={'blue': (100, 230, 59, 53)},
    )['blue']

    assert block.box[0] == pytest.approx(100, abs=2)
    assert len(block.corners) >= 3
    sized_block = detect_blocks(
        image, depth=DepthFrame(depth, '16UC1'), block_side=0.045, focal_lengths=(570, 570),
    )['blue']
    assert sized_block.box[0] == pytest.approx(100, abs=2)


def test_metric_size_admits_close_cube_and_filters_distant_blue_screen():
    """Allow a newly visible close-up cube while excluding equally large blue pixels."""
    image = np.full((480, 640, 3), 180, np.uint8)
    depth = np.full(image.shape[:2], 1400, np.uint16)
    blue = (190, 70, 20)
    cv2.rectangle(image, (140, 40), (292, 192), blue, cv2.FILLED)
    cv2.rectangle(image, (465, 50), (616, 200), blue, cv2.FILLED)
    depth[40:193, 140:293] = 205
    parameters = dict(
        depth=DepthFrame(depth, '16UC1'), block_side=0.055, focal_lengths=(570, 570),
    )
    assert detect_blocks(image, **parameters)['blue'].box[0] == pytest.approx(140, abs=2)
    image[40:193, 140:293] = 180
    assert 'blue' not in detect_blocks(image, **parameters)


def test_track_requires_confirmation_to_switch_objects():
    """Reject a flash of a same-colour background while retaining the target box."""
    block = BlockDetection((20, 30, 50, 50), [(23, 34), (65, 34), (65, 74)], 0.0)
    track = BlockTrack()
    track.update(block)
    now = track.last_seen + 0.05
    other = (230, 205, 60, 60)
    assert not track.accepts(other, now)
    assert track.prior_box(now) == block.box
    assert track.accepts(block.box, now)
    assert not track.accepts(other, now)
    assert track.accepts(other, now + 0.03)


@pytest.mark.parametrize('pitch', [pi, pi + radians(28)])
def test_recovers_platform_transform_from_four_rectangle_clicks(pitch):
    """Use the optical frame and recover the same platform axes from two camera views."""
    matrix = np.array([[615., 0., 320.], [0., 605., 240.], [0., 0., 1.]])
    points = np.asarray([(0., 0., 0.), (.297, 0., 0.), (.297, .210, 0.), (0., .210, 0.)])
    vector = np.array([pitch, 0., 0.])
    offset = np.array([-.12, .12, .60])
    pixels, _ = cv2.projectPoints(points, vector, offset, matrix, None)
    translation, quaternion, error = platform_pose(pixels, .297, .210, matrix, None)

    assert np.allclose(translation, offset, atol=1e-5)
    assert np.allclose(rotation_matrix(quaternion), cv2.Rodrigues(vector)[0], atol=1e-5)
    assert error < 1e-4
    with pytest.raises(ValueError):
        platform_pose(pixels[[0, 3, 2, 1]], .297, .210, matrix, None)


def test_auto_platform_corners_reject_flicker_follow_motion_and_expire(monkeypatch):
    """Keep stable marks through jitter without committing transient features."""
    import realsense_pkg.corner_tracking as tracking

    now = 1.0
    monkeypatch.setattr(tracking, 'monotonic', lambda: now)
    track = BlockTrack(stabilise=True)
    points = [(23, 34), (66, 34), (66, 73), (23, 73)]
    for i in range(30):
        now += 1 / 30
        jitter = (-1, 0, 1)[i % 3]
        box = (20 + jitter, 30, 50 - jitter, 50)
        observations = [(x + jitter, y) for x, y in points]
        if i >= 8 and i % 4 != 0:
            observations.pop()
        if i % 2 == 0:
            observations.append((46, 55))
        output, _, _ = track.update(BlockDetection(box, observations, 0.0))
        if i >= 8:
            assert len(output) == 4
            assert all(abs(x - xx) <= 1 and abs(y - yy) <= 1
                       for (x, y), (xx, yy) in zip(output, points))
    moved = [(x + 17, y) for x, y in points]
    now += 1 / 30
    output, _, _ = track.update(BlockDetection((37, 30, 50, 50), moved, 0.0))
    assert all(abs(x - xx) <= 3 for (x, _), (xx, _) in zip(output, moved))
    for _ in range(7):
        now += 1 / 30
        output, _, _ = track.update(BlockDetection((37, 30, 50, 50), moved[:3], 0.0))
    assert len(output) == 3


def test_automatic_pose_confirms_start_and_stays_continuous_across_square_boundary(monkeypatch):
    """Fuse angles on the square's period and reject an isolated wrong face."""
    import realsense_pkg.corner_tracking as tracking

    now = 20.0
    monkeypatch.setattr(tracking, 'monotonic', lambda: now)
    track = BlockTrack(stabilise=True)
    corners = [(22, 32), (65, 32), (65, 75), (22, 75)]
    box = (20, 30, 50, 50)
    accepted = []
    for angle, x in [(44, .20), (-45, .202), (-44, .20), (44, .201), (-45, .198)]:
        estimate = GraspEstimate((x, .24, .046), radians(angle))
        _, _, pose = track.update(BlockDetection(box, corners, radians(angle), estimate))
        accepted.append(pose)
        now += 1 / 30
    assert accepted[:3] == [None, None, None]
    assert all(abs(abs(p.yaw) - radians(45)) < radians(3) for p in accepted[3:])
    assert abs(accepted[-1].yaw - accepted[-2].yaw) < radians(2)
    assert abs(accepted[-1].centre[0] - .20) < .003

    reject = GraspEstimate((.27, .24, .046), radians(8))
    _, _, pose = track.update(BlockDetection(box, corners, reject.yaw, reject))
    assert pose is None
    assert track.preview_grasp(now) is accepted[-1]
    now += 1 / 30
    valid = GraspEstimate((.199, .24, .046), radians(-44))
    _, _, pose = track.update(BlockDetection(box, corners, valid.yaw, valid))
    assert pose is not None
    assert abs(pose.yaw - accepted[-1].yaw) < radians(2)
    assert abs(pose.centre[0] - .20) < .004

    moved = GraspEstimate((.199, .24, .046), radians(14))
    for i in range(10):
        now += 1 / 30
        _, _, pose = track.update(BlockDetection(box, corners, moved.yaw, moved))
        if i < 2:
            assert pose is None
    assert pose is not None
    assert abs(tracking._yaw_delta(pose.yaw, moved.yaw)) < radians(3)
