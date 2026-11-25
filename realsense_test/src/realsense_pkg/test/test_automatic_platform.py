"""Regression tests for platform geometry from synthetic colour-aligned depth."""

from math import atan2, cos, pi, radians, sin

import cv2
import numpy as np
import pytest

from realsense_pkg.automatic_platform import PlatformTracker
from realsense_pkg.grasp_geometry import DepthFrame, rotation_matrix
from realsense_pkg.harris_corners import COLOUR_RANGES, detect_blocks


def scene(
    camera_x=0.0, platform_yaw=0.0, zoom=1.0, add_block=True,
    camera_z=.57, panel=False, hide_top=False,
):
    """Render a raised rectangle and a blue cube with valid top and side depths."""
    rng = np.random.default_rng(52)
    shape = (480, 640)
    fx = fy = zoom * 525.0
    cx, cy = 320.0, 240.0
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    camera = np.array([camera_x, -0.79, camera_z])
    forward = np.array([0., 0.04, 0.0]) - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward))
    y, x = np.indices(shape, dtype=np.float64)
    rays = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones(shape)), axis=-1) @ rotation

    angle = radians(platform_yaw)
    turn = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
    z_top = -camera[2] / rays[..., 2]
    top_xy = (camera[:2] + rays[..., :2] * z_top[..., None]) @ turn
    low, high = np.array([-.32, -.18]), np.array([.32, .27])
    on_table = ((top_xy >= low) & (top_xy <= high)).all(axis=-1) & (z_top > 0)
    floor = (-0.27 - camera[2]) / np.minimum(rays[..., 2], -1e-5)
    wall = (1.4 - camera[1]) / np.maximum(rays[..., 1], 1e-5)
    depth = np.where(on_table, z_top, np.minimum(floor, wall))
    frame = np.full((*shape, 3), 130, np.uint8)
    frame[on_table] = (190, 190, 190)
    if panel:
        lateral = camera[:2] @ turn
        planar_rays = rays[..., :2] @ turn
        face_z = (low[1] - lateral[1]) / np.maximum(planar_rays[..., 1], 1e-5)
        face_x = lateral[0] + face_z * planar_rays[..., 0]
        face_height = camera[2] + face_z * rays[..., 2]
        front = ((face_x > low[0]) & (face_x < high[0])
                 & (face_height < 0) & (face_height > -0.26) & (face_z < depth))
        depth[front] = face_z[front]
        frame[front] = (115, 44, 16)
    # A distant blue rectangle is always outside the detected work area.
    cv2.rectangle(frame, (520, 20), (616, 86), (180, 80, 40), cv2.FILLED)

    cube_yaw = radians(28)
    cube_centre = np.array([.11, .06])
    expected_pos = cube_centre - low
    if add_block:
        block_turn = np.array([[cos(cube_yaw), -sin(cube_yaw)],
                               [sin(cube_yaw), cos(cube_yaw)]])
        block_rotation = turn @ block_turn
        local_xy = (camera[:2] - cube_centre @ turn.T) @ block_rotation
        local_rays = rays[..., :2] @ block_rotation
        side = .046
        near_sides = (-side / 2 - local_xy) / local_rays
        far_sides = (side / 2 - local_xy) / local_rays
        z_surface = (side - camera[2]) / rays[..., 2]
        enter = np.maximum(
            np.minimum(z_surface, z_top), np.max(np.minimum(near_sides, far_sides), axis=-1),
        )
        leave = np.minimum(
            np.maximum(z_top, z_surface), np.min(np.maximum(near_sides, far_sides), axis=-1),
        )
        cube = (enter <= leave) & (enter > 0) & (enter < depth)
        depth[cube] = enter[cube]
        frame[cube] = (165, 75, 35)
        frame[cube & (enter == z_surface)] = (210, 110, 40)

    depth = np.clip(depth + rng.normal(0, 0.0017, shape), 0, 5)
    depth[rng.random(shape) < .075] = 0.0
    if hide_top:
        pale_top = np.all(frame == [190, 190, 190], axis=2)
        # Leave sparse white top returns, insufficient for the top-plane search.
        depth[pale_top & (rng.random(shape) < .78)] = 0.0
    depth = DepthFrame(np.rint(depth * 1_000).astype(np.uint16), '16UC1')
    expected_origin = (np.r_[low @ turn.T, 0.0] - camera) @ rotation.T
    expected_up = rotation[:, 2]
    expected_x = np.r_[turn[:, 0], 0.] @ rotation.T
    return frame, depth, (matrix, None), expected_origin, expected_up, expected_x, expected_pos


@pytest.mark.parametrize(('camera_x', 'platform_yaw'), [(0.0, 0.0), (-.16, 15), (.11, -15)])
def test_automatic_platform_and_cube_yaw(camera_x, platform_yaw):
    """Recover the same cube pose from different fixed camera viewpoints."""
    frame, depth, intrinsics, origin, up, x_axis, pos = scene(camera_x, platform_yaw)
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    assert tracker.update(depth, 1.0) is None
    assert tracker.update(depth, 1.1) is None
    assert tracker.update(depth, 1.4) is None
    platform = tracker.update(depth, 1.8)
    assert platform is not None, tracker.status
    assert np.linalg.norm(platform.origin - origin) < .026
    assert np.linalg.norm(platform.rotation[2] - up) < .035
    assert atan2(np.linalg.norm(np.cross(platform.rotation[0], x_axis)),
                 platform.rotation[0] @ x_axis) < radians(4)
    assert np.allclose(rotation_matrix(tracker.quaternion), platform.rotation.T, atol=1e-5)
    assert tracker.update(depth, 2.2) is platform
    matrix = intrinsics[0]
    blocks = detect_blocks(
        frame, depth=depth, focal_lengths=(matrix[0, 0], matrix[1, 1]),
        platform_outline=platform.pixels.astype(np.float32),
    )
    block = blocks['blue']
    assert len(block.corners) >= 3
    calibration = (*intrinsics, platform.rotation, -platform.rotation @ platform.origin)
    grasp, status = depth.automatic_top_face(
        frame, block.box, COLOUR_RANGES['blue'], calibration, platform.extent, 0.0, 0.0, .006,
    )
    assert grasp is not None, (status, block.box)
    assert np.allclose(grasp.centre, (*pos, .046), atol=.018)
    assert abs((grasp.yaw - radians(28) + pi / 4) % (pi / 2) - pi / 4) < radians(6)


def test_no_rectangle_no_reference_and_invalid_depth_suspends_pose():
    """Require real surface edges and stop providing a frame when the surface moves."""
    frame, depth, intrinsics, *_ = scene(add_block=False)
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    wall = DepthFrame(np.full(frame.shape[:2], 820, np.uint16), '16UC1')
    assert tracker.update(wall, 1.0) is None
    assert 'front edge' in tracker.status
    for now in (1.4, 1.8, 2.2):
        platform = tracker.update(depth, now)
    assert platform is not None
    assert tracker.update(wall, 2.6) is None
    assert tracker.update(wall, 2.7) is None
    assert tracker.update(depth, 3.0) is platform


def test_uses_vertical_face_when_top_has_no_depth():
    """Use side geometry to retain yaw when the RealSense misses the cube top."""
    frame, depth, intrinsics, _, _, _, pos = scene()
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    for now in (1.0, 1.4, 1.8):
        platform = tracker.update(depth, now)
    assert platform is not None
    only_side = depth.image.copy()
    only_side[np.all(frame == [210, 110, 40], axis=2)] = 0
    depth = DepthFrame(only_side, '16UC1')
    block = detect_blocks(
        frame, depth=depth, focal_lengths=(525, 525),
        platform_outline=platform.pixels.astype(np.float32),
    )['blue']
    calibration = (*intrinsics, platform.rotation, -platform.rotation @ platform.origin)

    grasp, status = depth.automatic_top_face(
        frame, block.box, COLOUR_RANGES['blue'], calibration, platform.extent, 0., 0., .006,
    )

    assert status == 'side'
    assert np.allclose(grasp.centre, (*pos, .046), atol=.018)
    assert abs((grasp.yaw - radians(28) + pi / 4) % (pi / 2) - pi / 4) < radians(7)


@pytest.mark.parametrize('table_yaw', [0, 15])
def test_front_edge_only_still_gives_platform_yaw(table_yaw):
    """Find the actual front despite both front corners being outside the image."""
    frame, depth, (matrix, distortion), origin, _, expected_x, expected_pos = scene(
        platform_yaw=table_yaw,
    )
    frame = frame[:, 165:485]
    depth = DepthFrame(depth.image[:, 165:485], '16UC1')
    matrix[0, 2] -= 165
    intrinsics = (matrix, distortion)
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    for now in (1.0, 1.4, 1.8):
        platform = tracker.update(depth, now, frame)
    assert platform is not None, tracker.status
    assert platform.front_only
    assert tracker.status == 'Front edge locked'
    assert platform.lower[0] < 0.0 < platform.extent[0]
    assert platform.rotation[0] @ expected_x > cos(radians(4))

    block = detect_blocks(frame, depth=depth)['blue']
    calibration = (*intrinsics, platform.rotation, -platform.rotation @ platform.origin)
    estimate, status = depth.automatic_top_face(
        frame, block.box, COLOUR_RANGES['blue'], calibration,
        platform.extent, 0.0, 0.0, .006, platform.lower,
    )
    assert estimate is not None, status
    assert abs(estimate.centre[1] - expected_pos[1]) < .027
    # Compare full coordinates accounting for the midpoint origin along the front.
    optical = platform.origin + np.asarray(estimate.centre) @ platform.rotation
    expected_y = platform.rotation[1]
    expected_z = platform.rotation[2]
    expected = (origin + expected_pos[0] * expected_x + expected_pos[1] * expected_y
                + .046 * expected_z)
    assert np.linalg.norm(optical - expected) < .03
    assert abs((estimate.yaw - radians(28) + pi / 4) % (pi / 2) - pi / 4) < radians(7)


def test_colour_front_seam_without_depth_at_the_lip():
    """Recover the front from a pale-to-blue seam when depth stops before it."""
    frame, depth, (matrix, distortion), _, up, _, _ = scene(add_block=False)
    frame = frame[:, 175:465].copy()
    matrix[0, 2] -= 175
    depth = depth.image[:, 175:465].copy()
    intrinsics = (matrix, distortion)
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    for x in range(frame.shape[1]):
        rows = np.flatnonzero(np.all(frame[:, x] == [190, 190, 190], axis=1))
        assert rows.size
        lip = rows[-1]
        frame[lip + 1:, x] = (77, 35, 17)
        depth[lip - 13:, x] = 0
    depth = DepthFrame(depth, '16UC1')
    for now in (1.0, 1.4, 1.8):
        platform = tracker.update(depth, now, frame)
    assert platform is not None, tracker.status
    assert platform.front_only
    assert platform.rotation[2] @ up > .995


@pytest.mark.parametrize(('camera_z', 'platform_yaw'), [(.035, 0), (.04, -12), (.075, 12)])
def test_low_camera_uses_the_raised_panel_when_top_depth_is_sparse(camera_z, platform_yaw):
    """Recover the work surface and a block pose with the camera close to table level."""
    frame, depth, intrinsics, origin, up, expected_x, expected_pos = scene(
        camera_z=camera_z, panel=True, hide_top=True, platform_yaw=platform_yaw,
    )
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    for now in (1.0, 1.4, 1.8):
        platform = tracker.update(depth, now, frame)
    assert platform is not None, tracker.status
    assert tracker.status == 'Front face locked'
    assert platform.support_axis == 1 and platform.front_only
    assert platform.rotation[2] @ up > cos(radians(3))
    assert platform.rotation[0] @ expected_x > cos(radians(3))
    assert abs((platform.origin - origin) @ up) < .01
    assert tracker.update(depth, 2.2, frame) is platform

    blocks = detect_blocks(
        frame, depth=depth, focal_lengths=(525, 525),
        platform_outline=platform.pixels.astype(np.float32),
    )
    block = blocks['blue']
    assert len(block.corners) >= 3
    calibration = (*intrinsics, platform.rotation, -platform.rotation @ platform.origin)
    grasp, status = depth.automatic_top_face(
        frame, block.box, COLOUR_RANGES['blue'], calibration,
        platform.extent, 0.0, 0.0, .006, platform.lower,
    )
    assert grasp is not None, status
    assert abs(grasp.centre[1] - expected_pos[1]) < .02
    assert abs((grasp.yaw - radians(28) + pi / 4) % (pi / 2) - pi / 4) < radians(7)


def test_blue_background_stripe_does_not_define_a_platform():
    """Reject an apparent lip with valid but coplanar depth on both sides."""
    _, _, intrinsics, *_ = scene(add_block=False)
    frame = np.full((480, 640, 3), 170, np.uint8)
    cv2.rectangle(frame, (90, 260), (540, 415), (115, 44, 16), cv2.FILLED)
    depth = DepthFrame(np.full(frame.shape[:2], 875, np.uint16), '16UC1')
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    for now in (1.0, 1.4, 1.8, 2.2):
        assert tracker.update(depth, now, frame) is None


@pytest.mark.parametrize('angle', [0, 12])
def test_front_panel_and_side_depth_lock_without_top_or_lip_depth(angle):
    """Use the vertical silhouette and inner face with an absent depth strip."""
    frame, depth, intrinsics, origin, up, expected_x, _ = scene(
        camera_z=.04, panel=True, platform_yaw=angle, add_block=False,
    )
    panel = np.all(frame == [115, 44, 16], axis=2)
    upper_blue = np.argmax(panel, axis=0)
    row = np.arange(frame.shape[0])[:, None]
    samples = depth.image.copy()
    # No depth on the white top, anywhere near the lip, or on the first
    # ~12 RealSense search-grid rows of the blue face.
    surrounding_lip = (row >= upper_blue - 24) & (row <= upper_blue + 56)
    samples[surrounding_lip & panel.any(axis=0)] = 0
    samples[np.all(frame == [190, 190, 190], axis=2)] = 0
    depth = DepthFrame(samples, '16UC1')
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    for now in (1.0, 1.4, 1.8):
        platform = tracker.update(depth, now, frame)
    assert platform is not None, tracker.status
    assert tracker.status == 'Front face locked'
    assert platform.rotation[2] @ up > cos(radians(3))
    assert platform.rotation[0] @ expected_x > cos(radians(3))
    assert abs((platform.origin - origin) @ up) < .012
    assert tracker.update(depth, 2.2, frame) is platform


def test_front_lock_confirmation_survives_one_missing_depth_frame():
    """Require three geometry observations without restarting after one dropout."""
    frame, depth, intrinsics, *_ = scene(camera_z=.04, panel=True, hide_top=True)
    tracker = PlatformTracker(intrinsics, frame.shape[:2], (.08, .30, .92, .93))
    missing = DepthFrame(np.zeros_like(depth.image), '16UC1')
    assert tracker.update(depth, 1.0, frame) is None
    assert tracker.hits == 1
    assert tracker.update(missing, 1.4, frame) is None
    assert tracker.update(depth, 1.8, frame) is None
    assert tracker.hits == 2
    assert tracker.update(depth, 2.2, frame) is not None
