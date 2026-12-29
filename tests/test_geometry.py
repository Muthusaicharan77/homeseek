from __future__ import annotations

import math

import numpy as np
import pytest

from homeseek.episode import Pose2D
from homeseek.geometry import (
    Intrinsics,
    backproject,
    cam_to_world,
    camera_pose_matrix,
    pose2d_to_matrix,
    world_to_robot_xy,
)


def test_center_pixel_goes_straight_ahead():
    K = Intrinsics.from_hfov(90, 5, 5)
    d = np.full((5, 5), 2.0, np.float32)
    pts, idx = backproject(d, K, max_range=5.0)
    c = pts[(idx[:, 0] == 2) & (idx[:, 1] == 2)][0]
    np.testing.assert_allclose(c, [0, 0, 2], atol=1e-6)


def test_invalid_depths_dropped():  # Review Focus 1
    d = np.array([[0, np.nan], [np.inf, 9.0]], np.float32)
    pts, _ = backproject(d, Intrinsics.from_hfov(90, 2, 2), max_range=5.0)
    assert pts.shape == (0, 3)


def test_hfov_90_edge_ray_is_45_degrees():
    K = Intrinsics.from_hfov(90, 101, 101)
    d = np.zeros((101, 101), np.float32)
    d[50, 100] = 1.0
    pts, idx = backproject(d, K, max_range=5.0)
    np.testing.assert_array_equal(idx, [[50, 100]])
    assert pts[0, 0] == pytest.approx(1.0, abs=0.02)
    assert pts[0, 1] == pytest.approx(0.0, abs=1e-6)


def test_world_robot_roundtrip():
    r = Pose2D(1.0, 2.0, np.pi / 2)
    np.testing.assert_allclose(world_to_robot_xy(np.array([1.0, 3.0]), r), [1.0, 0.0], atol=1e-9)


def test_stride_keeps_full_image_pixel_indices_and_max_range_is_inclusive():
    K = Intrinsics.from_hfov(90, 4, 3)
    d = np.full((3, 4), 5.0, np.float32)
    d[0, 0] = -1.0
    pts, idx = backproject(d, K, max_range=5.0, stride=2)
    np.testing.assert_array_equal(idx, [[0, 2], [2, 0], [2, 2]])
    assert pts.dtype == np.float32
    # fx = fy = 2, principal point (1.5, 1.0): row 2, col 0 is left of and below the centre
    np.testing.assert_allclose(pts[1], [-3.75, 2.5, 5.0], atol=1e-6)


def test_cam_to_world_applies_rotation_then_translation():
    T = pose2d_to_matrix(Pose2D(1.0, 2.0, np.pi / 2), z=0.5)
    world = cam_to_world(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 3.0]]), T)
    np.testing.assert_allclose(world, [[1.0, 3.0, 0.5], [0.0, 2.0, 3.5]], atol=1e-9)


def test_world_to_robot_batch_puts_left_on_positive_y():
    r = Pose2D(1.0, 2.0, np.pi / 2)  # facing world +y, so world -x is on the left
    points = np.array([[0.0, 2.0, 7.0], [1.0, 1.0, 7.0]])
    np.testing.assert_allclose(world_to_robot_xy(points, r), [[0.0, 1.0], [-1.0, 0.0]], atol=1e-9)


# Habitat frame (y up, forward -z, right +x) and the project world frame (REP-103: x forward,
# y left, z up).


def test_habitat_point_maps_to_world():
    from homeseek.geometry import habitat_to_world

    # Habitat forward (-z) is world +x, Habitat right (+x) is world -y, Habitat up (+y) is world +z
    np.testing.assert_allclose(habitat_to_world([0.0, 0.0, -1.0]), [1.0, 0.0, 0.0], atol=0)
    np.testing.assert_allclose(habitat_to_world([1.0, 0.0, 0.0]), [0.0, -1.0, 0.0], atol=0)
    np.testing.assert_allclose(habitat_to_world([1.0, 2.0, 3.0]), [-3.0, -1.0, 2.0])


def test_habitat_world_points_round_trip_in_batches():
    from homeseek.geometry import habitat_to_world, world_to_habitat

    pts = np.random.default_rng(0).normal(size=(5, 3))
    assert habitat_to_world(pts).shape == (5, 3)
    np.testing.assert_allclose(world_to_habitat(habitat_to_world(pts)), pts, atol=1e-12)
    np.testing.assert_allclose(habitat_to_world(world_to_habitat(pts)), pts, atol=1e-12)


def test_habitat_to_world_is_a_proper_rotation():
    from homeseek.geometry import habitat_to_world

    R = habitat_to_world(np.eye(3)).T  # column i is the image of Habitat axis i
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=0)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_point_shape_is_checked():
    from homeseek.geometry import habitat_to_world, world_to_habitat

    for fn in (habitat_to_world, world_to_habitat):
        with pytest.raises(ValueError, match="shape"):
            fn([1.0, 2.0])


def test_habitat_quaternion_heading():
    from homeseek.geometry import habitat_quat_to_yaw

    assert habitat_quat_to_yaw([1.0, 0.0, 0.0, 0.0]) == 0.0  # identity faces Habitat -z, world +x
    # a quarter turn about Habitat +y faces Habitat -x, which is world +y (left): yaw +pi/2
    c = np.sqrt(0.5)
    assert habitat_quat_to_yaw([c, 0.0, c, 0.0]) == pytest.approx(np.pi / 2)
    assert habitat_quat_to_yaw([2 * c, 0.0, 2 * c, 0.0]) == pytest.approx(np.pi / 2)  # not unit


def test_habitat_quaternion_object_with_wxyz_attributes():
    from types import SimpleNamespace

    from homeseek.geometry import habitat_quat_to_yaw

    q = SimpleNamespace(w=np.cos(0.3), x=0.0, y=np.sin(0.3), z=0.0)
    assert habitat_quat_to_yaw(q) == pytest.approx(0.6)


@pytest.mark.parametrize("yaw", [0.0, 0.5, -1.2, 3.0, -3.0])
def test_yaw_habitat_quaternion_round_trip(yaw):
    from homeseek.geometry import habitat_quat_to_yaw, yaw_to_habitat_quat

    q = yaw_to_habitat_quat(yaw)
    assert q.shape == (4,) and np.linalg.norm(q) == pytest.approx(1.0)
    assert habitat_quat_to_yaw(q) == pytest.approx(yaw)


def test_heading_agrees_with_point_mapping():
    from homeseek.geometry import habitat_to_world, yaw_to_habitat_quat

    yaw = 0.7
    w, x, y, z = yaw_to_habitat_quat(yaw)
    # rotate Habitat forward (0, 0, -1) by q with the standard rotation matrix
    forward = -np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    np.testing.assert_allclose(habitat_to_world(forward), [np.cos(yaw), np.sin(yaw), 0.0],
                               atol=1e-12)


def test_zero_quaternion_raises():
    from homeseek.geometry import habitat_quat_to_yaw

    with pytest.raises(ValueError):
        habitat_quat_to_yaw([0.0, 0.0, 0.0, 0.0])


def test_backproject_accepts_a_trailing_channel_of_one():
    K = Intrinsics.from_hfov(90, 5, 5)
    d = np.full((5, 5), 2.0, np.float32)
    pts2, idx2 = backproject(d, K, max_range=5.0)
    pts3, idx3 = backproject(d[..., None], K, max_range=5.0)
    np.testing.assert_array_equal(pts2, pts3)
    np.testing.assert_array_equal(idx2, idx3)


@pytest.mark.parametrize("shape", [(5,), (5, 5, 3), (1, 5, 5), (2, 5, 5, 1)])
def test_backproject_rejects_other_shapes(shape):
    with pytest.raises(ValueError, match=r"shape \(" + ", ".join(map(str, shape))):
        backproject(np.ones(shape, np.float32), Intrinsics.from_hfov(90, 5, 5), max_range=5.0)


def test_camera_pose_matrix_looks_down_from_the_camera_height():
    T = camera_pose_matrix(Pose2D(0.0, 0.0, 0.0), height=1.25, pitch_deg=-20.0, floor_z=0.5)
    c, s = np.cos(np.radians(20.0)), np.sin(np.radians(20.0))
    np.testing.assert_allclose(T[:3, 0], [0, -1, 0], atol=1e-12)  # image right: world -y
    np.testing.assert_allclose(T[:3, 1], [-s, 0, -c], atol=1e-12)  # image down
    np.testing.assert_allclose(T[:3, 2], [c, 0, -s], atol=1e-12)  # optical axis, 20 deg down
    np.testing.assert_allclose(T[:3, 3], [0, 0, 1.75], atol=1e-12)
    np.testing.assert_array_equal(T[3], [0, 0, 0, 1])


def test_camera_pose_matrix_turns_with_the_yaw():
    T = camera_pose_matrix(Pose2D(1.0, 2.0, np.pi / 2), height=1.25, pitch_deg=0.0)
    np.testing.assert_allclose(T[:3, 2], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(T[:3, 3], [1.0, 2.0, 1.25], atol=1e-12)


def test_in_view_front_behind_outside_and_occluded():
    from homeseek.geometry import in_view

    K = Intrinsics.from_hfov(79.0, 640, 480)
    T = camera_pose_matrix(Pose2D(1.0, 2.0, math.pi / 2), 1.25, 0.0)  # looking along +y
    ahead = np.array([1.0, 4.0, 1.25])  # 2 m in front
    far = np.full((480, 640), 10.0, dtype=np.float32)
    assert in_view(ahead, T, K, far)
    assert not in_view(np.array([1.0, 0.0, 1.25]), T, K, far)  # behind
    assert not in_view(np.array([5.0, 4.0, 1.25]), T, K, far)  # right of the image
    assert not in_view(np.array([1.0, 4.0, 4.0]), T, K, far)  # above the image
    assert not in_view(ahead, T, K, np.full((480, 640), 1.0, np.float32))  # something closer
    assert in_view(ahead, T, K, np.full((480, 640), 1.9, np.float32))  # within the margin
    assert not in_view(ahead, T, K, np.full((480, 640), 1.9, np.float32), occl_margin=0.05)


def surface_depth(T, K, height):
    """The depth image of an endless flat surface at this height (10 m where no ray hits it)."""
    cols, rows = np.meshgrid(np.arange(K.width), np.arange(K.height))
    rays = np.stack([(cols - K.cx) / K.fx, (rows - K.cy) / K.fy, np.ones_like(cols, float)], -1)
    down = rays @ T[:3, :3].T[:, 2]  # world z gained per metre of depth
    depth = np.full(down.shape, 10.0)
    hit = down < 0
    depth[hit] = np.minimum((height - T[2, 3]) / down[hit], 10.0)
    return depth.astype(np.float32)


def test_in_view_on_a_grazing_surface_needs_a_point_above_it():
    from homeseek.geometry import in_view

    # a surface 5 cm below the camera: the contact point of a pair on it falsely reads as hidden
    # at some distances, a point at the pair's mid-height never does
    K = Intrinsics.from_hfov(79.0, 640, 480)
    T = camera_pose_matrix(Pose2D(0.0, 0.0, 0.0), 1.25, -20.0)
    depth = surface_depth(T, K, 1.2)
    xs = np.arange(1.0, 6.0, 0.01)
    assert not all(in_view(np.array([x, 0.0, 1.2]), T, K, depth) for x in xs)
    assert all(in_view(np.array([x, 0.0, 1.225]), T, K, depth) for x in xs)
