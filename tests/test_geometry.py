from __future__ import annotations

import numpy as np
import pytest

from homeseek.episode import Pose2D
from homeseek.geometry import (
    Intrinsics,
    backproject,
    cam_to_world,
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
