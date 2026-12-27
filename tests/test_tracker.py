from __future__ import annotations

import numpy as np
import pytest

from homeseek.planners.base import Command, Trajectory
from homeseek.planners.tracker import PurePursuit


def command(points, **kwargs):
    return PurePursuit(**kwargs).command(Trajectory(np.array(points)))


def test_straight_line_drives_forward():
    c = command([[0.5, 0], [1.0, 0]])
    assert c.v == pytest.approx(0.5) and c.w == pytest.approx(0.0)


def test_goal_at_robot_stops():  # Review Focus 5
    assert command([[0.0, 0.0]]) == Command(0.0, 0.0)


def test_goal_behind_turns_in_place_bounded():  # Review Focus 5
    c = command([[-1.0, 0.0]])
    assert c.v == 0.0 and abs(c.w) == pytest.approx(1.5)


def test_empty_trajectory_stops():
    assert PurePursuit().command(Trajectory(np.zeros((0, 2)))) == Command(0.0, 0.0)


def test_angular_speed_clipped():
    # sharp left point: the unclipped rate is 0.5 * 2 * 0.5 / 0.26, about 1.92
    c = command([[0.1, 0.5]])
    assert c == Command(0.5, 1.5)


def test_angular_speed_follows_curvature():
    c = command([[0.8, 0.6]])  # L = 1, k = 1.2
    assert c.v == pytest.approx(0.5) and c.w == pytest.approx(0.6)


def test_right_point_turns_right():
    assert command([[0.8, -0.6]]).w == pytest.approx(-0.6)


def test_lookahead_takes_first_waypoint_far_enough():
    c = command([[0.1, 0.1], [0.8, 0.6], [2.0, -2.0]])
    assert c.w == pytest.approx(0.6)


def test_short_trajectory_uses_last_waypoint():
    c = command([[0.1, 0.0], [0.24, 0.18]])  # L = 0.3, k = 4
    assert c == Command(0.5, 1.5)


def test_stops_only_when_last_waypoint_is_within_goal_tol():
    assert command([[1.0, 0.0], [0.1, 0.1]]) == Command(0.0, 0.0)
    assert command([[0.1, 0.0], [1.0, 0.0]]).v == pytest.approx(0.5)


@pytest.mark.parametrize("y, w", [(0.5, 1.5), (-0.5, -1.5), (0.0, 1.5), (-0.0, 1.5)])
def test_target_behind_turns_towards_its_side(y, w):
    assert command([[-1.0, y]]) == Command(0.0, w)


def test_zero_distance_target_stops_without_dividing():  # Review Focus 5
    assert command([[0.0, 0.0], [1.0, 0.0]], lookahead=0.0) == Command(0.0, 0.0)


def test_trajectory_holds_floats_and_accepts_an_empty_list():
    assert Trajectory(np.array([[1, 0]])).points_robot.dtype == float
    assert Trajectory([]).points_robot.shape == (0, 2)


@pytest.mark.parametrize("points", [[1.0, 0.0], [[1.0, 0.0, 0.0]], [[np.nan, 0.0]]])
def test_trajectory_rejects_bad_points(points):
    with pytest.raises(ValueError):
        Trajectory(np.array(points))
