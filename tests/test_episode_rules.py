import math
import random
from collections import Counter

import numpy as np
import pytest

from homeseek.episode_rules import (
    distractor_count,
    distractor_near,
    footprint_xy,
    moved_group,
    start_ok,
    valid_move,
)
from homeseek.placement import sample_placement
from tests.test_placement import corners, rect


def test_a_move_needs_other_furniture_and_distance():
    assert valid_move(3, 7, 3.0)
    assert valid_move(3, 7, 12.5)
    assert not valid_move(3, 3, 10.0)  # same furniture instance
    assert not valid_move(3, 7, 2.99)  # right next to the old place
    assert not valid_move(3, 7, math.inf)  # unreachable
    assert not valid_move(3, 7, math.nan)
    assert valid_move(3, 7, 2.0, min_m=1.5)


def test_a_move_also_needs_straight_line_distance():
    assert valid_move(3, 7, 4.0, straight_m=3.0)
    assert not valid_move(3, 7, 4.0, straight_m=2.31)  # far on foot, close as the crow flies
    assert not valid_move(3, 7, 2.5, straight_m=5.0)


def test_start_distance_window():
    assert start_ok(3.0) and start_ok(25.0) and start_ok(10.0)
    assert not start_ok(2.9) and not start_ok(25.1)
    assert not start_ok(math.inf) and not start_ok(math.nan)
    assert start_ok(1.0, lo=0.5, hi=2.0)


def test_distractor_count_is_one_to_three_uniform():
    rng = random.Random(0)
    counts = Counter(distractor_count(rng) for _ in range(3000))
    assert set(counts) == {1, 2, 3}
    assert all(abs(c - 1000) < 120 for c in counts.values())
    assert distractor_count(np.random.default_rng(0)) in (1, 2, 3)


def test_every_second_episode_has_a_move():
    flags = [moved_group(i) for i in range(10)]
    assert flags == [False, True] * 5
    assert sum(moved_group(i) for i in range(200)) == 100


def test_footprint_is_depth_along_x_and_width_along_y():
    # Habitat object frame: x across the lenses (width), y up, z depth
    bounds = np.array([[-0.07, 0.0, -0.08], [0.07, 0.05, 0.085]])
    assert footprint_xy(bounds) == pytest.approx((0.165, 0.14))


def test_a_deep_model_near_an_edge_never_overhangs():
    """With the model's own footprint, a 16.5 cm deep pair on a 20 cm shelf stays on it."""
    footprint = footprint_xy(np.array([[-0.07, 0.0, -0.0825], [0.07, 0.05, 0.0825]]))
    shelf = rect(0.0, 0.2, 0.0, 1.0, 0.8)
    rng = random.Random(1)
    got = [sample_placement([shelf], footprint, rng) for _ in range(300)]
    placed = [g for g in got if g is not None]
    assert len(placed) > 30
    for _, position, yaw in placed:
        c = corners(position, yaw, footprint)
        assert np.all(c[:, 0] >= -1e-9) and np.all(c[:, 0] <= 0.2 + 1e-9)
        assert np.all(c[:, 1] >= -1e-9) and np.all(c[:, 1] <= 1.0 + 1e-9)
    # the same pair along the shelf only: yaw near 0 would put its depth across 20 cm too
    assert not any(abs(math.cos(yaw)) > 0.95 and abs(position[0] - 0.1) > 0.02
                   for _, position, yaw in placed)


def test_distractor_near_old_place_is_horizontal_within_one_metre():
    old = (1.0, 2.0, 0.7)
    assert distractor_near(old, [(1.6, 2.8, 0.4)])  # 1.0 m in xy, 0.3 m lower
    assert not distractor_near(old, [(1.0, 3.01, 0.7)])
    assert distractor_near(old, [(9.0, 9.0, 0.7), (0.5, 2.5, 1.1)])
    assert not distractor_near(old, [])
    assert distractor_near(old, [(2.4, 2.0, 0.7)], radius_m=1.5)
