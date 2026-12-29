import math

import numpy as np
import pytest

from homeseek.episode import Pose2D
from homeseek.motion import DT, V_MAX, W_MAX, OdomNoise, clip_command, integrate
from homeseek.planners.base import Command


def test_limits_and_step_length():
    assert (V_MAX, W_MAX, DT) == (0.5, 1.5, 0.1)


def test_straight_line_follows_the_heading():
    p = integrate(Pose2D(1.0, 2.0, math.pi / 2), 0.5, 0.0, 2.0)
    assert (p.x, p.y, p.yaw) == pytest.approx((1.0, 3.0, math.pi / 2))


def test_pure_rotation_keeps_the_position_and_wraps_the_yaw():
    p = integrate(Pose2D(1.0, 2.0, 3.0), 0.0, 1.0, 0.5)
    assert (p.x, p.y) == pytest.approx((1.0, 2.0))
    assert p.yaw == pytest.approx(3.5 - 2 * math.pi)


def test_quarter_circle_has_radius_v_over_w():
    v, w = 0.5, 1.0
    p = integrate(Pose2D(0.0, 0.0, 0.0), v, w, (math.pi / 2) / w)
    assert (p.x, p.y, p.yaw) == pytest.approx((v / w, v / w, math.pi / 2))
    right = integrate(Pose2D(0.0, 0.0, 0.0), v, -w, (math.pi / 2) / w)
    assert (right.x, right.y, right.yaw) == pytest.approx((v / w, -v / w, -math.pi / 2))


def test_clip_command_at_both_limits():
    assert clip_command(Command(2.0, 9.0)) == Command(V_MAX, W_MAX)
    assert clip_command(Command(-2.0, -9.0)) == Command(-V_MAX, -W_MAX)
    assert clip_command(Command(0.2, -0.3)) == Command(0.2, -0.3)
    for bad in (Command(math.nan, 0.0), Command(0.0, math.inf)):
        with pytest.raises(ValueError):
            clip_command(bad)


def test_odometry_noise_with_zero_sigmas_is_the_identity():
    noise = OdomNoise(0, sigma_v_frac=0.0, sigma_w_frac=0.0, sigma_w_abs=0.0)
    assert noise.apply(0.4, -0.7) == (0.4, -0.7)


def test_odometry_noise_is_repeatable_with_its_seed():
    def run(seed):
        noise = OdomNoise(seed)
        return np.array([noise.apply(0.5, 1.0) for _ in range(2000)])

    np.testing.assert_array_equal(run(7), run(7))
    assert not np.array_equal(run(7), run(8))
    out = run(7)
    assert out[:, 0].std() == pytest.approx(0.02 * 0.5, rel=0.1)
    assert out[:, 1].std() == pytest.approx(math.hypot(0.02 * 1.0, 0.002), rel=0.1)
