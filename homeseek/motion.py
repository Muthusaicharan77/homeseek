"""The differential-drive robot: exact unicycle motion, speed limits and odometry noise."""

from __future__ import annotations

import math

import numpy as np

from homeseek.episode import Pose2D
from homeseek.planners.base import Command

V_MAX = 0.5  # m/s, forwards and backwards
W_MAX = 1.5  # rad/s
DT = 0.1  # s of sim time per step


def integrate(pose: Pose2D, v: float, w: float, dt: float) -> Pose2D:
    """The pose after driving (v, w) for dt: an arc of radius v / w, a line when w is 0."""
    yaw = pose.yaw + w * dt
    if abs(w) < 1e-9:
        x = pose.x + v * dt * math.cos(pose.yaw)
        y = pose.y + v * dt * math.sin(pose.yaw)
    else:
        x = pose.x + v / w * (math.sin(yaw) - math.sin(pose.yaw))
        y = pose.y - v / w * (math.cos(yaw) - math.cos(pose.yaw))
    return Pose2D(x, y, math.remainder(yaw, 2 * math.pi))


def clip_command(cmd: Command) -> Command:
    """The command within the robot's limits; a non-finite speed raises ValueError."""
    if not (math.isfinite(cmd.v) and math.isfinite(cmd.w)):
        raise ValueError(f"command must be finite, got {cmd}")
    return Command(max(-V_MAX, min(V_MAX, cmd.v)), max(-W_MAX, min(W_MAX, cmd.w)))


class OdomNoise:
    """What the wheel odometry measures: the true velocities with Gaussian noise, a fraction of
    each speed plus a constant part on the turn rate (there also when the robot stands)."""

    def __init__(self, seed: int, sigma_v_frac: float = 0.02, sigma_w_frac: float = 0.02,
                 sigma_w_abs: float = 0.002):
        self._rng = np.random.default_rng(seed)
        self.sigma_v_frac, self.sigma_w_frac = sigma_v_frac, sigma_w_frac
        self.sigma_w_abs = sigma_w_abs

    def apply(self, v: float, w: float) -> tuple[float, float]:
        a, b, c = self._rng.standard_normal(3)
        return (float(v * (1 + self.sigma_v_frac * a)),
                float(w * (1 + self.sigma_w_frac * b) + self.sigma_w_abs * c))
