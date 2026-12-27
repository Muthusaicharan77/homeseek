"""Pure pursuit: turn a robot-frame trajectory into a velocity command."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from homeseek.planners.base import Command, Trajectory


@dataclass(frozen=True)
class PurePursuit:
    lookahead: float = 0.5  # m
    v_max: float = 0.5  # m/s
    w_max: float = 1.5  # rad/s
    goal_tol: float = 0.2  # m

    def command(self, traj: Trajectory) -> Command:
        """Drive along the arc to the lookahead point.

        Stops on an empty trajectory or when its last waypoint is within goal_tol. Turns in
        place when the lookahead point is more than 90 degrees off the heading.
        """
        points = traj.points_robot
        if len(points) == 0:
            return Command(0.0, 0.0)
        distances = np.linalg.norm(points, axis=1)
        if distances[-1] <= self.goal_tol:
            return Command(0.0, 0.0)
        far = np.flatnonzero(distances >= self.lookahead)
        i = far[0] if len(far) else len(points) - 1
        x, y = points[i].tolist()
        length = float(distances[i])
        if length == 0.0:
            return Command(0.0, 0.0)
        if abs(math.atan2(y, x)) > math.pi / 2:
            return Command(0.0, self.w_max if y >= 0 else -self.w_max)
        w = self.v_max * 2 * y / length**2
        return Command(self.v_max, max(-self.w_max, min(self.w_max, w)))
