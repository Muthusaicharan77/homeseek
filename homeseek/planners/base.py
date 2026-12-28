"""What every local planner sees and returns.

Robot frame: x forward, y left. A positive angular speed turns left (counter-clockwise).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from homeseek.episode import Pose2D
from homeseek.geometry import Intrinsics


@dataclass(frozen=True, eq=False)
class Observation:
    """One sensor frame. depth: (H, W) float32, metres along the camera's optical axis (camera
    frame: x right, y down, z forward). rgb: (H, W, 3) uint8, same size and camera, or None.
    K: intrinsics of both images. robot: pose in the world frame (REP-103, z up). t: seconds."""

    rgb: np.ndarray | None
    depth: np.ndarray
    K: Intrinsics
    robot: Pose2D
    t: float


@dataclass(frozen=True)
class Command:
    v: float  # forward speed, m/s
    w: float  # angular speed, rad/s


@dataclass(frozen=True, eq=False)
class Trajectory:
    """(N, 2) waypoints in the robot frame, nearest first. N may be 0."""

    points_robot: np.ndarray

    def __post_init__(self):
        points = np.asarray(self.points_robot, dtype=float)
        if points.size == 0:
            points = points.reshape(0, 2)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f"waypoints must be finite and (N, 2), got shape {points.shape}")
        object.__setattr__(self, "points_robot", points)


class LocalPlanner(Protocol):
    def reset(self, goal_world_xy: np.ndarray) -> None:
        """Start towards a new goal, given in the world frame."""

    def act(self, obs: Observation) -> Command | Trajectory:
        """The next velocity command, or a trajectory for the tracker to follow."""
