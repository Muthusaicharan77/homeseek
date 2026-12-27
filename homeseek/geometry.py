"""Depth back-projection and the camera, world and robot frames.

Camera frame: x right, y down, z forward. World frame: z up. Robot frame: x forward, y left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from homeseek.episode import Pose2D


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole camera intrinsics in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_hfov(cls, hfov_deg: float, width: int, height: int) -> Intrinsics:
        """Intrinsics for square pixels, from the horizontal field of view in degrees."""
        f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return cls(f, f, (width - 1) / 2, (height - 1) / 2, width, height)


def backproject(
    depth: np.ndarray, K: Intrinsics, max_range: float, stride: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Turn an (H, W) depth image (distance along z) into points in the camera frame.

    Returns (N, 3) float32 points and the (N, 2) (row, col) pixel of each one. Pixels with a
    depth that is not finite, not positive or beyond max_range are dropped. With stride > 1
    only every stride-th row and column is used.
    """
    d = depth[::stride, ::stride]
    rows, cols = np.nonzero(np.isfinite(d) & (d > 0) & (d <= max_range))
    z = d[rows, cols]
    rows, cols = rows * stride, cols * stride
    points = np.stack(((cols - K.cx) * z / K.fx, (rows - K.cy) * z / K.fy, z), axis=1)
    return points.astype(np.float32), np.stack((rows, cols), axis=1)


def cam_to_world(points_cam: np.ndarray, T_world_cam: np.ndarray) -> np.ndarray:
    """Apply the 4x4 camera-to-world transform to (N, 3) points."""
    return points_cam @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def pose2d_to_matrix(p: Pose2D, z: float = 0.0) -> np.ndarray:
    """4x4 robot-to-world transform: yaw about +z, origin at (p.x, p.y, z)."""
    c, s = math.cos(p.yaw), math.sin(p.yaw)
    return np.array([[c, -s, 0, p.x], [s, c, 0, p.y], [0, 0, 1, z], [0, 0, 0, 1]], dtype=float)


def world_to_robot_xy(p_world: np.ndarray, robot: Pose2D) -> np.ndarray:
    """World points, shape (..., 2) or (..., 3), as (x forward, y left) in the robot frame."""
    T = pose2d_to_matrix(robot)
    return (p_world[..., :2] - T[:2, 3]) @ T[:2, :2]
