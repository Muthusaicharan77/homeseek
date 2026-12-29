"""Depth back-projection and the camera, world, robot and Habitat frames.

World frame (the project's frame, ROS REP-103): x forward / east, y left / north, z up, metres.
Yaw is about +z, counter-clockwise from +x. Episodes, memory, search and planners all use it.
Robot frame: x forward, y left, z up. Camera frame (optical): x right, y down, z forward.
Habitat frame (only at the simulator boundary): y up, forward -z, right +x. Convert with
`habitat_to_world` / `world_to_habitat` for points and `habitat_quat_to_yaw` /
`yaw_to_habitat_quat` for headings; nothing else in the project sees Habitat coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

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

    An (H, W, 1) image, as Habitat's depth sensor gives it, is squeezed; any other shape raises
    ValueError. Returns (N, 3) float32 points and the (N, 2) (row, col) pixel of each one.
    Pixels with a depth that is not finite, not positive or beyond max_range are dropped. With
    stride > 1 only every stride-th row and column is used.
    """
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if depth.ndim != 2:
        raise ValueError(f"depth must have shape (H, W) or (H, W, 1), got shape {depth.shape}")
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


def camera_pose_matrix(
    pose: Pose2D, height: float, pitch_deg: float, floor_z: float = 0.0
) -> np.ndarray:
    """4x4 camera-to-world transform, optical frame (x right, y down, z forward), for a camera
    ``height`` above the floor at ``floor_z`` over the robot's pose, pitched by ``pitch_deg``
    (negative looks down)."""
    pitch = math.radians(pitch_deg)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    forward = np.array([math.cos(pitch), 0.0, math.sin(pitch)])  # robot frame
    up = np.array([-math.sin(pitch), 0.0, math.cos(pitch)])
    right = np.array([0.0, -1.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = yaw @ np.stack([right, -up, forward], axis=1)
    T[:3, 3] = (pose.x, pose.y, floor_z + height)
    return T


def in_view(point_world: Any, T_world_cam: np.ndarray, K: Intrinsics, depth: np.ndarray,
            occl_margin: float = 0.15) -> bool:
    """Whether the camera could see the world point: in front of it, projecting into the image,
    and the depth at that pixel at least the point's distance along z less ``occl_margin``
    (metres; anything nearer hides it). A depth of 0 (no return) counts as hidden."""
    x, y, z = (np.asarray(point_world, dtype=float) - T_world_cam[:3, 3]) @ T_world_cam[:3, :3]
    if z <= 0:
        return False
    col, row = round(K.fx * x / z + K.cx), round(K.fy * y / z + K.cy)
    if not (0 <= col < K.width and 0 <= row < K.height):
        return False
    return bool(depth[row, col] >= z - occl_margin)


def world_to_robot_xy(p_world: np.ndarray, robot: Pose2D) -> np.ndarray:
    """World points, shape (..., 2) or (..., 3), as (x forward, y left) in the robot frame."""
    T = pose2d_to_matrix(robot)
    return (p_world[..., :2] - T[:2, 3]) @ T[:2, :2]


# Columns are the world images of the Habitat x, y and z axes: Habitat right (+x) is world -y,
# Habitat up (+y) is world +z, Habitat back (+z) is world -x. A proper rotation (det +1).
_R_WORLD_HAB = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _points3(p: Any) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    if arr.shape[-1:] != (3,):
        raise ValueError(f"points must have shape (3,) or (N, 3), got shape {arr.shape}")
    return arr


def habitat_to_world(p: Any) -> np.ndarray:
    """Habitat points, shape (3,) or (N, 3), in the world frame."""
    return _points3(p) @ _R_WORLD_HAB.T


def world_to_habitat(p: Any) -> np.ndarray:
    """World points, shape (3,) or (N, 3), in the Habitat frame."""
    return _points3(p) @ _R_WORLD_HAB


def _wxyz(q: Any) -> np.ndarray:
    """A quaternion as a unit (w, x, y, z) array, from a sequence in that order or an object
    with w, x, y, z attributes (numpy-quaternion). habitat-lab episode JSON stores [x, y, z, w]:
    reorder before calling."""
    if hasattr(q, "w"):
        q = (q.w, q.x, q.y, q.z)
    arr = np.asarray(q, dtype=float)
    if arr.shape != (4,):
        raise ValueError(f"quaternion must have 4 components, got shape {arr.shape}")
    norm = np.linalg.norm(arr)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"quaternion must be finite and non-zero, got {arr}")
    return arr / norm


def habitat_quat_to_yaw(q: Any) -> float:
    """World yaw of a Habitat rotation (w, x, y, z): the heading of its forward axis (-z),
    projected on the floor. Identity faces world +x (yaw 0)."""
    w, x, y, z = _wxyz(q)
    forward_hab = -np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    fx, fy, _ = habitat_to_world(forward_hab)
    return math.atan2(fy, fx)


def yaw_to_habitat_quat(yaw: float) -> np.ndarray:
    """Habitat rotation (w, x, y, z) for a world yaw: a turn by yaw about Habitat +y (up)."""
    return np.array([math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0])
