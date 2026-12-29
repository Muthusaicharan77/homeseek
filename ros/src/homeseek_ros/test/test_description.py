"""The robot description puts the camera where the simulator's camera is.

  pytest -m ros ros/src/homeseek_ros/test/test_description.py    (env ros, or colcon test)

Needs no colcon build and no Habitat: the xacro file is read from the source tree.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from homeseek.episode import Pose2D
from homeseek.geometry import camera_pose_matrix, pose2d_to_matrix

pytestmark = pytest.mark.ros
pytest.importorskip("rclpy")
xacro = pytest.importorskip("xacro")

XACRO = Path(__file__).resolve().parents[2] / "homeseek_description" / "urdf" / "homeseek.urdf.xacro"
POSES = [Pose2D(0.0, 0.0, 0.0), Pose2D(1.0, 2.0, math.pi / 2), Pose2D(-3.5, 0.25, -math.pi),
         Pose2D(4.2, -1.7, 0.7), Pose2D(-0.3, -5.0, -2.1)]


@pytest.fixture(scope="module")
def urdf():
    return ET.fromstring(xacro.process_file(str(XACRO)).toxml())


def _rpy_matrix(roll, pitch, yaw):
    """URDF rpy: rotations about the fixed x, then y, then z axis."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _chain(urdf, base, tip):
    """4x4 tip-to-base transform through the fixed joints."""
    joints = {j.find("child").get("link"): j for j in urdf.findall("joint")}
    T, link = np.eye(4), tip
    while link != base:
        joint = joints[link]
        assert joint.get("type") == "fixed"
        origin = joint.find("origin")
        step = np.eye(4)
        step[:3, :3] = _rpy_matrix(*map(float, origin.get("rpy", "0 0 0").split()))
        step[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        T, link = step @ T, joint.find("parent").get("link")
    return T


@pytest.mark.parametrize("pose", POSES)
def test_camera_chain_matches_the_simulator_camera(urdf, pose):
    T = pose2d_to_matrix(pose) @ _chain(urdf, "base_link", "camera_color_optical_frame")
    np.testing.assert_allclose(T, camera_pose_matrix(pose, 1.25, -20.0), rtol=0, atol=1e-6)


def test_depth_is_aligned_with_colour(urdf):
    np.testing.assert_allclose(_chain(urdf, "base_link", "camera_depth_optical_frame"),
                               _chain(urdf, "base_link", "camera_color_optical_frame"))


def test_base_is_the_robot_footprint_on_the_floor(urdf):
    link = urdf.find("link[@name='base_link']")
    for tag in ("visual", "collision"):
        cylinder = link.find(f"{tag}/geometry/cylinder")
        assert float(cylinder.get("radius")) == 0.25
        assert float(cylinder.get("length")) == 0.3
        assert link.find(f"{tag}/origin").get("xyz") == "0 0 0.15"
