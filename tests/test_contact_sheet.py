import math

import numpy as np
import pytest

from homeseek.tools.contact_sheet import crop_box, view_poses


def test_views_face_the_pair_from_its_front_left_and_right():
    position = np.array([2.0, 1.0, 0.75])
    left, right = view_poses(position, math.pi / 2)  # lenses face world +y
    for pose, distance in ((left, 0.8), (right, 1.5)):
        offset = position[:2] - (pose.x, pose.y)
        assert np.linalg.norm(offset) == pytest.approx(distance)
        assert math.atan2(offset[1], offset[0]) == pytest.approx(pose.yaw)
    # front-left: in front (+y) and on the pair's left, which is world -x when facing +y
    assert left.y > position[1] and left.x < position[0]
    # right: the pair's right is world +x
    assert right.x == pytest.approx(position[0] + 1.5) and right.y == pytest.approx(position[1])


def test_crop_box_holds_the_mask_with_the_sheet_aspect():
    mask = np.zeros((480, 640), dtype=bool)
    mask[200:260, 300:420] = True
    r0, r1, c0, c1 = crop_box(mask)
    assert r0 <= 200 and r1 >= 260 and c0 <= 300 and c1 >= 420
    assert (c1 - c0) / (r1 - r0) == pytest.approx(4 / 3, abs=0.02)


@pytest.mark.parametrize("rows,cols", [((0, 30), (0, 40)), ((450, 480), (600, 640))])
def test_crop_box_stays_inside_the_image(rows, cols):
    mask = np.zeros((480, 640), dtype=bool)
    mask[slice(*rows), slice(*cols)] = True
    r0, r1, c0, c1 = crop_box(mask)
    assert 0 <= r0 < r1 <= 480 and 0 <= c0 < c1 <= 640
    assert r0 <= rows[0] and r1 >= rows[1] and c0 <= cols[0] and c1 >= cols[1]


def test_empty_mask_gives_the_whole_image():
    assert crop_box(np.zeros((480, 640), dtype=bool)) == (0, 480, 0, 640)
