import numpy as np
import pytest

from homeseek.tools.import_glasses import orientation, recolour
from tests.test_glb import mesh_glb


def plate(x, y, z):
    """Two triangles spanning the given (min, max) ranges; one range must be a single value."""
    axes = [np.atleast_1d(v) for v in (x, y, z)]
    flat = next(i for i, v in enumerate(axes) if len(v) == 1)
    i, j = [k for k in range(3) if k != flat]
    corners = np.zeros((4, 3))
    corners[:, flat] = axes[flat][0]
    corners[:, i] = [axes[i][0], axes[i][1], axes[i][1], axes[i][0]]
    corners[:, j] = [axes[j][0], axes[j][0], axes[j][1], axes[j][1]]
    return corners[[[0, 1, 2], [0, 2, 3]]]


def glasses(order=(0, 1, 2), sign=1):
    """Lenses 13 cm wide at z = +8 cm, temples 16 cm long running back to -z."""
    parts = [plate((-0.065, 0.065), (0.0, 0.04), 0.08),
             plate(-0.065, (0.025, 0.031), (-0.08, 0.08)),
             plate(0.065, (0.025, 0.031), (-0.08, 0.08))]
    tri = np.concatenate(parts) * (1, 1, sign)
    return tri[..., list(order)]


@pytest.mark.parametrize("order,sign,up,front,width_axis", [
    ((0, 1, 2), 1, (0, 1, 0), (0, 0, 1), 2),
    ((0, 1, 2), -1, (0, 1, 0), (0, 0, -1), 2),
    ((0, 2, 1), 1, (0, 0, 1), (0, 1, 0), 1),  # a z-up model
    ((2, 1, 0), 1, (0, 1, 0), (1, 0, 0), 0),
])
def test_orientation_points_the_temples_backward(order, sign, up, front, width_axis):
    got_up, got_front, width = orientation(glasses(order, sign))
    assert got_up == list(up) and got_front == list(front)
    assert width == pytest.approx(0.16)  # the largest horizontal extent, here the temples


def test_recolour_drops_textures_but_keeps_see_through_lenses():
    gltf, _ = mesh_glb()
    gltf["materials"] = [
        {"name": "frame", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
         "extensions": {"KHR_materials_pbrSpecularGlossiness": {}}},
        {"name": "lens", "alphaMode": "BLEND",
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.2]}},
    ]
    frame, lens = recolour(gltf, (0.0, 0.0, 1.0, 1.0))["materials"]
    assert frame["pbrMetallicRoughness"] == {"baseColorFactor": [0.0, 0.0, 1.0, 1.0]}
    assert frame["extensions"] == {}
    assert lens == gltf["materials"][1]
    with pytest.raises(ValueError, match="material"):
        recolour({"materials": [gltf["materials"][1]]}, (0, 0, 1, 1))
