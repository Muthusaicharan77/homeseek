import json
import subprocess
import sys

import numpy as np

from homeseek.sim.home import CameraSpec


def test_camera_spec_is_the_robot_camera():
    assert CameraSpec() == CameraSpec(height=1.25, hfov=79.0, pitch_deg=-20.0, width=640,
                                      height_px=480)


def test_importing_the_wrapper_does_not_import_habitat():
    code = ("import sys, homeseek.sim.home, homeseek.feasibility.habitat_probe; "
            "print('habitat_sim' in sys.modules, 'magnum' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_glasses_bounds_come_from_the_mesh_and_the_scale(tmp_path):
    from homeseek.catalog import GlassesModel, model_path
    from homeseek.glb import write_glb
    from homeseek.sim.home import glasses_bounds
    from tests.test_glb import mesh_glb

    m = GlassesModel("m", "objaverse", "CC-BY-4.0", "a", "u", 0.14,
                     {"frame_colour": "black", "shape": "round", "frame": "full-rim",
                      "lens": "clear"}, False)
    glb = model_path(m, tmp_path)
    glb.parent.mkdir(parents=True)
    # a node turned 45 degrees about y: habitat's per-mesh box would be wider than the mesh
    gltf, data = mesh_glb([(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.5, 0.0)],
                          node={"rotation": [0.0, 0.3826834, 0.0, 0.9238795]})
    write_glb(glb, gltf, data)
    glb.with_name("m.object_config.json").write_text(json.dumps(
        {"render_asset": "m.glb", "up": [0, 1, 0], "front": [0, 0, -1], "scale": [2, 2, 2]}))
    lo, hi = glasses_bounds(m, tmp_path)
    c = 2 * 0.7071068
    np.testing.assert_allclose(lo, (-c, 0.0, -c), atol=1e-6)
    np.testing.assert_allclose(hi, (c, 1.0, c), atol=1e-6)
