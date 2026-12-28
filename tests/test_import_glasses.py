import copy
import json

import numpy as np
import pytest

from homeseek.catalog import GlassesModel, model_path
from homeseek.glb import glb_triangles, read_glb, write_glb
from homeseek.tools.import_glasses import (
    _a,
    front_width,
    keep_checked,
    orientation,
    recolour,
    reorient,
    tinted,
    write_config,
)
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
    # no metal: Habitat has no environment light, and metal frames render nearly black
    assert frame["pbrMetallicRoughness"] == {"baseColorFactor": [0.0, 0.0, 1.0, 1.0],
                                             "metallicFactor": 0.0}
    assert frame["extensions"] == {}
    assert lens == gltf["materials"][1]
    with pytest.raises(ValueError, match="material"):
        recolour({"materials": [gltf["materials"][1]]}, (0, 0, 1, 1))


@pytest.mark.parametrize("order,sign", [((0, 1, 2), 1), ((0, 1, 2), -1), ((0, 2, 1), 1),
                                        ((2, 1, 0), 1)])
def test_reorient_turns_up_to_y_and_the_lenses_to_minus_z(order, sign):
    tri = glasses(order, sign)
    up, front, _ = orientation(tri)
    verts = tri.reshape(-1, 3)
    gltf, data = mesh_glb([tuple(v) for v in verts], list(range(len(verts))))
    gltf["nodes"][0]["translation"] = [0.0, 0.0, 0.0]
    got = glb_triangles(reorient(gltf, up, front), data).reshape(-1, 3)
    np.testing.assert_allclose(got.min(axis=0), (-0.065, 0.0, -0.08), atol=1e-12)
    np.testing.assert_allclose(got.max(axis=0), (0.065, 0.04, 0.08), atol=1e-12)
    lens = got[np.abs(got[:, 0]) < 0.06]  # the lens plate, away from the temples
    np.testing.assert_allclose(lens[:, 2], -0.08)  # lenses face -z, Habitat's front


def test_front_width_leaves_out_the_temples():
    # lenses 13 cm wide at z = -8 cm (front), temples 16 cm long splaying out to 18 cm
    parts = [plate((-0.065, 0.065), (0.0, 0.04), -0.08),
             np.array([[(-0.065, 0.03, -0.08), (-0.09, 0.03, 0.08), (-0.09, 0.025, 0.08)]]),
             np.array([[(0.065, 0.03, -0.08), (0.09, 0.03, 0.08), (0.09, 0.025, 0.08)]])]
    assert front_width(np.concatenate(parts)) == pytest.approx(0.13, abs=0.01)


def write_pair(path, order=(0, 2, 1), sign=1):
    tri = glasses(order, sign) * 100  # centimetres, as some Sketchfab models come
    verts = tri.reshape(-1, 3)
    gltf, data = mesh_glb([tuple(v) for v in verts], list(range(len(verts))))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_glb(path, gltf, data)


def test_write_config_bakes_the_orientation_and_scales_the_front(tmp_path):
    glb = tmp_path / "objaverse" / "m.glb"
    write_pair(glb)  # z up, lenses at +y
    write_config(glb)
    config = json.loads(glb.with_name("m.object_config.json").read_text())
    assert config["up"] == [0, 1, 0] and config["front"] == [0, 0, -1]
    assert config["render_asset"] == "m.glb"
    assert config["scale"][0] == pytest.approx(0.14 / 13.0)
    tri = glb_triangles(*read_glb(glb)).reshape(-1, 3)
    assert np.ptp(tri[:, 1]) == pytest.approx(4.0)  # the 4 cm lens height is up now
    # pinned orientation wins over the guess: upside down on purpose
    write_pair(glb)
    write_config(glb, up=(0, 0, -1), front=(0, 1, 0))
    tri = glb_triangles(*read_glb(glb)).reshape(-1, 3)
    np.testing.assert_allclose([tri[:, 1].min(), tri[:, 1].max()], [-4.0, 0.0], atol=1e-9)


def test_tinted_variants_follow_their_base(tmp_path):
    base = GlassesModel("b", "objaverse", "CC-BY-4.0", "someone", "https://x", 0.14,
                        _a("black", "round", "half-rim", "tinted"), True)
    glb = model_path(base, tmp_path)
    write_pair(glb)
    write_config(glb)
    tints, skipped = tinted(tmp_path, [(base, "Pair")], {"b": "red"})
    assert skipped == {}
    (variant, title), = tints
    assert variant.model_id == "b-red" and variant.source == "tint:b" and title == "Pair"
    assert variant.attributes == _a("red", "round", "half-rim", "tinted")
    assert variant.checked is False
    config_path = model_path(variant, tmp_path).with_name("b-red.object_config.json")
    assert json.loads(config_path.read_text())["render_asset"] == "b-red.glb"
    # the base's config changes (a new scale or orientation): the variant's follows
    base_config = glb.with_name("b.object_config.json")
    changed = {**json.loads(base_config.read_text()), "scale": [0.5, 0.5, 0.5]}
    base_config.write_text(json.dumps(changed))
    tinted(tmp_path, [(base, "Pair")], {"b": "red"})
    assert json.loads(config_path.read_text())["scale"] == [0.5, 0.5, 0.5]


def test_tints_that_cannot_be_made_are_recorded(tmp_path):
    base = GlassesModel("b", "objaverse", "CC-BY-4.0", "someone", "https://x", 0.14, _a(), False)
    glb = model_path(base, tmp_path)
    write_pair(glb)
    gltf, data = read_glb(glb)
    gltf["materials"] = [{"name": "lens", "alphaMode": "BLEND"}]
    write_glb(glb, gltf, data)
    tints, skipped = tinted(tmp_path, [(base, "Pair")], {"b": "red", "missing": "blue"})
    assert tints == []
    assert set(skipped) == {"b-red", "missing-blue"}


def test_recolour_handles_vertex_colours_emission_lenses_and_cut_outs():
    gltf, _ = mesh_glb()
    gltf["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = 3
    gltf["materials"] = [
        {"name": "frame", "emissiveFactor": [1, 1, 1], "emissiveTexture": {"index": 1}},
        {"name": "Lens_dark"},
    ]
    out = recolour(gltf, (0.0, 0.0, 1.0, 1.0))
    frame, lens = out["materials"]
    assert "COLOR_0" not in out["meshes"][0]["primitives"][0]["attributes"]
    assert frame["emissiveFactor"] == [0, 0, 0] and "emissiveTexture" not in frame
    assert lens == gltf["materials"][1]  # opaque lenses keep their colour
    gltf["materials"][0]["alphaMode"] = "MASK"
    with pytest.raises(ValueError, match="MASK"):
        recolour(gltf, (0.0, 0.0, 1.0, 1.0))


def test_keep_checked_carries_the_authors_check_into_the_variants():
    base = GlassesModel("b", "objaverse", "CC-BY-4.0", "x", "u", 0.14, _a(), False)
    old_base = GlassesModel("b", "objaverse", "CC-BY-4.0", "x", "u", 0.14, _a(shape="round"), True)
    keep_checked([(base, "")], {"b": old_base})
    assert base.attributes == _a(shape="round") and base.checked
    v = GlassesModel("b-red", "tint:b", "CC-BY-4.0", "x", "u", 0.14, _a("red", "round"), False)
    stale = GlassesModel("b-red", "tint:b", "CC-BY-4.0", "x", "u", 0.14, _a("red"), True)
    keep_checked([(v, "")], {"b-red": stale})
    assert v.attributes == _a("red", "round") and not v.checked
    keep_checked([(v, "")], {"b-red": GlassesModel(**{**stale.__dict__,
                                                      "attributes": _a("red", "round")})})
    assert v.checked


def test_reorient_takes_a_pinned_front_off_the_axes():
    tri = glasses()  # y up, lenses at +z
    c, s_ = np.cos(0.6), np.sin(0.6)
    turn = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])  # the file has the pair turned
    verts = (tri @ turn.T).reshape(-1, 3)
    gltf, data = mesh_glb([tuple(v) for v in verts], list(range(len(verts))))
    front = np.round(turn @ (0, 0, 1), 4)  # pinned to 4 decimals
    got = glb_triangles(reorient(gltf, (0, 1, 0), front), data).reshape(-1, 3)
    np.testing.assert_allclose(got.min(axis=0), (-0.065, 0.0, -0.08), atol=1e-4)
    np.testing.assert_allclose(got.max(axis=0), (0.065, 0.04, 0.08), atol=1e-4)


def test_write_config_gives_lenses_a_back_face(tmp_path):
    glb = tmp_path / "objaverse" / "m.glb"
    write_pair(glb)
    gltf, data = read_glb(glb)
    lens = copy.deepcopy(gltf["meshes"][0]["primitives"][0])
    lens["material"] = 1
    gltf["meshes"][0]["primitives"].append(lens)
    gltf["materials"] = [{"name": "frame"}, {"name": "lens", "alphaMode": "BLEND"}]
    write_glb(glb, gltf, data)
    before = len(glb_triangles(gltf, data))
    write_config(glb)
    gltf, data = read_glb(glb)
    primitives = gltf["meshes"][0]["primitives"]
    assert [q["material"] for q in primitives] == [0, 1, 1]
    tri = glb_triangles(gltf, data)
    assert len(tri) == before * 3 // 2
    n = before // 2
    # the added copy is the lens with every triangle turned around
    np.testing.assert_allclose(tri[2 * n:], tri[n:2 * n][:, ::-1])
