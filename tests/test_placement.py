import json
import math
import random

import numpy as np
import pytest

from homeseek.geometry import yaw_to_habitat_quat
from homeseek.glb import write_glb
from homeseek.hssd import ObjectIndex
from homeseek.placement import (
    Surface,
    blocked_above,
    instance_transform,
    sample_placement,
    scene_surfaces,
)
from tests.test_glb import mesh_glb
from tests.test_ply import binary_ply

FOOTPRINT = (0.14, 0.15)


def rect(x0, x1, y0, y1, z, instance=0, category="table"):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return Surface(instance, category, np.array([(a, b, c), (a, c, d)], dtype=float))


def table():  # 1 m x 0.5 m at 0.75 m
    return rect(0.0, 1.0, 0.0, 0.5, 0.75)


def corners(position, yaw, footprint=FOOTPRINT):
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    half = np.array(footprint) / 2
    return np.array([position[:2] + R @ (half * (i, j)) for i in (-1, 1) for j in (-1, 1)])


def samples(surfaces, n=300, footprint=FOOTPRINT, **kw):
    rng = random.Random(0)
    return [sample_placement(surfaces, footprint, rng, **kw) for _ in range(n)]


def test_surface_area_and_height():
    s = table()
    assert s.area() == pytest.approx(0.5)
    assert s.height() == pytest.approx(0.75)


def test_instance_transform_90_degree_yaw():
    T = instance_transform({
        "translation": [1.0, 2.0, 3.0],
        "rotation": yaw_to_habitat_quat(math.pi / 2).tolist(),
        "non_uniform_scale": [2.0, 1.0, 1.0],
    })
    # scaled to (2, 0, 0), turned about +y to (0, 0, -2), then translated
    np.testing.assert_allclose(T @ (1, 0, 0, 1), (1, 2, 1, 1), atol=1e-12)


@pytest.mark.parametrize("rng", [random.Random(1), np.random.default_rng(1)])
def test_samples_lie_fully_on_the_table(rng):
    for _ in range(200):
        i, p, yaw = sample_placement([table()], FOOTPRINT, rng)
        assert i == 0 and p.shape == (3,) and p[2] == pytest.approx(0.75)
        c = corners(p, yaw)
        assert (c >= -1e-9).all() and (c <= (1.0 + 1e-9, 0.5 + 1e-9)).all()


def test_footprint_never_overhangs_a_narrow_surface():
    assert samples([rect(0, 1, 0, 0.12, 0.75)], n=5) == [None] * 5


def test_footprint_must_be_on_one_surface():
    halves = [rect(0, 0.1, 0, 0.5, 0.75), rect(0.1, 0.2, 0, 0.5, 0.75, instance=1)]
    assert samples(halves, n=5) == [None] * 5


def test_footprint_must_be_on_one_level():
    halves = rect(0, 0.1, 0, 0.5, 0.75).triangles, rect(0.1, 0.2, 0, 0.5, 0.85).triangles
    assert samples([Surface(0, "table", np.concatenate(halves))], n=5) == [None] * 5


def test_surfaces_are_chosen_by_area():
    big, small = rect(0, 2, 0, 2, 0.75), rect(3, 3.5, 0, 0.5, 0.75, instance=1)
    idx = [s[0] for s in samples([big, small], n=400)]
    assert idx.count(0) > 5 * idx.count(1) > 0


def test_obstacle_is_never_intersected():
    # covers the x < 0.5 half of the table, standing on it
    box = np.array([(-0.2, -0.2, 0.75), (0.5, 0.7, 1.0)])
    got = samples([table()], obstacles=[box], clearance=0.03)
    assert all(s is not None for s in got)
    for _, p, yaw in got:
        assert corners(p, yaw)[:, 0].min() >= 0.53 - 1e-9


@pytest.mark.parametrize("top", [0.752, 0.6])
def test_the_supporting_furniture_box_does_not_block(top):
    box = np.array([(0.0, 0.0, 0.0), (1.0, 0.5, top)])
    assert all(s is not None for s in samples([table()], n=50, obstacles=[box]))


@pytest.mark.parametrize("z_lo,z_hi", [(0.75, 0.76), (0.79, 0.9)])
def test_thin_or_hovering_obstacle_blocks(z_lo, z_hi):
    box = np.array([(-1.0, -1.0, z_lo), (2.0, 2.0, z_hi)])
    assert samples([table()], n=3, obstacles=[box]) == [None] * 3


def test_no_surfaces():
    assert sample_placement([], FOOTPRINT, random.Random(0)) is None


def test_blocked_above():
    p = np.array([0.5, 0.25, 0.75])
    own = table()
    assert not blocked_above(p, [own])
    assert blocked_above(p, [own, rect(0, 1, 0, 0.5, 0.95, instance=1)])
    assert not blocked_above(p, [own, rect(0, 1, 0, 0.5, 1.15, instance=1)])
    assert not blocked_above(p, [own, rect(2, 3, 0, 0.5, 0.95, instance=1)])
    assert not blocked_above(p, [own, rect(0, 1, 0, 0.5, 0.55, instance=1)])
    assert not blocked_above(p, [])


def merged(*rects, instance=0, category="counter"):
    return Surface(instance, category, np.concatenate([r.triangles for r in rects]))


def basin_counter(rim=0.9, floor=0.75):
    """A 1 m x 0.5 m counter top at ``rim`` around a 0.30 m x 0.30 m basin floor at ``floor``:
    HSSD's support mesh of a counter with a sink holds both (sink basin in docs/problems.md)."""
    return merged(rect(0.35, 0.65, 0.1, 0.4, floor),
                  rect(0, 0.35, 0, 0.5, rim), rect(0.65, 1, 0, 0.5, rim),
                  rect(0.35, 0.65, 0, 0.1, rim), rect(0.35, 0.65, 0.4, 0.5, rim))


def test_glasses_never_lie_in_a_basin():
    basin_only = merged(rect(0.35, 0.65, 0.1, 0.4, 0.75))
    assert all(s is not None for s in samples([basin_only], n=20))  # it fits on its own
    counts: dict = {}
    got = samples([basin_counter()], n=300, counts=counts)
    assert all(s is not None for s in got)
    assert all(p[2] == pytest.approx(0.9) for _, p, _ in got)
    assert counts["recess"] > 0


def test_a_lower_level_next_to_the_spot_is_no_recess():
    # a counter top at 0.9 m next to its own basin floor 15 cm lower: spots on the top stay
    got = samples([basin_counter()], n=100)
    xs = [p[0] for _, p, _ in got]
    assert min(xs) < 0.3 and max(xs) > 0.7  # spots right up to the basin on both sides


def grid(position, yaw, footprint=FOOTPRINT):
    """The 3 x 3 points of the footprint: corners, edge midpoints and centre."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    half = np.array(footprint) / 2
    return np.array([position[:2] + R @ (half * (i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1)])


def test_edge_midpoints_are_over_the_surface_too():
    # a table with a 4 cm hole in its middle: corners and centre can miss the hole while an
    # edge midpoint lies over it
    hole = (0.48, 0.52, 0.23, 0.27)
    table_with_hole = merged(rect(0, 0.48, 0, 0.5, 0.75), rect(0.52, 1, 0, 0.5, 0.75),
                             rect(0.48, 0.52, 0, 0.23, 0.75), rect(0.48, 0.52, 0.27, 0.5, 0.75),
                             category="table")
    counts: dict = {}
    got = samples([table_with_hole], n=1000, counts=counts)
    assert counts["edge"] > 0
    for _, p, yaw in got:
        g = grid(p, yaw)
        inside = ((g[:, 0] > hole[0]) & (g[:, 0] < hole[1]) & (g[:, 1] > hole[2])
                  & (g[:, 1] < hole[3]))
        assert not inside.any()


def test_blocked_above_checks_the_footprint_corners():
    p = np.array([0.5, 0.25, 0.75])
    corner_shelf = rect(0.55, 0.7, 0.3, 0.5, 0.95, instance=1)  # over one corner only
    assert not blocked_above(p, [table(), corner_shelf])
    assert blocked_above(p, [table(), corner_shelf], footprint_xy=FOOTPRINT)
    # turned by 90 degrees the corner is at (0.575, 0.32): still under the shelf
    assert blocked_above(p, [table(), corner_shelf], footprint_xy=FOOTPRINT, yaw=math.pi / 2)
    assert not blocked_above(p, [table(), rect(0.7, 0.9, 0.3, 0.5, 0.95, instance=1)],
                             footprint_xy=FOOTPRINT)


# Habitat frame (y up): a rectangle 1 m along x and 0.5 m along z whose normal is +y.
def hab_rect(y):
    verts = [(-0.5, y, -0.25), (-0.5, y, 0.25), (0.5, y, 0.25), (0.5, y, -0.25)]
    return verts, [(0, 1, 2), (0, 2, 3)]


def add_model(objects_dir, model_id, heights, receptacle=None, ply=True):
    folder = objects_dir / model_id[0]
    folder.mkdir(parents=True, exist_ok=True)
    mesh = {"position": [0, 0, 0], "rotation": [1, 0, 0, 0], "scale": [1, 1, 1],
            "mesh_filepath": f"{model_id}.filteredSupportSurface.glb", **(receptacle or {})}
    config = {"up": [0, 1, 0], "front": [0, 0, -1],
              "user_defined": {f"receptacle_mesh_{model_id}": mesh}}
    (folder / f"{model_id}.object_config.json").write_text(json.dumps(config))
    verts, faces = [], []
    for y in heights:
        v, f = hab_rect(y)
        faces += [tuple(i + len(verts) for i in face) for face in f]
        verts += v
    if ply:
        (folder / f"{model_id}.filteredSupportSurface.ply").write_bytes(binary_ply(faces, verts))


def instance(model_id, translation=(0, 0, 0), scale=(1, 1, 1)):
    return {"template_name": model_id, "translation": list(translation),
            "rotation": [1, 0, 0, 0], "non_uniform_scale": list(scale)}


INDEX = ObjectIndex([
    {"id": "aaa", "name": "Table", "main_category": "table"},
    {"id": "bbb", "name": "Shelf", "main_category": "shelves"},
    {"id": "ccc", "name": "Bed", "main_category": "bed"},
])


def test_scene_surfaces(tmp_path):
    add_model(tmp_path, "aaa", [0.75, 1.5])  # the 1.5 m level is out of range
    add_model(tmp_path, "bbb", [0.5])
    add_model(tmp_path, "ccc", [0.5], ply=False)  # HSSD ships no PLY for some models
    add_model(tmp_path, "ddd", [0.5])  # not in objects.csv
    scene = {"object_instances": [
        instance("bbb"), instance("aaa", translation=(2.0, 0.0, -3.0)), instance("ccc"),
        instance("ddd"), instance("unknown_model"),
    ]}
    got = scene_surfaces(scene, tmp_path, INDEX, {"table", "bed"})
    assert [(s.furniture_instance, s.category) for s in got] == [(1, "table")]
    tri = got[0].triangles
    assert tri.shape == (2, 3, 3)
    # habitat (x, y, z) = (2, 0, -3) is world (3, -2, 0); habitat x is world -y
    np.testing.assert_allclose(tri.reshape(-1, 3).min(0), (2.75, -2.5, 0.75))
    np.testing.assert_allclose(tri.reshape(-1, 3).max(0), (3.25, -1.5, 0.75))

    every = scene_surfaces(scene, tmp_path, INDEX, None, z_range=(-math.inf, math.inf))
    assert [(s.furniture_instance, s.category) for s in every] == [
        (0, "shelves"), (1, "table"), (3, "")]
    assert len(every[1].triangles) == 4


def test_support_glb_is_used_when_there_is_no_ply(tmp_path):
    add_model(tmp_path, "ccc", [], receptacle={"position": [0, 0.5, 0]}, ply=False)
    verts, faces = hab_rect(0.0)
    gltf, data = mesh_glb(verts, [i for f in faces for i in f],
                          node={"translation": [0, 0.25, 0]})
    write_glb(tmp_path / "c" / "ccc.filteredSupportSurface.glb", gltf, data)
    got = scene_surfaces({"object_instances": [instance("ccc")]}, tmp_path, INDEX, {"bed"})
    assert [(s.furniture_instance, s.category) for s in got] == [(0, "bed")]
    assert got[0].height() == pytest.approx(0.75)  # node 0.25 + receptacle 0.5
    assert got[0].area() == pytest.approx(0.5)


def write_support_glb(objects_dir, model_id, y):
    verts, faces = hab_rect(y)
    gltf, data = mesh_glb(verts, [i for f in faces for i in f])
    write_glb(objects_dir / model_id[0] / f"{model_id}.filteredSupportSurface.glb", gltf, data)


def test_the_glb_the_config_names_wins_over_the_ply(tmp_path):
    add_model(tmp_path, "aaa", [0.5])  # PLY at 0.5 m
    write_support_glb(tmp_path, "aaa", 0.75)  # the GLB the config names, at 0.75 m
    got = scene_surfaces({"object_instances": [instance("aaa")]}, tmp_path, INDEX, {"table"})
    assert got[0].height() == pytest.approx(0.75)


def test_the_ply_is_used_when_the_config_names_no_support_glb(tmp_path):
    add_model(tmp_path, "aaa", [0.5])
    write_support_glb(tmp_path, "aaa", 0.75)
    config = tmp_path / "a" / "aaa.object_config.json"
    config.write_text(json.dumps({"up": [0, 1, 0], "front": [0, 0, -1]}))
    got = scene_surfaces({"object_instances": [instance("aaa")]}, tmp_path, INDEX, {"table"})
    assert got[0].height() == pytest.approx(0.5)


@pytest.mark.parametrize("scale,kept", [((-1, 1, 1), 2), ((1, 1, -1), 2), ((1, -1, 1), 0)])
def test_mirrored_instances_keep_their_upward_faces(tmp_path, scale, kept):
    add_model(tmp_path, "aaa", [0.75])
    scene = {"object_instances": [instance("aaa", translation=(0, 1.5 * (scale[1] < 0), 0),
                                           scale=scale)]}
    got = scene_surfaces(scene, tmp_path, INDEX, {"table"})
    assert sum(len(s.triangles) for s in got) == kept


def test_receptacle_transform_is_honoured(tmp_path):
    add_model(tmp_path, "aaa", [0.25], receptacle={"position": [0, 0.5, 0], "scale": [2, 1, 1]})
    got = scene_surfaces({"object_instances": [instance("aaa")]}, tmp_path, INDEX, {"table"})
    assert got[0].height() == pytest.approx(0.75)
    assert got[0].area() == pytest.approx(1.0)


def test_unsupported_frames_are_refused(tmp_path):
    add_model(tmp_path, "aaa", [0.75])
    scene = {"translation_origin": "COM", "object_instances": [instance("aaa")]}
    with pytest.raises(ValueError, match="translation_origin"):
        scene_surfaces(scene, tmp_path, INDEX, {"table"})
    config = tmp_path / "a" / "aaa.object_config.json"
    config.write_text(json.dumps({"up": [0, 0, 1]}))
    with pytest.raises(ValueError, match="aaa"):
        scene_surfaces({"object_instances": [instance("aaa")]}, tmp_path, INDEX, {"table"})
