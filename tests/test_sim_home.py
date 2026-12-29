"""Home on a pilot HSSD home (laptop: env ``hab``, data under /mnt/work/data).

  pytest -m sim tests/test_sim_home.py

HOMESEEK_HSSD and HOMESEEK_GLASSES point at the HSSD and glasses data folders.
"""

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pytest

from homeseek.catalog import load_catalog
from homeseek.episode import Pose2D
from homeseek.hssd import ObjectIndex
from homeseek.placement import sample_placement, scene_surfaces

pytestmark = pytest.mark.sim
habitat_sim = pytest.importorskip("habitat_sim")

HSSD = Path(os.environ.get("HOMESEEK_HSSD", "/mnt/work/data/hssd"))
GLASSES = Path(os.environ.get("HOMESEEK_GLASSES", "/mnt/work/data/glasses"))
SCENE = "107734119_175999935"  # the pilot home with the fewest object instances (158)
CATALOG = Path(__file__).parents[1] / "data" / "glasses" / "catalog.json"
MIN_PX = 30

if not (HSSD / "scenes" / f"{SCENE}.scene_instance.json").exists() or not GLASSES.exists():
    pytest.skip("pilot HSSD home or glasses meshes not found", allow_module_level=True)


@pytest.fixture(scope="module")
def home():
    from homeseek.sim.home import Home

    h = Home(HSSD, SCENE)
    yield h
    h.close()


@pytest.fixture(scope="module")
def tables():
    scene = json.loads((HSSD / "scenes" / f"{SCENE}.scene_instance.json").read_text())
    index = ObjectIndex.from_csv(HSSD / "semantics" / "objects.csv")
    return scene, scene_surfaces(scene, HSSD / "objects", index, {"table"})


@pytest.fixture(scope="module")
def glasses():
    return next(m for m in load_catalog(CATALOG) if m.source == "hssd")


def view_from(home, position, obj_id, radius=1.0):
    """The navigable pose `radius` from the position, facing it, that sees most of obj_id."""
    best = (0, None)
    for k in range(16):
        a = 2 * math.pi * k / 16
        xy = position[:2] + radius * np.array([math.cos(a), math.sin(a)])
        if not home.navigable(xy):
            continue
        pose = Pose2D(float(xy[0]), float(xy[1]), a + math.pi)
        px = int((home.render(pose)["semantic"] == home.semantic_id(obj_id)).sum())
        best = max(best, (px, pose), key=lambda b: b[0])
    return best


def placed(home, tables, glasses, rng):
    """(object id, position, yaw, pixels, pose) of glasses on a table seen from 1 m."""
    surfaces = tables[1]
    boxes = home.obstacle_boxes()
    for _ in range(50):
        got = sample_placement(surfaces, (0.14, 0.15), rng)
        assert got is not None
        i, position, yaw = got
        own = surfaces[i].furniture_instance
        others = [b for j, b in boxes.items() if j != own]
        got = sample_placement([surfaces[i]], (0.14, 0.15), rng, obstacles=others)
        if got is None:
            continue
        _, position, yaw = got
        obj = home.add_glasses(glasses, GLASSES, position, yaw)
        px, pose = view_from(home, position, obj)
        if px >= MIN_PX:
            return obj, position, yaw, px, pose
        home.remove(obj)
    pytest.fail("no table placement seen from 1 m")


def test_frames_have_the_promised_types(home):
    p = home.random_navigable(random.Random(1))
    obs = home.render(Pose2D(float(p[0]), float(p[1]), 0.3))
    assert obs["rgb"].shape == (480, 640, 3) and obs["rgb"].dtype == np.uint8
    assert obs["depth"].shape == (480, 640) and obs["depth"].dtype == np.float32
    assert obs["semantic"].shape == (480, 640) and obs["semantic"].dtype == np.int32
    assert not np.isnan(obs["depth"]).any()
    assert 0.0 <= obs["depth"].min() and obs["depth"].max() < 30.0  # metres
    assert obs["rgb"].std() > 2.0


def test_obstacle_boxes_follow_the_scene_instances(home, tables):
    scene, surfaces = tables
    boxes, removed = home.obstacle_boxes(), home.removed_instances()
    assert surfaces and removed
    # every instance either has its box or was taken out of the world, never both
    assert set(boxes) | set(removed) == set(range(len(scene["object_instances"])))
    assert not set(boxes) & set(removed)
    assert all(b.shape == (2, 3) and np.all(b[0] <= b[1]) for b in boxes.values())
    for s in surfaces:  # each table box holds its own support surface
        box = boxes[s.furniture_instance]
        points = s.triangles.reshape(-1, 3)
        assert np.all(points >= box[0] - 0.02) and np.all(points <= box[1] + 0.02)


def test_glasses_on_a_table_are_seen_moved_and_read_back(home, tables, glasses):
    rng = random.Random(0)
    obj, position, yaw, px, pose = placed(home, tables, glasses, rng)
    sid = home.semantic_id(obj)
    try:
        assert px >= MIN_PX
        # world -> habitat -> world: the object is where it was put (Review Focus 4)
        np.testing.assert_allclose(home.position(obj), position, atol=1e-5)
        assert math.remainder(home.yaw(obj) - yaw, 2 * math.pi) == pytest.approx(0, abs=1e-5)
        box = home.box(obj)
        assert box[0][2] == pytest.approx(position[2], abs=1e-4)  # resting on the surface
        np.testing.assert_allclose((box[0][:2] + box[1][:2]) / 2, position[:2], atol=1e-4)
        assert 0.10 < np.ptp(box[:, :2], axis=0).max() < 0.25
        assert all(not np.array_equal(b, box) for b in home.obstacle_boxes().values())

        before = home.render(pose)["semantic"] == home.semantic_id(obj)
        target = position
        for _ in range(50):  # somewhere else on a table
            got = sample_placement(tables[1], (0.14, 0.15), rng)
            if np.linalg.norm(got[1][:2] - position[:2]) > 0.3:
                target = got[1]
                break
        home.move(obj, target, 0.5)
        np.testing.assert_allclose(home.position(obj), target, atol=1e-5)
        after = home.render(pose)["semantic"] == home.semantic_id(obj)
        assert not np.array_equal(before, after)
    finally:
        home.remove(obj)
    assert not (home.render(pose)["semantic"] == sid).any()


def test_semantic_ids_are_unique(home, glasses):
    p = home.random_navigable(random.Random(2))
    a = home.add_glasses(glasses, GLASSES, p, 0.0)
    b = home.add_glasses(glasses, GLASSES, p + np.array([0.5, 0.0, 0.0]), 0.0)
    try:
        assert home.semantic_id(a) != home.semantic_id(b)
        assert home.semantic_id(a) not in home.scene_semantic_ids()
    finally:
        home.remove(a)
        home.remove(b)


def test_geodesic_between_points_on_one_island(home):
    rng = random.Random(3)
    a = home.random_navigable(rng)
    for _ in range(100):
        b = home.random_navigable(rng)
        if home.island(b) == home.island(a) and np.linalg.norm(b[:2] - a[:2]) > 1.0:
            break
    d = home.geodesic(a[:2], b[:2])
    assert math.isfinite(d) and d >= np.linalg.norm(b[:2] - a[:2]) - 1e-3
    assert home.navigable(a[:2]) and home.snap(a[:2]) is not None
    np.testing.assert_allclose(home.snap(a[:2])[:2], a[:2], atol=0.05)
    assert home.geodesic(a[:2], np.array([1000.0, 1000.0])) == math.inf


def test_every_catalogue_model_sits_on_the_table(home, tables, glasses):
    """No pair sinks into the table or hovers: each is seen where the first one was."""
    obj, position, yaw, _, pose = placed(home, tables, glasses, random.Random(4))
    home.remove(obj)
    hidden = []
    for m in load_catalog(CATALOG):
        obj = home.add_glasses(m, GLASSES, position, yaw)
        try:
            if (home.render(pose)["semantic"] == home.semantic_id(obj)).sum() < MIN_PX:
                hidden.append(m.model_id)
        finally:
            home.remove(obj)
    assert hidden == []


def drawn_points(home, obj, pose):
    """World points of the pixels showing obj, from the rendered depth and the camera pose."""
    from homeseek.geometry import Intrinsics, backproject, cam_to_world

    obs = home.render(pose)
    c = home.camera
    K = Intrinsics.from_hfov(c.hfov, c.width, c.height_px)
    points, pixels = backproject(obs["depth"], K, max_range=10.0)
    mine = obs["semantic"][pixels[:, 0], pixels[:, 1]] == home.semantic_id(obj)
    return cam_to_world(points[mine].astype(float), home.camera_matrix(pose))


def test_the_glasses_are_drawn_where_the_wrapper_says(home, tables, glasses):
    """Back-projected semantic pixels lie in box(obj) and reach down to the surface: catches a
    mesh Habitat draws shifted, sunk or hovering (Review Focus 4)."""
    tol = 0.01
    # the HSSD pair, a pinned diagonal model and the ones that sank before the COM fix
    sank = ("3b69e3eaef614f76aaeb52ca451eeeb2", "a9de4519ecf84395a16f0852fbc1f058",
            "97ee5b77987b47d79e474d0668dabe54", "d35bd3291ea5409db09c8bd6ab7acc4f")
    for m in [glasses, *[g for g in load_catalog(CATALOG) if g.model_id in sank]]:
        obj, position, _, _, pose = placed(home, tables, m, random.Random(7))
        try:
            world = drawn_points(home, obj, pose)
            box = home.box(obj)
            assert len(world) >= MIN_PX
            assert np.all(world >= box[0] - tol) and np.all(world <= box[1] + tol), m.model_id
            assert world[:, 2].min() == pytest.approx(position[2], abs=tol), m.model_id
        finally:
            home.remove(obj)


def test_a_shifted_mesh_would_be_caught(home, tables, glasses):
    """The check above fails when the drawn pair is 2 cm off what the wrapper believes."""
    obj, position, yaw, _, pose = placed(home, tables, glasses, random.Random(7))
    try:
        home.move(obj, position + np.array([0.0, 0.0, 0.02]), yaw)  # drawn 2 cm higher
        world = drawn_points(home, obj, pose)
        assert world[:, 2].min() > position[2] + 0.015
    finally:
        home.remove(obj)


def test_doors_are_taken_out(home, tables):
    """Closed doors would split the home into rooms (docs/decisions.md)."""
    scene = tables[0]
    index = ObjectIndex.from_csv(HSSD / "semantics" / "objects.csv")
    doors = [o for o in scene["object_instances"]
             if index.category(o["template_name"].rsplit("/", 1)[-1]) == "door"]
    assert doors and home.doors_removed() == len(doors)
    removed = home.removed_instances()
    assert sorted(removed) == [i for i, o in enumerate(scene["object_instances"]) if o in doors]
    assert set(removed.values()) == {"door"}
    for i in removed:  # no phantom box, no object left in the world
        assert i not in home.obstacle_boxes()
        with pytest.raises(KeyError):
            home.box(home.scene_object_ids()[i])
    assert len(home.scene_semantic_ids()) <= len(scene["object_instances"]) - len(doors) + 1


def test_glasses_alone_in_an_empty_world_cover_at_least_the_scene_pixels(home, tables,
                                                                          glasses):
    """Task 6's occlusion ground truth: the same pair at the same pose in the empty world
    ("NONE") shows at least as many pixels as in the home, where furniture can hide it."""
    from homeseek.sim.home import Home

    obj, position, yaw, _, pose = placed(home, tables, glasses, random.Random(11))
    z = home.snap((pose.x, pose.y))[2]
    alone = Home(HSSD, "NONE")
    try:
        other = alone.add_glasses(glasses, GLASSES, position, yaw)
        sem = alone.render(pose, floor_z=z)["semantic"]
        alone_px = int((sem == alone.semantic_id(other)).sum())
        mine = home.render(pose, floor_z=z)["semantic"] == home.semantic_id(obj)
        assert alone_px >= int(mine.sum()) >= MIN_PX
        both = (sem == alone.semantic_id(other)) & mine
        assert both.sum() >= 0.9 * mine.sum()  # drawn at the same pixels
    finally:
        alone.close()
        home.remove(obj)


def test_scene_object_ids_follow_the_instances_and_take_new_semantic_ids(home):
    ids = home.scene_object_ids()
    assert len(ids) == len(home.obstacle_boxes()) + len(home.removed_instances())
    old = home.semantic_id(ids[0])
    home.set_semantic_id(ids[0], 20_000)
    try:
        assert home.semantic_id(ids[0]) == 20_000
    finally:
        home.set_semantic_id(ids[0], old)
