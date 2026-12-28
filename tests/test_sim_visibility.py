"""Visible placements and generated episodes on a pilot HSSD home (laptop: env ``hab``).

  pytest -m sim tests/test_sim_visibility.py

HOMESEEK_HSSD and HOMESEEK_GLASSES point at the HSSD and glasses data folders.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from homeseek.catalog import description, load_catalog
from homeseek.episode import load_episodes, save_episodes
from homeseek.episode_rules import start_ok, valid_move
from homeseek.hssd import ObjectIndex, scene_split
from homeseek.placement import ALLOWED_CATEGORIES, LEVEL_TOL, scene_surfaces

pytestmark = pytest.mark.sim
habitat_sim = pytest.importorskip("habitat_sim")

HSSD = Path(os.environ.get("HOMESEEK_HSSD", "/mnt/work/data/hssd"))
GLASSES = Path(os.environ.get("HOMESEEK_GLASSES", "/mnt/work/data/glasses"))
SCENE = "107734119_175999935"  # the pilot home with the fewest object instances
CATALOG = Path(__file__).parents[1] / "data" / "glasses" / "catalog.json"
N = 5

if not (HSSD / "scenes" / f"{SCENE}.scene_instance.json").exists() or not GLASSES.exists():
    pytest.skip("pilot HSSD home or glasses meshes not found", allow_module_level=True)


@pytest.fixture(scope="module")
def catalog():
    return {m.model_id: m for m in load_catalog(CATALOG)}


@pytest.fixture(scope="module")
def generated(catalog, tmp_path_factory):
    """(episodes as generated, episodes read back from the file, generator stats)."""
    from homeseek.sim.home import Home
    from homeseek.tools.make_episodes import make_episodes

    home = Home(HSSD, SCENE)
    stats: dict = {}
    try:
        episodes = make_episodes(home, SCENE, list(catalog.values()), N, 2,
                                 glasses_dir=GLASSES, stats=stats)
    finally:
        home.close()
    path = tmp_path_factory.mktemp("episodes") / "pilot.jsonl"
    save_episodes(path, episodes)
    return episodes, load_episodes(path), stats


@pytest.fixture(scope="module")
def surfaces():
    scene = json.loads((HSSD / "scenes" / f"{SCENE}.scene_instance.json").read_text())
    index = ObjectIndex.from_csv(HSSD / "semantics" / "objects.csv")
    return scene_surfaces(scene, HSSD / "objects", index, ALLOWED_CATEGORIES)


def owner(position, surfaces):
    """The furniture instance whose support triangles lie under the position, or None."""
    from homeseek.placement import _heights_at

    p = np.asarray(position, dtype=float)
    for s in surfaces:
        z = _heights_at(s.triangles, p[None])[0]
        if (np.abs(z - p[2]) <= LEVEL_TOL).any():
            return s.furniture_instance
    return None


def places(episode):
    """(name, position, yaw) of every object position in the episode, the move included."""
    out = [("target", episode.target.position, episode.target.yaw)]
    out += [(d.instance_id, d.position, d.yaw) for d in episode.distractors]
    if episode.move is not None:
        out.append(("moved", episode.move.new_position, episode.move.new_yaw))
    return out


def test_the_file_reads_back_as_generated(generated):
    episodes, loaded, stats = generated
    assert len(episodes) == N
    assert loaded == episodes
    assert len({e.episode_id for e in loaded}) == N
    assert sum(e.move is not None for e in loaded) == N // 2
    assert stats["episodes"] == N and stats["skipped"] >= 0 and stats["blocked"] >= 0
    for e in loaded:
        assert e.scene_id == SCENE and e.split == scene_split(SCENE) and e.humans == []
        assert 1 <= len(e.distractors) <= 3


def test_every_object_lies_on_a_support_surface(generated, surfaces):
    for e in generated[1]:
        for name, position, _ in places(e):
            assert 0.30 <= position[2] <= 1.20, (e.episode_id, name)
            assert owner(position, surfaces) is not None, (e.episode_id, name)


def test_the_query_tells_the_target_from_its_distractors(generated, catalog):
    for e in generated[1]:
        assert e.query == e.target.description == description(catalog[e.target.model_id])
        assert e.target.category == "glasses"
        for d in e.distractors:
            assert d.description == description(catalog[d.model_id])
            assert d.description != e.target.description
            assert d.category == "glasses"


def overlap(a, b):
    return bool(np.all(a[0][:2] < b[1][:2]) and np.all(b[0][:2] < a[1][:2])
                and a[0][2] < b[1][2] and b[0][2] < a[1][2])


def test_placed_again_in_a_fresh_home_every_object_is_seen(generated, surfaces, catalog):
    """Positions from the file put every pair where the generator did (Review Focus 4), clear of
    each other (1), visible from the start's island (2); moves follow the rules (3)."""
    from homeseek.sim.home import Home
    from homeseek.sim.visibility import move_geodesic, visible_from

    home = Home(HSSD, SCENE)
    try:
        island = home.largest_island()
        for e in generated[1]:
            assert home.navigable((e.start.x, e.start.y))
            assert home.island((e.start.x, e.start.y)) == island
            ids = {}
            for name, position, yaw in places(e)[: 1 + len(e.distractors)]:
                model = (e.target if name == "target"
                         else next(d for d in e.distractors if d.instance_id == name)).model_id
                ids[name] = home.add_glasses(catalog[model], GLASSES, position, yaw)
                np.testing.assert_allclose(home.position(ids[name]), position, atol=1e-5)
            boxes = [home.box(i) for i in ids.values()]
            assert not any(overlap(a, b) for k, a in enumerate(boxes) for b in boxes[k + 1:])
            seen = {}
            for name, position, _ in places(e)[: len(ids)]:
                seen[name] = visible_from(home, ids[name], position, island)
                assert seen[name] is not None, (e.episode_id, name)
                point, yaw = seen[name]
                assert np.hypot(*(np.asarray(position[:2]) - point[:2])) <= 1.0 + 1e-6
                assert home.island(point) == island
            d = home.geodesic((e.start.x, e.start.y), seen["target"][0])
            assert start_ok(d), (e.episode_id, d)
            if e.move is not None:
                home.move(ids["target"], e.move.new_position, e.move.new_yaw)
                after = visible_from(home, ids["target"], e.move.new_position, island)
                assert after is not None, e.episode_id
                g = move_geodesic(home, e.target.position, e.move.new_position, island)
                straight = float(np.linalg.norm(np.subtract(e.move.new_position,
                                                            e.target.position)))
                assert straight >= 3.0 and g >= 3.0, (e.episode_id, straight, g)
                assert valid_move(owner(e.target.position, surfaces),
                                  owner(e.move.new_position, surfaces), g,
                                  straight_m=straight), (e.episode_id, g)
            for i in ids.values():
                home.remove(i)
    finally:
        home.close()


def test_approach_points_are_navigable_and_near(generated):
    from homeseek.sim.home import Home
    from homeseek.sim.visibility import approach_points

    home = Home(HSSD, SCENE)
    try:
        position = generated[1][0].target.position
        points = approach_points(home, position)
        assert points
        for p in points:
            assert home.navigable(p[:2])
            assert math.hypot(p[0] - position[0], p[1] - position[1]) <= 1.0 + 1e-9
        assert len(points) <= 48
    finally:
        home.close()
