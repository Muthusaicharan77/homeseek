"""Home takes the scene's own HSSD eyeglasses out of the world (laptop: env ``hab``).

  pytest -m sim tests/test_sim_scene_glasses.py

Pilot home 104862660_172226844 holds one HSSD eyeglasses model as a scene object; an episode
there would otherwise contain a pair that no episode lists (docs/decisions.md).
"""

import json
import os
from pathlib import Path

import pytest

from homeseek.hssd import ObjectIndex

pytestmark = pytest.mark.sim
habitat_sim = pytest.importorskip("habitat_sim")

HSSD = Path(os.environ.get("HOMESEEK_HSSD", "/mnt/work/data/hssd"))
SCENE = "104862660_172226844"

if not (HSSD / "scenes" / f"{SCENE}.scene_instance.json").exists():
    pytest.skip("pilot HSSD home not found", allow_module_level=True)


def scene_glasses():
    scene = json.loads((HSSD / "scenes" / f"{SCENE}.scene_instance.json").read_text())
    index = ObjectIndex.from_csv(HSSD / "semantics" / "objects.csv")
    return [i for i, o in enumerate(scene["object_instances"])
            if index.category(o["template_name"].rsplit("/", 1)[-1]) == "eyeglasses"]


def test_scene_glasses_are_taken_out_by_default():
    from homeseek.sim.home import Home

    glasses = scene_glasses()
    assert len(glasses) == 1
    home = Home(HSSD, SCENE)
    try:
        assert home.scene_glasses_removed() == 1
        removed = home.removed_instances()
        assert {i: c for i, c in removed.items() if c == "eyeglasses"} == {glasses[0]: "eyeglasses"}
        boxes = home.obstacle_boxes()
        assert glasses[0] not in boxes  # no phantom box
        obj_id = home.scene_object_ids()[glasses[0]]
        with pytest.raises(KeyError):
            home.semantic_id(obj_id)
        assert len(boxes) + len(removed) == len(home.scene_object_ids())
    finally:
        home.close()


def test_scene_glasses_stay_when_asked():
    from homeseek.sim.home import Home

    glasses = scene_glasses()
    home = Home(HSSD, SCENE, remove_scene_glasses=False)
    try:
        assert home.scene_glasses_removed() == 0
        assert "eyeglasses" not in home.removed_instances().values()
        box = home.obstacle_boxes()[glasses[0]]
        assert 0.05 < (box[1] - box[0])[:2].max() < 0.3  # a pair of glasses, not furniture
    finally:
        home.close()
