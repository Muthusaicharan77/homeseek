"""Count the support surfaces of the pilot homes into results/02_glasses/surfaces.json.

  python -m homeseek.tools.surface_summary --data /mnt/work/data/hssd

A surface is usable if a glasses footprint can be sampled on it with nothing over it
(``blocked_above``); furniture and clutter in the way are not checked here.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from homeseek.hssd import HSSD_REVISION, ObjectIndex
from homeseek.placement import blocked_above, sample_placement, scene_surfaces

CATEGORIES = {"table", "chest_of_drawers", "couch", "bed", "counter", "stand", "sink",
              "cabinet", "bench"}
FOOTPRINT = (0.14, 0.15)  # m, width x depth of a pair of glasses with open temples
MIN_USABLE = 3


def usable(surface, everything, rng, tries: int = 20) -> bool:
    for _ in range(tries):
        got = sample_placement([surface], FOOTPRINT, rng)
        if got is None:
            return False
        if not blocked_above(got[1], everything):
            return True
    return False


def summarise(scene: dict, objects_dir: Path, index: ObjectIndex) -> dict:
    surfaces = scene_surfaces(scene, objects_dir, index, CATEGORIES)
    everything = scene_surfaces(scene, objects_dir, index, None, (-math.inf, math.inf))
    rng = random.Random(0)
    categories: dict = {}
    for s in surfaces:
        row = categories.setdefault(s.category, {"count": 0, "usable": 0, "area_m2": 0.0})
        row["count"] += 1
        row["usable"] += usable(s, everything, rng)
        row["area_m2"] += s.area()
    for row in categories.values():
        row["area_m2"] = round(row["area_m2"], 2)

    # instances of allowed categories whose model has no support-surface mesh at all
    no_mesh: dict = {}
    have = {p.name.split(".")[0] for ext in ("ply", "glb")
            for p in objects_dir.rglob(f"*.filteredSupportSurface.{ext}")}
    for instance in scene["object_instances"]:
        model_id = instance["template_name"]
        category = index.category(model_id)
        if category in CATEGORIES and model_id not in have:
            no_mesh[category] = no_mesh.get(category, 0) + 1
    return {
        "usable": sum(r["usable"] for r in categories.values()),
        "categories": dict(sorted(categories.items())),
        "instances_without_mesh": dict(sorted(no_mesh.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--homes", type=Path, default=Path("data/hssd/pilot_scenes.json"))
    ap.add_argument("--out", type=Path, default=Path("results/02_glasses/surfaces.json"))
    a = ap.parse_args()
    index = ObjectIndex.from_csv(a.data / "semantics" / "objects.csv")
    pilot = json.loads(a.homes.read_text())
    homes = {}
    for split in ("train", "val", "test"):
        for scene_id in pilot[split]:
            path = a.data / "scenes" / f"{scene_id}.scene_instance.json"
            row = summarise(json.loads(path.read_text()), a.data / "objects", index)
            homes[scene_id] = {"split": split, **row}
            print(scene_id, split, "usable", row["usable"],
                  "few" if row["usable"] < MIN_USABLE else "", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "hssd_revision": HSSD_REVISION, "footprint_m": FOOTPRINT, "z_range_m": [0.30, 1.20],
        "categories_allowed": sorted(CATEGORIES), "homes": homes}, indent=1) + "\n")


if __name__ == "__main__":
    main()
