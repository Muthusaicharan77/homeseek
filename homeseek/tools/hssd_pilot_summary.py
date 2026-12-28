"""Figures of the HSSD pilot homes into results/02_glasses/hssd_pilot.json (laptop, env ``hab``).

  python -m homeseek.tools.hssd_pilot_summary --hssd /mnt/work/data/hssd

Split counts over every scene at the pinned revision (one Hub listing); files and MB (1e6 bytes)
over the union of ``scene_files`` of the pilot homes in ``data/hssd/pilot_scenes.json`` (train,
val and test; the "excluded" homes are left out), taken from the files on disk; object
instances per home from the scene file, loaded objects from habitat-sim with the doors in place.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from homeseek.hssd import HSSD_REVISION, list_scene_ids, scene_files, scene_split


def local_files(root: Path) -> list[str]:
    """Paths under ``root`` relative to it, without the Hub's ``.cache`` folder."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and ".cache" not in p.relative_to(root).parts)


def main() -> None:
    import habitat_sim

    from homeseek.sim.home import Home

    ap = argparse.ArgumentParser()
    ap.add_argument("--hssd", type=Path, required=True)
    ap.add_argument("--homes", type=Path, default=Path("data/hssd/pilot_scenes.json"))
    ap.add_argument("--out", type=Path, default=Path("results/02_glasses/hssd_pilot.json"))
    a = ap.parse_args()
    pilot = json.loads(a.homes.read_text())
    splits = Counter(scene_split(s) for s in list_scene_ids())
    files = local_files(a.hssd)
    want: set = set()
    homes = []
    for split in ("train", "val", "test"):
        for scene_id in pilot[split]:
            scene = json.loads((a.hssd / "scenes" / f"{scene_id}.scene_instance.json")
                               .read_text())
            want.update(scene_files(files, scene, scene_id))
            home = Home(a.hssd, scene_id, open_doors=False)
            try:
                loaded = len(home.scene_object_ids())
                articulated = home._sim.get_articulated_object_manager().get_num_objects()
            finally:
                home.close()
            homes.append({"scene_id": scene_id, "split": split,
                          "object_instances": len(scene.get("object_instances", [])),
                          "objects_loaded": loaded, "articulated_instances": articulated})
            print(homes[-1], flush=True)
    csv_path = a.hssd / "semantics" / "objects.csv"
    with csv_path.open(newline="", encoding="utf-8") as f:
        models = sum(1 for _ in csv.DictReader(f))
    a.out.write_text(json.dumps({
        "source": "homeseek.tools.hssd_pilot_summary on the laptop: split counts from "
                  "homeseek.hssd.list_scene_ids + scene_split; files and MB (1e6 bytes) over "
                  "the union of homeseek.hssd.scene_files of the pilot homes in "
                  "data/hssd/pilot_scenes.json (excluded homes left out), files on disk; "
                  "objects_loaded from habitat-sim with the doors in place",
        "hssd_revision": HSSD_REVISION, "habitat_sim_version": habitat_sim.__version__,
        "scenes": sum(splits.values()),
        "split_scenes": {k: splits[k] for k in ("train", "val", "test")},
        "pilot_files": len(want),
        "pilot_mb": round(sum((a.hssd / f).stat().st_size for f in want) / 1e6, 1),
        "objects_csv_models": models,
        "objects_csv_mb": round(csv_path.stat().st_size / 1e6, 1),
        "homes": homes}, indent=1) + "\n")


if __name__ == "__main__":
    main()
