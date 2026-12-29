"""Navmesh islands of the pilot homes with their doors closed and taken out (env ``hab``).

  python -m homeseek.tools.navmesh_islands --hssd /mnt/work/data/hssd

Writes ``results/02_glasses/navmesh_islands.json``: per home the number of islands, the area of
the largest and the total navigable area (m2), once with the scene's doors in place and once
with them taken out (``Home(open_doors=True)``, the default), and once without any scene
object (``no_objects``: the stage alone, to show whether furniture splits the floor). Each row
also gives the height (world z) of the largest island and the flat scene objects that lie on the
floor (``floor_objects``: box at most 5 cm high, top below 10 cm, over 1 m2): in some HSSD homes
floor tiles, decking or paving are scene objects, and there the stage alone has less floor than
the home with its objects (docs/problems.md).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from homeseek.sim.home import AGENT_HEIGHT, AGENT_RADIUS


def islands(home) -> dict:
    pf = home._sim.pathfinder
    areas = sorted((pf.island_area(i) for i in range(pf.num_islands)), reverse=True)
    rng = random.Random(0)
    z = [home.random_navigable(rng, home.largest_island())[2] for _ in range(200)]
    return {"islands": len(areas), "largest_m2": round(areas[0], 1),
            "total_m2": round(sum(areas), 1),
            "largest_z_m": round(float(np.median(z)), 2)}


def floor_objects(home) -> dict:
    """Flat scene objects lying on the floor: their count and the area of their boxes."""
    flat = [b for b in home.obstacle_boxes().values()
            if b[1][2] - b[0][2] <= 0.05 and b[1][2] < 0.10
            and (b[1][0] - b[0][0]) * (b[1][1] - b[0][1]) > 1.0]
    return {"count": len(flat),
            "box_m2": round(float(sum((b[1][0] - b[0][0]) * (b[1][1] - b[0][1])
                                      for b in flat)), 1)}


def bare_floor(home) -> dict:
    """Islands of the navmesh rebuilt without scene objects."""
    import habitat_sim

    ns = habitat_sim.NavMeshSettings()
    ns.set_defaults()
    ns.agent_radius, ns.agent_height = AGENT_RADIUS, AGENT_HEIGHT
    ns.include_static_objects = False
    home._sim.recompute_navmesh(home._sim.pathfinder, ns)
    return islands(home)


def main() -> None:
    from homeseek.sim.home import Home

    ap = argparse.ArgumentParser()
    ap.add_argument("--hssd", type=Path, required=True)
    ap.add_argument("--homes", type=Path, default=Path("data/hssd/pilot_scenes.json"))
    ap.add_argument("--out", type=Path, default=Path("results/02_glasses/navmesh_islands.json"))
    a = ap.parse_args()
    pilot = json.loads(a.homes.read_text())
    rows = {}
    for split in ("train", "val", "test"):
        for scene_id in pilot[split]:
            row = {"split": split}
            for key, open_doors in (("doors_closed", False), ("doors_open", True)):
                home = Home(a.hssd, scene_id, open_doors=open_doors)
                try:
                    row[key] = islands(home)
                    if open_doors:
                        row["doors"] = home.doors_removed()
                        row["floor_objects"] = floor_objects(home)
                        row["no_objects"] = bare_floor(home)
                finally:
                    home.close()
            rows[scene_id] = row
            print(scene_id, row, flush=True)
    a.out.write_text(json.dumps({"homes": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
