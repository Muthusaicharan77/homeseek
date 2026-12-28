"""Check sampled placements against what habitat-sim draws (env ``hab``, needs a GPU or iGPU).

  python -m homeseek.tools.surface_check --data /mnt/work/data/hssd

A depth camera looks straight down from HEIGHT above each sampled position. The depth equals
HEIGHT if the surface is where we say it is, is smaller if something lies on or over it, and is
larger if there is nothing at that height (a frame or transform mistake).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from homeseek.geometry import world_to_habitat
from homeseek.hssd import DATASET_CONFIG, HSSD_REVISION, ObjectIndex
from homeseek.placement import sample_placement, scene_surfaces
from homeseek.sim.home import gpu_device_id
from homeseek.tools.surface_summary import CATEGORIES, FOOTPRINT

HEIGHT = 0.4  # m
TOL = 0.01  # m
PER_SURFACE = 3


def check_home(data: Path, scene_id: str, index: ObjectIndex) -> dict:
    import habitat_sim
    import quaternion

    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_dataset_config_file = str(data / DATASET_CONFIG)
    cfg.scene_id = scene_id
    cfg.enable_physics = False
    cfg.gpu_device_id = gpu_device_id()
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid, spec.sensor_type = "depth", habitat_sim.SensorType.DEPTH
    spec.resolution, spec.hfov, spec.position = [65, 65], 20.0, [0.0, 0.0, 0.0]
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [spec]
    scene = json.loads((data / "scenes" / f"{scene_id}.scene_instance.json").read_text())
    surfaces = scene_surfaces(scene, data / "objects", index, CATEGORIES)
    rng = random.Random(0)
    down = quaternion.quaternion(math.cos(math.pi / 4), -math.sin(math.pi / 4), 0, 0)
    above = []  # HEIGHT - depth: how far over the sampled position the first thing seen is
    sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
    try:
        for surface in surfaces:
            for _ in range(PER_SURFACE):
                got = sample_placement([surface], FOOTPRINT, rng)
                if got is None:
                    break
                state = habitat_sim.AgentState()
                state.position = world_to_habitat(got[1]) + np.array([0.0, HEIGHT, 0.0])
                state.rotation = down
                sim.get_agent(0).set_state(state)
                depth = sim.get_sensor_observations()["depth"]
                above.append(HEIGHT - float(depth[32, 32]))
    finally:
        sim.close()
    a = np.array(above)
    return {"samples": len(a), "at_surface": int((np.abs(a) < TOL).sum()),
            "something_above": int((a >= TOL).sum()), "nothing_there": int((a <= -TOL).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--homes", type=Path, default=Path("data/hssd/pilot_scenes.json"))
    ap.add_argument("--out", type=Path, default=Path("results/02_glasses/surface_check.json"))
    a = ap.parse_args()
    index = ObjectIndex.from_csv(a.data / "semantics" / "objects.csv")
    pilot = json.loads(a.homes.read_text())
    homes = {s: check_home(a.data, s, index)
             for split in ("train", "val", "test") for s in pilot[split]}
    total = {k: sum(h[k] for h in homes.values()) for k in next(iter(homes.values()))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"hssd_revision": HSSD_REVISION, "height_m": HEIGHT,
                                 "tolerance_m": TOL, "total": total, "homes": homes},
                                indent=1) + "\n")
    print(total)


if __name__ == "__main__":
    main()
