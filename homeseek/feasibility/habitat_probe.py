"""Habitat-sim + HSSD probe: scene load time and RGB-D frame rate.

  python -m homeseek.feasibility.habitat_probe download --out DIR      (Kaggle base Python)
  python -m homeseek.feasibility.habitat_probe measure --data DIR      (habitat conda env)

``download`` fetches one HSSD scene (its stage, its objects and the dataset config) (hssd/hssd-hab is
not gated; an HF_TOKEN is used if one is set). ``measure`` loads it, renders RGB + depth for ``--steps`` agent steps at
640x480 and at 256x256, and prints one METRICS line.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

from homeseek.feasibility import emit, hf_token, python_version

REPO = "hssd/hssd-hab"
# Dataset commit the scene sizes were computed on (2026-12-27).
REVISION = "4369cb9876214c7fbebcf552eb532380e4d287e4"
# Smallest scene of the 168 in scenes/ by download size (stage + its objects): about 15 MB,
# 61 object instances of 38 models, no articulated objects. See docs/decisions.md.
SCENE = "107734119_175999932"
DATASET_CONFIG = "hssd-hab.scene_dataset_config.json"
NVIDIA_EGL = Path("/usr/local/nvidia/lib64/libEGL_nvidia.so.0")  # Kaggle


def scene_files(all_files: list[str], scene: dict[str, Any], scene_id: str) -> list[str]:
    """Files needed to load one scene: configs, scene json, stage and every object model."""
    stage = scene["stage_instance"]["template_name"]  # "stages/<id>"
    names = {o["template_name"] for o in scene.get("object_instances", [])}
    want = [DATASET_CONFIG, "semantics/hssd-hab_semantic_lexicon.json",
            f"scenes/{scene_id}.scene_instance.json"]
    want += [f for f in all_files if f.startswith(stage + ".")]
    for f in all_files:
        if not f.startswith("objects/"):
            continue
        base = f.rsplit("/", 1)[-1]
        parts = f.split("/")
        if base.split(".")[0] in names or any(p in names for p in parts[1:-1]):
            want.append(f)
    return sorted(set(want))


def download(out: Path, scene_id: str = SCENE) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    token = hf_token()
    t0 = time.time()
    path = hf_hub_download(REPO, f"scenes/{scene_id}.scene_instance.json",
                           repo_type="dataset", revision=REVISION, token=token)
    scene = json.loads(Path(path).read_text())
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION, token=token)
    want = scene_files(files, scene, scene_id)
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=str(out),
                      allow_patterns=want, token=token, max_workers=8)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    info = {"hssd_scene": scene_id, "hssd_revision": REVISION, "hssd_files": len(want),
            "hssd_download_mb": round(size / 1e6, 1),
            "hssd_object_instances": len(scene.get("object_instances", [])),
            "hssd_download_s": round(time.time() - t0, 1)}
    (out / "scene_info.json").write_text(json.dumps(info))
    return info


def setup_gpu_egl() -> None:
    """Register the NVIDIA EGL vendor library (Kaggle only registers Mesa's)."""
    if "__EGL_VENDOR_LIBRARY_FILENAMES" in os.environ or not NVIDIA_EGL.exists():
        return
    icd = Path("/tmp/10_nvidia_egl.json")
    icd.write_text(json.dumps({"file_format_version": "1.0.0",
                               "ICD": {"library_path": str(NVIDIA_EGL)}}))
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)


def make_sim(data: Path, width: int, height: int, scene_id: str = SCENE, depth_only=False):
    """A Simulator on the downloaded scene with RGB and/or depth sensors at width x height."""
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_dataset_config_file = str(data / DATASET_CONFIG)
    sim_cfg.scene_id = scene_id
    sim_cfg.enable_physics = False
    # CUDA device 0 on NVIDIA (Kaggle); -1 lets EGL pick the device on AMD/Intel (laptop), where
    # asking for a CUDA device fails with "unable to find CUDA device 0".
    sim_cfg.gpu_device_id = 0 if NVIDIA_EGL.exists() else -1
    specs = []
    kinds = [("depth", habitat_sim.SensorType.DEPTH)]
    if not depth_only:
        kinds.insert(0, ("rgb", habitat_sim.SensorType.COLOR))
    for uuid, kind in kinds:
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type = uuid, kind
        s.resolution = [height, width]
        s.position = [0.0, 1.25, 0.0]
        s.hfov = 79.0
        specs.append(s)
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = specs
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent]))


def place_agent(sim, seed: int = 0) -> float:
    """Build a navmesh (static objects included) and put the agent on it; returns seconds."""
    import habitat_sim

    t0 = time.time()
    ns = habitat_sim.NavMeshSettings()
    ns.set_defaults()
    ns.include_static_objects = True
    if not sim.recompute_navmesh(sim.pathfinder, ns):
        raise RuntimeError("navmesh build failed")
    sim.pathfinder.seed(seed)
    state = habitat_sim.AgentState()
    state.position = sim.pathfinder.get_random_navigable_point()
    sim.get_agent(0).set_state(state)
    return time.time() - t0


def random_actions(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [rng.choice(["move_forward", "move_forward", "turn_left", "turn_right"])
            for _ in range(n)]


def run_fps(sim, steps: int) -> dict[str, float]:
    import numpy as np

    for a in random_actions(10, seed=1):  # warm-up
        sim.step(a)
    depth_ok, rgb_std = 0.0, 0.0
    t0 = time.time()
    for i, a in enumerate(random_actions(steps)):
        obs = sim.step(a)
        if i % 50 == 0:
            d = obs["depth"]
            depth_ok += float(np.mean((d > 0) & np.isfinite(d)))
            rgb_std += float(np.std(obs["rgb"][..., :3]))
    dt = time.time() - t0
    n = (steps + 49) // 50
    return {"fps": steps / dt, "depth_valid_frac": depth_ok / n, "rgb_std": rgb_std / n}


def measure(data: Path, steps: int) -> dict[str, Any]:
    setup_gpu_egl()
    import habitat_sim

    info = json.loads((data / "scene_info.json").read_text())
    out = {"habitat_version": habitat_sim.__version__,
           "habitat_env_python": python_version()}
    for w, h, key in ((640, 480, "rgbd_fps_640x480"), (256, 256, "rgbd_fps_256x256")):
        t0 = time.time()
        sim = make_sim(data, w, h)
        load_s = time.time() - t0
        try:
            n_obj = sim.get_rigid_object_manager().get_num_objects()
            if n_obj != info["hssd_object_instances"]:
                raise RuntimeError("loaded {} objects, scene has {}".format(
                    n_obj, info["hssd_object_instances"]))
            nav_s = place_agent(sim)
            r = run_fps(sim, steps)
        finally:
            sim.close()
        if r["depth_valid_frac"] < 0.5 or r["rgb_std"] < 2.0:
            raise RuntimeError(f"frames look empty at {w}x{h}: {r}")
        out[key] = round(r["fps"], 1)
        if w == 640:  # the first load is the cold one
            out["hssd_scene_load_s"] = round(load_s, 2)
            out["navmesh_s"] = round(nav_s, 2)
            out["hssd_objects_loaded"] = n_obj
        else:
            out["hssd_scene_reload_s"] = round(load_s, 2)
        out[f"depth_valid_frac_{w}"] = round(r["depth_valid_frac"], 3)
    out.update(info)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("measure")
    m.add_argument("--data", type=Path, required=True)
    m.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    if a.cmd == "download":
        a.out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(download(a.out)), flush=True)
    else:
        emit(measure(a.data, a.steps))


if __name__ == "__main__":
    main()
