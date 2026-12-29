"""Render the glasses detection-at-distance set (plan 2, Task 6; laptop, env ``hab``).

  python -m homeseek.tools.render_detection_set --hssd /mnt/work/data/hssd \\
      --glasses /mnt/work/data/glasses --out /mnt/work/data/detection

For every pilot episode the target and its look-alikes are placed as in the episode (first
place; a moved target is not re-rendered at its second place) and the target is seen once per
distance bin (``homeseek.detection_eval.BINS``, horizontal camera-to-target distance) from a
navigable point on the home's largest island, the robot yawed to face it with a random offset of
up to 15 degrees. Up to ``TRIES`` points are drawn per bin; the first whose view shows the target
with at least 40 pixels, not cut by the image border, is kept, else the drawn view with the most
target pixels (flagged ``truncated`` / low pixel by its numbers), else none.

Ground truth comes from the semantic image: the target's box and visible pixels, ``truncated``
(box touching the border) and ``occluded_frac`` (1 - visible / pixels when the pair is rendered
alone in an empty world from the same pose). Look-alikes in view, and any eyeglasses that are
part of the HSSD scene itself, are listed as ``distractors``.

Negative views (no glasses placed) come from random navigable poses on the same island with a
random yaw, one per two positives of the home; a pose that shows any of the scene's own
eyeglasses is drawn again. Writes ``<out>/images/<id>.png`` and ``<out>/records.jsonl``; nothing
here is committed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from homeseek.catalog import load_catalog
from homeseek.detection_eval import (
    BINS,
    MIN_PX,
    bin_label,
    is_truncated,
    mask_box,
    negatives_needed,
    occluded_fraction,
)
from homeseek.episode import Pose2D, load_episodes

SEED = 6
TRIES = 40  # view points drawn per bin
SNAP_MAX_M = 0.1
YAW_JITTER = math.radians(15.0)
NEG_TRIES = 20
SCENE_GLASSES_SEMANTIC = 20_000  # semantic ids given to the scene's own eyeglasses


def _attrs(model) -> dict:
    a = model.attributes
    return {"lens": a["lens"], "frame": a["frame"], "frame_colour": a["frame_colour"],
            "shape": a["shape"], "source": model.source.split(":")[0]}


def _seen(semantic: np.ndarray, sid: int) -> tuple:
    mask = semantic == sid
    return int(mask.sum()), mask_box(mask)


class _Renderer:
    def __init__(self, home: Any, alone: Any, catalog: dict, glasses_dir: Path, out: Path,
                 hssd_glasses: set):
        self.home, self.alone, self.catalog = home, alone, catalog
        self.glasses_dir, self.out = glasses_dir, out
        self.island = home.largest_island()
        cam = home.camera
        self.size = (cam.width, cam.height_px)
        self.scene_glasses = self._mark_scene_glasses(hssd_glasses)

    def _mark_scene_glasses(self, hssd_glasses: set) -> list:
        """Give the scene's own eyeglasses unique semantic ids; returns [(sid, model id)]."""
        h = self.home
        scene = json.loads((Path(h.data_dir) / "scenes" / f"{h.scene_id}.scene_instance.json")
                           .read_text())
        marked = []
        removed = h.removed_instances()  # Home takes them out by default since d7f7d47's set
        for i, (obj_id, inst) in enumerate(zip(h.scene_object_ids(), scene["object_instances"])):
            model_id = inst["template_name"].rsplit("/", 1)[-1]
            if model_id in hssd_glasses and i not in removed:
                sid = SCENE_GLASSES_SEMANTIC + len(marked)
                h.set_semantic_id(obj_id, sid)
                marked.append((sid, model_id))
        return marked

    def _candidate(self, target: np.ndarray, lo: float, hi: float, rng: random.Random):
        """A navigable point on the island at a horizontal distance in [lo, hi), or None."""
        d, a = rng.uniform(lo, hi), rng.uniform(0.0, 2 * math.pi)
        xy = target[:2] + d * np.array([math.cos(a), math.sin(a)])
        p = self.home.snap(xy)
        if p is None or np.hypot(*(p[:2] - xy)) >= SNAP_MAX_M:
            return None
        if self.home.island(p) != self.island:
            return None
        dist = float(np.hypot(*(p[:2] - target[:2])))
        return (p, dist) if lo <= dist < hi else None

    def _save(self, rid: str, rgb: np.ndarray) -> str:
        from PIL import Image

        rel = f"images/{rid}.png"
        Image.fromarray(rgb).save(self.out / rel)
        return rel

    def _distractors(self, semantic: np.ndarray, looks: list) -> list:
        rows = []
        for obj, model_id, source in looks:
            sid = obj if source == "scene" else self.home.semantic_id(obj)
            px, box = _seen(semantic, sid)
            if px > 0:
                rows.append({"model_id": model_id, "source": source, "box": box,
                             "visible_px": px})
        return rows

    def positives(self, episode, rng: random.Random) -> list:
        tp = episode.target
        model = self.catalog[tp.model_id]
        target = self.home.add_glasses(model, self.glasses_dir, tp.position, tp.yaw)
        alone = self.alone.add_glasses(model, self.glasses_dir, tp.position, tp.yaw)
        looks = [(self.home.add_glasses(self.catalog[d.model_id], self.glasses_dir,
                                        d.position, d.yaw), d.model_id, "episode")
                 for d in episode.distractors]
        looks += [(sid, mid, "scene") for sid, mid in self.scene_glasses]
        sid = self.home.semantic_id(target)
        pos = np.asarray(tp.position, dtype=float)
        records = []
        try:
            for lo, hi in BINS:
                best, tries = None, 0
                for tries in range(1, TRIES + 1):
                    got = self._candidate(pos, lo, hi, rng)
                    if got is None:
                        continue
                    p, dist = got
                    yaw = math.atan2(pos[1] - p[1], pos[0] - p[0]) + rng.uniform(
                        -YAW_JITTER, YAW_JITTER)
                    pose = Pose2D(float(p[0]), float(p[1]), float(yaw))
                    obs = self.home.render(pose, floor_z=float(p[2]))
                    px, box = _seen(obs["semantic"], sid)
                    if px == 0:
                        continue
                    trunc = is_truncated(box, *self.size)
                    view = (px, pose, float(p[2]), dist, obs, box, trunc)
                    if best is None or px > best[0]:
                        best = view
                    if px >= MIN_PX and not trunc:
                        best = view
                        break
                if best is None:
                    continue
                px, pose, z, dist, obs, box, trunc = best
                a_sem = self.alone.render(pose, floor_z=z)["semantic"]
                alone_px = int((a_sem == self.alone.semantic_id(alone)).sum())
                rid = f"{episode.episode_id}_b{BINS.index((lo, hi))}"
                records.append({
                    "id": rid, "scene_id": episode.scene_id, "split": episode.split,
                    "episode_id": episode.episode_id, "kind": "positive",
                    "distance": round(dist, 4), "bin": bin_label(dist),
                    "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw, "z": z},
                    "tries": tries, "image": self._save(rid, obs["rgb"]),
                    "target": {"model_id": tp.model_id, "description": tp.description,
                               "box": box, "visible_px": px, "alone_px": alone_px,
                               "truncated": trunc,
                               "occluded_frac": round(occluded_fraction(px, alone_px), 4)},
                    "distractors": self._distractors(obs["semantic"], looks),
                    **_attrs(model)})
        finally:
            self.home.remove(target)
            self.alone.remove(alone)
            for obj, _, source in looks:
                if source == "episode":
                    self.home.remove(obj)
        return records

    def negatives(self, n: int, split: str, rng: random.Random) -> list:
        records, k, rejected = [], 0, 0
        while len(records) < n:
            for _ in range(NEG_TRIES):
                p = self.home.random_navigable(rng, island=self.island)
                pose = Pose2D(float(p[0]), float(p[1]), rng.uniform(-math.pi, math.pi))
                obs = self.home.render(pose, floor_z=float(p[2]))
                if not any((obs["semantic"] == sid).any() for sid, _ in self.scene_glasses):
                    break
                rejected += 1
            else:
                raise RuntimeError(f"{self.home.scene_id}: every negative pose sees glasses")
            rid = f"{self.home.scene_id}_neg{k:03d}"
            k += 1
            records.append({"id": rid, "scene_id": self.home.scene_id, "split": split,
                            "episode_id": None, "kind": "negative", "distance": None,
                            "bin": None, "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw,
                                                  "z": float(p[2])},
                            "image": self._save(rid, obs["rgb"]), "target": None,
                            "distractors": [], "rejected_before": rejected})
            rejected = 0
        return records


def main() -> None:
    from homeseek.sim.home import Home

    ap = argparse.ArgumentParser()
    ap.add_argument("--hssd", type=Path, required=True)
    ap.add_argument("--glasses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=Path, default=Path("data/episodes/pilot.jsonl"))
    ap.add_argument("--catalog", type=Path, default=Path("data/glasses/catalog.json"))
    ap.add_argument("--homes", type=Path, default=Path("data/hssd/pilot_scenes.json"))
    ap.add_argument("--limit", type=int, default=0, help="episodes per home (0: all)")
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    models = load_catalog(a.catalog)
    catalog = {m.model_id: m for m in models}
    hssd_glasses = {m.model_id for m in models if m.source == "hssd"}
    pilot = json.loads(a.homes.read_text())
    by_home = defaultdict(list)
    for e in load_episodes(a.episodes):
        by_home[e.scene_id].append(e)
    t0 = time.time()
    summary = {}
    with (a.out / "records.jsonl").open("w", encoding="utf-8") as f:
        for split in ("train", "val", "test"):
            for scene_id in pilot[split]:
                episodes = by_home.get(scene_id, [])
                if a.limit:
                    episodes = episodes[:a.limit]
                home = Home(a.hssd, scene_id)
                alone = Home(a.hssd, "NONE")
                try:
                    r = _Renderer(home, alone, catalog, a.glasses, a.out, hssd_glasses)
                    rng = random.Random(f"{SEED}:{scene_id}")
                    pos = [rec for e in episodes for rec in r.positives(e, rng)]
                    neg = r.negatives(negatives_needed(len(pos)), split, rng)
                finally:
                    alone.close()
                    home.close()
                for rec in pos + neg:
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                summary[scene_id] = {"split": split, "episodes": len(episodes),
                                     "positives": len(pos), "negatives": len(neg),
                                     "scene_glasses": len(r.scene_glasses)}
                print(scene_id, summary[scene_id], f"{time.time() - t0:.0f} s", flush=True)
    (a.out / "render_summary.json").write_text(json.dumps(
        {"seed": SEED, "tries_per_bin": TRIES, "seconds": round(time.time() - t0, 1),
         "homes": summary}, indent=1) + "\n")


if __name__ == "__main__":
    main()
