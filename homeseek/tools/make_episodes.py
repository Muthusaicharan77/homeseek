"""Generate glasses search episodes in the pilot homes (laptop, env ``hab``).

  python -m homeseek.tools.make_episodes --hssd /mnt/work/data/hssd \\
      --glasses /mnt/work/data/glasses

One command with a fixed seed (2): re-run it after the catalogue's attributes change and the
episodes follow. Writes ``data/episodes/pilot.jsonl`` with its provenance ``data/episodes/pilot.meta.json``,
``results/02_glasses/episodes_summary.json`` and ``results/02_glasses/episode_example.png``.

Per episode: a random start on the home's largest navmesh island; a target model drawn uniformly
from the catalogue with 1-3 look-alikes (``distractors_for``); every pair lies on a support
surface (the 3 x 3 grid of its footprint over the triangles, not in a recess of the surface such
as a sink basin, clear of the scene's object boxes and of the pairs already placed, nothing above
its centre or corners within 0.25 m) and is seen with at least 40 pixels from a
navigable point within 1 m on the start's island. Every second episode moves its target after
first sight to other furniture at least 3 m away both in a straight line and on foot (shortest
geodesic between any approach points of the two places), also seen from that island; such an
episode records whether a look-alike lies within 1 m of the old place (``distractor_near_old``).
The homes' doors and their own HSSD eyeglasses are taken out of the world (``Home`` defaults).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from homeseek.catalog import GlassesModel, description, distractors_for, load_catalog
from homeseek.episode import Episode, MoveEvent, ObjectPlacement, Pose2D, save_episodes
from homeseek.episode_rules import (
    MIN_MOVE_M,
    NEAR_OLD_M,
    distractor_count,
    distractor_near,
    footprint_xy,
    moved_group,
    start_ok,
    valid_move,
)
from homeseek.hssd import HSSD_REVISION, ObjectIndex, scene_split
from homeseek.placement import (
    ALLOWED_CATEGORIES,
    Surface,
    blocked_above,
    sample_placement,
    scene_surfaces,
)

SEED = 2
PER_HOME = 20
INDEX_STRIDE = 100  # home k draws episode indices k*100 .. k*100+99 (seed * 1000 + index)
MAX_ATTEMPTS = 20  # placement attempts per pair before the episode is skipped
SPOT_TRIES = 50  # sample_placement tries per attempt on the chosen surface
START_TRIES = 50
MIN_PX = 40
CATEGORY = "glasses"
GLASSES_DIR = Path("/mnt/work/data/glasses")
LOW_YIELD = 10  # homes with fewer episodes are logged in docs/problems.md
GENERATOR_INPUTS = ("homeseek", "data/glasses", "data/hssd")  # what the episodes depend on
POSITION = "bottom centre of the model's mesh box, world frame (REP-103, z up), metres"


@dataclass
class Placed:
    obj: int
    model: GlassesModel
    surface: Surface
    position: np.ndarray
    yaw: float
    view: tuple  # (approach point, yaw) from visible_from


class _Generator:
    def __init__(self, home: Any, scene_id: str, glasses_dir: Path, stats: dict):
        from homeseek.sim.home import glasses_bounds

        self._bounds = glasses_bounds
        self.home, self.glasses_dir, self.stats = home, Path(glasses_dir), stats
        data = Path(home.data_dir)
        scene = json.loads((data / "scenes" / f"{scene_id}.scene_instance.json").read_text())
        index = ObjectIndex.from_csv(data / "semantics" / "objects.csv")
        self.surfaces = scene_surfaces(scene, data / "objects", index, ALLOWED_CATEGORIES)
        # ruling 1: everything over a spot, at any height and of any category
        self.everything = scene_surfaces(scene, data / "objects", index, None,
                                         (-math.inf, math.inf))
        self.scene_boxes = home.obstacle_boxes()
        self.island = home.largest_island()
        self._footprints: dict = {}

    def footprint(self, model: GlassesModel) -> tuple:
        if model.model_id not in self._footprints:
            bounds = self._bounds(model, self.glasses_dir)
            self._footprints[model.model_id] = footprint_xy(bounds)
        return self._footprints[model.model_id]

    def _surface(self, rng: random.Random, exclude: set) -> Surface | None:
        choices = [s for s in self.surfaces if s.furniture_instance not in exclude]
        if not choices:
            return None
        return rng.choices(choices, weights=[s.area() for s in choices])[0]

    def place(self, model: GlassesModel, rng: random.Random, placed: list,
              exclude: set = frozenset(), obj: int | None = None,
              accept: Any = None) -> Placed | None:
        """Put a pair (or move ``obj``) on a free, visible spot; None after MAX_ATTEMPTS."""
        st = self.stats
        new = obj is None
        for _ in range(MAX_ATTEMPTS):
            st["attempts"] += 1
            surface = self._surface(rng, exclude)
            if surface is None:
                break
            own = surface.furniture_instance  # its box contains its own top
            obstacles = [b for j, b in self.scene_boxes.items() if j != own]
            obstacles += [self.home.box(p.obj) for p in placed]
            got = sample_placement([surface], self.footprint(model), rng, obstacles=obstacles,
                                   max_tries=SPOT_TRIES, counts=st["spot_rejected"])
            if got is None:
                st["no_spot"] += 1
                continue
            _, position, yaw = got
            if blocked_above(position, self.everything):
                st["blocked"] += 1
                continue
            if blocked_above(position, self.everything, footprint_xy=self.footprint(model),
                             yaw=yaw):
                st["blocked_corner"] += 1
                continue
            if obj is None:
                obj = self.home.add_glasses(model, self.glasses_dir, position, yaw)
            else:
                self.home.move(obj, position, yaw)
            from homeseek.sim.visibility import visible_from

            view = visible_from(self.home, obj, position, self.island, MIN_PX)
            if view is None:
                st["unseen"] += 1
            elif accept is not None and not accept(surface, position, view):
                st["move_rejected"] += 1
            else:
                st["placed"] += 1
                return Placed(obj, model, surface, position, float(yaw), view)
            if new:
                self.home.remove(obj)
                obj = None
        if new and obj is not None:
            self.home.remove(obj)
        return None

    def episode(self, scene_id: str, catalog: list, index: int, seed: int,
                moved: bool) -> Episode | None:
        from homeseek.sim.visibility import move_geodesic, pixels_from, visible_from

        home, st = self.home, self.stats
        episode_seed = seed * 1000 + index
        rng = random.Random(episode_seed)
        target = rng.choice(catalog)
        looks = distractors_for(target, catalog, distractor_count(rng), rng)
        placed: list = []
        try:
            for model in [target, *looks]:
                p = self.place(model, rng, placed)
                if p is None:
                    return None
                placed.append(p)
            t = placed[0]
            # with every pair in the room: the target's best view, and each look-alike still
            # seen from the point that saw it best
            t.view = visible_from(home, t.obj, t.position, self.island, MIN_PX)
            if t.view is None or any(pixels_from(home, p.obj, *p.view) < MIN_PX
                                     for p in placed[1:]):
                st["hidden_later"] += 1
                return None
            move = None
            if moved:
                def accept(surface, position, view):
                    straight = float(np.linalg.norm(position - t.position))
                    if straight < MIN_MOVE_M:  # cheap test first
                        return False
                    g = move_geodesic(home, t.position, position, self.island)
                    return valid_move(t.surface.furniture_instance,
                                      surface.furniture_instance, g, straight_m=straight)

                m = self.place(target, rng, placed[1:], exclude={t.surface.furniture_instance},
                               obj=t.obj, accept=accept)
                if m is None:
                    return None
                near = distractor_near(t.position, [p.position for p in placed[1:]])
                move = MoveEvent("after_first_seen", _xyz(m.position), m.yaw, near)
            for _ in range(START_TRIES):
                start = home.random_navigable(rng, self.island)
                if start_ok(home.geodesic(start, t.view[0])):
                    break
            else:
                st["start_failed"] += 1
                return None
            st["target_furniture"].append(t.surface.category)
            if moved:
                st["moved_furniture"].append(m.surface.category)
            return Episode(
                episode_id=f"{scene_id}_{index:04d}",
                scene_id=scene_id,
                split=scene_split(scene_id),
                start=Pose2D(float(start[0]), float(start[1]),
                             float((2 * rng.random() - 1) * math.pi)),
                query=description(target),
                target=_placement("target", t),
                distractors=[_placement(f"distractor_{j}", p)
                             for j, p in enumerate(placed[1:])],
                move=move,
                humans=[],
                seed=episode_seed,
            )
        finally:
            for p in placed:
                home.remove(p.obj)


def _xyz(position: Any) -> tuple:
    return tuple(float(c) for c in position)


def _placement(instance_id: str, p: Placed) -> ObjectPlacement:
    return ObjectPlacement(instance_id, p.model.model_id, CATEGORY, description(p.model),
                           _xyz(p.position), p.yaw)


def new_stats() -> dict:
    return {"episodes": 0, "skipped": 0, "attempts": 0, "placed": 0, "no_spot": 0, "blocked": 0,
            "blocked_corner": 0, "unseen": 0, "move_rejected": 0, "hidden_later": 0,
            "start_failed": 0, "spot_rejected": {}, "target_furniture": [],
            "moved_furniture": []}


def make_episodes(home: Any, scene_id: str, catalog: list, n: int, seed: int, *,
                  glasses_dir: Path = GLASSES_DIR, stats: dict | None = None,
                  first_index: int = 0, max_index: int = INDEX_STRIDE) -> list[Episode]:
    """Up to n episodes in the home, drawing episode indices first_index, first_index + 1, ...

    Each index has its own ``random.Random(seed * 1000 + index)``; an index whose pairs fail
    MAX_ATTEMPTS placements (or that finds no start) is skipped and counted in ``stats``.
    Every second episode produced moves its target. All added objects are removed again.
    """
    st = stats if stats is not None else {}
    for key, value in new_stats().items():
        st.setdefault(key, value)
    gen = _Generator(home, scene_id, glasses_dir, st)
    episodes: list = []
    for index in range(first_index, first_index + max_index):
        if len(episodes) >= n:
            break
        e = gen.episode(scene_id, list(catalog), index, seed, moved_group(len(episodes)))
        if e is None:
            st["skipped"] += 1
        else:
            episodes.append(e)
    st["episodes"] = len(episodes)
    return episodes


# summary ----------------------------------------------------------------------------------


def summarise(episodes: list, homes: dict) -> dict:
    """Per split and per home: counts, moved share and histograms."""
    splits = {}
    for split in ("train", "val", "test"):
        mine = [e for e in episodes if e.split == split]
        ids = [h for h, row in homes.items() if row["split"] == split]
        furniture = Counter(c for h in ids for c in homes[h]["target_furniture"])
        splits[split] = {
            "homes": len(ids),
            "episodes": len(mine),
            "moved_share": round(sum(e.move is not None for e in mine) / len(mine), 3)
            if mine else None,
            "distractor_near_old": sum(e.move is not None and e.move.distractor_near_old
                                       for e in mine),
            "distractors": {str(k): v for k, v in
                            sorted(Counter(len(e.distractors) for e in mine).items())},
            "target_furniture": dict(sorted(furniture.items())),
            "skipped": sum(homes[h]["skipped"] for h in ids),
        }
    per_home = {}
    for h, row in homes.items():
        out = {k: v for k, v in row.items() if k not in ("target_furniture", "moved_furniture")}
        out["target_furniture"] = dict(sorted(Counter(row["target_furniture"]).items()))
        out["moved_to_furniture"] = dict(sorted(Counter(row["moved_furniture"]).items()))
        out["placement_success"] = (round(row["placed"] / row["attempts"], 3)
                                    if row["attempts"] else None)
        per_home[h] = out
    return {"splits": splits, "homes": per_home}


# example figure ---------------------------------------------------------------------------


def draw_example(home: Any, episode: Episode, catalog: dict, glasses_dir: Path,
                 out: Path) -> None:
    """Top-down navmesh map of one moved episode and the target seen from its approach point."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from homeseek.sim.visibility import visible_from

    island = home.largest_island()
    ids = [home.add_glasses(catalog[p.model_id], glasses_dir, p.position, p.yaw)
           for p in [episode.target, *episode.distractors]]
    try:
        view = visible_from(home, ids[0], episode.target.position, island, MIN_PX)
        obs = home.render(Pose2D(float(view[0][0]), float(view[0][1]), view[1]))
        mask = obs["semantic"] == home.semantic_id(ids[0])
        floor = home.snap((episode.start.x, episode.start.y))
        mpp = 0.05
        nav, origin = home.navmesh_map(mpp, float(floor[2]) if floor is not None else 0.0)
    finally:
        for i in ids:
            home.remove(i)

    def px(p):  # world (x, y) -> image (col, row) of the navmesh map
        return (origin[1] - p[1]) / mpp, (origin[0] - p[0]) / mpp

    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5), dpi=90,
                               gridspec_kw={"width_ratios": (1.25, 1)})
    a.imshow(nav, cmap="Greys_r", vmin=-0.6, vmax=1.2)  # navigable light, the rest dark
    s = episode.start
    a.plot(*px((s.x, s.y)), "g^", ms=11, label="start")
    a.annotate("", xytext=px((s.x, s.y)),
               xy=px((s.x + 0.8 * math.cos(s.yaw), s.y + 0.8 * math.sin(s.yaw))),
               arrowprops={"arrowstyle": "->", "color": "g"})
    t = episode.target.position
    a.plot(*px(t), "r*", ms=15, label="target")
    for j, d in enumerate(episode.distractors):
        a.plot(*px(d.position), "x", color="darkorange", ms=10, mew=2,
               label="distractors" if j == 0 else None)
    a.plot(*px(view[0]), "ro", ms=5, mfc="none", label="target approach point")
    if episode.move is not None:
        m = episode.move.new_position
        a.plot(*px(m), "b*", ms=15, label="target after the move")
        a.annotate("", xytext=px(t), xy=px(m),
                   arrowprops={"arrowstyle": "->", "color": "b", "ls": "--"})
    a.set_title(f"{episode.episode_id}: navmesh, 1 px = {mpp * 100:.0f} cm")
    a.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    a.set_xticks([])
    a.set_yticks([])
    rgb = obs["rgb"].copy()
    edge = mask & ~np.roll(mask, 1, 0) | mask & ~np.roll(mask, 1, 1)
    rgb[edge] = (255, 0, 0)
    b.imshow(rgb)
    b.set_title(f"\"{episode.query}\" from 1 m or less ({int(mask.sum())} px)", fontsize=10)
    b.set_xticks([])
    b.set_yticks([])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def catalog_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str:
    """HEAD of the checkout the generator runs from, with "-dirty" if its code or inputs have
    local changes (results files written by other tools do not count)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    head = git("rev-parse", "HEAD")
    return head + ("-dirty" if git("status", "--porcelain", "--untracked-files=no", "--",
                                     *GENERATOR_INPUTS) else "")


def episode_meta(catalog_path: Path, *, seed: int, commit: str, open_doors: bool,
                 remove_scene_glasses: bool, episodes: int = 0) -> dict:
    """Provenance of an episode file, written next to it as ``<name>.meta.json``."""
    return {
        "hssd_revision": HSSD_REVISION,
        "catalog": str(catalog_path),
        "catalog_sha256": catalog_sha256(catalog_path),
        "generator_commit": commit,
        "seed": seed,
        "open_doors": open_doors,
        "remove_scene_glasses": remove_scene_glasses,
        "position": POSITION,
        "distractor_near_old_m": NEAR_OLD_M,
        "episodes": episodes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hssd", type=Path, required=True)
    ap.add_argument("--glasses", type=Path, default=GLASSES_DIR)
    ap.add_argument("--homes", type=Path, default=Path("data/hssd/pilot_scenes.json"))
    ap.add_argument("--catalog", type=Path, default=Path("data/glasses/catalog.json"))
    ap.add_argument("--out", type=Path, default=Path("data/episodes/pilot.jsonl"))
    ap.add_argument("--summary", type=Path,
                    default=Path("results/02_glasses/episodes_summary.json"))
    ap.add_argument("--example", type=Path,
                    default=Path("results/02_glasses/episode_example.png"))
    ap.add_argument("--per-home", type=int, default=PER_HOME)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    from homeseek.sim.home import Home

    commit = git_commit()
    catalog = load_catalog(a.catalog)
    by_id = {m.model_id: m for m in catalog}
    pilot = json.loads(a.homes.read_text())
    scene_ids = [s for split in ("train", "val", "test") for s in pilot[split]]
    episodes: list = []
    homes: dict = {}
    example = None
    began = time.time()
    for k, scene_id in enumerate(scene_ids):
        t0 = time.time()
        home = Home(a.hssd, scene_id)
        try:
            stats: dict = {"doors_removed": home.doors_removed(),
                           "scene_glasses_removed": home.scene_glasses_removed()}
            mine = make_episodes(home, scene_id, catalog, a.per_home, a.seed,
                                 glasses_dir=a.glasses, stats=stats,
                                 first_index=k * INDEX_STRIDE)
            if example is None:
                moved = [e for e in mine if e.move is not None]
                if moved:
                    a.example.parent.mkdir(parents=True, exist_ok=True)
                    draw_example(home, moved[0], by_id, a.glasses, a.example)
                    example = moved[0].episode_id
        finally:
            home.close()
        stats["split"] = scene_split(scene_id)
        stats["first_index"] = k * INDEX_STRIDE
        stats["seconds"] = round(time.time() - t0, 1)
        homes[scene_id] = stats
        episodes += mine
        print(scene_id, stats["split"], "episodes", len(mine), "skipped", stats["skipped"],
              "blocked", stats["blocked"], f"{stats['seconds']} s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_episodes(a.out, episodes)
    meta = episode_meta(a.catalog, seed=a.seed, commit=commit, open_doors=True,
                        remove_scene_glasses=True, episodes=len(episodes))
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    summary = {
        "seed": a.seed,
        "episode_seed": "random.Random(seed * 1000 + index), home k draws indices from k * 100",
        "per_home_target": a.per_home,
        "min_visible_px": MIN_PX,
        "max_attempts_per_pair": MAX_ATTEMPTS,
        "catalogue_models": len(catalog),
        "catalogue_checked": sum(m.checked for m in catalog),
        "episodes": len(episodes),
        "distractor_near_old_m": NEAR_OLD_M,
        "generator_commit": commit,
        **summarise(episodes, homes),
        "rejected_total": {
            "blocked_centre": sum(r["blocked"] for r in homes.values()),
            "blocked_corner_only": sum(r["blocked_corner"] for r in homes.values()),
            **dict(sorted(sum((Counter(r["spot_rejected"]) for r in homes.values()),
                              Counter()).items())),
        },
        "low_yield_homes": [h for h, row in homes.items() if row["episodes"] < LOW_YIELD],
        "example_episode": example,
        "run_seconds": round(time.time() - began, 1),
    }
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.summary.write_text(json.dumps(summary, indent=1) + "\n")
    print("episodes", len(episodes), "in", summary["run_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
