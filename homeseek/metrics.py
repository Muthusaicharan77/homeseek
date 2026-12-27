"""Episode results and the statistics of every result table.

`wilson` is copied from viewshift-policy (`viewshift/stats.py`, same author, MIT).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class EpisodeResult:
    episode_id: str
    planner: str
    success: bool
    wrong_instance: bool
    shortest_path: float
    path_length: float
    collisions: int
    moved: bool
    recovered: bool | None
    min_person_dist: float | None
    time_s: float


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("no episodes")
    p, z2 = successes / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # The bounds are exactly 0 and 1 at the extremes; avoid returning 1e-17 there.
    lo = 0.0 if successes == 0 else max(0.0, mid - half)
    hi = 1.0 if successes == n else min(1.0, mid + half)
    return lo, hi


def spl(success: bool, shortest: float, taken: float) -> float:
    """Success weighted by path length of one episode."""
    if not success:
        return 0.0
    if shortest == 0:
        return 1.0
    return shortest / max(taken, shortest)


def summarize(results: list[EpisodeResult]) -> dict:
    """One row of a result table; rates that have no episodes to count are None."""
    n = len(results)
    if n == 0:
        raise ValueError("no episodes")
    successes = sum(bool(r.success) for r in results)
    lo, hi = wilson(successes, n)
    moved = [r for r in results if r.moved]
    dists = [r.min_person_dist for r in results if r.min_person_dist is not None]
    return {
        "n": n,
        "success": successes / n,
        "success_lo": lo,
        "success_hi": hi,
        "spl": sum(spl(r.success, r.shortest_path, r.path_length) for r in results) / n,
        "wrong_instance_rate": sum(bool(r.wrong_instance) for r in results) / n,
        "recovery_rate": sum(bool(r.recovered) for r in moved) / len(moved) if moved else None,
        "collisions_per_ep": sum(r.collisions for r in results) / n,
        "min_person_dist_p5": float(np.percentile(dists, 5)) if dists else None,
    }
