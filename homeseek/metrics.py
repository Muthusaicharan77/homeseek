"""Episode results, their strict JSONL form and the statistics of every result table.

Conventions (see docs/decisions.md): SPL is 1.0 for a success whose shortest path is 0; a moved
episode with `recovered` None counts as not recovered; percentiles interpolate linearly
(numpy's default); Wilson intervals use z = 1.96 (95 %). Distances are metres, times simulated
seconds.

`wilson` is copied from viewshift-policy (`viewshift/stats.py`, same author, MIT).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from homeseek.episode import EpisodeFormatError, _integer, _number, _record, _string


class ResultFormatError(ValueError):
    """A results file does not match the record format."""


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
    min_person_dist: float | None  # closest approach to any person; None without people
    time_s: float  # episode time, simulated seconds
    # path length after the move minus the shortest path from there; None without a move
    extra_path_after_move: float | None = None
    person_collisions: int | None = None  # None without people
    # time closer than 0.5 m to any person; None without people
    personal_space_s: float | None = None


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
    planners = sorted({r.planner for r in results})
    if len(planners) > 1:
        raise ValueError(f"one table row is one planner, got planners {planners}")
    successes = sum(bool(r.success) for r in results)
    lo, hi = wilson(successes, n)
    moved = [r for r in results if r.moved]
    dists = [r.min_person_dist for r in results if r.min_person_dist is not None]

    def mean_of(name: str, among: list[EpisodeResult]) -> float | None:
        values = [getattr(r, name) for r in among if getattr(r, name) is not None]
        return sum(values) / len(values) if values else None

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
        "extra_path_after_move": mean_of("extra_path_after_move", moved),
        "person_collisions_per_ep": mean_of("person_collisions", results),
        "personal_space_s": mean_of("personal_space_s", results),
    }


def _boolean(value, name):
    if not isinstance(value, bool):
        raise EpisodeFormatError(f"{name} must be true or false")
    return value


def _optional(parse):
    return lambda value, name: None if value is None else parse(value, name)


_PARSERS = {
    "episode_id": _string,
    "planner": _string,
    "success": _boolean,
    "wrong_instance": _boolean,
    "shortest_path": _number,
    "path_length": _number,
    "collisions": _integer,
    "moved": _boolean,
    "recovered": _optional(_boolean),
    "min_person_dist": _optional(_number),
    "time_s": _number,
    "extra_path_after_move": _optional(_number),
    "person_collisions": _optional(_integer),
    "personal_space_s": _optional(_number),
}


def load_results(path) -> list[EpisodeResult]:
    """Read episode results from a JSONL file, skipping blank lines. Every field must be
    present with its type; unknown fields and non-finite numbers are errors."""
    results = []
    with Path(path).open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                results.append(_record(EpisodeResult, json.loads(line), "", **_PARSERS))
            except json.JSONDecodeError as error:
                raise ResultFormatError(f"line {line_no}: invalid JSON: {error.msg}") from error
            except EpisodeFormatError as error:
                raise ResultFormatError(f"line {line_no}: {error}") from error
    return results


def save_results(path, results) -> None:
    """Write episode results as JSONL, one per line."""
    with Path(path).open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(asdict(r), allow_nan=False) + "\n" for r in results)
