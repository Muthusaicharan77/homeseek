"""Rules an episode must follow, kept apart from Habitat so they can be tested anywhere.

Distances are metres on the navmesh (geodesic); surfaces are identified by the furniture
instance that owns them (index into the scene's ``object_instances``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MIN_MOVE_M = 3.0  # geodesic distance between the old and the new place of a moved target
START_M = (3.0, 25.0)  # geodesic distance from the start to the target's approach point
NEAR_OLD_M = 1.0  # horizontal radius of "a look-alike stays near the target's old place"


def valid_move(old_surface: int, new_surface: int, geodesic_m: float,
               min_m: float = MIN_MOVE_M, straight_m: float = math.inf) -> bool:
    """A move after first sight goes to other furniture, at least ``min_m`` away on foot and,
    if ``straight_m`` (straight-line distance between the places) is given, in a straight line.

    ``geodesic_m`` should be a lower bound of the walk between the places, e.g. the shortest
    geodesic over all pairs of their approach points.
    """
    return (old_surface != new_surface and math.isfinite(geodesic_m) and geodesic_m >= min_m
            and straight_m >= min_m)


def start_ok(geodesic_to_approach_m: float, lo: float = START_M[0],
             hi: float = START_M[1]) -> bool:
    """The start is neither next to the target nor out of reach."""
    d = geodesic_to_approach_m
    return math.isfinite(d) and lo <= d <= hi


def distractor_count(rng: Any) -> int:
    """1, 2 or 3 look-alikes, uniform. ``rng`` has ``random()``."""
    return 1 + min(int(rng.random() * 3), 2)


def moved_group(index: int) -> bool:
    """Every second episode (odd index) moves its target after first sight."""
    return index % 2 == 1


def footprint_xy(bounds: Any) -> tuple[float, float]:
    """World (x, y) size at yaw 0 of a model with these Habitat object-frame bounds.

    Habitat object z (depth, lenses to temple ends) lies along world x at yaw 0 and object x
    (across the lenses) along world y; see ``homeseek.geometry``.
    """
    lo, hi = np.asarray(bounds, dtype=float)
    return float(hi[2] - lo[2]), float(hi[0] - lo[0])


def distractor_near(old_position: Any, distractor_positions: Any,
                    radius_m: float = NEAR_OLD_M) -> bool:
    """Whether a look-alike lies within ``radius_m`` horizontally (world x, y) of the target's
    old place: the moved episodes where a robot that trusts its memory finds a wrong pair."""
    old = np.asarray(old_position, dtype=float)[:2]
    return any(float(np.hypot(*(np.asarray(p, dtype=float)[:2] - old))) <= radius_m + 1e-9
               for p in distractor_positions)
