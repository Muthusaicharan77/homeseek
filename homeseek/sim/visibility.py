"""Where a placed pair of glasses can be seen from: navigable points near it, on one island.

A placement counts as visible only from floor points a robot can reach (navmesh, the start's
island) within ``radius`` of the object, with the robot facing the object (Review Focus 2).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from homeseek.episode import Pose2D

RINGS_M = (0.6, 0.8, 1.0)
SNAP_MAX_M = 0.1  # a ring point whose snap moves further is not navigable itself
MIN_PX = 40


def approach_points(home: Any, position: Any, radius: float = 1.0,
                    n: int = 16) -> list[np.ndarray]:
    """Navigable floor points (world x, y, z) within ``radius`` of the object, horizontally.

    Points lie on rings at 0.6, 0.8 and 1.0 m (those within ``radius``), ``n`` per ring (every
    22.5 degrees for 16); each is snapped to the navmesh and kept only if the snap moved it less
    than 0.1 m and it still lies within ``radius``.
    """
    p = np.asarray(position, dtype=float)
    points = []
    for r in RINGS_M:
        if r > radius + 1e-9:
            continue
        for k in range(n):
            a = 2 * math.pi * k / n
            xy = p[:2] + r * np.array([math.cos(a), math.sin(a)])
            snapped = home.snap(xy)
            if snapped is None or np.hypot(*(snapped[:2] - xy)) >= SNAP_MAX_M:
                continue
            if np.hypot(*(snapped[:2] - p[:2])) > radius:
                continue
            points.append(snapped)
    return points


def facing(point: Any, position: Any) -> float:
    """Yaw of a robot at ``point`` looking at ``position``."""
    return math.atan2(position[1] - point[1], position[0] - point[0])


def pixels_from(home: Any, obj_id: int, point: Any, yaw: float) -> int:
    """Semantic pixels of the object in the render from a robot pose."""
    semantic = home.render(Pose2D(float(point[0]), float(point[1]), yaw))["semantic"]
    return int((semantic == home.semantic_id(obj_id)).sum())


def visible_from(home: Any, obj_id: int, position: Any, start_island: int,
                 min_px: int = MIN_PX) -> tuple[np.ndarray, float] | None:
    """(point, yaw) of the approach point on ``start_island`` whose render, facing the object,
    shows the most pixels of it, if at least ``min_px``; otherwise None. Ties keep the first."""
    best, best_px = None, min_px - 1
    for point in approach_points(home, position):
        if home.island(point) != start_island:
            continue
        yaw = facing(point, position)
        px = pixels_from(home, obj_id, point, yaw)
        if px > best_px:
            best, best_px = (point, yaw), px
    return best


def move_geodesic(home: Any, old_position: Any, new_position: Any, island: int) -> float:
    """Shortest navmesh distance over all pairs of approach points (on ``island``) of the two
    places: a lower bound of the walk from one place to the other; inf if either has none."""
    old = [p for p in approach_points(home, old_position) if home.island(p) == island]
    new = [p for p in approach_points(home, new_position) if home.island(p) == island]
    return min((home.geodesic(a, b) for a in old for b in new), default=math.inf)
