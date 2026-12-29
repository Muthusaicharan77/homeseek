"""Support surfaces of HSSD furniture and where on them a pair of glasses can lie. numpy only.

Everything returned is in the world frame (z up); floor height is world z = 0, so ``z_range``
means height above the ground floor.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from homeseek.geometry import habitat_to_world
from homeseek.glb import glb_triangles, read_glb
from homeseek.hssd import ObjectIndex
from homeseek.ply import read_ply

SURFACE_MESH = ".filteredSupportSurface"
MIN_NORMAL_Z = 0.9
LEVEL_TOL = 0.02  # m: the whole footprint lies within this of the sampled height
SUPPORT_TOL = 0.005  # m: something ending this close to a surface is the surface, not above it
GLASSES_HEIGHT = 0.06  # m: height of the box tested against obstacles
# A spot is in a recess (a sink basin inside a counter's support mesh) if the same surface rises
# more than RECESS_RISE above it within RECESS_REACH of its footprint.
RECESS_RISE = 0.03  # m
RECESS_REACH = 0.15  # m
RECESS_GRID = 9  # points per side of the grid over the footprint grown by RECESS_REACH
# Footprint points that must lie over the surface: the 3 x 3 grid of corners, edge midpoints and
# centre. The first five (centre, corners) are tested first, so that the edge midpoints' own
# rejections can be counted.
FOOTPRINT_GRID = np.array([(0, 0), (-1, -1), (1, -1), (1, 1), (-1, 1),
                           (0, -1), (1, 0), (0, 1), (-1, 0)], dtype=float)
# HSSD main_category values a pair of glasses may lie on (plan 2, Global Constraints)
ALLOWED_CATEGORIES = frozenset({"table", "chest_of_drawers", "couch", "bed", "counter", "stand",
                                "sink", "cabinet", "bench"})


@dataclass(eq=False)
class Surface:
    """The upward-facing support triangles of one piece of furniture."""

    furniture_instance: int  # index into the scene's object_instances
    category: str  # HSSD main_category, "" if it has none
    triangles: np.ndarray  # (K, 3, 3) world frame

    def _areas(self) -> np.ndarray:
        return _areas(self.triangles)

    def area(self) -> float:
        return float(self._areas().sum())

    def height(self) -> float:
        """Area-weighted mean z."""
        a = self._areas()
        return float(a @ self.triangles[:, :, 2].mean(axis=1) / a.sum())


def _normals(tri: np.ndarray) -> np.ndarray:
    """Unnormalised normals, length twice the area."""
    return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def _areas(tri: np.ndarray) -> np.ndarray:
    return np.linalg.norm(_normals(tri), axis=1) / 2


def _transform(translation: Any, rotation: Any, scale: Any) -> np.ndarray:
    """4x4 translate * rotate (w, x, y, z) * scale."""
    q = np.asarray(rotation, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    T = np.eye(4)
    T[:3, :3] = R * np.asarray(scale, dtype=float)
    T[:3, 3] = translation
    return T


def instance_transform(instance: dict) -> np.ndarray:
    """Object-to-Habitat transform of a scene instance (translation_origin "asset_local")."""
    return _transform(instance["translation"], instance["rotation"],
                      instance["non_uniform_scale"])


def _support_mesh(config_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Vertices, faces and mesh-to-object transform of a model's support surface, or None."""
    model_id = config_path.name[: -len(".object_config.json")]
    config = json.loads(config_path.read_text())
    for key, default in (("up", (0, 1, 0)), ("front", (0, 0, -1))):
        if not np.allclose(config.get(key, default), default):
            raise ValueError(f"model {model_id}: {key} {config[key]} is not supported")
    ply, glb = (config_path.with_name(model_id + SURFACE_MESH + ext) for ext in (".ply", ".glb"))
    T, named = np.eye(4), False
    for name, mesh in config.get("user_defined", {}).items():
        path = Path(mesh.get("mesh_filepath", "")) if name.startswith("receptacle") else Path()
        if path.stem == model_id + SURFACE_MESH:
            named = named or path.suffix == ".glb"
            T = _transform(mesh.get("position", (0, 0, 0)), mesh.get("rotation", (1, 0, 0, 0)),
                           mesh.get("scale", (1, 1, 1)))
    # The GLB the config names is what Habitat's receptacle tooling loads; the PLY of the same
    # name differs from it for about a third of the models (docs/problems.md).
    if glb.exists() and (named or not ply.exists()):
        vertices = glb_triangles(*read_glb(glb)).reshape(-1, 3)
        faces = np.arange(len(vertices)).reshape(-1, 3)
    elif ply.exists():
        vertices, faces = read_ply(ply)
    else:
        return None
    return vertices, faces, T


def scene_surfaces(
    scene_json: dict,
    objects_dir: Path,
    index: ObjectIndex,
    categories: set | None,
    z_range: tuple[float, float] = (0.30, 1.20),
) -> list:
    """One Surface per instance of these categories that has upward triangles inside z_range.

    ``categories=None`` takes every instance, with or without a category. The mesh is the model's
    ``*.filteredSupportSurface.glb`` if its object config names it as a receptacle mesh (what
    Habitat loads), otherwise the ``.ply`` of the same name, otherwise that ``.glb``; instances
    whose model has neither give no surface.
    """
    origin = scene_json.get("translation_origin", "asset_local")
    if origin != "asset_local":
        raise ValueError(f"translation_origin {origin!r} is not supported")
    suffix = ".object_config.json"
    configs = {p.name[: -len(suffix)]: p for p in Path(objects_dir).rglob("*" + suffix)}
    meshes: dict = {}
    surfaces = []
    for i, instance in enumerate(scene_json.get("object_instances", [])):
        model_id = instance["template_name"].rsplit("/", 1)[-1]
        category = index.category(model_id)
        if model_id not in configs or (categories is not None and category not in categories):
            continue
        if model_id not in meshes:
            meshes[model_id] = _support_mesh(configs[model_id])
        if meshes[model_id] is None:
            continue
        vertices, faces, T_mesh = meshes[model_id]
        T = instance_transform(instance) @ T_mesh
        if np.linalg.det(T[:3, :3]) < 0:  # a mirrored instance turns the winding around
            faces = faces[:, ::-1]
        tri = habitat_to_world(vertices @ T[:3, :3].T + T[:3, 3])[faces]
        n = _normals(tri)
        upward = n[:, 2] > MIN_NORMAL_Z * np.linalg.norm(n, axis=1)
        inside = (tri[:, :, 2] >= z_range[0]) & (tri[:, :, 2] <= z_range[1])
        keep = upward & inside.all(axis=1)
        if keep.any():
            surfaces.append(Surface(i, category or "", tri[keep]))
    return surfaces


def _heights_at(tri: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(P, K): z of triangle k above or below xy point p, nan where p is outside it in xy."""
    a = tri[:, 0]
    e1, e2 = tri[:, 1] - a, tri[:, 2] - a
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]  # > 0: every triangle faces up
    d = points[:, None, :2] - a[None, :, :2]
    u = (d[..., 0] * e2[:, 1] - d[..., 1] * e2[:, 0]) / det
    v = (e1[:, 0] * d[..., 1] - e1[:, 1] * d[..., 0]) / det
    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return np.where(inside, a[:, 2] + u * e1[:, 2] + v * e2[:, 2], np.nan)


def _hits(corners: np.ndarray, z: float, obstacles: Sequence, clearance: float) -> bool:
    """Whether the box standing on height z intersects an obstacle grown by clearance.

    An obstacle ending at the surface (the furniture or floor under it) does not count.
    """
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    for box in obstacles:
        if (np.all(lo < box[1][:2] + clearance) and np.all(hi > box[0][:2] - clearance)
                and box[1][2] > z + SUPPORT_TOL and box[0][2] - clearance < z + GLASSES_HEIGHT):
            return True
    return False


def _footprint_points(position: np.ndarray, yaw: float, half: np.ndarray,
                      offsets: np.ndarray) -> np.ndarray:
    """World xy of footprint offsets (in half-sizes) at yaw 0, turned by yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    return position[:2] + (offsets * half) @ np.array([[c, s], [-s, c]])


def _count(counts: dict | None, key: str) -> None:
    if counts is not None:
        counts[key] = counts.get(key, 0) + 1


def sample_placement(
    surfaces: list,
    footprint_xy: tuple[float, float],
    rng: Any,
    obstacles: Sequence[np.ndarray] = (),
    clearance: float = 0.03,
    max_tries: int = 200,
    counts: dict | None = None,
) -> tuple[int, np.ndarray, float] | None:
    """(surface index, position (3,), yaw) for a footprint lying on one surface, or None.

    ``footprint_xy`` is the size along world x and y at yaw 0. The 3 x 3 grid of the footprint
    (corners, edge midpoints, centre) must be over the surface's triangles at the same height;
    the same surface must not rise more than RECESS_RISE above the spot within RECESS_REACH of
    the footprint (a sink basin in a counter); and the footprint must stay clear of the
    obstacles, each a (2, 3) array of world min and max. ``rng`` is anything with ``random()``
    returning [0, 1): ``random.Random`` or a numpy Generator. ``counts``, if given, adds up the
    rejected tries by reason: "off_surface" (centre or a corner), "edge" (an edge midpoint),
    "recess", "obstacle".
    """
    if not surfaces:
        return None
    tri = np.concatenate([s.triangles for s in surfaces])
    owner = np.repeat(np.arange(len(surfaces)), [len(s.triangles) for s in surfaces])
    cumulative = np.cumsum(_areas(tri))
    if len(cumulative) == 0 or cumulative[-1] <= 0:
        return None
    half = np.asarray(footprint_xy, dtype=float) / 2
    g = np.linspace(-1.0, 1.0, RECESS_GRID)
    around = np.array([(a, b) for a in g for b in g]) * (half + RECESS_REACH) / half
    for _ in range(max_tries):
        k = int(np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right"))
        k = min(k, len(tri) - 1)
        r1, r2 = math.sqrt(rng.random()), rng.random()
        position = np.array([1 - r1, r1 * (1 - r2), r1 * r2]) @ tri[k]
        yaw = (2 * rng.random() - 1) * math.pi
        points = _footprint_points(position, yaw, half, FOOTPRINT_GRID)
        own = surfaces[int(owner[k])].triangles
        level = (np.abs(_heights_at(own, points) - position[2]) <= LEVEL_TOL).any(axis=1)
        if not level[:5].all():
            _count(counts, "off_surface")
            continue
        if not level.all():
            _count(counts, "edge")
            continue
        rise = _heights_at(own, _footprint_points(position, yaw, half, around)) - position[2]
        if (rise > RECESS_RISE).any():
            _count(counts, "recess")
            continue
        if _hits(points[1:5], float(position[2]), obstacles, clearance):
            _count(counts, "obstacle")
            continue
        return int(owner[k]), position, yaw
    return None


def blocked_above(position: Any, surfaces_all: list, margin: float = 0.25,
                  footprint_xy: tuple[float, float] | None = None, yaw: float = 0.0) -> bool:
    """Whether a support surface lies over the position, higher by at most ``margin``.

    With ``footprint_xy`` (and the pair's ``yaw``) the footprint's four corners are tested as
    well as the centre. Pass the surfaces of all furniture at all heights; this rejects shelves
    inside cabinets.
    """
    p = np.asarray(position, dtype=float)
    points = p[None]
    if footprint_xy is not None:
        half = np.asarray(footprint_xy, dtype=float) / 2
        corners = _footprint_points(p, yaw, half, FOOTPRINT_GRID[:5])
        points = np.column_stack([corners, np.full(len(corners), p[2])])
    for surface in surfaces_all:
        above = _heights_at(surface.triangles, points) - p[2]
        if ((above > SUPPORT_TOL) & (above <= margin)).any():
            return True
    return False
