"""One HSSD home in habitat-sim, seen and walked in the world frame.

Everything going in and out is in the world frame (REP-103, z up); Habitat coordinates stay in
this module and pass only through ``homeseek.geometry``. habitat_sim is imported lazily.

Physics is enabled only so that habitat-sim hands out its object wrappers (with physics off its
getters return None for scene objects); nothing ever steps the simulation. Scene objects are
static; added glasses are kinematic and therefore not part of the navmesh. The navmesh is built
once, without glasses: a pair of glasses is far lower than the agent's step height, so a robot
would drive over the spot, and glasses lie on furniture anyway.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from homeseek.catalog import GlassesModel, model_path
from homeseek.episode import Episode, Pose2D
from homeseek.geometry import (
    camera_pose_matrix,
    habitat_quat_to_yaw,
    habitat_to_world,
    world_to_habitat,
    yaw_to_habitat_quat,
)
from homeseek.glb import glb_triangles, read_glb
from homeseek.hssd import DATASET_CONFIG

NVIDIA_EGL = Path("/usr/local/nvidia/lib64/libEGL_nvidia.so.0")  # Kaggle
AGENT_RADIUS = 0.25  # m
AGENT_HEIGHT = 1.4  # m
GLASSES_SEMANTIC_BASE = 10_000  # semantic ids of added glasses start here
SNAP_TOL = 0.1  # m: a pose snapped further than this keeps the ground-floor height
COLLIDED_TOL = 0.01  # m: a step ending further from where it aimed hit something
DOOR, EYEGLASSES = "door", "eyeglasses"  # HSSD main_category values taken out of the world


def gpu_device_id() -> int:
    """CUDA device 0 on NVIDIA (Kaggle); -1 lets EGL pick the device on AMD/Intel (laptop), where
    asking for a CUDA device fails with "unable to find CUDA device 0"."""
    return 0 if NVIDIA_EGL.exists() else -1


def setup_gpu_egl() -> None:
    """Register the NVIDIA EGL vendor library (Kaggle only registers Mesa's)."""
    import os

    if "__EGL_VENDOR_LIBRARY_FILENAMES" in os.environ or not NVIDIA_EGL.exists():
        return
    icd = Path("/tmp/10_nvidia_egl.json")
    icd.write_text(json.dumps({"file_format_version": "1.0.0",
                               "ICD": {"library_path": str(NVIDIA_EGL)}}))
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)


@dataclass(frozen=True)
class CameraSpec:
    height: float = 1.25  # m above the floor
    hfov: float = 79.0  # degrees
    pitch_deg: float = -20.0  # negative looks down
    width: int = 640
    height_px: int = 480


def _box_corners(lo: Any, hi: Any) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                     for z in (lo[2], hi[2])], dtype=float)


def glasses_bounds(model: GlassesModel, model_dir: Path) -> np.ndarray:
    """(2, 3) min and max of a catalogue model in its Habitat object frame (scale applied).

    Taken from the mesh, not from habitat-sim's box of per-mesh boxes, which is loose for GLBs
    whose nodes are turned and would leave a pair hovering over the table or sunk into it.
    """
    glb = model_path(model, model_dir)
    config = json.loads(glb.with_name(model.model_id + ".object_config.json").read_text())
    for key, default in (("up", (0, 1, 0)), ("front", (0, 0, -1))):
        if not np.allclose(config.get(key, default), default):
            raise ValueError(f"model {model.model_id}: {key} must be Habitat's default")
    points = glb_triangles(*read_glb(glb)).reshape(-1, 3) * np.asarray(config.get("scale", 1.0))
    return np.array([points.min(axis=0), points.max(axis=0)])


class Home:
    """An HSSD scene with an RGB-D + semantic camera on a navmesh agent."""

    def __init__(self, data_dir: Path, scene_id: str, camera: CameraSpec = CameraSpec(),
                 seed: int = 0, open_doors: bool = True, remove_scene_glasses: bool = True):
        """``open_doors`` takes the scene's doors (HSSD main_category "door") out before the
        navmesh is built: closed doors split a home into rooms the robot cannot leave.
        ``remove_scene_glasses`` takes out the scene's own eyeglasses (main_category
        "eyeglasses"): a pair no episode lists could match the query (docs/decisions.md).
        Removed instances have no box in ``obstacle_boxes`` and are listed by
        ``removed_instances``; instance indices stay those of the scene's ``object_instances``.
        Scene id "NONE" gives an empty world without a navmesh, for rendering glasses alone
        (``render`` then needs ``floor_z``)."""
        import habitat_sim

        setup_gpu_egl()
        self.data_dir, self.scene_id = Path(data_dir), scene_id
        self.camera = camera
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_dataset_config_file = str(Path(data_dir) / DATASET_CONFIG)
        cfg.scene_id = scene_id
        cfg.enable_physics = True
        cfg.gpu_device_id = gpu_device_id()
        specs = []
        for uuid, kind in (("rgb", habitat_sim.SensorType.COLOR),
                           ("depth", habitat_sim.SensorType.DEPTH),
                           ("semantic", habitat_sim.SensorType.SEMANTIC)):
            s = habitat_sim.CameraSensorSpec()
            s.uuid, s.sensor_type = uuid, kind
            s.resolution = [camera.height_px, camera.width]
            s.position = [0.0, float(camera.height), 0.0]
            s.orientation = [math.radians(camera.pitch_deg), 0.0, 0.0]
            s.hfov = float(camera.hfov)
            specs.append(s)
        agent = habitat_sim.agent.AgentConfiguration()
        agent.height, agent.radius = AGENT_HEIGHT, AGENT_RADIUS
        agent.sensor_specifications = specs
        self._sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
        try:
            self._rom = self._sim.get_rigid_object_manager()
            self._scene_ids = sorted(self._rom.get_object_id_by_handle(h)
                                     for h in self._rom.get_object_handles())
            self._local_boxes: dict[int, np.ndarray] = {}  # object id -> glasses box
            self._removed: dict[int, str] = {}  # object id -> category, taken out
            empty = scene_id == "NONE"
            remove = {c for c, on in ((DOOR, open_doors), (EYEGLASSES, remove_scene_glasses))
                      if on}
            if remove and not empty:
                for obj_id, category in self._ids_with_category(remove):
                    self._removed[obj_id] = category
                    self._rom.remove_object_by_id(obj_id)
            ns = habitat_sim.NavMeshSettings()
            ns.set_defaults()
            ns.agent_radius, ns.agent_height = AGENT_RADIUS, AGENT_HEIGHT
            ns.include_static_objects = True
            if not empty and not self._sim.recompute_navmesh(self._sim.pathfinder, ns):
                raise RuntimeError(f"navmesh build failed for {scene_id}")
            self._sim.pathfinder.seed(seed)
        except Exception:
            self._sim.close()
            raise
        self._templates: dict[str, int] = {}
        self._anchors: dict[int, np.ndarray] = {}  # object id -> rest point in object frame
        self._bounds: dict[str, np.ndarray] = {}  # model id -> glasses box, object frame
        self._next_semantic = GLASSES_SEMANTIC_BASE

    # objects ------------------------------------------------------------------------------

    def _ids_with_category(self, categories: set) -> list[tuple[int, str]]:
        """(object id, category) of the scene instances whose model's HSSD main_category is
        one of these."""
        from homeseek.hssd import ObjectIndex

        scene = json.loads((self.data_dir / "scenes" / f"{self.scene_id}.scene_instance.json")
                           .read_text())
        index = ObjectIndex.from_csv(self.data_dir / "semantics" / "objects.csv")
        found = []
        for obj_id, instance in zip(self._scene_ids, scene["object_instances"]):
            model_id = instance["template_name"].rsplit("/", 1)[-1]
            category = index.category(model_id)
            if category in categories:
                handle = self._object(obj_id).handle
                if not handle.startswith(model_id):
                    raise RuntimeError(f"object {obj_id} ({handle}) is not instance {model_id}")
                found.append((obj_id, category))
        return found

    def doors_removed(self) -> int:
        return sum(c == DOOR for c in self._removed.values())

    def scene_glasses_removed(self) -> int:
        return sum(c == EYEGLASSES for c in self._removed.values())

    def removed_instances(self) -> dict[int, str]:
        """Instance index (into ``object_instances``) -> HSSD category of each instance taken
        out of the world."""
        return {i: self._removed[obj_id] for i, obj_id in enumerate(self._scene_ids)
                if obj_id in self._removed}

    def _object(self, obj_id: int):
        obj = self._rom.get_object_by_id(obj_id)
        if obj is None:
            raise KeyError(f"no object {obj_id}")
        return obj

    def add_glasses(self, model: GlassesModel, model_dir: Path, position_world: Any,
                    yaw: float) -> int:
        """Put a catalogue model with the bottom centre of its box at the position (world),
        lenses facing the yaw; returns its object id. Each pair gets its own semantic id."""
        import habitat_sim

        if model.model_id not in self._templates:
            config = model_path(model, model_dir).with_name(model.model_id
                                                            + ".object_config.json")
            manager = self._sim.get_object_template_manager()
            ids = manager.load_configs(str(config))
            if not ids:
                raise ValueError(f"cannot load {config}")
            # keep the mesh where its file puts it: by default habitat-sim moves it by its
            # centre of mass, which sank some pairs into the table (docs/problems.md)
            template = manager.get_template_by_id(ids[0])
            template.compute_COM_from_shape = False
            template.com = mn_vector((0.0, 0.0, 0.0))
            self._templates[model.model_id] = manager.register_template(template)
        obj = self._rom.add_object_by_template_id(self._templates[model.model_id])
        if obj is None:
            raise RuntimeError(f"cannot add model {model.model_id}")
        obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
        obj.semantic_id = self._next_semantic
        self._next_semantic += 1
        lo, hi = self._bounds.setdefault(model.model_id, glasses_bounds(model, model_dir))
        self._local_boxes[obj.object_id] = np.array([lo, hi])
        self._anchors[obj.object_id] = np.array([(lo[0] + hi[0]) / 2, lo[1],
                                                 (lo[2] + hi[2]) / 2])
        self.move(obj.object_id, position_world, yaw)
        return int(obj.object_id)

    def move(self, obj_id: int, position_world: Any, yaw: float) -> None:
        import magnum as mn

        obj = self._object(obj_id)
        w, x, y, z = (float(c) for c in yaw_to_habitat_quat(yaw))
        q = mn.Quaternion(mn.Vector3(x, y, z), w)
        anchor = np.array(q.transform_vector(mn_vector(self._anchors[obj_id])))
        obj.rotation = q
        obj.translation = mn_vector(world_to_habitat(position_world) - anchor)

    def remove(self, obj_id: int) -> None:
        self._object(obj_id)
        self._rom.remove_object_by_id(obj_id)
        self._anchors.pop(obj_id, None)
        self._local_boxes.pop(obj_id, None)

    def position(self, obj_id: int) -> np.ndarray:
        """Where the object rests (bottom centre of its box), world frame."""
        obj = self._object(obj_id)
        anchor = obj.rotation.transform_vector(mn_vector(self._anchors[obj_id]))
        return habitat_to_world(np.array(obj.translation) + np.array(anchor))

    def yaw(self, obj_id: int) -> float:
        q = self._object(obj_id).rotation
        return habitat_quat_to_yaw((q.scalar, *q.vector))

    def semantic_id(self, obj_id: int) -> int:
        return int(self._object(obj_id).semantic_id)

    def set_semantic_id(self, obj_id: int, semantic_id: int) -> None:
        self._object(obj_id).semantic_id = int(semantic_id)

    def scene_object_ids(self) -> list[int]:
        """Object ids of the scene's instances; entry i belongs to ``object_instances[i]``
        (also for instances taken out of the world)."""
        return list(self._scene_ids)

    def scene_semantic_ids(self) -> set:
        return {int(self._object(i).semantic_id) for i in self._scene_ids
                if i not in self._removed}

    def box(self, obj_id: int) -> np.ndarray:
        """(2, 3) world min and max of an object's axis-aligned box."""
        obj = self._object(obj_id)
        if obj_id in self._local_boxes:
            lo, hi = self._local_boxes[obj_id]
        else:  # habitat's box of the meshes' boxes: loose where a GLB's nodes are turned
            bb = obj.root_scene_node.cumulative_bb
            lo, hi = bb.min, bb.max
        T = obj.transformation
        hab = [np.array(T.transform_point(mn_vector(c))) for c in _box_corners(lo, hi)]
        world = habitat_to_world(np.array(hab))
        return np.array([world.min(axis=0), world.max(axis=0)])

    def obstacle_boxes(self) -> dict[int, np.ndarray]:
        """World boxes of the scene objects in the world, by instance index: ``boxes[i]``
        belongs to ``object_instances[i]``; instances taken out (``removed_instances``) have
        none."""
        return {i: self.box(obj_id) for i, obj_id in enumerate(self._scene_ids)
                if obj_id not in self._removed}

    # camera -------------------------------------------------------------------------------

    def _floor(self, pose: Pose2D) -> float:
        snapped = self.snap((pose.x, pose.y))
        if snapped is not None and np.hypot(snapped[0] - pose.x, snapped[1] - pose.y) < SNAP_TOL:
            return float(snapped[2])
        return 0.0

    def camera_matrix(self, pose: Pose2D) -> np.ndarray:
        """4x4 camera-to-world transform of ``render(pose)``, optical frame (x right, y down,
        z forward), with the camera's height and pitch."""
        return camera_pose_matrix(pose, self.camera.height, self.camera.pitch_deg,
                                  self._floor(pose))

    def render(self, pose: Pose2D, floor_z: float | None = None) -> dict[str, np.ndarray]:
        """RGB (H, W, 3) uint8, depth (H, W) float32 metres, semantic (H, W) int32 from a robot
        pose. The robot stands on the navmesh under the pose, or on the ground floor (z = 0),
        unless ``floor_z`` gives the height it stands at."""
        import habitat_sim
        import quaternion

        z = self._floor(pose) if floor_z is None else float(floor_z)
        state = habitat_sim.AgentState()
        state.position = world_to_habitat((pose.x, pose.y, z))
        state.rotation = quaternion.quaternion(*yaw_to_habitat_quat(pose.yaw))
        self._sim.get_agent(0).set_state(state, reset_sensors=True)
        obs = self._sim.get_sensor_observations()
        return {"rgb": np.ascontiguousarray(obs["rgb"][..., :3], dtype=np.uint8),
                "depth": np.asarray(obs["depth"], dtype=np.float32),
                "semantic": np.asarray(obs["semantic"]).astype(np.int32)}

    # navmesh ------------------------------------------------------------------------------

    @staticmethod
    def _hab(xy: Any) -> np.ndarray:
        p = np.asarray(xy, dtype=float)
        if p.shape == (2,):
            p = np.array([p[0], p[1], 0.0])
        return world_to_habitat(p)

    def try_step(self, pose: Pose2D, target: Pose2D) -> tuple[Pose2D, bool]:
        """Drive from ``pose`` towards ``target`` on the navmesh, sliding along its edges:
        (where the robot gets, with the target's yaw; whether it ended more than
        COLLIDED_TOL from the target)."""
        z = self._floor(pose)
        got = np.array(self._sim.pathfinder.try_step(world_to_habitat((pose.x, pose.y, z)),
                                                     world_to_habitat((target.x, target.y, z))))
        if not np.all(np.isfinite(got)):
            return Pose2D(pose.x, pose.y, target.yaw), True
        x, y, _ = habitat_to_world(got)
        collided = math.hypot(x - target.x, y - target.y) > COLLIDED_TOL
        return Pose2D(float(x), float(y), target.yaw), collided

    def floor_height(self, pose: Pose2D) -> float:
        """The height the robot stands at under this pose (as ``render`` places it)."""
        return self._floor(pose)

    def navigable(self, xy: Any) -> bool:
        """Whether the floor point (z 0 unless given) is on the navmesh."""
        return bool(self._sim.pathfinder.is_navigable(self._hab(xy)))

    def snap(self, xy: Any) -> np.ndarray | None:
        """The closest navmesh point (world x, y, z), or None."""
        p = np.array(self._sim.pathfinder.snap_point(self._hab(xy)))
        return habitat_to_world(p) if np.all(np.isfinite(p)) else None

    def island(self, xy: Any) -> int:
        return int(self._sim.pathfinder.get_island(self._hab(xy)))

    def geodesic(self, a_xy: Any, b_xy: Any) -> float:
        """Shortest path length on the navmesh; inf if a point is off it or unreachable."""
        import habitat_sim

        if not (self.navigable(a_xy) and self.navigable(b_xy)):
            return math.inf
        path = habitat_sim.ShortestPath()
        path.requested_start, path.requested_end = self._hab(a_xy), self._hab(b_xy)
        if not self._sim.pathfinder.find_path(path):
            return math.inf
        d = float(path.geodesic_distance)
        return d if math.isfinite(d) else math.inf

    def random_navigable(self, rng: Any, island: int = -1) -> np.ndarray:
        """A random navmesh point (world x, y, z), on one island if given (-1: any).
        ``rng`` has ``random()``."""
        self._sim.pathfinder.seed(int(rng.random() * 2**31))
        p = self._sim.pathfinder.get_random_navigable_point(max_tries=100, island_index=island)
        return habitat_to_world(np.array(p))

    def largest_island(self) -> int:
        """Index of the navmesh island with the largest area."""
        pf = self._sim.pathfinder
        return max(range(pf.num_islands), key=lambda i: (pf.island_area(i), -i))

    def navmesh_map(self, meters_per_pixel: float = 0.05,
                    z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Top-down navigable mask (rows, cols) at floor height z, and the world (x, y) of
        pixel (0, 0). Rows run along world -x, columns along world -y: Habitat +z and +x."""
        pf = self._sim.pathfinder
        lower = np.array(pf.get_bounds()[0])
        mask = np.asarray(pf.get_topdown_view(meters_per_pixel, float(z)), dtype=bool)
        return mask, habitat_to_world(lower)[:2]

    def close(self) -> None:
        self._sim.close()


def add_episode_glasses(home: Any, episode: Episode, catalog: dict, model_dir: Path) -> list:
    """Put an episode's pairs where it starts: object ids, the target first, then the
    distractors in order. ``catalog`` maps model id to model. On failure none stay."""
    ids: list = []
    try:
        for p in (episode.target, *episode.distractors):
            ids.append(home.add_glasses(catalog[p.model_id], model_dir, p.position, p.yaw))
    except Exception:
        for i in ids:
            home.remove(i)
        raise
    return ids


def mn_vector(v: Any):
    import magnum as mn

    return mn.Vector3(*(float(c) for c in v))
