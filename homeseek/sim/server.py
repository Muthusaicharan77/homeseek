"""Lockstep sim server: Habitat in env ``hab``, one client (the ROS bridge) over ZeroMQ.

  python -m homeseek.sim.server --data /mnt/work/data --episodes data/episodes/pilot.jsonl \\
      --bind tcp://127.0.0.1:5560

The world only advances on a ``step`` request (DT of sim time) or a ``reset``. Messages are
those of ``homeseek.bridge_protocol``; the request kinds and their meta:

- ``reset`` {episode_id, odom_noise, seed} -> ``obs``, with ``goal`` [x, y, yaw] (the best view
  of the target from within 1 m on the start's island) and ``start_geodesic`` to it.
- ``step`` {v, w} -> ``obs``: t, gt_pose, odom_pose, floor_z, collided, moved (the target has
  been moved, on that step or earlier), target_px, episode_id; rgb, depth, semantic.
- ``finish`` {} -> ``outcome`` (``outcome_meta``), everything needed to score the episode.
- ``info`` {} -> ``info``; ``close`` {} -> ``close``, and the server exits.

A request that cannot be served is answered with ``error`` {message}.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from homeseek.bridge_protocol import decode, encode
from homeseek.catalog import load_catalog
from homeseek.episode import Episode, Pose2D, load_episodes
from homeseek.geometry import Intrinsics, in_view
from homeseek.motion import DT, OdomNoise, clip_command, integrate
from homeseek.move_trigger import MoveTrigger
from homeseek.planners.base import Command
from homeseek.sim.home import CameraSpec, add_episode_glasses
from homeseek.sim.visibility import move_geodesic, visible_from

LOG = Path("/mnt/work/logs/sim_server.jsonl")


def _pose_list(p: Pose2D) -> list:
    return [float(p.x), float(p.y), float(p.yaw)]


def _finite(d: float | None) -> float | None:
    return float(d) if d is not None and math.isfinite(d) else None


def outcome_meta(episode_id: str, trajectory: list, move_step: int | None,
                 move_pose: Pose2D | None, target_px: int, distractor_px: dict,
                 final_pose: Pose2D, target_xy: Any, distractor_xy: dict,
                 geodesics: tuple) -> dict:
    """The ``outcome`` reply. ``trajectory`` holds [t, x, y, yaw, collided] of the start and of
    every step, so entry k is step k. ``geodesics``: (start to target, old place to new, move
    pose to new), metres; None or unreachable becomes null. Old place to new is
    ``move_geodesic``, the minimum over pairs of approach points, as the episode generator
    measures a move. The shortest path of a moved episode is geodesic_start_to_target +
    geodesic_old_to_new."""

    def dist(xy) -> float:
        return math.hypot(xy[0] - final_pose.x, xy[1] - final_pose.y)

    start_to_target, old_to_new, move_to_new = (_finite(d) for d in geodesics)
    return {"episode_id": episode_id, "trajectory": trajectory, "move_step": move_step,
            "move_pose": None if move_pose is None else _pose_list(move_pose),
            "final_target_px": target_px, "final_distractor_px": distractor_px,
            "final_target_dist": dist(target_xy),
            "final_distractor_dist": {k: dist(p) for k, p in distractor_xy.items()},
            "geodesic_start_to_target": start_to_target,
            "geodesic_old_to_new": old_to_new, "geodesic_move_to_new": move_to_new}


class SimSession:
    """The server's state and one method per request. ``home_factory(scene_id)`` makes a
    ``homeseek.sim.home.Home``; it is kept while the episodes stay in one scene."""

    def __init__(self, episodes: list, catalog: list, glasses_dir: Path,
                 home_factory: Callable, log_path: Path | None = None):
        self.episodes = {e.episode_id: e for e in episodes}
        self.catalog = {m.model_id: m for m in catalog}
        self.glasses_dir, self.home_factory = Path(glasses_dir), home_factory
        self.log_path = None if log_path is None else Path(log_path)
        self.home: Any = None
        self.scene_id: str | None = None
        self.episode: Episode | None = None
        self.objects: list = []  # target first
        self.ticks = 0  # sim time in steps, over all episodes

    def handle(self, kind: str, meta: dict) -> tuple[str, dict, dict]:
        call = {"reset": self._reset, "step": self._step, "finish": self._finish,
                "info": self._info, "close": self._close}.get(kind)
        try:
            if call is None:
                raise ValueError(f"unknown request {kind!r}")
            return call(meta)
        except Exception as error:  # noqa: BLE001 - a REP socket owes a reply to every request
            return "error", {"message": f"{type(error).__name__}: {error}"}, {}

    def close(self) -> None:
        self._end_episode()
        if self.home is not None:
            self.home.close()
            self.home = self.scene_id = None

    # requests -----------------------------------------------------------------------------

    def _reset(self, meta: dict) -> tuple:
        e = self.episodes.get(meta["episode_id"])
        if e is None:
            raise ValueError(f"no episode {meta['episode_id']!r}")
        if e.move is not None and e.move.trigger != "after_first_seen":
            raise ValueError(f"unsupported move trigger {e.move.trigger!r}")
        noise = OdomNoise(int(meta.get("seed", 0))) if meta.get("odom_noise", False) else None
        self._end_episode()
        if self.scene_id != e.scene_id:
            self.close()
            self.home, self.scene_id = self.home_factory(e.scene_id), e.scene_id
        self.objects = add_episode_glasses(self.home, e, self.catalog, self.glasses_dir)
        try:
            self._prepare(e, noise, int(meta.get("seed", 0)))
        except Exception:
            self._remove_objects()
            raise
        self.episode = e
        try:
            kind, obs, arrays = self._observe(self.pose, collided=False)
        except Exception:
            self.episode = None
            self._remove_objects()
            raise
        obs["goal"] = [*(float(c) for c in self.goal[0][:2]), float(self.goal[1])]
        obs["start_geodesic"] = _finite(self.start_geodesic)
        return kind, obs, arrays

    def _prepare(self, e: Episode, noise: OdomNoise | None, seed: int) -> None:
        """The episode's state and its geodesics, before the first frame."""
        home, target = self.home, self.objects[0]
        start = home.snap((e.start.x, e.start.y))
        if start is None:
            raise RuntimeError(f"{e.episode_id}: the start is off the navmesh")
        island = home.island(start)

        def view(position):
            found = visible_from(home, target, position, island)
            if found is None:
                raise RuntimeError(f"{e.episode_id}: the target cannot be seen at {position}")
            return found

        self.goal = view(e.target.position)
        self.start_geodesic = home.geodesic(start, self.goal[0])
        self.new_approach, self.old_to_new = None, None
        if e.move is not None:
            box = home.box(target)
            # what the view check looks at: the middle of the pair, not its contact point, which
            # a surface near the camera's height hides from the depth test (docs/problems.md)
            self.new_middle = (*e.move.new_position[:2],
                               e.move.new_position[2] + float(box[1][2] - box[0][2]) / 2)
            home.move(target, e.move.new_position, e.move.new_yaw)
            self.new_approach = view(e.move.new_position)[0]
            home.move(target, e.target.position, e.target.yaw)
            self.old_to_new = move_geodesic(home, e.target.position, e.move.new_position, island)
        self.pose = self.odom = e.start
        self.noise, self.seed = noise, seed
        self.trigger = MoveTrigger()
        self.steps = 0
        self.trajectory: list = []
        self.move_step: int | None = None
        self.move_pose: Pose2D | None = None
        self.finished = False

    def _step(self, meta: dict) -> tuple:
        self._running()
        cmd = clip_command(Command(float(meta["v"]), float(meta["w"])))
        pose, collided = self.home.try_step(self.pose, integrate(self.pose, cmd.v, cmd.w, DT))
        self.pose = pose
        # without noise the odometry is the truth, also where a wall held the robot back; with
        # noise it integrates what the wheels did, held back or not
        self.odom = (pose if self.noise is None
                     else integrate(self.odom, *self.noise.apply(cmd.v, cmd.w), DT))
        self.steps += 1
        try:
            return self._observe(pose, collided)
        except Exception:
            self._end_episode()  # a step without its frame: the trajectory is incomplete
            raise

    def _observe(self, pose: Pose2D, collided: bool) -> tuple:
        """Render the next frame, move the target if it is time, and record the pose."""
        self.ticks += 1
        t = round(self.ticks * DT, 6)
        frame = self.home.render(pose)
        target_px = self._pixels(frame, self.objects[0])
        move = self.episode.move
        if move is not None and self.move_step is None:
            camera = self.home.camera
            K = Intrinsics.from_hfov(camera.hfov, camera.width, camera.height_px)
            seen = in_view(self.new_middle, self.home.camera_matrix(pose), K, frame["depth"])
            if self.trigger.update(target_px, seen):
                self.home.move(self.objects[0], move.new_position, move.new_yaw)
                moved = self.home.render(pose)
                if self._pixels(moved, self.objects[0]) == 0:
                    self.move_step, self.move_pose = self.steps, pose
                    frame = moved
                else:  # it would appear on camera: put it back and wait
                    target = self.episode.target
                    self.home.move(self.objects[0], target.position, target.yaw)
                    self.trigger.retract()
        self.frame = frame
        self.trajectory.append([t, *_pose_list(pose), bool(collided)])
        meta = {"t": t, "gt_pose": _pose_list(pose), "odom_pose": _pose_list(self.odom),
                "floor_z": float(self.home.floor_height(pose)), "collided": bool(collided),
                "moved": self.move_step is not None, "target_px": target_px,
                "episode_id": self.episode.episode_id}
        return "obs", meta, frame

    def _finish(self, meta: dict) -> tuple:
        self._running()
        e = self.episode
        moved = self.move_step is not None
        target_at = e.move.new_position if moved else e.target.position
        move_to_new = None
        if moved:
            move_to_new = self.home.geodesic(self.home.snap((self.move_pose.x, self.move_pose.y)),
                                             self.new_approach)
        others = list(zip(e.distractors, self.objects[1:]))
        outcome = outcome_meta(
            e.episode_id, self.trajectory, self.move_step, self.move_pose,
            self._pixels(self.frame, self.objects[0]),
            {d.instance_id: self._pixels(self.frame, obj) for d, obj in others},
            self.pose, target_at[:2], {d.instance_id: d.position[:2] for d, _ in others},
            (self.start_geodesic, self.old_to_new if moved else None, move_to_new))
        self.finished = True
        return "outcome", outcome, {}

    def _info(self, meta: dict) -> tuple:
        return "info", {"episode_id": None if self.episode is None else self.episode.episode_id,
                        "t": round(self.ticks * DT, 6), "dt": DT,
                        "episodes": len(self.episodes),
                        "camera": asdict(CameraSpec() if self.home is None
                                         else self.home.camera)}, {}

    def _close(self, meta: dict) -> tuple:
        self.close()
        return "close", {}, {}

    # helpers ------------------------------------------------------------------------------

    def _running(self) -> None:
        if self.episode is None:
            raise RuntimeError("no episode: send reset first")

    def _pixels(self, frame: dict, obj: int) -> int:
        return int((frame["semantic"] == self.home.semantic_id(obj)).sum())

    def _remove_objects(self) -> None:
        for obj in self.objects:
            self.home.remove(obj)
        self.objects = []

    def _end_episode(self) -> None:
        """Log the episode that ran (one JSON line) and take its pairs out of the world, also
        if the log cannot be written."""
        if self.episode is None:
            return
        try:
            if self.log_path is not None:
                row = {"episode_id": self.episode.episode_id, "scene_id": self.scene_id,
                       "odom_noise": self.noise is not None, "seed": self.seed,
                       "steps": len(self.trajectory) - 1,
                       "collided_steps": sum(entry[4] for entry in self.trajectory),
                       "move_step": self.move_step, "finished": self.finished,
                       "final_target_px": self._pixels(self.frame, self.objects[0]),
                       "sim_time_end": round(self.ticks * DT, 6)}
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row) + "\n")
        finally:
            self.episode = None
            self._remove_objects()


def serve(session: SimSession, bind: str) -> None:
    """Answer requests until ``close``."""
    import zmq

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    try:
        socket.bind(bind)
        print(f"sim server on {bind}", flush=True)
        while True:
            frames = socket.recv_multipart()
            try:
                kind, meta, _ = decode(frames)
                reply = session.handle(kind, meta)
            except Exception as error:  # noqa: BLE001 - a broken request still gets its reply
                kind, reply = None, ("error", {"message": f"bad message: {error}"}, {})
            socket.send_multipart(encode(*reply))
            if kind == "close" and reply[0] == "close":
                return
    finally:
        session.close()
        socket.close(linger=1000)
        context.term()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="holds hssd/ and glasses/")
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=Path("data/glasses/catalog.json"))
    ap.add_argument("--bind", default="tcp://127.0.0.1:5560")
    ap.add_argument("--log", type=Path, default=LOG)
    a = ap.parse_args()

    from homeseek.sim.home import Home

    session = SimSession(load_episodes(a.episodes), load_catalog(a.catalog),
                         a.data / "glasses", lambda scene: Home(a.data / "hssd", scene),
                         log_path=a.log)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # run the finally blocks
    serve(session, a.bind)


if __name__ == "__main__":
    main()
