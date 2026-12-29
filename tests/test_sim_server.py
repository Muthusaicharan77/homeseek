"""The sim server over ZeroMQ on a pilot home (laptop: env ``hab``, data under /mnt/work/data).

  pytest -m sim tests/test_sim_server.py

HOMESEEK_DATA points at the folder holding hssd/ and glasses/. The server runs as its own
process, so only one Habitat is alive at a time.
"""

import json
import math
import os
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from homeseek.bridge_protocol import decode, encode
from homeseek.episode import Pose2D, load_episodes, save_episodes

pytestmark = pytest.mark.sim
pytest.importorskip("habitat_sim")
zmq = pytest.importorskip("zmq")

ROOT = Path(__file__).parents[1]
DATA = Path(os.environ.get("HOMESEEK_DATA", "/mnt/work/data"))
EPISODES = load_episodes(ROOT / "data" / "episodes" / "pilot.jsonl")
# a moved train episode in the pilot home with the fewest object instances
SCENE = "107734119_175999935"
MOVED = next(e for e in EPISODES if e.scene_id == SCENE and e.move is not None)

if not (DATA / "hssd" / "scenes" / f"{SCENE}.scene_instance.json").exists():
    pytest.skip("pilot HSSD home not found", allow_module_level=True)


class Server:
    def __init__(self, episodes_path, log):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            address = f"tcp://127.0.0.1:{s.getsockname()[1]}"
        self.process = subprocess.Popen(
            [sys.executable, "-m", "homeseek.sim.server", "--data", str(DATA), "--episodes",
             str(episodes_path), "--bind", address, "--log", str(log)], cwd=ROOT)
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, 120_000)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(address)

    def ask(self, kind, **meta):
        self.socket.send_multipart(encode(kind, meta, {}))
        return decode(self.socket.recv_multipart())

    def stop(self):
        try:
            if self.process.poll() is None:
                assert self.ask("close")[0] == "close"
                assert self.process.wait(timeout=60) == 0
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.socket.close()
            self.context.term()


@pytest.fixture(scope="module")
def goal(tmp_path_factory):
    """The moved episode's goal pose, from a server of its own."""
    tmp = tmp_path_factory.mktemp("goal")
    server = Server(ROOT / "data" / "episodes" / "pilot.jsonl", tmp / "log.jsonl")
    try:
        kind, meta, _ = server.ask("reset", episode_id=MOVED.episode_id)
        assert kind == "obs", meta
        yield Pose2D(*meta["goal"])
    finally:
        server.stop()


def test_a_moved_episode_from_first_sight_to_outcome(goal, tmp_path):
    # the same episode started where the target is seen: turning away is the scripted path
    at_goal = replace(MOVED, episode_id=MOVED.episode_id + "_at_goal", start=goal)
    save_episodes(tmp_path / "episodes.jsonl", [MOVED, at_goal])
    server = Server(tmp_path / "episodes.jsonl", tmp_path / "log.jsonl")
    try:
        kind, first, arrays = server.ask("reset", episode_id=at_goal.episode_id)
        assert kind == "obs", first
        assert arrays["rgb"].shape == (480, 640, 3) and arrays["rgb"].std() > 2
        assert arrays["depth"].shape == (480, 640) and arrays["semantic"].shape == (480, 640)
        assert first["target_px"] >= 40 and not first["moved"]
        assert first["start_geodesic"] == pytest.approx(0.0, abs=0.05)
        times, obs = [first["t"]], []
        for k in range(100):  # half a turn, then stand, then turn on until it has moved
            w = 1.5 if k < 21 or k >= 60 else 0.0
            kind, meta, _ = server.ask("step", v=0.0, w=w)
            assert kind == "obs", meta
            obs.append(meta)
        times += [m["t"] for m in obs]
        moved = [m["moved"] for m in obs]
        assert sum(b and not a for a, b in zip([False, *moved], moved)) == 1
        step = moved.index(True)
        # out of sight for 2 s before it moved, and the move itself was not on camera
        assert all(m["target_px"] == 0 for m in obs[step - 19:step + 1])
        kind, outcome, _ = server.ask("finish")
        assert kind == "outcome", outcome
        assert outcome["move_step"] == step + 1 and len(outcome["trajectory"]) == 101
        assert outcome["geodesic_old_to_new"] >= 3.0 - 2.0  # approach points, 1 m each end
        assert outcome["geodesic_move_to_new"] is not None
        assert outcome["final_target_dist"] == pytest.approx(math.hypot(
            MOVED.move.new_position[0] - obs[-1]["gt_pose"][0],
            MOVED.move.new_position[1] - obs[-1]["gt_pose"][1]))
        assert set(outcome["final_distractor_px"]) == {d.instance_id for d in MOVED.distractors}

        # a second reset in the same home: time goes on, and a wall stops the robot
        kind, again, _ = server.ask("reset", episode_id=MOVED.episode_id)
        assert kind == "obs" and not again["moved"] and again["t"] > times[-1]
        assert again["gt_pose"] == pytest.approx([MOVED.start.x, MOVED.start.y,
                                                  MOVED.start.yaw])
        times.append(again["t"])
        for _ in range(600):
            _, meta, _ = server.ask("step", v=0.5, w=0.0)
            times.append(meta["t"])
            if meta["collided"]:
                break
        assert meta["collided"]
        assert all(b > a for a, b in zip(times, times[1:]))
        assert server.ask("step", v=0.5)[0] == "error"
        assert server.ask("info")[1]["episode_id"] == MOVED.episode_id
    finally:
        server.stop()
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [r["episode_id"] for r in rows] == [at_goal.episode_id, MOVED.episode_id]
    assert rows[0]["finished"] and rows[0]["move_step"] is not None
