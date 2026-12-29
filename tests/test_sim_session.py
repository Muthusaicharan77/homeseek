"""The sim server's episode logic on a fake home (no Habitat, no zmq)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from homeseek.bridge_protocol import decode, encode
from homeseek.catalog import load_catalog
from homeseek.episode import Episode, MoveEvent, ObjectPlacement, Pose2D
from homeseek.geometry import camera_pose_matrix
from homeseek.sim.home import CameraSpec
from homeseek.sim.server import SimSession, outcome_meta

CATALOG = load_catalog(Path(__file__).parents[1] / "data" / "glasses" / "catalog.json")
WALL_X = 6.0


class FakeHome:
    """A flat open floor with a wall at x = WALL_X. A pair is seen (100 px) within 2 m and
    39.5 degrees of the heading; depth is 10 m everywhere."""

    made = 0

    def __init__(self, scene_id):
        FakeHome.made += 1
        self.scene_id, self.camera, self.closed = scene_id, CameraSpec(), False
        self.objects, self._next = {}, 0

    def add_glasses(self, model, model_dir, position, yaw):
        self._next += 1
        self.objects[self._next] = np.array(position, dtype=float)
        return self._next

    def move(self, obj, position, yaw):
        self.objects[obj] = np.array(position, dtype=float)

    def remove(self, obj):
        del self.objects[obj]

    def box(self, obj):
        p = self.objects[obj]
        return np.array([p - (0.07, 0.07, 0.0), p + (0.07, 0.07, 0.05)])

    def semantic_id(self, obj):
        return 10_000 + obj

    def snap(self, xy):
        return np.array([min(float(xy[0]), WALL_X), float(xy[1]), 0.0])

    def island(self, p):
        return 0

    def geodesic(self, a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def camera_matrix(self, pose):
        return camera_pose_matrix(pose, 1.25, -20.0)

    def floor_height(self, pose):
        return 0.0

    def try_step(self, pose, target):
        x = min(target.x, WALL_X)
        return Pose2D(x, target.y, target.yaw), abs(x - target.x) > 0.01

    def render(self, pose):
        semantic = np.zeros((480, 640), np.int32)
        for obj, p in self.objects.items():
            d = math.hypot(p[0] - pose.x, p[1] - pose.y)
            bearing = math.atan2(p[1] - pose.y, p[0] - pose.x) - pose.yaw
            if d <= 2.0 and abs(math.remainder(bearing, 2 * math.pi)) <= math.radians(39.5):
                semantic[obj, :100] = self.semantic_id(obj)
        return {"rgb": np.zeros((480, 640, 3), np.uint8),
                "depth": np.full((480, 640), 10.0, np.float32), "semantic": semantic}

    def close(self):
        self.closed = True


def placement(instance_id, xyz):
    return ObjectPlacement(instance_id, CATALOG[0].model_id, "glasses", "x", xyz, 0.0)


def episode(episode_id="s_0001", scene="s", moved=True, start=(0.0, 0.0, 0.0),
            trigger="after_first_seen"):
    # target 1.5 m ahead of the start, one look-alike to the left, the new place far behind
    move = MoveEvent(trigger, (-5.0, 0.0, 0.8), 0.0, False) if moved else None
    return Episode(episode_id, scene, "train", Pose2D(*start), "x",
                   placement("target", (1.5, 0.0, 0.8)),
                   [placement("distractor_0", (0.0, 4.0, 0.8))], move, [], 1)


@pytest.fixture
def session(tmp_path):
    episodes = [episode(), episode("s_0002", moved=False), episode("t_0001", scene="t"),
                episode("s_step", trigger="step:3")]
    s = SimSession(episodes, CATALOG, tmp_path / "glasses", FakeHome,
                   log_path=tmp_path / "logs" / "sim.jsonl")
    yield s
    s.close()


def ask(session, kind, **meta):
    """Through the wire format, as the server's loop does it."""
    return decode(encode(*session.handle(kind, meta)))


def reset(session, episode_id="s_0001", noise=False, seed=0):
    return ask(session, "reset", episode_id=episode_id, odom_noise=noise, seed=seed)


def turn_away(session, steps=40):
    """Turn to face backwards-left, away from the target; the new place is behind the start."""
    out = [ask(session, "step", v=0.0, w=1.5) for _ in range(10)]  # 1.5 rad: facing +y
    out += [ask(session, "step", v=0.0, w=0.0) for _ in range(steps - 10)]
    return out


def test_reset_gives_the_observation_goal_and_geodesic(session):
    kind, meta, arrays = reset(session)
    assert kind == "obs" and meta["episode_id"] == "s_0001"
    assert meta["gt_pose"] == meta["odom_pose"] == [0.0, 0.0, 0.0]
    assert meta["collided"] is False and meta["moved"] is False
    assert meta["target_px"] == 100 and meta["floor_z"] == 0.0
    assert arrays["rgb"].shape == (480, 640, 3) and arrays["semantic"].dtype == np.int32
    x, y, yaw = meta["goal"]
    assert math.hypot(x - 1.5, y) <= 1.0 + 1e-9
    assert math.remainder(yaw - math.atan2(-y, 1.5 - x), 2 * math.pi) == pytest.approx(0)
    assert meta["start_geodesic"] == pytest.approx(math.hypot(x, y))


def test_the_move_fires_once_out_of_sight(session):
    reset(session)
    obs = turn_away(session)
    moved = [m["moved"] for _, m, _ in obs]
    px = [m["target_px"] for _, m, _ in obs]
    first_gone = px.index(0)
    assert moved.index(True) == first_gone + 19 and all(moved[moved.index(True):])
    _, outcome, _ = ask(session, "finish")
    assert outcome["move_step"] == first_gone + 20  # steps count from 1
    assert outcome["move_pose"] == pytest.approx([0.0, 0.0, 1.5])
    np.testing.assert_allclose(session.home.objects[session.objects[0]], (-5.0, 0.0, 0.8))


def test_the_move_waits_while_the_new_place_is_in_view(session):
    reset(session)
    # 21 steps of 0.15 rad: turn to face -x, where the new place is, and stay there
    obs = [ask(session, "step", v=0.0, w=1.5) for _ in range(21)]
    obs += [ask(session, "step", v=0.0, w=0.0) for _ in range(30)]
    assert not any(m["moved"] for _, m, _ in obs)
    obs = [ask(session, "step", v=0.0, w=1.5) for _ in range(10)]  # look away from it
    assert obs[-1][1]["moved"]


def test_the_outcome_after_a_move(session):
    _, first, _ = reset(session)
    turn_away(session)
    kind, o, _ = ask(session, "finish")
    assert kind == "outcome" and o["episode_id"] == "s_0001"
    assert len(o["trajectory"]) == 41  # the start and 40 steps
    t, x, y, yaw, collided = o["trajectory"][0]
    assert (t, x, y, yaw, collided) == (first["t"], 0.0, 0.0, 0.0, False)
    assert o["final_target_px"] == 0
    assert o["final_distractor_px"] == {"distractor_0": 0}
    assert o["final_target_dist"] == pytest.approx(5.0)  # the target's current place
    assert o["final_distractor_dist"] == {"distractor_0": pytest.approx(4.0)}
    assert o["geodesic_start_to_target"] == first["start_geodesic"]
    assert 4.0 <= o["geodesic_move_to_new"] <= 6.0  # from the origin to within 1 m of (-5, 0)
    # the nearest approach points of the two places, (0.5, 0) and (-4, 0), as the generator has it
    assert o["geodesic_old_to_new"] == pytest.approx(4.5)


def test_the_outcome_without_a_move(session):
    reset(session, "s_0002")
    turn_away(session)
    _, o, _ = ask(session, "finish")
    assert o["move_step"] is None and o["move_pose"] is None
    assert o["geodesic_old_to_new"] is None and o["geodesic_move_to_new"] is None
    assert o["final_target_dist"] == pytest.approx(1.5)


def test_outcome_meta_turns_unreachable_into_null():
    o = outcome_meta("e", [[0.1, 0.0, 0.0, 0.0, False]], None, None, 0, {"d": 5},
                     Pose2D(0.0, 0.0, 0.0), (3.0, 4.0), {"d": (0.0, 2.0)},
                     (math.inf, None, None))
    assert o["final_target_dist"] == 5.0 and o["final_distractor_dist"] == {"d": 2.0}
    assert o["geodesic_start_to_target"] is None
    json.dumps(o, allow_nan=False)


def test_time_never_goes_back_and_homes_are_reused(session):
    FakeHome.made = 0
    times = [reset(session)[1]["t"]]
    times += [ask(session, "step", v=0.1, w=0.0)[1]["t"] for _ in range(3)]
    first = session.home
    times.append(reset(session)[1]["t"])
    times.append(reset(session, "s_0002")[1]["t"])
    assert FakeHome.made == 1 and len(first.objects) == 2  # the old pairs were removed
    times.append(reset(session, "t_0001")[1]["t"])
    assert FakeHome.made == 2 and first.closed
    np.testing.assert_allclose(np.diff(times), 0.1)


def test_commands_are_clipped_and_a_wall_collides(session):
    reset(session)
    _, meta, _ = ask(session, "step", v=9.0, w=0.0)
    assert meta["gt_pose"] == pytest.approx([0.05, 0.0, 0.0]) and not meta["collided"]
    hit = [ask(session, "step", v=0.5, w=0.0)[1] for _ in range(130)]
    assert hit[-1]["collided"] and hit[-1]["gt_pose"][0] == WALL_X
    assert hit[-1]["odom_pose"] == hit[-1]["gt_pose"]  # without noise odometry is the truth


def test_noisy_odometry_drifts_and_repeats(session):
    def run(seed):
        reset(session, noise=True, seed=seed)
        return [ask(session, "step", v=0.5, w=0.3)[1] for _ in range(100)]

    a, b, c = run(4), run(4), run(5)
    assert [m["odom_pose"] for m in a] == [m["odom_pose"] for m in b]
    assert a[-1]["odom_pose"] != c[-1]["odom_pose"]
    assert a[-1]["odom_pose"] != a[-1]["gt_pose"]
    assert math.dist(a[-1]["odom_pose"][:2], a[-1]["gt_pose"][:2]) < 0.5


def test_one_log_line_per_episode(session, tmp_path):
    reset(session)
    turn_away(session)
    ask(session, "finish")
    reset(session, "s_0002")
    session.close()
    rows = [json.loads(line) for line in
            (tmp_path / "logs" / "sim.jsonl").read_text().splitlines()]
    assert [r["episode_id"] for r in rows] == ["s_0001", "s_0002"]
    assert rows[0]["steps"] == 40 and rows[0]["move_step"] is not None
    assert rows[0]["finished"] is True and rows[1]["finished"] is False


def test_requests_that_cannot_be_served_answer_with_an_error(session):
    for kind, meta in (("step", {"v": 0.0, "w": 0.0}), ("finish", {}),
                       ("reset", {"episode_id": "nope"}), ("reset", {}), ("dance", {}),
                       ("reset", {"episode_id": "s_step"})):
        kind, meta, _ = ask(session, kind, **meta)
        assert kind == "error" and meta["message"]
    reset(session)
    for meta in ({"v": 0.1}, {"v": float("nan"), "w": 0.0}):
        assert session.handle("step", meta)[0] == "error"
    kind, meta, _ = ask(session, "info")
    assert kind == "info" and meta["episode_id"] == "s_0001" and meta["dt"] == 0.1
    assert ask(session, "close")[0] == "close"


def test_a_reset_that_fails_at_the_first_frame_leaves_nothing_behind(session):
    reset(session)
    home, render = session.home, session.home.render

    def broken(pose):  # the views of the target work, the first frame of the episode does not
        if session.episode is not None:
            raise RuntimeError("render failed")
        return render(pose)

    home.render = broken
    assert reset(session, "s_0002")[0] == "error"
    assert not home.objects
    assert ask(session, "step", v=0.0, w=0.0)[0] == "error"
    home.render = render
    assert reset(session, "s_0002")[0] == "obs" and len(home.objects) == 2


def test_the_view_check_looks_at_the_middle_of_the_pair(session, monkeypatch):
    seen = []
    monkeypatch.setattr("homeseek.sim.server.in_view",
                        lambda point, *_: bool(seen.append(tuple(point))))
    reset(session)
    assert seen == [pytest.approx((-5.0, 0.0, 0.825))]


def test_a_move_that_would_be_on_camera_is_taken_back(session, monkeypatch):
    # the depth check is fooled: it never sees the new place, though the camera does
    monkeypatch.setattr("homeseek.sim.server.in_view", lambda *_: False)
    near = episode("s_near")  # a new place the fake camera can see (within 2 m), behind
    near.move.new_position = (-1.5, 0.0, 0.8)
    session.episodes[near.episode_id] = near
    reset(session, near.episode_id)
    obs = [ask(session, "step", v=0.0, w=1.5) for _ in range(21)]  # face the new place
    obs += [ask(session, "step", v=0.0, w=0.0) for _ in range(20)]
    home, target = session.home, session.objects[0]
    original = home.render
    assert not any(m["moved"] for _, m, _ in obs)
    assert all((a["semantic"] != home.semantic_id(target)).all() for _, _, a in obs[5:])
    np.testing.assert_allclose(home.objects[target], (1.5, 0.0, 0.8))  # back where it was
    assert home.render == original
    obs = [ask(session, "step", v=0.0, w=1.5) for _ in range(10)]  # look away: now it moves
    assert obs[-1][1]["moved"] and all(m["target_px"] == 0 for _, m, _ in obs)
    _, o, _ = ask(session, "finish")
    assert o["move_step"] > 41


def test_a_render_that_fails_in_a_step_ends_the_episode(session, tmp_path):
    reset(session)
    ask(session, "step", v=0.1, w=0.0)
    render = session.home.render

    def broken(pose):
        raise RuntimeError("render failed")

    session.home.render = broken
    assert ask(session, "step", v=0.1, w=0.0)[0] == "error"
    session.home.render = render
    assert ask(session, "finish")[0] == "error" and not session.home.objects
    assert ask(session, "step", v=0.0, w=0.0)[0] == "error"
    row = json.loads((tmp_path / "logs" / "sim.jsonl").read_text())
    assert row["steps"] == 1 and row["finished"] is False
    assert reset(session)[0] == "obs"


def test_a_log_that_cannot_be_written_does_not_wedge_the_server(session, tmp_path):
    session.log_path = tmp_path  # a folder
    reset(session)
    assert reset(session, "s_0002")[0] == "error"
    assert reset(session, "s_0002")[0] == "obs" and len(session.home.objects) == 2
    assert ask(session, "close")[0] == "error"
    assert ask(session, "close")[0] == "close"
    session.log_path = None


def test_a_finish_that_fails_is_not_logged_as_finished(session, tmp_path):
    reset(session)
    turn_away(session)
    geodesic = session.home.geodesic
    session.home.geodesic = lambda a, b: 1 / 0
    assert ask(session, "finish")[0] == "error"
    session.home.geodesic = geodesic
    session.close()
    assert json.loads((tmp_path / "logs" / "sim.jsonl").read_text())["finished"] is False
