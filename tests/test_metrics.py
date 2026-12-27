import pytest

from homeseek.metrics import EpisodeResult, spl, summarize, wilson


def _result(**changes):
    fields = {
        "episode_id": "e0",
        "planner": "p",
        "success": False,
        "wrong_instance": False,
        "shortest_path": 4.0,
        "path_length": 5.0,
        "collisions": 0,
        "moved": False,
        "recovered": None,
        "min_person_dist": None,
        "time_s": 10.0,
    }
    fields.update(changes)
    return EpisodeResult(**fields)


def test_spl():
    assert spl(True, 4.0, 5.0) == pytest.approx(0.8)
    assert spl(True, 4.0, 3.0) == pytest.approx(1.0)  # shorter than shortest: capped
    assert spl(False, 4.0, 5.0) == 0.0
    assert spl(True, 0.0, 0.0) == 1.0  # start at goal


def test_spl_start_at_goal_but_robot_moved():
    assert spl(True, 0.0, 2.0) == 1.0
    assert spl(False, 0.0, 0.0) == 0.0


def test_wilson_matches_viewshift_values():
    assert wilson(0, 10)[0] == 0.0
    assert wilson(10, 10)[1] == 1.0
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)


def test_wilson_9_of_10():
    lo, hi = wilson(9, 10)
    assert abs(lo - 0.596) < 0.005 and abs(hi - 0.982) < 0.005


def test_wilson_without_episodes_raises():
    with pytest.raises(ValueError, match="no episodes"):
        wilson(0, 0)


def test_summarize_rates():
    out = summarize([
        _result(success=True, collisions=1),
        _result(success=True, moved=True, recovered=True, path_length=8.0),
        _result(wrong_instance=True, collisions=2),
        _result(moved=True, recovered=None),
    ])
    assert out["n"] == 4
    assert out["success"] == 0.5
    assert (out["success_lo"], out["success_hi"]) == wilson(2, 4)
    assert out["spl"] == pytest.approx((0.8 + 0.5) / 4)
    assert out["wrong_instance_rate"] == 0.25
    assert out["recovery_rate"] == 0.5
    assert out["collisions_per_ep"] == 0.75
    assert out["min_person_dist_p5"] is None


def test_summarize_recovery_ignores_episodes_without_a_move():
    out = summarize([_result(moved=False, recovered=True), _result(moved=True, recovered=False)])
    assert out["recovery_rate"] == 0.0


def test_summarize_without_moved_episodes():
    assert summarize([_result()])["recovery_rate"] is None


def test_summarize_person_distance_skips_missing():
    out = summarize([_result(min_person_dist=d) for d in (1.0, None, 3.0, 2.0)])
    assert out["min_person_dist_p5"] == pytest.approx(1.1)  # linear percentile of 1, 2, 3


def test_summarize_empty_raises():
    with pytest.raises(ValueError, match="no episodes"):
        summarize([])
