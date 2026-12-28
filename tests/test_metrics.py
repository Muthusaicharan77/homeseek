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
        "extra_path_after_move": None,
        "person_collisions": None,
        "personal_space_s": None,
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


def test_summarize_extra_path_and_people_fields():
    out = summarize([
        _result(moved=True, recovered=True, extra_path_after_move=2.0),
        _result(moved=True, recovered=False, extra_path_after_move=4.0),
        _result(person_collisions=1, personal_space_s=3.0),
        _result(person_collisions=0, personal_space_s=1.0),
    ])
    assert out["extra_path_after_move"] == pytest.approx(3.0)
    assert out["person_collisions_per_ep"] == pytest.approx(0.5)
    assert out["personal_space_s"] == pytest.approx(2.0)


def test_summarize_optional_fields_absent_are_none():
    out = summarize([_result()])
    assert out["extra_path_after_move"] is None
    assert out["person_collisions_per_ep"] is None
    assert out["personal_space_s"] is None


def test_summarize_rejects_mixed_planners():
    with pytest.raises(ValueError, match="planner"):
        summarize([_result(planner="nav2"), _result(planner="ppo")])


def test_results_jsonl_round_trip(tmp_path):
    from homeseek.metrics import load_results, save_results

    results = [
        _result(),
        _result(episode_id="e1", success=True, moved=True, recovered=True,
                extra_path_after_move=1.5, person_collisions=2, personal_space_s=0.5,
                min_person_dist=0.3),
    ]
    save_results(tmp_path / "r.jsonl", results)
    assert load_results(tmp_path / "r.jsonl") == results


def _record_line(**changes):
    import dataclasses
    import json

    record = dataclasses.asdict(_result())
    record.update(changes)
    for key in [k for k, v in changes.items() if v is _DROP]:
        del record[key]
    return json.dumps(record)


_DROP = object()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"success": 1}, "success"),
        ({"collisions": 1.5}, "collisions"),
        ({"collisions": True}, "collisions"),
        ({"time_s": "10"}, "time_s"),
        ({"recovered": "yes"}, "recovered"),
        ({"person_collisions": 0.5}, "person_collisions"),
        ({"extra": 1}, "unknown field 'extra'"),
        ({"planner": _DROP}, "missing field 'planner'"),
    ],
)
def test_load_results_is_strict(tmp_path, changes, message):
    from homeseek.metrics import ResultFormatError, load_results

    path = tmp_path / "r.jsonl"
    path.write_text(_record_line() + "\n\n" + _record_line(**changes) + "\n")
    with pytest.raises(ResultFormatError, match=rf"line 3.*{message}"):
        load_results(path)


def test_load_results_rejects_non_finite_and_bad_json(tmp_path):
    from homeseek.metrics import ResultFormatError, load_results

    path = tmp_path / "r.jsonl"
    path.write_text(_record_line().replace('"path_length": 5.0', '"path_length": NaN') + "\n")
    with pytest.raises(ResultFormatError, match="path_length"):
        load_results(path)
    path.write_text("{not json\n")
    with pytest.raises(ResultFormatError, match="line 1"):
        load_results(path)
