from __future__ import annotations

import json
from pathlib import Path

import pytest

from homeseek.episode import EpisodeFormatError, Pose2D, load_episodes, save_episodes

FIX = Path(__file__).parent / "fixtures"


def write_edited(tmp_path, line_no, edit):
    """Copy the good fixture with `edit` applied to the record on 1-based line `line_no`."""
    lines = (FIX / "episodes_ok.jsonl").read_text().splitlines()
    record = json.loads(lines[line_no - 1])
    edit(record)
    lines[line_no - 1] = json.dumps(record)
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(lines))
    return path


def test_roundtrip(tmp_path):
    eps = load_episodes(FIX / "episodes_ok.jsonl")
    save_episodes(tmp_path / "e.jsonl", eps)
    assert load_episodes(tmp_path / "e.jsonl") == eps
    assert eps[0].target.category == "glasses" and eps[0].move.trigger == "after_first_seen"
    assert eps[1].move is None and eps[1].humans[0].speed == 1.0
    assert eps[0].start == Pose2D(0.5, -1.0, 1.57)
    assert len(eps[0].distractors) == 2
    assert eps[0].target.position == (2.0, 3.0, 0.4)  # world frame: height on z
    assert eps[0].move.new_position == (-3.0, 1.0, 0.4)
    assert eps[0].move.distractor_near_old is True
    assert eps[1].humans[0].waypoints == [(0.0, 1.0), (2.0, 1.0)]


def test_missing_field_names_field_and_line(tmp_path):
    path = write_edited(tmp_path, 2, lambda d: d.pop("query"))
    with pytest.raises(EpisodeFormatError, match=r"line 2.*query"):
        load_episodes(path)


def test_unknown_field_rejected(tmp_path):
    path = write_edited(tmp_path, 1, lambda d: d.update(foo=1))
    with pytest.raises(EpisodeFormatError, match=r"line 1.*foo"):
        load_episodes(path)
    path = write_edited(tmp_path, 1, lambda d: d["target"].update(foo=1))
    with pytest.raises(EpisodeFormatError, match=r"line 1.*target\.foo"):
        load_episodes(path)


def test_bad_trigger_and_split_rejected(tmp_path):
    for trigger in ("sometimes", "step:", "step:-1", "step:1.5"):
        path = write_edited(tmp_path, 1, lambda d, t=trigger: d["move"].update(trigger=t))
        with pytest.raises(EpisodeFormatError, match="trigger"):
            load_episodes(path)
    path = write_edited(tmp_path, 1, lambda d: d["move"].update(trigger="step:40"))
    assert load_episodes(path)[0].move.trigger == "step:40"
    path = write_edited(tmp_path, 1, lambda d: d.update(split="dev"))
    with pytest.raises(EpisodeFormatError, match="split"):
        load_episodes(path)


def test_target_must_differ_from_distractors(tmp_path):
    path = write_edited(
        tmp_path, 1, lambda d: d["distractors"][1].update(instance_id=d["target"]["instance_id"])
    )
    with pytest.raises(EpisodeFormatError, match=r"line 1.*distractor"):
        load_episodes(path)


def test_malformed_values_rejected(tmp_path):
    cases = [
        (lambda d: d.update(seed=1.5), "seed"),
        (lambda d: d.update(query=3), "query"),
        (lambda d: d.update(start=[0, 0, 0]), "start"),
        (lambda d: d["start"].update(x=True), r"start\.x"),
        (lambda d: d["start"].update(x=float("nan")), r"start\.x"),
        (lambda d: d["target"].update(position=[1.0, 2.0]), r"target\.position"),
        (lambda d: d.update(distractors={}), "distractors"),
    ]
    for edit, field in cases:
        path = write_edited(tmp_path, 2, edit)
        with pytest.raises(EpisodeFormatError, match=r"line 2.*" + field):
            load_episodes(path)
    path = tmp_path / "broken.jsonl"
    path.write_text("\n{not json\n")
    with pytest.raises(EpisodeFormatError, match=r"line 2.*JSON"):
        load_episodes(path)


def test_fixture_positions_are_in_the_world_frame():
    """Episodes are stored in the z-up world frame: every object stands at a floor-level z."""
    for ep in load_episodes(FIX / "episodes_ok.jsonl"):
        for obj in [ep.target, *ep.distractors]:
            assert 0.0 <= obj.position[2] <= 0.5, obj.instance_id
        if ep.move is not None:
            assert 0.0 <= ep.move.new_position[2] <= 0.5


def test_move_carries_the_distractor_near_old_flag(tmp_path):
    path = write_edited(tmp_path, 1, lambda d: d["move"].pop("distractor_near_old"))
    with pytest.raises(EpisodeFormatError, match=r"line 1.*move\.distractor_near_old"):
        load_episodes(path)
    for bad in (1, 0, "yes", None):
        path = write_edited(tmp_path, 1,
                            lambda d, b=bad: d["move"].update(distractor_near_old=b))
        with pytest.raises(EpisodeFormatError, match="distractor_near_old"):
            load_episodes(path)
    path = write_edited(tmp_path, 1, lambda d: d["move"].update(distractor_near_old=False))
    assert load_episodes(path)[0].move.distractor_near_old is False
