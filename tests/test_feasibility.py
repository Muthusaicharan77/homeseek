from homeseek.feasibility import PREFIX, emit, merge_metrics
from homeseek.feasibility.habitat_probe import scene_files


def test_merge_metrics_merges_models_and_ignores_other_lines(capsys):
    lines = [
        "some log line",
        emit({"habitat_version": "0.3.3", "rgbd_fps_256x256": 410.0}),
        PREFIX + '{"navdp": {"params_m": 1.0, "infer_ms": 20.0}}',
        PREFIX + '{"navdp": {"train_step_mem_gb": 9.5}, "bridge": "two_env_zmq"}',
        PREFIX + '{"xnavdp": {"params_m": 2.0}}',
    ]
    m = merge_metrics(lines)
    assert m["habitat_version"] == "0.3.3"
    assert m["navdp"] == {"params_m": 1.0, "infer_ms": 20.0, "train_step_mem_gb": 9.5}
    assert m["xnavdp"] == {"params_m": 2.0}
    assert m["bridge"] == "two_env_zmq"
    assert capsys.readouterr().out.startswith(PREFIX)


def test_scene_files_takes_stage_and_only_the_scene_objects():
    files = [
        "hssd-hab.scene_dataset_config.json",
        "stages/s1.glb", "stages/s1.stage_config.json", "stages/s10.glb",
        "objects/a/abc.glb", "objects/a/abc.collider.glb", "objects/a/abc.object_config.json",
        "objects/a/abcd.glb",
        "objects/decomposed/def/def_part_1.glb",
        "objects/openings/224-1.glb", "objects/openings/224-10.glb",
    ]
    scene = {"stage_instance": {"template_name": "stages/s1"},
             "object_instances": [{"template_name": n} for n in ("abc", "def", "224-1", "abc")]}
    got = scene_files(files, scene, "s1")
    assert "stages/s10.glb" not in got and "objects/a/abcd.glb" not in got
    assert "objects/openings/224-10.glb" not in got
    for f in ("stages/s1.glb", "stages/s1.stage_config.json", "objects/a/abc.glb",
              "objects/a/abc.collider.glb", "objects/decomposed/def/def_part_1.glb",
              "objects/openings/224-1.glb", "scenes/s1.scene_instance.json"):
        assert f in got


def test_hf_token_from_environment(monkeypatch):
    from homeseek.feasibility import hf_token_from_kaggle

    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    assert hf_token_from_kaggle() == "hf_dummy"


def test_hf_token_missing_everywhere(monkeypatch):
    import pytest

    from homeseek.feasibility import TOKEN_MISSING, hf_token_from_kaggle

    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match=TOKEN_MISSING):
        hf_token_from_kaggle()
