from homeseek.feasibility import PREFIX, emit, merge_metrics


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


def test_hf_token_from_environment(monkeypatch):
    from homeseek.feasibility import hf_token

    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    assert hf_token() == "hf_dummy"


def test_hf_token_missing_is_none(monkeypatch):
    from homeseek.feasibility import hf_token

    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert hf_token() is None
