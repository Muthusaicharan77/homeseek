import json

import numpy as np
import pytest

from homeseek.bridge_protocol import decode, encode

ARRAYS = {
    "rgb": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
    "depth": np.linspace(0, 1, 8, dtype=np.float32).reshape(2, 4),
    "semantic": np.arange(8, dtype=np.int32).reshape(2, 4) * 10_000,
}


@pytest.mark.parametrize("kind, meta", [
    ("reset", {"episode_id": "a_0001", "odom_noise": True, "seed": 3}),
    ("step", {"v": 0.5, "w": -1.0}),
    ("info", {}),
    ("finish", {}),
    ("close", {}),
    ("outcome", {"move_step": None, "trajectory": [[0.1, 1.0, 2.0, 0.0, False]]}),
    ("error", {"message": "no episode"}),
])
def test_round_trip_without_arrays(kind, meta):
    frames = encode(kind, meta, {})
    assert len(frames) == 1 and isinstance(frames[0], bytes)
    assert decode(frames) == (kind, meta, {})


def test_round_trip_of_an_observation_with_three_dtypes():
    frames = encode("obs", {"t": 0.3, "collided": False}, ARRAYS)
    assert len(frames) == 4
    header = json.loads(frames[0])
    assert header["arrays"]["rgb"] == ["uint8", [2, 4, 3]]
    assert list(header["arrays"]) == list(ARRAYS)
    kind, meta, arrays = decode(frames)
    assert kind == "obs" and meta == {"t": 0.3, "collided": False}
    assert list(arrays) == list(ARRAYS)
    for name, a in ARRAYS.items():
        assert arrays[name].dtype == a.dtype and arrays[name].flags.writeable
        np.testing.assert_array_equal(arrays[name], a)


def test_a_non_contiguous_array_is_sent_in_c_order():
    a = ARRAYS["depth"].T
    np.testing.assert_array_equal(decode(encode("obs", {}, {"a": a}))[2]["a"], a)


def test_bad_messages_are_refused():
    with pytest.raises(ValueError):
        decode(encode("obs", {}, ARRAYS)[:-1])  # a buffer is missing
    frames = encode("obs", {}, ARRAYS)
    with pytest.raises(ValueError):
        decode([frames[0], frames[1][:-1], *frames[2:]])
    with pytest.raises(ValueError):
        decode([])
    with pytest.raises(ValueError):
        decode([b"not json"])
    with pytest.raises(ValueError):
        decode([b"[1, 2]"])
    with pytest.raises(ValueError):
        encode("obs", {"d": float("inf")}, {})  # not JSON: send null
    with pytest.raises(ValueError):
        encode("obs", {}, {"a": np.array([object()])})
