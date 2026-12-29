"""The messages between the sim server and the ROS bridge (lockstep ZeroMQ REQ/REP).

One message is a list of frames. Frame 0 is JSON ``{"kind", "meta", "arrays": {name: [dtype,
shape]}}``; then one raw C-order buffer per array, in the order of ``arrays``. Both ends run on
one machine, so buffers use its byte order. Requests: ``reset``, ``step``, ``finish``, ``info``,
``close``; replies: ``obs``, ``outcome``, ``info``, ``close``, ``error`` (docs/decisions.md).
The JSON is strict: send None, not inf or NaN. Every broken message raises ValueError.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np


def encode(kind: str, meta: dict, arrays: dict[str, np.ndarray]) -> list[bytes]:
    specs, buffers = {}, []
    for name, array in arrays.items():
        a = np.asarray(array)
        if a.dtype.hasobject:
            raise ValueError(f"array {name!r}: dtype {a.dtype} cannot be sent")
        specs[name] = [a.dtype.name, list(a.shape)]
        buffers.append(a.tobytes())
    header = {"kind": kind, "meta": meta, "arrays": specs}
    return [json.dumps(header, allow_nan=False).encode(), *buffers]


def decode(frames: list[bytes]) -> tuple[str, dict, dict[str, np.ndarray]]:
    """(kind, meta, arrays); the arrays are writable copies."""
    if not frames:
        raise ValueError("empty message")
    header: Any = json.loads(frames[0])
    if not (isinstance(header, dict) and isinstance(header.get("kind"), str)
            and isinstance(header.get("meta"), dict)
            and isinstance(header.get("arrays"), dict)):
        raise ValueError("frame 0 must be {kind, meta, arrays}")  # noqa: TRY004 - one type
    specs = header["arrays"]
    if len(frames) != 1 + len(specs):
        raise ValueError(f"{len(specs)} arrays announced, {len(frames) - 1} buffers sent")
    arrays = {}
    for (name, (dtype, shape)), buffer in zip(specs.items(), frames[1:]):
        arrays[name] = np.frombuffer(buffer, dtype=np.dtype(dtype)).reshape(shape).copy()
    return header["kind"], header["meta"], arrays
