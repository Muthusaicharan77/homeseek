"""Minimal PLY mesh reader (ASCII and binary little-endian), numpy only.

Reads what HSSD's support-surface meshes use: vertex positions and polygon faces. Other vertex
properties and other elements are skipped; polygons are fan-triangulated.
"""

from __future__ import annotations

import struct
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

_TYPES = {
    "char": "b", "int8": "b", "uchar": "B", "uint8": "B", "short": "h", "int16": "h",
    "ushort": "H", "uint16": "H", "int": "i", "int32": "i", "uint": "I", "uint32": "I",
    "float": "f", "float32": "f", "double": "d", "float64": "d",
}
_FACE_LISTS = ("vertex_indices", "vertex_index")


def _header(data: bytes) -> tuple[str, list[Any], int]:
    """Format, elements as [name, count, properties] and the offset of the body."""
    end = data.find(b"end_header")
    newline = data.find(b"\n", end)
    if not data.startswith(b"ply") or end < 0 or newline < 0:
        raise ValueError("not a PLY file")
    fmt, elements = "", []
    for line in data[:end].decode("ascii").splitlines()[1:]:
        words = line.split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            elements.append([words[1], int(words[2]), []])
        elif words[0] == "property" and elements:
            # (name, type of the list length or None, value type)
            is_list = words[1] == "list"
            elements[-1][2].append(
                (words[-1], _TYPES[words[2]] if is_list else None, _TYPES[words[-2]]))
        else:
            raise ValueError(f"unexpected PLY header line {line!r}")
    if fmt not in ("ascii", "binary_little_endian"):
        raise ValueError(f"unsupported PLY format {fmt!r}")
    return fmt, elements, newline + 1


def _rows(fmt: str, elements: list[Any], body: bytes):
    """Yield (element name, one row as {property: value or tuple of values})."""
    tokens = iter(body.split()) if fmt == "ascii" else None
    offset = 0

    def read(code: str, n: int) -> tuple:
        nonlocal offset
        if tokens is not None:
            cast = float if code in "fd" else int
            values = tuple(cast(t) for t in islice(tokens, n))
            if len(values) != n:
                raise ValueError("truncated PLY: too few values")
            return values
        values = struct.unpack_from(f"<{n}{code}", body, offset)
        offset += struct.calcsize(f"<{n}{code}")
        return values

    for name, count, properties in elements:
        for _ in range(count):
            row = {}
            for prop, length_code, code in properties:
                if length_code is None:
                    row[prop] = read(code, 1)[0]
                else:
                    row[prop] = read(code, read(length_code, 1)[0])
            yield name, row


def read_ply(path_or_bytes: str | Path | bytes) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N, 3) float64 and triangle faces (M, 3) int64; ValueError for a bad file."""
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    vertices: list[tuple] = []
    faces: list[tuple] = []
    try:
        fmt, elements, start = _header(data)
        for name, row in _rows(fmt, elements, data[start:]):
            if name == "vertex":
                vertices.append((row["x"], row["y"], row["z"]))
            elif name == "face":
                poly = next(row[key] for key in _FACE_LISTS if key in row)
                faces += [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]
    except (struct.error, StopIteration, KeyError, IndexError) as e:
        raise ValueError(f"malformed or truncated PLY: {e!r}") from e
    v = np.array(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.array(faces, dtype=np.int64).reshape(-1, 3)
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("PLY face refers to a vertex that does not exist")
    return v, f
