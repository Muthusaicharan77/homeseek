"""Minimal binary glTF (GLB) reading and writing, numpy only.

Reads what HSSD's and Objaverse's models need here: bounds, triangle meshes and material colours.
Compressed (Draco, meshopt) and sparse accessors cannot be decoded; their bounds still can.
"""

from __future__ import annotations

import copy
import json
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

_MAGIC, _JSON, _BIN = 0x46546C67, 0x4E4F534A, 0x004E4942
# accessor componentType to dtype
_DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_TRIANGLES = 4


def read_glb(path: str | Path) -> tuple[dict, bytes]:
    """The JSON chunk and the binary chunk (b"" if there is none); ValueError for a bad file."""
    data = Path(path).read_bytes()
    if len(data) < 12 or struct.unpack_from("<II", data) != (_MAGIC, 2):
        raise ValueError(f"not a version 2 GLB file: {path}")
    chunks: dict = {}
    offset = 12
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        if offset + 8 + length > len(data):
            raise ValueError(f"truncated GLB file: {path}")
        chunks.setdefault(kind, data[offset + 8: offset + 8 + length])
        offset += 8 + length
    if _JSON not in chunks:
        raise ValueError(f"GLB file without a JSON chunk: {path}")
    return json.loads(chunks[_JSON]), chunks.get(_BIN, b"")


def write_glb(path: str | Path, gltf: dict, bin_chunk: bytes) -> None:
    text = json.dumps(gltf, separators=(",", ":")).encode()
    chunks = [(_JSON, text + b" " * (-len(text) % 4))]
    if bin_chunk:
        chunks.append((_BIN, bin_chunk + b"\0" * (-len(bin_chunk) % 4)))
    body = b"".join(struct.pack("<II", len(c), kind) + c for kind, c in chunks)
    Path(path).write_bytes(struct.pack("<III", _MAGIC, 2, 12 + len(body)) + body)


def _local_transform(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T  # stored column-major
    x, y, z, w = np.asarray(node.get("rotation", (0, 0, 0, 1)), dtype=float)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    T = np.eye(4)
    T[:3, :3] = R * np.asarray(node.get("scale", (1, 1, 1)), dtype=float)
    T[:3, 3] = node.get("translation", (0, 0, 0))
    return T


def _primitives(gltf: dict) -> Iterator[tuple[np.ndarray, dict]]:
    """(4x4 node-to-model transform, primitive) for every primitive the default scene draws."""
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes")
    if scenes:
        roots = scenes[gltf.get("scene", 0)].get("nodes", [])
    else:
        children = {c for node in nodes for c in node.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    stack = [(i, np.eye(4)) for i in reversed(roots)]
    while stack:
        i, parent = stack.pop()
        node = nodes[i]
        T = parent @ _local_transform(node)
        if "mesh" in node:
            for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                yield T, primitive
        stack += [(c, T) for c in reversed(node.get("children", []))]


def _normalised(values: np.ndarray, accessor: dict) -> np.ndarray:
    """Normalised integers (KHR_mesh_quantization) as floats."""
    if not accessor.get("normalized"):
        return values.astype(float)
    top = np.iinfo(_DTYPES[accessor["componentType"]]).max
    return np.maximum(values.astype(float) / top, -1.0)


def _accessor(gltf: dict, bin_chunk: bytes, index: int) -> np.ndarray:
    """(count, components) values of one accessor stored in the binary chunk."""
    a = gltf["accessors"][index]
    if "sparse" in a or "bufferView" not in a:
        raise ValueError(f"accessor {index} is sparse or compressed")
    view = gltf["bufferViews"][a["bufferView"]]
    if view.get("buffer", 0) != 0 or "uri" in gltf["buffers"][0]:
        raise ValueError(f"accessor {index} reads an external buffer")
    if "EXT_meshopt_compression" in view.get("extensions", {}):
        raise ValueError(f"accessor {index} is compressed")
    dtype = np.dtype(_DTYPES[a["componentType"]])
    size, count = _SIZES[a["type"]], a["count"]
    element = size * dtype.itemsize
    stride = view.get("byteStride", element)
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    if count == 0:
        return np.zeros((0, size))
    if start + stride * (count - 1) + element > len(bin_chunk):
        raise ValueError(f"accessor {index} runs past the binary chunk")
    raw = np.frombuffer(bin_chunk, np.uint8, stride * (count - 1) + element, start)
    rows = raw[np.arange(count)[:, None] * stride + np.arange(element)]
    return _normalised(np.frombuffer(rows.tobytes(), dtype).reshape(count, size), a)


def glb_bounds(gltf: dict, bin_chunk: bytes) -> np.ndarray:
    """(2, 3) min and max in the model's frame, from the POSITION accessors' min and max."""
    corners = []
    for T, primitive in _primitives(gltf):
        a = gltf["accessors"][primitive["attributes"]["POSITION"]]
        limits = _normalised(np.array([a["min"], a["max"]], dtype=_DTYPES[a["componentType"]]), a)
        box = np.array([[limits[i, 0], limits[j, 1], limits[k, 2]]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        corners.append(box @ T[:3, :3].T + T[:3, 3])
    if not corners:
        raise ValueError("GLB has no mesh")
    points = np.concatenate(corners)
    return np.array([points.min(axis=0), points.max(axis=0)])


def glb_triangles(gltf: dict, bin_chunk: bytes) -> np.ndarray:
    """(K, 3, 3) triangles of every TRIANGLES primitive, in the GLB's own frame.

    Strips, fans, lines and points are skipped. The front face stays counter-clockwise under
    mirroring node transforms, as glTF defines it.
    """
    out = [np.zeros((0, 3, 3))]
    for T, primitive in _primitives(gltf):
        if primitive.get("mode", _TRIANGLES) != _TRIANGLES:
            continue
        vertices = _accessor(gltf, bin_chunk, primitive["attributes"]["POSITION"])
        if "indices" in primitive:
            order = _accessor(gltf, bin_chunk, primitive["indices"]).astype(np.int64).ravel()
        else:
            order = np.arange(len(vertices))
        if order.size % 3 or (order.size and order.max() >= len(vertices)):
            raise ValueError("GLB triangle indices do not fit the vertices")
        tri = (vertices @ T[:3, :3].T + T[:3, 3])[order.reshape(-1, 3)]
        out.append(tri[:, ::-1] if np.linalg.det(T[:3, :3]) < 0 else tri)
    return np.concatenate(out)


def tint(gltf: dict, rgba: tuple[float, float, float, float]) -> dict:
    """A copy with every material's base colour factor set to ``rgba`` (textures multiply it)."""
    out: dict[str, Any] = copy.deepcopy(gltf)
    for material in out.get("materials", []):
        material.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = list(rgba)
    return out
