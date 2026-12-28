import copy
import json
import struct

import numpy as np
import pytest

from homeseek.glb import glb_bounds, glb_triangles, read_glb, tint, write_glb

VERTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2.0, 3.0)]


def mesh_glb(verts=VERTS, indices=(0, 1, 2), node=None, stride=None):
    """(gltf, bin) with one primitive; indices=None gives a non-indexed one."""
    rows = [struct.pack("<3f", *v) for v in verts]
    if stride:
        rows = [r + b"\0" * (stride - 12) for r in rows]
    data = b"".join(rows)
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(data)}]
    if stride:
        views[0]["byteStride"] = stride
    accessors = [{"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3",
                  "min": [float(x) for x in np.min(verts, axis=0)],
                  "max": [float(x) for x in np.max(verts, axis=0)]}]
    primitive = {"attributes": {"POSITION": 0}, "material": 0}
    if indices is not None:
        packed = struct.pack(f"<{len(indices)}H", *indices)
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(packed)})
        accessors.append({"bufferView": 1, "componentType": 5123, "count": len(indices),
                          "type": "SCALAR"})
        primitive["indices"] = 1
        data += packed + b"\0" * (-len(packed) % 4)
    gltf = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, **(node or {})}], "meshes": [{"primitives": [primitive]}],
        "materials": [{"name": "frame", "doubleSided": True,
                       "pbrMetallicRoughness": {"metallicFactor": 0.5}}, {"name": "bare"}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(data)}],
    }
    return gltf, data


def test_round_trip(tmp_path):
    gltf, data = mesh_glb()
    write_glb(tmp_path / "a.glb", gltf, data)
    raw = (tmp_path / "a.glb").read_bytes()
    assert raw[:4] == b"glTF" and len(raw) % 4 == 0
    assert struct.unpack_from("<I", raw, 8)[0] == len(raw)
    got, got_bin = read_glb(tmp_path / "a.glb")
    assert got == gltf
    assert got_bin == data


def test_not_a_glb(tmp_path):
    (tmp_path / "a.glb").write_bytes(b"hello, this is not a model")
    with pytest.raises(ValueError, match="GLB"):
        read_glb(tmp_path / "a.glb")


def test_bounds_match_vertices():
    np.testing.assert_allclose(glb_bounds(*mesh_glb()), [np.min(VERTS, 0), np.max(VERTS, 0)])


def test_bounds_and_triangles_follow_nested_node_transforms():
    gltf, data = mesh_glb()
    s = np.sqrt(0.5)
    # parent: translate; child: scale 2, then 90 degrees about +z, so (x, y, z) -> (-2y, 2x, 2z)
    gltf["nodes"] = [
        {"translation": [10, 0, 0], "children": [1]},
        {"mesh": 0, "rotation": [0, 0, s, s], "scale": [2, 2, 2]},
    ]
    want = np.array([(10, 0, 0), (10, 2, 0), (6, 0, 6)], dtype=float)
    np.testing.assert_allclose(glb_triangles(gltf, data), want[None], atol=1e-6)
    np.testing.assert_allclose(glb_bounds(gltf, data), [want.min(0), want.max(0)], atol=1e-6)


@pytest.mark.parametrize("indices,stride", [((0, 1, 2), None), (None, None), (None, 24)])
def test_triangles(indices, stride):
    tri = glb_triangles(*mesh_glb(indices=indices, stride=stride,
                                  node={"translation": [0, 5, 0]}))
    np.testing.assert_allclose(tri, np.array(VERTS)[None] + (0, 5, 0))


def test_triangles_with_a_column_major_matrix():
    matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 7, 8, 9, 1]
    tri = glb_triangles(*mesh_glb(node={"matrix": matrix}))
    np.testing.assert_allclose(tri, np.array(VERTS)[None] + (7, 8, 9))


def test_a_mirroring_node_keeps_the_front_face():
    a, b, c = glb_triangles(*mesh_glb(node={"scale": [-1, 1, 1]}))[0]
    normal = np.cross(b - a, c - a)
    original = np.cross(np.subtract(VERTS[1], VERTS[0]), np.subtract(VERTS[2], VERTS[0]))
    np.testing.assert_allclose(normal, original * (-1, 1, 1))


def test_other_primitive_modes_are_skipped():
    gltf, data = mesh_glb()
    gltf["meshes"][0]["primitives"][0]["mode"] = 1  # lines
    assert glb_triangles(gltf, data).shape == (0, 3, 3)


def test_compressed_meshes_are_refused():
    gltf, data = mesh_glb()
    del gltf["accessors"][0]["bufferView"]
    with pytest.raises(ValueError, match="accessor"):
        glb_triangles(gltf, data)


def test_tint_changes_only_the_base_colour():
    gltf, _ = mesh_glb()
    before = copy.deepcopy(gltf)
    got = tint(gltf, (1.0, 0.0, 0.0, 1.0))
    assert gltf == before  # the input is not touched
    for material in got["materials"]:
        assert material["pbrMetallicRoughness"].pop("baseColorFactor") == [1.0, 0.0, 0.0, 1.0]
    got["materials"][1].pop("pbrMetallicRoughness")  # "bare" had none
    assert json.dumps(got, sort_keys=True) == json.dumps(before, sort_keys=True)
