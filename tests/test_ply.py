import struct

import numpy as np
import pytest

from homeseek.ply import read_ply

VERTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (0.0, 0.5, 0.25)]


def binary_ply(faces, verts=VERTS):
    """A PLY laid out like HSSD's support surfaces: float xyz, uchar rgb, uchar/int faces."""
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment STK generated\n"
        f"element vertex {len(verts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    body = b"".join(struct.pack("<3f3B", *v, 255, 0, 7) for v in verts)
    body += b"".join(struct.pack(f"<B{len(f)}i", len(f), *f) for f in faces)
    return header.encode() + body


ASCII_QUAD = b"""ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
1 0.5 0
0 0.5 0.25
4 0 1 2 3
"""


def test_binary_with_colours(tmp_path):
    data = binary_ply([(0, 1, 2), (0, 2, 3)])
    path = tmp_path / "a.ply"
    path.write_bytes(data)
    for source in (data, path, str(path)):
        v, f = read_ply(source)
        assert v.dtype == np.float64 and f.dtype == np.int64
        np.testing.assert_array_equal(v, VERTS)
        np.testing.assert_array_equal(f, [(0, 1, 2), (0, 2, 3)])


@pytest.mark.parametrize("data", [ASCII_QUAD, binary_ply([(0, 1, 2, 3)])])
def test_quad_is_fan_triangulated(data):
    v, f = read_ply(data)
    np.testing.assert_allclose(v, VERTS)
    np.testing.assert_array_equal(f, [(0, 1, 2), (0, 2, 3)])


def test_no_faces():
    v, f = read_ply(binary_ply([]))
    assert v.shape == (4, 3) and f.shape == (0, 3)


@pytest.mark.parametrize(
    "data",
    [
        b"solid not a ply\n",
        binary_ply([(0, 1, 2)])[:-3],
        ASCII_QUAD.rsplit(b"\n", 2)[0] + b"\n",
        binary_ply([(0, 1, 9)]),
        ASCII_QUAD.replace(b"ascii", b"binary_big_endian"),
    ],
)
def test_bad_files_raise_value_error(data):
    with pytest.raises(ValueError):
        read_ply(data)
