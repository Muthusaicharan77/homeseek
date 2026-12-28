"""Import the glasses models and write the catalogue, the credits and an import record.

  python -m homeseek.tools.import_glasses --data /mnt/work/data/glasses --hssd /mnt/work/data/hssd

Meshes and their Habitat object configs go to ``<data>/{hssd,objaverse,tinted}/``. Each GLB is
turned so that y is up and the lenses face -z (``ORIENTATION`` pins what the renders showed where
the guess is wrong) and scaled to a 0.14 m frame front. Attributes are pinned here from the
contact sheet. A rerun rebuilds every mesh, config and recoloured variant and keeps what the
author checked (``keep_checked``).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from homeseek.catalog import (
    HSSD_LICENCE,
    TINT,
    GlassesModel,
    description,
    load_catalog,
    model_path,
    save_catalog,
)
from homeseek.glb import _accessor, glb_triangles, read_glb, tint, write_glb

WIDTH_M = 0.14  # frame front, across both lenses
FRONT_SHARE = 0.3  # the front part of a pair's depth that holds the frame front
LENS_NAME = re.compile(r"lens|(?<!sun)glass|verre|lente", re.IGNORECASE)
MAX_HEIGHT = 0.6  # of the width; a taller mesh is not a lone pair of glasses
MAX_CANDIDATES = 30
LVIS_PATTERN = "glass|spectacle|sunglass"
EYEWEAR = ("spectacles", "sunglasses")  # the other matches are drinking glasses and hourglasses
LICENCES = {"by": "CC-BY-4.0", "cc0": "CC0-1.0"}



def _a(colour="black", shape="rectangular", frame="full-rim", lens="clear"):
    """Attributes: frame colour, shape, frame, lens."""
    return {"frame_colour": colour, "shape": shape, "frame": frame, "lens": lens}


# HSSD model -> attributes
HSSD_MODELS = {
    "74719799dd6db4311fb6cb0a62f9e2892006e2b7": _a(),
    "d2c0aeb28407ba01f6934b50e7078b6a7103f49a": _a(shape="oval", lens="tinted"),
    "e903b2fc42ecaa04ba1facfed58e4e7ae4795c51": _a(),
}


# Objaverse uid -> attributes. Picked by name from the CC BY / CC0 spectacles and sunglasses:
# names that say what the pair looks like, meshes of moderate size, no toys, props or packs. The
# attributes were first read off the names, then corrected from renders (contact sheet, plan 2
# Task 4); the author's check is still to come (``checked``).
CANDIDATES = {
    "00d1cb5aa82745228a3b764c97f867de": _a(shape="aviator", lens="tinted"),
    "97a01b34ff944f928e39fb947b1ed09d": _a(shape="round"),
    "2db7e238fad644719a7d2d6237f4b177": _a(shape="cat-eye", lens="tinted"),
    "a9e9aef9d630407f9956eca64d54719e": _a(shape="cat-eye", lens="tinted"),
    "a9de4519ecf84395a16f0852fbc1f058": _a(shape="round", lens="tinted"),
    "ecf02296184a4d8f99185f932c65dc28": _a(shape="round", lens="tinted"),
    "2dfdd57b93224b0cb2f72015deac0978": _a("red", "square"),
    "97ee5b77987b47d79e474d0668dabe54": _a("red", "oval"),
    "85acf3d110314662b2f502d868913538": _a("brown", lens="tinted"),
    "79423b5af040464495ebd44e5e9f6390": _a("white", "oval", lens="tinted"),
    "69d530f7e6bd45b9b3d9f16dae627348": _a(lens="tinted"),
    "59d9581baffd46f7941a6188b77a18c6": _a("brown", lens="tinted"),
    "5594893683184664b166db8a28a55bc0": _a(lens="tinted"),
    "88fab00e70e642aa96aaa331289ed05f": _a(lens="tinted"),
    "7f7155d68356435e916fa4b80b4468ca": _a(shape="round", lens="tinted"),
    "ebd73da0dd6f45e49a3c93212e5daf45": _a(),
    "b989fd5beb7a4694a67ad4ec3ca31bbd": _a("silver", "round"),
    "c601af58d0874673ab9d2032863fa30a": _a("silver", "round", lens="tinted"),
    "c3603763da7c41359f58f7943bf06ab6": _a(),
    "b74c7b814fc646de8ec874abfc72d722": _a("brown", "aviator", lens="tinted"),
    "66a185f373c944a68dc09ee3ff19ab0f": _a(shape="aviator", lens="tinted"),
    "3b69e3eaef614f76aaeb52ca451eeeb2": _a(shape="round"),
    "d35bd3291ea5409db09c8bd6ab7acc4f": _a(lens="tinted"),
    "e4f348e98ceb45e3abc77da5b738f1b2": _a(),
    "727fcd6989e7473a9df1f23af9d21cbd": _a(shape="aviator", lens="tinted"),
    "680d580873354071972160a3a9ee6659": _a("silver", "round", lens="tinted"),
}

# tint variants: base model -> frame colour. A variant keeps the base's other attributes.
TINTS = {
    "97a01b34ff944f928e39fb947b1ed09d": "blue",
    "2db7e238fad644719a7d2d6237f4b177": "red",
    "c3603763da7c41359f58f7943bf06ab6": "brown",
    "3b69e3eaef614f76aaeb52ca451eeeb2": "silver",
    "00d1cb5aa82745228a3b764c97f867de": "gold",
    "c601af58d0874673ab9d2032863fa30a": "blue",
}
# Objaverse models left out after Task 3, with the reason (kept in the import record)
DROPPED = {
    "9eeebcf9bead483d8fdf200a068c7013": "re-upload of a Google Poly asset whose author is not "
    "named (CC BY 3.0 by an unknown Poly user); provenance unclear",
    "7b93e171b4914934aee65ac10d56d94e": "re-upload of a Google Poly asset whose author is not "
    "named (CC BY 3.0 by an unknown Poly user); provenance unclear",
}
DROPPED.update({
    "1b3ce0d47a7742619e959d729918a6b1": "pale green frame: no word for it in the attribute set",
    "c64164760318411588b90671b76adb9c": "only the frame front, no temples",
})
# variants looked at on the contact sheet and left out, with the reason
DROPPED_TINTS: dict = {}
# up and front of a model in its own axes where the guess is wrong: these pairs sit turned
# about the vertical in their files; the front is where the area is most mirror-symmetric
ORIENTATION = {
    "3b69e3eaef614f76aaeb52ca451eeeb2": ((0, 1, 0), (0.7133, 0.0, 0.7009)),
    "d35bd3291ea5409db09c8bd6ab7acc4f": ((0, 1, 0), (0.887, 0.0, -0.4617)),
    "e4f348e98ceb45e3abc77da5b738f1b2": ((0, 1, 0), (-0.5075, 0.0, 0.8616)),
}

RGBA = {"blue": (0.02, 0.08, 0.6, 1.0), "red": (0.6, 0.02, 0.02, 1.0),
        "brown": (0.18, 0.07, 0.02, 1.0), "silver": (0.6, 0.6, 0.62, 1.0),
        "gold": (0.8, 0.55, 0.15, 1.0)}


def orientation(triangles: np.ndarray) -> tuple[list[int], list[int], float]:
    """(up, front, width) in the asset frame of a mesh of one pair of glasses.

    Up is the positive direction of the smallest extent. Of the two other axes, depth is the one
    along which the surface area is less mirror-symmetric (the other crosses the nose), and the
    front is its end holding more area, where the lenses are. Width is the largest horizontal
    extent.
    """
    points = triangles.reshape(-1, 3)
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = hi - lo
    up = int(np.argmin(extent))
    flat = [i for i in range(3) if i != up]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1)
    centre = triangles.mean(axis=1)

    def asymmetry(i: int) -> float:
        hist = np.histogram(centre[:, i], bins=20, range=(lo[i], hi[i]), weights=area)[0]
        return float(np.abs(hist - hist[::-1]).sum())

    depth = max(flat, key=asymmetry)
    sign = 1 if area @ centre[:, depth] / area.sum() >= (lo[depth] + hi[depth]) / 2 else -1
    unit = np.eye(3, dtype=int)
    return unit[up].tolist(), (sign * unit[depth]).tolist(), float(extent[flat].max())


def _rotation_to_quat(R: np.ndarray) -> list[float]:
    """glTF (x, y, z, w) of a proper rotation matrix whose axes are signed unit vectors."""
    w = math.sqrt(max(0.0, 1 + np.trace(R))) / 2
    if w > 1e-6:
        x, y, z = (R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])
        return [x / (4 * w), y / (4 * w), z / (4 * w), w]
    # a half turn: the axis is the column of R + I with the largest norm
    axis = (R + np.eye(3))[:, int(np.argmax(np.diag(R)))]
    axis = axis / np.linalg.norm(axis)
    return [*(float(c) for c in axis), 0.0]


def reorient(gltf: dict, up, front) -> dict:
    """A copy whose new root node turns ``up`` to +y and ``front`` (the lens side) to -z.

    Habitat's own up / front config turns a model by the shortest arc between the two fronts,
    which for a front of +z is a half turn about an arbitrary axis and stood the pairs on their
    heads; a model turned here keeps Habitat's default frame.
    """
    up, front = np.asarray(up, dtype=float), np.asarray(front, dtype=float)
    up = up / np.linalg.norm(up)
    level = front - (front @ up) * up  # pinned fronts are rounded: make them exact
    if np.linalg.norm(level) < 0.9 * np.linalg.norm(front):
        raise ValueError(f"up {up.tolist()} and front {front.tolist()} are not perpendicular")
    back = -level / np.linalg.norm(level)
    A = np.stack([np.cross(up, back), up, back], axis=1)  # columns go to x, y, z
    out = copy.deepcopy(gltf)
    scenes = out.get("scenes")
    nodes = out.setdefault("nodes", [])
    if scenes:
        scene = scenes[out.get("scene", 0)]
        roots = scene.get("nodes", [])
    else:
        children = {c for node in nodes for c in node.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
        out["scenes"], out["scene"] = [{}], 0
        scene = out["scenes"][0]
    nodes.append({"name": "homeseek_orientation", "rotation": _rotation_to_quat(A.T),
                  "children": list(roots)})
    scene["nodes"] = [len(nodes) - 1]
    return out


def _is_lens(material: dict) -> bool:
    return material.get("alphaMode") == "BLEND" or bool(LENS_NAME.search(material.get("name", "")))


def recolour(gltf: dict, rgba: tuple) -> dict:
    """A tinted copy whose colour shows on the frame, lenses left as they are.

    Frame materials lose their base colour texture, metal, emission and the specular-glossiness
    extension (it would override the base colour), and the primitives drawn with them lose their
    vertex colours (glTF multiplies them in). Lenses (BLEND materials or lens / glass in the
    name) keep their look. A MASK material takes its cut-outs from the texture, so it is refused.
    """
    out = tint(gltf, rgba)
    framed = set()
    for i, (old, new) in enumerate(zip(gltf.get("materials", []), out.get("materials", []))):
        if _is_lens(old):
            new.clear()
            new.update(copy.deepcopy(old))
            continue
        if old.get("alphaMode") == "MASK":
            raise ValueError(f"material {old.get('name', i)!r} is a MASK cut-out")
        new["pbrMetallicRoughness"].pop("baseColorTexture", None)
        new["pbrMetallicRoughness"].pop("metallicRoughnessTexture", None)
        new["pbrMetallicRoughness"]["metallicFactor"] = 0.0  # metal renders black in Habitat
        new.get("extensions", {}).pop("KHR_materials_pbrSpecularGlossiness", None)
        new.pop("emissiveTexture", None)
        if "emissiveFactor" in new:
            new["emissiveFactor"] = [0, 0, 0]
        framed.add(i)
    if not framed:
        raise ValueError("no opaque frame material to recolour")
    for mesh in out.get("meshes", []):
        for primitive in mesh["primitives"]:
            if primitive.get("material") in framed:
                primitive["attributes"].pop("COLOR_0", None)
    return out


def lens_back_faces(gltf: dict, data: bytes) -> tuple[dict, bytes]:
    """A copy in which every lens primitive is drawn a second time with its triangles turned.

    Many lenses are single sheets, and habitat-sim 0.3.3 culls back faces even of doubleSided
    materials, so a tinted lens looked clear from one side.
    """
    out = copy.deepcopy(gltf)
    lenses = {i for i, m in enumerate(out.get("materials", [])) if _is_lens(m)}
    chunk = bytearray(data)
    for mesh in out.get("meshes", []):
        backs = []
        for primitive in mesh["primitives"]:
            if primitive.get("material") not in lenses or primitive.get("mode", 4) != 4:
                continue
            if "indices" in primitive:
                order = _accessor(out, data, primitive["indices"]).astype(np.int64).ravel()
            else:
                order = np.arange(out["accessors"][primitive["attributes"]["POSITION"]]["count"])
            flipped = order.reshape(-1, 3)[:, ::-1].astype("<u4").tobytes()
            chunk += b"\0" * (-len(chunk) % 4)
            out["bufferViews"].append({"buffer": 0, "byteOffset": len(chunk),
                                       "byteLength": len(flipped)})
            chunk += flipped
            out["accessors"].append({"bufferView": len(out["bufferViews"]) - 1,
                                     "componentType": 5125, "count": int(order.size),
                                     "type": "SCALAR"})
            backs.append({**copy.deepcopy(primitive), "indices": len(out["accessors"]) - 1})
        mesh["primitives"] += backs
    if len(chunk) != len(data):
        out["buffers"][0]["byteLength"] = len(chunk)
    return out, bytes(chunk)


def front_width(triangles: np.ndarray, front_share: float = FRONT_SHARE) -> float:
    """Width (x) of a pair turned by ``reorient`` (y up, lenses at -z), over the vertices in the
    front ``front_share`` of its depth: the frame front, without the temples behind it."""
    points = triangles.reshape(-1, 3)
    z0, z1 = points[:, 2].min(), points[:, 2].max()
    front = points[points[:, 2] <= z0 + front_share * (z1 - z0)]
    return float(np.ptp(front[:, 0]))


def write_config(glb: Path, up=None, front=None) -> dict:
    """Turn the GLB in place to y up / lenses at -z and write ``<model>.object_config.json``
    next to it with Habitat's default up and front and a scale giving a frame front of WIDTH_M.

    ``up`` / ``front`` are the model's own axes; without them they are guessed by
    ``orientation``. Call it on a fresh copy of the downloaded GLB: the turn is not undone.
    Returns the model's extents for the import record.
    """
    gltf, data = read_glb(glb)
    if up is None or front is None:
        up, front, _ = orientation(glb_triangles(gltf, data))
    gltf, data = lens_back_faces(reorient(gltf, up, front), data)
    write_glb(glb, gltf, data)
    triangles = glb_triangles(gltf, data)
    width = front_width(triangles)
    if width <= 0:
        raise ValueError("the frame front has no width")
    extent = np.ptp(triangles.reshape(-1, 3), axis=0)
    path = glb.with_name(glb.stem + ".object_config.json")
    path.write_text(json.dumps({"render_asset": glb.name, "up": [0, 1, 0], "front": [0, 0, -1],
                                "scale": [WIDTH_M / width] * 3}, indent=1) + "\n")
    return {"height_over_width": round(float(extent[1]) / width, 3),
            "up": [round(float(c), 4) for c in up],
            "front": [round(float(c), 4) for c in front]}


def import_hssd(root: Path, hssd: Path) -> list[tuple[GlassesModel, str]]:
    from homeseek.hssd import ObjectIndex, download_objects

    download_objects(list(HSSD_MODELS), hssd)
    index = ObjectIndex.from_csv(hssd / "semantics" / "objects.csv")
    out = []
    for model_id, attributes in HSSD_MODELS.items():
        m = GlassesModel(model_id, "hssd", HSSD_LICENCE, "HSSD authors",
                         "https://huggingface.co/datasets/hssd/hssd-hab", WIDTH_M,
                         dict(attributes), False)
        # a copy: HSSD's own object config stays as it is
        source = next((hssd / "objects").rglob(f"{model_id}.glb"))
        target = model_path(m, root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        write_config(target, *ORIENTATION.get(model_id, (None, None)))
        out.append((m, index.name(model_id) or model_id))
    return out


def import_objaverse(root: Path) -> tuple[list[tuple[GlassesModel, str]], dict]:
    import objaverse

    cache = root / "objaverse_cache"
    objaverse.BASE_PATH = str(cache)
    objaverse._VERSIONED_PATH = str(cache / "hf-objaverse-v1")
    lvis = objaverse.load_lvis_annotations()
    categories = {c: uids for c, uids in lvis.items() if re.search(LVIS_PATTERN, c, re.IGNORECASE)}
    uids = sorted({u for c in EYEWEAR for u in categories[c]})
    annotations = objaverse.load_annotations(uids)
    licences = Counter(a["license"] for a in annotations.values())
    if len(CANDIDATES) > MAX_CANDIDATES:
        raise ValueError(f"more than {MAX_CANDIDATES} candidates")
    for uid in CANDIDATES:
        if uid not in annotations or annotations[uid]["license"] not in LICENCES:
            raise ValueError(f"candidate {uid} is not a CC BY or CC0 eyewear model")
    files = objaverse.load_objects(list(CANDIDATES), download_processes=1)
    out, rejected = [], {}
    for uid, attributes in CANDIDATES.items():
        a = annotations[uid]
        m = GlassesModel(uid, "objaverse", LICENCES[a["license"]], a["user"]["username"],
                         a["viewerUrl"], WIDTH_M, dict(attributes), False)
        target = model_path(m, root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[uid], target)
        try:
            record = write_config(target, *ORIENTATION.get(uid, (None, None)))
        except (ValueError, KeyError) as error:  # compressed or otherwise unreadable
            rejected[uid] = f"unreadable mesh: {error}"
            continue
        if record["height_over_width"] > MAX_HEIGHT:
            rejected[uid] = f"height {record['height_over_width']} of the width"
            continue
        out.append((m, a["name"]))
    record = {
        "objaverse_version": objaverse.__version__,
        "lvis_categories": {c: len(u) for c, u in sorted(categories.items())},
        "eyewear_models": len(uids),
        "eyewear_licences": dict(sorted(licences.items())),
        "eyewear_licence_kept": sum(licences[k] for k in LICENCES),
        "eyewear_licence_rejected": sum(n for k, n in licences.items() if k not in LICENCES),
        "candidates_downloaded": len(CANDIDATES),
        "candidates_rejected": rejected,
        "candidates_dropped": DROPPED,
    }
    return out, record


def tinted(root: Path, models: list[tuple[GlassesModel, str]],
           tints: dict = TINTS) -> tuple[list[tuple[GlassesModel, str]], dict]:
    """Recoloured variants of the bases in ``tints`` and the variants that could not be made.

    Each run rewrites every variant's GLB and object config from its base as it is now, and its
    attributes are the base's with the new frame colour, so a corrected base carries over.
    """
    by_id = {m.model_id: (m, title) for m, title in models}
    out, skipped = [], {}
    for base_id, colour in tints.items():
        variant_id = f"{base_id}-{colour}"
        if variant_id in DROPPED_TINTS:
            skipped[variant_id] = DROPPED_TINTS[variant_id]
            continue
        if base_id not in by_id:
            skipped[variant_id] = "base model not imported"
            continue
        base, title = by_id[base_id]
        m = GlassesModel(variant_id, f"tint:{base_id}", base.licence, base.author, base.url,
                         base.width_m, {**base.attributes, "frame_colour": colour}, False)
        source = model_path(base, root)
        target = model_path(m, root)
        gltf, data = read_glb(source)
        try:
            recoloured = recolour(gltf, RGBA[colour])
        except ValueError as error:
            skipped[variant_id] = str(error)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        write_glb(target, recoloured, data)
        config = json.loads(source.with_name(base_id + ".object_config.json").read_text())
        config["render_asset"] = target.name
        target.with_name(variant_id + ".object_config.json").write_text(
            json.dumps(config, indent=1) + "\n")
        out.append((m, title))
    return out, skipped


def keep_checked(models: list[tuple[GlassesModel, str]], old: dict) -> None:
    """Keep what the author checked: a checked base keeps its catalogue attributes; a checked
    variant stays checked only if its attributes still match what its base gives it now."""
    for m, _ in models:
        before = old.get(m.model_id)
        if before is None or not before.checked:
            continue
        if m.source.startswith(TINT):
            m.checked = before.attributes == m.attributes
        else:
            m.attributes, m.checked = before.attributes, True


def credits(models: list[tuple[GlassesModel, str]]) -> str:
    lines = [
        "# Credits for the glasses models", "",
        "No model file is stored in this repository. `homeseek/tools/import_glasses.py` downloads",
        "them. Every model is turned upright and scaled so that its frame front is 0.14 m wide for",
        "the simulation; recoloured variants replace the base colours and textures of the frame.",
        "",
        "## HSSD (CC BY-NC 4.0)", "",
        "Mukul Khanna, Yongsen Mao, Hanxiao Jiang, Sanjay Haresh, Brennan Shacklett, Dhruv Batra,",
        "Alexander Clegg, Eric Undersander, Angel X. Chang, Manolis Savva. *Habitat Synthetic Scenes",
        "Dataset (HSSD-200): An Analysis of 3D Scene Scale and Realism Tradeoffs for ObjectGoal",
        "Navigation*. arXiv:2306.11290, 2023. <https://huggingface.co/datasets/hssd/hssd-hab>,",
        "licence <https://creativecommons.org/licenses/by-nc/4.0/>.", "",
    ]
    lines += [f"- {title} (`{m.model_id}`)" for m, title in models if m.source == "hssd"]
    lines += [
        "", "## Objaverse (CC BY 4.0 and CC0 1.0, per model)", "",
        "Models from Sketchfab, through Objaverse (Deitke et al., arXiv:2212.08051).",
        "Licences: <https://creativecommons.org/licenses/by/4.0/>,",
        "<https://creativecommons.org/publicdomain/zero/1.0/>.", "",
        "| Model | Author | Licence | URL | Recoloured variants |",
        "|---|---|---|---|---|",
    ]
    for m, title in models:
        if m.source != "objaverse":
            continue
        variants = ", ".join(v.attributes["frame_colour"] for v, _ in models
                             if v.source == f"tint:{m.model_id}")
        title = title.replace("|", "/")
        lines.append(f"| {title} | {m.author} | {m.licence} | <{m.url}> | {variants} |")
    hssd_variants = [v for v, _ in models if v.source.startswith("tint:")
                     and v.licence == HSSD_LICENCE]
    if hssd_variants:
        lines += ["", "Recoloured HSSD variants (same licence): "
                  + ", ".join(f"`{v.model_id}`" for v in hssd_variants) + "."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--hssd", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=Path("data/glasses/catalog.json"))
    ap.add_argument("--credits", type=Path, default=Path("docs/credits.md"))
    ap.add_argument("--record", type=Path, default=Path("results/02_glasses/glasses_import.json"))
    a = ap.parse_args()
    old = {m.model_id: m for m in load_catalog(a.catalog)} if a.catalog.exists() else {}
    models = import_hssd(a.data, a.hssd)
    objaverse_models, record = import_objaverse(a.data)
    models += objaverse_models
    keep_checked(models, old)
    variants, skipped = tinted(a.data, models)
    keep_checked(variants, old)
    models += variants
    catalogue = [m for m, _ in models]
    descriptions = sorted({description(m) for m in catalogue})
    a.catalog.parent.mkdir(parents=True, exist_ok=True)
    save_catalog(a.catalog, catalogue)
    a.credits.write_text(credits(models), encoding="utf-8")
    record.update({
        "catalogue_size": len(catalogue),
        "models_by_source": dict(sorted(Counter(
            m.source.split(":")[0] for m in catalogue).items())),
        "models_by_licence": dict(sorted(Counter(m.licence for m in catalogue).items())),
        "distinct_descriptions": len(descriptions),
        "sunglasses_descriptions": sum(d.endswith("sunglasses") for d in descriptions),
        "descriptions": descriptions,
        "tints_skipped": skipped,
    })
    a.record.parent.mkdir(parents=True, exist_ok=True)
    a.record.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
