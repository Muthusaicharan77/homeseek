"""Import the glasses models and write the catalogue, the credits and an import record.

  python -m homeseek.tools.import_glasses --data /mnt/work/data/glasses --hssd /mnt/work/data/hssd

Meshes and their Habitat object configs go to ``<data>/{hssd,objaverse,tinted}/``. Attributes are
first taken from model names. A rerun keeps the attributes of models already marked checked and
the up / front of object configs already there.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from homeseek.catalog import (
    HSSD_LICENCE,
    GlassesModel,
    description,
    load_catalog,
    model_path,
    save_catalog,
)
from homeseek.glb import glb_bounds, glb_triangles, read_glb, tint, write_glb

WIDTH_M = 0.14
MAX_HEIGHT = 0.6  # of the width; a taller mesh is not a lone pair of glasses
MAX_CANDIDATES = 30
LVIS_PATTERN = "glass|spectacle|sunglass"
EYEWEAR = ("spectacles", "sunglasses")  # the other matches are drinking glasses and hourglasses
LICENCES = {"by": "CC-BY-4.0", "cc0": "CC0-1.0"}

HSSD_MODELS = ("74719799dd6db4311fb6cb0a62f9e2892006e2b7",
               "d2c0aeb28407ba01f6934b50e7078b6a7103f49a",
               "e903b2fc42ecaa04ba1facfed58e4e7ae4795c51")

# attributes: frame colour, shape, frame, lens
_BLACK = ("black", "rectangular", "full-rim", "clear")


def _a(colour="black", shape="rectangular", frame="full-rim", lens="clear"):
    return {"frame_colour": colour, "shape": shape, "frame": frame, "lens": lens}


# Objaverse uid -> attributes read off the model's name. Picked by name from the CC BY / CC0
# spectacles and sunglasses: names that say what the pair looks like, meshes of moderate size,
# no toys, props or packs.
CANDIDATES = {
    "00d1cb5aa82745228a3b764c97f867de": _a(shape="aviator", lens="tinted"),
    "97a01b34ff944f928e39fb947b1ed09d": _a(shape="round"),
    "2db7e238fad644719a7d2d6237f4b177": _a(shape="cat-eye"),
    "a9e9aef9d630407f9956eca64d54719e": _a(shape="cat-eye"),
    "a9de4519ecf84395a16f0852fbc1f058": _a(shape="aviator"),
    "ecf02296184a4d8f99185f932c65dc28": _a(shape="round", lens="tinted"),
    "2dfdd57b93224b0cb2f72015deac0978": _a("red"),
    "97ee5b77987b47d79e474d0668dabe54": _a("red"),
    "85acf3d110314662b2f502d868913538": _a("red"),
    "9eeebcf9bead483d8fdf200a068c7013": _a("white"),
    "7b93e171b4914934aee65ac10d56d94e": _a(),
    "79423b5af040464495ebd44e5e9f6390": _a("white", lens="tinted"),
    "69d530f7e6bd45b9b3d9f16dae627348": _a(lens="tinted"),
    "59d9581baffd46f7941a6188b77a18c6": _a("brown", lens="tinted"),
    "5594893683184664b166db8a28a55bc0": _a(lens="tinted"),
    "88fab00e70e642aa96aaa331289ed05f": _a(),
    "7f7155d68356435e916fa4b80b4468ca": _a("gold", "round"),
    "ebd73da0dd6f45e49a3c93212e5daf45": _a(),
    "b989fd5beb7a4694a67ad4ec3ca31bbd": _a(shape="round"),
    "c601af58d0874673ab9d2032863fa30a": _a(lens="tinted"),
    "c3603763da7c41359f58f7943bf06ab6": _a(),
    "b74c7b814fc646de8ec874abfc72d722": _a("gold", "aviator", lens="tinted"),
    "66a185f373c944a68dc09ee3ff19ab0f": _a("gold", "aviator", lens="tinted"),
    "3b69e3eaef614f76aaeb52ca451eeeb2": _a(),
    "d35bd3291ea5409db09c8bd6ab7acc4f": _a(),
    "e4f348e98ceb45e3abc77da5b738f1b2": _a(),
    "727fcd6989e7473a9df1f23af9d21cbd": _a("silver", "aviator", lens="tinted"),
    "1b3ce0d47a7742619e959d729918a6b1": _a(),
    "c64164760318411588b90671b76adb9c": _a(),
    "680d580873354071972160a3a9ee6659": _a(),
}

# tint variants: base model -> frame colour. A variant keeps the base's other attributes.
TINTS = {
    "97a01b34ff944f928e39fb947b1ed09d": "blue",
    "2db7e238fad644719a7d2d6237f4b177": "red",
    "7b93e171b4914934aee65ac10d56d94e": "brown",
    "3b69e3eaef614f76aaeb52ca451eeeb2": "silver",
    "00d1cb5aa82745228a3b764c97f867de": "gold",
    "c601af58d0874673ab9d2032863fa30a": "blue",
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


def recolour(gltf: dict, rgba: tuple) -> dict:
    """A tinted copy whose colour shows: no base colour textures, see-through lenses kept."""
    out = tint(gltf, rgba)
    changed = 0
    for old, new in zip(gltf.get("materials", []), out.get("materials", [])):
        if old.get("alphaMode") == "BLEND":
            new.clear()
            new.update(copy.deepcopy(old))
            continue
        new["pbrMetallicRoughness"].pop("baseColorTexture", None)
        # this extension would override the base colour
        new.get("extensions", {}).pop("KHR_materials_pbrSpecularGlossiness", None)
        changed += 1
    if not changed:
        raise ValueError("no opaque material to recolour")
    return out


def write_config(glb: Path) -> dict:
    """``<model>.object_config.json`` next to the GLB; the model's extents for the record."""
    gltf, data = read_glb(glb)
    up, front, _ = orientation(glb_triangles(gltf, data))
    path = glb.with_name(glb.stem + ".object_config.json")
    if path.exists():
        old = json.loads(path.read_text())
        up, front = old["up"], old["front"]
    extent = np.ptp(glb_bounds(gltf, data), axis=0)
    height_axis = int(np.argmax(np.abs(up)))
    width = float(np.delete(extent, height_axis).max())
    scale = WIDTH_M / width
    path.write_text(json.dumps({"render_asset": glb.name, "up": up, "front": front,
                                "scale": [scale] * 3}, indent=1) + "\n")
    return {"height_over_width": round(float(extent[height_axis]) / width, 3)}


def import_hssd(root: Path, hssd: Path) -> list[tuple[GlassesModel, str]]:
    from homeseek.hssd import ObjectIndex, download_objects

    download_objects(list(HSSD_MODELS), hssd)
    index = ObjectIndex.from_csv(hssd / "semantics" / "objects.csv")
    out = []
    for model_id in HSSD_MODELS:
        m = GlassesModel(model_id, "hssd", HSSD_LICENCE, "HSSD authors",
                         "https://huggingface.co/datasets/hssd/hssd-hab", WIDTH_M,
                         _a(*_BLACK), False)
        # a copy: HSSD's own object config stays as it is
        source = next((hssd / "objects").rglob(f"{model_id}.glb"))
        target = model_path(m, root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        write_config(target)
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
                         a["viewerUrl"], WIDTH_M, attributes, False)
        target = model_path(m, root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files[uid], target)
        try:
            record = write_config(target)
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
    }
    return out, record


def tinted(root: Path, models: list[tuple[GlassesModel, str]]) -> list[tuple[GlassesModel, str]]:
    by_id = {m.model_id: (m, title) for m, title in models}
    out = []
    for base_id, colour in TINTS.items():
        if base_id not in by_id:
            print("no tint of", base_id, "(not imported)")
            continue
        base, title = by_id[base_id]
        m = GlassesModel(f"{base_id}-{colour}", f"tint:{base_id}", base.licence, base.author,
                         base.url, base.width_m, {**base.attributes, "frame_colour": colour},
                         False)
        source = model_path(base, root)
        target = model_path(m, root)
        target.parent.mkdir(parents=True, exist_ok=True)
        gltf, data = read_glb(source)
        try:
            write_glb(target, recolour(gltf, RGBA[colour]), data)
        except ValueError as error:
            print("no tint of", base_id, error)
            continue
        config = json.loads(source.with_name(base_id + ".object_config.json").read_text())
        config["render_asset"] = target.name
        config_path = target.with_name(m.model_id + ".object_config.json")
        if not config_path.exists():
            config_path.write_text(json.dumps(config, indent=1) + "\n")
        out.append((m, title))
    return out


def credits(models: list[tuple[GlassesModel, str]]) -> str:
    lines = [
        "# Credits for the glasses models", "",
        "No model file is stored in this repository. `homeseek/tools/import_glasses.py` downloads",
        "them. Every model is scaled to a width of 0.14 m for the simulation; recoloured variants",
        "replace the base colours and textures of the frame.", "",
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
    models += tinted(a.data, models)
    for m, _ in models:
        if m.model_id in old and old[m.model_id].checked:
            m.attributes, m.checked = old[m.model_id].attributes, True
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
    })
    a.record.parent.mkdir(parents=True, exist_ok=True)
    a.record.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
