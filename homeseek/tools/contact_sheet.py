"""Render every catalogue model on a pilot-home table into one contact sheet (env ``hab``).

  python -m homeseek.tools.contact_sheet --hssd /mnt/work/data/hssd --glasses /mnt/work/data/glasses

Each model stands at the same spot on a table, lenses facing the same way, and is seen from two
robot camera positions: 0.8 m away to its front-left and 1.5 m away to its right, both 1.25 m
above the floor. The camera there is zoomed (45 degrees wide, looking 30 degrees down) so that the
author can read frame colour, shape, rim and lens off the sheet; the robot's own 79-degree camera
would show the pair about 60 pixels wide. Under each pair of views: the model id, its current
``description()`` and the size of its box in the simulator (width across the lenses x depth x
height, cm). The numbers go to a JSON file next to the sheet.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from homeseek.catalog import GlassesModel, description, load_catalog
from homeseek.episode import Pose2D

SCENE = "102816756"
VIEWS = (("front-left", 0.8, math.radians(45)), ("right", 1.5, -math.pi / 2))
CROP = (240, 180)  # width, height of one view on the sheet
MIN_PX = 200  # semantic pixels both views of the spot must show
MAX_BYTES = 1_500_000
SHEET_CAMERA_ARGS = {"hfov": 45.0, "pitch_deg": -30.0}
COLUMNS = 4


def view_poses(position, yaw: float) -> list[Pose2D]:
    """Robot poses of the views, each facing the position; lenses face ``yaw``.

    Front-left is 45 degrees to the pair's own left of straight ahead, right is the pair's right.
    """
    poses = []
    for _, distance, offset in VIEWS:
        a = yaw + offset
        x = position[0] + distance * math.cos(a)
        y = position[1] + distance * math.sin(a)
        poses.append(Pose2D(float(x), float(y), math.atan2(position[1] - y, position[0] - x)))
    return poses


def crop_box(mask: np.ndarray, aspect: float = CROP[0] / CROP[1], pad: float = 1.6,
             min_height: int = 90) -> tuple[int, int, int, int]:
    """(row0, row1, col0, col1) of a window with the given aspect around the mask, inside the
    image; the whole image centre if the mask is empty."""
    h, w = mask.shape
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        cr, cc, height = h / 2, w / 2, float(h)
    else:
        cr, cc = (rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2
        height = max((np.ptp(rows) + 1) * pad, (np.ptp(cols) + 1) * pad / aspect, min_height)
    height = min(height, h, w / aspect)
    width = height * aspect
    r0 = round(float(min(max(cr - height / 2, 0), h - height)))
    c0 = round(float(min(max(cc - width / 2, 0), w - width)))
    return r0, r0 + round(float(height)), c0, c0 + round(float(width))


def _touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def find_spot(home, surfaces, boxes, model: GlassesModel, root: Path, rng):
    """(position, yaw) on a table where both views see the whole model, from navigable floor."""
    from homeseek.placement import sample_placement

    for _ in range(400):
        got = sample_placement(surfaces, (0.14, 0.15), rng)
        if got is None:
            break
        i, position, yaw = got
        others = [b for j, b in enumerate(boxes) if j != surfaces[i].furniture_instance]
        got = sample_placement([surfaces[i]], (0.14, 0.15), rng, obstacles=others)
        if got is None:
            continue
        _, position, yaw = got
        poses = view_poses(position, yaw)
        if not all(home.navigable((p.x, p.y)) for p in poses):
            continue
        obj = home.add_glasses(model, root, position, yaw)
        try:
            sid = home.semantic_id(obj)
            masks = [home.render(p)["semantic"] == sid for p in poses]
            if all(m.sum() >= MIN_PX and not _touches_border(m) for m in masks):
                return position, yaw
        finally:
            home.remove(obj)
    raise RuntimeError("no table spot with both views free")


def shoot(home, model: GlassesModel, root: Path, position, yaw: float) -> dict:
    """Both views of one model, cropped, and its box size at yaw 0."""
    obj = home.add_glasses(model, root, position, 0.0)
    try:
        box = home.box(obj)
        size = np.ptp(box, axis=0)  # yaw 0: lenses face world +x, width is along y
        home.move(obj, position, yaw)
        sid = home.semantic_id(obj)
        views, pixels = [], []
        for pose in view_poses(position, yaw):
            obs = home.render(pose)
            mask = obs["semantic"] == sid
            r0, r1, c0, c1 = crop_box(mask)
            views.append(obs["rgb"][r0:r1, c0:c1])
            pixels.append(int(mask.sum()))
    finally:
        home.remove(obj)
    return {"views": views, "pixels": pixels,
            "size_cm": [round(float(size[k]) * 100, 1) for k in (1, 0, 2)]}


def tile(models: list[GlassesModel], shots: list[dict], out: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    cw, ch = CROP
    text_h = 34
    cell_w, cell_h = 2 * cw + 6, ch + text_h + 6
    rows = math.ceil(len(models) / COLUMNS)
    sheet = Image.new("RGB", (COLUMNS * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (m, shot) in enumerate(zip(models, shots)):
        x0, y0 = (k % COLUMNS) * cell_w, (k // COLUMNS) * cell_h
        for v, view in enumerate(shot["views"]):
            image = Image.fromarray(view).resize(CROP, Image.LANCZOS)
            sheet.paste(image, (x0 + v * cw, y0))
        w, d, h = shot["size_cm"]
        line1 = f"{m.model_id}  {w}x{d}x{h} cm"
        if min(shot["pixels"]) < MIN_PX:
            line1 += f"  px {shot['pixels']}"
        draw.text((x0 + 2, y0 + ch + 2), line1, fill="black", font=font)
        draw.text((x0 + 2, y0 + ch + 17), description(m), fill="black", font=font)
    sheet.save(out, optimize=True)
    if out.stat().st_size > MAX_BYTES:  # photos: a 256-colour palette keeps the file small
        sheet.quantize(256, dither=Image.Dither.NONE).save(out, optimize=True)
    if out.stat().st_size > MAX_BYTES:
        raise RuntimeError(f"{out} is {out.stat().st_size} bytes")


def main() -> None:
    from homeseek.hssd import ObjectIndex
    from homeseek.placement import scene_surfaces
    from homeseek.sim.home import CameraSpec, Home

    ap = argparse.ArgumentParser()
    ap.add_argument("--hssd", type=Path, required=True)
    ap.add_argument("--glasses", type=Path, required=True)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--catalog", type=Path, default=Path("data/glasses/catalog.json"))
    ap.add_argument("--out", type=Path, default=Path("results/02_glasses/catalog_sheet.png"))
    ap.add_argument("--detail", type=Path, help="also write each model's views here, full size")
    ap.add_argument("--only", nargs="*", help="model ids (default: all)")
    a = ap.parse_args()
    models = load_catalog(a.catalog)
    if a.only:
        models = [m for m in models if m.model_id in a.only]
    scene = json.loads((a.hssd / "scenes" / f"{a.scene}.scene_instance.json").read_text())
    index = ObjectIndex.from_csv(a.hssd / "semantics" / "objects.csv")
    surfaces = scene_surfaces(scene, a.hssd / "objects", index, {"table"})
    home = Home(a.hssd, a.scene, CameraSpec(**SHEET_CAMERA_ARGS))
    try:
        position, yaw = find_spot(home, surfaces, home.obstacle_boxes(), models[0], a.glasses,
                                  random.Random(0))
        shots = []
        for m in models:
            shots.append(shoot(home, m, a.glasses, position, yaw))
            print(m.model_id, shots[-1]["pixels"], shots[-1]["size_cm"], flush=True)
    finally:
        home.close()
    if a.detail:
        from PIL import Image

        a.detail.mkdir(parents=True, exist_ok=True)
        for m, shot in zip(models, shots):
            row = np.concatenate([np.asarray(Image.fromarray(v).resize((480, 360)))
                                  for v in shot["views"]], axis=1)
            Image.fromarray(row).save(a.detail / f"{m.model_id}.png")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tile(models, shots, a.out)
    record = {"scene": a.scene, "position_world": [round(float(c), 4) for c in position],
              "yaw": round(yaw, 4), "views": [v[:2] for v in VIEWS],
              "models": {m.model_id: {"description": description(m), "pixels": s["pixels"],
                                      "size_cm_width_depth_height": s["size_cm"]}
                         for m, s in zip(models, shots)}}
    a.out.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    print(a.out, a.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
