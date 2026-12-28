"""Run the glasses detectors over the rendered set and score them (plan 2, Task 6).

  # laptop, env perc, one detector at a time (5.8 GB RAM):
  python -m homeseek.tools.eval_detection run --detector owlv2 --data /mnt/work/data/detection
  python -m homeseek.tools.eval_detection run --detector grounding_dino \\
      --data /mnt/work/data/detection
  # then (numpy + Pillow):
  python -m homeseek.tools.eval_detection score --data /mnt/work/data/detection \\
      --out results/02_glasses/detection

``run`` writes ``<data>/detections_<name>.jsonl`` (one line per view: id, seconds, boxes as
[x0, y0, x1, y1, score, label]) and ``detections_<name>.meta.json`` (versions, model, floor,
threads); it resumes after the last view written. ``score`` chooses each detector's threshold on
the val homes (``choose_threshold``) and writes ``metrics.json``, ``recall_by_distance.csv`` and
``examples.png`` to ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from homeseek.detection_eval import (
    BIN_LABELS,
    GO_RECALL,
    IOU_MIN,
    MAX_FP_PER_IMAGE,
    MIN_PX,
    OCCLUDED,
    Box,
    breakdown,
    choose_threshold,
    match,
    score_set,
    verdict,
    view_class,
)

THREADS = 4  # physical cores of the laptop's Ryzen 5 3500U
BREAKDOWN_KEYS = ("lens", "frame", "frame_colour", "shape", "source")
EXAMPLES_MAX_BYTES = 1_500_000


def load_records(data: Path) -> list:
    with (data / "records.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_detections(path: Path) -> dict:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = [Box(*b) for b in row["boxes"]]
    return out


def _seconds(path: Path) -> list:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["seconds"] for line in f if line.strip()]


# run ----------------------------------------------------------------------------------------

def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run(detector_name: str, data: Path, device: str = "cpu", limit: int = 0,
        tag: str = "") -> None:
    """Detect on every view (or the first ``limit``), appending to
    ``detections_<name>[_<tag>].jsonl``."""
    import PIL
    import torch
    import torchvision
    import transformers
    from PIL import Image

    from homeseek.perception.detectors import DETECTORS, MAX_BOXES, NMS_IOU, PROMPTS

    torch.set_num_threads(THREADS)
    records = load_records(data)
    stem = f"detections_{detector_name}" + (f"_{tag}" if tag else "")
    if limit:
        records = records[:limit]
    path = data / f"{stem}.jsonl"
    done = set(load_detections(path)) if path.exists() else set()
    t_load = time.time()
    det = DETECTORS[detector_name](device=device)
    meta = {"detector": detector_name, "model_id": det.model_id, "floor": det.floor,
            "prompts": PROMPTS, "nms_iou": NMS_IOU, "max_boxes": MAX_BOXES, "device": device,
            "threads": THREADS, "cpu": _cpu_name(),
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "load_seconds": round(time.time() - t_load, 1),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "torchvision": torchvision.__version__,
                         "transformers": transformers.__version__, "pillow": PIL.__version__,
                         "numpy": np.__version__}}
    (data / f"{stem}.meta.json").write_text(json.dumps(meta, indent=1))
    todo = [r for r in records if r["id"] not in done]
    print(f"{detector_name}: {len(done)} done, {len(todo)} to go", flush=True)
    t0 = time.time()
    with path.open("a", encoding="utf-8") as f:
        for k, r in enumerate(todo, 1):
            rgb = np.asarray(Image.open(data / r["image"]).convert("RGB"))
            t = time.perf_counter()
            boxes = det.detect(rgb, PROMPTS)
            dt = time.perf_counter() - t
            f.write(json.dumps({"id": r["id"], "seconds": round(dt, 3),
                                "boxes": [[b.x0, b.y0, b.x1, b.y1, b.score, b.label]
                                          for b in boxes]}) + "\n")
            if k % 25 == 0:
                f.flush()
                print(f"{k}/{len(todo)} {dt:.2f} s/img, {time.time() - t0:.0f} s", flush=True)


# score --------------------------------------------------------------------------------------

def dataset_counts(records: list) -> dict:
    out = {}
    for split in ("train", "val", "test"):
        rs = [r for r in records if r["split"] == split]
        rows = {b: {"counted": 0, "truncated": 0, "low_px": 0, "occluded": 0}
                for b in BIN_LABELS}
        for r in rs:
            if r["kind"] != "positive" or r["bin"] is None:
                continue
            kind = view_class(r)
            rows[r["bin"]][kind] += 1
            if kind == "counted" and r["target"]["occluded_frac"] >= OCCLUDED:
                rows[r["bin"]]["occluded"] += 1
        for b in BIN_LABELS:
            views = [r["target"] for r in rs if r["kind"] == "positive" and r["bin"] == b]
            rows[b]["median_box_width_px"] = (
                statistics.median(t["box"][2] - t["box"][0] for t in views) if views else None)
            rows[b]["median_visible_px"] = (
                statistics.median(t["visible_px"] for t in views) if views else None)
        out[split] = {"homes": len({r["scene_id"] for r in rs}),
                      "positives": sum(r["kind"] == "positive" for r in rs),
                      "negatives": sum(r["kind"] == "negative" for r in rs),
                      "positives_by_bin": rows,
                      "views_with_lookalike_in_view": sum(
                          bool(r["distractors"]) for r in rs if r["kind"] == "positive")}
    return out


def _split(records: list, split: str) -> list:
    return [r for r in records if r["split"] == split]


def _confusions(records: list, dets: dict, threshold: float) -> dict:
    """Counted test views whose target was missed but a look-alike was found, by the pair of
    descriptions (target -> found look-alike's model)."""
    rows: dict = {}
    for r in records:
        if r["kind"] != "positive" or r["bin"] is None or view_class(r) != "counted":
            continue
        boxes = [b for b in dets[r["id"]] if b.score >= threshold]
        if match(r["target"]["box"], boxes) is not None:
            continue
        for d in r["distractors"]:
            if match(d["box"], boxes) is not None:
                key = f"{r['target']['description']} -> {d['model_id']} ({d['source']})"
                rows[key] = rows.get(key, 0) + 1
    return dict(sorted(rows.items(), key=lambda kv: -kv[1]))


def score(data: Path, out: Path, detectors: list) -> dict:
    records = load_records(data)
    result = {"settings": {"bins_m": BIN_LABELS, "min_px": MIN_PX, "iou_min": IOU_MIN,
                           "occluded_from": OCCLUDED, "max_fp_per_negative_image":
                           MAX_FP_PER_IMAGE, "go_recall_test": GO_RECALL,
                           "threshold_chosen_on": "val"},
              "dataset": dataset_counts(records), "detectors": {}}
    render = data / "render_summary.json"
    if render.exists():
        result["render"] = json.loads(render.read_text())
    for name in detectors:
        path = data / f"detections_{name}.jsonl"
        dets = load_detections(path)
        missing = [r["id"] for r in records if r["id"] not in dets]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} views without detections")
        meta = json.loads((data / f"detections_{name}.meta.json").read_text())
        secs = _seconds(path)
        t = choose_threshold(records, dets, floor=meta["floor"])
        row = {"model_id": meta["model_id"], "floor": meta["floor"], "threshold": t,
               "threshold_at_floor": t == meta["floor"], "versions": meta["versions"],
               "device": meta["device"], "gpu": meta.get("gpu"), "cpu": meta["cpu"],
               "seconds_per_image": {"mean": round(statistics.mean(secs), 3),
                                     "median": round(statistics.median(secs), 3),
                                     "total": round(sum(secs), 1), "images": len(secs)}}
        for split in ("test", "train", "val"):
            row[split] = score_set(_split(records, split), dets, t)
        row["breakdown_test"] = {k: breakdown(_split(records, "test"), dets, t, k)
                                 for k in BREAKDOWN_KEYS}
        row["breakdown_all_splits"] = {k: breakdown(records, dets, t, k)
                                       for k in BREAKDOWN_KEYS}
        row["lookalike_found_target_missed_test"] = _confusions(_split(records, "test"), dets, t)
        row["verdict"] = verdict(row["test"])
        cpu = data / f"detections_{name}_cpu.jsonl"
        if cpu.exists():
            row["cpu_sample"] = cpu_check(cpu, dets, t)
        result["detectors"][name] = row
    best = max(detectors, key=lambda n: (
        result["detectors"][n]["verdict"] == "GO",
        result["detectors"][n]["test"]["bins"]["[1.0, 2.0)"]["recall"] or 0.0,
        result["detectors"][n]["test"]["bins"]["[2.0, 3.0)"]["recall"] or 0.0))
    result["best"] = best
    result["verdict"] = result["detectors"][best]["verdict"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
    write_csv(result, out / "recall_by_distance.csv")
    examples(records, load_detections(data / f"detections_{best}.jsonl"),
             result["detectors"][best]["threshold"], data, out / "examples.png", best)
    return result


def cpu_check(path: Path, dets: dict, threshold: float) -> dict:
    """Seconds per image of the laptop CPU sample, and how many of its views keep the same
    boxes over the threshold (count, and best score within 0.01) as the main run."""
    cpu = load_detections(path)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    secs = _seconds(path)
    same = 0
    for rid, boxes in cpu.items():
        a = sorted(b.score for b in boxes if b.score >= threshold)
        b = sorted(x.score for x in dets[rid] if x.score >= threshold)
        same += len(a) == len(b) and all(abs(x - y) <= 0.01 for x, y in zip(a, b))
    return {"views": len(cpu), "same_boxes_over_threshold": same, "cpu": meta["cpu"],
            "threads": meta["threads"], "versions": meta["versions"],
            "seconds_per_image": {"mean": round(statistics.mean(secs), 3),
                                  "median": round(statistics.median(secs), 3)}}


def write_csv(result: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["detector", "split", "row", "bin_m", "n", "found", "recall", "ci95_lo",
                    "ci95_hi", "lookalike_only", "threshold", "fp_per_negative_image"])
        for name, d in result["detectors"].items():
            for split in ("test", "train", "val"):
                s = d[split]
                for row in ("bins", "truncated", "low_px", "occluded"):
                    for b, v in s[row].items():
                        ci = v["ci95"] or [None, None]
                        w.writerow([name, split, "counted" if row == "bins" else row, b,
                                    v["n"], v["found"],
                                    None if v["recall"] is None else round(v["recall"], 4),
                                    None if ci[0] is None else round(ci[0], 4),
                                    None if ci[1] is None else round(ci[1], 4),
                                    v["distractor_only"], d["threshold"],
                                    s["negatives"]["fp_per_image"]])


def examples(records: list, dets: dict, threshold: float, data: Path, path: Path,
             name: str) -> None:
    """Per bin, two hits and two misses on counted test views: a 320 x 240 crop around the
    target at full resolution, its box green, detections over the threshold red (score)."""
    import random

    from PIL import Image, ImageDraw

    rng = random.Random(0)
    tw, th, head = 320, 240, 16
    cols = 4
    sheet = Image.new("RGB", (cols * tw, len(BIN_LABELS) * (th + head)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, b in enumerate(BIN_LABELS):
        views = [r for r in records if r["split"] == "test" and r["kind"] == "positive"
                 and r["bin"] == b and view_class(r) == "counted"]
        hits, misses = [], []
        for r in views:
            boxes = [x for x in dets[r["id"]] if x.score >= threshold]
            (hits if match(r["target"]["box"], boxes) else misses).append((r, boxes))
        picks = rng.sample(hits, min(2, len(hits))) + rng.sample(misses, min(2, len(misses)))
        for col, (r, boxes) in enumerate(picks):
            img = Image.open(data / r["image"]).convert("RGB")
            x0, y0, x1, y1 = r["target"]["box"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            left = int(min(max(cx - tw / 2, 0), img.width - tw))
            top = int(min(max(cy - th / 2, 0), img.height - th))
            tile = img.crop((left, top, left + tw, top + th))
            d = ImageDraw.Draw(tile)
            for x in boxes:
                d.rectangle((x.x0 - left, x.y0 - top, x.x1 - left, x.y1 - top), outline="red")
                d.text((x.x0 - left, max(0, x.y0 - top - 10)), f"{x.score:.2f}", fill="red")
            d.rectangle((x0 - left, y0 - top, x1 - left, y1 - top), outline="lime")
            top_px = row * (th + head)
            sheet.paste(tile, (col * tw, top_px + head))
            hit = match(r["target"]["box"], boxes) is not None
            draw.text((col * tw + 4, top_px + 2),
                      f"{b} m {r['distance']:.1f} m {r['target']['visible_px']} px "
                      f"{r['lens']} {'HIT' if hit else 'MISS'}", fill="black")
    sheet.info["Comment"] = f"{name} threshold {threshold:.4f}"
    q = sheet.quantize(colors=128)
    q.save(path, optimize=True)
    if path.stat().st_size > EXAMPLES_MAX_BYTES:
        sheet.resize((sheet.width * 3 // 4, sheet.height * 3 // 4)).quantize(colors=96).save(
            path, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--detector", required=True, choices=("owlv2", "grounding_dino"))
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--limit", type=int, default=0, help="only the first N views (timing)")
    r.add_argument("--tag", default="", help="suffix of the output files, e.g. cpu")
    s = sub.add_parser("score")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, default=Path("results/02_glasses/detection"))
    s.add_argument("--detectors", nargs="+", default=["owlv2", "grounding_dino"])
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.detector, a.data, a.device, a.limit, a.tag)
    else:
        res = score(a.data, a.out, a.detectors)
        for n, d in res["detectors"].items():
            print(n, "threshold", round(d["threshold"], 4), d["verdict"],
                  {b: v["recall"] for b, v in d["test"]["bins"].items()},
                  "fp", d["test"]["negatives"]["fp_per_image"])


if __name__ == "__main__":
    main()
