"""Scoring the glasses detection-at-distance test (plan 2, Task 6): pure, no models.

A record is one rendered view (``homeseek.tools.render_detection_set``), a dict with ``id``,
``split``, ``kind`` ("positive" or "negative"), ``distance`` (horizontal camera-to-target metres,
None for negatives), ``bin`` and, for positives, ``target`` = {box, visible_px, truncated,
occluded_frac} and ``distractors`` = [{box, visible_px}]. Boxes are (x0, y0, x1, y1) in pixels
with x1 and y1 one past the last pixel column and row, the convention of the detectors' boxes.

A positive is counted in its distance bin only with ``visible_px >= MIN_PX`` and not truncated
(box touching the image border); truncated and low-pixel views get their own rows (plan 2
Review Focus 5). Views with ``occluded_frac >= OCCLUDED`` stay counted and are repeated in an
``occluded`` row. A detection on a look-alike's box "found a pair" and is reported apart:
telling the pairs apart is the verify step's job (plan 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from homeseek.metrics import wilson

BINS = ((0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 6.0))  # metres, [lo, hi)
MIN_PX = 40
IOU_MIN = 0.25
OCCLUDED = 0.5  # occluded_frac from which a counted view is also listed as occluded
MAX_FP_PER_IMAGE = 0.10
GO_RECALL = {"[1.0, 2.0)": 0.80, "[2.0, 3.0)": 0.50}


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    label: str

    def xyxy(self) -> tuple:
        return (self.x0, self.y0, self.x1, self.y1)


def _label(lo: float, hi: float) -> str:
    return f"[{lo}, {hi})"


BIN_LABELS = tuple(_label(lo, hi) for lo, hi in BINS)


def bin_label(distance: float) -> str | None:
    for lo, hi in BINS:
        if lo <= distance < hi:
            return _label(lo, hi)
    return None


def is_truncated(box: Any, width: int, height: int) -> bool:
    """Whether a pixel box (x1, y1 one past its last pixel) touches the image border."""
    x0, y0, x1, y1 = box
    return x0 <= 0 or y0 <= 0 or x1 >= width or y1 >= height


def mask_box(mask: np.ndarray) -> list | None:
    """Half-open pixel box [x0, y0, x1, y1] of a boolean mask, None if it is empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def occluded_fraction(visible_px: int, alone_px: int) -> float:
    """1 - visible / alone pixels, clipped to [0, 1]; 1 if nothing shows even alone."""
    if alone_px <= 0:
        return 1.0
    return min(1.0, max(0.0, 1.0 - visible_px / alone_px))


def negatives_needed(n_positives: int) -> int:
    """One negative view per two positives, rounded up."""
    return (n_positives + 1) // 2


def iou(a: Any, b: Any) -> float:
    """Intersection over union of two (x0, y0, x1, y1) boxes, as continuous areas."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt_box: Any, boxes: list, iou_min: float = IOU_MIN) -> Box | None:
    """The box with the best IoU with ``gt_box`` if it reaches ``iou_min``; any glasses prompt
    counts. Ties keep the first."""
    best, best_iou = None, iou_min
    for b in boxes:
        v = iou(gt_box, b.xyxy())
        if v >= best_iou and (best is None or v > best_iou):
            best, best_iou = b, v
    return best


def _kept(detections: dict, rid: str, threshold: float) -> list:
    if rid not in detections:
        raise KeyError(f"no detections for view {rid}")
    return [b for b in detections[rid] if b.score >= threshold]


def _outcome(record: dict, boxes: list) -> tuple:
    """(target found, a look-alike found without the target) for one positive view."""
    hit = match(record["target"]["box"], boxes)
    if hit is not None:
        return True, False
    rest = [b for b in boxes if b is not hit]
    other = any(match(d["box"], rest) is not None for d in record.get("distractors", []))
    return False, other


def _row(outcomes: list) -> dict:
    n = len(outcomes)
    found = sum(f for f, _ in outcomes)
    other = sum(o for _, o in outcomes)
    if n == 0:
        return {"n": 0, "found": 0, "recall": None, "ci95": None, "distractor_only": 0,
                "pair_found": 0}
    lo, hi = wilson(found, n)
    return {"n": n, "found": found, "recall": found / n, "ci95": [lo, hi],
            "distractor_only": other, "pair_found": found + other}


def view_class(record: dict) -> str:
    """"counted", "truncated" or "low_px" for a positive view."""
    t = record["target"]
    if t["truncated"]:
        return "truncated"
    if t["visible_px"] < MIN_PX:
        return "low_px"
    return "counted"


def score_set(records: list, detections: dict, threshold: float) -> dict:
    """Recall per distance bin (counted views, with Wilson 95 % intervals), the truncated,
    low-pixel and occluded rows, and false positives per negative image, at ``threshold``.

    ``detections`` maps a view id to its boxes (every prompt); boxes under the threshold are
    dropped. Every view needs an entry, empty if nothing was found.
    """
    rows: dict = {k: {b: [] for b in BIN_LABELS} for k in
                  ("counted", "truncated", "low_px", "occluded")}
    fps, with_fp, n_neg, unmatched, n_pos = 0, 0, 0, 0, 0
    for r in records:
        boxes = _kept(detections, r["id"], threshold)
        if r["kind"] == "negative":
            n_neg += 1
            fps += len(boxes)
            with_fp += bool(boxes)
            continue
        if r["bin"] is None:
            continue
        n_pos += 1
        outcome = _outcome(r, boxes)
        kind = view_class(r)
        rows[kind][r["bin"]].append(outcome)
        if kind == "counted" and r["target"]["occluded_frac"] >= OCCLUDED:
            rows["occluded"][r["bin"]].append(outcome)
        gts = [r["target"]["box"]] + [d["box"] for d in r.get("distractors", [])]
        unmatched += sum(all(iou(g, b.xyxy()) < IOU_MIN for g in gts) for b in boxes)
    out = {"threshold": threshold,
           "bins": {b: _row(v) for b, v in rows["counted"].items()}}
    for k in ("truncated", "low_px", "occluded"):
        out[k] = {b: _row(v) for b, v in rows[k].items()}
    negatives = {"n": n_neg, "false_positives": fps, "fp_per_image": None,
                 "images_with_fp": with_fp, "images_with_fp_ci95": None}
    if n_neg:
        negatives["fp_per_image"] = fps / n_neg
        negatives["images_with_fp_ci95"] = list(wilson(with_fp, n_neg))
    out["negatives"] = negatives
    out["positives_unmatched_boxes_per_image"] = unmatched / n_pos if n_pos else None
    return out


def choose_threshold(records: list, detections: dict, max_fp: float = MAX_FP_PER_IMAGE,
                     floor: float = 0.0) -> float:
    """The lowest score threshold with at most ``max_fp`` false positives per negative image,
    on the **val** negatives only; never under ``floor`` (the score down to which the detector
    was run)."""
    negs = [r for r in records if r["kind"] == "negative" and r["split"] == "val"]
    if not negs:
        raise ValueError("no val negatives to choose a threshold on")
    scores = sorted((b.score for r in negs for b in detections[r["id"]]), reverse=True)
    allowed = math.floor(max_fp * len(negs) + 1e-9)
    if len(scores) <= allowed:
        return floor
    return max(floor, math.nextafter(scores[allowed], math.inf))


def breakdown(records: list, detections: dict, threshold: float, key: str) -> dict:
    """Recall of the counted positives grouped by ``record[key]``: per bin and "all"."""
    groups: dict = {}
    for r in records:
        if r["kind"] != "positive" or r["bin"] is None or view_class(r) != "counted":
            continue
        outcome = _outcome(r, _kept(detections, r["id"], threshold))
        g = groups.setdefault(str(r.get(key)), {b: [] for b in (*BIN_LABELS, "all")})
        g[r["bin"]].append(outcome)
        g["all"].append(outcome)
    return {k: {b: _row(v) for b, v in g.items()} for k, g in sorted(groups.items())}


def verdict(scored: dict) -> str:
    """GO if the key bins reach their recall at <= 0.10 false positives per negative image."""
    fp = scored["negatives"]["fp_per_image"]
    if fp is None or fp > MAX_FP_PER_IMAGE:
        return "NO-GO"
    for b, need in GO_RECALL.items():
        got = scored["bins"][b]["recall"]
        if got is None or got < need:
            return "NO-GO"
    return "GO"
