import math

import pytest

from homeseek.detection_eval import (
    BINS,
    MAX_FP_PER_IMAGE,
    Box,
    bin_label,
    breakdown,
    choose_threshold,
    iou,
    is_truncated,
    match,
    score_set,
    verdict,
)


def _box(x0, y0, x1, y1, score=0.9, label="glasses"):
    return Box(x0, y0, x1, y1, score, label)


def _pos(rid, distance, box=(100, 100, 140, 120), px=200, truncated=False, occluded=0.0,
         split="test", distractors=(), **extra):
    return {"id": rid, "split": split, "kind": "positive", "distance": distance,
            "bin": bin_label(distance),
            "target": {"box": list(box), "visible_px": px, "truncated": truncated,
                       "occluded_frac": occluded},
            "distractors": [{"box": list(b), "visible_px": 100} for b in distractors],
            **extra}


def _neg(rid, split="test"):
    return {"id": rid, "split": split, "kind": "negative", "distance": None, "bin": None,
            "target": None, "distractors": []}


# geometry -----------------------------------------------------------------------------------

def test_iou_identical_disjoint_and_half():
    a = (0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, (20, 20, 30, 30)) == 0.0
    assert iou(a, (0, 0, 10, 5)) == pytest.approx(0.5)
    assert iou(a, (10, 0, 20, 10)) == 0.0  # touching edges share no area


def test_iou_degenerate_box_is_zero():
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_match_takes_best_iou_at_or_above_min():
    gt = (0, 0, 10, 10)
    low = _box(0, 0, 10, 2, score=0.99)  # iou 0.2
    mid = _box(0, 0, 10, 5, score=0.3)  # iou 0.5
    best = _box(0, 0, 10, 9, score=0.1)  # iou 0.9
    assert match(gt, [low, mid, best]) is best
    assert match(gt, [low]) is None


def test_match_iou_exactly_at_min_counts():
    gt = (0, 0, 100, 100)
    quarter = _box(0, 0, 100, 25)  # iou 0.25 exactly
    assert match(gt, [quarter], iou_min=0.25) is quarter
    assert match(gt, [quarter], iou_min=0.26) is None


def test_match_any_glasses_prompt_counts():
    gt = (0, 0, 10, 10)
    sun = _box(0, 0, 10, 10, label="sunglasses")
    assert match(gt, [sun]) is sun
    assert match(gt, []) is None


def test_bin_label_edges():
    assert [b for b in BINS] == [(0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 6.0)]
    assert bin_label(0.5) == "[0.5, 1.0)"
    assert bin_label(0.999) == "[0.5, 1.0)"
    assert bin_label(1.0) == "[1.0, 2.0)"
    assert bin_label(5.99) == "[4.5, 6.0)"
    assert bin_label(6.0) is None
    assert bin_label(0.4) is None


def test_is_truncated_touches_border():
    assert is_truncated((0, 10, 20, 30), 640, 480)
    assert is_truncated((10, 10, 640, 30), 640, 480)
    assert is_truncated((10, 10, 20, 480), 640, 480)
    assert not is_truncated((1, 1, 639, 479), 640, 480)


# score_set ----------------------------------------------------------------------------------

def test_score_set_recall_per_bin_with_wilson():
    records = [_pos("a", 1.5), _pos("b", 1.5), _pos("c", 2.5), _neg("n1"), _neg("n2")]
    dets = {"a": [_box(100, 100, 140, 120)], "b": [], "c": [_box(100, 100, 140, 120)],
            "n1": [], "n2": []}
    out = score_set(records, dets, threshold=0.5)
    row = out["bins"]["[1.0, 2.0)"]
    assert row["n"] == 2 and row["found"] == 1 and row["recall"] == pytest.approx(0.5)
    assert row["ci95"] == pytest.approx([0.0945, 0.9055], abs=1e-3)
    assert out["bins"]["[2.0, 3.0)"]["recall"] == 1.0
    assert out["bins"]["[0.5, 1.0)"] == {"n": 0, "found": 0, "recall": None, "ci95": None,
                                         "distractor_only": 0, "pair_found": 0}
    assert out["negatives"]["n"] == 2 and out["negatives"]["fp_per_image"] == 0.0


def test_score_set_applies_threshold():
    records = [_pos("a", 1.5), _neg("n")]
    dets = {"a": [_box(100, 100, 140, 120, score=0.4)], "n": [_box(0, 0, 9, 9, score=0.45)]}
    out = score_set(records, dets, threshold=0.5)
    assert out["bins"]["[1.0, 2.0)"]["found"] == 0
    assert out["negatives"]["fp_per_image"] == 0.0
    out = score_set(records, dets, threshold=0.4)
    assert out["bins"]["[1.0, 2.0)"]["found"] == 1
    assert out["negatives"]["fp_per_image"] == 1.0
    assert out["negatives"]["images_with_fp"] == 1


def test_truncated_and_low_pixel_views_are_their_own_rows():
    records = [_pos("ok", 1.5), _pos("cut", 1.5, truncated=True, px=300),
               _pos("small", 1.5, px=39), _pos("cut_small", 1.5, truncated=True, px=10)]
    dets = {k: [_box(100, 100, 140, 120)] for k in ("ok", "cut", "small", "cut_small")}
    out = score_set(records, dets, threshold=0.5)
    assert out["bins"]["[1.0, 2.0)"]["n"] == 1
    assert out["truncated"]["[1.0, 2.0)"]["n"] == 2
    assert out["low_px"]["[1.0, 2.0)"]["n"] == 1  # not truncated, under 40 px
    assert out["low_px"]["[1.0, 2.0)"]["found"] == 1


def test_occluded_views_are_flagged_within_the_counted_ones():
    records = [_pos("clear", 1.5, occluded=0.1), _pos("hidden", 1.5, occluded=0.6)]
    dets = {"clear": [_box(100, 100, 140, 120)], "hidden": []}
    out = score_set(records, dets, threshold=0.5)
    assert out["bins"]["[1.0, 2.0)"]["n"] == 2
    assert out["occluded"]["[1.0, 2.0)"]["n"] == 1
    assert out["occluded"]["[1.0, 2.0)"]["found"] == 0


def test_distractor_match_is_reported_separately():
    d = (300, 300, 340, 320)
    records = [_pos("a", 2.5, distractors=[d]), _pos("b", 2.5, distractors=[d])]
    dets = {"a": [_box(*d)], "b": [_box(100, 100, 140, 120), _box(*d)]}
    out = score_set(records, dets, threshold=0.5)
    row = out["bins"]["[2.0, 3.0)"]
    assert row["found"] == 1  # only b found the target
    assert row["distractor_only"] == 1  # a found a look-alike instead
    assert row["pair_found"] == 2


def test_one_box_on_target_does_not_also_count_for_a_distractor():
    records = [_pos("a", 2.5, box=(100, 100, 140, 120), distractors=[(100, 100, 140, 121)])]
    dets = {"a": [_box(100, 100, 140, 120)]}
    row = score_set(records, dets, threshold=0.5)["bins"]["[2.0, 3.0)"]
    assert row["found"] == 1 and row["distractor_only"] == 0


def test_score_set_rejects_mixed_split_or_missing_detections():
    with pytest.raises(KeyError, match="no detections"):
        score_set([_pos("a", 1.5)], {}, threshold=0.5)


# threshold ----------------------------------------------------------------------------------

def test_choose_threshold_uses_val_negatives_only():
    negs = [_neg(f"v{i}", split="val") for i in range(10)]
    test_negs = [_neg(f"t{i}", split="test") for i in range(10)]
    dets = {f"v{i}": [] for i in range(10)}
    dets["v0"] = [_box(0, 0, 5, 5, score=0.8)]  # one FP of 10 images: allowed at 0.10
    dets["v1"] = [_box(0, 0, 5, 5, score=0.6)]
    for i in range(10):  # test negatives full of high scores must not matter
        dets[f"t{i}"] = [_box(0, 0, 5, 5, score=0.99)]
    t = choose_threshold(negs + test_negs, dets)
    assert t == math.nextafter(0.6, math.inf)
    out = score_set(negs, dets, t)
    assert out["negatives"]["fp_per_image"] <= MAX_FP_PER_IMAGE


def test_choose_threshold_floor_when_few_fps():
    negs = [_neg(f"v{i}", split="val") for i in range(10)]
    dets = {f"v{i}": [] for i in range(10)}
    assert choose_threshold(negs, dets, floor=0.05) == 0.05


def test_choose_threshold_needs_val_negatives():
    with pytest.raises(ValueError, match="val"):
        choose_threshold([_neg("t", split="test")], {"t": []})


def test_choose_threshold_ties_stay_under_the_limit():
    negs = [_neg(f"v{i}", split="val") for i in range(10)]
    dets = {f"v{i}": [_box(0, 0, 5, 5, score=0.7)] for i in range(10)}
    t = choose_threshold(negs, dets)
    assert t > 0.7
    assert score_set(negs, dets, t)["negatives"]["fp_per_image"] == 0.0


# breakdown and verdict ----------------------------------------------------------------------

def test_breakdown_groups_counted_positives_by_key():
    records = [_pos("a", 1.5, lens="tinted"), _pos("b", 1.5, lens="clear"),
               _pos("c", 1.5, lens="clear"), _pos("d", 1.5, lens="clear", truncated=True)]
    dets = {"a": [_box(100, 100, 140, 120)], "b": [_box(100, 100, 140, 120)], "c": [],
            "d": [_box(100, 100, 140, 120)]}
    out = breakdown(records, dets, 0.5, "lens")
    assert out["tinted"]["[1.0, 2.0)"]["recall"] == 1.0
    assert out["clear"]["[1.0, 2.0)"]["n"] == 2  # truncated d left out
    assert out["clear"]["all"]["found"] == 1


def _row(r12, r23, fp):
    return {"bins": {"[1.0, 2.0)": {"recall": r12}, "[2.0, 3.0)": {"recall": r23}},
            "negatives": {"fp_per_image": fp}}


def test_verdict_thresholds():
    assert verdict(_row(0.80, 0.50, 0.10)) == "GO"
    assert verdict(_row(0.79, 0.90, 0.0)) == "NO-GO"
    assert verdict(_row(0.95, 0.49, 0.0)) == "NO-GO"
    assert verdict(_row(0.95, 0.90, 0.11)) == "NO-GO"
    assert verdict(_row(None, 0.90, 0.0)) == "NO-GO"


# ground truth helpers -----------------------------------------------------------------------

def test_mask_box_is_half_open_and_none_when_empty():
    import numpy as np

    from homeseek.detection_eval import mask_box

    m = np.zeros((480, 640), dtype=bool)
    assert mask_box(m) is None
    m[10:20, 30:35] = True
    assert mask_box(m) == [30, 10, 35, 20]


def test_occluded_fraction():
    from homeseek.detection_eval import occluded_fraction

    assert occluded_fraction(50, 200) == pytest.approx(0.75)
    assert occluded_fraction(200, 200) == 0.0
    assert occluded_fraction(210, 200) == 0.0  # anti-aliasing never makes it negative
    assert occluded_fraction(0, 0) == 1.0


def test_negatives_needed_is_one_per_two_positives():
    from homeseek.detection_eval import negatives_needed

    assert negatives_needed(10) == 5
    assert negatives_needed(11) == 6
    assert negatives_needed(0) == 0


def test_detector_modules_import_without_torch():
    import homeseek.perception.detectors as d
    import homeseek.tools.eval_detection
    import homeseek.tools.render_detection_set  # noqa: F401

    assert d.PROMPTS == ["glasses", "eyeglasses", "sunglasses"]
    assert set(d.DETECTORS) == {"owlv2", "grounding_dino"}
