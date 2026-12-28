# Glasses detection at distance (plan 2, Task 6)

Can an open-vocabulary detector find one pair of glasses from the robot's mast camera (1.25 m,
79 degrees wide, 20 degrees down, 640x480)? All numbers below are from `metrics.json`; the full
per-bin table, with the truncated, low-pixel and occluded rows, is `recall_by_distance.csv`.
`examples.png`: per distance bin two hits and two misses of OWLv2 on the test homes (crop around
the target at full resolution; green the target's box, red detections over the threshold).

## Setup

- Views: `python -m homeseek.tools.render_detection_set` (laptop, env `hab`, habitat-sim
  0.3.3, seed 6) over the 200 pilot episodes: per episode and distance bin one view from a
  navigable point, facing the target with up to 15 degrees of yaw offset; distractors placed as
  in the episode; negatives (no glasses) at one per two positives. 916 positives, 460 negatives,
  rendered in 489 s. Images and records stay in `/mnt/work/data/detection/` (not committed).
- Detectors: OWLv2 `google/owlv2-base-patch16-ensemble` (score floor 0.02) and Grounding DINO
  `IDEA-Research/grounding-dino-tiny` (floor 0.05), prompts "glasses", "eyeglasses",
  "sunglasses", class-agnostic NMS at IoU 0.5, at most 50 boxes per image
  (`homeseek/perception/detectors.py`).
- Ran on a Kaggle T4 (`kaggle/detection_run.py`; python 3.13.16, torch 2.11.0+cu130,
  torchvision 0.26.0, transformers 5.27.1, pillow 13.0.0, numpy 2.1.3): 0.394 s per image for
  OWLv2 and 0.467 s for Grounding DINO, 541.6 s and 643.0 s for the 1376 views. The laptop CPU
  (Ryzen 5 3500U, 4 threads; env `perc`: python 3.11.18, torch 2.15.0, torchvision 0.29.2,
  transformers 5.27.1) needed 14.0 and 16.1 s per image on a 20-view sample, about 11.5 hours
  for the set, so the plan's Kaggle fallback was used. On the sample both machines give the
  same boxes over the threshold (scores within 0.01).
- Scoring (`homeseek/detection_eval.py`): hit = IoU at least 0.25 with the target's box, any
  prompt. Counted views: at least 40 visible pixels and not touching the image border.
  Threshold: lowest score with at most 0.10 false positives per negative image on the val
  homes. Reported on the test homes, train as a second row.

## Result on the test homes (2 homes, 190 positives, 95 negatives)

| Detector | Threshold | 0.5-1 m | 1-2 m | 2-3 m | 3-4.5 m | 4.5-6 m | FP / negative image |
|---|---|---|---|---|---|---|---|
| OWLv2 | 0.0472 | 38/40 (0.95) | 32/39 (0.82) | 26/37 (0.70) | 21/30 (0.70) | 1/2 | 0.063 |
| Grounding DINO | 0.4622 | 12/40 (0.30) | 4/39 (0.10) | 2/37 (0.05) | 0/30 | 0/2 | 0.074 |

Wilson 95 % intervals for OWLv2: 1-2 m 0.67 to 0.91, 2-3 m 0.54 to 0.83. Train homes (6, 547
positives), OWLv2: 103/113, 87/116 (0.75), 76/113 (0.67), 40/76, 2/3 at 0.109 FP per negative
image.

Verdict by the plan's rule (recall at least 0.80 at 1-2 m and 0.50 at 2-3 m on the test homes,
at most 0.10 FP per negative image): **GO** with OWLv2, by one view at 1-2 m; the train row
would miss it (0.75). Median target box width on the test homes: 40 px at 1-2 m, 25 px at
2-3 m, 19 px at 3-4.5 m. The catalogue's attributes are still unchecked by the author.

## Rerun

```
# laptop, env hab
python -m homeseek.tools.render_detection_set --hssd /mnt/work/data/hssd \
    --glasses /mnt/work/data/glasses --out /mnt/work/data/detection
# GPU (Kaggle T4: kaggle/detection_run.py with COMMIT set, the set as a private dataset),
# or slowly on a CPU, env perc:
python -m homeseek.tools.eval_detection run --detector owlv2 --data /mnt/work/data/detection
python -m homeseek.tools.eval_detection run --detector grounding_dino --data /mnt/work/data/detection
# optional CPU timing sample: add --limit 20 --tag cpu
python -m homeseek.tools.eval_detection score --data /mnt/work/data/detection \
    --out results/02_glasses/detection
```

Detections of this run: commit d175d79 of the code on the T4, Kaggle notebook version 2.
