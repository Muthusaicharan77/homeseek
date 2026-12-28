# homeseek, plan 2 of N: glasses in HSSD homes, episodes, and can a detector see them — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Place pairs of glasses realistically in HSSD homes, generate a pilot set of search episodes (target pair, look-alikes, the move after first sight), and measure whether open-vocabulary detectors find glasses at the distances the robot will see them from.

**Architecture:** Pure-Python parts (HSSD index and splits, PLY and GLB readers, support-surface sampling, the glasses catalogue, the episode generator's rules) live in the `homeseek` package with numpy only and are tested in CI. Habitat-specific parts live in `homeseek/sim/` with lazy `habitat_sim` imports and `sim`-marked tests that run on the development laptop. Detector code lives in `homeseek/perception/` and runs in its own conda environment. Episodes are written in the project world frame (REP-103, z up) with the plan 1 `Episode` records.

**Tech Stack:** Python 3.9 core (numpy), habitat-sim 0.3.3 (laptop env `hab`), Hugging Face Hub (HSSD, models), `objaverse` (extra glasses models), PyTorch CPU + `transformers` (env `perc`, Python 3.11) for OWLv2 and Grounding DINO.

**Spec:** `docs/spec.md` (sections "Robot and camera", "Instances: glasses, descriptions and distractors", "Evaluation"). The approved original lives outside this repo; the executor gets its path in the dispatch.

**Where things run:** the development laptop over `ssh -o BatchMode=yes muthu@100.94.194.109` (repo `/mnt/work/homeseek`, `git pull` first; envs via `MAMBA_ROOT_PREFIX=/mnt/work/mamba /mnt/work/bin/micromamba run -n hab|perc`; data under `/mnt/work/data`, logs `/mnt/work/logs`; no sudo; 5.8 GB RAM, so one heavy process at a time). Code is written and committed on the Pi checkout, pushed, then pulled on the laptop. No Kaggle in this plan.

**Plans after this one** (roadmap revised 2026-12-28):
3. ROS 2 stack on the laptop: Habitat bridge (lockstep, `/clock`), RGB-D SLAM, semantic-mapper node (the plan 1 memory behind a ROS service), search node, Nav2, safety stop, RViz view.
4. PPO local policy and the point-goal planner benchmark (experiment 1) on Kaggle; decides the velocity-control action space so PPO, NavDP and Nav2 share `Command(v, w)`.
5. Perception in the loop: detector chosen from this plan's test, segmentation, image embeddings, calibrated match / verify thresholds.
6. NavDP / X-NavDP as local planners (adapters in `homeseek/third_party/navdp_derived/` where NavDP code is reused).
7. People (Habitat 3.0 humanoids or the fallback).
8. Full evaluation, report, README, demo GIF, v1.0.
9. Stage B (gated).

## Global Constraints

- Repo `~/projects/homeseek`, public, branch `main`. Push after each finished task. Never force-push. Commit messages carry no Co-Authored-By or any AI attribution.
- No private or personal context in committed files; the author is "the author".
- `homeseek/` core modules (everything outside `homeseek/sim/`, `homeseek/perception/`, `homeseek/feasibility/`, `homeseek/third_party/`) import only the standard library and numpy, and run on Python 3.9 (`from __future__ import annotations`; no `match`; no runtime `X | Y`).
- Habitat, Hugging Face, objaverse and torch imports are lazy (inside functions), so `import homeseek.<anything>` works in CI without them.
- Never commit HSSD files, Objaverse meshes, renders larger than results "small" files, or model weights. HSSD: CC BY-NC 4.0. Extra glasses models: **CC BY 4.0 or CC0 only**, licence and author recorded per model in the catalogue and credited in `docs/credits.md`. Detector licences: OWLv2 and Grounding DINO Apache 2.0.
- World frame: REP-103 (x forward, y left, z up, metres; yaw about +z). Convert Habitat values only through `homeseek.geometry.habitat_to_world`, `world_to_habitat`, `habitat_quat_to_yaw`, `yaw_to_habitat_quat`.
- Robot and camera (spec): camera 1.25 m above the floor, HFOV 79°, pitch −20° (down), 640x480 RGB-D for perception; success radius 1.0 m horizontal with the target in view.
- Placement heights: support surfaces with world z in [0.30, 1.20] m. Allowed HSSD furniture `main_category` values: `table`, `chest_of_drawers`, `couch`, `bed`, `counter`, `stand`, `sink`, `cabinet`, `bench`. Never inside closed furniture (support-surface meshes are top surfaces only; anything with a surface above it within 0.25 m is rejected).
- Every number in docs comes from a file in `results/`. Keep `docs/decisions.md` and `docs/problems.md` current in the same commit as the change.
- Sim tests carry `@pytest.mark.sim` and skip when `habitat_sim` is missing; CI runs the rest.

## Review Focus

1. A pair of glasses sampled near a table edge or on a cluttered surface: it must sit fully on the support surface (its whole footprint over support triangles) and not intersect other objects, not float or hang off the edge.
2. A placement visible only through a gap from an unreachable spot, or from a different navmesh island than the start: visibility counts only from navigable approach points within 1.0 m on the start's island.
3. The move after first sight landing on the same furniture or right next to the old place: the new place must be on a different furniture instance and ≥ 3.0 m geodesic from the old one.
4. Frame mix-ups between Habitat (y up) and the episode files (z up): an episode written, read back and placed in Habitat puts the object exactly where the generator put it.
5. Detection ground truth for glasses cut off at the image edge or hidden behind furniture: a view counts as a positive only if the target's visible semantic pixels reach the minimum; partly visible views are flagged and reported separately, never silently mixed in.

---

### Task 1: HSSD index, home splits and downloads

**Files:**
- Create: `homeseek/hssd.py`
- Modify: `homeseek/feasibility/habitat_probe.py` (import `scene_files` from `homeseek.hssd` instead of defining it)
- Create: `data/hssd/pilot_scenes.json`
- Test: `tests/test_hssd.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `HSSD_REPO = "hssd/hssd-hab"`, `HSSD_REVISION = "4369cb9876214c7fbebcf552eb532380e4d287e4"` (same as the feasibility probe).
  - `scene_split(scene_id: str) -> str`: `"test"` if `int(sha1(scene_id).hexdigest(), 16) % 10 in (0, 1)`, `"val"` if `== 2`, else `"train"`.
  - `scene_files(all_files: list[str], scene: dict, scene_id: str) -> list[str]` (moved unchanged).
  - `ObjectIndex.from_csv(path) -> ObjectIndex`; `.category(model_id: str) -> str | None` (`main_category`); `.name(model_id) -> str | None`; `.ids_with_category(cat: str) -> list[str]`.
  - `download_scenes(scene_ids: list[str], out: Path) -> dict` and `download_objects(model_ids: list[str], out: Path) -> dict` (lazy `huggingface_hub`; optional token via `homeseek.feasibility.hf_token()`; return file counts and MB excluding `.cache`).
  - `pick_pilot(all_scene_ids: list[str], n_train=6, n_val=2, n_test=2) -> list[str]`: within each split, sort by sha1 hex and take the first n.

- [ ] **Step 1: Write the failing tests** in `tests/test_hssd.py`: `scene_split` is deterministic and gives all three splits over 200 synthetic ids with test share between 0.12 and 0.28; `pick_pilot` returns 6/2/2 and is order-independent of its input; `ObjectIndex` parses a 3-row CSV fixture (header copied from HSSD's `semantics/objects.csv`) and returns categories; the moved `scene_files` keeps its existing tests passing (move them from `tests/test_feasibility.py`).
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_hssd.py -v`, expect failures (module missing).
- [ ] **Step 3: Implement** `homeseek/hssd.py`; make the feasibility probe import `scene_files` from it.
- [ ] **Step 4: Run** the full suite and ruff; expect all pass.
- [ ] **Step 5: On the laptop**, list the scene ids from the HSSD repo at the pinned revision (files `scenes/*.scene_instance.json`), run `pick_pilot`, write `data/hssd/pilot_scenes.json` (`{"revision": ..., "train": [...], "val": [...], "test": [...]}`), download those 10 scenes to `/mnt/work/data/hssd` plus `semantics/objects.csv`. Record count and MB in `docs/decisions.md`.
- [ ] **Step 6: Commit** `feat: HSSD index, home splits and pilot downloads` and push.

### Task 2: Support surfaces from HSSD and placement sampling

**Files:**
- Create: `homeseek/ply.py`, `homeseek/placement.py`
- Test: `tests/test_ply.py`, `tests/test_placement.py`

**Interfaces:**
- Consumes: `homeseek.geometry.habitat_to_world`, `yaw_to_habitat_quat` (for tests), `homeseek.hssd.ObjectIndex`.
- Produces:
  - `read_ply(path_or_bytes) -> tuple[np.ndarray, np.ndarray]`: vertices (N, 3) float64, faces (M, 3) int64; binary little-endian and ASCII; vertex properties beyond x, y, z ignored; non-triangle faces fan-triangulated.
  - `@dataclass Surface: furniture_instance: int; category: str; triangles: np.ndarray  # (K, 3, 3) world frame, z up`; `area() -> float`; `height() -> float` (area-weighted mean z).
  - `instance_transform(instance: dict) -> np.ndarray`: 4x4 Habitat-frame transform from a scene instance's `translation`, `rotation` (w, x, y, z) and `non_uniform_scale`.
  - `scene_surfaces(scene_json: dict, objects_dir: Path, index: ObjectIndex, categories: set[str], z_range=(0.30, 1.20)) -> list[Surface]`: reads each instance's `*.filteredSupportSurface.ply`, transforms to Habitat world then `habitat_to_world`, keeps upward-facing triangles (normal z > 0.9) inside `z_range`, one `Surface` per furniture instance and category in `categories`.
  - `sample_placement(surfaces, footprint_xy: tuple[float, float], rng, obstacles: list[np.ndarray] = (), clearance=0.03, max_tries=200) -> tuple[int, np.ndarray, float] | None`: returns (surface index, position (3,) world, yaw). The footprint rectangle (glasses width × depth), rotated by yaw, must have all 4 corners and its centre over the same surface's triangles (point-in-triangle in xy, z within 0.02 m of the sample), and its box must not intersect any obstacle AABB (`(2, 3)` min/max world) grown by `clearance`. Area-weighted triangle choice, uniform point in triangle.
  - `blocked_above(position, surfaces_all, margin=0.25) -> bool`: true if any upward surface of any furniture lies above the position within `margin` in z and contains its xy (rejects shelves inside cabinets).

- [ ] **Step 1: Write the failing tests**: `read_ply` on a hand-built binary PLY (2 triangles, with r, g, b properties like HSSD's) and an ASCII PLY with one quad; `instance_transform` against a 90° yaw example; `sample_placement` on a 1 m × 0.5 m table at z 0.75: every sample's footprint lies inside, a 0.14 m footprint near the edge is never accepted overhanging, an obstacle AABB covering half the table is never intersected, an empty surface list returns None; `blocked_above` true for a shelf 0.2 m above, false for 0.4 m; z-range filter drops a 1.5 m shelf.
- [ ] **Step 2: Run** them, expect failures.
- [ ] **Step 3: Implement** both modules.
- [ ] **Step 4: Run** suite + ruff, expect pass.
- [ ] **Step 5: On the laptop**, run `scene_surfaces` over the 10 pilot homes and write `results/02_glasses/surfaces.json`: per home, the count and total area per category. If any pilot home has fewer than 3 usable surfaces, log it in `docs/problems.md` (it is kept; the generator skips it if it cannot place).
- [ ] **Step 6: Commit** `feat: HSSD support surfaces and glasses placement sampling` and push.

### Task 3: Glasses catalogue: models, licences, attributes, descriptions

**Files:**
- Create: `homeseek/glb.py`, `homeseek/catalog.py`, `homeseek/tools/import_glasses.py`, `data/glasses/catalog.json`, `docs/credits.md`
- Test: `tests/test_glb.py`, `tests/test_catalog.py`

**Interfaces:**
- Consumes: `homeseek.hssd.download_objects`, `ObjectIndex`.
- Produces:
  - `read_glb(path) -> tuple[dict, bytes]`, `write_glb(path, gltf: dict, bin_chunk: bytes)`; `glb_bounds(gltf, bin_chunk) -> np.ndarray (2, 3)` from POSITION accessor min/max through node transforms; `tint(gltf, rgba: tuple[float, float, float, float]) -> dict` (sets every material's `pbrMetallicRoughness.baseColorFactor`; returns a new dict).
  - `ATTRIBUTES = {"frame_colour": ("black", "brown", "tortoiseshell", "gold", "silver", "red", "blue", "clear", "white"), "shape": ("rectangular", "round", "oval", "cat-eye", "aviator", "square"), "frame": ("full-rim", "half-rim", "rimless"), "lens": ("clear", "tinted")}`.
  - `@dataclass GlassesModel: model_id: str; source: str  # "hssd" | "objaverse" | "tint:<base id>"; licence: str; author: str; url: str; width_m: float; attributes: dict[str, str]; checked: bool`.
  - `description(m: GlassesModel) -> str`: deterministic template, e.g. "the black rectangular full-rim glasses"; tinted lenses read "sunglasses".
  - `load_catalog(path) -> list[GlassesModel]`, `save_catalog(path, models)`: strict like the episode loader (unknown/missing fields, attribute values outside `ATTRIBUTES`, licence outside `{"CC-BY-NC-4.0 (HSSD)", "CC-BY-4.0", "CC0-1.0"}` raise with the field and model id).
  - `distractors_for(target: GlassesModel, pool: list[GlassesModel], k: int, rng) -> list[GlassesModel]`: only models whose `description()` differs from the target's (at least one attribute differs); prefers models differing in exactly one attribute (hard look-alikes), then others.

- [ ] **Step 1: Write the failing tests**: GLB round trip on a minimal hand-built GLB (one triangle) keeps JSON and BIN; `glb_bounds` matches its vertices; `tint` changes only `baseColorFactor`; `description` for 4 attribute sets; catalogue loader rejects a CC-BY-NC Objaverse licence, an unknown attribute value and a missing field, naming model id and field; `distractors_for` never returns a model with the target's description and returns one-attribute-different models first.
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement**. **Step 4: Run** suite + ruff.
- [ ] **Step 5: Import on the laptop** with `homeseek/tools/import_glasses.py` (env `hab`, `pip install objaverse==<current>` recorded in decisions.md):
  - the 3 HSSD eyeglasses models (`74719799dd6db4311fb6cb0a62f9e2892006e2b7`, `d2c0aeb28407ba01f6934b50e7078b6a7103f49a`, `e903b2fc42ecaa04ba1facfed58e4e7ae4795c51`) via `download_objects`;
  - Objaverse LVIS categories whose name matches `glass|spectacle|sunglass` (log which categories exist), keeping only objects whose annotation licence is CC BY 4.0 or CC0; at most 30 candidates downloaded to `/mnt/work/data/glasses/objaverse/`;
  - each model gets a Habitat `*.object_config.json` next to it with a uniform `scale` that makes its width (largest horizontal extent of `glb_bounds`) 0.14 m and `up`/`front` set so the temples point backward and the glasses stand on their temples (check visually in Task 4's sheet and fix there).
- [ ] **Step 6: Reach a catalogue of ≥ 12 distinct descriptions**, at least 3 of them sunglasses, by adding `tint:` variants of imported models where needed (`tint` writes a new GLB under `/mnt/work/data/glasses/tinted/`). Attributes are first filled from model names; Task 4 corrects them from renders. Record in `docs/decisions.md`: with a catalogue of tens of models, descriptions come from per-model attributes read off renders and checked by the author in full, not from a vision-language model (the spec's VLM step was for thousands of models). Write `data/glasses/catalog.json` (metadata only) and `docs/credits.md` (HSSD citation and licence; per-model author, URL, licence for Objaverse models).
- [ ] **Step 7: Commit** `feat: glasses catalogue with licences and descriptions` and push.

### Task 4: Habitat home wrapper, catalogue contact sheet and attribute check

**Files:**
- Create: `homeseek/sim/__init__.py`, `homeseek/sim/home.py`, `homeseek/tools/contact_sheet.py`
- Modify: `data/glasses/catalog.json` (attributes corrected from renders)
- Test: `tests/test_sim_home.py` (`sim` marker)

**Interfaces:**
- Consumes: `homeseek.feasibility.habitat_probe.NVIDIA_EGL` logic (move the gpu-device rule into `homeseek/sim/home.py` and have the probe import it), geometry frame functions, `catalog`.
- Produces:
  - `CameraSpec(height=1.25, hfov=79.0, pitch_deg=-20.0, width=640, height_px=480)`.
  - `class Home`: `Home(data_dir: Path, scene_id: str, camera: CameraSpec = CameraSpec(), seed: int = 0)`; `.add_glasses(model: GlassesModel, model_dir: Path, position_world, yaw) -> int` (returns object id; sets a unique semantic id); `.remove(obj_id)`; `.move(obj_id, position_world, yaw)`; `.render(pose: Pose2D) -> dict[str, np.ndarray]` with `"rgb"` (H, W, 3) uint8, `"depth"` (H, W) float32 metres, `"semantic"` (H, W) int32; `.navigable(xy) -> bool`; `.snap(xy) -> np.ndarray | None`; `.island(xy) -> int`; `.geodesic(a_xy, b_xy) -> float` (inf if unreachable); `.random_navigable(rng) -> np.ndarray`; `.obstacle_boxes() -> list[np.ndarray]` (world AABBs of scene objects); `.close()`.
  - Navmesh: agent radius 0.25 m, height 1.4 m, static objects included, recomputed after adding glasses is NOT needed (glasses are below the agent's step height; document it).

- [ ] **Step 1: Write the `sim` tests**: load the smallest pilot home; add an HSSD glasses model on a table surface from Task 2 at a sampled placement; a render from a navigable point 1 m away facing it contains ≥ 30 semantic pixels of its id; `move` changes where they appear; world → habitat → world round trip of the placed position is exact to 1e-5 m (Review Focus 4); `geodesic` is finite between two `random_navigable` points on one island; depth is float32 metres with no NaN.
- [ ] **Step 2: Run on the laptop**, expect failures. **Step 3: Implement**. **Step 4: Run** sim tests on the laptop and the suite on the Pi; both pass.
- [ ] **Step 5: Contact sheet**: `homeseek/tools/contact_sheet.py` renders every catalogue model standing on a pilot-home table from two views (0.8 m front-left, 1.5 m right) and tiles them with the model id and current `description()` under each into `results/02_glasses/catalog_sheet.png` (≤ 1.5 MB). Look at it: fix orientation in the object configs and correct `attributes` so the description matches what is visible. Set `checked: false` everywhere — the author's check sets them true.
- [ ] **Step 6: Commit** `feat: Habitat home wrapper and glasses contact sheet` and push. Report to the controller: the sheet path, and that the author should check every description against it (the spec's sample check; with ≤ 40 models that is all of them).

### Task 5: Visible placements and the episode generator

**Files:**
- Create: `homeseek/sim/visibility.py`, `homeseek/episode_rules.py`, `homeseek/tools/make_episodes.py`
- Create (output): `data/episodes/pilot.jsonl`, `results/02_glasses/episodes_summary.json`, `results/02_glasses/episode_example.png`
- Test: `tests/test_episode_rules.py`, `tests/test_sim_visibility.py` (`sim`)

**Interfaces:**
- Consumes: `Home`, `scene_surfaces`, `sample_placement`, `blocked_above`, `catalog`, `distractors_for`, `description`, `Episode` / `ObjectPlacement` / `MoveEvent` / `save_episodes`, `scene_split`.
- Produces:
  - `approach_points(home, position, radius=1.0, n=16) -> list[np.ndarray]`: navigable floor points within `radius` (horizontal) of the object, on a ring every 22.5° at 0.6, 0.8 and 1.0 m, snapped and kept only if the snap moved < 0.1 m.
  - `visible_from(home, obj_id, position, start_island, min_px=40) -> tuple[np.ndarray, float] | None`: the approach point on `start_island` whose render, yawed to face the object, shows the most semantic pixels of `obj_id`, if ≥ `min_px`; returns (point, yaw) or None.
  - Pure rules in `homeseek/episode_rules.py` (unit-tested without Habitat): `valid_move(old_surface: int, new_surface: int, geodesic_m: float, min_m=3.0) -> bool`; `start_ok(geodesic_to_approach_m: float, lo=3.0, hi=25.0) -> bool`; `distractor_count(rng) -> int` (1–3 uniform); `moved_group(index: int) -> bool` (every second episode, so half the set has a move).
  - `make_episodes(home, scene_id, catalog, n, seed) -> list[Episode]`: per episode, with a per-episode `random.Random(seed * 1000 + i)`: start on the largest navmesh island; target model uniform from the catalogue; `distractor_count` look-alikes from `distractors_for`; every pair placed with `sample_placement` (obstacles = scene boxes + already placed pairs), not `blocked_above`, and `visible_from` the start's island (Review Focus 1, 2); the query is `description(target)`; for the moved group a `MoveEvent("after_first_seen", ...)` to a placement satisfying `valid_move` (Review Focus 3) and also visible; `humans=[]`; positions and yaws written in the world frame. An episode that fails 20 placement attempts is skipped and counted.
- [ ] **Step 1: Write the failing tests**: the pure rules; a generated episode (sim test, one pilot home, 5 episodes) passes `load_episodes` after `save_episodes`, every object is on a support surface z in [0.30, 1.20], the target and distractors have different descriptions, moved episodes satisfy `valid_move`, and re-placing every object from the loaded file in a fresh `Home` gives ≥ `min_px` visible pixels from a returned approach point.
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement**. **Step 4: Run** the suite (Pi) and sim tests (laptop).
- [ ] **Step 5: Generate** `data/episodes/pilot.jsonl`: 20 episodes per pilot home (200 target), seed 2, split from `scene_split`. Write `results/02_glasses/episodes_summary.json` (per split: episodes, moved share, distractor histogram, furniture-category histogram of targets, skipped count) and `results/02_glasses/episode_example.png` (a top-down navmesh map of one moved episode with start, target, distractors and the move marked, plus the target view from its approach point).
- [ ] **Step 6: Commit** `feat: visible glasses placements and pilot episodes` and push.

### Task 6: Can a detector see glasses? Distance test

**Files:**
- Create: `homeseek/perception/__init__.py`, `homeseek/perception/detectors.py`, `homeseek/tools/render_detection_set.py`, `homeseek/tools/eval_detection.py`, `homeseek/detection_eval.py` (pure scoring)
- Create (output): `results/02_glasses/detection/{metrics.json, recall_by_distance.csv, RUN.md, examples.png}`
- Test: `tests/test_detection_eval.py`

**Interfaces:**
- Consumes: `Home`, pilot episodes, `catalog`, `homeseek.metrics.wilson`, `scene_split`.
- Produces:
  - Render set (env `hab`): for each pilot episode's target placement, views from navigable points at horizontal distances in bins `[0.5, 1.0)`, `[1.0, 2.0)`, `[2.0, 3.0)`, `[3.0, 4.5)`, `[4.5, 6.0)` m, camera yawed to face the target with a random ±15° offset, distractors placed as in the episode; ground truth from the semantic image: target box (min/max of its pixels), visible pixel count, `truncated` (box touches the image border), `occluded_frac` (1 − visible px / px when rendered alone). Plus negative views (no glasses placed; same homes, random navigable poses) at 1 negative per 2 positives. Saved under `/mnt/work/data/detection/` as PNG + one JSONL of records; never committed.
  - `homeseek/perception/detectors.py` (env `perc`): `Detector` protocol `detect(rgb: np.ndarray, prompts: list[str]) -> list[Box]` with `Box(x0, y0, x1, y1, score, label)`; implementations `Owlv2Detector("google/owlv2-base-patch16-ensemble")` and `GroundingDinoDetector("IDEA-Research/grounding-dino-tiny")` via `transformers` (versions pinned and recorded). Prompts: `["glasses", "eyeglasses", "sunglasses"]`.
  - `homeseek/detection_eval.py` (pure): `match(gt_box, boxes, iou_min=0.25) -> Box | None` (best IoU, any glasses prompt); `score_set(records, detections, threshold) -> dict` giving per distance bin recall with Wilson 95 % interval for positives with `visible_px >= 40` and not `truncated` (truncated and low-pixel views reported as their own rows, Review Focus 5), false positives per negative image, and distractor confusion (a detection matched to a distractor box counts as "found a pair", reported separately — telling pairs apart is the verify step's job, plan 5).
  - Threshold chosen per detector on **val** homes as the lowest score threshold with ≤ 0.10 false positives per negative image; all reported numbers on **test** homes (and train homes as a second row).
- [ ] **Step 1: Write the failing tests** for `match` and `score_set` on synthetic records (IoU edge cases, truncated rows separate, Wilson intervals present, threshold choice on val only).
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement** scoring, the render tool and the detectors. Create env `perc` on the laptop: `micromamba create -n perc -c conda-forge python=3.11 pytorch-cpu torchvision transformers pillow numpy` (record exact versions in decisions.md).
- [ ] **Step 4: Run** the suite + ruff. Render the set (target ≥ 600 positive views over all bins, ≥ 300 negatives). Run both detectors on CPU, one at a time (5.8 GB RAM; log seconds per image). If a detector cannot run within 4 h for the set on the laptop, run it on a Kaggle T4 notebook `homeseek-02-detection` instead (≤ 1 GPU-hour) and say so in RUN.md.
- [ ] **Step 5: Write results**: `metrics.json` (per detector: threshold, recall and interval per bin on test and train homes, FP per negative image, truncated/occluded rows, seconds per image), `recall_by_distance.csv`, `RUN.md` (setup, versions, table, how to rerun), `examples.png` (≤ 1.5 MB: hits and misses per bin).
- [ ] **Step 6: Go/no-go** in `docs/decisions.md`: **GO** if the best detector reaches recall ≥ 0.80 in `[1.0, 2.0)` and ≥ 0.50 in `[2.0, 3.0)` on test homes at ≤ 0.10 FP per negative image. Otherwise **report to the controller as NO-GO** with the numbers; the author chooses among: search closer (exploration at ≤ 2 m from surfaces), higher resolution or a crop-and-zoom pass, a stronger detector on Kaggle, or a different camera pitch. Nothing downstream is built on a NO-GO.
- [ ] **Step 7: Commit** `feat: glasses detection-at-distance test` and push.

## Done for plan 2

- 10 pilot homes downloaded on the laptop; `results/02_glasses/surfaces.json` written.
- `data/glasses/catalog.json` with ≥ 12 descriptions (≥ 3 sunglasses), licences and credits; the contact sheet is waiting for the author's check.
- `data/episodes/pilot.jsonl` with ~200 episodes (half moved), and its summary.
- Detection go/no-go recorded with `results/02_glasses/detection/`.
- CI green; sim tests pass on the laptop.
