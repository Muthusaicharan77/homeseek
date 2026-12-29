# Decisions

## 2026-12-26

- Navigation, simulation only, no hardware.
- Language-guided object search with memory correction.
- Simulator: Habitat-sim with HSSD scenes; ROS 2 as the robot software.
- Local planners: own PPO policy, NavDP / X-NavDP zero-shot and Nav2 as the core (A); own RL
  post-training of NavDP as a second stage (B).
- Access to NavDP and SAM 3 requested.
- No deadline; quality first.

## 2026-12-27

- People walking through the homes are included.
- Search targets one particular described object, with look-alike distractors.

## Design calls (2026-12-26 to 2026-12-27)

- Generated appearance descriptions are checked by the author on a sample.
- People are Habitat 3.0 humanoids, with a fallback to moving bodies if their licence does not
  permit this use.
- Repository name: `homeseek`.
- Planner benchmark and PPO run directly in habitat-lab; full search, correction and demo run
  through the ROS 2 stack.
- If the original NavDP checkpoint cannot be obtained, the NavDP zero-shot arm is dropped and
  stage B starts from the X-NavDP weights.
- Order of work: the feasibility notebook first (a few GPU-hours), then Pi-side work (ROS 2
  packages, mapper and search logic on recorded data, CI), heavy training after that.
- CI pins pytest 8.4.2 on Python below 3.10, because pytest 9.2.0 needs Python 3.10; 9.2.0
  elsewhere.

## 2026-12-27: CI

- CI runs on `ubuntu-24.04`, not `ubuntu-latest`, because `ubuntu-latest` (26.04) has no Python 3.9
  build.

## 2026-12-27: search state machine

- A candidate that is not there at the close-up is reported missing to memory, counts as a visit
  and is not chosen again until memory has an observation newer than the miss. Memory ranks by
  similarity, so without this the same entry would be picked again at once.
- A candidate that is there but looks wrong is a distractor: excluded for good, and not reported
  missing.
- An instance that reaches `max_candidate_visits` (3) misses is never chosen again, even after
  new observations.
- Revised 2026-12-28 (final review), see the entry of that date.

## 2026-12-27: feasibility run, install facts looked up before pinning

- Habitat-sim: newest release 0.3.3 (conda channel `aihabitat`, uploaded 2025-01-27). Its linux-64
  builds exist for Python 3.9 only, in four variants (headless or not, with or without Bullet).
  The run uses `habitat-sim=0.3.3=*headless_linux*` (EGL, no Bullet) with `-c conda-forge -c
  aihabitat`. PyPI's `habitat-sim` is a 2023 dev build and is not used. habitat-lab on PyPI is
  `0.3.320260507`; it is not needed for this run and is not installed yet.
- ROS 2: RoboStack `robostack-jazzy`, `ros-jazzy-rclpy` up to 7.1.13, linux-64 builds for Python
  3.11, 3.12 and 3.14 (the 3.14 builds, via `ros2-rclpy`, were missed in the first lookup and
  show in the run's solve log, `results/00_feasibility/same_env_solve_tail.log`). The ROS environment uses Python 3.12 with `ros-jazzy-rclpy`,
  `ros-jazzy-sensor-msgs` and `pyzmq`. No build shares a Python version with habitat-sim, so
  `same_env` is not expected to solve; the run tries it first (dry-run solve, log kept) and falls
  back to two environments joined by ZeroMQ.
- Environments are made with micromamba (mamba's single-binary form), since Kaggle has no conda.
- NavDP checkpoints: Hugging Face `InternRobotics/X-NavDP` (commit 7cee38a) holds
  `navdp_pretrain.ckpt` (543 MB, the NavDP pretrained checkpoint X-NavDP trains from) and
  `x-navdp_posttrain.ckpt` (873 MB), plus robot assets and metadata. So both models are probed and
  `ckpt_source` for `navdp` is that repo, not `form-pending`. The original NavDP release (by form)
  is still pending; whether it equals `navdp_pretrain.ckpt` is not known.
- Model code: NavDP repository commit bff5eb8 (2026-09-07), cloned inside the notebook only (NavDP
  code is CC BY-NC-SA; X-NavDP code under `baselines/x-navdp` is MIT). NavDP is
  `baselines/navdp/policy_network.py` (`NavDP_Policy`), X-NavDP is
  `baselines/x-navdp/eval/src/policy_network_embodiment.py` (`NavDP_Policy_Embodiment`). Both use
  224x224 inputs, 8 memory frames, 24 predicted steps, token size 384; the decoder depth is read
  from the checkpoint. Extra package: `diffusers==0.33.1` (the version both requirement files pin).
- HSSD: `hssd/hssd-hab` (CC BY-NC 4.0, gated by a licence acknowledgement), dataset commit
  4369cb9. A scene needs `hssd-hab.scene_dataset_config.json`, the semantic lexicon,
  `scenes/<id>.scene_instance.json`, `stages/<id>.glb` + `.stage_config.json` and, per object
  model, `objects/<first hex digit>/<hash>.glb`, `.collider.glb` and `.object_config.json`
  (some models live under `objects/openings/` or `objects/decomposed/`). Smallest of the 168
  scenes by download size: `107734119_175999932`, about 15 MB, 61 object instances of 38 models,
  no articulated objects. The run downloads only that scene. It is small, so its frame rates are
  an upper estimate for larger homes.

## 2026-12-27: a development laptop next to Kaggle

Kaggle sometimes queues a notebook for over two hours before it starts, which makes it a poor
place to debug. Day-to-day work (ROS 2 stack, Nav2, Habitat on one or two homes, the demo) moves to
an x86 Ubuntu laptop with everything on an external ext4 drive; PPO training, NavDP / X-NavDP and
large evaluations stay on the Kaggle T4. Setup: `docs/laptop_setup.md`. The go/no-go thresholds
still come from the T4 run, since that is where training happens. The probes read `HF_TOKEN` from
the environment when it is set, so the same code downloads HSSD on the laptop.

## 2026-12-28: feasibility go / no-go (results/00_feasibility/)

- Habitat-sim: **go**. On the T4, `rgbd_fps_256x256` = 498.3, against a threshold of 200. The
  laptop gets 182.4, below 200, but training runs on Kaggle, so the laptop figure only sets how
  fast local debugging and the demo run.
- Bridge: **go**. On the laptop, where the ROS 2 stack runs, `bridge_depth_hz` = 340.5
  (`two_env_zmq`, 200 of 200, p95 latency 3.07 ms), against a threshold of 10. The T4 gets 862.1.
- Stage B: **candidate**. On the T4, NavDP `train_step_mem_gb` = 2.195 at batch 8, against a
  threshold of 14. This is fp32, one AdamW step, with the depth encoder trainable.
- The bridge is `two_env_zmq`: habitat-sim (Python 3.9) and RoboStack Jazzy rclpy (3.11 / 3.12 /
  3.14) cannot share one environment (the dry-run solve fails on `python_abi`).
- Both NavDP checkpoints come from `InternRobotics/X-NavDP@7cee38a`: `navdp_pretrain.ckpt` and
  `x-navdp_posttrain.ckpt`. Both load with 0 missing keys. Inference on the T4: NavDP 270 ms
  (16 samples, 0.61 GB), X-NavDP 428 ms (8 samples, guided, 1.11 GB).

## 2026-12-28: world frame

- The project world frame is ROS REP-103, z up: x forward / east, y left / north, z up, metres;
  yaw about +z, counter-clockwise from +x. Episodes are stored in it (object heights on z), and
  memory, search, metrics and planners use it.
- Habitat's frame (y up, forward -z, right +x) appears only at the simulator boundary.
  `homeseek/geometry.py` has the one conversion pair: `habitat_to_world` / `world_to_habitat`
  for points (world x = -Habitat z, world y = -Habitat x, world z = Habitat y; a proper rotation)
  and `habitat_quat_to_yaw` / `yaw_to_habitat_quat` for headings. Quaternions are (w, x, y, z),
  as numpy-quaternion gives them; habitat-lab episode JSON stores [x, y, z, w] and must be
  reordered first. A Habitat agent with the identity rotation faces world +x (yaw 0).

## 2026-12-28: search and memory revision (final review)

- Correction state lives in memory: `Instance.last_missed` (set by `report_missing`),
  `Instance.distractor` (set by `report_distractor`) and an append-only correction log
  (`corrections()`, kinds `missed`, `stale`, `distractor`). `rank` takes `exclude_missed`
  (skips last_missed >= last_seen) and `exclude_distractors`. A memory serves one episode, so
  "distractor" means "not this episode's target". The searcher is typed against the `MemoryView`
  protocol (`rank`, `get`, `report_missing`, `report_distractor`, `corrections`) so plan 3 can
  put a ROS 2 service proxy behind it.
- The close-up input is `Verdict(sighting, score)`, about the candidate's own instance:
  `SEEN` + score of the detection memory associated with it (>= `verify_threshold` is the target,
  below is a distractor: flagged, not missed), `NOT_SEEN` (report_missing), `PENDING` (stay in
  VERIFY; after `max_verify_steps` = 5 pending decisions it counts as not seen). None in VERIFY
  counts as pending. A plain number raises `TypeError`, a non-finite score `ValueError`.
- Unreachable goals: `step(..., goal_failed=True)`. A candidate counts a visit and is skipped
  until memory sees it again; memory is not told (it is not evidence the object is gone). A
  frontier is blacklisted within `frontier_tolerance` = 0.25 m for the rest of the search.
  `max_candidate_visits` counts misses and failed approaches together and stays in the searcher.
- The searcher must not be stepped before the first map exists: an empty memory with no
  frontiers is FAILED, which is terminal.
- `match_threshold`, `verify_threshold` and `assoc_sim` are placeholders for same-kind (image to
  image) embeddings; plan 4 calibrates them, since text-to-image cosines are much lower.
- Zero or non-finite embeddings raise `ValueError` in `add` and in the `rank` query.

## 2026-12-28: episode result format and metric conventions (final review)

- `EpisodeResult` carries every field the spec reports, so the record format is fixed before
  plan 2 writes numbers: success, wrong instance, shortest and taken path, collisions, moved,
  recovered, minimum person distance, episode time (`time_s`, simulated seconds), extra path
  length after the move, collisions with people and time inside personal space (< 0.5 m). Fields
  that do not apply (no move, no people) are None.
- Results are stored as JSONL (`save_results` / `load_results`) with the same strictness as
  episodes: every field present with its type, no unknown fields, no non-finite numbers.
- `summarize` makes one table row for one planner and raises `ValueError` on mixed planners.
- Conventions: SPL = 1.0 for a success whose shortest path is 0 (start at the goal); a moved
  episode with `recovered` None counts as not recovered; the 5th percentile of the minimum person
  distance uses numpy's linear interpolation; Wilson intervals use z = 1.96 (95 %). Extra path
  after the move is averaged over moved episodes that have it; people metrics over episodes
  with people.

## 2026-12-28: NavDP-derived code and the repository licence (final review)

- The training step in `homeseek/feasibility/model_probe.py` was compared with NavDP at commit
  bff5eb8857f50e082243fb455d312409daabc3aa (cloned outside the repository). Its RGB-D encoder
  part was a close transcription of `NavDP_RGBD_Backbone.forward`
  (`baselines/navdp/policy_backbone.py`, the 5-D image / 4-D depth branch): the same operations
  in the same order, renamed, with `no_grad` narrowed to the RGB model so the depth encoder and
  memory transformer train. The rest of the probe only calls NavDP's classes and methods
  (constructors, `predict_pointgoal_action`, `predict_noise`, `predict_critic`,
  `noise_scheduler.add_noise`); the loss is a generic DDPM noise loss plus a critic regression of
  the probe's own, since NavDP's repository has no training code.
- The project is non-commercial, so reproducing NavDP code is acceptable under its licence. The
  derived function moved to `homeseek/third_party/navdp_derived/rgbd_forward.py`
  (`rgbd_tokens_trainable`), with the CC BY-NC-SA 4.0 legal text (`LICENSE`) and a `NOTICE`
  naming the source, commit, licence and the changes. `model_probe.py` imports it from there.
  This replaces the earlier rule "never commit NavDP code" for this folder only: NavDP code must
  never be mixed into MIT files.
- The repository is MIT except that folder. `pyproject.toml` states
  `license = "MIT AND CC-BY-NC-SA-4.0"` with both licence files in `license-files`; this needs
  setuptools >= 77.

## 2026-12-28: the target is a pair of glasses; robot and camera fixed

- The searched object is a pair of glasses, not a backpack: a familiar thing to lose and a harder
  perception problem (small, thin, often on raised surfaces). HSSD has 3 eyeglasses models and no
  backpacks; more pairs come from freely licensed models (licence checked per model) and recolours.
- Robot: wheeled differential-drive base, RGB-D camera on a mast at 1.25 m, 79° HFOV, about 20°
  down; no arm, no pan/tilt. Detection at 640x480 (glasses are about 22 px wide at 3 m; measured
  in Task 6: median box width 25 px at 2 to 3 m and 19 px at 3 to 4.5 m on the test homes,
  `results/02_glasses/detection/metrics.json`), PPO depth
  at 256x256. Success: stop within 1.0 m of the target pair with it in view. See `docs/spec.md`.

## 2026-12-28: home splits and the 10 pilot homes (plan 2)

- Home splits come from the scene id alone (`homeseek.hssd.scene_split`): sha1 mod 10 of 0 or 1 is
  test, 2 is val, the rest train. The figures in this entry are from
  `results/02_glasses/hssd_pilot.json`. Over the 168 scenes at HSSD commit 4369cb9 that is 118 train,
  13 val and 37 test.
- Pilot homes: the first 6 train, 2 val and 2 test scenes in sha1 order, listed in
  `data/hssd/pilot_scenes.json`.
- Downloaded on the laptop to `/mnt/work/data/hssd`: the 10 homes (the list after the test-home
  swap of Task 5) are 5072 files, 864.3 MB, plus
  `semantics/objects.csv` (17503 models, 4.4 MB). All 10 load in habitat-sim 0.3.3 with every
  object instance of their scene files (158 to 386 per home, no articulated objects).

## 2026-12-28: support surfaces and glasses placement (plan 2)

- Surfaces are HSSD's `*.filteredSupportSurface.glb` meshes where the object config names them as
  a receptacle mesh (what Habitat's receptacle tooling loads), else the `.ply` of the same name,
  else that `.glb`, moved by each instance's scale,
  rotation and translation; only triangles with a normal z above 0.9 are kept. The 0.30 to 1.20 m
  height range is measured from the ground floor (world z = 0), so furniture upstairs gets no
  glasses.
- A placement needs the footprint's centre and four corners over one piece of furniture within
  2 cm of the same height. It does not check the points between them. Superseded in the final
  review fixes (2026-12-29, below): the 3 x 3 grid with the edge midpoints, and no recess.
- Obstacles are axis-aligned boxes. The glasses are tested as a box 6 cm high; a box that ends
  within 5 mm of the surface is taken to be the surface itself and ignored, so a table's own box
  does not forbid its top.
- Pilot homes after the test-home swap (`results/02_glasses/surfaces.json`): 223 usable
  surfaces, 7 to 40 per home, so no home is under the limit of 3. On the original list
  (`results/02_glasses/surfaces_before_swap.json`, with 105515307_173104317) it was 217, and
  there preferring the GLB (2026-12-28, plan 2 Task 4) left the counts as they were (217 usable;
  couch 21 to 20, bench 4 to 5) and shrank the couch area from 47.1 to 36.6 m2 (the PLY-first
  run is kept as `results/02_glasses/surfaces_ply_first.json`). Usable means a 0.14 x 0.15 m footprint fits with no support
  surface within 0.25 m above; clutter is not counted.
- Checked against what habitat-sim draws on the original pilot list
  (`results/02_glasses/surface_check.json`, not re-run after the swap): looking down
  on 658 sampled placements, 491 see the surface within 1 cm, 165 see something lying on or over
  it, and 2 see nothing at that height (see `docs/problems.md`). With the PLY first it was 503,
  154 and 1 (`results/02_glasses/surface_check_ply_first.json`).

## 2026-12-28: glasses catalogue (plan 2)

- Descriptions come from per-model attributes (frame colour, shape, rim, lens) read off renders
  and checked by the author in full, not from a vision-language model: the spec's VLM step was
  meant for thousands of models, and this catalogue has tens. Until that check, attributes are
  taken from model names (`checked: false`).
- Superseded by the Task 4 entry below for the counts: `glasses_import.json` was re-written by
  later imports, and the 30 / 39 / 8 figures here are those of the first import, no longer in
  that file; the Task 4 entry has the current counts.
- Sources: HSSD's 3 eyeglasses models (CC BY-NC 4.0) and Objaverse (`objaverse==0.1.7` in the
  laptop `hab` env), only LVIS `spectacles` and `sunglasses` under CC BY 4.0 or CC0 1.0. Counts are
  in `results/02_glasses/glasses_import.json`: 222 eyewear models, 215 with a kept licence, 30
  downloaded, 39 catalogue models with the recoloured variants, 19 distinct descriptions, 8 of
  them sunglasses. Credits: `docs/credits.md`.
- A recoloured variant takes its base model's licence and author and has source `tint:<base id>`.
  Its frame loses the base colour texture so that the colour shows; see-through (BLEND) lens
  materials are left as they are.
- Meshes live outside the repository, in `<data>/{hssd,objaverse,tinted}/<model id>.glb`
  (`catalog.model_path`), each with its own `.object_config.json`; HSSD's configs are not edited.
  The uniform scale makes the frame front 0.14 m wide (Task 4; Task 3 scaled the largest
  horizontal extent, which for long temples made the front too narrow).
- `up` is the smallest extent; `front` (the lens side) is the end with more area along the
  horizontal axis that is less mirror-symmetric. Superseded in Task 4, below.

## 2026-12-28: glasses upright, Home wrapper, contact sheet (plan 2, Task 4)

- The importer turns each GLB itself (a new root node) so that up is +y and the lenses face -z,
  and writes Habitat's default `up` / `front` in the object config. Habitat's own `up` / `front`
  turn a model by the shortest arc between the fronts, and for a front of +z that is a half turn
  about an arbitrary axis: most pairs stood on their heads (see `docs/problems.md`).
  `ORIENTATION` in `homeseek/tools/import_glasses.py` pins up / front where the guess is wrong:
  three models sit turned about the vertical in their files; their front was found as the
  direction about which the surface area is most mirror-symmetric.
- Scale: the frame front (the x extent of the front 30 % of the pair's depth, temples left out)
  is 0.14 m. Every model was looked at on renders from the front, the right and the back.
- Single-sheet lenses get a second, turned-around copy (habitat-sim culls back faces even of
  `doubleSided` materials), so tinted lenses look tinted from both sides.
- Recoloured variants: frame materials also lose metal (habitat-sim has no environment light and
  metal frames render near black), emission and vertex colours; opaque lens materials (named
  lens / glass) keep their colour; a MASK material is refused. Each run rebuilds every variant's
  GLB, config and attributes from its base as it is then. All 6 variants show their colour on the
  sheet; none is dropped (`tints_skipped` in `results/02_glasses/glasses_import.json`). The brown
  variant moved to `c3603763...` because its old base was dropped.
- Catalogue after Task 4 (`results/02_glasses/glasses_import.json`): 35 models (3 HSSD, 26
  Objaverse, 6 variants), 19 distinct descriptions, 12 of them sunglasses. Dropped with reasons
  (`candidates_dropped`): the two "from Poly by Google" models (licence, next point), one with a
  pale green frame (no word for it in the attribute set) and one that is a frame front without
  temples. Attributes were corrected from the renders; all stay `checked: false` until the author
  has compared every description with `results/02_glasses/catalog_sheet.png`.
- Licence of the two ie-niels models: their Sketchfab descriptions (API, read 2026-12-28) say
  "This is a backup of a Poly Asset named White Glasses / Glasses. Saved from Poly by Google".
  Poly assets were CC BY 3.0 by their individual creators, and the archive holds many assets named
  "Glasses" by different people, so the original author cannot be named. Dropped rather than
  credited to the uploader; the allowed licence set stays CC BY 4.0 / CC0.
- `homeseek.sim.home.Home` wraps one HSSD home: RGB, depth (metres, float32) and semantic
  (int32) from a 1.25 m camera, 79 degrees wide, 20 degrees down, 640x480; navmesh with a 0.25 m
  agent radius and 1.4 m height, static objects included, built once. Added glasses are
  kinematic and not in the navmesh: they lie on furniture, far below the step height. Physics is
  enabled only because habitat-sim 0.3.3 returns None for scene objects from its object manager
  when it is off; the simulation is never stepped. Glasses get semantic ids from 10000 up.
  `obstacle_boxes()[i]` is the box of `object_instances[i]` (checked in the sim tests). A pair's
  position is the bottom centre of its mesh box, taken from the GLB, not from habitat-sim's
  looser box of per-mesh boxes; the template's centre-of-mass shift is switched off.
- Contact sheet `results/02_glasses/catalog_sheet.png` (numbers in `catalog_sheet.json`): every
  model at one table spot in pilot home 102816756, seen from 0.8 m front-left and 1.5 m right
  with the camera at 1.25 m but zoomed (45 degrees wide, 30 degrees down) so that the
  attributes are readable.

## 2026-12-28: doors open, visible placements, pilot episodes (plan 2, Task 5)

- `Home` takes the scene's doors (HSSD `main_category` "door") out before it builds the navmesh
  (`open_doors=True`, the default). Closed doors are static objects and cut a home into rooms a
  wheeled robot without an arm cannot leave. In pilot home 107734119_175999935 the largest island
  grew from 85.7 to 200.7 m2 (`results/02_glasses/navmesh_islands.json`); before that, none of
  its support surfaces could be seen from the largest island and it gave no episode. The removed
  doors keep their boxes in `obstacle_boxes()`, so its indices still match `object_instances`
  (superseded on 2026-12-29: removed instances have no box, below).
- A pair's footprint is the model's own depth x width from its mesh box (`glasses_bounds`,
  `episode_rules.footprint_xy`): depth along world x and width along y at yaw 0. Obstacles are
  the scene's object boxes without the furniture whose surface is sampled (its box holds its own
  top) plus the pairs already placed. A spot with a support surface up to 0.25 m above it
  (`blocked_above`, fed with every surface at every height) is rejected and sampled again.
- Visible means at least 40 semantic pixels of the pair in the robot's own camera, from a
  navigable point within 1 m (rings at 0.6, 0.8, 1.0 m, every 22.5 degrees, kept if the navmesh
  snap moves the point less than 0.1 m) on the start's island (the largest), facing the pair.
  After all pairs are in, the target's best view is searched again and every look-alike must
  still show 40 pixels from its own best point.
- Start: a random point on the largest island, 3 to 25 m on foot from the target's best approach
  point. Move (every second episode): to other furniture, at least 3 m from the old place in a
  straight line and at least 3 m on foot, the new place visible as above. The distance on foot is
  the shortest geodesic over all pairs of approach points (on the start's island) of the old and
  the new place, a lower bound of the walk between them; the best-view points alone could sit up
  to 1 m from their places on the far sides and overstate it by about 2 m (review of Task 5).
- The moved flag goes by the episodes a home has produced (`moved_group(len(episodes))`), not by
  the index, so that exactly half of each home's episodes move even when indices are skipped.
  The stored seed alone therefore does not reproduce the flag; the episode's `move` field does.
- Seeds: episode index i uses `random.Random(2 * 1000 + i)`; home k of `pilot_scenes.json`
  (train, val, test order) draws indices from k * 100. The same indices in every home would draw
  the same target sequence in every home: 20 indices cover only part of the 35 models.
- An index whose pairs fail 20 placement attempts each (or that finds no start) is skipped and
  counted; a home keeps drawing indices (at most 100) until it has 20 episodes.
- Test home 105515307_173104317 gave no episodes (`docs/problems.md`) and was replaced by
  102817200, the next test-split scene in sha1 order (the pilot pick rule), which gave 20; the
  replaced home is listed under `excluded` in `data/hssd/pilot_scenes.json` and the new one takes
  its place in the list (so it draws the indices 800 to 899).
- The pilot set `data/episodes/pilot.jsonl`: 200 episodes, 120 train, 40 val, 40 test, half of
  each split with a move (`results/02_glasses/episodes_summary.json`). It was generated before
  the author checked the catalogue's attributes; re-run `python -m homeseek.tools.make_episodes` after the check (same seed, same command).
  Regenerated on 2026-12-29 after the final review fixes (below).

## 2026-12-28: glasses detection-at-distance test, method (plan 2, Task 6)

- Render set (`homeseek.tools.render_detection_set`, env `hab`, seed 6): for each pilot episode
  the target and its look-alikes lie where the episode puts them first (a moved target is not
  rendered at its second place). Per distance bin ([0.5, 1.0), [1.0, 2.0), [2.0, 3.0),
  [3.0, 4.5), [4.5, 6.0) m, horizontal camera-to-target) up to 40 navigable points on the
  largest island are drawn; the robot faces the target with a random yaw offset of up to 15
  degrees. The first view with at least 40 target pixels not cut by the image border is kept,
  else the drawn view with the most target pixels (it lands in the truncated or low-pixel row),
  else the bin has no view for that episode. Negatives: random navigable poses and yaws in the
  same homes, no glasses placed, one per two positives of the home.
- Ground truth from the semantic image: target box (min / max of its pixels, x1 and y1 one past
  the last pixel), visible pixels, `truncated` (box touching the border) and `occluded_frac`
  (1 - visible / pixels of the same pair at the same pose in an empty world, `Home("NONE")`).
  Look-alikes in view are listed with their boxes. Two pilot homes (104862660_172226844 train,
  108736737_177263406 val) hold one and two of HSSD's own eyeglasses models as scene objects;
  they get their own semantic ids, count as look-alikes in positives, and a negative pose that
  shows any of their pixels is drawn again.
- Detectors (`homeseek.perception.detectors`): OWLv2 `google/owlv2-base-patch16-ensemble` and
  Grounding DINO `IDEA-Research/grounding-dino-tiny` through `transformers`, prompts "glasses",
  "eyeglasses", "sunglasses" (Grounding DINO gets them as one text, "glasses. eyeglasses.
  sunglasses."). Every box down to a floor score (OWLv2 0.02, Grounding DINO 0.05) is kept after
  a class-agnostic non-maximum suppression at IoU 0.5, at most 50 per image: without it OWLv2
  gives several near-identical boxes per object and each would count as a false positive.
  OWLv2 pads the image to a square at the bottom and right, so its boxes are scaled by the long
  side (640).
- Scoring (`homeseek.detection_eval`): a detection finds the target if its IoU with the target
  box is at least 0.25 (best IoU, any prompt). Recall per bin counts views with at least 40
  visible pixels and not truncated, with Wilson 95 % intervals; truncated and low-pixel views
  are their own rows; counted views with `occluded_frac` of 0.5 or more are repeated in an
  occluded row. A box on a look-alike while the target is missed counts as "found a pair" and is
  reported apart (telling pairs apart is plan 5's verify step). False positives: boxes over the
  threshold on negative images, per image. Threshold per detector: the lowest score with at most
  0.10 false positives per negative image on the val homes; every reported number is on the
  test homes, with train as a second row.
- Laptop env `perc` (micromamba, conda-forge): python 3.11.18, pytorch 2.15.0 (CPU, MKL),
  torchvision 0.29.2, transformers 5.27.1, pillow 13.0.0, numpy 2.4.6, huggingface_hub 2.8.0,
  tokenizers 0.23.3, safetensors 0.8.0. Model weights in `/mnt/work/hf`.
- Where it ran: on the laptop's CPU (Ryzen 5 3500U, 4 threads) a 20-view sample took 14.0 s per
  image for OWLv2 and 16.1 s for Grounding DINO
  (`results/02_glasses/detection/metrics.json`, `cpu_sample`), so the 1376 views would need
  about 11.5 hours, over the plan's limit (4 hours per detector, 6 in all). Both detectors therefore ran on a Kaggle T4
  (`kaggle/detection_run.py`, private notebook and private dataset of the renders, the same
  transformers version); the laptop sample is kept to compare.

## 2026-12-29: glasses detection-at-distance test, result: GO, with a thin margin (plan 2, Task 6)

All figures from `results/02_glasses/detection/metrics.json` (per-bin table in
`recall_by_distance.csv`, setup in `RUN.md`).

- Set: 916 positive views (train 547, val 179, test 190) and 460 negatives (275, 90, 95) in the
  10 pilot homes. Counted positives (at least 40 px, not truncated) on the test homes per bin
  from near to far: 40, 39, 37, 30, 2; most views from 4.5 to 6 m show the pair with fewer than
  40 px (test: 32 of 34), so that bin is mostly a low-pixel row.
- Thresholds chosen on the val homes: OWLv2 0.0472, Grounding DINO 0.4622 (on the views looked
  at, Grounding DINO's high scores include boxes over large parts of the image).
- OWLv2 on the test homes: recall 38/40 (0.95), 32/39 (0.82, Wilson 95 % 0.67 to 0.91), 26/37
  (0.70, 0.54 to 0.83), 21/30 (0.70) and 1/2 from near to far, at 0.063 false positives per
  negative image (6 boxes on 95 images). Grounding DINO: 12/40, 4/39, 2/37, 0/30, 0/2 at 0.074.
- Verdict by the plan's rule (best detector, test homes, recall at least 0.80 at 1 to 2 m and
  0.50 at 2 to 3 m, at most 0.10 false positives per negative image): **GO** with OWLv2. The
  margin is one view: 31 of 39 would be 0.795. On the train homes, the second row, OWLv2 gets
  87/116 (0.75, 0.66 to 0.82) at 1 to 2 m and 76/113 (0.67) at 2 to 3 m, at 0.109 false
  positives per negative image, which would miss the rule. Plan 5 should expect about 0.75 to
  0.80 single-frame recall at 1 to 2 m and plan for several looks per place.
- Weak spots (OWLv2, counted views of all splits pooled, at the val threshold): silver frames
  56/96 (0.58) against black 328/408 (0.80); clear lenses 172/240 (0.72) against tinted 370/466
  (0.79); round shapes 185/275 (0.67). Every placed pair is full-rim, so thin half-rim or
  rimless frames are not tested. A look-alike found while the target was missed is rare
  (train 0 to 5 views per bin, test 0), but only 13 test views had a look-alike in view.
- The catalogue's attributes are still unchecked by the author (`checked: false`), so the
  attribute breakdown may move after that check.
- Laptop CPU and T4 agree on the 20-view sample of each detector: every view has the same
  number of boxes over the threshold, with scores within 0.01. The T4 ran torch 2.11.0 (Kaggle's), the laptop 2.15.0; both
  transformers 5.27.1.

## 2026-12-29: final review fixes (plan 2)

- Placement (`homeseek.placement.sample_placement`): the footprint's 3 x 3 grid (corners, edge
  midpoints, centre) must lie over the furniture's support triangles within 2 cm of the spot's
  height, instead of the corners and centre alone. A spot is in a recess, and rejected, if the
  same furniture's support surface rises more than 3 cm above it within 15 cm around the
  footprint (a 9 x 9 grid over the grown footprint): a counter's support mesh holds the floor of
  its sink basin, and glasses were placed in basins (reviewer's figure, row 1 column 4 of
  `results/02_glasses/detection/examples.png`). The reach is 15 cm, not the reviewer's 10 cm, so
  that a pair in the middle of a 30 cm basin still sees its rim. `blocked_above` also tests the
  footprint's corners, not only its centre. Rejections per reason are counted
  (`spot_rejected`, `blocked_corner` in `results/02_glasses/episodes_summary.json`).
- The scene's own HSSD eyeglasses (main_category "eyeglasses"; one instance in
  104862660_172226844, two in 108736737_177263406) are taken out of the world like the doors:
  `Home(remove_scene_glasses=True)`, the default. They were an unlisted pair in every episode
  of those homes, and two of the three HSSD models read "the black rectangular full-rim
  glasses", the query of some episodes there. Listing them as look-alikes would have kept a few
  natural look-alikes but made some queries ambiguous; taking them out keeps every query
  unambiguous and the episode format as it is.
- `Home.obstacle_boxes()` returns a dict, instance index to world box, with only the objects in
  the world: `boxes[i]` still belongs to `object_instances[i]`, and the removed doors and
  eyeglasses have no box (before, a removed door kept a phantom box that blocked placements in
  the doorway). `Home.removed_instances()` lists them with their category.
- Moved episodes carry a computed flag, `move.distractor_near_old`: a look-alike lies within
  1.0 m horizontally of the target's old place (`homeseek.episode_rules.distractor_near`). It
  marks the spec's "look-alike stays near the old place" subgroup, where a robot that trusts its
  memory finds the wrong pair; a deliberately built subgroup waits for plan 8. The episode format
  now requires the field on every move.
- Provenance: `data/episodes/pilot.meta.json` next to the episodes records the HSSD revision,
  the catalogue's sha256, the generator commit (with "-dirty" if code or inputs had local
  changes), the seed, `open_doors` and `remove_scene_glasses`, and the position convention
  (bottom centre of the model's mesh box, world frame). `tests/test_pilot_episodes.py` (CI, no
  Habitat) checks that the catalogue's hash matches the meta and that every query and every
  placement's description is what the committed catalogue gives its model, so a catalogue change
  without a re-run fails CI.
- The pilot set regenerated with these fixes (`results/02_glasses/episodes_summary.json`,
  generator commit 7032b85): 200 episodes, 120 train, 40 val, 40 test, moved share 0.5 in every
  split, no index skipped. The scene's own eyeglasses taken out: 1 in 104862660_172226844 and 2
  in 108736737_177263406 (`scene_glasses_removed`). `distractor_near_old` holds for 15 of the
  100 moved episodes (train 12, val 1, test 2): too few for statistics on that subgroup.
- What the new placement checks rejected over the 10 homes (`rejected_total`): 1415 sampled
  spots in a recess and 121 with an edge midpoint off the surface (both counted per try inside
  `sample_placement`, up to 50 tries per placement attempt), and 64 placement attempts with a
  surface over a corner but not over the centre (11 were blocked over the centre).
- The detection-at-distance results of 2026-12-29 (`results/02_glasses/detection/`) stay as they
  are: they were computed on the d7f7d47 episode set (scene eyeglasses still in place, the old
  placement checks). The detector's recall does not depend on which seeds placed the pairs; the
  test is run again once after the author's catalogue check.

## 2026-12-29: RTAB-Map runs in its own environment

- robostack-jazzy builds `rtabmap_ros` only for Python 3.14 (`ros2-distro-mutex` 0.20/0.21); the
  `ros` environment is Python 3.12 with mutex 0.19 and cannot take it. RTAB-Map goes into a new
  environment `rtabmap` and talks to the other nodes over DDS; `ros` stays on Python 3.12 as
  planned. Checked on the laptop: an RGB-D stream published from `ros` came back as a `/map`
  from `rtabmap`. Cost: a second environment and a launch file that has to start these
  nodes through `micromamba run -n rtabmap`.
- Not taken: moving the whole `ros` environment to Python 3.14 (rebuilds everything already
  checked) and building RTAB-Map from source (the laptop has no sudo for its dependencies).

## 2026-12-29: the sim server, its protocol and the move (plan 3, task 2)

- "First seen" = the first frame with at least 40 target pixels (`MIN_PX`). After it, the target
  moves on the first frame where it has had no pixel at all for 20 steps (2 s of sim time) in a
  row and the new place is not in view, so the move never happens on camera. "In view" is
  `homeseek.geometry.in_view` of the new place (the bottom centre of the pair) with the current
  frame's depth and an occlusion margin of 0.15 m, taken at the middle of the pair's height. If
  the pair would nevertheless have a pixel there once moved, it is put back and the move waits
  for a later step. The episode format also allows a `step:<n>`
  trigger; no pilot episode uses it, and the server refuses it.
- Protocol (`homeseek/bridge_protocol.py`): ZeroMQ REQ/REP, frame 0 JSON
  `{kind, meta, arrays: {name: [dtype, shape]}}`, then one raw buffer per array. Requests
  `reset`, `step`, `finish`, `info`, `close`; replies `obs`, `outcome`, `info`, `close`,
  `error`. After `close` the server exits.
- The server owns every number that needs Habitat, because the ROS side cannot load it and a
  REQ/REP socket has one client. `reset` also answers `goal` (the pose within 1 m of the target,
  on the start's island, that sees most of it) and `start_geodesic`; every `obs` carries
  `floor_z` (the height the robot stands at, for the odometry and tf); `finish` answers the
  trajectory (entry 0 is the start, entry k is step k), the move step and pose, the final pixel
  counts and distances, and the geodesics start to target, old place to new and move pose to new
  (null where they do not apply). Old place to new is `move_geodesic` (the minimum over pairs of
  approach points, as the generator measures it); the shortest path of a moved episode is start
  to target plus old place to new.
- `moved` in an `obs` stays true from the step of the move on.
- Sim time `t` counts over all episodes: each `step` and each `reset` adds 0.1 s, so `/clock`
  never repeats or goes back.
- Without odometry noise `odom_pose` is the true pose. With noise it integrates the noisy
  commanded velocities (2 % of each speed, plus 0.002 rad/s on the turn rate), also while a wall
  holds the robot, as slipping wheels would.
- `collided`: the navmesh step ended more than 1 cm from where the motion aimed. Below 0.1 m/s a
  step is shorter than that, so creeping into a wall is not reported.
- Speed on the laptop, 500 steps over ZeroMQ with rendering
  (`results/03_ros/sim_server_speed.json`): 21.3 steps/s, median 46 ms and p95 57 ms per step,
  2.13 times real time; the first reset (home load included) took 9.9 s.
