# Problems and attempted fixes

Every problem met while building, with each attempted fix and its result.

## 2026-12-27: CI failed on Python 3.9

- Problem: the 3.9 job on `ubuntu-latest` (run 52107983107) stopped in `actions/setup-python`:
  "The version '3.9' with architecture 'x64' was not found for Ubuntu 26.04." The 3.12 job passed.
- Tried: pinned the runner to `ubuntu-24.04` (commit f34607a).
- Result: fixed. Run 52108072704 passed on 3.9 and 3.12.

## 2026-12-27: pytest 9.2.0 does not install on Python 3.9

- Problem: the pinned `pytest==9.2.0` requires Python >= 3.10 (PyPI `requires_python`). Found by
  checking PyPI before the first install.
- Tried: environment-marker pins in `pyproject.toml`: `pytest==9.2.0` from Python 3.10,
  `pytest==8.4.2` below.
- Result: fixed. CI installs 8.4.2 on 3.9 and 9.2.0 on 3.12, and the tests pass on both.

## 2026-12-27: a moved object was ranked below its old position

- Problem: an object seen again elsewhere after being reported missing has the same appearance as
  its old entry, so both have the same cosine similarity, and `SemanticMemory.rank` left the old
  one (lower id, confidence 0.5) first. Found by
  `test_seen_elsewhere_after_missing_is_new_top_ranked_instance`.
- Tried: order equal similarities by confidence, then last sighting. Similarities are compared to
  9 decimals, so rounding noise between averaged embeddings does not decide the order.
- Result: fixed for equal similarity. Confidence does not enter the similarity itself: an old entry
  whose similarity is clearly higher still ranks first until it is stale.

## 2026-12-27: a missed candidate would be picked again at once

- Problem: `SemanticMemory.rank` orders by similarity, and one `report_missing` leaves an entry
  ranked (confidence 0.5, not stale). A search that only reported the miss would drive back to the
  same empty spot until the entry went stale. Found while designing `homeseek/search.py`.
- Tried: the searcher remembers when it missed each instance and skips it until memory shows a
  newer observation (see the decisions entry of the same date).
- Result: fixed; covered by `test_moved_target_marked_missing_and_search_resumes` and
  `test_missed_candidate_reconsidered_after_new_observation`.
- Later (2026-12-28, final review): the searcher kept that state privately, so memory itself never
  changed its candidates and a second searcher would drive back to the empty spot. The miss time
  (`Instance.last_missed`), the distractor flag and a correction log moved into memory; the
  searcher filters with `rank(..., exclude_missed=True, exclude_distractors=True)`. Covered by
  `test_second_searcher_on_the_same_memory_skips_the_missed_instance`.

## 2026-12-27: feasibility run 1 stopped at the HF_TOKEN check

- Problem: version 1 of the Kaggle notebook `homeseek-00-feasibility` (commit 536449e) waited about
  2 h 20 min in Kaggle's queue, then stopped after 18 s with "HF_TOKEN secret not attached to this
  notebook". A notebook pushed with the Kaggle CLI has no secrets attached; the HSSD download needs
  the `HF_TOKEN` secret. GPU time used: under a minute. Nothing else ran (the check is first).
- Also seen: Kaggle's image now runs Python 3.13 (papermill path `/usr/local/lib/python3.13`).
- Tried: nothing that moves the token elsewhere. The check now also prints the exception type
  (never the token), so a different failure is not mistaken for a missing secret.
- Planned next step at the time: attach the `HF_TOKEN` secret on kaggle.com and re-run.
- Result: closed. No token was needed: `hssd/hssd-hab` is not gated (next entry), and run 3
  passed without one.

## 2026-12-27: the HF_TOKEN check was the problem, not the secret

- Run 2 (started from the web editor) stopped at the same check. Checking the Hugging Face API
  showed `hssd/hssd-hab` has `gated: false`; a scene file downloads with no token at all.
- Fix: the token is now optional (`hf_token()` returns it or None) and the run script no longer
  stops without it. Both Kaggle runs were lost to a requirement that did not exist.

## 2026-12-27: Habitat on the laptop could not find "CUDA device 0"

- `gpu_device_id = 0` makes habitat-sim's EGL context look for a CUDA device, which the laptop's
  Radeon Vega 8 is not ("unable to find CUDA device 0 among 2 EGL devices").
- Fix: `gpu_device_id = -1` when the NVIDIA EGL library is absent. Then Mesa's radeonsi renders it,
  61 of 61 objects loaded. The laptop's recorded figures are in `results/00_feasibility/laptop.json`
  (`rgbd_fps_256x256` 182.4, `rgbd_fps_640x480` 90.4, `hssd_scene_load_s` 0.61).

## 2026-12-28: feasibility run 3 (last attempt) passed

- Before pushing, the model probe (it had never run before) was checked on CPU on the laptop with
  Python 3.13 and torch 2.16, the same Python as Kaggle's image: both checkpoints loaded and the
  NavDP training step ran. This needed a `--device cpu` option (commit 784ad6a).
- Kaggle version 3 (commit 784ad6a) completed with every probe passing, in 261 s
  (`results/00_feasibility/RUN.md`).
- Seen: `hssd_download_mb` is 37.7 on Kaggle and 15.3 on the laptop for the same 150 files. The
  probe sums every file under the output folder, and that probably includes huggingface_hub's
  `.cache` folder on Kaggle. Not checked; it does not affect the other numbers.
- Result: fixed; there is no open problem from this run.

## 2026-12-28: habitat-sim and ROS 2 Jazzy cannot share one environment (`same_env`)

- Problem: habitat-sim 0.3.3 (conda channel `aihabitat`) is built only for Python 3.9.
  RoboStack's `ros-jazzy-rclpy` / `ros2-rclpy` are built for Python 3.11, 3.12 and 3.14. So one
  environment cannot hold both.
- Tried: Kaggle run 3 did a dry-run solve, `micromamba create --dry-run -c conda-forge -c
  aihabitat -c robostack-jazzy habitat-sim=0.3.3=*headless_linux* ros-jazzy-rclpy
  ros-jazzy-sensor-msgs pyzmq`, kept in the run's `logs/same_env_solve.log` (its tail is in
  `results/00_feasibility/same_env_solve_tail.log`). It failed on
  `python_abi`: habitat-sim needs `python_abi 3.9`, and every rclpy build "conflicts with any
  installable versions" (`python_abi 3.11 / 3.12 / 3.14`).
- Result: the run fell back to two environments joined by ZeroMQ (`bridge = "two_env_zmq"`):
  habitat-sim on Python 3.9 sends depth images to an rclpy bridge on Python 3.12, which publishes
  `sensor_msgs/Image`. All 200 images arrived, at 862.1 Hz on the T4 and 340.5 Hz on the laptop.
  Accepted as the design.

## 2026-12-28: an unreachable candidate would be chased for ever (final review)

- Problem: `Searcher.step` left `GOTO_CANDIDATE` only when the robot reached the goal. A candidate
  behind a wall or on another floor kept the search in that state for good; an unreachable
  frontier had the same effect in `EXPLORE`.
- Tried: a `goal_failed` input on `step`. A failed candidate counts a visit and is skipped until
  memory sees it again, without `report_missing` (unreachable says nothing about whether it is
  there). A failed frontier is blacklisted, with a 0.25 m tolerance, for the rest of the search.
- Result: fixed; covered by the `test_unreachable_*` and `test_failed_frontier_*` tests in
  `tests/test_search.py`.

## 2026-12-28: the close-up verdict blamed the target for a distractor (final review)

- Problem: VERIFY took one similarity score of whatever was seen near the candidate. When the
  target had moved and a look-alike stood at its old place, the low score of the look-alike made
  the target a "distractor" (excluded for good) instead of "missing", so the correction never
  happened.
- Tried: the caller now reports a `Verdict` about the candidate's own instance: `SEEN` with the
  score of the detection memory associated with it, `NOT_SEEN`, or `PENDING` (stays in VERIFY
  for at most `max_verify_steps` decisions, then counts as not seen). A detection associated with
  another instance is not a verdict on the candidate. Non-finite scores raise `ValueError`.
- Result: fixed; covered by
  `test_moved_target_with_distractor_at_old_place_blames_the_target_not_the_distractor`.

## 2026-12-28: NavDP code transcribed into an MIT file (final review)

- Problem: the training step in `homeseek/feasibility/model_probe.py` re-implemented NavDP's RGB-D
  encoder forward. Compared with NavDP commit bff5eb8 (`baselines/navdp/policy_backbone.py`,
  `NavDP_RGBD_Backbone.forward`), it was a close transcription, inside a file under MIT.
- Tried: since the project is non-commercial, the function stays but moved to
  `homeseek/third_party/navdp_derived/` with the CC BY-NC-SA 4.0 text and a NOTICE of the source and
  changes; the probe imports it (decision of the same date). Checked on CPU on the laptop (torch
  2.16): in eval mode it gives the same tokens as NavDP's own `forward` (max difference 0.0, batch
  2); gradients reach the depth encoder and not the RGB model; the probe's training step ran
  (113.67 M trainable parameters, as on the T4).
- Result: fixed.

## 2026-12-28: snapshot_download too slow for a list of HSSD files (plan 2, task 1)

- Problem: `download_scenes` first passed every wanted file (thousands) to
  `snapshot_download(allow_patterns=...)`. On the laptop it fetched the scene files of the pilot
  homes and then stayed busy on the CPU: the Hub library fnmatches every repo file against every
  pattern.
- Tried: fetch each wanted file with `hf_hub_download` in 8 threads.
- Result: fixed; the files arrive from the start. The feasibility probe still uses
  `snapshot_download`, which is fine for its one small scene.

## 2026-12-28: Hugging Face 429 on the anonymous HSSD download

- Problem: without a token the Hub rate limited the laptop (429, per 5 minutes), first on the
  per-file `xet-read-token` API call, then on listing the repo tree.
- Tried: `HF_HUB_DISABLE_XET=1` (no token call per file), and `homeseek.hssd` waits 300 s and
  retries (up to 12 tries) on a 429 for both the listing and each file. A first version missed
  the per-file 429, which `hf_hub_download` wraps in `LocalEntryNotFoundError`, and the run stopped
  part way. The retry now looks through the exception's causes. Files already present at the
  pinned commit cost no request, so a rerun resumes.
- Result: fixed. Use `HF_HUB_DISABLE_XET=1` for HSSD downloads without a token.

## 2026-12-28: `data/` in .gitignore would have hidden the pilot scene list

- Problem: `.gitignore` ignored every `data/` folder, so `data/hssd/pilot_scenes.json` could not be
  committed.
- Tried: ignore `/data/*` and re-include only `data/hssd/pilot_scenes.json`. Later small index
  files (glasses catalogue, episodes) need their own exception.
- Result: fixed; `data/hssd/objects.csv` and other files under `data/` stay ignored.

## 2026-12-28: HSSD has no support-surface PLY for some furniture, including every pilot bed

- Problem: some object configs name a receptacle mesh that exists only as GLB. With the PLY alone,
  no bed in the pilot homes got a surface.
- Tried: `homeseek/glb.py` reads the GLB triangles, and `scene_surfaces` falls back to
  `*.filteredSupportSurface.glb` when the PLY is missing, with the same receptacle transform.
- Result: fixed for beds (original pilot list, `results/02_glasses/surfaces_before_swap.json`: 18
  bed surfaces in 9 homes, 17 usable; 217 usable surfaces in all; after the test-home swap,
  `results/02_glasses/surfaces.json`: 17 bed surfaces in 9 homes, 16 usable; 223 in all). Not for sinks: the 4 pilot sink instances have neither a
  PLY nor a GLB support mesh (their models ship only the render mesh, collider and config), so
  `instances_without_mesh` still lists them, with 1 counter, 1 cabinet and 2 tables.
- Also seen: of the placements checked against habitat-sim's depth
  (`results/02_glasses/surface_check_ply_first.json`), 1 of 658, on a bed that has only the GLB,
  saw nothing within 1 cm of the sampled height (2 of 658 after the GLB preference,
  `results/02_glasses/surface_check.json`). Not fixed.

## 2026-12-28: HSSD's support PLY and GLB of one model are not the same mesh

- Problem: for the models that have both, the two differ in bounds or upward area for 91 of 285
  (`results/02_glasses/support_mesh_compare.json`). The GLB's upward area usually lies on the
  PLY's (over 90 % of it for 98.5 % of models), the reverse less often (78.8 %), so the GLB looks
  like a filtered version of the PLY. The configs name the GLB.
- Tried: first, nothing changed for models with a PLY; the GLB was only the fallback. Then
  (Task 4) the GLB the object config names comes first, the PLY only where the config names none.
- Result: decided for the GLB. Usable surfaces stayed at 217, the couch area fell from 47.1 to
  36.6 m2 on the original pilot list (`results/02_glasses/surfaces_before_swap.json`; the PLY-first run is
  `results/02_glasses/surfaces_ply_first.json`). The habitat-sim check got slightly worse: 491 of
  658 placements see the surface within 1 cm (503 before), 165 see something on or over it (154),
  2 see nothing (1) (`results/02_glasses/surface_check.json`, before:
  `results/02_glasses/surface_check_ply_first.json`); the samples fall on other places,
  so this is not a like-for-like comparison. Cushions and clutter on couches are the likely
  "something above"; open: the obstacle boxes of Task 5 must keep glasses off them.

## 2026-12-28: mirrored furniture turns the triangle winding around

- Problem: many scene instances have a negative scale. Their triangles' normals then point down
  and the upward filter would drop the whole surface.
- Tried: reverse the winding when the transform's determinant is negative (tested).
- Result: fixed.

## 2026-12-28: whole-furniture boxes are a coarse obstacle

- Problem: a couch or bed's axis-aligned box covers the seat as well as the backrest, so passing it
  to `sample_placement` as an obstacle forbids every placement on that furniture.
- Tried: ignore boxes that end at the surface (fixes table tops only).
- Result: open for the episode generator: it must leave the boxes of furniture that carries
  surfaces out of the obstacles, or use finer ones.

## 2026-12-28: what an LVIS "glass" search returns, and what Objaverse names are worth

- Problem: the LVIS names matching `glass|spectacle|sunglass` are mostly drinking glasses and
  hourglasses, and the `spectacles` / `sunglasses` sets hold props, toys and packs too.
- Tried: only `spectacles` and `sunglasses`, and 30 candidates picked by name, pinned in
  `homeseek/tools/import_glasses.py`.
- Result: all 30 load in habitat-sim, but nobody has looked at them yet. Every catalogue entry
  has `checked: false`: attributes are guesses from names, and `up` / `front` come from the mesh
  extents. Both are checked on the contact sheet.
- Task 4: looked at on renders. Orientation, scale and attributes were corrected (entries below),
  four models dropped (`candidates_dropped` in `results/02_glasses/glasses_import.json`); the
  author's own check of every description is still open.

## 2026-12-28: glasses stood on their heads in habitat-sim

- Problem: on the first contact sheet most Objaverse pairs were upside down (temples joined the
  bottom of the frame, cat-eye and aviator shapes inverted). Their configs had `front` [0, 0, 1];
  habitat-sim turns a model by the shortest arc from its front to -z, which for +z is a half turn
  about an arbitrary axis, here x.
- Tried: baking the turn into the GLB (a new root node) and writing Habitat's default up / front.
- Result: fixed; renders from the front, right and back show every pair upright, lenses forward.

## 2026-12-28: some glasses models sit turned in their files

- Problem: three models (`3b69e3ea...`, `d35bd329...`, `e4f348e9...`) had about equal x and z
  extents; the axis-aligned guess picked a diagonal, scaled them to the wrong width (25 cm across)
  and pointed them sideways.
- Tried: searching the horizontal direction about which the area is most mirror-symmetric and
  pinning that front in `ORIENTATION`.
- Result: fixed; all three are 14 cm across the front and face forward on the sheet.

## 2026-12-28: glasses sank into the table

- Problem: with the pair anchored by habitat-sim's box, five models disappeared into the table
  top and others hovered. habitat-sim moves a template's mesh by its computed centre of mass, and
  its box is a box of per-mesh boxes, loose where GLB nodes are turned.
- Tried: anchoring on the GLB's own triangle bounds (scale applied) and switching off the centre
  of mass shift on the template (`compute_COM_from_shape = False`, `com = 0`).
- Result: fixed; a sim test puts every catalogue model on one table spot and requires 30 or more
  semantic pixels from 1 m. habitat-sim's box is still used for scene objects
  (`obstacle_boxes`), where it may be loose.

## 2026-12-28: tinted lenses looked clear from one side

- Problem: several pairs have lenses that are one sheet of triangles; from behind they were
  invisible, so sunglasses looked like clear glasses from one side. Setting the lens materials
  `doubleSided` changed nothing in habitat-sim 0.3.3.
- Tried: a second copy of every lens primitive with its triangles turned around.
- Result: fixed on the probe renders (front and back both dark).

## 2026-12-28: metal frames render nearly black

- Problem: habitat-sim has no environment lighting, so metallic gold or silver frames look
  black; a gold tint barely showed on the thin wire aviator.
- Tried: recoloured variants set `metallicFactor` 0. Base models are left as they are and
  described by what the renders show (e.g. the "JOHN LENON'S GLASSES" gold frame reads black).
- Result: tints show; base model colours follow the renders, not the model names.


## 2026-12-28: closed doors split homes into rooms

- Problem: HSSD doors are static scene objects, so the navmesh stops at them. In pilot home
  107734119_175999935 the largest island (85.7 m2) held no support surface seen from it, and the
  generator made 0 of 5 episodes in the sim test.
- Tried: taking every door instance out of the simulator before the navmesh is built
  (`Home(open_doors=True)`).
- Result: fixed for that home: largest island 200.7 m2, 20 of 20 episodes. Across the pilot
  homes the doors were 1 to 5 per home (`results/02_glasses/navmesh_islands.json`).

## 2026-12-28: test home 105515307_173104317 gives no episodes

- Problem: even without its door, furniture splits its ground floor into 12 islands; the largest
  is 31.7 m2, against one island of 119.7 m2 for the bare floor plan
  (`results/02_glasses/navmesh_islands_before_swap.json`; the current file covers the pilot list
  after the swap). The surfaces seen from the largest island had no
  free spot under the scene's loose object boxes, the others are not seen from it: 2000
  placement attempts gave 366 spots without room, 364 spots under another surface, 1270 spots not
  seen, 0 episodes (`results/02_glasses/episodes_summary_before_swap.json`, the summary of that
  run as committed in b0a03d4). The test split therefore had 20 episodes from one home instead of
  40 from two.
- Tried: nothing beyond the door fix; which object closes the passage is not known.
- Result: resolved by a swap: the home is excluded (`data/hssd/pilot_scenes.json`) and replaced
  by 102817200, the next test-split scene in sha1 order, which gives 20 episodes
  (`results/02_glasses/episodes_summary.json`).

## 2026-12-28: detectors too slow on the laptop CPU

- Problem: OWLv2 (960 x 960 input) and Grounding DINO (800 px short side) took 14.0 and 16.3 s
  per image on the laptop's CPU (`results/02_glasses/detection/metrics.json`, `cpu_sample`);
  the rendered set would have needed about 11 hours, over the plan's 4 hours per detector.
- Tried: 8 threads instead of 4 for OWLv2 on a three-view check; it was slower than 4 (the
  3500U has 4 cores), so 4 stayed.
- Result: both detectors ran on a Kaggle T4 (plan 2 ruling 4, the stated fallback); the laptop
  sample of 20 views per detector is compared with the T4 boxes in `metrics.json`.

## 2026-12-28: two pilot homes already hold glasses

- Problem: 104862660_172226844 and 108736737_177263406 place HSSD eyeglasses models as scene
  objects (one and two instances). A negative view of them could show real glasses, and a
  detection there would be counted as a false positive on the val homes, where the threshold is
  chosen.
- Tried: giving those instances their own semantic ids, drawing a negative pose again while it
  shows any of their pixels, and listing them as look-alikes in positive views.
- Result: handled in `homeseek.tools.render_detection_set`; how often a negative was drawn again
  is in each negative record (`rejected_before`), not committed.
- Later (final review, 2026-12-29): the same pairs were also in every episode of those homes
  without being listed, and could match the query. `Home` now takes them out of the world by
  default (`docs/decisions.md`); `render_detection_set` skips the ones taken out. The detection
  results of 2026-12-29 were rendered before this, with the scene pairs in place.

## 2026-12-29: first Kaggle detection run found no input

- Problem: the first T4 run of `kaggle/detection_run.py` stopped at once: it looked for
  `detection_set.tar` under `/kaggle/input`, but the file was not there by that name (Kaggle
  serves some uploaded archives unpacked).
- Tried: the script now also accepts the unpacked folder (finds `records.jsonl` and links its
  files into a writable folder).
- Result: fixed; the second run went through for both detectors.

## 2026-12-29: no code downloaded `semantics/objects.csv` (final review)

- Problem: `Home` reads HSSD main categories (doors, eyeglasses) from `semantics/objects.csv`,
  and so do the surface and episode tools, but `download_scenes` did not fetch it; the pilot copy
  on the laptop was fetched by hand in Task 1.
- Tried: `scene_files` now lists `semantics/objects.csv` with every scene, so `download_scenes`
  fetches it (`tests/test_hssd.py`).
- Result: fixed.

## 2026-12-29: removed doors kept phantom boxes (final review)

- Problem: `Home.obstacle_boxes()` returned the box a door had before it was taken out, so
  placements next to an open doorway were still tested against the missing door.
- Tried: `obstacle_boxes()` now returns only the boxes of objects in the world, keyed by
  instance index; `removed_instances()` lists what was taken out (doors and the scene's own
  eyeglasses). Callers (`make_episodes`, `contact_sheet`, the sim tests) use the dict.
- Result: fixed; the sim tests check that no removed instance has a box.

## 2026-12-29: one home has more navmesh with its objects than without (final review)

- Problem: in `results/02_glasses/navmesh_islands.json`, pilot home 107733912_175999623 has a
  largest island of 211.1 m2 with its objects (doors open) but only 37.9 m2 for the `no_objects`
  row, which was read as the bare floor plan; in every other home `no_objects` is the larger.
- Tried: the tool now also gives the median height of the largest island (`largest_z_m`) and
  the flat scene objects lying on the floor (`floor_objects`: box at most 5 cm high, top below
  10 cm, over 1 m2). Looked at the home's large flat instances by hand: floor tiles, decking and
  paving models.
- Result: explained, not a tool error. In that home most of the floor is scene objects: 11 flat
  floor objects whose boxes cover 305.5 m2 (boxes overlap, so this is an upper bound), so the
  stage alone has 37.9 m2 of floor. The largest island with objects lies at 0.12 m, on the
  ground floor (every home's largest island is between 0.08 and 0.18 m). `no_objects` is the
  stage alone, not a floor plan; the module docstring now says so.

## 2026-12-29: glasses placed inside sink basins (final review)

- Problem: a counter's support mesh holds the floor of its sink basin, and the footprint test
  (centre and corners over the surface at one height) accepted a pair lying in the basin
  (row 1, column 4 of `results/02_glasses/detection/examples.png`, rendered from the d7f7d47
  episodes).
- Tried: `sample_placement` rejects a spot where the same furniture's support surface rises more
  than 3 cm within 15 cm around the footprint, and tests the footprint's 3 x 3 grid instead of
  five points; `blocked_above` tests the corners too (`docs/decisions.md`).
- Result: fixed in the regenerated pilot set: 1415 sampled spots were rejected as in a recess,
  121 for an edge midpoint off the surface and 64 attempts for a surface over a corner
  (`rejected_total` in `results/02_glasses/episodes_summary.json`); every home still gave 20
  episodes. The detection examples figure is from before the fix and still shows the basin.

## 2026-12-29: no RTAB-Map build for the ROS environment

- Problem: `micromamba install -n ros ros-jazzy-rtabmap-ros` could not be solved: every build
  needs Python 3.14 and a newer `ros2-distro-mutex` than the environment's 0.19.
- Tried: a separate environment `rtabmap` (`docs/decisions.md`). Its nodes then failed to start,
  "libopenblas.so.0: cannot open shared object file"; installed `libopenblas` there.
- Result: fixed; `rtabmap` and `rgbd_sync` run and take images from the `ros` environment.

## 2026-12-29: colcon --symlink-install failed with setuptools 84

- Problem: building `homeseek_ros` stopped with "error: option --editable not recognized": colcon
  calls `setup.py develop --editable`, which this setuptools no longer has.
- Tried: `setuptools<80` in env `ros` (79.0.1).
- Result: fixed.

## 2026-12-29: RViz reports a GLSL link error for its map display

- Problem: during the memory check RViz logged "active samplers with a different type refer to
  the same texture image unit" for `rviz/glsl120/indexed_8bit_image` (the map shader, Mesa).
- Tried: nothing yet; the run only measured memory and nobody looked at the window.
- Result: open. Check that the map is drawn when the RViz view is set up.

## 2026-12-29: in env `ros`, pytest skips the whole `tests/` folder

- Problem: `python -m pytest -q` in env `ros` ran only the ROS tests and reported one skip. The
  `launch_testing` pytest plugin imports every test file while collecting, and the module-level
  `importorskip("habitat_sim")` of `tests/test_sim_home.py` escapes its `except Exception`, which
  skips the folder.
- Tried: with `-p no:launch_testing -p no:launch_testing_ros -p no:launch_ros` the same
  environment runs all of `tests/`.
- Result: not changed, the launch tests need the plugin. In env `ros` run the ROS tests
  (`colcon test`, or `pytest -m ros`, which live under `ros/src/homeseek_ros/test`); the other
  tests run in env `hab` and on the development machine. A ROS test placed in `tests/` would be
  skipped silently.

## 2026-12-29: the target could move in view of the camera

- Problem: found in review. The move trigger checked the new place's contact point on the
  support surface. The camera (1.25 m) looks almost along surfaces near 1.2 m, so rounding to a
  pixel moved the depth hit past the 0.15 m margin and a visible place read as hidden.
- Tried: check the middle of the pair's height instead; after the move, render, and put the pair
  back if it has any pixel.
- Result: fixed. `tests/test_geometry.py` has the grazing surface, `tests/test_sim_session.py`
  the taken-back move.
