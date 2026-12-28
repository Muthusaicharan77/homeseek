# homeseek, plan 1 of N: foundation and feasibility — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create the `homeseek` repo, measure on Kaggle whether Habitat-sim + HSSD, ROS 2 Jazzy and NavDP / X-NavDP work together on a T4, and build the pure-Python core (episodes, geometry, semantic memory, search logic, planner interface, metrics) that every later part uses.

**Architecture:** One Python package `homeseek` with no simulator or ROS imports in its core, so the same code runs inside the Habitat environment, inside ROS 2 nodes and in CI on the Pi. Simulator-, ROS- and model-specific code comes in later plans as thin wrappers around this core. Kaggle runs are started from the Pi with `scripts/kaggle_run.py` (copied from viewshift-policy), and their outputs go to `results/<nn_name>/`.

**Tech Stack:** Python (core ≥ 3.9, so that it imports in habitat-lab's Python and in ROS 2 Jazzy's 3.12), numpy, pytest, ruff, GitHub Actions; on Kaggle: conda/mamba, habitat-sim, habitat-lab, RoboStack `ros-jazzy-*`, PyTorch, Hugging Face Hub.

**Spec:** `docs/spec.md` (public copy written in Task 1). The approved original lives outside this repo; the executor gets its path in the dispatch.

**Plans after this one** (each written only after this plan's feasibility results are in, because they decide the bridge design, the camera and the GPU budget):
2. Habitat environment, HSSD episode generation (targets, distractors, moves), PPO training and the point-goal planner benchmark (experiment 1).
3. ROS 2 stack: bridge, SLAM, semantic-mapper node, search node, Nav2, safety stop.
4. Perception: SAM 3 or the fallback detector, image embeddings, generated appearance descriptions plus the author's sample check.
5. NavDP / X-NavDP as local planners.
6. People (Habitat 3.0 humanoids or the fallback).
7. Full evaluation, report, README, demo GIF, v1.0.
8. Stage B (gated).

## Global Constraints

- Repo `~/projects/homeseek`, public on GitHub as `Muthusaicharan77/homeseek`, licence MIT for own code. Push to `main` after each finished task. Never force-push.
- **No private or personal context anywhere in the repo**, including commits and the repo description. Describe it as a personal project.
- Repo description: "Simulation study: finding one described object in unmapped homes with a self-correcting semantic memory (Habitat, HSSD, ROS 2), comparing classic, RL and diffusion local planners".
- README claim wording: "simulation project; not deployed on a physical robot".
- `homeseek/` core modules import only the standard library and numpy. Code must run on Python 3.9 (`from __future__ import annotations`; no `match`, no runtime `X | Y` types).
- HSSD scenes, model weights (NavDP, X-NavDP, SAM 3) and any dataset are never committed. HSSD is CC BY-NC 4.0, NavDP code CC BY-NC-SA 4.0 (kept in its own folder if ever copied), X-NavDP code MIT.
- Secrets: the Hugging Face token is a Kaggle secret named `HF_TOKEN`, added by the author. Code never prints it.
- Every number in the README must come from a file in `results/`.
- Keep `docs/decisions.md` and `docs/problems.md` current (every problem, every attempted fix, every settled open item) in the same commit as the change.
- Kaggle: T4, ≤ 11 h per run, notebooks private and named `homeseek-<nn>-<name>`. GPU time is shared with viewshift-policy: no run in this plan needs more than 3 GPU-hours.

## Review Focus

1. Depth images with 0, NaN or values beyond the sensor's maximum range: back-projection must drop those pixels, not create points at the camera or at infinity.
2. Two look-alike objects of the same category close together, such as two backpacks 0.4 m apart with different appearance: the memory must keep two instances, not merge them.
3. A search with nothing in memory and no frontiers left must end as `FAILED`, not loop forever.
4. An episode file with a missing or unknown field must fail with an error naming the field and the line.
5. A planner goal at the robot's position, or directly behind it: the tracker must not divide by zero or spin forever.

---

### Task 1: Repo, public spec, CI and Kaggle runner

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `.gitignore`, `README.md` (stub), `homeseek/__init__.py`, `tests/__init__.py`, `tests/test_package.py`, `.github/workflows/ci.yml`, `docs/spec.md`, `docs/decisions.md`, `docs/problems.md`, `scripts/kaggle_run.py`

**Interfaces:**
- Produces: `homeseek.__version__ == "0.1.0"`; the pytest marker `sim` (Kaggle only); `scripts/kaggle_run.py --slug --cmd --input --no-gpu --dry-run` (same CLI as viewshift-policy).

- [ ] **Step 1: Write the failing test** in `tests/test_package.py`

```python
import homeseek

def test_version():
    assert homeseek.__version__ == "0.1.0"
```

- [ ] **Step 2: Run it to verify it fails**

Run: `cd ~/projects/homeseek && python -m pytest -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'homeseek'`.

- [ ] **Step 3: Create the package and project files**
  - `pyproject.toml`: following viewshift-policy's layout. Project name `homeseek`, version `0.1.0`, `requires-python = ">=3.9"`, dependency `numpy>=1.24`, extra `dev = ["pytest==9.2.0", "ruff==0.17.8"]`. pytest marker `sim: needs Habitat / ROS 2 / GPU (Kaggle only)` with `addopts = "-m 'not sim'"`. ruff line-length 100, `target-version = "py39"`.
  - `homeseek/__init__.py`: `__version__ = "0.1.0"`.
  - `.gitignore`: also ignores `data/`, `*.ckpt`, `*.pth`, `*.glb`, `.venv/`.
  - CI: copy viewshift-policy's workflow with a matrix `python-version: ["3.9", "3.12"]`. Install with `pip install -e ".[dev]"`, then `ruff check .` and `pytest -m "not sim" -v`.
  - `scripts/kaggle_run.py`: copy from `~/projects/viewshift-policy/scripts/kaggle_run.py`, with the URL set to `https://github.com/Muthusaicharan77/homeseek.git` and the clone path set to `/tmp/homeseek`. Install `.` without extras in the setup cell; each run's bash file installs what it needs.

- [ ] **Step 4: Write `docs/spec.md`**
  - Start from the original spec (path given in the dispatch) and keep the sections "What it is" through "Left to the builder".
  - **Remove** the "Why" section and all private context.
  - Replace "him" with "the author".
  - Check with a grep for the private terms given in the dispatch. Expected: no output.
  - `docs/decisions.md` lists the "Decided" items of the spec, dated, without the private reasons. `docs/problems.md` starts with a header and an empty list.

- [ ] **Step 5: Install and run the tests**

Run: `python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]" && .venv/bin/ruff check . && .venv/bin/pytest -q`
Expected: ruff `All checks passed!`, pytest `1 passed`.

- [ ] **Step 6: Commit, create the GitHub repo and push**

```bash
git init -b main && git add -A && git commit -m "Repo, public spec, CI, Kaggle runner"
gh repo create Muthusaicharan77/homeseek --public --source . --push \
  --description "Simulation study: finding one described object in unmapped homes with a self-correcting semantic memory (Habitat, HSSD, ROS 2), comparing classic, RL and diffusion local planners"
```
Then `gh run watch` until CI is green on both Python versions.

---

### Task 2: Feasibility run on Kaggle (who: the author for the secret and the HSSD terms)

Measures what the later plans depend on. It writes no product code and is judged by its report.

**Files:**
- Create: `scripts/00_feasibility.sh`, `homeseek/feasibility/__init__.py`, `homeseek/feasibility/habitat_probe.py`, `homeseek/feasibility/ros_probe.py`, `homeseek/feasibility/model_probe.py`, `results/00_feasibility/RUN.md`, `results/00_feasibility/metrics.json`
- Modify: `docs/problems.md`, `docs/decisions.md`

**Interfaces:**
- Produces: `results/00_feasibility/metrics.json` with these keys (later plans read them):
  - `habitat_version`
  - `hssd_scene_load_s`
  - `rgbd_fps_640x480`
  - `rgbd_fps_256x256`
  - `ros_env_python`
  - `habitat_env_python`
  - `bridge`: `"same_env"` or `"two_env_zmq"`
  - `bridge_depth_hz`
  - per model `navdp` / `xnavdp`:
    - `params_m`
    - `gpu_mem_infer_gb`
    - `infer_ms`
    - `train_step_mem_gb` (`navdp` only, one optimiser step at batch 8)
    - `ckpt_source`

- [ ] **Step 1 (who: the author):** Accept the HSSD terms at `huggingface.co/datasets/hssd/hssd-hab`. Create a read token and add it to Kaggle as the secret `HF_TOKEN`. The executor waits for the author's "done".
- [ ] **Step 2: Look up current install commands before pinning**
  - Read the habitat-sim and habitat-lab install docs and RoboStack's Jazzy docs, plus `InternRobotics/X-NavDP` on Hugging Face for its file list. Record versions, Python versions and checkpoint file names in `docs/decisions.md`.
  - If the NavDP pretrained checkpoint is in the X-NavDP repo, `ckpt_source` is that repo. If not, it is `"form-pending"` and only X-NavDP is probed.
- [ ] **Step 3: Write the three probes**
  - `habitat_probe.py`: loads one HSSD scene, renders RGB-D for 500 steps at each resolution, and prints JSON.
  - `ros_probe.py`: publishes 200 depth images of 256×256 as `sensor_msgs/Image` from the Habitat environment to a subscriber in the ROS 2 environment and prints the received rate. Try `same_env` first; if habitat-sim and `ros-jazzy-rclpy` can't share a conda environment, use two environments connected by ZeroMQ, record why in `docs/problems.md`, and set `bridge` to `"two_env_zmq"`.
  - `model_probe.py`: loads each available checkpoint and reports parameters, peak `torch.cuda.max_memory_allocated` over 50 inferences on a dummy RGB-D input of the model's expected size, and mean latency. For NavDP it also runs one backward pass and optimiser step at batch 8 and reports peak memory.

  Each probe ends by printing one JSON line, prefixed `METRICS `.
- [ ] **Step 4: Write `scripts/00_feasibility.sh`**
  - Creates the conda environments with mamba, downloads only the one smallest HSSD scene needed, runs the three probes, and merges the `METRICS` lines into `/kaggle/working/metrics.json`.
  - Downloads use the `HF_TOKEN` secret through `kaggle_secrets.UserSecretsClient`.
  - Fails with the last 60 log lines if any probe fails.
- [ ] **Step 5: Push and start the run**

Run: `git push && KAGGLE_USER=<user> python scripts/kaggle_run.py --slug homeseek-00-feasibility --cmd scripts/00_feasibility.sh`
Expected: the notebook finishes. On failure, fix the problem, log it in `docs/problems.md`, and re-run, at most 3 times. After 3 failures, stop and report to the author.
- [ ] **Step 6: Download outputs into `results/00_feasibility/`.** Write `RUN.md` with the Kaggle version URL, commit hash and a table of the metrics.
- [ ] **Step 7: Report to the author and record decisions**
  - Write the go / no-go lines into `docs/decisions.md`:
    - Habitat-sim: go if `rgbd_fps_256x256` ≥ 200.
    - Bridge: go if `bridge_depth_hz` ≥ 10.
    - Stage B: candidate if `train_step_mem_gb` ≤ 14.
  - Any "no-go" is reported to the author before plan 2 is written.
- [ ] **Step 8: Commit**: `git add -A && git commit -m "Feasibility run: Habitat + HSSD, ROS 2 bridge, NavDP / X-NavDP on T4" && git push`

---

### Task 3: Episode records

**Files:**
- Create: `homeseek/episode.py`, `tests/test_episode.py`, `tests/fixtures/episodes_ok.jsonl`

**Interfaces:**
- Produces:
  - `Pose2D(x: float, y: float, yaw: float)`, frozen dataclass.
  - `ObjectPlacement(instance_id: str, model_id: str, category: str, description: str, position: tuple[float, float, float], yaw: float)`
  - `MoveEvent(trigger: str, new_position: tuple[float, float, float], new_yaw: float)`, where `trigger` is `"after_first_seen"` or `"step:<int>"`.
  - `HumanSpec(human_id: str, waypoints: list[tuple[float, float]], speed: float)`
  - `Episode(episode_id: str, scene_id: str, split: str, start: Pose2D, query: str, target: ObjectPlacement, distractors: list[ObjectPlacement], move: MoveEvent | None, humans: list[HumanSpec], seed: int)`
  - `load_episodes(path) -> list[Episode]`
  - `save_episodes(path, episodes) -> None`
  - `EpisodeFormatError(ValueError)`

- [ ] **Step 1: Write the failing tests**

```python
def test_roundtrip(tmp_path):
    eps = load_episodes(FIX / "episodes_ok.jsonl")
    save_episodes(tmp_path / "e.jsonl", eps)
    assert load_episodes(tmp_path / "e.jsonl") == eps
    assert eps[0].target.category == "backpack" and eps[0].move.trigger == "after_first_seen"
    assert eps[1].move is None and eps[1].humans[0].speed == 1.0

def test_missing_field_names_field_and_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    lines = (FIX / "episodes_ok.jsonl").read_text().splitlines()
    d = json.loads(lines[1]); del d["query"]; lines[1] = json.dumps(d)
    p.write_text("\n".join(lines))
    with pytest.raises(EpisodeFormatError, match=r"line 2.*query"):
        load_episodes(p)

def test_unknown_field_rejected(tmp_path):
    ...  # same with an extra key "foo" -> match r"line 1.*foo"

def test_bad_trigger_and_split_rejected(tmp_path):
    ...  # trigger "sometimes" -> match "trigger"; split "dev" -> match "split" (allowed: train, val, test)

def test_target_must_differ_from_distractors(tmp_path):
    ...  # a distractor with the target's instance_id -> match "distractor"
```
The fixture has 2 episodes. Episode 1 has 2 backpack distractors and the move `after_first_seen`. Episode 2 has no move and one human with speed 1.0.

- [ ] **Step 2:** Run `pytest tests/test_episode.py -v`. Expected: FAIL, `ModuleNotFoundError`.
- [ ] **Step 3: Implement** with dataclasses and explicit field checking (no extra libraries). Line numbers are 1-based.
- [ ] **Step 4:** Run `pytest tests/test_episode.py -v`. Expected: 5 passed.
- [ ] **Step 5: Commit:** `git commit -am "Episode records with strict JSONL loading"` (add the new files first), then push.

---

### Task 4: Geometry: depth back-projection and frames

**Files:**
- Create: `homeseek/geometry.py`, `tests/test_geometry.py`

**Interfaces:**
- Produces:
  - `Intrinsics(fx: float, fy: float, cx: float, cy: float, width: int, height: int)`, plus `Intrinsics.from_hfov(hfov_deg: float, width: int, height: int)`.
  - `backproject(depth: np.ndarray, K: Intrinsics, max_range: float, stride: int = 1) -> tuple[np.ndarray, np.ndarray]`. Returns `(points_cam (N,3) float32, pixel_index (N,2) int)` in the camera frame (x right, y down, z forward). It drops pixels where depth is ≤ 0, NaN, inf or > `max_range`.
  - `cam_to_world(points_cam, T_world_cam: np.ndarray) -> np.ndarray`, with `T_world_cam` a 4×4 matrix.
  - `pose2d_to_matrix(p: Pose2D, z: float = 0.0) -> np.ndarray` (4×4, rotation about +z).
  - `world_to_robot_xy(p_world: np.ndarray, robot: Pose2D) -> np.ndarray`

- [ ] **Step 1: Write the failing tests**

```python
def test_center_pixel_goes_straight_ahead():
    K = Intrinsics.from_hfov(90, 5, 5)
    d = np.full((5, 5), 2.0, np.float32)
    pts, idx = backproject(d, K, max_range=5.0)
    c = pts[(idx[:, 0] == 2) & (idx[:, 1] == 2)][0]
    np.testing.assert_allclose(c, [0, 0, 2], atol=1e-6)

def test_invalid_depths_dropped():   # Review Focus 1
    d = np.array([[0, np.nan], [np.inf, 9.0]], np.float32)
    pts, _ = backproject(d, Intrinsics.from_hfov(90, 2, 2), max_range=5.0)
    assert pts.shape == (0, 3)

def test_hfov_90_edge_ray_is_45_degrees():
    ...  # width 101, pixel (row 50, col 100) at depth 1 -> x == pytest.approx(1.0, abs=0.02)

def test_world_robot_roundtrip():
    r = Pose2D(1.0, 2.0, np.pi / 2)
    np.testing.assert_allclose(world_to_robot_xy(np.array([1.0, 3.0]), r), [1.0, 0.0], atol=1e-9)
```

- [ ] **Step 2:** Run `pytest tests/test_geometry.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with vectorised numpy, `fx = (width / 2) / tan(hfov / 2)`, and the principal point at `((width - 1) / 2, (height - 1) / 2)`.
- [ ] **Step 4:** Run `pytest tests/test_geometry.py -v`. Expected: 4 passed.
- [ ] **Step 5: Commit and push** ("Depth back-projection and frame transforms").

---

### Task 5: Semantic memory with instances and correction

**Files:**
- Create: `homeseek/memory.py`, `tests/test_memory.py`

**Interfaces:**
- Consumes: none (positions are world-frame `np.ndarray` of shape (3,)).
- Produces:
  - `Detection(category: str, position: np.ndarray, embedding: np.ndarray, score: float, t: float)`. The embedding is L2-normalised by the caller.
  - `Instance(instance_id: int, category: str, position: np.ndarray, embedding: np.ndarray, n_obs: int, last_seen: float, confidence: float, stale: bool)`
  - `MemoryConfig(assoc_dist: float = 0.5, assoc_sim: float = 0.8, miss_decay: float = 0.5, stale_below: float = 0.2)`
  - `SemanticMemory(cfg)` with:
    - `.add(det) -> int` (returns the instance id)
    - `.instances() -> list[Instance]`
    - `.rank(query_emb: np.ndarray, category: str | None = None) -> list[tuple[int, float]]`: best first, cosine similarity, stale instances excluded
    - `.report_missing(instance_id: int, t: float) -> None`
    - `.get(instance_id) -> Instance`

- [ ] **Step 1: Write the failing tests**

```python
def test_same_object_seen_twice_is_one_instance():
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [1, 0, 0], E_BLUE, t=0))
    b = m.add(det("backpack", [1.2, 0, 0], E_BLUE, t=1))
    assert a == b and m.get(a).n_obs == 2
    np.testing.assert_allclose(m.get(a).position, [1.1, 0, 0])  # running mean

def test_lookalikes_close_together_stay_separate():   # Review Focus 2
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [1.0, 0, 0], E_BLUE, t=0))
    b = m.add(det("backpack", [1.4, 0, 0], E_BLACK, t=0))   # cos(E_BLUE, E_BLACK) = 0.5
    assert a != b and len(m.instances()) == 2

def test_rank_prefers_matching_appearance():
    ...  # query E_BLUE -> first id is the blue instance

def test_missing_twice_makes_stale_and_unranked():
    ...  # confidence 1.0 -> 0.5 -> 0.25 (not stale) -> 0.125 (stale); rank() no longer lists it

def test_seen_elsewhere_after_missing_is_new_top_ranked_instance():
    ...  # report_missing once (old confidence 0.5), then add the same appearance at [4, 0, 0]
         # -> a new instance id with confidence 1.0, ranked above the old one
```
`det()` and the unit embeddings `E_BLUE` and `E_BLACK`, with cosine 0.5, are test helpers in the same file.

- [ ] **Step 2:** Run `pytest tests/test_memory.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Association: match a detection to an existing instance only when the category is equal, the distance is ≤ `assoc_dist`, cosine similarity is ≥ `assoc_sim` and the instance is not stale. Pick the closest match.
  - On a match: update position and embedding as running means (re-normalise the embedding), increase `n_obs`, set `confidence` to 1.0.
  - `report_missing`: `confidence *= miss_decay`, and `stale = confidence < stale_below`.
- [ ] **Step 4:** Run `pytest tests/test_memory.py -v`. Expected: 5 passed.
- [ ] **Step 5: Commit and push** ("Semantic memory: instances, ranking, missing-object correction").

---

### Task 6: Search logic (state machine)

**Files:**
- Create: `homeseek/search.py`, `tests/test_search.py`

**Interfaces:**
- Consumes: `SemanticMemory`, `Instance` (Task 5); `Pose2D` (Task 3).
- Produces:
  - `Frontier(position: np.ndarray, value: float)`, where `value` is the semantic similarity of nearby observations to the query, in [0, 1].
  - `SearchConfig(match_threshold: float = 0.75, verify_threshold: float = 0.8, verify_radius: float = 1.0, w_value: float = 1.0, w_dist: float = 0.2, max_candidate_visits: int = 3)`
  - `State` enum: `EXPLORE`, `GOTO_CANDIDATE`, `VERIFY`, `DONE`, `FAILED`
  - `Searcher(memory, query_emb, category, cfg)`
  - `.step(robot: Pose2D, frontiers: list[Frontier], at_goal: bool, verify_score: float | None, t: float) -> tuple[State, np.ndarray | None]` returns the state and the current goal (world xy).
  - `.candidate_id: int | None`

  Here `verify_score` is the similarity between a close-up crop and the query, given when the robot is at a candidate.

- [ ] **Step 1: Write the failing tests**

```python
def test_explores_best_frontier_when_memory_empty():
    s = Searcher(SemanticMemory(MemoryConfig()), E_BLUE, "backpack", SearchConfig())
    st, goal = s.step(Pose2D(0, 0, 0), [Frontier(np.array([5., 0, 0]), 0.1),
                                       Frontier(np.array([6., 0, 0]), 0.9)], False, None, 0)
    assert st is State.EXPLORE and goal[0] == 6.0

def test_no_memory_no_frontiers_fails():   # Review Focus 3
    ...  # step(..., frontiers=[]) -> State.FAILED, goal None

def test_goes_to_matching_candidate_then_done_on_verify():
    ...  # memory has blue backpack (sim 1.0 >= 0.75) -> GOTO_CANDIDATE; at_goal -> VERIFY;
         # verify_score 0.9 -> DONE

def test_distractor_rejected_on_verify_and_search_resumes():
    ...  # candidate verify_score 0.4 -> report_missing is not called for appearance mismatch;
         # candidate is excluded and state returns to EXPLORE or the next candidate

def test_moved_target_marked_missing_and_search_resumes():
    ...  # at candidate, verify_score None (nothing seen within verify_radius) -> memory.report_missing
         # called; after reaching stale the searcher no longer picks it; state EXPLORE

def test_gives_up_on_candidate_after_max_visits():
    ...  # 3 failed visits to the same id -> never chosen again
```

- [ ] **Step 2:** Run `pytest tests/test_search.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Frontier score: `w_value * value - w_dist * distance`.
  - A candidate is the top entry of `memory.rank(query, category)` with similarity ≥ `match_threshold`, not excluded and not over `max_candidate_visits`.
  - VERIFY outcomes:
    - `verify_score` ≥ `verify_threshold` → DONE.
    - `verify_score` given but below the threshold → a distractor: exclude it and go on.
    - `verify_score` None → missing: call `report_missing` and go on.
- [ ] **Step 4:** Run `pytest tests/test_search.py -v`. Expected: 6 passed.
- [ ] **Step 5: Commit and push** ("Search state machine: explore, candidate, verify, correction").

---

### Task 7: Local planner interface and trajectory tracker

**Files:**
- Create: `homeseek/planners/__init__.py`, `homeseek/planners/base.py`, `homeseek/planners/tracker.py`, `tests/test_tracker.py`

**Interfaces:**
- Produces:
  - `Observation(rgb: np.ndarray | None, depth: np.ndarray, K: Intrinsics, robot: Pose2D, t: float)`
  - `Command(v: float, w: float)`
  - `Trajectory(points_robot: np.ndarray)`: (N,2) waypoints in the robot frame
  - `LocalPlanner` protocol with `reset(goal_world_xy: np.ndarray) -> None` and `act(obs: Observation) -> Command | Trajectory`
  - `PurePursuit(lookahead: float = 0.5, v_max: float = 0.5, w_max: float = 1.5, goal_tol: float = 0.2)` with `.command(traj: Trajectory) -> Command`

- [ ] **Step 1: Write the failing tests**

```python
def test_straight_line_drives_forward():
    c = PurePursuit().command(Trajectory(np.array([[0.5, 0], [1.0, 0]])))
    assert c.v == pytest.approx(0.5) and c.w == pytest.approx(0.0)

def test_goal_at_robot_stops():          # Review Focus 5
    c = PurePursuit().command(Trajectory(np.array([[0.0, 0.0]])))
    assert c == Command(0.0, 0.0)

def test_goal_behind_turns_in_place_bounded():   # Review Focus 5
    c = PurePursuit().command(Trajectory(np.array([[-1.0, 0.0]])))
    assert c.v == 0.0 and abs(c.w) == pytest.approx(1.5)

def test_empty_trajectory_stops():
    ...  # zero points -> Command(0, 0)

def test_angular_speed_clipped():
    ...  # sharp left point [0.1, 0.5] -> |w| <= 1.5
```

- [ ] **Step 2:** Run `pytest tests/test_tracker.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Lookahead point: the first waypoint at distance ≥ `lookahead`, otherwise the last waypoint.
  - Curvature: `2*y/L²`.
  - Turn in place (`v = 0`, `w = ±w_max`) when the target's bearing exceeds 90°.
  - Stop when the last waypoint is within `goal_tol`.
- [ ] **Step 4:** Run `pytest tests/test_tracker.py -v`. Expected: 5 passed.
- [ ] **Step 5: Commit and push** ("Local planner interface and pure-pursuit tracker").

---

### Task 8: Metrics and statistics

**Files:**
- Create: `homeseek/metrics.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]` (copied from viewshift-policy `viewshift/stats.py`, with its tests)
  - `spl(success: bool, shortest: float, taken: float) -> float`
  - `EpisodeResult(episode_id: str, planner: str, success: bool, wrong_instance: bool, shortest_path: float, path_length: float, collisions: int, moved: bool, recovered: bool | None, min_person_dist: float | None, time_s: float)`
  - `summarize(results: list[EpisodeResult]) -> dict` with keys:
    - `n`
    - `success`, `success_lo`, `success_hi`
    - `spl`
    - `wrong_instance_rate`
    - `recovery_rate` (over episodes with `moved`; `None` if there are none)
    - `collisions_per_ep`
    - `min_person_dist_p5` (5th percentile; `None` if there are no people)

- [ ] **Step 1: Write the failing tests**

```python
def test_spl():
    assert spl(True, 4.0, 5.0) == pytest.approx(0.8)
    assert spl(True, 4.0, 3.0) == pytest.approx(1.0)   # shorter than shortest: capped
    assert spl(False, 4.0, 5.0) == 0.0
    assert spl(True, 0.0, 0.0) == 1.0                  # start at goal

def test_wilson_matches_viewshift_values():
    ...  # wilson(0, 10)[0] == 0.0, wilson(10, 10)[1] == 1.0, wilson(5, 10) ≈ (0.2366, 0.7634)

def test_summarize_rates():
    ...  # 4 results: 2 success, 1 wrong_instance, 2 moved of which 1 recovered
         # -> success 0.5, wrong_instance_rate 0.25, recovery_rate 0.5, min_person_dist_p5 None

def test_summarize_empty_raises():
    ...  # ValueError("no episodes")
```

- [ ] **Step 2:** Run `pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with numpy (`np.percentile` for p5).
- [ ] **Step 4:** Run `pytest -v` (the whole suite) and `ruff check .`. Expected: all pass, ruff clean.
- [ ] **Step 5: Commit, push, and confirm CI is green on 3.9 and 3.12** ("Metrics: SPL, Wilson, wrong-instance and recovery rates").

---

## Done for plan 1

- CI green on `main` for Python 3.9 and 3.12.
- `results/00_feasibility/` holds `RUN.md` and `metrics.json`, and `docs/decisions.md` holds the go / no-go lines.
- The author has seen the feasibility report. Plan 2 is written from it.
