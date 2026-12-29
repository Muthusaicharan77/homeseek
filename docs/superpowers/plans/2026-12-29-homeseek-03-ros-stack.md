# homeseek, plan 3 of N: the ROS 2 stack on the laptop, with RViz — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the whole search as a ROS 2 Jazzy system on the laptop: a lockstep Habitat bridge, RGB-D SLAM (or ground-truth pose), a semantic-mapper node serving the plan 1 memory, a search node, Nav2 MPPI behind a safety stop, an episode runner that scores against plan 2's episodes, and an RViz view the author can watch.

**Architecture:** Two processes joined by a lockstep ZeroMQ REQ/REP socket (`tcp://127.0.0.1:5560`): a sim server in env `hab` (Python 3.9, habitat-sim) that steps the robot and renders, and the ROS side in env `ros` (Python 3.12, Jazzy). The ROS side is a colcon workspace in `ros/src/` with three packages: `homeseek_msgs` (messages and services), `homeseek_description` (URDF) and `homeseek_ros` (nodes, launch, config, RViz). Every node is a thin wrapper over a pure numpy module in `homeseek/` (Python 3.9-compatible, tested in CI without ROS), so the nodes are real, separate and replaceable (spec anti-goal) and the plan 4–6 planners can reuse the same cores. Perception in this plan is a **labelled oracle** (detections from Habitat's semantic image); plan 5 replaces it with the detector without touching the mapper or the search node.

**Tech Stack:** Python 3.9 core (numpy), habitat-sim 0.3.3 (env `hab`), ROS 2 Jazzy from RoboStack (env `ros`: rclpy, Nav2 1.3.13 with `nav2_mppi_controller`, `rtabmap_ros` 0.23.13 to be installed, rviz2, robot_state_publisher, xacro, cv_bridge, vision_msgs, launch_testing, rosbag2 mcap), pyzmq.

**Spec:** `docs/spec.md` (sections "The system", "Robot and camera", "Anti-goals", "Evaluation" experiment 4). Plan 2's results this plan depends on: `data/episodes/pilot.jsonl` (200 episodes), `data/glasses/catalog.json`, `homeseek/sim/home.py`.

**Where things run:** the laptop over `ssh -o BatchMode=yes muthu@100.94.194.109` (repo `/mnt/work/homeseek`, `git pull` first; `MAMBA_ROOT_PREFIX=/mnt/work/mamba /mnt/work/bin/micromamba run -n hab|ros`; data `/mnt/work/data`, logs `/mnt/work/logs`; no sudo; 5.8 GB RAM). Code is written on the Pi checkout, pushed, pulled on the laptop. RViz runs on the laptop's own display; GIFs and screenshots are how the Pi side sees it. No Kaggle in this plan.

**Plans after this one:** 4 PPO + point-goal benchmark (Kaggle), 5 perception in the loop, 6 NavDP / X-NavDP, 7 people, 8 full evaluation and v1.0, 9 stage B (gated).

## Global Constraints

- All of plan 2's Global Constraints hold (repo, push after each task, no AI attribution in commits, no personal context, core modules numpy-only and Python 3.9, lazy heavy imports, never commit HSSD data / meshes / weights / large renders, REP-103 world frame through the `homeseek.geometry` helpers only, every doc number from a file in `results/`, `docs/decisions.md` and `docs/problems.md` kept current, `sim` marker).
- New marker `ros`: tests that need `rclpy` skip when it is missing; CI runs neither `sim` nor `ros`. ROS-side tests run on the laptop with `colcon test` or `pytest -m ros` in env `ros`.
- ROS nodes in `ros/src/homeseek_ros/homeseek_ros/` hold no algorithm: parsing messages, calling a core module, publishing. Any logic with a branch worth testing lives in `homeseek/`.
- Everything runs on sim time (`use_sim_time: true` for every node, Nav2 and RTAB-Map). `/clock` comes only from the bridge and never goes backwards, also across episode resets.
- Lockstep: the sim advances only when the bridge asks; one step is `dt = 0.1 s` sim time; the bridge publishes the step's sensors, then waits for the next control period. No wall-clock sleeps in the control path.
- Robot (spec): differential drive, footprint radius 0.25 m, camera 1.25 m above the floor, HFOV 79°, pitch −20°, 640x480 RGB-D. Limits `V_MAX = 0.5 m/s`, `W_MAX = 1.5 rad/s`.
- Success (spec): stop within 1.0 m horizontal of the target with the target in the final view (≥ 40 target pixels, `homeseek.sim.visibility.MIN_PX`); stopping at a distractor is a wrong-instance failure.
- Frames: `map` → `odom` → `base_link` → `camera_link` → `camera_color_optical_frame`. In GT mode `map` = world. Message frames follow REP-105 / REP-103.
- Plan 3 runs only **train and val** episodes. Test homes stay untouched until plan 8.
- Oracle detections are labelled `oracle` in every message, log and results file; no number from them is reported as perception performance.

## Review Focus

1. The camera pose ROS publishes differs from the one Habitat renders from (URDF pitch sign, optical-frame axes, mast height): a point back-projected from a ROS depth image through `/tf` must land where Habitat put it. Test in Task 3: URDF `map→camera_color_optical_frame` equals `Home.camera_matrix(pose)` (after the optical rotation) to 1e-6 for 5 poses; a glasses position recovered from depth + tf within 0.05 m (Task 6).
2. Low obstacles within about 1.0 m in front of the robot are below the camera's view (lower image edge about 51° down): the costmap and safety stop must remember what was seen. Test in Task 5: an obstacle seen at 1.5 m and then out of view at 0.4 m still stops the robot.
3. Time on reset: a new episode must not send `/clock` back to 0 (tf buffers and Nav2 reject old stamps). Test in Task 3: clock strictly increasing over two resets; Task 7 runs back-to-back episodes without restarting nodes.
4. A goal that is on furniture, inside an inflated cell or in unknown space (memory instance on a table; frontier at a wall): the search must send a free approach pose or report `goal_failed`, never hang. Test in Task 7: an object on a table yields an approach goal ≥ 0.25 m clear of occupied cells within 0.9 m of the object; an unreachable goal turns into `goal_failed` within 30 s sim time.
5. Leakage between episodes (old map, old memory instances, old costmap obstacles, old move trigger state): Test in Task 7: after reset, the memory is empty, `/map` has no occupied cells outside the new start's view, and costmaps are cleared; two runs of the same episode give the same outcome in GT mode.

---

### Task 1: Laptop toolchain, ROS workspace, messages and robot description

**Files:**
- Create: `ros/src/homeseek_msgs/{package.xml, CMakeLists.txt, msg/ObjectDetection.msg, msg/ObjectDetectionArray.msg, msg/MemoryInstance.msg, msg/MemoryInstanceArray.msg, srv/RankInstances.srv, srv/GetInstance.srv, srv/ReportInstance.srv, srv/GetCorrections.srv, srv/ResetEpisode.srv, srv/StartSearch.srv}`
- Create: `ros/src/homeseek_description/{package.xml, CMakeLists.txt, urdf/homeseek.urdf.xacro}`
- Create: `ros/src/homeseek_ros/{package.xml, setup.py, setup.cfg, resource/homeseek_ros, homeseek_ros/__init__.py}`, `scripts/ros_env.sh` (sources the env and `ros/install/setup.bash`, sets `PYTHONPATH` to the repo root so nodes import `homeseek`)
- Modify: `homeseek/geometry.py` (add `camera_pose_matrix`), `homeseek/sim/home.py` (`Home.camera_matrix` calls it with its floor height), `docs/laptop_setup.md` (install and build section), `.gitignore` (`ros/build ros/install ros/log`), `pyproject.toml` (marker `ros`)
- Test: `ros/src/homeseek_ros/test/test_description.py` (`ros`)

**Interfaces:**
- Produces `camera_pose_matrix(pose: Pose2D, height: float, pitch_deg: float, floor_z: float = 0.0) -> np.ndarray` in `homeseek/geometry.py`: the body of today's `Home.camera_matrix` moved out unchanged (4x4 camera-to-world, optical axes), so ROS-side tests need no Habitat; its existing sim test keeps passing.
- Produces messages (all with `std_msgs/Header header` where stamped):
  - `ObjectDetection`: `string category, string source  # "oracle" | detector name, geometry_msgs/Point position  # map frame, float32[] embedding, float32 score, int32 pixels`.
  - `ObjectDetectionArray`: `Header header, ObjectDetection[] detections`.
  - `MemoryInstance`: `int32 instance_id, string category, geometry_msgs/Point position, float32[] embedding, int32 n_obs, float64 last_seen, float32 confidence, bool stale, bool distractor, float64 last_missed  # -1 if never`.
  - `RankInstances.srv`: `float32[] query_embedding, string category, bool exclude_missed, bool exclude_distractors --- int32[] ids, float32[] scores`. `GetInstance.srv`: `int32 instance_id --- bool found, MemoryInstance instance`. `ReportInstance.srv`: `int32 instance_id, string kind  # "missing" | "distractor", float64 t --- bool ok`. `GetCorrections.srv`: `--- string json`. `ResetEpisode.srv`: `string episode_id --- bool ok, string message`. `StartSearch.srv`: `string query --- bool ok`.
  - URDF: `base_link` (cylinder r 0.25, height 0.3, origin on the floor), fixed `camera_link` at `(0, 0, 1.25)` pitched **+0.349 rad about y** (REP-103: positive pitch tilts x down), fixed `camera_color_optical_frame` with the standard optical rotation (rpy `-pi/2, 0, -pi/2`). `camera_depth_optical_frame` = color (aligned depth).
- [ ] **Step 1: Install** into env `ros` on the laptop: `ros-jazzy-rtabmap-ros` (robostack-jazzy, 0.23.13 or the current build) and `ros-jazzy-depthimage-to-laserscan` (only if Task 4 needs it; install now to settle the RAM check). Record versions and the solver output summary in `docs/laptop_setup.md`.
- [ ] **Step 2: Write the failing test** `test_description.py`: xacro → URDF parses; the chain `base_link→camera_color_optical_frame` composed from the URDF joints composed with `pose2d_to_matrix(pose)` equals `camera_pose_matrix(pose, 1.25, -20.0)` to 1e-6 for 5 poses (no Habitat needed).
- [ ] **Step 3: Implement** the three packages; `colcon build --symlink-install` in env `ros` from `ros/`; `ros2 interface show homeseek_msgs/srv/RankInstances` prints the fields.
- [ ] **Step 4: RAM budget**: start `rtabmap` (rgbd, no input) + Nav2 bringup with an empty map + rviz2 together for 60 s and record the peak RSS of each with `ps` in `results/03_ros/ram_budget.json`. If the total with the sim server (≈ 1 GB, from plan 2 logs) exceeds 5.0 GB, note in `docs/problems.md` and plan headless runs (no RViz) for batch evaluation.
- [ ] **Step 5: Run** `colcon test --packages-select homeseek_ros` and the Pi suite; pass. **Commit** `feat: ROS workspace, homeseek messages and robot description` and push.

### Task 2: Sim server, bridge protocol, motion and the move trigger

**Files:**
- Create: `homeseek/bridge_protocol.py`, `homeseek/motion.py`, `homeseek/move_trigger.py`, `homeseek/sim/server.py`
- Modify: `homeseek/sim/home.py` (add `try_step`)
- Test: `tests/test_bridge_protocol.py`, `tests/test_motion.py`, `tests/test_move_trigger.py`, `tests/test_sim_server.py` (`sim`)

**Interfaces:**
- Consumes: `Home`, `Episode`, `load_episodes`, `load_catalog`, `homeseek.sim.visibility.pixels_from`.
- Produces:
  - `encode(kind: str, meta: dict, arrays: dict[str, np.ndarray]) -> list[bytes]` and `decode(frames: list[bytes]) -> tuple[str, dict, dict[str, np.ndarray]]`: frame 0 JSON `{"kind", "meta", "arrays": {name: [dtype, shape]}}`, then one raw buffer per array in key order. Kinds: `reset` (meta `episode_id`, `odom_noise: bool`, `seed`), `step` (meta `v`, `w`), `info`, `close`; reply kind `obs` (meta `t`, `gt_pose [x,y,yaw]`, `odom_pose [x,y,yaw]`, `collided: bool`, `moved: bool`, `target_px: int`, `episode_id`; arrays `rgb` uint8 (480,640,3), `depth` float32 (480,640), `semantic` int32 (480,640)) or `error` (meta `message`).
  - `integrate(pose: Pose2D, v: float, w: float, dt: float) -> Pose2D` (exact unicycle arc; straight line when `|w| < 1e-9`); `clip_command(cmd: Command) -> Command` to `V_MAX = 0.5`, `W_MAX = 1.5` (constants in `homeseek/motion.py`); `OdomNoise(seed, sigma_v_frac=0.02, sigma_w_frac=0.02, sigma_w_abs=0.002).apply(v, w) -> (v, w)` — odometry integrates the noisy velocities, the robot moves with the true ones.
  - `MoveTrigger(min_px=40, gone_steps=20)`; `.update(target_px: int, new_place_in_view: bool) -> bool`: first seen when `target_px >= min_px`; after that, returns True exactly once, on the first step where the target has had 0 px for `gone_steps` consecutive steps **and** the new place is not in view. Record in `docs/decisions.md`: "first seen" = first frame with ≥ 40 target pixels; the move waits 2 s (20 steps) out of sight so it never happens on camera.
  - `Home.try_step(pose: Pose2D, target: Pose2D) -> tuple[Pose2D, bool]`: `pathfinder.try_step` on the navmesh from `pose` to `target` xy, keeps the target yaw; `collided = |desired − actual| > 0.01 m`.
  - `homeseek/sim/server.py`: `python -m homeseek.sim.server --data /mnt/work/data --episodes data/episodes/pilot.jsonl --bind tcp://127.0.0.1:5560`. On `reset`: load the episode's home (reuse the `Home` when the scene is unchanged, remove the previous episode's objects), place target and distractors, start pose from the episode, `t` continues from the last episode (never resets). On `step`: clip, apply motion via `try_step`, update odometry (noisy if enabled), render, compute `target_px` from the semantic image, feed `MoveTrigger` (new place in view = `pixels_from` at the new position > 0 from the current pose, or `in_view` of the new position from depth when cheaper), apply the move when it fires. Logs one JSON line per episode to `/mnt/work/logs/sim_server.jsonl`.
- [ ] **Step 1: Write the failing tests**: protocol round trip of all kinds with three dtypes and an empty array dict; `integrate` for straight, pure rotation and a quarter circle (radius v/w); `clip_command` at both limits; `OdomNoise` with zero sigmas is identity and with seed is repeatable; `MoveTrigger`: never fires before first seen, fires on step 20 of absence (not 19), not while the new place is in view, never twice, re-sighting resets the absence count. Sim test: reset to a moved pilot episode, step a scripted path that sees the target and turns away, the move fires once, `t` keeps increasing across a second reset, a step into a wall reports `collided`.
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement**. **Step 4: Run** the suite (Pi) and sim tests (laptop); measure steps per second for `step` with rendering over 500 steps and write `results/03_ros/sim_server_speed.json`.
- [ ] **Step 5: Commit** `feat: lockstep sim server, motion model and move trigger` and push.

### Task 3: Bridge node: topics, tf, clock and camera info

**Files:**
- Create: `ros/src/homeseek_ros/homeseek_ros/bridge_node.py`, `ros/src/homeseek_ros/launch/sim.launch.py`, `ros/src/homeseek_ros/config/bridge.yaml`
- Create: `homeseek/ros_convert.py` (pure: pose and intrinsics to plain dicts/arrays the node copies into messages)
- Test: `tests/test_ros_convert.py`, `ros/src/homeseek_ros/test/test_bridge_launch.py` (`ros`, launch_testing)

**Interfaces:**
- Consumes: the Task 2 protocol and server; URDF from Task 1.
- Produces:
  - `bridge_node` publishes per step: `/clock` (rosgraph_msgs/Clock), `/camera/color/image_raw` (rgb8), `/camera/depth/image_raw` (32FC1, metres, frame `camera_color_optical_frame`), `/camera/color/camera_info` and `/camera/depth/camera_info` (K from `Intrinsics.from_hfov(640, 480, 79)`), `/odom` (nav_msgs/Odometry, `odom→base_link`, from `odom_pose`; z = the navmesh floor height under the robot, 0 on a ground floor, so the tf camera equals `camera_matrix`), tf `odom→base_link`; in GT mode also tf `map→odom` identity and `/ground_truth/pose`. It subscribes to `/cmd_vel` (geometry_msgs/Twist; zero if none received in the last 0.5 s sim time) and steps the server at 10 Hz sim time. Services: `/bridge/reset_episode` (`ResetEpisode`). Topic `/episode/state` (std_msgs/String JSON: `episode_id, t, collided, moved, target_px`). Parameters: `pose_source: gt|slam`, `odom_noise: bool`, `server: tcp://127.0.0.1:5560`.
  - `pose_to_tf(pose: Pose2D) -> (translation (3,), quaternion xyzw (4,))`, `camera_info_dict(K: Intrinsics) -> dict`.
  - `sim.launch.py`: robot_state_publisher with the URDF + bridge_node; argument `pose_source`.
- [ ] **Step 1: Write the failing tests**: `pose_to_tf` for yaw 0, π/2, −π; `camera_info_dict` gives fx = fy = 320 / tan(39.5°) and centre (319.5, 239.5) (match the `Intrinsics` convention already in `homeseek.geometry`). Launch test (laptop): with the server running on a pilot val episode, within 20 s wall time the node publishes ≥ 10 images and odom messages; `/clock` is strictly increasing across two `reset_episode` calls (Review Focus 3); tf `map→camera_color_optical_frame` at the stamped time equals `Home.camera_matrix(gt_pose)` composed with the optical rotation to 1e-6 for 5 poses (Review Focus 1).
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement**. **Step 4: Run** both test sets.
- [ ] **Step 5: Record** a 30 s mcap bag of the bridge driving a scripted circle to `/mnt/work/data/bags/` (not committed) and write `results/03_ros/bridge_rates.json` (topic rates in sim and wall time). **Commit** `feat: Habitat bridge node with lockstep clock, tf and camera topics` and push.

### Task 4: Mapping: RTAB-Map, ground-truth grid mapper and frontiers

**Files:**
- Create: `homeseek/occupancy.py`, `homeseek/frontiers.py`, `ros/src/homeseek_ros/homeseek_ros/grid_mapper_node.py`, `ros/src/homeseek_ros/config/rtabmap.yaml`, `ros/src/homeseek_ros/launch/mapping.launch.py`, `homeseek/tools/map_vs_navmesh.py`
- Create (output): `results/03_ros/mapping.json`, `results/03_ros/map_example.png`
- Test: `tests/test_occupancy.py`, `tests/test_frontiers.py`

**Interfaces:**
- Consumes: depth, camera info, tf from Task 3; `homeseek.geometry.backproject`, `cam_to_world`; `Home.navmesh_map`.
- Produces:
  - `GridMapper(resolution=0.05, size_m=30.0, z_min=0.05, z_max=1.6, range_max=4.0, l_occ=0.85, l_free=-0.4, l_clamp=5.0)`; `.integrate(depth, K, T_world_cam, robot_xy)`: back-project (every 4th pixel), points with z in `[z_min, z_max]` and range ≤ `range_max` mark occupied, rays to them (2D Bresenham from the camera xy) mark free, floor points (z < `z_min`) mark free; `.grid() -> np.ndarray int8` in ROS convention (−1 unknown, 0 free, 100 occupied; threshold log-odds > 0.5 occupied, < −0.5 free); `.origin` (x, y) of cell (0, 0); `.reset(center_xy)`.
  - `find_frontiers(grid, resolution, origin, robot_xy, min_size_m=0.5) -> list[Frontier]`: free cells 4-adjacent to unknown, 8-connected clusters with ≥ `min_size_m / resolution` cells, position = the cluster cell nearest its centroid, `value = 0.0` (plan 5 fills semantic value). Sorted by distance from `robot_xy`.
  - `grid_mapper_node` (GT mode): publishes `/map` (OccupancyGrid, frame `map`) at 1 Hz sim time and `/frontiers` (visualization_msgs/MarkerArray); service `/grid_mapper/reset` (std_srvs/Trigger).
  - RTAB-Map (SLAM mode) via `rtabmap_slam/rtabmap` with `subscribe_rgbd`, `rtabmap_sync/rgbd_sync`, params `Reg/Force3DoF true`, `Grid/FromDepth true`, `Grid/CellSize 0.05`, `Grid/RangeMax 4.0`, `Grid/MaxObstacleHeight 1.6`, `Grid/MinGroundHeight 0.05`, `RGBD/LinearUpdate 0.1`, `Mem/IncrementalMemory true`, odometry from `/odom` (wheel), publishing `/map` and tf `map→odom`. A frontiers-only node (`grid_mapper_node` with `mode:=frontiers_only`) reads `/map` and publishes `/frontiers` in SLAM mode. Reset via `/rtabmap/reset`.
  - `map_vs_navmesh(grid, origin, resolution, navmesh_map) -> dict`: over cells known in the grid, agreement of free/occupied with the navmesh (navigable = free), plus coverage.
- [ ] **Step 1: Write the failing tests**: `GridMapper` on a synthetic depth image of a wall at 2 m (straight ahead, camera at the spec pose) marks the wall cells occupied at the right x within one cell and the cells in between free; points above 1.6 m and beyond 4 m are ignored; `reset` empties the grid. `find_frontiers` on a hand-drawn grid returns 2 clusters, drops a 3-cell cluster, sorts by distance.
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement** the cores, the node and the RTAB-Map config.
- [ ] **Step 4: Compare** on 3 val/train homes: drive the same scripted 120 s tour in GT mode and in SLAM mode (noisy odom); write `results/03_ros/mapping.json` (per home and mode: agreement with the navmesh on known cells, coverage, SLAM mode's final pose error vs GT, RTAB-Map loop closures) and `map_example.png` (GT grid, SLAM grid, navmesh side by side, ≤ 1 MB). If SLAM-mode final pose error > 0.3 m on a 120 s tour, record it in `docs/problems.md`; it does not block (the experiment-4 ablation reports it).
- [ ] **Step 5: Commit** `feat: occupancy mapping (GT grid and RTAB-Map) and frontiers` and push.

### Task 5: Nav2 MPPI and the safety stop

**Files:**
- Create: `homeseek/safety.py`, `ros/src/homeseek_ros/homeseek_ros/safety_stop_node.py`, `ros/src/homeseek_ros/config/nav2.yaml`, `ros/src/homeseek_ros/launch/nav.launch.py`, `homeseek/tools/run_point_goals.py`
- Create (output): `results/03_ros/point_goal_gt.jsonl`, `results/03_ros/point_goal_gt_summary.json`
- Test: `tests/test_safety.py`, `ros/src/homeseek_ros/test/test_safety_launch.py` (`ros`)

**Interfaces:**
- Consumes: `/map`, depth, tf; `homeseek.metrics` (`EpisodeResult`, `summarize`, `spl`); `Home.geodesic`.
- Produces:
  - `SafetyConfig(stop_dist=0.30, slow_dist=0.60, half_width=0.30, z_min=0.05, z_max=1.6, memory_s=10.0)`; `ObstacleBuffer(cfg)` keeps obstacle points in the `odom` frame from depth for `memory_s` seconds of sim time (voxel 0.05 m) so obstacles that leave the view near the robot still count (Review Focus 2); `.add(points_odom, t)`, `.points(t) -> np.ndarray (N, 2)`; `limit(cmd: Command, points_robot: np.ndarray, cfg) -> Command`: points in the corridor `|y| ≤ half_width`, `x > 0` ahead: `x − 0.25 ≤ stop_dist` → `v = min(v, 0)` (reverse and turning allowed); `≤ slow_dist` → scale `v` linearly to 0 at `stop_dist`. `w` untouched.
  - `safety_stop_node`: subscribes `/cmd_vel_nav` (and later the other planners' outputs), depth + tf, publishes `/cmd_vel` and `/safety/state` (String: `ok|slow|stop`).
  - `nav2.yaml`: bt_navigator, planner_server (NavFn, `allow_unknown: true`, tolerance 0.25), controller_server with MPPI `DiffDrive` (`vx_max 0.5`, `vx_min -0.2`, `wz_max 1.5`, `model_dt 0.1`, `time_steps 40`, `batch_size 1000` — lower if the RAM/CPU check in Step 4 fails, recorded), global and local costmaps with `robot_radius 0.25`, `inflation_radius 0.45`, static layer from `/map`, obstacle layer from a `PointCloud2` made from depth (`rtabmap_util/point_cloud_xyz`, decimation 4, `min/max_obstacle_height 0.05/1.6`), behaviour server (spin, backup, wait), `controller_frequency 10.0`, all `use_sim_time: true`. `cmd_vel` remapped to `/cmd_vel_nav`.
  - `run_point_goals.py`: for N episodes, reset, send `NavigateToPose` to the target's first approach point (`approach_points`, plan 2), wait for result or 120 s sim time, record an `EpisodeResult` (`planner="nav2_mppi"`, success = within 0.25 m of the goal, `shortest_path` = geodesic, `collisions` from `collided` steps).
- [ ] **Step 1: Write the failing tests**: `limit` stops for a point at 0.5 m ahead (0.25 robot radius + 0.25 < 0.30 stop), scales at 0.75 m, ignores points beside the corridor, allows `v < 0`; `ObstacleBuffer` keeps a point seen at t=0 until t=10 and drops it after; a point transformed into the robot frame after the robot drives 1 m forward is 1 m closer (Review Focus 2).
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement** core, node and Nav2 config.
- [ ] **Step 4: Launch test** on the laptop: a box obstacle 0.2 m high placed 1.5 m ahead (added with `Home` as a scene object for this test), robot driven straight at 0.3 m/s by a test publisher on `/cmd_vel_nav`: the robot stops with the obstacle ≥ 0.25 m from its edge and `collided` stays false, although the box leaves the camera view before the stop. Check CPU: MPPI at 10 Hz sim time keeps the lockstep real-time factor ≥ 0.5; record the factor.
- [ ] **Step 5: Point goals** in GT mode on 20 val episodes: write `point_goal_gt.jsonl` and `point_goal_gt_summary.json` (SR, SPL with Wilson intervals, collisions, real-time factor). This is a plumbing check, not experiment 1 (plan 4 runs that in habitat-lab). If SR < 0.7, find the cause and log it in `docs/problems.md` before Task 6.
- [ ] **Step 6: Commit** `feat: Nav2 MPPI navigation behind a safety stop` and push.

### Task 6: Oracle perception, the semantic-mapper node and memory services

**Files:**
- Modify: `homeseek/sim/server.py` (`objects` in the `obs` meta)
- Create: `homeseek/embedding.py`, `homeseek/oracle.py`, `homeseek/memory_client.py`, `ros/src/homeseek_ros/homeseek_ros/oracle_detector_node.py`, `ros/src/homeseek_ros/homeseek_ros/semantic_mapper_node.py`, `homeseek/tools/memory_proxy_check.py`
- Create (output): `results/03_ros/memory_proxy_equivalence.json`, `results/03_ros/oracle_positions.json`
- Test: `tests/test_embedding.py`, `tests/test_oracle.py`, `tests/test_memory_client.py`, `ros/src/homeseek_ros/test/test_mapper_services.py` (`ros`)

**Interfaces:**
- Consumes: `SemanticMemory`, `MemoryConfig`, `MemoryView`, `Detection`, `Instance`, `Correction`; `catalog.ATTRIBUTES`, `description`; `geometry.backproject`, `cam_to_world`.
- Produces:
  - `parse_description(text: str) -> dict[str, str]` (inverse of `catalog.description`; raises `ValueError` naming the unparsed word) and `attribute_embedding(attrs: dict[str, str]) -> np.ndarray`: concatenated one-hot over `ATTRIBUTES` in key order, divided by `sqrt(4)` (unit norm). A distractor differing in one attribute has similarity 0.75 with the target's, the target 1.0 — matching plan 1's `match_threshold 0.75` boundary: record in decisions.md that `SearchConfig.match_threshold` is set to 0.8 for oracle runs so a one-attribute look-alike does not count as a match, and that plan 5 recalibrates.
  - `oracle_detections(semantic, depth, K, T_world_cam, objects: dict[int, GlassesModel], min_px=40, t=0.0) -> list[Detection]`: for each semantic id of a placed pair with ≥ `min_px` pixels, position = median of the back-projected pixel depths in world frame, embedding = `attribute_embedding` of its model, score 1.0, category `"glasses"`.
  - The sim server's `obs` meta gains `objects: {semantic_id: model_id}` for the current episode (the oracle needs it; it is ground truth and is used only by the oracle node).
  - `oracle_detector_node`: publishes `/detections` (`ObjectDetectionArray`, `source="oracle"`).
  - `semantic_mapper_node`: owns one `SemanticMemory(MemoryConfig())`; subscribes `/detections`; services `/memory/rank`, `/memory/get`, `/memory/report`, `/memory/corrections`, `/memory/reset` (std_srvs/Trigger); publishes `/memory/instances` (`MemoryInstanceArray`) and `/memory/markers` (MarkerArray: sphere per instance, colour by confidence, grey when stale, red when distractor, text label with id and n_obs).
  - `MemoryClient(node, timeout_s=2.0)` implementing `MemoryView` over those services (blocking calls on a separate executor thread; `get` returns `Instance | None`), plus `instance_to_msg` / `msg_to_instance` in `homeseek/memory_client.py` with the rclpy import kept lazy.
- [ ] **Step 1: Write the failing tests**: `parse_description` round trip over every catalogue description; embedding similarities 1.0 / 0.75 / 0.5 for 0 / 1 / 2 differing attributes; `oracle_detections` on a synthetic semantic + depth image of a 10x10-pixel object at 2 m returns the right world position to 1 cm, ignores 39-pixel objects, ignores ids not in `objects`; `msg_to_instance(instance_to_msg(i)) == i` (fake message classes, no ROS).
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement**.
- [ ] **Step 4: Equivalence** (laptop, `ros`): replay plan 1's memory scenario fixtures (the ones in `tests/test_memory.py` and `tests/test_search.py`) once against `SemanticMemory` directly and once through `MemoryClient` against the running node; every rank list, instance and correction is identical. Write `memory_proxy_equivalence.json` (cases, all equal: true/false). Then drive 5 val episodes in GT mode and write `oracle_positions.json`: for each pair seen, memory position error vs the true position; **median ≤ 0.05 m** (Review Focus 1). 
- [ ] **Step 5: Commit** `feat: semantic-mapper node, memory services and oracle detections` and push.

### Task 7: Search node, episode runner, full launch, RViz and the first ROS results

**Files:**
- Create: `homeseek/verify.py`, `homeseek/approach.py`, `homeseek/scoring.py`, `ros/src/homeseek_ros/homeseek_ros/search_node.py`, `ros/src/homeseek_ros/homeseek_ros/episode_runner.py`, `ros/src/homeseek_ros/launch/homeseek.launch.py`, `ros/src/homeseek_ros/rviz/homeseek.rviz`, `homeseek/tools/make_gif.py`
- Create (output): `results/03_ros/search_gt.jsonl`, `results/03_ros/search_slam.jsonl`, `results/03_ros/search_summary.json`, `results/03_ros/RUN.md`, `results/03_ros/demo_moved.gif` (≤ 4 MB), `results/03_ros/rviz.png`
- Modify: `docs/laptop_setup.md` ("Watch the robot" section), `README.md` (one ROS paragraph and the GIF, numbers labelled "oracle perception")
- Test: `tests/test_verify.py`, `tests/test_approach.py`, `tests/test_scoring.py`, `ros/src/homeseek_ros/test/test_reset_leak.py` (`ros`)

**Interfaces:**
- Consumes: `Searcher`, `SearchConfig`, `State`, `Verdict`, `Sighting`, `Frontier`; `MemoryClient`; `find_frontiers`; `EpisodeResult`, `save_results`, `summarize`; Nav2 `NavigateToPose` action; bridge and mapper reset services.
- Produces:
  - `verdict_from_view(instance_xy_z: np.ndarray, detections: list[Detection], query_emb, depth, K, T_world_cam, cfg: SearchConfig) -> Verdict`: SEEN if a detection lies within `MemoryConfig.assoc_dist` (0.5 m) of the instance with similarity ≥ `cfg.verify_threshold`; NOT_SEEN if the instance position projects inside the image with depth at that pixel ≥ its distance − 0.15 m (in view, not occluded) and no such detection; otherwise PENDING.
  - `approach_goal(grid, resolution, origin, object_xy, robot_xy, r_min=0.5, r_max=0.9, clearance=0.25) -> Pose2D | None`: free cells on the ring whose distance to every occupied cell is ≥ `clearance`, nearest to the robot (path length by grid BFS), yaw facing the object; None if none (Review Focus 4).
  - `search_node`: service `/search/start` (`StartSearch`); loop at 2 Hz sim time: frontiers from `/frontiers`, `Searcher.step(...)`, turns `goal_xy` into an `approach_goal` for memory candidates or a frontier pose, sends `NavigateToPose`; `at_goal` from the action result; `goal_failed` when the action aborts, `approach_goal` returns None or 30 s sim time pass without 0.2 m progress; publishes `/search/state` (String JSON: state, goal, candidate id) and `/search/goal` marker; on DONE or FAILED cancels navigation and sends zero velocity.
  - `score_episode(ep: Episode, log: dict) -> EpisodeResult` in `homeseek/scoring.py`, pure, where `log` holds the sampled GT trajectory, final state, final view's target and distractor pixel counts and the move step: success = state DONE and final distance to the (current) target ≤ 1.0 m and target px ≥ 40; `wrong_instance` = DONE at a distractor (≤ 1.0 m and ≥ 40 px of a distractor, target not satisfied); `shortest_path` = geodesic start→target approach, for moved episodes start→old approach + old approach→new approach; `extra_path_after_move` = path driven after the move minus the geodesic from the pose at move time to the new approach; `recovered` = moved and success; `collisions` = count of `collided` steps; people fields None.
  - `episode_runner`: `ros2 run homeseek_ros episode_runner --episodes data/episodes/pilot.jsonl --split val --n 40 --out results/03_ros/search_gt.jsonl --timeout 600`: per episode reset bridge, mapper (`/grid_mapper/reset` or `/rtabmap/reset`), `/memory/reset`, both costmaps (`clear_entirely_*`), then `/search/start` with the episode query, wait for DONE/FAILED or `timeout` s sim time (counted as failure), score, append. Refuses `--split test`.
  - `homeseek.launch.py`: args `pose_source:=gt|slam`, `rviz:=true|false`; brings up sim (bridge + description), mapping, nav, oracle, mapper, search, safety stop. The sim server is started separately in env `hab` (documented, plus `scripts/run_stack.sh` that starts both and stops both on exit).
  - RViz config: Map, RobotModel, TF (camera frames only), Image (`/camera/color/image_raw`), PointCloud2 (decimated depth), memory markers, frontier markers, global plan, search goal, a text marker with the search state and the query.
- [ ] **Step 1: Write the failing tests**: `verdict_from_view` SEEN / NOT_SEEN (in view, nothing detected) / PENDING (behind a closer depth) / PENDING (outside the image); `approach_goal` for an object on a 1 m table in a grid returns a pose ≥ 0.25 m from occupied cells, within 0.9 m of the object, facing it, and None for an object in a closed box; `score_episode` on hand-made logs for success, wrong instance, timeout, moved-and-recovered with the extra-path formula.
- [ ] **Step 2: Run**, expect failures. **Step 3: Implement** cores, nodes, launch, RViz config, run script.
- [ ] **Step 4: Leak test** (Review Focus 5), laptop, GT mode, headless: run the same val episode twice back to back, then a different one; after each reset the memory is empty, the grid's occupied cells all lie within 4 m of the new start, the costmaps hold no obstacle from the previous home, and the two runs of the same episode give the same `EpisodeResult` (path length within 1 %).
- [ ] **Step 5: Results**: 40 val episodes in GT mode → `search_gt.jsonl`; 10 val episodes in SLAM mode → `search_slam.jsonl`; `search_summary.json` with `summarize` per mode (SR, SPL, wrong-instance rate, recovery on moved episodes, Wilson intervals, real-time factor, median wall time per episode). `RUN.md`: how to start the stack, versions, the table, "oracle perception: these numbers measure navigation, memory and search logic, not the detector". If the GT-mode SR is < 0.5, look at the failures in RViz first, sort them into a table in `docs/problems.md` (navigation, exploration, memory, verify, timeout) and fix the top cause once before writing results; record what changed.
- [ ] **Step 6: Watch it**: with `rviz:=true`, record a moved val episode (target seen, moved, stale, found again) to an mcap bag and turn the RViz view plus the camera image into `demo_moved.gif` with `make_gif.py` (frames from screen captures via `import -window root` or ffmpeg x11grab, whichever exists on the laptop; ≤ 4 MB) and one still `rviz.png`. Write the "Watch the robot" section in `docs/laptop_setup.md`: the two commands, what each RViz display shows.
- [ ] **Step 7: Commit** `feat: ROS search node, episode runner, RViz view and first results` and push.

## Done for plan 3

- `ros/` builds with colcon on the laptop; `homeseek_msgs`, `homeseek_description`, `homeseek_ros` packages.
- Lockstep bridge with monotonic `/clock`, URDF tf matching Habitat's camera, GT and SLAM pose modes.
- Nav2 MPPI behind a safety stop that remembers obstacles below the camera's view.
- Semantic memory served by a ROS node, proven equal to the in-process memory.
- Search runs on 40 val episodes (GT) and 10 (SLAM) with oracle perception; results in `results/03_ros/`; a GIF of a moved episode; the author can watch it in RViz with two commands.
- CI green on the Pi; `sim` and `ros` tests pass on the laptop.
