# Design: "Find my backpack": open-vocabulary object search with a self-correcting semantic memory

Personal project (simulation). Written 2026-12-26, updated 2026-12-27.

## What it is

A simulated home robot you tell "find my backpack". It starts in a home it has never mapped,
explores, builds a 3D semantic map of what it saw where, recognises **one particular object**
from a text description ("the small blue backpack with a white logo", not the black backpack next
to it), and drives there around furniture **and people walking through the home**. **What sets it apart:** after the
robot has seen the object, the object is moved. The robot must notice its memory is wrong
(it goes back and the object is not there, or it sees it somewhere else), update the map and
search again.

## Goals

1. **3D perception / semantic memory:** RGB-D camera + SLAM build a 3D map; an open-vocabulary
   detector and segmenter label objects; detections are fused into 3D object instances with a
   text-matchable embedding, a position, a last-seen time and a confidence.
2. **RL:** a local navigation policy trained with PPO from depth in Habitat on HSSD homes (stage A);
   in stage B, RL post-training of the pretrained NavDP diffusion policy on HSSD homes.
3. **ROS 2:** the robot software is a normal ROS 2 Jazzy system: separate nodes for the simulator
   bridge, SLAM, semantic mapping, goal/search logic, local planner, safety stop; launch files,
   parameters, tf, standard messages, Nav2 as the classic planner.
4. **Comparison of local planners** inside the same system: Nav2 (classic), own PPO policy, NavDP
   (pretrained, zero-shot), X-NavDP (NavDP after the authors' RL post-training, zero-shot).
5. **Memory correction:** measured success at recovering when the target was moved after being seen.
6. **Instance-level search (the author, 2026-12-27):** success means reaching the described object, not
   any object of its category. Homes contain look-alike distractors of the same category.
7. **People (the author, 2026-12-27):** humanoids walk through the home during episodes; the safety stop
   and the planners must keep distance from them.

## Non-goals

- No physical robot, no own sensor data (the author confirmed no hardware for this project on
  2026-12-26). README: "simulation project; not deployed on a physical robot".
- No Isaac Sim / Isaac Lab (needs an RTX GPU the author does not have; Kaggle's T4 does not qualify).
- No retraining of X-NavDP itself (their recipe uses Isaac Lab and 8 GPUs).
- No new detector or vision-language model trained from scratch.

## Anti-goals

- A demo that only works on hand-picked episodes. Every number comes from a fixed, seeded episode
  set on held-out homes, stored in `results/`.
- A ROS 2 wrapper around one Python script: nodes must be real, separate and replaceable.
- Hiding a loss. If the own PPO policy or stage B loses to a baseline, the README says so; the
  author decides before the README is written.
- Presenting X-NavDP's idea as the author's: README credits NavDP / X-NavDP; the author's
  contributions are the system, the semantic memory with correction, the HSSD evaluation and (stage B) post-training in
  realistic homes.

## Constraints (checked 2026-12-26 unless marked)

- **Compute:** Kaggle / Colab free T4 (≤ 11 h per run, ~30 GPU-h per week, shared with
  viewshift-policy, which is still training). Pi 5 (arm64, no usable GPU) for development, tests,
  light nodes and latency timing.
- **Simulator: Habitat-sim + habitat-lab**, x86 Linux only, so full runs happen in Kaggle notebooks.
  habitat-lab's documented setup uses Python 3.9; ROS 2 Jazzy (RoboStack conda) uses Python 3.12.
  **They may need two environments in one notebook connected by a bridge**: first technical risk.
- **Scenes: HSSD** (`hssd/hssd-hab` on Hugging Face): 211 homes, 18,000+ object models,
  CC BY-NC 4.0, gated by a click-through that must be accepted with a Hugging Face account. Scenes are downloaded in
  notebooks, never committed.
- **Models:**
  - NavDP: code CC BY-NC-SA 4.0; original checkpoint via a form (access requested 2026-12-26).
    The X-NavDP Hugging Face repo (`InternRobotics/X-NavDP`) is reported to also hold the NavDP
    pretrained checkpoint, without a form (to verify). Input RGB-D, output trajectories; trained
    in Isaac Sim; goal types point / image / none.
  - X-NavDP (CoRL 2026, arXiv 2607.28560): code MIT, post-trained checkpoint on Hugging Face without
    a form; point-goal navigation; reported SR 61 → 84 % in their simulation tests.
  - SAM 3: SAM License, gated on Hugging Face (access requested 2026-12-26). Fallback if not
    granted: Grounding DINO or OWLv2 (Apache 2.0) + SAM 2 (Apache 2.0).
  - Model sizes and T4 memory of NavDP / X-NavDP: **unknown**.
- Weights and scenes are never redistributed; NavDP-derived code stays under its own licence in a
  separate folder; own code MIT.

## Approaches considered

| | Simulator | Verdict |
|---|---|---|
| Gazebo + Nav2, RL trained in a fast sim, BARN benchmark | Gazebo | Dropped: the goal was replaced with language-guided search; BARN is 2D-lidar only |
| Gazebo with HSSD homes converted to SDF | Gazebo | Possible, but conversion work, slow rendering and no research-standard tooling |
| **Habitat-sim + HSSD, bridged to ROS 2** | Habitat | **Chosen**: built for indoor object search, realistic homes, fast enough to train PPO in the same homes it is tested in |
| Gazebo stock houses + Fuel objects | Gazebo | Dropped: few scenes, toy objects, weak evaluation |

Local planner layer: the author chose **A** (own PPO + NavDP / X-NavDP zero-shot + Nav2) as the core and
**B** (own RL post-training of NavDP in Habitat on HSSD) as a second stage.

## The system

```
Habitat-sim (HSSD home, RGB-D camera, odometry, object moved by the episode script)
      │ bridge node: /camera/color, /camera/depth, /camera/info, /odom, /tf, /clock  ▲ /cmd_vel
      ▼                                                                              │
SLAM (RGB-D) ──► /map, pose                                                          │
open-vocab detection + segmentation ──► semantic mapper (3D object instances,       │
                                         embeddings, last-seen, confidence)          │
search / goal node: text query → match in memory? go verify : explore frontiers     │
      │ point goal                                                                   │
      ▼                                                                              │
local planner (one of: Nav2 MPPI | PPO policy | NavDP | X-NavDP) ──► safety stop ───┘
```

- **Search logic:** if the memory holds a match above a threshold, go there and verify; otherwise
  explore, choosing frontiers ranked by distance and by semantic similarity of nearby observations
  to the query (in the spirit of VLFM's value maps).
- **Memory correction:** on arrival the node checks the object is still visible where expected.
  If not, the instance's confidence drops, it is marked stale and search resumes; a new detection
  elsewhere updates the instance. Every correction is logged.
- **Local planners share one interface:** point goal in robot frame + sensor topics in, velocity
  commands (or a trajectory tracked by a shared controller) out. NavDP / X-NavDP output trajectories;
  a shared tracking controller turns them into `/cmd_vel` for all trajectory-based planners.
- **PPO policy (stage A):** depth + point goal → action, trained with habitat-baselines (PPO /
  DD-PPO) on HSSD training homes, exported to ONNX and timed on the Pi.

## Instances: descriptions and distractors

- HSSD labels objects by category, not by appearance. Each candidate target model gets a short
  appearance description (colour, size, material, distinctive marks), generated once offline by an
  open vision-language model from renders of the model, stored in the repo as data. **The author checks a
  sample** (e.g. 50) before they are used; the error rate is reported.
- Episodes place the target plus 1–3 distractors of the same category that differ in at least one
  described attribute. Queries are the description, not the category.
- The semantic memory stores one entry per seen object instance: 3D position, category, an image
  embedding of its crops (e.g. SigLIP/CLIP) and the matched attributes. On arrival, a verification
  step compares a close-up crop with the description before declaring success.
- The moved-target group includes cases where a distractor stays near the target's old place, so
  the robot must not accept the wrong one.

## People

- Habitat 3.0 humanoid avatars walking scripted or randomly sampled paths through the home.
  **Their asset licence is unchecked** (the body models may require a separate registration);
  if it does not permit this use, use simple moving obstacle bodies instead and say so.
- The safety-stop node halts or slows the robot under a distance threshold from any person
  detected in depth / detections; the planners see people only through the sensors.
- Metrics: collisions with people, minimum distance, time inside personal space (e.g. < 0.5 m).

## Evaluation

- **Homes split:** HSSD train / val / test scenes; all reported numbers on held-out test homes.
- **Episodes:** fixed seeded set per home: start pose, target object category (open-vocabulary
  phrases, e.g. "backpack", "red mug"), and for the correction group a moment and place where the
  target is moved after first being seen.
- **Experiments:**
  1. Local planner benchmark (point-goal only, no semantics): SR, SPL, collisions, for Nav2, PPO,
     NavDP, X-NavDP.
  2. Full search: SR, SPL, time, collisions, per local planner.
  3. Memory correction: recovery rate, extra path length after the move, with correction on vs off.
  3b. Instance search: success, **wrong-instance rate** (stopped at a distractor), with and without
     the verification step.
  3c. People: every experiment above has a "with people" group; planner comparison on collisions
     with people and minimum distance.
  4. Perception ablation: ground-truth pose vs SLAM pose; SAM 3 vs fallback detector if both exist.
  5. Edge: PPO policy latency on the Pi 5 (ONNX FP32 / INT8).
- **Where each experiment runs (design call, after the builder check):** experiment 1 and PPO
  training / evaluation run directly in habitat-lab (fast, standard, tight confidence intervals);
  experiments 2–4 and the demo run through the full ROS 2 stack. Each planner has a plain Python
  core that the ROS 2 node wraps, so both paths run the same planner code.
- 95 % confidence intervals; JSONL episode records; a `report --check` recomputing README tables
  from `results/` (as in viewshift-policy).

## Stage B (second stage, gated)

Port X-NavDP's GQRM post-training (MIT code) from Isaac Lab to Habitat and post-train NavDP on HSSD
training homes on a single T4. Question: does post-training in realistic homes beat X-NavDP's
post-training on generic scenes, in this task? **Gate:** starts only after stage A is published
and a measurement shows NavDP training fits a T4 (memory, steps per hour). If it does not fit, the
author decides (smaller batch, LoRA-style partial fine-tuning, or skip).

**If the original NavDP checkpoint cannot be obtained (design call):** the "NavDP zero-shot" arm is
dropped, and stage B starts from the X-NavDP weights; its question becomes "does further
post-training in realistic homes help an already post-trained policy?".

## Deliverables

- Public repo `homeseek`: ROS 2 packages (colcon), bridge, mapping,
  search, planners, training code, Kaggle notebooks, `results/`, CI (`pytest`, `ruff` on non-sim
  parts), `docs/decisions.md`, `docs/problems.md` (as in viewshift-policy).
- README: task, system diagram, result tables, demo GIF (top-down map + camera + semantic memory,
  including a "moved backpack" recovery), limits, credits, how to reproduce.
- Stage A is a full release (v1.0); stage B adds v2.0.

## Decided

- Navigation, simulation only, no hardware (the author, 2026-12-26).
- Language-guided object search with memory correction (the author, 2026-12-26).
- Simulator choice open to whatever fits best → Habitat-sim + HSSD, ROS 2 as robot software (the author).
- A core + B second stage (the author, 2026-12-26).
- The author requested access to NavDP and SAM 3 (2026-12-26).
- No deadline; quality first (the author).
- People walking through the homes are included (the author, 2026-12-27).
- Search targets one particular described object, with look-alike distractors (the author, 2026-12-27).
- Generated appearance descriptions checked by the author on a sample; Habitat 3.0 humanoids with a
  fallback to moving bodies if their licence fails (design calls).
- Repo name `homeseek` (design call).
- Experiment split between habitat-lab and full ROS 2 stack; NavDP-checkpoint fallback (design calls).
- Order of work (design call): the feasibility notebook first (a few GPU-hours), then Pi-side work
  (ROS 2 packages, mapper and search logic on recorded data, CI) while viewshift-policy finishes
  its GPU runs; heavy training after that.

## Left to the builder (the spec)

- First task: one Kaggle notebook running Habitat-sim with an HSSD home and ROS 2 Jazzy side by side
  (one or two environments, bridge design), plus loading NavDP / X-NavDP on a T4 (memory, inference
  time). Report before anything else is built.
- Robot embodiment and camera (height, field of view) chosen so NavDP / X-NavDP see what they were
  trained on.
- SLAM package (e.g. RTAB-Map), detector settings, embedding model, frontier scoring, thresholds.
- How Nav2 gets a map in an unmapped home (SLAM map / costmap from depth).
- Which vision-language model writes the descriptions; how many target models and distractors.
- How PPO and post-training see people (train with moving obstacles or not).
- Episode counts per experiment given measured speed; GPU budget estimate for the author's approval.
