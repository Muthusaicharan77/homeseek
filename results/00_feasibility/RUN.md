# 00 feasibility: Habitat + HSSD, ROS 2 bridge, NavDP / X-NavDP

- Kaggle notebook: https://www.kaggle.com/code/arrydauror/homeseek-00-feasibility, version 3
  (private), status COMPLETE, every probe passed.
- Commit: 784ad6a. Script: `scripts/00_feasibility.sh`.
- Machine: Kaggle, Tesla T4 (15 GB), driver 580.178.04, base Python 3.13, torch 2.11.0+cu130.
- Run time: 261 s in total, so about 0.07 GPU-hours. Of that, the probes took 234 s and the
  queue was about 2 h (not counted).
- Environments, built with micromamba: `hab` is Python 3.9.23 with habitat-sim 0.3.3 (headless,
  no Bullet) and pyzmq 27.0.2; `ros` is Python 3.12.16 with ros-jazzy-rclpy 7.1.12 (robostack-jazzy)
  and pyzmq 27.3.0. The `same_env` dry-run solve failed on `python_abi` (habitat-sim needs 3.9,
  rclpy needs 3.11, 3.12 or 3.14), so the bridge is `two_env_zmq`.
- Habitat rendered on the GPU: "Renderer: Tesla T4/PCIe/SSE2 by NVIDIA Corporation".
- HSSD scene `107734119_175999932` (dataset commit 4369cb9), downloaded without a token: 61 of 61
  objects loaded.

## T4 metrics (`metrics.json`)

| Metric | Value |
|---|---|
| habitat_version | 0.3.3 |
| habitat_env_python / ros_env_python | 3.9.23 / 3.12.16 |
| hssd_scene_load_s (cold) | 1.68 |
| rgbd_fps_640x480 | 396.2 |
| rgbd_fps_256x256 | 498.3 |
| bridge | two_env_zmq |
| bridge_depth_hz | 862.1 (200 of 200 received, 0 bad, latency mean 1.69 ms, p95 3.94 ms) |

| Model | params_m | gpu_mem_infer_gb | infer_ms (mean / p95) | train_step_mem_gb (batch 8) | ckpt_source |
|---|---|---|---|---|---|
| navdp | 135.72 | 0.613 | 270.2 / 275.2 | 2.195 | InternRobotics/X-NavDP@7cee38a:navdp_pretrain.ckpt |
| xnavdp | 173.4 | 1.113 | 428.2 / 440.7 | n/a | InternRobotics/X-NavDP@7cee38a:x-navdp_posttrain.ckpt |

Notes on the model numbers:
- Both checkpoints load with 0 missing keys. The unexpected keys are heads that the inference
  classes do not have: for navdp 4 auxiliary heads, for xnavdp 357 keys (goal-image encoders and
  the old critic head).
- NavDP inference is a point goal with 16 samples. X-NavDP inference is the guided point goal
  with 8 samples, run without robot state.
- The training step is one AdamW step at batch 8 on a diffusion + critic loss with dummy data,
  in fp32. The RGB encoder is frozen; the depth encoder, memory transformer and decoder train
  (113.67 M trainable parameters). The memory figure is the cost of one supervised diffusion +
  critic step at batch 8. It has no extra critics or Q-heads, so RL post-training in stage B will
  need more.
- Before the run, the model probe was checked on CPU on the laptop (Python 3.13, torch 2.16).

## Laptop (development machine; `laptop.json`)

These figures come from the probes run by hand on the laptop (setup in `docs/laptop_setup.md`):
Ubuntu 22.04, Ryzen 5 3500U, Radeon Vega 8 with Mesa radeonsi, 5.8 GB RAM. It uses the same
habitat-sim 0.3.3 (the Bullet build), Python 3.9.23, and ros2-rclpy 7.1.12 on Python 3.12.16.

| Metric | Laptop | T4 |
|---|---|---|
| hssd_scene_load_s | 0.61 | 1.68 |
| rgbd_fps_640x480 | 90.4 | 396.2 |
| rgbd_fps_256x256 | 182.4 | 498.3 |
| bridge_depth_hz (two_env_zmq) | 340.5 (200 of 200, p95 3.07 ms) | 862.1 |

The ROS 2 stack runs on the laptop, so the laptop's bridge figure is the one that counts.
Habitat training runs on Kaggle, so the T4 frame rate counts for training.
