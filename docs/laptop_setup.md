# Development laptop setup

Where homeseek runs:

| Development laptop (x86, Ubuntu) | Kaggle T4 |
|---|---|
| ROS 2 stack: SLAM, semantic memory, search, Nav2 | PPO training |
| Habitat on one or two HSSD homes, episode generation | NavDP / X-NavDP inference and evaluation |
| Debugging, RViz, recording the demo | Open-vocabulary detection and SAM at full rate |
| Short probes and smoke tests | Large evaluation batches, stage B |

The laptop this guide was written for: 4-core Ryzen 5 3500U with Radeon Vega graphics, 5 GB RAM,
Ubuntu 22.04, a nearly full internal disk and a large external HDD. **Everything big lives on the
external drive** (conda environments, ROS 2, Habitat, HSSD data, the repo). Only the SSH server,
Tailscale and zram go on the internal disk.

Each step ends with a check. Do not go on until it passes.

---

## 1. Free a little space on the internal disk

```bash
sudo apt clean
sudo journalctl --vacuum-size=50M
rm -rf ~/.cache/thumbnails ~/.cache/pip
df -h /            # want at least 500 MB free; more is better
```

If it still shows under 500 MB, find what is large: `sudo du -xh / --max-depth=2 2>/dev/null | sort -h | tail -20`.

## 2. Give the external drive a Linux (ext4) partition

Conda environments need Linux file features (symlinks, permissions). NTFS and exFAT, the usual
format of external drives, do not work for them.

Plug the drive in and look at it:

```bash
lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINT
```

The drive is the `sdX` device with the large size (often `sda` or `sdb`; `nvme0n1` is the internal
disk, never touch it here). Then:

- **It already has an ext4 partition with free space:** use that one, skip to "Mount it".
- **It has unpartitioned space:** create an ext4 partition there (below).
- **It is one NTFS/exFAT partition with your files on it:** shrink it to make room. Back up
  anything you cannot lose first. NTFS shrinks safely in GParted; exFAT cannot be shrunk, so then
  the files have to be copied off, the drive re-partitioned, and the files copied back.
- **It is empty:** you can make the whole drive ext4.

Make the partition with GParted (graphical, shows what it will do before it does it):

```bash
sudo apt install -y gparted
sudo gparted
```

In GParted pick the external drive in the top-right drop-down (check the size, not the internal
disk). Unmount its partition (right-click → Unmount), Resize/Move to free at least **100 GB**, then
right-click the unallocated space → New → File system **ext4**, Label **work** → Apply (green tick).

### Mount it at `/mnt/work` on every boot

```bash
lsblk -o NAME,SIZE,FSTYPE,LABEL,UUID      # note the UUID of the new ext4 partition
sudo mkdir -p /mnt/work
echo 'UUID=<paste-uuid> /mnt/work ext4 defaults,noatime,nofail,x-systemd.device-timeout=10 0 2' | sudo tee -a /etc/fstab
sudo systemctl daemon-reload
sudo mount -a
sudo chown $USER:$USER /mnt/work
df -h /mnt/work    # check: shows the external partition with its free space
```

`nofail` means the laptop still boots normally when the drive is unplugged.

## 3. Remote access (after this step the rest can be done over SSH from the dev machine)

```bash
sudo apt install -y openssh-server
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up            # opens a login link: use the same Tailscale account as the dev machine
tailscale status             # check: lists the dev machine
```

Authorise the dev machine's SSH key (it is fetched from the dev machine; type that machine's
password once):

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
ssh <dev-user>@<dev-machine-tailscale-name> 'cat ~/.ssh/id_ed25519.pub' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

Keep the laptop from sleeping while it works (lid can stay open, screen may turn off):

```bash
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
```

## 4. Memory: compressed swap in RAM

5 GB is tight for Habitat + ROS 2 + Nav2 + RViz. zram compresses memory instead of writing to a
slow disk.

```bash
sudo apt install -y zram-tools
printf 'ALGO=zstd\nPERCENT=60\n' | sudo tee /etc/default/zramswap
sudo systemctl restart zramswap
swapon --show      # check: a /dev/zram0 line
```

## 5. Graphics access for Habitat

Habitat renders headless through EGL on the Radeon chip (Mesa's `radeonsi` driver, part of Ubuntu).

```bash
sudo usermod -aG render,video $USER     # then log out and back in
ls -l /dev/dri/renderD128               # check: exists, group render
```

## 6. micromamba with everything on the external drive

```bash
mkdir -p /mnt/work/bin
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /mnt/work bin/micromamba
/mnt/work/bin/micromamba shell init -s bash -r /mnt/work/mamba
cat >> ~/.bashrc <<'EOF'
export PATH=/mnt/work/bin:$PATH
export MAMBA_ROOT_PREFIX=/mnt/work/mamba
export HF_HOME=/mnt/work/hf
export PIP_CACHE_DIR=/mnt/work/cache/pip
export XDG_CACHE_HOME=/mnt/work/cache
EOF
source ~/.bashrc
micromamba --version     # check: prints a version
```

## 7. The two environments

habitat-sim 0.3.3 ships only for Python 3.9 and ROS 2 Jazzy (RoboStack) only for 3.11/3.12, so
they live in separate environments and talk over ZeroMQ (see `docs/decisions.md`).

```bash
# Habitat (Python 3.9). Several GB; slow on an HDD, let it run.
micromamba create -y -n hab -c conda-forge -c aihabitat --override-channels \
  python=3.9 "habitat-sim=0.3.3" withbullet headless pyzmq numpy huggingface_hub
# ROS 2 Jazzy + Nav2 + SLAM + RViz (Python 3.12)
micromamba create -y -n ros -c conda-forge -c robostack-jazzy --override-channels \
  python=3.12 ros-jazzy-ros-base ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
  ros-jazzy-slam-toolbox ros-jazzy-rviz2 colcon-common-extensions pyzmq numpy
```

Checks:

```bash
micromamba run -n hab python -c "import habitat_sim; print(habitat_sim.__version__)"   # 0.3.3
micromamba run -n ros ros2 pkg list | grep -cE "nav2|slam_toolbox"                    # > 10
```

## 8. The repo

```bash
cd /mnt/work && git clone https://github.com/Muthusaicharan77/homeseek.git
cd homeseek
micromamba run -n hab pip install -e ".[dev]"
micromamba run -n ros pip install -e .
micromamba run -n hab python -m pytest -q        # check: all pass
```

## 9. One HSSD home and the probes

`hssd/hssd-hab` is not gated, so no token is needed. (If `HF_TOKEN` is set it is used, which only
raises the rate limit.)

```bash
cd /mnt/work/homeseek && mkdir -p /mnt/work/logs
micromamba run -n hab python -m homeseek.feasibility.habitat_probe download --out /mnt/work/hssd
cat /mnt/work/hssd/scene_info.json

# Habitat speed on this laptop (check the renderer line: AMD/radeonsi is right, llvmpipe means CPU)
micromamba run -n hab python -m homeseek.feasibility.habitat_probe measure --data /mnt/work/hssd --steps 500 \
  2>&1 | tee /mnt/work/logs/habitat.log | grep -iE "renderer|vendor|METRICS"

# ROS 2 bridge: Habitat depth images into a ROS 2 topic (three processes)
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
micromamba run -n ros python -m homeseek.feasibility.ros_probe subscriber --n 200 --bridge two_env_zmq > /mnt/work/logs/ros_sub.log 2>&1 &
micromamba run -n ros python -m homeseek.feasibility.ros_probe bridge > /mnt/work/logs/ros_bridge.log 2>&1 &
micromamba run -n hab python -m homeseek.feasibility.ros_probe sender --data /mnt/work/hssd --n 200
wait; cat /mnt/work/logs/ros_bridge.log /mnt/work/logs/ros_sub.log | grep METRICS
```

The laptop numbers say whether development there is comfortable. The go/no-go numbers for
training still come from the Kaggle T4 run (`scripts/00_feasibility.sh`), because PPO trains there.

## 10. RTAB-Map and the ROS workspace

Added 2026-12-29 for the ROS stack. The messages are compiled with the system compiler (the conda
environment has none), so `sudo apt install -y build-essential` if `gcc` is missing; colcon picked
`/usr/bin/cc` and `/usr/bin/c++` (gcc 11.4.0) without `CC`/`CXX` being set.

```bash
C="-c robostack-jazzy -c conda-forge --override-channels"
# depth to laser scan into "ros"; setuptools < 80 for colcon --symlink-install
micromamba install -y -n ros $C ros-jazzy-depthimage-to-laserscan "setuptools<80"
# RTAB-Map in an environment of its own (robostack-jazzy builds it for Python 3.14 only)
micromamba create -y -n rtabmap $C ros-jazzy-ros-base ros-jazzy-rtabmap-ros
micromamba install -y -n rtabmap $C libopenblas   # missing from the package's dependencies
```

Solver results on 2026-12-29:

| Command | Transaction | Versions |
|---|---|---|
| `rtabmap-ros` into `ros` (not used) | "Could not solve for environment specs": every build needs `ros2-distro-mutex` 0.20 or 0.21 and Python 3.14, `ros` has 0.19 and 3.12 | |
| install into `ros` | 5 packages installed, 1 downgraded | `ros-jazzy-depthimage-to-laserscan` 2.5.1, `setuptools` 84.2.1 to 79.0.1, `ros2-distro-mutex` 0.19.0, Python 3.12.16 |
| create `rtabmap` | 902 packages | `ros-jazzy-rtabmap-ros` 0.23.13 (build 31), `ros2-rtabmap` 0.23.14, `ros2-distro-mutex` 0.21.0, Python 3.14.10 |
| `libopenblas` into `rtabmap` | 2 packages, `_openmp_mutex` swapped to the LLVM variant | `libopenblas` 0.3.34 |

The two environments talk over DDS; run RTAB-Map with `micromamba run -n rtabmap ros2 run ...`
and give both the same `ROS_AUTOMATIC_DISCOVERY_RANGE` and `ROS_DOMAIN_ID`.

Build and test the workspace:

```bash
cd /mnt/work/homeseek
source scripts/ros_env.sh                     # env "ros", built workspace, PYTHONPATH
cd ros && colcon build --symlink-install && cd ..
source scripts/ros_env.sh                     # again, now that ros/install exists
ros2 interface show homeseek_msgs/srv/RankInstances     # check: prints the fields
cd ros && colcon test --packages-select homeseek_ros && colcon test-result --verbose
cd .. && python -m pytest -q -m ros           # the same tests without colcon
```
