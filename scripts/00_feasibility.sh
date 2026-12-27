# Feasibility run (plan 01, task 2): Habitat-sim + one HSSD scene, ROS 2 depth bridge,
# NavDP / X-NavDP on a Kaggle T4. Runs every probe, writes /kaggle/working/metrics.json from
# their METRICS lines, and fails at the end with the last 60 log lines of any probe that failed.
OUT=/kaggle/working; LOG=$OUT/logs; mkdir -p $LOG
# 1. The HF_TOKEN secret must be attached, or nothing else is worth running.
python -c "from homeseek.feasibility import hf_token_from_kaggle as f; f(); print('HF_TOKEN attached')"

T0=$(date +%s)
stamp() { echo "[$(( $(date +%s) - T0 )) s] $*"; }
FAILED=()
probe() {  # probe <name> <command...>: log to $LOG/<name>.log, keep going on failure
  local name=$1; shift
  stamp "start $name"
  if "$@" > $LOG/$name.log 2>&1; then stamp "ok $name"; else stamp "FAILED $name"; FAILED+=($name); fi
}

# 2. Model probe first: Kaggle's own Python and torch, no conda needed.
NAVDP_COMMIT=bff5eb8857f50e082243fb455d312409daabc3aa
XNAVDP_REV=7cee38a8d8308874d2b8488783c612f42060ac41
pip install -q diffusers==0.33.1 2>&1 | tail -2
git clone -q https://github.com/InternRobotics/NavDP.git /tmp/NavDP && git -C /tmp/NavDP checkout -q $NAVDP_COMMIT
python - <<P || FAILED+=(ckpt_download)
from huggingface_hub import hf_hub_download
for f in ("navdp_pretrain.ckpt", "x-navdp_posttrain.ckpt"):
    print(hf_hub_download("InternRobotics/X-NavDP", f, revision="$XNAVDP_REV", local_dir="/tmp/ckpt"))
P
stamp "checkpoints downloaded"; ls -la /tmp/ckpt || true
probe model_navdp python -m homeseek.feasibility.model_probe --model navdp --navdp-repo /tmp/NavDP \
  --ckpt /tmp/ckpt/navdp_pretrain.ckpt --source "InternRobotics/X-NavDP@${XNAVDP_REV:0:7}:navdp_pretrain.ckpt"
probe model_xnavdp python -m homeseek.feasibility.model_probe --model xnavdp --navdp-repo /tmp/NavDP \
  --ckpt /tmp/ckpt/x-navdp_posttrain.ckpt --source "InternRobotics/X-NavDP@${XNAVDP_REV:0:7}:x-navdp_posttrain.ckpt"
rm -rf /tmp/ckpt

# 3. One HSSD scene (base Python, HF_TOKEN read inside).
probe hssd_download python -m homeseek.feasibility.habitat_probe download --out /tmp/hssd
cat /tmp/hssd/scene_info.json 2>/dev/null || true; echo

# 4. Conda environments with micromamba.
mkdir -p /tmp/mm && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /tmp/mm bin/micromamba
MM=/tmp/mm/bin/micromamba; export MAMBA_ROOT_PREFIX=/tmp/mamba; $MM --version
HAB_SPECS=(python=3.9 "habitat-sim=0.3.3=*headless_linux*" pyzmq numpy)
ROS_SPECS=(python=3.12 ros-jazzy-rclpy ros-jazzy-sensor-msgs pyzmq numpy)
CH=(-c conda-forge -c aihabitat -c robostack-jazzy --override-channels)
# same_env first: can one environment hold habitat-sim and rclpy?
if $MM create -y --dry-run -n both "${CH[@]}" "habitat-sim=0.3.3=*headless_linux*" ros-jazzy-rclpy \
     ros-jazzy-sensor-msgs pyzmq > $LOG/same_env_solve.log 2>&1; then
  BRIDGE=same_env; stamp "same_env solves"
else
  BRIDGE=two_env_zmq; stamp "same_env does not solve, using two_env_zmq"
fi
tail -25 $LOG/same_env_solve.log
if [ $BRIDGE = same_env ]; then
  probe env_both $MM create -y -p /tmp/envs/both "${CH[@]}" "habitat-sim=0.3.3=*headless_linux*" \
    ros-jazzy-rclpy ros-jazzy-sensor-msgs pyzmq numpy
  HAB=/tmp/envs/both; ROS=/tmp/envs/both
else
  probe env_habitat $MM create -y -p /tmp/envs/hab -c conda-forge -c aihabitat --override-channels "${HAB_SPECS[@]}"
  probe env_ros $MM create -y -p /tmp/envs/ros -c conda-forge -c robostack-jazzy --override-channels "${ROS_SPECS[@]}"
  HAB=/tmp/envs/hab; ROS=/tmp/envs/ros
fi
for e in $HAB $ROS; do $MM list -p $e 2>/dev/null | grep -E " (python|habitat-sim|ros-jazzy-rclpy|ros2-rclpy|ros-jazzy-rmw-fastrtps-cpp|pyzmq) " || true; done | sort -u | tee $LOG/env_versions.txt
export PYTHONPATH=/tmp/homeseek
# ROS 2 environment variables the conda activation scripts would set
ROS_RUN() { env AMENT_PREFIX_PATH=$ROS ROS_DISTRO=jazzy ROS_VERSION=2 ROS_PYTHON_VERSION=3 \
  RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  LD_LIBRARY_PATH=$ROS/lib:${LD_LIBRARY_PATH:-} "$ROS/bin/python" "$@"; }

# 5. Habitat probe.
probe habitat timeout 1200 $HAB/bin/python -m homeseek.feasibility.habitat_probe measure --data /tmp/hssd --steps 500
grep -m3 -iE "renderer|vendor" $LOG/habitat.log || true
if grep -qiE "llvmpipe|softpipe|swrast" $LOG/habitat.log; then stamp "habitat rendered on the CPU"; FAILED+=(habitat_cpu); fi

# 6. ROS 2 bridge probe: 200 depth images of 256x256.
bridge_probe() {
  ROS_RUN -m homeseek.feasibility.ros_probe subscriber --n 200 --bridge $BRIDGE > $LOG/ros_sub.log 2>&1 & SUB=$!
  if [ $BRIDGE = two_env_zmq ]; then
    ROS_RUN -m homeseek.feasibility.ros_probe bridge > $LOG/ros_bridge.log 2>&1 & BR=$!
    timeout 600 $HAB/bin/python -m homeseek.feasibility.ros_probe sender --data /tmp/hssd --n 200 || echo "sender failed"
    wait $BR; local rb=$?
  else
    ROS_RUN -m homeseek.feasibility.ros_probe sender --data /tmp/hssd --n 200 --direct; local rb=$?
  fi
  wait $SUB; local rs=$?
  cat $LOG/ros_bridge.log 2>/dev/null; cat $LOG/ros_sub.log
  [ $rb = 0 ] && [ $rs = 0 ]
}
probe ros bridge_probe

# 7. Merge the METRICS lines.
cat $LOG/*.log | python -c "
import json, sys
from homeseek.feasibility import merge_metrics
m = merge_metrics(sys.stdin)
m.setdefault('bridge', '$BRIDGE')
json.dump(m, open('$OUT/metrics.json', 'w'), indent=2, sort_keys=True)
print(json.dumps(m, indent=2, sort_keys=True))"
stamp "done; failed: ${FAILED[*]:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ${#FAILED[@]} -gt 0 ]; then
  for n in "${FAILED[@]}"; do [ -f $LOG/$n.log ] && { echo "=== $n (last 60 lines)"; tail -60 $LOG/$n.log; }; done
  exit 1
fi
