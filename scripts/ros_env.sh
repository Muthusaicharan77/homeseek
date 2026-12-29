# Source (do not run) to work with the ROS workspace on the development laptop:
#   source scripts/ros_env.sh
# Activates the micromamba env "ros", sources the built workspace (if there is one) and puts the
# repo root on PYTHONPATH so that the nodes import homeseek.

_hs_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "${CONDA_DEFAULT_ENV:-}" != ros ]; then
    export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/mnt/work/mamba}"
    eval "$("${MAMBA_EXE:-/mnt/work/bin/micromamba}" shell hook -s bash)"
    micromamba activate ros
fi

if [ -f "$_hs_root/ros/install/setup.bash" ]; then
    source "$_hs_root/ros/install/setup.bash"
else
    echo "ros_env: no ros/install yet: cd ros && colcon build --symlink-install" >&2
fi

export PYTHONPATH="$_hs_root${PYTHONPATH:+:$PYTHONPATH}"
unset _hs_root
