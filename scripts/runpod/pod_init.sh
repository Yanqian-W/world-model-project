#!/usr/bin/env bash
# Run once after every Pod start:  bash scripts/runpod/pod_init.sh
# The container disk (apt packages, ~/.bashrc) is reset when the Pod stops; /workspace is kept.
#  - installs libegl1 (EGL loader that MuJoCo's headless rendering needs; not in the Runpod image)
#  - adds MUJOCO_GL/PYOPENGL_PLATFORM and the venv activation to ~/.bashrc, because SSH shells
#    do not inherit the environment variables set in the Pod template
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
if ! ldconfig -p | grep -q 'libEGL.so.1 '; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libegl1
fi
if ! grep -q 'MUJOCO_GL=egl' ~/.bashrc; then
  cat >> ~/.bashrc <<EOF
# world-model-project (added by scripts/runpod/pod_init.sh)
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
[ -f $repo/.venv/bin/activate ] && source $repo/.venv/bin/activate
EOF
fi
echo "pod ready: libEGL.so.1 present, ~/.bashrc configured (open a new shell or: source ~/.bashrc)"
