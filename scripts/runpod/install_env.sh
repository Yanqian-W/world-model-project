#!/usr/bin/env bash
# Build .venv from scratch on a Pod: same steps and pinned versions as scripts/setup.sh, but with uv,
# which downloads in parallel (pip from PyPI ran at ~1 MB/s on the Pod; the full install is ~3 GB).
#   bash scripts/runpod/install_env.sh        (after scripts/runpod/pod_init.sh, which provides libEGL)
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_LINK_MODE=copy MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
uv venv --python /usr/bin/python3.12 --seed .venv
uv pip install --python .venv/bin/python -r requirements-worldmodel-lock.txt
uv pip install --python .venv/bin/python -e . --no-deps
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python -c 'from cube_pick.varied_boxes import VariedBoxEnv; VariedBoxEnv(seed=0).close()'
echo 'Environment ready.'
