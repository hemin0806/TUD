#!/usr/bin/env bash
# Create the Python environment for TUD at vla_arena/models/openpi/.venv.
#
#   bash scripts/setup_env.sh
#
# Requires uv (https://docs.astral.sh/uv/) and git. uv downloads Python 3.11 if
# it is not available. The environment holds the openpi stack (JAX + CUDA 12,
# flax, lerobot, ...) plus the VLA-Arena simulator (robosuite, mujoco, bddl).
set -euo pipefail

TUD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENPI_DIR="${TUD_ROOT}/vla_arena/models/openpi"

command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }

cd "${OPENPI_DIR}"
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11
uv pip install --python "${OPENPI_DIR}/.venv/bin/python" -e "${TUD_ROOT}"

echo
echo "[env] done. Use it with:"
echo "  export PYTHON=${OPENPI_DIR}/.venv/bin/python"
