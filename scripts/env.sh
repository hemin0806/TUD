#!/usr/bin/env bash
# Shared environment for TUD scripts. Source it; do not execute it.
#   PYTHON           python of the openpi environment (default: python)
#   EXTRA_LD_PATH    prepended to LD_LIBRARY_PATH

TUD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TUD_ROOT
PYTHON="${PYTHON:-python}"

export PYTHONPATH="${TUD_ROOT}:${TUD_ROOT}/vla_arena/models/openpi/src:${TUD_ROOT}/vla_arena/models/openpi/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
if [ -n "${EXTRA_LD_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${EXTRA_LD_PATH}:${LD_LIBRARY_PATH:-}"
fi
if [ -z "${__EGL_VENDOR_LIBRARY_DIRS:-}" ] && [ -d /usr/share/glvnd/egl_vendor.d ]; then
    export __EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d
fi

export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONWARNINGS=ignore
export LEROBOT_SKIP_VERSION_CHECK=1
