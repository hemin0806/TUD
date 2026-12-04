#!/usr/bin/env bash
# Train TUD on VLA-Arena L0.
#
#   TUD_PI0_BASE_PARAMS=/path/to/pi0_base/params CUDA_VISIBLE_DEVICES=0,1 \
#       bash scripts/train_tud.sh [configs/tud_l0.yaml]
#
# TUD_PI0_BASE_PARAMS defaults to gs://openpi-assets/checkpoints/pi0_base/params.
# The LeRobot dataset VLA-Arena/VLA_Arena_L0_L_lerobot_openpi is read from
# HF_LEROBOT_HOME (or downloaded from the Hugging Face Hub).
# Pass --overwrite to replace an existing run directory.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${TUD_ROOT}"

CONFIG="${1:-configs/tud_l0.yaml}"
shift || true
mkdir -p logs
LOG="logs/train_$(date +%Y%m%d_%H%M%S).log"

"${PYTHON}" vla_arena/models/openpi/trainer.py --config "${CONFIG}" "$@" 2>&1 | tee "${LOG}"
