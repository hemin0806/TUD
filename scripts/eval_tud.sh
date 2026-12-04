#!/usr/bin/env bash
# TUD evaluation. Every (seed, suite, target percentile) combination is one job;
# jobs run as separate processes, spread round-robin over GPU_IDS.
#
#   CKPT_DIR=/path/to/checkpoint/29999 GPU_IDS="0 1 2 3" bash scripts/eval_tud.sh
#   CKPT_DIR=... SEEDS="42" PCTS="30 70" SUITES="long_horizon" bash scripts/eval_tud.sh
#
# Output: ${OUT_ROOT}/l${TASK_LEVEL}_s<seed>/episodes_<suite>_skip_p<percentile>.pkl and logs/
#
# Settings are environment variables. Lists are space-separated: give as many
# values as you want.
#   CKPT_DIR (required)  checkpoint step directory (contains params/ and assets/)
#   GPU_IDS              GPUs to use, e.g. "0 1 2 3"            default "0"
#   SEEDS                seeds to run, e.g. "42" or "1 2 3"     default "42"
#   PCTS                 target percentiles to run, 0-100 (higher skips more),
#                        e.g. "50" or "30 70"                   default "10 20 30 40 50 60 70 80 90"
#   SUITES               VLA-Arena suites to run                default: all 11 suites
#   TASK_LEVEL           0 or 1 (L1 uses the same L0 checkpoint)    default 0
#   NUM_TRIALS           trials per task                        default 10
#   OUT_ROOT             output directory                       default results/<timestamp>
# Other settings (defaults):
#   FREQ 3, MAX_INTERVAL 20, ENSEMBLE_SIZE 5, SIGB_MEASURE_EVERY 2, DELTA_NUM_STEPS 1,
#   ONLINE_BUFFER_MAX 128, ONLINE_WARMUP 16, TRAIN_CONFIG_NAME pi0_dual_qformer_from_base_l0,
#   INIT_STATE_RANDOM 1 (set it empty to start every trial from the first initial state).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${TUD_ROOT}"

: "${CKPT_DIR:?set CKPT_DIR to the checkpoint step directory}"
TRAIN_CONFIG_NAME="${TRAIN_CONFIG_NAME:-pi0_dual_qformer_from_base_l0}"
TASK_LEVEL="${TASK_LEVEL:-0}"
SEEDS="${SEEDS:-42}"
PCTS="${PCTS:-10 20 30 40 50 60 70 80 90}"
SUITES="${SUITES:-long_horizon safety_hazard_avoidance safety_dynamic_obstacles safety_state_preservation safety_cautious_grasp safety_static_obstacles distractor_dynamic_distractors distractor_static_distractors extrapolation_preposition_combinations extrapolation_task_workflows extrapolation_unseen_objects}"
NUM_TRIALS="${NUM_TRIALS:-10}"
FREQ="${FREQ:-3}"
MAX_INTERVAL="${MAX_INTERVAL:-20}"
ENSEMBLE_SIZE="${ENSEMBLE_SIZE:-5}"
SIGB_MEASURE_EVERY="${SIGB_MEASURE_EVERY:-2}"
DELTA_NUM_STEPS="${DELTA_NUM_STEPS:-1}"
ONLINE_BUFFER_MAX="${ONLINE_BUFFER_MAX:-128}"
ONLINE_WARMUP="${ONLINE_WARMUP:-16}"
INIT_STATE_RANDOM="${INIT_STATE_RANDOM-1}"
GPU_IDS="${GPU_IDS:-0}"
OUT_ROOT="${OUT_ROOT:-results/$(date +%Y%m%d_%H%M%S)}"

# Deterministic GPU kernels, one CPU thread per process, no Hub access.
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1

read -r -a GPU_LIST <<< "${GPU_IDS}"
N_GPU=${#GPU_LIST[@]}

declare -a JOBS
for seed in ${SEEDS}; do
    for suite in ${SUITES}; do
        for pct in ${PCTS}; do
            JOBS+=("${seed} ${suite} skip_p${pct} ${pct}")
        done
    done
done
N_JOBS=${#JOBS[@]}

echo "[tud-eval] ckpt=${CKPT_DIR} level=${TASK_LEVEL} jobs=${N_JOBS} gpus=(${GPU_IDS})"
echo "[tud-eval] out=${OUT_ROOT}"

run_one() {
    local gpu=$1 seed=$2 suite=$3 label=$4 pct=$5
    local run_dir="${OUT_ROOT}/l${TASK_LEVEL}_s${seed}"
    mkdir -p "${run_dir}/logs"
    local tag="${suite}_${label}"
    echo "[GPU${gpu}] start s${seed} ${tag}"
    CUDA_VISIBLE_DEVICES=${gpu} MUJOCO_EGL_DEVICE_ID=${gpu} \
    "${PYTHON}" tud/eval_tud.py \
        --train_config_name "${TRAIN_CONFIG_NAME}" \
        --checkpoint_dir "${CKPT_DIR}" \
        --suite "${suite}" \
        --task_level "${TASK_LEVEL}" \
        --num_trials "${NUM_TRIALS}" \
        --seed "${seed}" \
        --freq "${FREQ}" \
        --max_interval "${MAX_INTERVAL}" \
        --target_percentile "${pct}" \
        --online_buffer_max "${ONLINE_BUFFER_MAX}" \
        --online_warmup "${ONLINE_WARMUP}" \
        --ensemble_size "${ENSEMBLE_SIZE}" \
        --sigB_measure_every "${SIGB_MEASURE_EVERY}" \
        --delta_num_steps "${DELTA_NUM_STEPS}" \
        ${INIT_STATE_RANDOM:+--init_state_offset_random} \
        --out_pickle "${run_dir}/episodes_${tag}.pkl" \
        --log_path "${run_dir}/logs/${tag}.log" \
        > "${run_dir}/logs/${tag}.stdout" 2>&1 \
        || echo "[GPU${gpu}] FAILED s${seed} ${tag} (see ${run_dir}/logs/${tag}.stdout)"
    echo "[GPU${gpu}] done  s${seed} ${tag}"
}

worker() {
    local w=$1 i=$1
    while [ "${i}" -lt "${N_JOBS}" ]; do
        read -r seed suite label pct <<< "${JOBS[$i]}"
        run_one "${GPU_LIST[$w]}" "${seed}" "${suite}" "${label}" "${pct}"
        i=$((i + N_GPU))
    done
}

for ((w = 0; w < N_GPU; w++)); do
    worker "${w}" &
done
wait
echo "[tud-eval] finished. Plot with: ${PYTHON} tud/plot_pareto.py --run_dirs ${OUT_ROOT}/l${TASK_LEVEL}_s*"
