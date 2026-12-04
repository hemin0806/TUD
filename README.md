# TUD on VLA-Arena

Code to train **TUD** on VLA-Arena, evaluate it with the online-threshold skip rule, and draw the success-rate vs. generalist-calls Pareto plot.

## Contents

```
configs/tud_l0.yaml           training config
assets/                       normalization stats for the L0 training data
scripts/setup_env.sh          create the Python environment (uv)
scripts/setup_assets.sh       download the VLA-Arena simulator assets
scripts/train_tud.sh          train
scripts/eval_tud.sh           evaluation (seeds x suites x percentiles) over GPUs
scripts/compute_norm_stats.py recompute normalization stats
tud/eval_tud.py               evaluate one suite
tud/plot_pareto.py            Pareto plot and result tables
vla_arena/vla_arena/          VLA-Arena simulator and benchmark
vla_arena/models/openpi/      trainer, TUD inference engine, and the openpi library
```

The TUD model is in `vla_arena/models/openpi/src/openpi/models/pi0_dual_qformer.py`.

## 1. Setup

Requirements:
- Linux with an NVIDIA GPU and a CUDA 12 driver.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) and git.
- About 15 GB of disk for the environment and assets. Training also needs about 35 GB for the dataset.

```bash
git clone https://github.com/hemin0806/TUD.git && cd TUD
bash scripts/setup_env.sh      # Python 3.11 env at vla_arena/models/openpi/.venv
bash scripts/setup_assets.sh   # simulator assets (~840 MB) from VLA-Arena
export PYTHON=$PWD/vla_arena/models/openpi/.venv/bin/python
```

Every script reads the interpreter from `PYTHON` and sets the rest of the environment through `scripts/env.sh`.

## 2. Training

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_tud.sh configs/tud_l0.yaml
```

- **Setting**: 30k steps, batch 32, initialized from π₀ base, on the VLA-Arena L0 dataset [`VLA-Arena/VLA_Arena_L0_L_lerobot_openpi`](https://huggingface.co/datasets/VLA-Arena/VLA_Arena_L0_L_lerobot_openpi).
- **Data**: downloaded from the Hugging Face Hub on first use. Set `HF_LEROBOT_HOME` to use a local copy.
- **Base weights**: read from `gs://openpi-assets/checkpoints/pi0_base/params`. Set `TUD_PI0_BASE_PARAMS` to use a local copy.
- **Checkpoints**: written to `checkpoints/pi0_dual_qformer_from_base_l0/tud_l0/<step>/` every 5000 steps and at the last step.
- **Overwriting a run**: add `--overwrite`.
- **Logging**: Weights & Biases (`wandb login` first). Set `wandb_enabled: false` in the YAML to turn it off.
- **Batch size**: must be divisible by the number of GPUs.

`assets/` already contains the normalization stats of the L0 dataset. If you change the data, recompute them:
```bash
source scripts/env.sh
$PYTHON scripts/compute_norm_stats.py --config-name pi0_dual_qformer_from_base_l0 --assets-base-dir assets
```

## 3. Evaluation

```bash
CKPT_DIR=checkpoints/pi0_dual_qformer_from_base_l0/tud_l0/29999 GPU_IDS="0 1 2 3" \
    bash scripts/eval_tud.sh                     # L0
CKPT_DIR=... GPU_IDS="0 1 2 3" TASK_LEVEL=1 bash scripts/eval_tud.sh   # L1, same checkpoint
```

- Choose the seeds (`SEEDS`), target percentiles α (`PCTS`), GPUs (`GPU_IDS`), and suites (`SUITES`) to run as space-separated lists, e.g. `SEEDS="1 2 3" PCTS="30 70"`.
- One process runs per job. Jobs are spread round-robin over `GPU_IDS`.
- Results go to `results/<timestamp>/l<level>_s<seed>/episodes_<suite>_skip_p<percentile>.pkl`, with logs in `logs/`.

## 4. Pareto plot

```bash
$PYTHON tud/plot_pareto.py \
    --run_dirs results/<timestamp>/l0_s1 results/<timestamp>/l0_s2 results/<timestamp>/l0_s3 \
    --out figures/pareto_l0.png
```

- Pass one result directory per seed.
- Plots success rate vs. generalist calls per episode for Overall and the four VLA-Arena domains, one point per target percentile α (mean ± std over seeds). The numbers are also saved as `.json` and `.csv`.

## Acknowledgements

This codebase builds on [openpi](https://github.com/Physical-Intelligence/openpi) and [VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena). We thank the authors for open-sourcing their work.

## Citation

```bibtex
@article{yang2026tud,
  title={Triggering Generalist Reasoning via Predictive Uncertainty for Dual-System VLA},
  author={Yang, Hyemin and Jeong, Wooseong and Lee, Giwon and Yoon, Kuk-Jin},
  journal={arXiv preprint arXiv:2610.05025},
  year={2026}
}
```
