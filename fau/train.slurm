#!/bin/bash -l
# SmolVLA fine-tune on one GPU (NHR@FAU style Slurm script, template).
# EDIT: partition/gres for your cluster (check the NHR@FAU docs), dataset paths, steps.
#SBATCH --job-name=elrobot-smolvla
#SBATCH --gres=gpu:1                 # EDIT, e.g. gpu:a40:1 or gpu:a100:1 depending on the cluster
#SBATCH --partition=a40              # EDIT to a GPU partition you have access to
#SBATCH --time=08:00:00
#SBATCH --output=train-%j.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -euo pipefail

# If compute nodes need a proxy for Hugging Face downloads, set it here (see NHR@FAU docs):
# export http_proxy=http://proxy:80 https_proxy=http://proxy:80

cd "$SLURM_SUBMIT_DIR/sim"
export MUJOCO_GL=egl
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

nvidia-smi
.venv/bin/python train_sim.py \
    --parquets data/sim_pick.parquet \
    --steps 20000 --batch-size 32 --num-workers 6 \
    --save-every 2000 --log-every 50 \
    --output "checkpoints/run-$SLURM_JOB_ID"

# Headless evaluation in the sim (MP4s + success rate)
.venv/bin/python run_policy_sim.py --checkpoint "checkpoints/run-$SLURM_JOB_ID/final" \
    --episodes 20 --video-dir "data/policy_runs/run-$SLURM_JOB_ID"
