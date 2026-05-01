#!/usr/bin/env bash
#SBATCH --job-name=vocab_ext_t5_beauty_probe
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=360G
#SBATCH --time=09:00:00
#SBATCH --output=/scratch/user/davrandamkhan/Semantic_ID_Recommender/results/vocab_probe/slurm_logs/vocab_ext_t5_beauty_probe-%j.out

set -euo pipefail

REPO_ROOT="/scratch/user/davrandamkhan/Semantic_ID_Recommender"
cd "${REPO_ROOT}"

export SID_MODULES="${SID_MODULES:-Anaconda3/2024.02-1}"
if command -v module >/dev/null 2>&1; then
  module purge >/dev/null 2>&1 || true
  # shellcheck disable=SC2086
  module load ${SID_MODULES} >/dev/null 2>&1 || true
fi

# shellcheck disable=SC1091
source jobs/grace_env.sh

mkdir -p results/vocab_probe/slurm_logs results/vocab_probe/structured

PYTHON_BIN="${SID_PYTHON:-${REPO_ROOT}/conda_env/bin/python}"

"${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/04_run_strategy.py \
  --result-path results/vocab_probe/structured/vocab_ext_t5_beauty_probe.json \
  data=beauty \
  strategy=vocab_ext_t5 \
  training.max_steps=2500 \
  training.eval_every_steps=500 \
  training.early_stopping.enabled=true \
  training.early_stopping.patience=2
