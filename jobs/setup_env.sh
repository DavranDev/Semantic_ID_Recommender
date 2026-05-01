#!/usr/bin/env bash
set -euo pipefail

# One-time Grace bootstrap:
#   bash jobs/setup_env.sh
# Optional:
#   SID_PREFETCH_MODELS=1 bash jobs/setup_env.sh
#   SID_PREFETCH_EVAL_DATA=1 bash jobs/setup_env.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Since the whole repo is now natively in SCRATCH, we don't need a separate runtime root.
# We map it to REPO_ROOT just in case other SLURM scripts depend on this variable.
export SID_RUNTIME_ROOT="${REPO_ROOT}"

export HF_HOME="${HF_HOME:-${REPO_ROOT}/models}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HUB_CACHE}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}}"

# Create necessary directories directly within the repo root
mkdir -p \
  "${REPO_ROOT}/data" \
  "${REPO_ROOT}/checkpoints" \
  "${REPO_ROOT}/models" \
  "${HF_HUB_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${REPO_ROOT}/results/plots" \
  "${REPO_ROOT}/logs"

if command -v module >/dev/null 2>&1 && [[ -n "${SID_MODULES:-}" ]]; then
  module purge >/dev/null 2>&1 || true
  # shellcheck disable=SC2086
  module load ${SID_MODULES} || true
fi

create_conda_env() {
  local env_path="${REPO_ROOT}/conda_env"
  if ! command -v conda >/dev/null 2>&1 && [[ -z "${CONDA_EXE:-}" ]]; then
    return 1
  fi

  if [[ -n "${CONDA_EXE:-}" ]]; then
    # shellcheck disable=SC1091
    source "$(dirname "$(dirname "${CONDA_EXE}")")/etc/profile.d/conda.sh"
  else
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
  fi

  if [[ -d "${env_path}" ]]; then
    conda activate "${env_path}"
    return 0
  fi

  conda create -p "${env_path}" python=3.10 -y
  conda activate "${env_path}"
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install --upgrade \
    torch --index-url "${SID_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
  python -m pip install -r "${REPO_ROOT}/requirements.txt"
  return 0
}

create_venv_env() {
  local env_path="${REPO_ROOT}/venv"
  if [[ ! -d "${env_path}" ]]; then
    python3 -m venv "${env_path}"
  fi
  # shellcheck disable=SC1091
  source "${env_path}/bin/activate"
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install --upgrade \
    torch --index-url "${SID_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
  python -m pip install -r "${REPO_ROOT}/requirements.txt"
}

if ! create_conda_env; then
  echo "Conda was unavailable; falling back to a scratch-hosted venv." >&2
  create_venv_env
fi

if [[ "${SID_PREFETCH_MODELS:-0}" == "1" ]]; then
  python - <<'PY'
from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer

models = [
    ("google/flan-t5-xl", AutoModelForSeq2SeqLM),
    ("Qwen/Qwen2.5-7B", AutoModelForCausalLM),
]

for model_id, model_cls in models:
    try:
        print(f"Prefetching {model_id}...")
        AutoTokenizer.from_pretrained(model_id)
        model_cls.from_pretrained(model_id, torch_dtype="auto")
    except Exception as exc:
        print(f"Skipping {model_id}: {exc}")
PY
fi

if [[ "${SID_PREFETCH_EVAL_DATA:-0}" == "1" ]]; then
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 \
    python "${REPO_ROOT}/scripts/prefetch_eval_datasets.py"
fi

cat <<EOF
Grace setup complete.
Runtime & Repo Root:  ${REPO_ROOT}
HF datasets cache:    ${HF_DATASETS_CACHE}

Next commands:
  source jobs/grace_env.sh
  python scripts/orchestrate.py --mode full
EOF
