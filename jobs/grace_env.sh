#!/usr/bin/env bash
set -euo pipefail

# Shared runtime environment for Grace login-node commands and SLURM jobs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export REPO_ROOT
# Since everything now lives natively in Scratch, the Repo Root IS the Runtime Root.
export SID_RUNTIME_ROOT="${REPO_ROOT}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/models}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HUB_CACHE}}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Ensure directories exist directly in the project folder
mkdir -p \
  "${REPO_ROOT}/data" \
  "${REPO_ROOT}/checkpoints" \
  "${REPO_ROOT}/models" \
  "${HF_HUB_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${REPO_ROOT}/results/plots"

if command -v module >/dev/null 2>&1 && [[ -n "${SID_MODULES:-}" ]]; then
  module purge >/dev/null 2>&1 || true
  # shellcheck disable=SC2086
  module load ${SID_MODULES} >/dev/null 2>&1 || true
fi

activate_conda_env() {
  local env_path="${REPO_ROOT}/conda_env"
  if [[ ! -d "${env_path}" ]]; then
    return 1
  fi

  if [[ -n "${CONDA_EXE:-}" ]]; then
    # shellcheck disable=SC1091
    source "$(dirname "$(dirname "${CONDA_EXE}")")/etc/profile.d/conda.sh"
  elif command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
  else
    return 1
  fi

  conda activate "${env_path}"
}

activate_venv() {
  local venv_path="${REPO_ROOT}/venv"
  if [[ -d "${venv_path}" ]]; then
    # shellcheck disable=SC1091
    source "${venv_path}/bin/activate"
    return 0
  fi
  return 1
}

activate_conda_env || activate_venv || true

resolve_sid_python() {
  if [[ -x "${REPO_ROOT}/conda_env/bin/python" ]]; then
    printf '%s\n' "${REPO_ROOT}/conda_env/bin/python"
    return 0
  fi
  if [[ -x "${REPO_ROOT}/venv/bin/python" ]]; then
    printf '%s\n' "${REPO_ROOT}/venv/bin/python"
    return 0
  fi
  if command -v python >/dev/null 2>&1; then
    command -v python
    return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return 0
  fi
  return 1
}

resolve_sid_torchrun() {
  if [[ -x "${REPO_ROOT}/conda_env/bin/torchrun" ]]; then
    printf '%s\n' "${REPO_ROOT}/conda_env/bin/torchrun"
    return 0
  fi
  if [[ -x "${REPO_ROOT}/venv/bin/torchrun" ]]; then
    printf '%s\n' "${REPO_ROOT}/venv/bin/torchrun"
    return 0
  fi
  if command -v torchrun >/dev/null 2>&1; then
    command -v torchrun
    return 0
  fi
  return 1
}

if sid_python="$(resolve_sid_python)"; then
  export SID_PYTHON="${sid_python}"
  sid_python_dir="$(dirname "${sid_python}")"
  case ":${PATH}:" in
    *":${sid_python_dir}:"*) ;;
    *) export PATH="${sid_python_dir}:${PATH}" ;;
  esac
fi

if sid_torchrun="$(resolve_sid_torchrun)"; then
  export SID_TORCHRUN="${sid_torchrun}"
fi

if [[ "${SID_GRACE_ENV_VERBOSE:-0}" == "1" ]]; then
  "${SID_PYTHON:-python}" - <<'PY'
import os
print("Unified Repo/Runtime root:", os.environ.get("REPO_ROOT"))
print("HF_HOME:", os.environ.get("HF_HOME"))
print("HF_HUB_CACHE:", os.environ.get("HF_HUB_CACHE"))
print("HF_DATASETS_CACHE:", os.environ.get("HF_DATASETS_CACHE"))
print("SID_PYTHON:", os.environ.get("SID_PYTHON"))
print("SID_TORCHRUN:", os.environ.get("SID_TORCHRUN"))
PY
fi
