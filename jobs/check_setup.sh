#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/grace_env.sh"

PYTHON_BIN="${SID_PYTHON:-python}"
TORCHRUN_BIN="${SID_TORCHRUN:-$(command -v torchrun || true)}"

echo "Unified Repo Root:  ${REPO_ROOT}"
echo "Python:             ${PYTHON_BIN}"
echo "Torchrun:           ${TORCHRUN_BIN}"
echo "HF_HOME:            ${HF_HOME}"
echo "HF_HUB_CACHE:       ${HF_HUB_CACHE:-}"
echo "HF_DATASETS_CACHE:  ${HF_DATASETS_CACHE:-}"
echo "-----------------------------------"

"${PYTHON_BIN}" - <<'PY'
import os
import torch

print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    for idx in range(torch.cuda.device_count()):
        print(f"gpu[{idx}]:", torch.cuda.get_device_name(idx))

print("-----------------------------------")
print("Checking required directories...")

required = [
    os.path.join(os.environ["REPO_ROOT"], name)
    for name in ["data", "checkpoints", "models", "results"]
]

for path in required:
    status = "OK" if os.path.exists(path) else "MISSING"
    print(f"[{status}] {path}")

print("-----------------------------------")
print("Checking optional eval dataset caches...")

optional = [
    os.path.join(os.environ.get("HF_DATASETS_CACHE", ""), "wikitext"),
    os.path.join(os.environ.get("HF_DATASETS_CACHE", ""), "cais___mmlu"),
]

for path in optional:
    if not path:
        continue
    status = "OK" if os.path.exists(path) else "MISSING"
    print(f"[{status}] {path}")
PY
