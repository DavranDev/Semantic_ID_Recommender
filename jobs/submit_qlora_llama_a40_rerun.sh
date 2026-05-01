#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/grace_env.sh"

if [[ -f results/lora_qlora/manifest.json ]]; then
  cp results/lora_qlora/manifest.json \
    "results/lora_qlora/manifest.before_qlora_a40_rerun.$(date -u +%Y%m%dT%H%M%SZ).json"
fi

"${SID_PYTHON:-python}" scripts/submit_lora_qlora_suite.py \
  --mode submit \
  --strategies qlora_llama \
  --datasets beauty sports \
  --gpu-type a40 \
  --time-gpu 15:00:00 \
  --time-eval-gpu 5:00:00 \
  --cpus-per-gpu 12 \
  --eval-cpus-per-gpu 8 \
  --mem-per-gpu 64G \
  --eval-mem-per-gpu 64G \
  --max-steps 6000 \
  --eval-every-steps 400 \
  --eval-first-step 50 \
  --eval-sample-ratio 0.05 \
  --test-sample-ratio 0.3 \
  --early-stopping-patience 3 \
  --early-stopping-min-steps 500 \
  "$@"
