#!/usr/bin/env bash
# Phase G probe: submit ONE strategy on ONE dataset, chain its eval, and watch
# for HR@5 > 0 before committing to the full sweep.
#
# Usage (run on a Grace login node from the repo root):
#   bash jobs/probe_strategy.sh                                  # cross_attn_t5 on beauty (default)
#   bash jobs/probe_strategy.sh --strategy qlora_llama --dataset beauty
#   bash jobs/probe_strategy.sh --strategy cross_attn_t5 --dataset beauty --extra "strategy.lora.rank=16"
#   bash jobs/probe_strategy.sh --no-eval                        # train only, skip eval
#
# Env overrides:
#   SLURM_ACCOUNT       — required if Grace partition demands it
#   SLURM_PARTITION     — e.g. gpu
#   SID_TIME_GPU        — walltime per job (default 16:00:00)
#   SID_CPUS_PER_GPU    — default 24
#   SID_MEM_PER_GPU     — default 180G

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/grace_env.sh"

STRATEGY="cross_attn_t5"
DATASET="beauty"
EXTRA=""
WITH_EVAL=1
EVAL_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --strategy)  STRATEGY="$2"; shift 2 ;;
    --dataset)   DATASET="$2"; shift 2 ;;
    --extra)     EXTRA="$2"; shift 2 ;;
    --no-eval)   WITH_EVAL=0; shift ;;
    --eval-only) EVAL_ONLY=1; WITH_EVAL=1; shift ;;
    -h|--help)   sed -n '1,20p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

TIME_GPU="${SID_TIME_GPU:-16:00:00}"
CPUS_PER_GPU="${SID_CPUS_PER_GPU:-24}"
MEM_PER_GPU="${SID_MEM_PER_GPU:-180G}"
LOGS_DIR="${REPO_ROOT}/logs/probe_strategy"
SCRIPTS_DIR="${REPO_ROOT}/results/slurm_scripts"
mkdir -p "${LOGS_DIR}" "${SCRIPTS_DIR}"

common_sbatch_args=(
  --ntasks=1
  --gres=gpu:1
  --cpus-per-task="${CPUS_PER_GPU}"
  --mem="${MEM_PER_GPU}"
  --time="${TIME_GPU}"
)
[[ -n "${SLURM_ACCOUNT:-}"   ]] && common_sbatch_args+=("--account=${SLURM_ACCOUNT}")
[[ -n "${SLURM_PARTITION:-}" ]] && common_sbatch_args+=("--partition=${SLURM_PARTITION}")

submit() {
  local name="$1"; shift
  local deps="$1"; shift
  local cmd="$*"

  local script_path="${SCRIPTS_DIR}/${name}.sh"
  cat > "${script_path}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd ${REPO_ROOT}
source jobs/grace_env.sh
${cmd}
EOF
  chmod +x "${script_path}"

  local args=("${common_sbatch_args[@]}"
              "--job-name=${name}"
              "--output=${LOGS_DIR}/${name}-%j.out"
              "--parsable")
  [[ -n "${deps}" ]] && args+=("--dependency=afterok:${deps}")

  echo "Submitting ${name}: ${cmd}" >&2
  local jid
  jid=$(sbatch "${args[@]}" "${script_path}")
  if [[ -z "${jid}" || ! "${jid}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: sbatch did not return a numeric job id for ${name} (got: '${jid}')" >&2
    exit 1
  fi
  echo "${jid}"
}

PROBE_NAME="probe_${STRATEGY}_${DATASET}"
TRAIN_EVAL_ARGS=""
LANG_EVAL_ARGS=""
if [[ "${STRATEGY}" == cross_attn_* ]]; then
  TRAIN_EVAL_ARGS=" training.eval_first_step=50 training.eval_sample_ratio=0.5"
  LANG_EVAL_ARGS=" --sample-ratio 0.5"
fi

train_jid=""
if [[ "${EVAL_ONLY}" != "1" ]]; then
  TRAIN_CMD="python scripts/04_run_strategy.py data=${DATASET} strategy=${STRATEGY}"
  TRAIN_CMD="${TRAIN_CMD}${TRAIN_EVAL_ARGS}"
  [[ -n "${EXTRA}" ]] && TRAIN_CMD="${TRAIN_CMD} ${EXTRA}"
  train_jid=$(submit "${PROBE_NAME}" "" "${TRAIN_CMD}")
  echo "  -> train jobid ${train_jid}"
fi

if [[ "${WITH_EVAL}" == "1" ]]; then
  EVAL_CMD="python scripts/05_eval_language.py --datasets ${DATASET} data=${DATASET} strategy=${STRATEGY}"
  EVAL_CMD="${EVAL_CMD}${LANG_EVAL_ARGS}"
  [[ -n "${EXTRA}" ]] && EVAL_CMD="${EVAL_CMD} ${EXTRA}"
  eval_jid=$(submit "${PROBE_NAME}_eval" "${train_jid}" "${EVAL_CMD}")
  echo "  -> eval  jobid ${eval_jid}"
fi

cat <<EOF

Probe submitted.
  Strategy: ${STRATEGY}
  Dataset:  ${DATASET}
  Walltime: ${TIME_GPU}
  Logs:     ${LOGS_DIR}

Watch with:
  squeue -u \$USER
  tail -f ${LOGS_DIR}/${PROBE_NAME}-${train_jid}.out
EOF
