#!/usr/bin/env bash
# Submit one strategy variant on one or both datasets, then optionally run
# language retention eval on the resulting checkpoints.
#
# Usage (run on a Grace login node from the repo root):
#   bash jobs/submit_strategy_variant.sh \
#     --strategy lora_t5 \
#     --extra "strategy.lora.rank=64" \
#     --datasets beauty,sports \
#     --partition gpu-a40 \
#     --time 24:00:00
#
#   bash jobs/submit_strategy_variant.sh \
#     --strategy qlora_llama \
#     --extra "strategy.lora.rank=64" \
#     --datasets beauty,sports \
#     --partition gpu-a40 \
#     --time 24:00:00
#
# Optional:
#   --name NAME           Custom SLURM job basename.
#   --no-eval             Skip scripts/05_eval_language.py.
#   --eval-only           Run eval only; do not retrain.
#   --distributed-gpus N  Launch training with torch.distributed.run.
#
# Env overrides:
#   SLURM_ACCOUNT       - passed through to sbatch if set
#   SID_CPUS_PER_GPU    - default 24
#   SID_MEM_PER_GPU     - default 180G

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/grace_env.sh"

STRATEGY=""
DATASETS="beauty,sports"
JOB_NAME=""
PARTITION="${SLURM_PARTITION:-}"
TIME_GPU="${SID_TIME_GPU:-24:00:00}"
CPUS_PER_GPU="${SID_CPUS_PER_GPU:-24}"
MEM_PER_GPU="${SID_MEM_PER_GPU:-180G}"
WITH_EVAL=1
EVAL_ONLY=0
DISTRIBUTED_GPUS=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --strategy) STRATEGY="$2"; shift 2 ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --name) JOB_NAME="$2"; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --time) TIME_GPU="$2"; shift 2 ;;
    --cpus-per-gpu) CPUS_PER_GPU="$2"; shift 2 ;;
    --mem-per-gpu) MEM_PER_GPU="$2"; shift 2 ;;
    --distributed-gpus) DISTRIBUTED_GPUS="$2"; shift 2 ;;
    --extra) EXTRA_ARGS+=("$2"); shift 2 ;;
    --no-eval) WITH_EVAL=0; shift ;;
    --eval-only) EVAL_ONLY=1; WITH_EVAL=1; shift ;;
    -h|--help) sed -n '1,40p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${STRATEGY}" ]]; then
  echo "--strategy is required" >&2
  exit 2
fi

if [[ -z "${JOB_NAME}" ]]; then
  JOB_NAME="${STRATEGY}"
  for extra in "${EXTRA_ARGS[@]}"; do
    if [[ "${extra}" == strategy.lora.rank=* ]]; then
      rank="${extra#strategy.lora.rank=}"
      JOB_NAME="${JOB_NAME}_r${rank}"
    fi
  done
fi

LOGS_DIR="${REPO_ROOT}/logs/submit_strategy_variant"
SCRIPTS_DIR="${REPO_ROOT}/results/slurm_scripts"
mkdir -p "${LOGS_DIR}" "${SCRIPTS_DIR}"

script_path="${SCRIPTS_DIR}/${JOB_NAME}.sh"

train_cmd=()
if [[ "${DISTRIBUTED_GPUS}" =~ ^[0-9]+$ ]] && [[ "${DISTRIBUTED_GPUS}" -gt 1 ]]; then
  train_cmd=(
    python -m torch.distributed.run --standalone "--nproc_per_node=${DISTRIBUTED_GPUS}"
    scripts/04_run_strategy.py
  )
else
  train_cmd=(python scripts/04_run_strategy.py)
fi
train_cmd+=("datasets=${DATASETS}" "strategy=${STRATEGY}")
for extra in "${EXTRA_ARGS[@]}"; do
  train_cmd+=("${extra}")
done

eval_cmd=(
  python scripts/05_eval_language.py
  "--datasets" "${DATASETS}"
  "datasets=${DATASETS}"
  "strategy=${STRATEGY}"
)
for extra in "${EXTRA_ARGS[@]}"; do
  eval_cmd+=("${extra}")
done

{
  printf '%s\n' '#!/usr/bin/env bash'
  printf '%s\n' 'set -euo pipefail'
  printf 'cd %q\n' "${REPO_ROOT}"
  printf '%s\n' 'source jobs/grace_env.sh'
  if [[ "${EVAL_ONLY}" != "1" ]]; then
    printf '%q ' "${train_cmd[@]}"
    printf '\n'
  fi
  if [[ "${WITH_EVAL}" == "1" ]]; then
    printf '%q ' "${eval_cmd[@]}"
    printf '\n'
  fi
} > "${script_path}"
chmod +x "${script_path}"

sbatch_args=(
  --parsable
  "--job-name=${JOB_NAME}"
  --ntasks=1
  --gres=gpu:1
  "--cpus-per-task=${CPUS_PER_GPU}"
  "--mem=${MEM_PER_GPU}"
  "--time=${TIME_GPU}"
  "--output=${LOGS_DIR}/${JOB_NAME}-%j.out"
)
[[ -n "${SLURM_ACCOUNT:-}" ]] && sbatch_args+=("--account=${SLURM_ACCOUNT}")
[[ -n "${PARTITION}" ]] && sbatch_args+=("--partition=${PARTITION}")

echo "Submitting ${JOB_NAME} from ${script_path}" >&2
echo "  datasets=${DATASETS}" >&2
echo "  strategy=${STRATEGY}" >&2
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  echo "  extra=${EXTRA_ARGS[*]}" >&2
fi
job_id="$(sbatch "${sbatch_args[@]}" "${script_path}")"
if [[ -z "${job_id}" || ! "${job_id}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: sbatch did not return a numeric job id (got '${job_id}')" >&2
  exit 1
fi

cat <<EOF
Submitted batch job ${job_id}
  Job name: ${JOB_NAME}
  Partition: ${PARTITION:-<cluster default>}
  Walltime: ${TIME_GPU}
  Datasets: ${DATASETS}
  Log dir: ${LOGS_DIR}

Track with:
  squeue -u \$USER
  tail -f ${LOGS_DIR}/${JOB_NAME}-${job_id}.out
EOF
