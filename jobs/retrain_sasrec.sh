#!/usr/bin/env bash
# Submit SASRec retraining (Phase A of recovery) for Beauty and Sports on Grace.
# Optionally chain RQ-VAE retraining (Phase B) once SASRec succeeds.
#
# Usage (run on a Grace login node from the repo root):
#   bash jobs/retrain_sasrec.sh                  # SASRec only, both datasets
#   bash jobs/retrain_sasrec.sh --with-rqvae     # also chain RQ-VAE retrain
#   bash jobs/retrain_sasrec.sh --datasets beauty
#
# Env overrides (defaults match orchestrate.py):
#   SLURM_ACCOUNT       — required if Grace partition demands it
#   SLURM_PARTITION     — e.g. gpu
#   SID_TIME_GPU        — walltime per job (default 04:00:00; SASRec 300ep ~2h)
#   SID_CPUS_PER_GPU    — default 24
#   SID_MEM_PER_GPU     — default 180G

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/grace_env.sh"

DATASETS=("beauty" "sports")
WITH_RQVAE=0
RQVAE_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-rqvae) WITH_RQVAE=1; shift ;;
    --rqvae-only) RQVAE_ONLY=1; WITH_RQVAE=1; shift ;;
    --datasets)   IFS=',' read -r -a DATASETS <<< "$2"; shift 2 ;;
    -h|--help)    sed -n '1,20p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

TIME_GPU="${SID_TIME_GPU:-04:00:00}"
CPUS_PER_GPU="${SID_CPUS_PER_GPU:-24}"
MEM_PER_GPU="${SID_MEM_PER_GPU:-180G}"
LOGS_DIR="${REPO_ROOT}/logs/retrain_sasrec"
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

declare -A SASREC_IDS
if [[ "${RQVAE_ONLY}" != "1" ]]; then
  for ds in "${DATASETS[@]}"; do
    jid=$(submit "sasrec_${ds}" "" "python scripts/02_train_sasrec.py data=${ds}")
    echo "  -> jobid ${jid}"
    SASREC_IDS["${ds}"]="${jid}"
  done
fi

if [[ "${WITH_RQVAE}" == "1" ]]; then
  for ds in "${DATASETS[@]}"; do
    deps="${SASREC_IDS[${ds}]:-}"
    jid=$(submit "rqvae_${ds}" "${deps}" "python scripts/03_train_rqvae.py data=${ds}")
    echo "  -> jobid ${jid}"
  done
fi

echo "All jobs submitted. Logs: ${LOGS_DIR}"
echo "Track with: squeue -u \$USER"
