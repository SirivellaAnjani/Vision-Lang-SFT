#!/bin/bash
#SBATCH --job-name=a15_p7_decide
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Ablation A15 (D-168) P7 LR-Check Decision on CPU (0 GPU cost, ~1 min).
# Reads archived a15-train-A15-s9000-* and a15-nll-A15-s9000-* runs, runs vlsft.p7 (D-057),
# and archives analysis/a15-p7a15cos-* to /project/def-glaucia/$USER/dlproject/archive/analysis/.
#
# Optional env vars:
#   SEED=9000
#   EXTRA_P7_ARGS="--edge 4e-4:this_check"

set -euo pipefail

SEED="${SEED:-9000}"
EXTRA_P7_ARGS="${EXTRA_P7_ARGS:-}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a15}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a15_01b_p7_decide] SEED=${SEED} EXTRA_P7_ARGS=${EXTRA_P7_ARGS} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"
PY="${SLURM_TMPDIR}/envs/train/bin/python"
drac_pin_code

JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
export VLSFT_SERVER_ROOT="$JOB_ROOT"

if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/a15-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/runs/${bn}" 2>/dev/null || true
    fi
  done
fi

STAMP_FILE="${SLURM_TMPDIR}/p7_start.stamp"
touch "$STAMP_FILE"

CMD=(
  "$PY" -m vlsft.p7
  --arm A15
  --sched cosine
  --phase a15
  --seed "$SEED"
  --server-root "$JOB_ROOT"
)
if [[ -n "$EXTRA_P7_ARGS" ]]; then
  read -r -a EXTRA_ARR <<< "$EXTRA_P7_ARGS"
  if [[ ${#EXTRA_ARR[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARR[@]}")
  fi
fi

set +e
"${CMD[@]}"
P7_RC=$?
set -e

while IFS= read -r d; do
  [[ -d "$d" ]] || continue
  bn=$(basename "$d")
  drac_archive_folder "$d" "${ARCHIVE_DIR}/analysis/${bn}"
done < <(find "${ACTIVE_ROOT}/analysis" -mindepth 1 -maxdepth 1 -type d -name "a15-p7a15*" -newer "$STAMP_FILE" | sort)

T_END=$(date +%s)
echo "=== [a15_01b_p7_decide] Finished in $((T_END - T_START))s (rc=${P7_RC}) ==="
exit "$P7_RC"
