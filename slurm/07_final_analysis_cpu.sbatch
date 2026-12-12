#!/bin/bash
#SBATCH --job-name=vlsft_final_stats
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Official Stage-T Final Statistical Analysis (CPU-only, 0 GPU cost, ~2-5 min).
# Runs vlsft.analysis.main with exact D-037 duplicate groups (split-v1/split.csv),
# 10,000 bootstrap draws, and 100,000 group sign-flip permutations.
# Archives analysis/main-final-* to /project/def-glaucia/$USER/dlproject/archive/analysis/.

set -euo pipefail

T_FROM="${T_FROM:-main-mgent-20261211-115922}"
V_FROM="${V_FROM:-main-mgenv-20261210-010525}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [07_final_analysis_cpu] T_FROM=${T_FROM} V_FROM=${V_FROM} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"
PY_TRAIN="${SLURM_TMPDIR}/envs/train/bin/python"
drac_pin_code

# Stage read-only processed split-v1 + symlink archived runs & analyses onto fast local JOB_ROOT
JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
export VLSFT_SERVER_ROOT="$JOB_ROOT"

if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/runs/${bn}" 2>/dev/null || true
    fi
  done
fi
if [[ -d "${ARCHIVE_DIR}/analysis" ]]; then
  for d in "${ARCHIVE_DIR}/analysis"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/analysis/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/analysis/${bn}" 2>/dev/null || true
    fi
  done
fi

OUT_FILE="${SLURM_TMPDIR}/final_analysis_out.txt"
rm -f "$OUT_FILE"

"$PY_TRAIN" -m vlsft.analysis.main \
  --server-root "$JOB_ROOT" \
  --t-from "$T_FROM" \
  --v-from "$V_FROM" \
  --out-file "$OUT_FILE"

OUT_DIR=$(tr -d '\r\n' < "$OUT_FILE")
AID=$(basename "$OUT_DIR")
drac_archive_folder "$OUT_DIR" "${ARCHIVE_DIR}/analysis/${AID}"

T_END=$(date +%s)
echo "=== [07_final_analysis_cpu] DONE: ${AID} in $((T_END - T_START))s ==="
