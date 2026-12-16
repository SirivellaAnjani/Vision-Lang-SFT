#!/bin/bash
#SBATCH --job-name=vlsft_tier1_stats
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Tier-1 Exploratory Statistical Analysis on Fir (CPU-only, 0 GPU cost, ~2-5 min).
# Merges one or more completed tier1-driver-* jobs (e.g., parallel N8, N5, N1, N3a jobs)
# against archived main Stage-T & Stage-V runs, computes D-037 clustered CIs/permutations
# and full D-119 N5 laterality statistics, and archives analysis/tier1-eval-* to /project.
#
# Required env var:
#   DRIVER_FROM - Space-separated finished tier1-driver-* analysis ID(s)

set -euo pipefail

: "${DRIVER_FROM:?DRIVER_FROM must be set to one or more tier1-driver-... analysis IDs}"
T_FROM="${T_FROM:-main-mgent-20261211-115922}"
V_FROM="${V_FROM:-main-mgenv-20261210-010525}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-tier1}"
TIER1_ARCHIVE_DIR="${TIER1_ARCHIVE_DIR:-${PROJECT_DIR}/archive-tier1}"
source "${CODE_DIR}/slurm/common_env.sh"

mkdir -p "${TIER1_ARCHIVE_DIR}/analysis"

T_START=$(date +%s)
echo "=== [09b_tier1_analysis_cpu] DRIVER_FROM=${DRIVER_FROM} | T_FROM=${T_FROM} | TIER1_ARCHIVE=${TIER1_ARCHIVE_DIR} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"
PY_TRAIN="${SLURM_TMPDIR}/envs/train/bin/python"
drac_pin_code

JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data" "${JOB_ROOT}/runs" "${JOB_ROOT}/analysis" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
export VLSFT_SERVER_ROOT="$JOB_ROOT"

if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${JOB_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${JOB_ROOT}/runs/${bn}"
    fi
  done
fi
if [[ -d "${ARCHIVE_DIR}/analysis" ]]; then
  for d in "${ARCHIVE_DIR}/analysis"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${JOB_ROOT}/analysis/${bn}" ]]; then
      ln -s "$d" "${JOB_ROOT}/analysis/${bn}"
    fi
  done
fi
if [[ -d "${TIER1_ARCHIVE_DIR}/runs" ]]; then
  for d in "${TIER1_ARCHIVE_DIR}/runs"/tier1-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${JOB_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${JOB_ROOT}/runs/${bn}"
    fi
  done
fi
if [[ -d "${TIER1_ARCHIVE_DIR}/analysis" ]]; then
  for d in "${TIER1_ARCHIVE_DIR}/analysis"/tier1-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${JOB_ROOT}/analysis/${bn}" ]]; then
      ln -s "$d" "${JOB_ROOT}/analysis/${bn}"
    fi
  done
fi

OUT_FILE="${SLURM_TMPDIR}/tier1_eval_out.txt"
rm -f "$OUT_FILE"

read -r -a DRIVER_ARR <<< "${DRIVER_FROM//,/ }"
"$PY_TRAIN" -m vlsft.analysis.tier1 \
  --server-root "$JOB_ROOT" \
  --t-from "$T_FROM" \
  --v-from "$V_FROM" \
  --driver-from "${DRIVER_ARR[@]}" \
  --out-file "$OUT_FILE"

OUT_DIR=$(tr -d '\r\n' < "$OUT_FILE")
AID=$(basename "$OUT_DIR")
drac_archive_folder "$OUT_DIR" "${TIER1_ARCHIVE_DIR}/analysis/${AID}"

T_END=$(date +%s)
echo "=== [09b_tier1_analysis_cpu] DONE: ${AID} in $((T_END - T_START))s ==="
