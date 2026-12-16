#!/bin/bash
#SBATCH --job-name=a15_analysis
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Ablation A15 (D-168) CPU-only Statistical & Clinical Analysis (0 GPU cost, <=3h backfill).
# Runs vlsft.a15_analysis with D-037 clustering (G=729), 10,000 bootstrap draws,
# 100,000 sign-flip permutations, pathology MeSH heads, GREEN categories (a)-(f),
# template-collapse rates, and opposite-label donor swap flip stats.
#
# Required env var:
#   A15_EVAL - completed a15-eval-* analysis ID
# Optional env var:
#   MAIN_T   - completed main Stage-T analysis ID (default: main-mgent-20261211-115922)

set -euo pipefail

: "${A15_EVAL:?A15_EVAL must be set to the completed a15-eval-* analysis ID}"
MAIN_T="${MAIN_T:-main-mgent-20261211-115922}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a15}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a15_04_analysis_cpu] A15_EVAL=${A15_EVAL} MAIN_T=${MAIN_T} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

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
# Symlink Open-i shards read-only for lightweight (uid, MeSH) parquet column read
ln -s "${PROJECT_DIR}/data/open-i-790f3151" "${JOB_ROOT}/data/open-i-790f3151"
export VLSFT_SERVER_ROOT="$JOB_ROOT"

if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/a15-* "${ARCHIVE_DIR}/runs"/main-gen-* "${ARCHIVE_DIR}/runs"/main-score-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/runs/${bn}" 2>/dev/null || true
    fi
  done
fi
if [[ -d "${ARCHIVE_DIR}/analysis" ]]; then
  for d in "${ARCHIVE_DIR}/analysis/${A15_EVAL}" "${ARCHIVE_DIR}/analysis/${MAIN_T}"; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/analysis/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/analysis/${bn}" 2>/dev/null || true
    fi
  done
fi

OUT_FILE="${SLURM_TMPDIR}/a15_analysis_out.txt"
rm -f "$OUT_FILE"

"$PY" -m vlsft.a15_analysis \
  --a15-eval "$A15_EVAL" \
  --main-t "$MAIN_T" \
  --server-root "$JOB_ROOT" \
  --out-file "$OUT_FILE"

OUT_DIR=$(tr -d '\r\n' < "$OUT_FILE")
AID=$(basename "$OUT_DIR")
drac_archive_folder "$OUT_DIR" "${ARCHIVE_DIR}/analysis/${AID}"

T_END=$(date +%s)
echo "=== [a15_04_analysis_cpu] DONE: ${AID} in $((T_END - T_START))s ==="
