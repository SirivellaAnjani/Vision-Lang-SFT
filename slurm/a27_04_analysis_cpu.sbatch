#!/bin/bash
#SBATCH --job-name=vlsft_a27_stats
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Ablation A27 (D-252) CPU-Only Statistical Analysis & Markdown Report (0 GPU cost, ~2-5 min).
#
# Compares A27 two-view real vs Main Bt, A27 real vs Main frontal-only A1 real, and descriptive
# A27 Type (i) across all / two_view / one_view cuts and stripped / raw forms.
#
# Required env var:
#   A27_EVAL    - Completed a27-evalt-* analysis ID from slurm/a27_03_eval_t.sbatch
# Optional env var:
#   MAIN_T_FROM - Completed Main Stage-T analysis ID (default: main-mgent-20261211-115922)
#
# Usage:
#   sbatch --export=ALL,A27_EVAL=a27-evalt-YYYYMMDD-HHMMSS code-drac-a27/slurm/a27_04_analysis_cpu.sbatch

set -euo pipefail

: "${A27_EVAL:?A27_EVAL must be set to a completed a27-evalt-* analysis ID}"
MAIN_T_FROM="${MAIN_T_FROM:-main-mgent-20261211-115922}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a27}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a27_04_analysis_cpu] A27_EVAL=${A27_EVAL} MAIN_T=${MAIN_T_FROM} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"
PY_TRAIN="${SLURM_TMPDIR}/envs/train/bin/python"
drac_pin_code

JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
export VLSFT_SERVER_ROOT="$JOB_ROOT"

for prefix in a27 main; do
  if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
    for d in "${ARCHIVE_DIR}/runs/${prefix}"-*; do
      [[ -d "$d" ]] || continue
      bn=$(basename "$d")
      dst="${ACTIVE_ROOT}/runs/${bn}"
      if [[ -L "$dst" && ! -e "$dst" ]]; then
        rm -f "$dst"
      fi
      if [[ ! -e "$dst" && ! -L "$dst" ]]; then
        ln -s "$d" "$dst" 2>/dev/null || true
      fi
    done
  fi
  if [[ -d "${ARCHIVE_DIR}/analysis" ]]; then
    for d in "${ARCHIVE_DIR}/analysis/${prefix}"-*; do
      [[ -d "$d" ]] || continue
      bn=$(basename "$d")
      dst="${ACTIVE_ROOT}/analysis/${bn}"
      if [[ -L "$dst" && ! -e "$dst" ]]; then
        rm -f "$dst"
      fi
      if [[ ! -e "$dst" && ! -L "$dst" ]]; then
        ln -s "$d" "$dst" 2>/dev/null || true
      fi
    done
  fi
done

OUT_FILE="${SLURM_TMPDIR}/a27_analysis_out.txt"
rm -f "$OUT_FILE"

"$PY_TRAIN" -m vlsft.analysis.a27 \
  --server-root "$JOB_ROOT" \
  --a27-eval "$A27_EVAL" \
  --main-t "$MAIN_T_FROM" \
  --out-file "$OUT_FILE"

OUT_DIR=$(tr -d '\r\n' < "$OUT_FILE")
AID=$(basename "$OUT_DIR")
drac_archive_folder "$OUT_DIR" "${ARCHIVE_DIR}/analysis/${AID}"

T_END=$(date +%s)
echo "=== [a27_04_analysis_cpu] DONE: ${AID} in $((T_END - T_START))s ==="
