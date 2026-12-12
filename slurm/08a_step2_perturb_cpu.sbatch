#!/bin/bash
#SBATCH --job-name=vlsft_step2_prep
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Step 2 Phase A (CPU-only, 0 GPU cost, ~20s):
# Generates D-147 comparator perturbations (20 main-pc-* runs across 4 comparators x 5 seeds),
# surfaces the mandatory D-200 40-edit validity read sheet + blank answer CSV BEFORE scoring,
# and archives everything cleanly to /project/def-glaucia/$USER/dlproject/archive/.

set -euo pipefail

T_FROM="${T_FROM:-main-mgent-20261211-115922}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [08a_step2_perturb_cpu] T_FROM=${T_FROM} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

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

STAMP_FILE="${SLURM_TMPDIR}/prep_start.stamp"
touch "$STAMP_FILE"
OUT_FILE="${SLURM_TMPDIR}/step2_prep_out.txt"
rm -f "$OUT_FILE"

"$PY_TRAIN" -m vlsft.step2_perturb \
  --server-root "$JOB_ROOT" \
  --t-from "$T_FROM" \
  --out-file "$OUT_FILE"

OUT_DIR=$(tr -d '\r\n' < "$OUT_FILE")
AID=$(basename "$OUT_DIR")

# Archive all newly generated main-pc-* run folders + analysis/main-step2prep-*
while IFS= read -r d; do
  [[ -d "$d" ]] || continue
  bn=$(basename "$d")
  drac_archive_folder "$d" "${ARCHIVE_DIR}/runs/${bn}"
done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d -name 'main-pc-*' -newer "$STAMP_FILE" | sort)

drac_archive_folder "$OUT_DIR" "${ARCHIVE_DIR}/analysis/${AID}"

T_END=$(date +%s)
echo "=== [08a_step2_perturb_cpu] DONE: ${AID} in $((T_END - T_START))s ==="
echo "=== NEXT (D-200 gate BEFORE GPU scoring): inspect step2_prep.json & read_sheet.md ==="
