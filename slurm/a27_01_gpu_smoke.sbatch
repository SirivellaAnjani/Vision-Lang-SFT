#!/bin/bash
#SBATCH --job-name=vlsft_a27_smoke
#SBATCH --account=def-glaucia_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --exclude=fc10610,fc10611
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Ablation A27 (D-252) Mandatory 2-Step H100 80 GB GPU Smoke Gate.
#
# PLUMBING GATE, NOT A RESULT: run BEFORE submitting slurm/a27_02_train_array.sbatch.
# Verifies on full H100-80GB:
#   1. GPU health + CUDA fp16 matmul sanity + A27 config / eval key checks
#   2. TRL 0.25.0 DataCollatorForVisionLanguageModeling on an all-16 two-view batch (32 images)
#      AND a mixed 14 two-view + 2 frontal-only batch (30 images)
#   3. 2 steps of VLSFTTrainer at batch 16 (512*28^2 px per image, fp32 visual.merger):
#      measures peak_allocated_gib, peak_reserved_gib, sec_per_step_wall, finite loss & grads
#   4. Checkpoint-2 reload (bit-exact fp32 merger) + schema-v2 generation on 4 V cases
#      (2 two-view + 2 one-view) under both real and no_image
#   5. Durable Lustre /project archival of a27-smoke-* & smoke gen folders

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a27}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a27_01_gpu_smoke] Job ${SLURM_JOB_ID} | Host $(hostname) | CODE_DIR=${CODE_DIR} ==="

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root
drac_pin_code
drac_build_venv train "${SLURM_TMPDIR}/envs/train"

PY="${SLURM_TMPDIR}/envs/train/bin/python"
drac_check_cuda_sanity "$PY"

echo "=== [1/4] A27 Config & Key Checks ==="
"$PY" -m vlsft.a27_queue --check-only
"$PY" -m vlsft.a27_eval --check-only

echo "=== [2/4] Staging Open-i + Qwen2.5-VL-3B onto node-local NVMe ==="
JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data" "${JOB_ROOT}/models"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/open-i-790f3151/" "${JOB_ROOT}/data/open-i-790f3151/"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct/" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct/"
cp "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct.sha256" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct.sha256"
export VLSFT_SERVER_ROOT="$JOB_ROOT"
export VLSFT_LOCAL_MODELS=off

STAMP_FILE="${SLURM_TMPDIR}/a27_smoke_start.stamp"
touch "$STAMP_FILE"
SMOKE_OUT="${SLURM_TMPDIR}/a27_smoke_out.txt"
rm -f "$SMOKE_OUT"

echo "=== [3/4] Running Mandatory 2-Step Two-View H100 Smoke Gate ==="
set +e
CUDA_VISIBLE_DEVICES=0 "$PY" -m vlsft.a27_smoke \
  --server-root "$JOB_ROOT" \
  --batch "${A27_SMOKE_BATCH:-16}" \
  --steps "${A27_SMOKE_STEPS:-2}" \
  --out-file "$SMOKE_OUT"
SMOKE_RC=$?
set -e

echo "=== [4/4] Archiving A27 smoke folders -> ${ARCHIVE_DIR}/runs ==="
while IFS= read -r d; do
  [[ -d "$d" ]] || continue
  bn=$(basename "$d")
  drac_archive_folder "$d" "${ARCHIVE_DIR}/runs/${bn}"
done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d -name "a27-*" -newer "$STAMP_FILE" | sort)

T_END=$(date +%s)
echo "=== [a27_01_gpu_smoke] Finished in $((T_END - T_START))s (rc=${SMOKE_RC}) ==="
exit "$SMOKE_RC"
