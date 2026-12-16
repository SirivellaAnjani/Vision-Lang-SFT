#!/bin/bash
#SBATCH --job-name=a15_eval_t
#SBATCH --account=def-glaucia_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --exclude=fc10610,fc10611
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Ablation A15 (D-168) Stage-T Generation + Sequential 1x H100 Offline RadEval/GREEN Scoring.
# Runs vlsft.a15_eval on 1x H100-80GB (sequential scoring avoids cross-card I-C2 conflicts,
# BUG-FIR-16; --exclude=fc10610,fc10611 avoids faulted nodes, BUG-FIR-17).
#
# Env vars:
#   A15_LR          - chosen A15 LoRA LR (default: 2e-4)
#   MAIN_T_FROM     - completed main Stage-T analysis ID (default: main-mgent-20261211-115922)
#   DONOR_MAP       - optional explicit donor_maps run ID (auto-detected if omitted)
#   EXTRA_EVAL_ARGS - e.g. "--score-from <a15-eval-...>" or "--no-donor" or "--no-e5"

set -euo pipefail

A15_LR="${A15_LR:-2e-4}"
MAIN_T_FROM="${MAIN_T_FROM:-main-mgent-20261211-115922}"
DONOR_MAP="${DONOR_MAP:-}"
EXTRA_EVAL_ARGS="${EXTRA_EVAL_ARGS:-}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a15}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a15_03_eval_t] A15_LR=${A15_LR} MAIN_T_FROM=${MAIN_T_FROM} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root

drac_build_venv train "${SLURM_TMPDIR}/envs/train"
drac_build_venv score "${SLURM_TMPDIR}/envs/score"

PY_TRAIN="${SLURM_TMPDIR}/envs/train/bin/python"
export VLSFT_SCORE_PYTHON="${SLURM_TMPDIR}/envs/score/bin/python"
export VLSFT_SCORE_ENV="${SLURM_TMPDIR}/envs/score"
drac_check_cuda_sanity "$VLSFT_SCORE_PYTHON"
drac_pin_code

# Stage read-only models + datasets onto local NVMe ($SLURM_TMPDIR)
JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data" "${JOB_ROOT}/models"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/open-i-790f3151/" "${JOB_ROOT}/data/open-i-790f3151/"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct/" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct/"
cp "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct.sha256" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct.sha256"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5/" "${JOB_ROOT}/models/GREEN-RadLlama2-7b-832389d5/"
cp "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5.sha256" "${JOB_ROOT}/models/GREEN-RadLlama2-7b-832389d5.sha256"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/scorers-v1/" "${JOB_ROOT}/models/scorers-v1/"
cp "${PROJECT_DIR}/models/scorers-v1.sha256" "${JOB_ROOT}/models/scorers-v1.sha256"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8/" "${JOB_ROOT}/models/nltk-punkt_tab-4f15a3d8/"
cp "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8.sha256" "${JOB_ROOT}/models/nltk-punkt_tab-4f15a3d8.sha256"
export VLSFT_SERVER_ROOT="$JOB_ROOT"
# Models and scorers are already staged on local NVMe ($JOB_ROOT/models) (BUG-FIR-11)
export VLSFT_LOCAL_MODELS=off

# Symlink archived a15-* runs, ALL *-score-* caches (prevents cross-track I-C2, BUG-FIR-18),
# and donor maps into ACTIVE_ROOT
if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/a15-* "${ARCHIVE_DIR}/runs"/*-score-* "${ARCHIVE_DIR}/runs"/main-prep-*-donormap-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/runs/${bn}" 2>/dev/null || true
    fi
  done
fi
if [[ -d "${ARCHIVE_DIR}/analysis" ]]; then
  for d in "${ARCHIVE_DIR}/analysis"/a15-* "${ARCHIVE_DIR}/analysis/${MAIN_T_FROM}"; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/analysis/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/analysis/${bn}" 2>/dev/null || true
    fi
  done
fi

STAMP_FILE="${SLURM_TMPDIR}/eval_start.stamp"
touch "$STAMP_FILE"

CMD=(
  "$PY_TRAIN" -m vlsft.a15_eval
  --lr "$A15_LR"
  --main-t-from "$MAIN_T_FROM"
  --gpus 0
  --no-push
  --server-root "$JOB_ROOT"
)
if [[ -n "$DONOR_MAP" ]]; then
  CMD+=(--donor-map "$DONOR_MAP")
fi
if [[ -n "$EXTRA_EVAL_ARGS" ]]; then
  read -r -a EXTRA_ARR <<< "$EXTRA_EVAL_ARGS"
  if [[ ${#EXTRA_ARR[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARR[@]}")
  fi
fi

archive_new_a15_outputs() {
  local mode="$1"
  echo "=== [a15_03_eval_t] Archiving (${mode}) new a15-* runs & analyses to ${ARCHIVE_DIR} ==="
  while IFS= read -r d; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    drac_archive_folder "$d" "${ARCHIVE_DIR}/runs/${bn}"
  done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d -name "a15-*" -newer "$STAMP_FILE" | sort)

  while IFS= read -r d; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    drac_archive_folder "$d" "${ARCHIVE_DIR}/analysis/${bn}"
  done < <(find "${ACTIVE_ROOT}/analysis" -mindepth 1 -maxdepth 1 -type d -name "a15-*" -newer "$STAMP_FILE" | sort)
}

SIGUSR1_FIRED=0
EMERGENCY_ARCHIVED=0
trap 'SIGUSR1_FIRED=1; echo "=== [a15_03_eval_t] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

echo "=== Running: ${CMD[*]} ==="
set +e
"${CMD[@]}" &
CMD_PID=$!
EV_RC=0
while true; do
  wait "$CMD_PID"
  WAIT_RC=$?
  if ! kill -0 "$CMD_PID" 2>/dev/null; then
    EV_RC=$WAIT_RC
    break
  fi
  if (( SIGUSR1_FIRED == 1 && EMERGENCY_ARCHIVED == 0 )); then
    archive_new_a15_outputs "sigusr1-snapshot" || true
    EMERGENCY_ARCHIVED=1
  fi
done
set -e

archive_new_a15_outputs "final"

T_END=$(date +%s)
echo "=== [a15_03_eval_t] Finished in $((T_END - T_START))s (rc=${EV_RC}) ==="
exit "$EV_RC"
