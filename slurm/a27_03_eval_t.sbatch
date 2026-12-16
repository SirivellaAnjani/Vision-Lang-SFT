#!/bin/bash
#SBATCH --job-name=vlsft_a27_evalt
#SBATCH --account=def-glaucia_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --exclude=fc10610,fc10611
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Ablation A27 (D-252) Stage-T (T20+T10) Checkpoint Pick + Generation + Sequential 1-GPU RadEval.
#
# Runs sequentially on 1x H100-80GB (BUG-FIR-16 safe: avoids parallel-wave I-C2 float-ULP conflicts):
#   1. Picks each of the 5 A27 seeds (1000..5000) at lowest F5 V-loss half-epoch checkpoint (D-031).
#   2. Generates 20 Stage-T passes (5 seeds x {T20, T10} x {real, no_image}; schema_version=2).
#   3. Scores all 20 passes in envs/score, seeding --cache-from with Main Stage-T & Stage-V pair caches.
#   4. Archives ONLY new a27-* runs and analysis/a27-evalt-* folders to /project/archive.
#
# Optional env vars:
#   MAIN_T_FROM     - Completed Main Stage-T analysis ID (default: main-mgent-20261211-115922)
#   MAIN_V_FROM     - Completed Main Stage-V analysis ID (default: main-mgenv-20261210-010525)
#   EXTRA_EVAL_ARGS - Extra CLI flags for vlsft.a27_eval (e.g. "--score-from a27-evalt-...",
#                     "--fill-from a27-evalt-...", "--no-score")

set -euo pipefail

MAIN_T_FROM="${MAIN_T_FROM:-main-mgent-20261211-115922}"
MAIN_V_FROM="${MAIN_V_FROM:-main-mgenv-20261210-010525}"
EXTRA_EVAL_ARGS="${EXTRA_EVAL_ARGS:-}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a27}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a27_03_eval_t] MAIN_T=${MAIN_T_FROM} MAIN_V=${MAIN_V_FROM} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root

# Build BOTH ephemeral venvs on node-local NVMe ($SLURM_TMPDIR)
drac_build_venv train "${SLURM_TMPDIR}/envs/train"
drac_build_venv score "${SLURM_TMPDIR}/envs/score"

PY_TRAIN="${SLURM_TMPDIR}/envs/train/bin/python"
export VLSFT_SCORE_PYTHON="${SLURM_TMPDIR}/envs/score/bin/python"
export VLSFT_SCORE_ENV="${SLURM_TMPDIR}/envs/score"
drac_check_cuda_sanity "$VLSFT_SCORE_PYTHON"
drac_pin_code

# Stage read-only models + datasets + scorers onto node-local NVMe ($SLURM_TMPDIR)
JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data" "${JOB_ROOT}/models"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/open-i-790f3151/" "${JOB_ROOT}/data/open-i-790f3151/"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct/" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct/"
cp "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct.sha256" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct.sha256"
if [[ -d "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5" ]]; then
  rsync -rl --times --whole-file "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5/" "${JOB_ROOT}/models/GREEN-RadLlama2-7b-832389d5/"
  cp "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5.sha256" "${JOB_ROOT}/models/GREEN-RadLlama2-7b-832389d5.sha256"
fi
if [[ -d "${PROJECT_DIR}/models/scorers-v1" ]]; then
  rsync -rl --times --whole-file "${PROJECT_DIR}/models/scorers-v1/" "${JOB_ROOT}/models/scorers-v1/"
  cp "${PROJECT_DIR}/models/scorers-v1.sha256" "${JOB_ROOT}/models/scorers-v1.sha256"
fi
if [[ -d "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8" ]]; then
  rsync -rl --times --whole-file "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8/" "${JOB_ROOT}/models/nltk-punkt_tab-4f15a3d8/"
  cp "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8.sha256" "${JOB_ROOT}/models/nltk-punkt_tab-4f15a3d8.sha256"
fi
export VLSFT_SERVER_ROOT="$JOB_ROOT"
# Models & scorers are already staged onto node-local NVMe ($JOB_ROOT/models) (BUG-FIR-11).
export VLSFT_LOCAL_MODELS=off

# Symlink archived a27-* and main-* runs & analyses from /project into $ACTIVE_ROOT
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
        ln -s "$d" "$dst"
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
        ln -s "$d" "$dst"
      fi
    done
  fi
done

STAMP_FILE="${SLURM_TMPDIR}/a27_eval_start.stamp"
touch "$STAMP_FILE"

CMD=(
  "$PY_TRAIN" -m vlsft.a27_eval
  --server-root "$JOB_ROOT"
  --gpu 0
)
if [[ -n "$MAIN_T_FROM" ]]; then
  CMD+=(--main-t-from "$MAIN_T_FROM")
fi
if [[ -n "$MAIN_V_FROM" ]]; then
  CMD+=(--main-v-from "$MAIN_V_FROM")
fi
if [[ -n "$EXTRA_EVAL_ARGS" ]]; then
  read -r -a EXTRA_ARR <<< "$EXTRA_EVAL_ARGS"
  if [[ ${#EXTRA_ARR[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARR[@]}")
  fi
fi

archive_new_a27_outputs() {
  local mode="$1"
  echo "=== [a27_03_eval_t] Archiving (${mode}) new a27-* runs & analyses -> ${ARCHIVE_DIR} ==="
  while IFS= read -r d; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    drac_archive_folder "$d" "${ARCHIVE_DIR}/runs/${bn}"
  done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d -name "a27-*" -newer "$STAMP_FILE" | sort)

  while IFS= read -r d; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    drac_archive_folder "$d" "${ARCHIVE_DIR}/analysis/${bn}"
  done < <(find "${ACTIVE_ROOT}/analysis" -mindepth 1 -maxdepth 1 -type d -name "a27-*" -newer "$STAMP_FILE" | sort)
}

SIGUSR1_FIRED=0
EMERGENCY_ARCHIVED=0
trap 'SIGUSR1_FIRED=1; echo "=== [a27_03_eval_t] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

echo "=== Running: ${CMD[*]} ==="
set +e
"${CMD[@]}" &
CMD_PID=$!
EVAL_RC=0
while true; do
  wait "$CMD_PID"
  WAIT_RC=$?
  if ! kill -0 "$CMD_PID" 2>/dev/null; then
    EVAL_RC=$WAIT_RC
    break
  fi
  if (( SIGUSR1_FIRED == 1 && EMERGENCY_ARCHIVED == 0 )); then
    archive_new_a27_outputs "sigusr1-snapshot" || true
    EMERGENCY_ARCHIVED=1
  fi
done
set -e

archive_new_a27_outputs "final"

T_END=$(date +%s)
echo "=== [a27_03_eval_t] Finished in $((T_END - T_START))s (rc=${EVAL_RC}) ==="
exit "$EVAL_RC"
