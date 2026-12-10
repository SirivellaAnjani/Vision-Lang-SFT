#!/bin/bash
#SBATCH --job-name=vlsft_main_gen
#SBATCH --account=def-glaucia_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Stage V or Stage T Main-Run Generation + RadEval Scoring + D-231 / D-255 Driver on Fir.
#
# Required env var:
#   STAGE          - "V" or "T"
# Optional env vars:
#   EXTRA_GEN_ARGS - Extra CLI args for vlsft.main_gen (e.g. "--no-score", "--score-from <ID>",
#                    "--f6-tag <40-hex> --v-from <ID> --donor-map <ID>", "--fill-from <ID>")
#   BUILD_DONOR_MAPS - Set "1" (Stage T) to run vlsft.donor_maps first if DONOR_MAP not given
#   GPUS           - Space-separated GPU indices (default: "0 1")
#
# Examples:
#   sbatch --export=ALL,STAGE=V code-drac/slurm/05_main_gen_stage.sbatch
#   sbatch --export=ALL,STAGE=T,EXTRA_GEN_ARGS="--f6-tag <hash> --v-from <V_ID> --donor-map <DM_ID>" code-drac/slurm/05_main_gen_stage.sbatch

set -euo pipefail

: "${STAGE:?STAGE must be set to V or T}"
GPUS="${GPUS:-0 1}"
EXTRA_GEN_ARGS="${EXTRA_GEN_ARGS:-}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [05_main_gen_stage] STAGE=${STAGE} | GPUS=${GPUS} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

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
# Models and scorers are already staged onto node-local NVMe ($JOB_ROOT/models); disable
# frozen.local_model_copy() so score.py doesn't make a redundant second 5.5 GB copy on $SLURM_TMPDIR.
export VLSFT_LOCAL_MODELS=off

# Ensure archived training/NLL/gen runs & analyses from /project are visible in $ACTIVE_ROOT
# even if /scratch was cleaned (required for --score-from / --fill-from / Stage T --v-from).
if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/runs/${bn}"
    fi
  done
fi
if [[ -d "${ARCHIVE_DIR}/analysis" ]]; then
  for d in "${ARCHIVE_DIR}/analysis"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/analysis/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/analysis/${bn}"
    fi
  done
fi

STAMP_FILE="${SLURM_TMPDIR}/gen_start.stamp"
touch "$STAMP_FILE"

read -r -a GPU_ARR <<< "$GPUS"
CMD=(
  "$PY_TRAIN" -m vlsft.main_gen
  --stage "$STAGE"
  --server-root "$JOB_ROOT"
  --no-push
  --gpus "${GPU_ARR[@]}"
)
if [[ -n "$EXTRA_GEN_ARGS" ]]; then
  read -r -a EXTRA_ARR <<< "$EXTRA_GEN_ARGS"
  if [[ ${#EXTRA_ARR[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARR[@]}")
  fi
fi

archive_new_outputs() {
  local mode="$1"
  echo "=== [05_main_gen_stage] Archiving (${mode}) new runs & analyses to ${ARCHIVE_DIR} ==="
  while IFS= read -r d; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    drac_archive_folder "$d" "${ARCHIVE_DIR}/runs/${bn}"
  done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d -newer "$STAMP_FILE" | sort)

  while IFS= read -r d; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    drac_archive_folder "$d" "${ARCHIVE_DIR}/analysis/${bn}"
  done < <(find "${ACTIVE_ROOT}/analysis" -mindepth 1 -maxdepth 1 -type d -newer "$STAMP_FILE" | sort)
}

SIGUSR1_FIRED=0
EMERGENCY_ARCHIVED=0
trap 'SIGUSR1_FIRED=1; echo "=== [05_main_gen_stage] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

echo "=== Running: ${CMD[*]} ==="
set +e
"${CMD[@]}" &
CMD_PID=$!
MG_RC=0
while true; do
  wait "$CMD_PID"
  WAIT_RC=$?
  if ! kill -0 "$CMD_PID" 2>/dev/null; then
    MG_RC=$WAIT_RC
    break
  fi
  if (( SIGUSR1_FIRED == 1 && EMERGENCY_ARCHIVED == 0 )); then
    archive_new_outputs "sigusr1-snapshot" || true
    EMERGENCY_ARCHIVED=1
  fi
done
set -e

archive_new_outputs "final"

T_END=$(date +%s)
echo "=== [05_main_gen_stage] Finished in $((T_END - T_START))s (rc=${MG_RC}) ==="
exit "$MG_RC"
