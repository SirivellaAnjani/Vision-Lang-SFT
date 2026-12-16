#!/bin/bash
#SBATCH --job-name=vlsft_tier1_gpu
#SBATCH --account=def-glaucia_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=05:55:00
#SBATCH --exclude=fc10610,fc10611
#SBATCH --signal=B:USR1@600
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Tier-1 Zero-Training Follow-Up Generation + RadEval Scoring on Fir (1x H100, offline):
#   Tracks: N1 (CPU baselines), N8 (all-black A1), N3a (zero-shot base), N5 (horizontal-flip A1).
#   Recommended 2-phase workflow (zero cross-job I-C2 ULP drift + maximum PairCache reuse):
#     Phase A (parallel generation, --no-score): submit 4 independent 1x H100 jobs with
#       TRACKS=N8 EXTRA_ARGS=--no-score, TRACKS=N5 EXTRA_ARGS=--no-score,
#       TRACKS=N3a EXTRA_ARGS=--no-score, TRACKS=N1 EXTRA_ARGS=--no-score
#     Phase B (serialized scoring): submit ONE 1x H100 job with
#       TRACKS=all RESUME_FROM="<4 driver IDs from Phase A>"
#   Each job writes strictly to its own node-local $SLURM_TMPDIR/job_root/{runs,analysis}
#   and archives all new tier1-* folders to an ISOLATED Tier-1 archive directory:
#     TIER1_ARCHIVE_DIR="${PROJECT_DIR}/archive-tier1"
#   (NEVER into shared ${ARCHIVE_DIR}, so drac-main push scripts can never touch tier1-n1-*!)
#
# Optional env vars:
#   TRACKS            - "all" (default) or comma/space-separated subset of N1,N8,N3a,N5
#   T_FROM            - Stage-T main_gen analysis ID (default: main-mgent-20261211-115922)
#   V_FROM            - Stage-V main_gen analysis ID (default: main-mgenv-20261210-010525)
#   RESUME_FROM       - Optional space-separated earlier tier1-driver* IDs to resume from
#   EXTRA_ARGS        - Extra CLI flags for vlsft.tier1_driver (e.g. "--no-score")
#   GPUS              - Space-separated GPU indices (default: "0")
#   TIER1_ARCHIVE_DIR - Isolated archive root for tier1-* outputs (default: ${PROJECT_DIR}/archive-tier1)

set -euo pipefail

TRACKS="${TRACKS:-all}"
T_FROM="${T_FROM:-main-mgent-20261211-115922}"
V_FROM="${V_FROM:-main-mgenv-20261210-010525}"
RESUME_FROM="${RESUME_FROM:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
GPUS="${GPUS:-0}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-tier1}"
TIER1_ARCHIVE_DIR="${TIER1_ARCHIVE_DIR:-${PROJECT_DIR}/archive-tier1}"
source "${CODE_DIR}/slurm/common_env.sh"

mkdir -p "${TIER1_ARCHIVE_DIR}/runs" "${TIER1_ARCHIVE_DIR}/analysis"

T_START=$(date +%s)
echo "=== [09a_tier1_gen_score_gpu] TRACKS=${TRACKS} | T_FROM=${T_FROM} | GPUS=${GPUS} | TIER1_ARCHIVE=${TIER1_ARCHIVE_DIR} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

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

# Isolated node-local JOB_ROOT so parallel TRACKS jobs never collide on $SCRATCH or pair_cache scans.
JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data" "${JOB_ROOT}/models" "${JOB_ROOT}/runs" "${JOB_ROOT}/analysis" "${JOB_ROOT}/scratch"

# Stage immutable datasets, Qwen base weights, GREEN, scorers-v1, and nltk onto fast NVMe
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

# Symlink read-only archived main-* from shared ARCHIVE_DIR and prior tier1-* from TIER1_ARCHIVE_DIR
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

export VLSFT_SERVER_ROOT="$JOB_ROOT"
export VLSFT_LOCAL_MODELS=off

OUT_FILE="${SLURM_TMPDIR}/tier1_driver_out.txt"
rm -f "$OUT_FILE"

read -r -a GPU_ARR <<< "$GPUS"
read -r -a TRACK_ARR <<< "${TRACKS//,/ }"
CMD=(
  "$PY_TRAIN" -m vlsft.tier1_driver
  --server-root "$JOB_ROOT"
  --t-from "$T_FROM"
  --v-from "$V_FROM"
  --tracks "${TRACK_ARR[@]}"
  --gpus "${GPU_ARR[@]}"
  --out-file "$OUT_FILE"
)
if [[ -n "$RESUME_FROM" ]]; then
  read -r -a RESUME_ARR <<< "${RESUME_FROM//,/ }"
  if [[ ${#RESUME_ARR[@]} -gt 0 ]]; then
    CMD+=(--resume-from "${RESUME_ARR[@]}")
  fi
fi
if [[ -n "$EXTRA_ARGS" ]]; then
  read -r -a EXTRA_ARR <<< "$EXTRA_ARGS"
  if [[ ${#EXTRA_ARR[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARR[@]}")
  fi
fi

declare -A THIS_JOB_ARCHIVED=()

archive_new_tier1() {
  local mode="$1"
  echo "=== [09a_tier1_gen_score_gpu] Archiving (${mode}) new tier1-* outputs to ${TIER1_ARCHIVE_DIR} ==="
  local kind d bn dest key
  for kind in runs analysis; do
    # Strictly `-type d` skips symlinks to archived main-* / prior tier1-* folders
    while IFS= read -r d; do
      [[ -d "$d" && ! -L "$d" ]] || continue
      bn=$(basename "$d")
      dest="${TIER1_ARCHIVE_DIR}/${kind}/${bn}"
      key="${kind}/${bn}"
      if [[ -e "$dest" && -z "${THIS_JOB_ARCHIVED[$key]:-}" ]]; then
        echo "ERROR: archive collision: ${dest} already exists from another job; refusing to overwrite!" >&2
        return 1
      fi
      drac_archive_folder "$d" "$dest"
      THIS_JOB_ARCHIVED["$key"]=1
    done < <(find "${JOB_ROOT}/${kind}" -mindepth 1 -maxdepth 1 -type d -name 'tier1-*' | sort)
  done
}

SIGUSR1_FIRED=0
EMERGENCY_ARCHIVED=0
trap 'SIGUSR1_FIRED=1; echo "=== [09a_tier1_gen_score_gpu] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

echo "=== Running: ${CMD[*]} ==="
set +e
"${CMD[@]}" &
CMD_PID=$!
RC=0
while true; do
  wait "$CMD_PID"
  WAIT_RC=$?
  if ! kill -0 "$CMD_PID" 2>/dev/null; then
    RC=$WAIT_RC
    break
  fi
  if (( SIGUSR1_FIRED == 1 && EMERGENCY_ARCHIVED == 0 )); then
    archive_new_tier1 "sigusr1-snapshot" || true
    EMERGENCY_ARCHIVED=1
  fi
done
set -e

archive_new_tier1 "final"

if [[ -f "$OUT_FILE" ]]; then
  DRIVER_ID=$(basename "$(tr -d '\r\n' < "$OUT_FILE")")
  echo "=== [09a_tier1_gen_score_gpu] DRIVER_ID=${DRIVER_ID} ==="
fi

T_END=$(date +%s)
echo "=== [09a_tier1_gen_score_gpu] Finished in $((T_END - T_START))s (rc=${RC}) ==="
exit "$RC"
