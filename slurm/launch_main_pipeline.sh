#!/usr/bin/env bash
# Automated Fir Main-Run Pipeline Launcher (run on the Fir LOGIN node).
#
# Prevents stop/start drift and manual babysitting by:
#   1. Verifying clean git state & pinning VLSFT_CODE_PIN ONCE at submission time.
#   2. Checking staged immutable assets (Open-i, Qwen, frozen split/monitor/medoid, wheelhouses).
#   3. Submitting all 11 main training + F5 NLL tasks in parallel (04_main_train_array.sbatch).
#   4. Submitting CPU donor_maps (05b_donor_maps_cpu.sbatch) in parallel (needed later for Stage T).
#   5. Auto-chaining Stage V (05_main_gen_stage.sbatch, STAGE=V) with:
#        --dependency=afterok:<ARR_ID> --kill-on-invalid-dep=yes
#      so Stage V launches automatically the moment all 11 training tasks succeed (and cancels
#      cleanly if any task fails, never burning GPU time on incomplete runs).
#   6. Writing all Job IDs + pinned commit atomically to ${PROJECT_DIR}/logs/latest_main_jobs.sh.
#
# Usage:
#   PROJECT_DIR=/project/def-glaucia/$USER/dlproject \
#     bash code-drac/slurm/launch_main_pipeline.sh
#
# Optional env overrides:
#   GPU_ACCOUNT=def-glaucia_gpu # Slurm GPU account (confirmed on Fir)
#   CPU_ACCOUNT=def-glaucia_cpu # Slurm CPU account (confirmed on Fir)
#   ARRAY_SPEC=0-10            # Subset of array tasks (e.g. "0-4,10" or "3")
#   CHAIN_STAGE_V=1            # Set 0 to skip auto-chaining Stage V
#   SUBMIT_DONOR_MAPS=1        # Set 0 to skip CPU donor_maps job
#   MAIL_USER=you@domain.edu   # Optional Slurm email notifications
#   ALLOW_DIRTY=0              # Set 1 only for deliberate local experiments
#   DRY_RUN=0                  # Set 1 to print sbatch commands without submitting

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
ACTIVE_ROOT="${ACTIVE_ROOT:-${SCRATCH}/dlproject}"
GPU_ACCOUNT="${GPU_ACCOUNT:-def-glaucia_gpu}"
CPU_ACCOUNT="${CPU_ACCOUNT:-def-glaucia_cpu}"
ARRAY_SPEC="${ARRAY_SPEC:-0-10}"
CHAIN_STAGE_V="${CHAIN_STAGE_V:-1}"
SUBMIT_DONOR_MAPS="${SUBMIT_DONOR_MAPS:-1}"
MAIL_USER="${MAIL_USER:-}"
ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
DRY_RUN="${DRY_RUN:-0}"

echo "=== [launch_main_pipeline] Pre-flight checks ==="
if [[ ! -d "${CODE_DIR}/.git" ]]; then
  echo "ERROR: CODE_DIR is not a git repo: ${CODE_DIR}" >&2
  exit 2
fi

DIRTY=$(git -C "$CODE_DIR" status --porcelain)
if [[ -n "$DIRTY" && "$ALLOW_DIRTY" != "1" ]]; then
  echo "ERROR: ${CODE_DIR} has uncommitted changes (refusing to launch; set ALLOW_DIRTY=1 to override):" >&2
  echo "$DIRTY" >&2
  exit 2
fi

VLSFT_CODE_PIN=$(git -C "$CODE_DIR" rev-parse HEAD)
echo "Pinned commit: ${VLSFT_CODE_PIN} ($(git -C "$CODE_DIR" rev-parse --abbrev-ref HEAD))"

# Verify immutable prerequisites exist before spending queue wait
for req in \
  "${PROJECT_DIR}/data/open-i-790f3151.sha256" \
  "${PROJECT_DIR}/data/processed/split-v1/SHA256SUMS" \
  "${PROJECT_DIR}/data/processed/monitor_ids-v1/SHA256SUMS" \
  "${PROJECT_DIR}/data/processed/medoid-v1/SHA256SUMS" \
  "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct.sha256" \
  "${PROJECT_DIR}/wheelhouse_train"; do
  if [[ ! -e "$req" ]]; then
    echo "ERROR: missing required staged asset: ${req}" >&2
    echo "       Run 01_stage_assets_login.sh and 02_cpu_verify_and_p0.sbatch first." >&2
    exit 2
  fi
done

if [[ "$CHAIN_STAGE_V" == "1" ]]; then
  for req in \
    "${PROJECT_DIR}/wheelhouse_score" \
    "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5.sha256" \
    "${PROJECT_DIR}/models/scorers-v1.sha256"; do
    if [[ ! -e "$req" ]]; then
      echo "WARN: ${req} not found — skipping Stage V auto-chain (run 01_stage_assets_login.sh with STAGE_SCORERS=1, then submit 05_main_gen_stage.sbatch manually)." >&2
      CHAIN_STAGE_V=0
      break
    fi
  done
fi

mkdir -p "${PROJECT_DIR}/logs"

MAIL_ARGS=()
if [[ -n "$MAIL_USER" ]]; then
  MAIL_ARGS+=(--mail-user="$MAIL_USER")
fi

EXPORT_COMMON="ALL,PROJECT_DIR=${PROJECT_DIR},CODE_DIR=${CODE_DIR},ACTIVE_ROOT=${ACTIVE_ROOT},VLSFT_CODE_PIN=${VLSFT_CODE_PIN}"

submit_job() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY_RUN] sbatch $*" >&2
    echo "DRY_JID_$$"
    return 0
  fi
  local raw
  raw=$(sbatch --parsable "$@")
  # Strip optional ';cluster_name' suffix returned by multi-cluster Slurm (DRAC-BUGS #11)
  echo "${raw%%;*}"
}

echo "=== [1/3] Submitting 11-task parallel training + F5 NLL array (${ARRAY_SPEC}) ==="
ARR_ID=$(submit_job \
  --account="$GPU_ACCOUNT" \
  --array="$ARRAY_SPEC" \
  "${MAIL_ARGS[@]}" \
  --export="$EXPORT_COMMON" \
  "${CODE_DIR}/slurm/04_main_train_array.sbatch")
echo "  -> MAIN_TRAIN_ARRAY_ID=${ARR_ID}"

DONOR_ID=""
if [[ "$SUBMIT_DONOR_MAPS" == "1" ]]; then
  echo "=== [2/3] Submitting parallel CPU donor_maps (needed for Stage T) ==="
  DONOR_ID=$(submit_job \
    --account="$CPU_ACCOUNT" \
    "${MAIL_ARGS[@]}" \
    --export="$EXPORT_COMMON" \
    "${CODE_DIR}/slurm/05b_donor_maps_cpu.sbatch")
  echo "  -> DONOR_MAPS_JOB_ID=${DONOR_ID}"
fi

STAGE_V_ID=""
if [[ "$CHAIN_STAGE_V" == "1" ]]; then
  echo "=== [3/3] Auto-chaining Stage V (gen + parallel-card score + D-231) afterok:${ARR_ID} ==="
  STAGE_V_ID=$(submit_job \
    --account="$GPU_ACCOUNT" \
    --dependency="afterok:${ARR_ID}" \
    --kill-on-invalid-dep=yes \
    "${MAIL_ARGS[@]}" \
    --export="${EXPORT_COMMON},STAGE=V" \
    "${CODE_DIR}/slurm/05_main_gen_stage.sbatch")
  echo "  -> STAGE_V_JOB_ID=${STAGE_V_ID} (waits for all tasks in ${ARR_ID})"
fi

STATE_FILE="${PROJECT_DIR}/logs/latest_main_jobs.sh"
TMP_STATE="${STATE_FILE}.tmp.$$"
cat > "$TMP_STATE" <<EOF
# Generated by launch_main_pipeline.sh at $(date -u +%Y-%m-%dT%H:%M:%SZ)
export VLSFT_CODE_PIN="${VLSFT_CODE_PIN}"
export MAIN_TRAIN_ARRAY_ID="${ARR_ID}"
export DONOR_MAPS_JOB_ID="${DONOR_ID}"
export STAGE_V_JOB_ID="${STAGE_V_ID}"
EOF
mv "$TMP_STATE" "$STATE_FILE"

echo ""
echo "=== Pipeline submitted! Saved IDs to ${STATE_FILE} ==="
echo "Monitor live queue & estimated start times:"
echo "  squeue -u \"\$USER\" -o '%.12i %.18j %.8T %.10M %.10l %.19S %R'"
echo "Check completed tasks & resource efficiency:"
echo "  sacct -j ${ARR_ID} --format=JobID,JobName%18,State,Elapsed,MaxRSS,ExitCode"
echo "After training completes, verify integrity + A100-vs-H100 parity:"
echo "  python ${CODE_DIR}/scripts/drac_verify_main_runs.py --runs-dir ${PROJECT_DIR}/archive/runs"
