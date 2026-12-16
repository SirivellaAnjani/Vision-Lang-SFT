#!/bin/bash
#SBATCH --job-name=a15_lrcheck
#SBATCH --account=def-glaucia_gpu
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --exclude=fc10610,fc10611
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:55:00
#SBATCH --signal=B:USR1@600
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.err

# Ablation A15 (D-168) 3-LR Validation Check on Pilot Seed 9000 (D-057 / D-087).
#   Task 0: 5e-5   (D-057 grid low)
#   Task 1: 1e-4   (D-057 grid default)
#   Task 2: 2e-4   (D-057 grid high)
#   Task 3: 4e-4   (optional upper edge check: submit with --array=3 if 2e-4 wins D-057 rule 6)
#   Task 4: 2.5e-5 (optional lower edge check: submit with --array=4 if 5e-5 wins D-057 rule 6)
#
# Runs each LR on an isolated 1x H100-80GB node (~60-85 min total for train + F5 V NLL),
# strictly inside Fir's fast <=3h (b1) backfill bucket, with --exclude=fc10610,fc10611 (BUG-FIR-17).

set -euo pipefail

LRS=("5e-5" "1e-4" "2e-4" "4e-4" "2.5e-5")
LR_TAGS=("lr5e-5" "lr1e-4" "lr2e-4" "lr4e-4" "lr2p5e-5")
SEED="${SEED:-9000}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
if (( TASK_ID < 0 || TASK_ID >= ${#LRS[@]} )); then
  echo "[a15_01_lrcheck] ERROR: invalid TASK_ID=${TASK_ID}" >&2
  exit 2
fi
LR="${LRS[$TASK_ID]}"
LR_TAG="${LR_TAGS[$TASK_ID]}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a15}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a15_01_lrcheck] Task ${TASK_ID}: A15 s${SEED} lr=${LR} (${LR_TAG}) | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root
drac_pin_code

# Idempotent skip: if ARCHIVE_DIR/runs already has both a done train and done F5 V NLL run
# for this (SEED, LR_TAG, VLSFT_CODE_PIN), exit 0 immediately without burning GPU hours.
SKIP_IF_ARCHIVED="${SKIP_IF_ARCHIVED:-1}"
if [[ "$SKIP_IF_ARCHIVED" == "1" && -d "${ARCHIVE_DIR}/runs" ]]; then
  SKIP_PY=$("$UV_BIN" python find --managed-python 3.11)
  if "$SKIP_PY" - "${ARCHIVE_DIR}/runs" "$SEED" "$LR_TAG" "$VLSFT_CODE_PIN" <<'PYEOF'
import json, sys
from pathlib import Path

runs_dir, seed, lr_tag, want_pin = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]

def read_commit(d: Path) -> str:
    p = d / "code.txt"
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("commit:"):
            return line.split(":", 1)[1].strip()
    return ""

done_trains = set()
for d in runs_dir.glob(f"a15-train-A15-s{seed}-{lr_tag}-*"):
    st = d / "STATUS"
    if st.is_file() and st.read_text(encoding="utf-8").strip() == "done" and read_commit(d) == want_pin:
        done_trains.add(d.name)

if not done_trains:
    sys.exit(1)

for d in runs_dir.glob(f"a15-nll-A15-s{seed}-*"):
    st = d / "STATUS"
    rm = d / "run_meta.json"
    ns = d / "nll_summary.json"
    if not (
        st.is_file()
        and st.read_text(encoding="utf-8").strip() == "done"
        and rm.is_file()
        and ns.is_file()
    ):
        continue
    meta = json.loads(rm.read_text(encoding="utf-8"))
    summ = json.loads(ns.read_text(encoding="utf-8"))
    if (
        meta.get("parent_run") in done_trains
        and meta.get("arm_own_condition", True)
        and summ.get("slice") == "V"
        and read_commit(d) == want_pin
    ):
        print(f"[a15_01_lrcheck] SKIP: A15 s{seed} {lr_tag} already archived ({d.name})")
        sys.exit(0)
sys.exit(1)
PYEOF
  then
    exit 0
  fi
fi

drac_build_venv train "${SLURM_TMPDIR}/envs/train"
PY="${SLURM_TMPDIR}/envs/train/bin/python"
drac_check_cuda_sanity "$PY"

# Stage read-only base model + Open-i onto node-local NVMe ($SLURM_TMPDIR)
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

STAMP_FILE="${SLURM_TMPDIR}/run_start.stamp"
touch "$STAMP_FILE"
TRAIN_OUT="${SLURM_TMPDIR}/train_run.txt"
NLL_OUT="${SLURM_TMPDIR}/nll_run.txt"
STEP_LOG="${SLURM_TMPDIR}/a15_lrcheck_${TASK_ID}.log"
: > "$STEP_LOG"

archive_task_runs() {
  local mode="$1"
  local ids=()
  if [[ -s "$TRAIN_OUT" ]]; then
    ids+=("$(basename "$(tr -d '\r\n' < "$TRAIN_OUT")")")
  else
    while IFS= read -r rid; do
      [[ -n "$rid" ]] && ids+=("$rid")
    done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d \
      -name "a15-train-A15-s${SEED}-${LR_TAG}-*" \
      -newer "$STAMP_FILE" -printf '%f\n' 2>/dev/null | sort || true)
  fi
  if [[ -s "$NLL_OUT" ]]; then
    ids+=("$(basename "$(tr -d '\r\n' < "$NLL_OUT")")")
  else
    while IFS= read -r rid; do
      [[ -n "$rid" ]] && ids+=("$rid")
    done < <(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d \
      -name "a15-nll-A15-s${SEED}-V-${LR_TAG}-*" \
      -newer "$STAMP_FILE" -printf '%f\n' 2>/dev/null | sort || true)
  fi
  if [[ ${#ids[@]} -gt 0 ]]; then
    echo "=== [a15_01_lrcheck] Archiving (${mode}) -> ${ARCHIVE_DIR}/runs ==="
    for rid in "${ids[@]}"; do
      drac_archive_folder "${ACTIVE_ROOT}/runs/${rid}" "${ARCHIVE_DIR}/runs/${rid}"
    done
  else
    echo "[a15_01_lrcheck] WARN (${mode}): no a15 run folders found yet" >&2
  fi
}

SIGUSR1_FIRED=0
EMERGENCY_ARCHIVED=0
trap 'SIGUSR1_FIRED=1; echo "=== [a15_01_lrcheck] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

set +e
(
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=0 "$PY" -m vlsft.train \
    --arm A15 --phase a15 --seed "$SEED" --lr "$LR" --sched cosine \
    --server-root "$JOB_ROOT" --out-file "$TRAIN_OUT"
  TRAIN_DIR=$(tr -d '\r\n' < "$TRAIN_OUT")
  CUDA_VISIBLE_DEVICES=0 "$PY" -m vlsft.nll \
    --train-run "$TRAIN_DIR" --slice V --out-file "$NLL_OUT"
) > "$STEP_LOG" 2>&1 &
CMD_PID=$!
tail -n +1 -f "$STEP_LOG" &
TAIL_PID=$!

RC=0
while true; do
  wait "$CMD_PID"
  WAIT_RC=$?
  if ! kill -0 "$CMD_PID" 2>/dev/null; then
    RC=$WAIT_RC
    break
  fi
  if (( SIGUSR1_FIRED == 1 && EMERGENCY_ARCHIVED == 0 )); then
    archive_task_runs "sigusr1-snapshot" || true
    EMERGENCY_ARCHIVED=1
  fi
done
kill "$TAIL_PID" 2>/dev/null || true
wait "$TAIL_PID" 2>/dev/null || true
set -e

archive_task_runs "final"

T_END=$(date +%s)
echo "=== [a15_01_lrcheck] Task ${TASK_ID} (A15 s${SEED} lr=${LR}) done in $((T_END - T_START))s (rc=${RC}) ==="
exit "$RC"
