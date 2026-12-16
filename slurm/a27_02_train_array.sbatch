#!/bin/bash
#SBATCH --job-name=vlsft_a27_train
#SBATCH --account=def-glaucia_gpu
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:55:00
#SBATCH --exclude=fc10610,fc10611
#SBATCH --signal=B:USR1@600
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.err

# Ablation A27 (D-252) 5-Seed Two-View Training + F5 Val-NLL Array (5 x 1 H100-80GB).
#
# Run ONLY after slurm/a27_01_gpu_smoke.sbatch passes!
# If the 2-step smoke gate reports sec_per_step_wall <= 11s (~135 min total for 600 steps + F5),
# you may optionally pass --time=02:55:00 at sbatch time to enter Fir's <=3h (b1) backfill bucket.
#
# Idempotent skip (SKIP_IF_ARCHIVED=1 by default): if ARCHIVE_DIR/runs already contains BOTH
# a STATUS==done a27-train-A27-s<SEED>-* AND a matching STATUS==done a27-nll-A27-s<SEED>-*
# for this VLSFT_CODE_PIN, exits 0 immediately without burning GPU hours.
#
# Submit all 5 seeds:
#   sbatch code-drac-a27/slurm/a27_02_train_array.sbatch
# Re-submit a single failed task (e.g. task 2 = seed 3000):
#   sbatch --array=2 code-drac-a27/slurm/a27_02_train_array.sbatch

set -euo pipefail

SEEDS=(1000 2000 3000 4000 5000)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
if (( TASK_ID < 0 || TASK_ID >= ${#SEEDS[@]} )); then
  echo "[a27_02_train_array] ERROR: invalid TASK_ID=${TASK_ID}" >&2
  exit 2
fi
SEED="${SEEDS[$TASK_ID]}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac-a27}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [a27_02_train_array] Task ${TASK_ID}: A27 s${SEED} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root
drac_pin_code

SKIP_IF_ARCHIVED="${SKIP_IF_ARCHIVED:-1}"
if [[ "$SKIP_IF_ARCHIVED" == "1" && -d "${ARCHIVE_DIR}/runs" ]]; then
  SKIP_PY=$("$UV_BIN" python find --managed-python 3.11)
  if "$SKIP_PY" - "${ARCHIVE_DIR}/runs" "$SEED" "$VLSFT_CODE_PIN" <<'PYEOF'
import json, sys
from pathlib import Path

runs_dir, seed, want_pin = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]


def read_commit(d: Path) -> str:
    p = d / "code.txt"
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("commit:"):
            return line.split(":", 1)[1].strip()
    return ""


done_trains = set()
for d in runs_dir.glob(f"a27-train-A27-s{seed}-*"):
    st = d / "STATUS"
    if not (st.is_file() and st.read_text(encoding="utf-8").strip() == "done"):
        continue
    if read_commit(d) != want_pin:
        continue
    done_trains.add(d.name)

if not done_trains:
    sys.exit(1)

for d in runs_dir.glob(f"a27-nll-A27-s{seed}-*"):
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
    nsum = json.loads(ns.read_text(encoding="utf-8"))
    if (
        meta.get("parent_run") in done_trains
        and meta.get("arm_own_condition", True)
        and nsum.get("slice") == "V"
        and read_commit(d) == want_pin
    ):
        print(f"[a27_02_train_array] SKIP: A27 s{seed} already archived ({d.name} for {want_pin[:12]})")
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

# Stage read-only base model + Open-i onto node-local NVMe ($SLURM_TMPDIR) for zero Lustre read stalls.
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

STAMP_FILE="${SLURM_TMPDIR}/a27_train_start.stamp"
touch "$STAMP_FILE"

archive_task_runs() {
  local mode="$1"
  local ids=""
  if [[ -f "$QUEUE_LOG" ]]; then
    ids=$("$PY" - "$QUEUE_LOG" <<'PYEOF'
import json, sys
from pathlib import Path

ids = []
for line in Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").splitlines():
    if '{"item"' not in line:
        continue
    try:
        rec = json.loads(line[line.index('{"item"'):])
    except Exception:
        continue
    for k in ("train_run", "nll_run"):
        v = rec.get(k)
        if v:
            ids.append(str(v))
for rid in dict.fromkeys(ids):
    print(rid)
PYEOF
    )
  fi
  if [[ -z "$ids" ]]; then
    ids=$(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d \
      \( -name "a27-train-A27-s${SEED}-*" -o -name "a27-nll-A27-s${SEED}-*" \) \
      -newer "$STAMP_FILE" -printf '%f\n' 2>/dev/null | sort || true)
  fi
  if [[ -n "$ids" ]]; then
    echo "=== [a27_02_train_array] Archiving (${mode}) for A27 s${SEED} -> ${ARCHIVE_DIR}/runs ==="
    while IFS= read -r rid; do
      [[ -n "$rid" ]] || continue
      drac_archive_folder "${ACTIVE_ROOT}/runs/${rid}" "${ARCHIVE_DIR}/runs/${rid}"
    done <<< "$ids"
  else
    echo "[a27_02_train_array] WARN (${mode}): no run folders found yet for A27 s${SEED}" >&2
  fi
}

SIGUSR1_FIRED=0
EMERGENCY_ARCHIVED=0
trap 'SIGUSR1_FIRED=1; echo "=== [a27_02_train_array] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

QUEUE_LOG="${SLURM_TMPDIR}/a27_queue_${TASK_ID}.log"
: > "$QUEUE_LOG"

set +e
CUDA_VISIBLE_DEVICES=0 "$PY" -m vlsft.a27_queue --server-root "$JOB_ROOT" "$SEED" > "$QUEUE_LOG" 2>&1 &
CMD_PID=$!
tail -n +1 -f "$QUEUE_LOG" &
TAIL_PID=$!

Q_RC=0
while true; do
  wait "$CMD_PID"
  WAIT_RC=$?
  if ! kill -0 "$CMD_PID" 2>/dev/null; then
    Q_RC=$WAIT_RC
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
echo "=== [a27_02_train_array] Task ${TASK_ID} (A27 s${SEED}) done in $((T_END - T_START))s (rc=${Q_RC}) ==="
exit "$Q_RC"
