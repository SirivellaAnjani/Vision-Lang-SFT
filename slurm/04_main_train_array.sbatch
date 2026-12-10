#!/bin/bash
#SBATCH --job-name=vlsft_main_train
#SBATCH --account=def-glaucia_gpu
#SBATCH --array=0-10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:55:00
#SBATCH --signal=B:USR1@600
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.err

# Primary Fir Main-Run Training + F5 NLL Launcher (11 independent 1x H100-80GB array tasks).
#
# Why 11-task array on identical full h100:1 (CLAUDE.md rule 27 + DRAC b1 <=3h backfill):
#   - Each item runs as its own isolated 1-GPU job (~65-95 min for A1, ~12-18 min for Bt on H100).
#   - 02:55:00 sits strictly inside Fir's fastest <=3h (b1) backfill bucket.
#   - Keeping ALL 11 items (A1 + Bt) on identical full h100:1 preserves hardware symmetry across arms.
#   - One item failing never affects or delays the other 10 items.
#   - Idempotent skip (SKIP_IF_ARCHIVED=1 by default): if ARCHIVE_DIR/runs already has BOTH a
#     STATUS==done train run AND a STATUS==done F5 NLL run for this item + VLSFT_CODE_PIN, exits 0
#     immediately so re-running the array after partial failures never wastes GPU hours.
#   - Backgrounded wait loop + SIGUSR1@600 emergency snapshot (DRAC-BUGS-AND-GOTCHAS.md #8):
#     archives any completed train/F5 folders & checkpoints to /project before wall-clock kill.
#
# Submit all 11 items (prefer launch_main_pipeline.sh to auto-chain Stage V):
#   sbatch code-drac/slurm/04_main_train_array.sbatch
# Re-submit a single failed item (e.g. task 3):
#   sbatch --array=3 code-drac/slurm/04_main_train_array.sbatch
# Long-wait fallback for Bt tasks only (still full H100-80GB, shorter 45m backfill slot):
#   sbatch --array=5-9 --time=00:45:00 code-drac/slurm/04_main_train_array.sbatch

set -euo pipefail

ITEMS=(
  "A1:1000"
  "A1:2000"
  "A1:3000"
  "A1:4000"
  "A1:5000"
  "Bt:1000"
  "Bt:2000"
  "Bt:3000"
  "Bt:4000"
  "Bt:5000"
  "A1:1000:merger=1e-4"
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
if (( TASK_ID < 0 || TASK_ID >= ${#ITEMS[@]} )); then
  echo "[04_main_train_array] ERROR: invalid TASK_ID=${TASK_ID}" >&2
  exit 2
fi
ITEM="${ITEMS[$TASK_ID]}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [04_main_train_array] Task ${TASK_ID}: ${ITEM} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root
drac_pin_code

# Optional idempotent skip: if this exact item + VLSFT_CODE_PIN already has both a done train run
# and a done F5 NLL run in ARCHIVE_DIR/runs, exit 0 without burning GPU time.
SKIP_IF_ARCHIVED="${SKIP_IF_ARCHIVED:-1}"
if [[ "$SKIP_IF_ARCHIVED" == "1" && -d "${ARCHIVE_DIR}/runs" ]]; then
  SKIP_PY=$("$UV_BIN" python find --managed-python 3.11)
  if "$SKIP_PY" - "${ARCHIVE_DIR}/runs" "$ITEM" "$VLSFT_CODE_PIN" <<'PYEOF'
import json, re, sys
from pathlib import Path

runs_dir, item, want_pin = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
m = re.match(r"^(A1|Bt):(\d+)(?::merger=([0-9.eE+-]+))?$", item)
if not m:
    sys.exit(1)
arm, seed, mlr = m.group(1), int(m.group(2)), (float(m.group(3)) if m.group(3) else None)
want_mlr = mlr if mlr is not None else (1e-5 if arm == "A1" else None)

def read_commit(d: Path) -> str:
    p = d / "code.txt"
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("commit:"):
            return line.split(":", 1)[1].strip()
    return ""

done_trains = set()
for d in runs_dir.glob(f"main-train-{arm}-s{seed}-*"):
    st = d / "STATUS"
    if not (st.is_file() and st.read_text(encoding="utf-8").strip() == "done"):
        continue
    if read_commit(d) != want_pin:
        continue
    if arm == "A1":
        mm = re.search(r"-mlr(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)-", d.name)
        eff_mlr = float(mm.group(1)) if mm else 1e-5
        if abs(eff_mlr - want_mlr) > 1e-12:
            continue
    done_trains.add(d.name)

if not done_trains:
    sys.exit(1)

for d in runs_dir.glob(f"main-nll-{arm}-s{seed}-*"):
    st = d / "STATUS"
    rm = d / "run_meta.json"
    if not (st.is_file() and st.read_text(encoding="utf-8").strip() == "done" and rm.is_file()):
        continue
    meta = json.loads(rm.read_text(encoding="utf-8"))
    if meta.get("parent_run") in done_trains and read_commit(d) == want_pin:
        print(f"[04_main_train_array] SKIP: {item} already archived ({d.name} for {want_pin[:12]})")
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

STAMP_FILE="${SLURM_TMPDIR}/run_start.stamp"
touch "$STAMP_FILE"

ARM="${ITEM%%:*}"
REST="${ITEM#*:}"
SEED="${REST%%:*}"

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
  # Fallback (e.g. emergency SIGUSR1 mid-training before main_queue prints its final JSON):
  # match ONLY this task's (ARM, SEED) folders created after STAMP_FILE.
  if [[ -z "$ids" ]]; then
    ids=$(find "${ACTIVE_ROOT}/runs" -mindepth 1 -maxdepth 1 -type d \
      \( -name "main-train-${ARM}-s${SEED}-*" -o -name "main-nll-${ARM}-s${SEED}-*" \) \
      -newer "$STAMP_FILE" -printf '%f\n' 2>/dev/null | sort || true)
  fi
  if [[ -n "$ids" ]]; then
    echo "=== [04_main_train_array] Archiving (${mode}) for ${ITEM} -> ${ARCHIVE_DIR}/runs ==="
    while IFS= read -r rid; do
      [[ -n "$rid" ]] || continue
      drac_archive_folder "${ACTIVE_ROOT}/runs/${rid}" "${ARCHIVE_DIR}/runs/${rid}"
    done <<< "$ids"
  else
    echo "[04_main_train_array] WARN (${mode}): no run folders found yet for ${ITEM}" >&2
  fi
}

# Non-blocking SIGUSR1 trap (DRAC-BUGS-AND-GOTCHAS.md #8):
# main_queue runs in the background so `wait` returns immediately on SIGUSR1@600, letting us
# snapshot every completed half-epoch checkpoint onto /project while still allowing the job
# to finish cleanly if only a few minutes remain.
SIGUSR1_FIRED=0
EMERGENCY_ARCHIVED=0
trap 'SIGUSR1_FIRED=1; echo "=== [04_main_train_array] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

QUEUE_LOG="${SLURM_TMPDIR}/queue_${TASK_ID}.log"
: > "$QUEUE_LOG"

set +e
CUDA_VISIBLE_DEVICES=0 "$PY" -m vlsft.main_queue --server-root "$JOB_ROOT" "$ITEM" > "$QUEUE_LOG" 2>&1 &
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
echo "=== [04_main_train_array] Task ${TASK_ID} (${ITEM}) done in $((T_END - T_START))s (rc=${Q_RC}) ==="
exit "$Q_RC"
