#!/bin/bash
#SBATCH --job-name=vlsft_main_train
#SBATCH --account=def-glaucia
#SBATCH --array=0-10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.err

# Primary Fir Main-Run Training + F5 NLL Launcher (11 independent 1x H100-80GB array tasks).
#
# Why 11-task array (CLAUDE.md rule 27 + DRAC b1 <=3h backfill):
#   - Each item runs as its own isolated 1-GPU job (~1-1.5h for A1, ~15 min for Bt on H100).
#   - Fits Fir's <=12 CPUs/GPU rule (AMD EPYC 9454, 48 cores / 4 H100s) and fast <=3h pool.
#   - One item failing never affects or delays the other 10 items.
#   - Archives BOTH main-train-* (including ALL 10 checkpoints!) and main-nll-* to /project
#     via `rsync -rv --times --no-g --no-p --whole-file` with STATUS copied last.
#
# Submit all 11 items:
#   sbatch code-drac/slurm/04_main_train_array.sbatch
# Re-submit a single failed item (e.g. task 3):
#   sbatch --array=3 code-drac/slurm/04_main_train_array.sbatch
# Optional Bt-only fast MIG override (tasks 5-9 need <25 GiB VRAM):
#   sbatch --array=5-9 --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1 --cpus-per-task=4 --mem=48G --time=01:00:00 code-drac/slurm/04_main_train_array.sbatch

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
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"

PY="${SLURM_TMPDIR}/envs/train/bin/python"
export VLSFT_CODE_PIN
VLSFT_CODE_PIN=$(git -C "$CODE_DIR" rev-parse HEAD)
echo "Pinned code commit: ${VLSFT_CODE_PIN}"

# Stage read-only base model + Open-i onto node-local NVMe ($SLURM_TMPDIR) for zero Lustre read stalls.
JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data" "${JOB_ROOT}/models"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -r --times --whole-file "${PROJECT_DIR}/data/open-i-790f3151/" "${JOB_ROOT}/data/open-i-790f3151/"
rsync -r --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
rsync -r --times --whole-file "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct/" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct/"
cp "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct.sha256" "${JOB_ROOT}/models/Qwen2.5-VL-3B-Instruct.sha256"
export VLSFT_SERVER_ROOT="$JOB_ROOT"

STAMP_FILE="${SLURM_TMPDIR}/run_start.stamp"
touch "$STAMP_FILE"

# Handle SIGUSR1 cleanly (log warning; do not forward USR1 to python)
trap 'echo "=== [04_main_train_array] SIGUSR1 received at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="' USR1

QUEUE_LOG="${SLURM_TMPDIR}/queue_${TASK_ID}.log"
set +e
CUDA_VISIBLE_DEVICES=0 "$PY" -m vlsft.main_queue --server-root "$JOB_ROOT" "$ITEM" 2>&1 | tee "$QUEUE_LOG"
Q_RC=${PIPESTATUS[0]}
set -e

echo "=== [04_main_train_array] Queue finished for ${ITEM} (rc=${Q_RC}) — archiving runs to /project ==="
# Extract exact train_run & nll_run IDs from main_queue's JSON summary line (never glob other array tasks' folders!)
NEW_IDS=$("$PY" - "$QUEUE_LOG" <<'PYEOF'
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

if [[ -n "$NEW_IDS" ]]; then
  while IFS= read -r rid; do
    [[ -n "$rid" ]] || continue
    drac_archive_folder "${ACTIVE_ROOT}/runs/${rid}" "${ARCHIVE_DIR}/runs/${rid}"
  done <<< "$NEW_IDS"
else
  echo "[04_main_train_array] WARN: no train_run/nll_run parsed from ${QUEUE_LOG}" >&2
fi

T_END=$(date +%s)
echo "=== [04_main_train_array] Task ${TASK_ID} (${ITEM}) done in $((T_END - T_START))s (rc=${Q_RC}) ==="
exit "$Q_RC"
