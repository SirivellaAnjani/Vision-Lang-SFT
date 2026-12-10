#!/bin/bash
#SBATCH --job-name=vlsft_main_4gpu
#SBATCH --account=def-glaucia_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Optional Alternative: Whole-Node 4x H100 Main-Run Launcher on Fir (all 11 items in ~3-4h).
# Fir GPU node has 48 AMD EPYC 9454 cores + 4x H100-80GB (--mem=0 requests whole node RAM).
# Prefer 04_main_train_array.sbatch (11 independent 1-GPU jobs) for faster backfill & fault isolation.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"

PY="${SLURM_TMPDIR}/envs/train/bin/python"
drac_check_cuda_sanity "$PY"
drac_pin_code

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

"$PY" -m vlsft.main_queue --check-only

LOG_DIR="${ACTIVE_ROOT}/scratch/main-4gpu-${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"

set +e
( CUDA_VISIBLE_DEVICES=0 "$PY" -m vlsft.main_queue --server-root "$JOB_ROOT" A1:1000 A1:2000 Bt:1000 > "${LOG_DIR}/gpu0.log" 2>&1; echo "GPU0_RC=$?" >> "${LOG_DIR}/gpu0.log" ) &
P0=$!
( CUDA_VISIBLE_DEVICES=1 "$PY" -m vlsft.main_queue --server-root "$JOB_ROOT" A1:3000 A1:4000 Bt:2000 > "${LOG_DIR}/gpu1.log" 2>&1; echo "GPU1_RC=$?" >> "${LOG_DIR}/gpu1.log" ) &
P1=$!
( CUDA_VISIBLE_DEVICES=2 "$PY" -m vlsft.main_queue --server-root "$JOB_ROOT" A1:5000 Bt:3000 Bt:4000 > "${LOG_DIR}/gpu2.log" 2>&1; echo "GPU2_RC=$?" >> "${LOG_DIR}/gpu2.log" ) &
P2=$!
( CUDA_VISIBLE_DEVICES=3 "$PY" -m vlsft.main_queue --server-root "$JOB_ROOT" A1:1000:merger=1e-4 Bt:5000 > "${LOG_DIR}/gpu3.log" 2>&1; echo "GPU3_RC=$?" >> "${LOG_DIR}/gpu3.log" ) &
P3=$!

RC=0
for pid in "$P0" "$P1" "$P2" "$P3"; do
  wait "$pid" || RC=1
done
set -e

grep -h '{"item"' "${LOG_DIR}"/gpu*.log || true

NEW_IDS=$("$PY" - "${LOG_DIR}"/gpu*.log <<'PYEOF'
import json, sys
from pathlib import Path
ids = []
for f in sys.argv[1:]:
    for line in Path(f).read_text(encoding="utf-8", errors="replace").splitlines():
        if '{"item"' not in line:
            continue
        try:
            rec = json.loads(line[line.index('{"item"'):])
        except Exception:
            continue
        for k in ("train_run", "nll_run"):
            if rec.get(k):
                ids.append(str(rec[k]))
for rid in dict.fromkeys(ids):
    print(rid)
PYEOF
)

if [[ -n "$NEW_IDS" ]]; then
  while IFS= read -r rid; do
    [[ -n "$rid" ]] || continue
    drac_archive_folder "${ACTIVE_ROOT}/runs/${rid}" "${ARCHIVE_DIR}/runs/${rid}"
  done <<< "$NEW_IDS"
fi

T_END=$(date +%s)
echo "=== [04b_main_train_4gpu] Finished in $((T_END - T_START))s (rc=${RC}) ==="
exit "$RC"
