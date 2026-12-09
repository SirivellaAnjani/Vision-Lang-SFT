#!/bin/bash
#SBATCH --job-name=vlsft_cpu_p0
#SBATCH --account=def-glaucia_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Stage 1.2 CPU verification + P0 frozen-data bootstrap on Fir (0 GPU cost).
# NOTE: Replace --account=def-glaucia with exact CPU account from 00_discovery_login.sh if split
#       (e.g., --account=def-glaucia_cpu).
#
# What this job verifies:
#   1. Offline ephemeral venv build on $SLURM_TMPDIR/envs/train
#   2. Full non-GPU pytest suite (including D-231 frozen-hash check & env pin checks)
#   3. Model & shard SHA-256 checks (Qwen2.5-VL-3B-Instruct, open-i-790f3151)
#   4. Fail-closed rebuild & SHA-256 verification of split-v1, monitor_ids-v1, medoid-v1
#   5. Archive verified frozen inputs to /project/.../data/processed/ via rsync --no-g --no-p

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

drac_load_modules
drac_export_offline_caches
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"

PY="${SLURM_TMPDIR}/envs/train/bin/python"

echo "=== [1/4] Verifying air-gap (outbound HF must fail) ==="
"$PY" -c "
import urllib.request
try:
    urllib.request.urlopen('https://huggingface.co', timeout=3)
    print('WARN: compute node has outbound internet (unexpected on DRAC)')
except Exception as e:
    print('Air-gap confirmed:', type(e).__name__)
"

echo "=== [2/4] Running non-GPU unit tests (offline) ==="
cd "$SLURM_TMPDIR"
# Unset Slurm/DRAC runtime env overrides during pytest so unit tests that assert default push or
# default server_root behaviour run in the same clean environment as CI (test_drac_compat.py tests
# SLURM_JOB_ID & VLSFT_* explicitly via monkeypatch).
env -u SLURM_JOB_ID -u SLURM_CLUSTER_NAME -u VLSFT_SERVER_ROOT -u VLSFT_LOCAL_ROOT \
  -u VLSFT_LOCAL_MODELS -u VLSFT_SCORE_PYTHON -u VLSFT_SCORE_ENV \
  "$PY" -m pytest -p no:cacheprovider -m "not gpu and not slow and not radeval and not hf_light" \
  "${CODE_DIR}/tests" -q

echo "=== [3/4] Verifying Qwen2.5-VL-3B-Instruct.sha256 ==="
"$PY" -c "
from pathlib import Path
from vlsft import frozen, model as M
root = Path('${ACTIVE_ROOT}')
mdir = root / 'models' / M.MODEL_NAME
frozen.verify_model(mdir, M.sha_file_of(mdir))
print('Qwen2.5-VL-3B-Instruct verified OK')
"

echo "=== [4/4] Rebuilding & SHA-verifying split-v1, monitor_ids-v1, medoid-v1 ==="
# Ensure ACTIVE_ROOT/data/processed is a real writable dir during bootstrap if /project has none yet
if [[ -L "${ACTIVE_ROOT}/data/processed" ]]; then
  rm "${ACTIVE_ROOT}/data/processed"
fi
mkdir -p "${ACTIVE_ROOT}/data/processed"
if [[ -d "${PROJECT_DIR}/data/processed" ]]; then
  rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${ACTIVE_ROOT}/data/processed/"
fi

"$PY" "${CODE_DIR}/scripts/drac_bootstrap_frozen.py" --server-root "$ACTIVE_ROOT"

echo "=== Archiving verified frozen inputs to ${PROJECT_DIR}/data/processed/ ==="
rsync -rlv --times --no-g --no-p --whole-file \
  "${ACTIVE_ROOT}/data/processed/" "${PROJECT_DIR}/data/processed/"

echo "=== [02_cpu_verify_and_p0] ALL GREEN ==="
