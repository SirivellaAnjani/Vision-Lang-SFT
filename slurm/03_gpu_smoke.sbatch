#!/bin/bash
#SBATCH --job-name=vlsft_gpu_smoke
#SBATCH --account=def-glaucia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Stage 1.3 Air-Gapped GPU Smoke Test on Fir (40 GB H100 MIG slice; <=4 CPUs).
# NOTE: Confirm exact --account and MIG GRES specifier from 00_discovery_login.sh (`sinfo`).
#       Override on CLI if needed: sbatch --gpus-per-node=h100:1 --cpus-per-task=8 ...
#
# Verifies before spending full-H100 main-run hours:
#   1. NVIDIA driver & PyTorch 2.8.0+cu126 H100 sm_90 kernel execution (BF16 matmul + SDPA)
#   2. Main-run config check (`vlsft.main_queue --check-only`)
#   3. Air-gapped 2-step training + generation smoke (Bt, no_image) via scripts/smoke_e2e.py
#   4. Lustre /project archival (`rsync --no-g --no-p --whole-file`) + SHA-256 verification

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

drac_load_modules
drac_export_offline_caches
drac_prepare_active_root
drac_build_venv train "${SLURM_TMPDIR}/envs/train"

PY="${SLURM_TMPDIR}/envs/train/bin/python"
export VLSFT_CODE_PIN
VLSFT_CODE_PIN=$(git -C "$CODE_DIR" rev-parse HEAD)

echo "=== [1/4] GPU, Driver & PyTorch sm_90 Check ==="
nvidia-smi
"$PY" -c "
import torch
print('torch:', torch.__version__, 'cuda:', torch.version.cuda)
print('device:', torch.cuda.get_device_name(0), 'cap:', torch.cuda.get_device_capability(0))
archs = torch.cuda.get_arch_list()
print('arch_list:', archs)
assert any('90' in a for a in archs), f'sm_90 missing from {archs}'
x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16)
y = x @ x.T
assert torch.isfinite(y).all()
print('H100 BF16 smoke OK')
"

echo "=== [2/4] Main-Run Config Check (D-262) ==="
"$PY" -m vlsft.main_queue --check-only

echo "=== [3/4] Air-Gapped 2-Step Bt Smoke (smoke_e2e.py) ==="
SMOKE_ROOT="${SLURM_TMPDIR}/smoke_root"
mkdir -p "${SMOKE_ROOT}/runs" "${SMOKE_ROOT}/analysis" "${SMOKE_ROOT}/scratch" \
  "${SMOKE_ROOT}/data" "${SMOKE_ROOT}/models"
ln -s "${PROJECT_DIR}/data/open-i-790f3151" "${SMOKE_ROOT}/data/open-i-790f3151"
ln -s "${PROJECT_DIR}/data/processed" "${SMOKE_ROOT}/data/processed"
ln -s "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct" "${SMOKE_ROOT}/models/Qwen2.5-VL-3B-Instruct"
ln -s "${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct.sha256" "${SMOKE_ROOT}/models/Qwen2.5-VL-3B-Instruct.sha256"

CUDA_VISIBLE_DEVICES=0 "$PY" "${CODE_DIR}/scripts/smoke_e2e.py" \
  --arm Bt --steps 2 --n-gen 2 --server-root "$SMOKE_ROOT" --no-wandb

echo "=== [4/4] Testing Lustre /project Archive (--no-g --no-p) ==="
SMOKE_ARCHIVE="${ARCHIVE_DIR}/smoke_test_job_${SLURM_JOB_ID}"
for d in "${SMOKE_ROOT}"/runs/*; do
  [[ -d "$d" ]] || continue
  drac_archive_folder "$d" "${SMOKE_ARCHIVE}/$(basename "$d")"
  (cd "${SMOKE_ARCHIVE}/$(basename "$d")" && sha256sum -c ARCHIVE_SHA256SUMS >/dev/null)
done

echo "=== [03_gpu_smoke] ALL GREEN ==="
