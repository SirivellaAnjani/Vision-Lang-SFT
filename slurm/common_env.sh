#!/usr/bin/env bash
# Shared DRAC / Fir compute-node environment, ephemeral venv builder, NVMe staging & Lustre archive.
# Sourced by every Slurm batch script in code-drac/slurm/.
#
# Defaults target Fir (fir.alliancecan.ca, AMD EPYC 9454 GPU nodes <=12 CPUs/GPU, H100-80GB SXM5)
# and work unchanged on Rorqual or Nibi by overriding PROJECT_DIR / CODE_DIR / ACTIVE_ROOT.

set -euo pipefail

# Default paths (override via --export=ALL,PROJECT_DIR=... at sbatch time)
export PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
export CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
export ARCHIVE_DIR="${ARCHIVE_DIR:-${PROJECT_DIR}/archive}"
export ACTIVE_ROOT="${ACTIVE_ROOT:-${SCRATCH}/dlproject}"
export WHEELHOUSE_TRAIN="${WHEELHOUSE_TRAIN:-${PROJECT_DIR}/wheelhouse_train}"
export WHEELHOUSE_SCORE="${WHEELHOUSE_SCORE:-${PROJECT_DIR}/wheelhouse_score}"
export UV_BIN="${UV_BIN:-${PROJECT_DIR}/tools/bin/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${PROJECT_DIR}/tools/python}"
export ENVS_DIR="${CODE_DIR}/drac_envs"

# Preserve Slurm CPU count for srun steps
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}"

# Reset modules to a clean baseline. We intentionally do NOT load Alliance's python/3.11 module
# because Alliance's CVMFS python ships _manylinux.py=False and Gentoo-linked libstdc++, which
# conflicts with our exact uv.lock manylinux/cu126 wheels. Instead we use standalone uv + Python 3.11
# staged in ${PROJECT_DIR}/tools/ (matching the university container's uv Python 3.11 + torch 2.8.0+cu126).
drac_load_modules() {
  module reset >/dev/null 2>&1 || true
}

# Mandatory compute-node offline & cache-hygiene exports (DRAC STUDENT-GUIDE-AGENT.md §4).
# MUST be called before invoking any Python process on a compute node.
drac_export_offline_caches() {
  local tmp="${SLURM_TMPDIR:?SLURM_TMPDIR must be set inside a Slurm job}"
  export TMPDIR="$tmp"
  export HF_HOME="$tmp/hf_home"
  export HF_HUB_CACHE="$HF_HOME/hub"
  export HF_DATASETS_CACHE="$HF_HOME/datasets"
  export HF_MODULES_CACHE="$HF_HOME/modules"
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_EVALUATE_OFFLINE=1
  export HF_HUB_DISABLE_TELEMETRY=1
  export TORCH_EXTENSIONS_DIR="$tmp/torch_extensions"
  export TRITON_CACHE_DIR="$tmp/triton_cache"
  export TORCHINDUCTOR_CACHE_DIR="$tmp/torchinductor_cache"
  export CUDA_CACHE_PATH="$tmp/nv_cache"
  export PIP_CACHE_DIR="$tmp/pip_cache"
  export PIP_CONFIG_FILE=/dev/null
  export PIP_NO_USER=1
  unset PIP_FIND_LINKS PIP_NO_INDEX PIP_EXTRA_INDEX_URL
  export UV_CACHE_DIR="$tmp/uv_cache"
  export UV_OFFLINE=1
  export UV_PYTHON_DOWNLOADS=never
  export UV_NO_PROJECT=1
  export MPLCONFIGDIR="$tmp/mpl_config"
  export XDG_CACHE_HOME="$tmp/xdg_cache"
  export XDG_DATA_HOME="$tmp/xdg_data"
  export WANDB_MODE=offline
  export WANDB_LOG_MODEL=false
  export WANDB_CONSOLE=off
  export WANDB_CACHE_DIR="$tmp/wandb_cache"
  export WANDB_CONFIG_DIR="$tmp/wandb_config"
  export WANDB_DATA_DIR="$tmp/wandb_data"
  export PYTHONDONTWRITEBYTECODE=1
  export TOKENIZERS_PARALLELISM=false
  export PYTHONUNBUFFERED=1
  export PYTHONFAULTHANDLER=1
  export VLSFT_LOCAL_ROOT="$tmp/dlproject"
  export VLSFT_LOCAL_MODELS="$tmp/models"
  export VLSFT_STANZA_DIR="$tmp/cache/stanza"
  export VLSFT_SERVER_ROOT="$ACTIVE_ROOT"
  # Load vlsft directly from the git clone so REPO = Path(__file__).parents[2] resolves cleanly
  # while keeping /project/.../code-drac 100% read-only.
  # Deliberately REPLACE (do NOT append) PYTHONPATH so Alliance StdEnv/2023 CVMFS site-packages
  # (which ship _manylinux.py=False and Gentoo-linked packages) can never leak into our venv!
  export PYTHONPATH="${CODE_DIR}/src"

  mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" \
    "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
    "$CUDA_CACHE_PATH" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" \
    "$XDG_DATA_HOME" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR" \
    "$VLSFT_LOCAL_ROOT" "$VLSFT_LOCAL_MODELS" "$VLSFT_STANZA_DIR"
}

# Pin VLSFT_CODE_PIN to a single commit across all tasks in a pipeline.
# If VLSFT_CODE_PIN is already set (e.g. exported at sbatch submission time by launch_main_pipeline.sh),
# verify CODE_DIR is still at that exact commit so mid-queue edits can never contaminate a run.
drac_pin_code() {
  local head_sha
  head_sha=$(git -C "$CODE_DIR" rev-parse HEAD)
  if [[ -n "${VLSFT_CODE_PIN:-}" && "${VLSFT_CODE_PIN}" != "${head_sha}" ]]; then
    echo "[common_env] ERROR: code drift! expected VLSFT_CODE_PIN=${VLSFT_CODE_PIN} but ${CODE_DIR} HEAD=${head_sha}" >&2
    return 2
  fi
  export VLSFT_CODE_PIN="$head_sha"
  echo "[common_env] pinned VLSFT_CODE_PIN=${VLSFT_CODE_PIN}"
}

# Hardware & node-health prologue for GPU jobs (DRAC audit Track 4 #5; BUG-FIR-17).
# Logs GPU SKU/driver/clocks/temp/ECC, NVMe + /dev/shm headroom, and open-file limit.
# Fails fast before burning GPU hours if any GPU requires reset, reports NVML errors,
# or reports uncorrected volatile ECC errors.
drac_check_gpu_health() {
  echo "=== [common_env] Node & GPU Health Prologue ($(hostname)) ==="
  df -h "$SLURM_TMPDIR" /dev/shm || true
  echo "ulimit -n: $(ulimit -n)"
  if command -v nvidia-smi >/dev/null 2>&1; then
    local smi_out
    if ! smi_out=$(nvidia-smi --query-gpu=index,name,driver_version,memory.total,temperature.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total \
        --format=csv 2>&1); then
      echo "$smi_out" >&2
      echo "[common_env] ERROR: nvidia-smi failed on $(hostname)! Aborting (exclude this node)." >&2
      return 3
    fi
    echo "$smi_out"
    if echo "$smi_out" | grep -qiE 'GPU requires reset|ERR!|Unknown Error|Unable to determine'; then
      echo "[common_env] ERROR: Faulted GPU detected on $(hostname) (e.g. [GPU requires reset])! Aborting — resubmit with --exclude=$(hostname)." >&2
      return 3
    fi
    local bad_ecc
    bad_ecc=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits 2>/dev/null \
      | awk '$1 ~ /^[0-9]+$/ && $1 > 0 {print $1}')
    if [[ -n "$bad_ecc" ]]; then
      echo "[common_env] ERROR: GPU reported uncorrected volatile ECC errors (${bad_ecc}) on $(hostname)! Aborting." >&2
      return 3
    fi
  fi
}

# 2-second PyTorch CUDA matmul sanity gate (BUG-FIR-17).
# Verifies every visible GPU executes fp16 matmul on-device cleanly and quickly (catches
# broken CUDA contexts, silent CPU fallback, or severely throttled/faulted nodes).
drac_check_cuda_sanity() {
  local py="$1"
  "$py" - <<'PYEOF'
import time, torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False on a GPU node!"
n = torch.cuda.device_count()
assert n >= 1, f"expected >=1 visible GPU, got {n}"
for i in range(n):
    t0 = time.perf_counter()
    a = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=torch.float16)
    b = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=torch.float16)
    c = a @ b
    torch.cuda.synchronize(i)
    dt = time.perf_counter() - t0
    assert torch.isfinite(c).all(), f"cuda:{i} matmul produced non-finite values"
    assert dt < 10.0, f"cuda:{i} 2048x2048 fp16 matmul took {dt:.2f}s (degraded/faulted GPU!)"
    print(f"[common_env] CUDA sanity OK on cuda:{i} ({torch.cuda.get_device_name(i)}) in {dt:.3f}s")
PYEOF
}

# Build an ephemeral virtualenv on node-local NVMe ($SLURM_TMPDIR/envs/<kind>).
# Args: <train|score> [target_dir]
drac_build_venv() {
  local kind="$1"
  local target="${2:-${SLURM_TMPDIR}/envs/${kind}}"
  local whl_dir req_file
  if [[ "$kind" == "train" ]]; then
    whl_dir="$WHEELHOUSE_TRAIN"
    req_file="${ENVS_DIR}/requirements-train-offline.txt"
  elif [[ "$kind" == "score" ]]; then
    whl_dir="$WHEELHOUSE_SCORE"
    req_file="${ENVS_DIR}/requirements-score-offline.txt"
  else
    echo "[common_env] ERROR: unknown venv kind '$kind'" >&2
    return 2
  fi
  if [[ ! -d "$whl_dir" ]]; then
    echo "[common_env] ERROR: missing wheelhouse directory: $whl_dir" >&2
    return 2
  fi
  if [[ ! -f "$req_file" ]]; then
    echo "[common_env] ERROR: missing requirements file: $req_file" >&2
    return 2
  fi
  local t0 t1
  t0=$(date +%s)
  if [[ ! -x "$UV_BIN" ]]; then
    echo "[common_env] ERROR: missing standalone uv binary: $UV_BIN (run 01_stage_assets_login.sh)" >&2
    return 2
  fi
  rm -rf "$target"
  "$UV_BIN" venv --no-project --managed-python --python 3.11 "$target" >/dev/null
  # Install every locked package strictly offline from our pre-built uv.lock wheelhouse
  # (zero internet, zero Alliance pip.conf / CVMFS +computecanada leakage, ~5-15s on NVMe).
  "$UV_BIN" pip install --python "${target}/bin/python" --offline --no-index --no-deps \
    --only-binary :all: --no-cache --find-links "$whl_dir" -r "$req_file" >/dev/null
  # Fail closed if any Alliance +computecanada wheel leaked into the venv.
  local leaked
  leaked=$("$UV_BIN" pip list --python "${target}/bin/python" --format=freeze | grep -i 'computecanada' || true)
  if [[ -n "$leaked" ]]; then
    echo "[common_env] ERROR: Alliance +computecanada wheel leaked into ${kind} venv:" >&2
    echo "$leaked" >&2
    return 3
  fi
  t1=$(date +%s)
  echo "[common_env] built ephemeral ${kind} venv at ${target} in $((t1 - t0))s via uv (0 +computecanada wheels)"
}

# Ensure $ACTIVE_ROOT on $SCRATCH has skeleton dirs and links to immutable /project assets.
# Optional: if STAGE_NVME=1, copies read-only Open-i + Qwen (and scorers when STAGE_SCORERS=1)
# onto $SLURM_TMPDIR/staged_inputs and symlinks them into $ACTIVE_ROOT/job_root_<jobid> so
# compute reads hit fast node-local NVMe without modifying shared $ACTIVE_ROOT.
drac_prepare_active_root() {
  mkdir -p "${ACTIVE_ROOT}/runs" "${ACTIVE_ROOT}/analysis" "${ACTIVE_ROOT}/scratch" \
    "${ACTIVE_ROOT}/data" "${ACTIVE_ROOT}/models"
  # Symlink immutable data/models from /project into $ACTIVE_ROOT if not already present.
  if [[ -d "${PROJECT_DIR}/data/open-i-790f3151" && ! -e "${ACTIVE_ROOT}/data/open-i-790f3151" ]]; then
    ln -s "${PROJECT_DIR}/data/open-i-790f3151" "${ACTIVE_ROOT}/data/open-i-790f3151"
  fi
  if [[ -d "${PROJECT_DIR}/data/processed" && ! -e "${ACTIVE_ROOT}/data/processed" ]]; then
    ln -s "${PROJECT_DIR}/data/processed" "${ACTIVE_ROOT}/data/processed"
  fi
  for item in Qwen2.5-VL-3B-Instruct Qwen2.5-VL-3B-Instruct.sha256 \
              GREEN-RadLlama2-7b-832389d5 GREEN-RadLlama2-7b-832389d5.sha256 \
              scorers-v1 scorers-v1.sha256 \
              nltk-punkt_tab-4f15a3d8 nltk-punkt_tab-4f15a3d8.sha256; do
    if [[ -e "${PROJECT_DIR}/models/${item}" && ! -e "${ACTIVE_ROOT}/models/${item}" ]]; then
      ln -s "${PROJECT_DIR}/models/${item}" "${ACTIVE_ROOT}/models/${item}"
    fi
  done
  if [[ -d "${PROJECT_DIR}/cache/stanza" && -d "$VLSFT_STANZA_DIR" ]]; then
    rsync -rl --times --whole-file "${PROJECT_DIR}/cache/stanza/" "${VLSFT_STANZA_DIR}/"
  fi
}

# Archive one finished job folder (runs/<id> or analysis/<id>) from $SCRATCH to durable /project.
# Follows DRAC-BUGS-AND-GOTCHAS.md #6:
#   - Uses -rlv --times --no-g --no-p --whole-file (preserves symlinks, never -a/-g/-p/-z).
#   - Copies payload first and STATUS last so an interrupted copy never looks complete.
#   - Excludes ARCHIVE_SHA256SUMS* when writing integrity hashes.
drac_archive_folder() {
  local src="$1"
  local dst="$2"
  if [[ ! -d "$src" ]]; then
    echo "[common_env] WARN: archive source missing: $src" >&2
    return 1
  fi
  mkdir -p "$dst"
  rsync -rlv --times --no-g --no-p --whole-file --exclude='STATUS' "${src}/" "${dst}/"
  if [[ -f "${src}/STATUS" ]]; then
    rsync -v --times --no-g --no-p --whole-file "${src}/STATUS" "${dst}/STATUS"
  fi
  (
    cd "$dst"
    find . -type f ! -name 'ARCHIVE_SHA256SUMS*' -print0 \
      | sort -z | xargs -0 sha256sum > ARCHIVE_SHA256SUMS.tmp
    mv ARCHIVE_SHA256SUMS.tmp ARCHIVE_SHA256SUMS
  )
  echo "[common_env] archived $(basename "$src") -> ${dst}"
}
