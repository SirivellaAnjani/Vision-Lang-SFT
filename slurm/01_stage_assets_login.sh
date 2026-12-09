#!/usr/bin/env bash
# Stage 1.2: Stage immutable datasets, models, and offline wheelhouses on the Fir LOGIN node.
#
# Run inside tmux on a recorded Fir login host (record `hostname` first!):
#   PROJECT_DIR=/project/def-<pi>/$USER/dlproject bash code-drac/slurm/01_stage_assets_login.sh
#
# Respects DRAC rules:
#   - All temp caches go to $SCRATCH (NEVER 50 GB /home).
#   - Sets `chmod g+s` on /project dirs so Lustre inherits def-<pi> group quota.
#   - Uses plain resumable `curl -C -` + SHA-256 verification for Open-i, Qwen2.5-VL-3B, and GREEN
#     (low RAM, safe within login-node 4 GB RAM cap).
#   - Builds 100% .whl offline wheelhouses for both `train` and `score` environments.
#   - Optionally stages RadEval `scorers-v1` (set STAGE_SCORERS=1; run step-by-step for low RAM).

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
STAGE_SCORERS="${STAGE_SCORERS:-0}"

export TMPDIR="${SCRATCH}/dlproject_stage_tmp"
export PIP_CACHE_DIR="${TMPDIR}/pip_cache"
export HF_HOME="${TMPDIR}/hf_home"
export XDG_CACHE_HOME="${TMPDIR}/xdg_cache"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$XDG_CACHE_HOME"

echo "=== [01_stage_assets_login] PROJECT_DIR=${PROJECT_DIR} ==="
mkdir -p "${PROJECT_DIR}"/{data/open-i-790f3151/data,data/processed,models,archive/runs,archive/analysis,logs,wheelhouse_train,wheelhouse_score,cache/stanza,tools/bin,tools/python}
chmod g+s "${PROJECT_DIR}" "${PROJECT_DIR}/data" "${PROJECT_DIR}/data/processed" \
  "${PROJECT_DIR}/models" "${PROJECT_DIR}/archive" "${PROJECT_DIR}/archive/runs" \
  "${PROJECT_DIR}/archive/analysis" "${PROJECT_DIR}/logs" \
  "${PROJECT_DIR}/wheelhouse_train" "${PROJECT_DIR}/wheelhouse_score" "${PROJECT_DIR}/cache" \
  "${PROJECT_DIR}/cache/stanza" "${PROJECT_DIR}/tools" "${PROJECT_DIR}/tools/bin" \
  "${PROJECT_DIR}/tools/python"

# 1. Open-i (ykumards/open-i @ 790f3151f867653cd90371e28cbca2f131dea8f2) — 5 parquet shards (~2.0 GB)
echo "=== [1/6] Staging Open-i (ykumards/open-i @ 790f3151) ==="
OPENI_DIR="${PROJECT_DIR}/data/open-i-790f3151"
OPENI_SHA="${PROJECT_DIR}/data/open-i-790f3151.sha256"
cat > "$OPENI_SHA" <<'EOF'
00da6229396742114bdb6ce6ab7a607594342ebe130a3edd36507a9b23ac3c70  data/train-00000-of-00005-c80629f6027d8eb1.parquet
915f83e44198134bad2a3dde8925a2a1a4485453ca9aebfb88040b4920c031f7  data/train-00001-of-00005-07e6c158a3f56170.parquet
8bd7b8316a0a92dcfa9cbf25a6440b3ddacd51b43d90ef786a3a6a78675a23fe  data/train-00002-of-00005-653f05c8b15c22c6.parquet
8e85861666ce434ae2f874e2d193aae671746d5f5e69363c487ec087408e9380  data/train-00003-of-00005-1d66a487a8489b7f.parquet
86ffa191e612e3c7b250f9ce2e15e5f0d0d32d34dbef85822ad549c1606ebf7b  data/train-00004-of-00005-208b7d689f1c7b70.parquet
EOF
OPENI_URL="https://huggingface.co/datasets/ykumards/open-i/resolve/790f3151f867653cd90371e28cbca2f131dea8f2"
while read -r want_sha rel; do
  [[ -n "$rel" ]] || continue
  dst="${OPENI_DIR}/${rel}"
  mkdir -p "$(dirname "$dst")"
  if [[ -f "$dst" ]] && echo "${want_sha}  ${dst}" | sha256sum -c --status -; then
    echo "  skip (verified): ${rel}"
    continue
  fi
  curl -fL --retry 5 -C - -o "$dst" "${OPENI_URL}/${rel}"
done < "$OPENI_SHA"
(cd "$OPENI_DIR" && sha256sum -c "$OPENI_SHA")

# 2. Qwen2.5-VL-3B-Instruct @ 66285546d2b821cf421d4f5eb2576359d3770cd3 — 11 files (7.52 GB)
echo "=== [2/6] Staging Qwen2.5-VL-3B-Instruct ==="
QWEN_DIR="${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct"
QWEN_SHA="${PROJECT_DIR}/models/Qwen2.5-VL-3B-Instruct.sha256"
mkdir -p "$QWEN_DIR"
cat > "$QWEN_SHA" <<'EOF'
ad60d90252ed0b0705ba14e2d0ad0fec0beac1ea955642b54059b36052d8bc96  chat_template.json
7ed3eed5be6924cc800e8a5e53fc405c1aab1aaf36bad65c33403b36c56827f5  config.json
533f191cc257b7de37a4fccd0a7a1706d75e1aa660f93efaa54e5a2a9f9aace9  generation_config.json
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3  merges.txt
41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8  model-00001-of-00002.safetensors
365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4  model-00002-of-00002.safetensors
c7dd78a4c6bea60b51332f1baf37b8f8124ecab2c35395a29a29825bf2619768  model.safetensors.index.json
f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0  preprocessor_config.json
c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  tokenizer.json
4abd3520120e266da84c0864fee064d1fb10806f02225911a47253dd38dc5f56  tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  vocab.json
EOF
QWEN_URL="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/resolve/66285546d2b821cf421d4f5eb2576359d3770cd3"
while read -r want_sha fname; do
  [[ -n "$fname" ]] || continue
  dst="${QWEN_DIR}/${fname}"
  if [[ -f "$dst" ]] && echo "${want_sha}  ${dst}" | sha256sum -c --status -; then
    echo "  skip (verified): ${fname}"
    continue
  fi
  curl -fL --retry 5 -C - -o "$dst" "${QWEN_URL}/${fname}"
done < "$QWEN_SHA"
(cd "$QWEN_DIR" && sha256sum -c "$QWEN_SHA")

# 3. GREEN-RadLlama2-7b @ 832389d56bbd45a36bbd61dfa4f0be76e99f1dad — 11 files (13.48 GB)
echo "=== [3/6] Staging GREEN-RadLlama2-7b-832389d5 ==="
GREEN_DIR="${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5"
GREEN_SHA="${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5.sha256"
mkdir -p "$GREEN_DIR"
cat > "$GREEN_SHA" <<'EOF'
3121be9b22d3660de5c92f16d6f24530baad2f74c1539f854cdb818860056c1a  added_tokens.json
d001b4b2b08dd2bd05d47e726cf271aac01923d56f9cba237b2c9953737a8c3d  config.json
16ee210ea76bb5a21cd2adb1904e80fc4c81c2d844e7f3bc9a588c073f328889  generation_config.json
6123664f7ec846809e176164cfcbe5d1fc093db533e03d710c42a6304b58f74b  model-00001-of-00003.safetensors
624058eaf73ec34d4113390bdda20be416fb73cd9ab08f27a2e81b101dc62b33  model-00002-of-00003.safetensors
d1082c88976866c4c91fad6522c521a911a5f5026f0b371357d0341c2c9be21b  model-00003-of-00003.safetensors
091fdb60b8ee3713df38fd6f9849c3aa82d7eeeb5f6d224a77139543b1db8652  model.safetensors.index.json
7142ace60dcc4f3baba2057b7427e8130ec3e1bc4098d466249dbffe044dfb44  special_tokens_map.json
41cd5a036cb6f78b0ed3e8557e36a9f16739f9e977568c3d6d8e50f7e6d98b07  tokenization_chexagent.py
9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347  tokenizer.model
f3f9570f456ef91657c1f3f38b75f48a54f59db84fcc8e55a5c04057b1540685  tokenizer_config.json
EOF
GREEN_URL="https://huggingface.co/StanfordAIMI/GREEN-RadLlama2-7b/resolve/832389d56bbd45a36bbd61dfa4f0be76e99f1dad"
while read -r want_sha fname; do
  [[ -n "$fname" ]] || continue
  dst="${GREEN_DIR}/${fname}"
  if [[ -f "$dst" ]] && echo "${want_sha}  ${dst}" | sha256sum -c --status -; then
    echo "  skip (verified): ${fname}"
    continue
  fi
  curl -fL --retry 5 -C - -o "$dst" "${GREEN_URL}/${fname}"
done < "$GREEN_SHA"
(cd "$GREEN_DIR" && sha256sum -c "$GREEN_SHA")

# 4. Standalone uv + Python 3.11 (matches university container; avoids Alliance StdEnv _manylinux.py
#    blocking PyPI manylinux wheels and avoids Gentoo CVMFS libstdc++/glibc ABI clashes) & NLTK punkt_tab
echo "=== [4/6] Staging standalone uv + Python 3.11 & nltk-punkt_tab-4f15a3d8 ==="
UV_BIN="${PROJECT_DIR}/tools/bin/uv"
export UV_PYTHON_INSTALL_DIR="${PROJECT_DIR}/tools/python"
export UV_CACHE_DIR="${TMPDIR}/uv_cache"
mkdir -p "$UV_CACHE_DIR"
if [[ ! -x "$UV_BIN" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="${PROJECT_DIR}/tools/bin" sh
fi
"$UV_BIN" python install 3.11
UV_PY=$("$UV_BIN" python find --managed-python 3.11)
echo "Standalone uv: $("$UV_BIN" --version) | Python: $("$UV_PY" --version) (${UV_PY})"

if [[ ! -f "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8.sha256" ]]; then
  "$UV_PY" "${CODE_DIR}/scripts/fetch_test_assets.py" \
    "${CODE_DIR}/tests/assets/hf_test_assets.json" \
    "${PROJECT_DIR}/models" \
    --only nltk-punkt_tab-4f15a3d8
  (cd "${PROJECT_DIR}/models" && sha256sum nltk-punkt_tab-4f15a3d8/punkt_tab.zip > nltk-punkt_tab-4f15a3d8.sha256)
fi

# 5. Offline Python 3.11 Linux x86_64 wheelhouses (train + score)
# IMPORTANT: Alliance's StdEnv/2023 injects CVMFS site-packages (containing _manylinux.py=False)
# into PYTHONPATH and sets PIP_* vars. Unset them so standalone Python 3.11 sees full manylinux
# tags and downloads our exact uv.lock PyPI/cu126 binary wheels (zero CVMFS interference).
echo "=== [5/6] Downloading offline wheelhouses (train + score) ==="
unset PYTHONPATH PIP_FIND_LINKS PIP_NO_INDEX PIP_EXTRA_INDEX_URL
DL_VENV="${TMPDIR}/dl_pip_venv"
rm -rf "$DL_VENV"
"$UV_BIN" venv --no-project --seed --managed-python --python 3.11 "$DL_VENV"
"${DL_VENV}/bin/python" -c "
import sys, pip._vendor.packaging.tags as t
tags = [str(x) for x in t.sys_tags() if 'manylinux' in str(x)]
if not tags:
    try:
        import _manylinux
        print('BLOCKER _manylinux:', getattr(_manylinux, '__file__', _manylinux), file=sys.stderr)
    except Exception:
        pass
    print('sys.path:', sys.path, file=sys.stderr)
    print('top tags:', [str(x) for x in list(t.sys_tags())[:5]], file=sys.stderr)
    raise SystemExit('manylinux tags still blocked!')
print('manylinux tags OK:', tags[:3])
"

PIP_CONFIG_FILE=/dev/null PIP_NO_USER=1 "${DL_VENV}/bin/pip" download --cache-dir "$PIP_CACHE_DIR" \
  --no-deps --only-binary=:all: \
  --dest "${PROJECT_DIR}/wheelhouse_train" \
  -r "${CODE_DIR}/drac_envs/requirements-train-download.txt"

# For score: 4 packages are sdist/git (medspacy, medspacy-quickumls, rouge-score, radeval).
# `pip wheel --no-deps` downloads prebuilt wheels as-is and builds .whl for sdist/git packages
# once on the login node so compute nodes run 100% --only-binary=:all: offline.
PIP_CONFIG_FILE=/dev/null PIP_NO_USER=1 "${DL_VENV}/bin/pip" wheel --cache-dir "$PIP_CACHE_DIR" \
  --no-deps --wheel-dir "${PROJECT_DIR}/wheelhouse_score" \
  -r "${CODE_DIR}/drac_envs/requirements-score-download.txt"
PIP_CONFIG_FILE=/dev/null PIP_NO_USER=1 "${DL_VENV}/bin/pip" wheel --cache-dir "$PIP_CACHE_DIR" \
  --no-deps --wheel-dir "${PROJECT_DIR}/wheelhouse_score" \
  -r "${CODE_DIR}/drac_envs/requirements-score-git.txt"
rm -rf "$DL_VENV"

# Verify zero Alliance +computecanada wheels entered either wheelhouse
if find "${PROJECT_DIR}/wheelhouse_train" "${PROJECT_DIR}/wheelhouse_score" -iname '*computecanada*' | grep -q .; then
  echo "[01_stage_assets_login] ERROR: +computecanada wheel found in wheelhouse!" >&2
  exit 3
fi

# 6. Optional: RadEval scorers-v1 warmup (run with STAGE_SCORERS=1 after wheelhouse_score is ready)
if [[ "$STAGE_SCORERS" == "1" ]]; then
  echo "=== [6/6] Staging RadEval scorers-v1 via score/warmup.py ==="
  VENV_TMP="${TMPDIR}/score_warmup_env"
  STAGE_DIR="${TMPDIR}/scorers-v1"
  mkdir -p "$STAGE_DIR"/{hf,radgraph,nltk}
  rm -rf "$VENV_TMP"
  "$UV_BIN" venv --no-project --managed-python --python 3.11 "$VENV_TMP"
  "$UV_BIN" pip install --python "${VENV_TMP}/bin/python" --offline --no-index --no-deps \
    --only-binary :all: --no-cache \
    --find-links "${PROJECT_DIR}/wheelhouse_score" \
    -r "${CODE_DIR}/drac_envs/requirements-score-offline.txt"
  # Run step groups separately to stay well within Fir's ~4 GB login-node RAM cap.
  for grp in "import radeval,bleu-4" "rouge-l" "radgraph-xl" "chexbert" "temporal" "nice-to-have"; do
    CUDA_VISIBLE_DEVICES="" \
      HF_HUB_CACHE="${STAGE_DIR}/hf" \
      NLTK_DATA="${STAGE_DIR}/nltk" \
      STANZA_RESOURCES_DIR="${PROJECT_DIR}/cache/stanza" \
      "${VENV_TMP}/bin/python" "${CODE_DIR}/score/warmup.py" \
      --repo "$CODE_DIR" --staging "$STAGE_DIR" --allow-non-opt --only-steps "$grp"
  done
  # -l (--links) is REQUIRED so HuggingFace Hub snapshots/<sha>/* -> ../../blobs/* symlinks
  # are preserved (rsync -r without -l silently drops symlinks, causing LocalEntryNotFoundError!).
  rsync -rlv --times --no-g --no-p --whole-file "${STAGE_DIR}/" "${PROJECT_DIR}/models/scorers-v1/"
  if ! find "${PROJECT_DIR}/models/scorers-v1/hf" -path '*/snapshots/*' \( -type l -o -type f \) | grep -q .; then
    echo "[01_stage_assets_login] ERROR: scorers-v1/hf snapshots/ has no files or symlinks!" >&2
    exit 3
  fi
  PYTHONPATH="${CODE_DIR}/src" "${VENV_TMP}/bin/python" -c "
from pathlib import Path
from vlsft import frozen
m = Path('${PROJECT_DIR}/models/scorers-v1')
s = Path('${PROJECT_DIR}/models/scorers-v1.sha256')
if s.exists():
    s.unlink()
frozen.write_model_sha256(m, s)
print('wrote', s)
"
  rm -rf "$VENV_TMP"
else
  echo "=== [6/6] Skipping scorers-v1 warmup (re-run with STAGE_SCORERS=1 before Stage V scoring) ==="
fi

echo "=== [01_stage_assets_login] DONE ==="
