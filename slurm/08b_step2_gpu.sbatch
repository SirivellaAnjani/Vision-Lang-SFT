#!/bin/bash
#SBATCH --job-name=vlsft_step2_gpu
#SBATCH --account=def-glaucia_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:55:00
#SBATCH --exclude=fc10610,fc10611
#SBATCH --signal=B:USR1@600
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%j.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%j.err

# Step 2 Phase B (1x H100, offline envs/score + envs/train):
#   0. Fail-closed D-200 check: refuses to start unless verified d200_result.json matches read_sheet.md!
#   1. Score all D-147 perturbed comparator outputs in ONE deduplicated score.py pairs --what d147 pass,
#      seeded with all 109 finished Stage-V + Stage-T pair_cache.jsonl files (zero I-C2 conflict).
#   2. Compute official envs/score RadGraph-XL (+ RadEval ROUGE-L) P1 Donor-Specific Pull (~20s).
#   3. Run vlsft.analysis.step2 (10,000 boot / 100,000 perm) to produce certified D-147 verdicts
#      and the final 3-member BH q=0.10 reliance-family joint label.
#   4. Archive all new outputs cleanly to /project/def-glaucia/$USER/dlproject/archive/.
#
# Required env vars:
#   PREP_FROM   - analysis ID from 08a_step2_perturb_cpu.sbatch (e.g. main-step2prep-...)
#   D200_JSON   - path to verified d200_result.json (produced by python -m vlsft.d200 check)

set -euo pipefail

: "${PREP_FROM:?PREP_FROM must be set to main-step2prep-...}"
: "${D200_JSON:?D200_JSON must be set to verified d200_result.json}"

T_FROM="${T_FROM:-main-mgent-20261211-115922}"
V_FROM="${V_FROM:-main-mgenv-20261210-010525}"
FINAL_FROM="${FINAL_FROM:-main-final-20261212-213449}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [08b_step2_gpu] PREP_FROM=${PREP_FROM} | D200_JSON=${D200_JSON} | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

if [[ ! -f "$D200_JSON" ]]; then
  echo "STOP: D200_JSON not found (${D200_JSON}). Complete D-200 validity read BEFORE GPU scoring!" >&2
  exit 2
fi

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root

drac_build_venv train "${SLURM_TMPDIR}/envs/train"
drac_build_venv score "${SLURM_TMPDIR}/envs/score"

PY_TRAIN="${SLURM_TMPDIR}/envs/train/bin/python"
PY_SCORE="${SLURM_TMPDIR}/envs/score/bin/python"
export VLSFT_SCORE_PYTHON="$PY_SCORE"
export VLSFT_SCORE_ENV="${SLURM_TMPDIR}/envs/score"

drac_check_cuda_sanity "$PY_SCORE"
drac_pin_code

# Stage read-only processed split + GREEN + scorers-v1 + nltk onto fast node-local NVMe
JOB_ROOT="${SLURM_TMPDIR}/job_root"
mkdir -p "${JOB_ROOT}/data" "${JOB_ROOT}/models"
ln -s "${ACTIVE_ROOT}/runs" "${JOB_ROOT}/runs"
ln -s "${ACTIVE_ROOT}/analysis" "${JOB_ROOT}/analysis"
ln -s "${ACTIVE_ROOT}/scratch" "${JOB_ROOT}/scratch"
rsync -rl --times --whole-file "${PROJECT_DIR}/data/processed/" "${JOB_ROOT}/data/processed/"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5/" "${JOB_ROOT}/models/GREEN-RadLlama2-7b-832389d5/"
cp "${PROJECT_DIR}/models/GREEN-RadLlama2-7b-832389d5.sha256" "${JOB_ROOT}/models/GREEN-RadLlama2-7b-832389d5.sha256"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/scorers-v1/" "${JOB_ROOT}/models/scorers-v1/"
cp "${PROJECT_DIR}/models/scorers-v1.sha256" "${JOB_ROOT}/models/scorers-v1.sha256"
rsync -rl --times --whole-file "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8/" "${JOB_ROOT}/models/nltk-punkt_tab-4f15a3d8/"
cp "${PROJECT_DIR}/models/nltk-punkt_tab-4f15a3d8.sha256" "${JOB_ROOT}/models/nltk-punkt_tab-4f15a3d8.sha256"
export VLSFT_SERVER_ROOT="$JOB_ROOT"
export VLSFT_LOCAL_MODELS=off

if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/runs/${bn}" 2>/dev/null || true
    fi
  done
fi
if [[ -d "${ARCHIVE_DIR}/analysis" ]]; then
  for d in "${ARCHIVE_DIR}/analysis"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/analysis/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/analysis/${bn}" 2>/dev/null || true
    fi
  done
fi

# Fail-closed verification of D-200 JSON against step2_prep.json BEFORE burning GPU time
PREP_JSON="${JOB_ROOT}/analysis/${PREP_FROM}/step2_prep.json"
PAIRS_FILE="${JOB_ROOT}/analysis/${PREP_FROM}/d147_pairs_all.jsonl"
"$PY_TRAIN" - "$PREP_JSON" "$D200_JSON" <<'PYEOF'
import json, sys
prep = json.loads(open(sys.argv[1], encoding="utf-8").read())
d200 = json.loads(open(sys.argv[2], encoding="utf-8").read())
assert d200.get("sheet_sha256") == prep["d200"]["sheet_sha256"], (
    f"D-200 sheet_sha256 mismatch: {d200.get('sheet_sha256')} != {prep['d200']['sheet_sha256']}"
)
assert int(d200.get("n", -1)) == int(prep["d200"]["n_rows"]), (
    f"D-200 n mismatch: {d200.get('n')} != {prep['d200']['n_rows']}"
)
print(f"[08b_step2_gpu] D-200 verified OK: n={d200['n']}, overall={d200['overall']}, sha={d200['sheet_sha256'][:12]}")
PYEOF

# Collect all 109 completed Stage-V + Stage-T score runs for --cache-from (BUG-FIR-18 I-C2 safety)
CACHE_LIST_FILE="${SLURM_TMPDIR}/cache_from_ids.txt"
"$PY_TRAIN" - "$JOB_ROOT" "$V_FROM" "$T_FROM" "$CACHE_LIST_FILE" <<'PYEOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
seen = []
for aid in (sys.argv[2], sys.argv[3]):
    rec = json.loads((root / "analysis" / aid / "main_gen_result.json").read_text("utf-8"))
    for s in rec.get("scores", []):
        if s.get("result") != "done" or not s.get("score_run"):
            continue
        rid = str(s["score_run"])
        p = root / "runs" / rid
        if (p / "pair_cache.jsonl").is_file() and rid not in seen:
            seen.append(rid)
Path(sys.argv[4]).write_text("\n".join(seen) + "\n", encoding="utf-8")
print(f"[08b_step2_gpu] seeded --cache-from with {len(seen)} finished V+T pair caches")
PYEOF
mapfile -t CACHE_FROM_IDS < "$CACHE_LIST_FILE"

STAMP_FILE="${SLURM_TMPDIR}/gpu_start.stamp"
touch "$STAMP_FILE"

# Step 1: Score all D-147 perturbed comparator outputs in ONE GPU pass (or reuse D147_SCORE_ID)
D147_SCORE_ID="${D147_SCORE_ID:-}"
if [[ -z "$D147_SCORE_ID" ]]; then
  SCORE_OUT_FILE="${SLURM_TMPDIR}/d147_score_out.txt"
  rm -f "$SCORE_OUT_FILE"
  echo "=== [08b_step2_gpu] Step 1/3: Scoring D-147 pairs (${PAIRS_FILE}) ==="
  "$PY_SCORE" "${CODE_DIR}/score/score.py" \
    --stage main \
    --root "$JOB_ROOT" \
    --device cuda:0 \
    --out-file "$SCORE_OUT_FILE" \
    pairs \
    --pairs "$PAIRS_FILE" \
    --what d147 \
    --cache-from "${CACHE_FROM_IDS[@]}"

  D147_SCORE_DIR=$(tr -d '\r\n' < "$SCORE_OUT_FILE")
  D147_SCORE_ID=$(basename "$D147_SCORE_DIR")
  echo "=== [08b_step2_gpu] D-147 scoring DONE: ${D147_SCORE_ID} ==="
  drac_archive_folder "$D147_SCORE_DIR" "${ARCHIVE_DIR}/runs/${D147_SCORE_ID}"
else
  echo "=== [08b_step2_gpu] Step 1/3: Reusing archived D147_SCORE_ID=${D147_SCORE_ID} ==="
fi

# Step 2: Official RadGraph-XL (+ RadEval ROUGE-L) P1 Donor-Specific Pull (~20s on H100)
P1_JSON="${SLURM_TMPDIR}/p1_radgraph_scores.json"
echo "=== [08b_step2_gpu] Step 2/3: Scoring official RadGraph-XL P1 DSP ==="
"$PY_SCORE" "${CODE_DIR}/score/step2_p1_radgraph.py" \
  --root "$JOB_ROOT" \
  --t-from "$T_FROM" \
  --out "$P1_JSON"

# Step 3: Official Step-2 statistical certification & 3-member BH reliance-family joint label
STEP2_OUT_FILE="${SLURM_TMPDIR}/step2_analysis_out.txt"
rm -f "$STEP2_OUT_FILE"
echo "=== [08b_step2_gpu] Step 3/3: Running vlsft.analysis.step2 ==="
"$PY_TRAIN" -m vlsft.analysis.step2 \
  --server-root "$JOB_ROOT" \
  --t-from "$T_FROM" \
  --v-from "$V_FROM" \
  --final-from "$FINAL_FROM" \
  --prep-from "$PREP_FROM" \
  --d200-json "$D200_JSON" \
  --d147-score-run "$D147_SCORE_ID" \
  --p1-radgraph-json "$P1_JSON" \
  --out-file "$STEP2_OUT_FILE"

STEP2_DIR=$(tr -d '\r\n' < "$STEP2_OUT_FILE")
STEP2_ID=$(basename "$STEP2_DIR")
drac_archive_folder "$STEP2_DIR" "${ARCHIVE_DIR}/analysis/${STEP2_ID}"

T_END=$(date +%s)
echo "=== [08b_step2_gpu] ALL DONE: ${D147_SCORE_ID} & ${STEP2_ID} in $((T_END - T_START))s ==="
