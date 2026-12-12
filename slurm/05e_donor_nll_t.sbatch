#!/bin/bash
#SBATCH --job-name=vlsft_dlogp_t
#SBATCH --account=def-glaucia_gpu
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=fc10610,fc10611
#SBATCH --signal=B:USR1@300
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH --output=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.out
#SBATCH --error=/project/def-glaucia/%u/dlproject/logs/%x_%A_%a.err

# D-255 section 7.10 teacher-forced dlogP on Stage T (T20 + T10 = 962 cases)
# plus D-056 validation-set no-image NLL (optional, default ON via INCLUDE_D056_V=1).
#
# Runs 5 parallel 1x H100 array tasks (one per main A1 seed: 1000..5000).
# Each task executes at the seed's D-031 picked checkpoint (read from V_FROM):
#   1. --slice T --steps <pick> --no-step0 --condition real            (D-255 7.10 a: ell_a)
#   2. --slice T --steps <pick> --no-step0 --condition opposite_label  (D-255 7.10 b: ell_b)
#   3. --slice T --steps <pick> --no-step0 --condition same_label      (D-255 7.10 c: ell_c)
#   4. (if INCLUDE_D056_V=1) --slice V --condition no_image (all steps, D-056 V no-image gap;
#      plus D-055 mlr=1e-4 on task 0 per analysis_plan.md section 14b).
#
# Quarantine-safe (C-F2 / N6): redirects vlsft.nll stdout (which prints token-averaged T loss)
# to $SLURM_TMPDIR and prints only run IDs, timings, and STATUS to Slurm .out.

set -euo pipefail

SEEDS=(1000 2000 3000 4000 5000)
TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
if (( TASK_ID < 0 || TASK_ID >= ${#SEEDS[@]} )); then
  echo "[05e_donor_nll_t] ERROR: invalid TASK_ID=${TASK_ID}" >&2
  exit 2
fi
SEED="${SEEDS[$TASK_ID]}"

V_FROM="${V_FROM:-main-mgenv-20261210-010525}"
DONOR_MAP="${DONOR_MAP:-main-prep-A1-s7001-donormap-20261209-122337-19dfa0}"
INCLUDE_D056_V="${INCLUDE_D056_V:-1}"
SKIP_IF_ARCHIVED="${SKIP_IF_ARCHIVED:-1}"

PROJECT_DIR="${PROJECT_DIR:-/project/def-glaucia/${USER}/dlproject}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/code-drac}"
source "${CODE_DIR}/slurm/common_env.sh"

T_START=$(date +%s)
echo "=== [05e_donor_nll_t] Seed A1:s${SEED} (task ${TASK_ID}) | Job ${SLURM_JOB_ID} | Host $(hostname) ==="

drac_load_modules
drac_export_offline_caches
drac_check_gpu_health
drac_prepare_active_root

drac_build_venv train "${SLURM_TMPDIR}/envs/train"
PY_TRAIN="${SLURM_TMPDIR}/envs/train/bin/python"
drac_check_cuda_sanity "$PY_TRAIN"
drac_pin_code

# Stage read-only Open-i + processed splits + Qwen weights onto node-local NVMe ($SLURM_TMPDIR)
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

# Ensure archived training runs & donor maps on /project are visible in $ACTIVE_ROOT/runs
if [[ -d "${ARCHIVE_DIR}/runs" ]]; then
  for d in "${ARCHIVE_DIR}/runs"/main-*; do
    [[ -d "$d" ]] || continue
    bn=$(basename "$d")
    if [[ ! -e "${ACTIVE_ROOT}/runs/${bn}" ]]; then
      ln -s "$d" "${ACTIVE_ROOT}/runs/${bn}" 2>/dev/null || true
    fi
  done
fi

# Resolve exact A1 train_run, D-031 picked checkpoint step, and optional D-055 train_run
RESOLVED=$("$PY_TRAIN" - "${ARCHIVE_DIR}" "$V_FROM" "$SEED" "$TASK_ID" "$INCLUDE_D056_V" <<'PYEOF'
import json, re, sys
from pathlib import Path

archive_dir = Path(sys.argv[1])
v_from = sys.argv[2]
seed = int(sys.argv[3])
task_id = int(sys.argv[4])
inc_d056 = sys.argv[5] == "1"

v_path = archive_dir / "analysis" / v_from / "main_gen_result.json"
if not v_path.is_file():
    raise SystemExit(f"missing {v_path}")
v_rec = json.loads(v_path.read_text(encoding="utf-8"))
hits = [m for m in v_rec.get("models", []) if m.get("arm") == "A1" and int(m.get("seed", -1)) == seed]
if len(hits) != 1:
    raise SystemExit(f"expected 1 A1 s{seed} model in {v_from}, found {len(hits)}")
train_run = str(hits[0]["train_run"])
ckpt = str(hits[0]["checkpoint"])
m = re.match(r"^checkpoint-(\d+)$", ckpt)
if not m:
    raise SystemExit(f"unexpected checkpoint format {ckpt!r}")
pick_step = m.group(1)

d055_run = "NONE"
if task_id == 0 and inc_d056:
    cands = []
    for d in sorted((archive_dir / "runs").glob("main-train-A1-s1000-*mlr1e-4*")):
        st = d / "STATUS"
        if st.is_file() and st.read_text(encoding="utf-8").strip() == "done":
            cands.append(d.name)
    if len(cands) == 1:
        d055_run = cands[0]
    elif len(cands) > 1:
        raise SystemExit(f"ambiguous D-055 train runs: {cands}")

print(f"{train_run}\t{pick_step}\t{d055_run}")
PYEOF
)
IFS=$'\t' read -r TRAIN_RUN PICK_STEP D055_TRAIN_RUN <<< "$RESOLVED"
echo "=== [05e_donor_nll_t] Resolved: train=${TRAIN_RUN} pick_step=${PICK_STEP} donor_map=${DONOR_MAP} d055=${D055_TRAIN_RUN} ==="

[[ -d "${JOB_ROOT}/runs/${TRAIN_RUN}/checkpoints/checkpoint-${PICK_STEP}" ]] || {
  echo "[05e_donor_nll_t] ERROR: missing checkpoint-${PICK_STEP} under ${TRAIN_RUN}" >&2
  exit 2
}
[[ -f "${JOB_ROOT}/runs/${DONOR_MAP}/STATUS" ]] || {
  echo "[05e_donor_nll_t] ERROR: missing donor map ${DONOR_MAP}" >&2
  exit 2
}

is_already_archived() {
  local parent_run="$1" slice_name="$2" cond="$3" want_ckpt="$4"
  "$PY_TRAIN" - "${ARCHIVE_DIR}/runs" "$parent_run" "$slice_name" "$cond" "$want_ckpt" <<'PYEOF'
import json, sys
from pathlib import Path

runs_dir, parent_run, want_slice, want_cond, want_ckpt = sys.argv[1:6]
for d in sorted(Path(runs_dir).glob("main-nll-A1-*")):
    st = d / "STATUS"
    rm = d / "run_meta.json"
    ns = d / "nll_summary.json"
    if not (st.is_file() and rm.is_file() and ns.is_file()):
        continue
    if st.read_text(encoding="utf-8").strip() != "done":
        continue
    meta = json.loads(rm.read_text(encoding="utf-8"))
    summ = json.loads(ns.read_text(encoding="utf-8"))
    if (
        meta.get("parent_run") == parent_run
        and meta.get("input_condition") == want_cond
        and str(meta.get("checkpoint")) == want_ckpt
        and summ.get("slice") == want_slice
    ):
        print(d.name)
        sys.exit(0)
sys.exit(1)
PYEOF
}

run_one_nll() {
  local label="$1" parent_run="$2" slice_name="$3" cond="$4" steps_val="$5" use_donor="$6"
  local want_ckpt="all"
  if [[ -n "$steps_val" ]]; then
    want_ckpt="$steps_val"
  fi
  if [[ "$SKIP_IF_ARCHIVED" == "1" ]]; then
    local existing
    if existing=$(is_already_archived "$parent_run" "$slice_name" "$cond" "$want_ckpt"); then
      echo "=== [05e_donor_nll_t] SKIP ${label}: already archived as ${existing} ==="
      return 0
    fi
  fi

  local out_file="${SLURM_TMPDIR}/out_${label}.txt"
  local step_log="${SLURM_TMPDIR}/step_${label}.log"
  rm -f "$out_file" "$step_log"

  local cmd=(
    "$PY_TRAIN" -m vlsft.nll
    --train-run "${JOB_ROOT}/runs/${parent_run}"
    --slice "$slice_name"
    --condition "$cond"
    --out-file "$out_file"
  )
  if [[ -n "$steps_val" ]]; then
    cmd+=(--steps "$steps_val" --no-step0)
  fi
  if [[ "$use_donor" == "1" ]]; then
    cmd+=(--donor-map "${JOB_ROOT}/runs/${DONOR_MAP}")
  fi

  local t0 t1 rc=0
  t0=$(date +%s)
  echo "=== [05e_donor_nll_t] start ${label} (parent=${parent_run} slice=${slice_name} cond=${cond} ckpt=${want_ckpt}) ==="
  set +e
  "${cmd[@]}" > "$step_log" 2>&1
  rc=$?
  set -e
  t1=$(date +%s)

  if (( rc != 0 )); then
    echo "[05e_donor_nll_t] ERROR: ${label} failed (rc=${rc}, $((t1 - t0))s). Last 25 quarantine-safe lines:" >&2
    grep -v 'token-averaged T' "$step_log" | tail -n 25 >&2 || true
    return "$rc"
  fi

  local out_dir
  out_dir=$(tr -d '\r\n' < "$out_file")
  local run_id
  run_id=$(basename "$out_dir")
  drac_archive_folder "$out_dir" "${ARCHIVE_DIR}/runs/${run_id}"
  echo "=== [05e_donor_nll_t] done ${label}: ${run_id} ($((t1 - t0))s) ==="
}

# 1-3. D-255 section 7.10 teacher-forced dlogP on Stage T (picked checkpoint only)
run_one_nll "T_real_s${SEED}"      "$TRAIN_RUN" "T" "real"           "$PICK_STEP" "0"
run_one_nll "T_mism_opp_s${SEED}"  "$TRAIN_RUN" "T" "opposite_label" "$PICK_STEP" "1"
run_one_nll "T_mism_same_s${SEED}" "$TRAIN_RUN" "T" "same_label"     "$PICK_STEP" "1"

# 4. Optional D-056 validation-set no-image gap (all checkpoints on V; + D-055 on task 0)
if [[ "$INCLUDE_D056_V" == "1" ]]; then
  run_one_nll "V_noimg_s${SEED}" "$TRAIN_RUN" "V" "no_image" "" "0"
  if [[ "$D055_TRAIN_RUN" != "NONE" ]]; then
    run_one_nll "V_noimg_d055_s1000" "$D055_TRAIN_RUN" "V" "no_image" "" "0"
  fi
fi

T_END=$(date +%s)
echo "=== [05e_donor_nll_t] ALL DONE for A1:s${SEED} in $((T_END - T_START))s ==="
