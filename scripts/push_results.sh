#!/usr/bin/env bash
# Push one finished job's small files to the results repo (M0 spec §2.8; D-061, D-144).
#   usage (one line, in the container):  bash scripts/push_results.sh <run ID or analysis ID>
# - Copies only allow-listed top-level files of runs/<ID>/ or analysis/<ID>/ into
#   results/runs/<ID>/ or results/analysis/<ID>/, writes SHA256SUMS, commits and pushes.
# - Never copies sub-folders (checkpoints/, wandb/, ...) or secrets; refuses any file over 50 MiB.
# - Refuses to run unless the results repo's .gitignore has the required patterns (plan v6.9)
#   and its .gitattributes has `* -text` (plan §5 results-repo row; keeps hashes stable on the
#   Windows laptop, review M-2).
# - Refuses a job whose STATUS is still "running", and an ID already pushed. If an earlier
#   attempt committed but the push failed, a re-run only retries the push.
# - If anything fails before the commit, the half-made results folder is removed again.
# - The server root comes from DLPROJECT_ROOT (default /data/DLproject), which must equal the
#   config key paths.server_root.
# Never add `set -x` or `env` here: env.sh exports WANDB_API_KEY (plan v6.9).
set -euo pipefail

die() { printf 'push_results: %s\n' "$*" >&2; exit 1; }

ID="${1:-}"
[[ -n "$ID" ]] || die "usage: bash scripts/push_results.sh <run ID or analysis ID>"
[[ "$ID" =~ ^[A-Za-z0-9-]+$ ]] || die "bad ID: $ID"

ROOT="${DLPROJECT_ROOT:-/data/DLproject}"
RESULTS="${DLPROJECT_RESULTS_DIR:-$ROOT/results}"
MAX_BYTES=52428800  # 50 MiB

# Allow-list (extend per milestone; a coding choice, spec §2.8). Exact names, default deny.
ALLOW_EXACT=(
  config.resolved.yaml placeholders.md code.txt env.txt seeds.json inputs.sha256 run_meta.json
  keys_read.json seed_uses.json STATUS SOURCES log.txt metrics.jsonl generations.jsonl
  # P0 (M1 spec §1.2): counts, uid pairs and our own measures only; no report text, no images.
  funnel.json stop_check.json groups.csv near_dup_summary.json near_dup_pairs.csv ncc_max.csv
  calibration.json P0A_SHA256SUMS
  split_tolerances.json split_attempts.jsonl placement_log.csv slice_table.csv
  # M3/M4 + P-checks (track m3m4): numbers, uids and model outputs only; no report text.
  train_meta.json train_summary.json gen_summary.json nll.csv nll_summary.json grid.csv
  effective_generation_config.json aft_trace.jsonl aft_summary.json
  # Medoid stage (D-185): counts and the top uids with scores only.
  medoid_rank_summary.json
  # P7 glue (track p7-glue): per-LR loss curves and the same-seed judge; numbers only.
  p7_curves.csv ssdjudge_result.json
  # D-220 schedule readouts (track readout-c): loss numbers, intervals and fixed wording only.
  readouts.json readouts.txt image_effect.csv
  # D-231 D-023 read (track m6): labels, power numbers and bootstrap replicates only.
  d023_result.json self_check.json d023_replicates.npz
  # P8, P8 extras, P9 gates, ceiling read, S-1 / power grid: reports, records, counts and tables.
  p8_report.md p8_record.json p8extras.json p8extras_report.md p8extras_record.json inputs_read.json
  gates.json ceiling_result.json s1_result.json s1_replicates.npz power_table.json power_table.npz
  # M5 scoring (track p2-scoring): numbers and settings only; judge texts, pair caches and
  # RadGraph annotations (they hold report text) stay on the server.
  refcheck.json results_header.json guards.json corpus.json batchcheck.json
  # P7 monitor job (track bt-monitor-score): scores, copy numbers, reference hashes (not text),
  # model outputs only; references.jsonl itself is never copied.
  monitor_scores.csv score_header.json reference_sha256.csv monitor_copy.csv reference_copy.csv
  copy_header.json p7_monitor.json p7_monitor_report.md
  # Main-run generation + scoring driver (track main-gen-score) + D-255 linear probe + final analysis: numbers, IDs, tables.
  main_gen_result.json probe_result.json final_analysis_result.json final_analysis_report.md
  # Step 2 (D-147 positive control + D-200 validity read + official RadGraph-XL P1 DSP): numbers, IDs, tables only; no report text.
  pc_summary.json d200_answers.csv d200_result.json step2_prep.json p1_radgraph_scores.json
  step2_result.json step2_report.md
  # Ablation A26 adaptive fine-tuning eval & analysis (D-229, D-230, D-232; aft_trace.jsonl and
  # aft_summary.json already listed above): numbers, epochs, run IDs, tables only; no report text.
  aft_eval_result.json aft_analysis_result.json aft_analysis_report.md
  # Tier-1 zero-training follow-ups (N1, N3a, N5, N8): numbers, counts, hashes, tables only; no raw Open-i text.
  n1_summary.json tier1_driver_result.json tier1_eval_result.json tier1_eval_report.md
)
ALLOW_GLOBS=('scores*.jsonl' '*_summary.txt' 'p*_result.json')
# Never pushed, whatever the lists above say: report text, images or per-case dataset tables
# (D-143 P-5). tests/test_prepare_data.py checks that every P0 output is in one list or the other.
NEVER_PUSH=(
  references.jsonl near_dup_sheet.html thumbs64.npy thumbs64_uids.txt cohort.csv split.csv
  monitor_ids.csv spacy_tokenizer_check.json stop_check_samples.json
  p1_rendered_prompt.txt
  medoid_ranking.csv medoid_look_sheet.html medoid.json
  pair_cache.jsonl judge_texts.jsonl radgraph_annotations.jsonl score_inputs.json
  assignment.jsonl pairs.jsonl d147_pairs_all.jsonl read_sheet.md
  n1_template_local.json
)
REQUIRED_IGNORES=(checkpoints/ secrets/ 'id_ecdsa*' '*_deploy' .netrc data/)

if [[ -d "$ROOT/runs/$ID" ]]; then KIND=runs
elif [[ -d "$ROOT/analysis/$ID" ]]; then KIND=analysis
else die "no runs/$ID or analysis/$ID under $ROOT"
fi
SRC="$ROOT/$KIND/$ID"
DEST="$RESULTS/$KIND/$ID"

[[ -d "$RESULTS/.git" ]] || die "$RESULTS is not a git clone"
[[ -f "$RESULTS/.gitignore" ]] || die "$RESULTS/.gitignore is missing"
for pat in "${REQUIRED_IGNORES[@]}"; do
  grep -qxF -- "$pat" "$RESULTS/.gitignore" || die "results .gitignore lacks '$pat'"
done
[[ -f "$RESULTS/.gitattributes" ]] && grep -qxF -- '* -text' "$RESULTS/.gitattributes" \
  || die "results .gitattributes lacks '* -text'"

[[ -f "$SRC/STATUS" ]] || die "$SRC has no STATUS"
status="$(head -c 200 "$SRC/STATUS" | tr -d '\r\n')"
[[ -n "$status" ]] || die "$ID has an empty STATUS"
[[ "$status" != "running" ]] || die "$ID is still running"
if [[ -e "$DEST" ]]; then
  [[ -n "$(git -C "$RESULTS" ls-tree -d HEAD -- "$KIND/$ID")" ]] \
    || die "$DEST exists but is not committed; ask before removing it"
  # Committed earlier; if the upstream branch lacks it, the earlier push failed: retry it.
  if git -C "$RESULTS" rev-parse -q --verify '@{u}' >/dev/null \
     && [[ -z "$(git -C "$RESULTS" ls-tree -d '@{u}' -- "$KIND/$ID")" ]]; then
    [[ "${PUSH_RESULTS_SKIP_PUSH:-0}" == "1" ]] || git -C "$RESULTS" push -q
    printf 'retried the push of %s/%s\n' "$KIND" "$ID"
    exit 0
  fi
  die "$KIND/$ID was already pushed"
fi

is_never_push() {
  local name="$1" item
  for item in "${NEVER_PUSH[@]}"; do [[ "$name" == "$item" ]] && return 0; done
  return 1
}

allowed() {
  local name="$1" item
  is_never_push "$name" && return 1
  # D-143: N1 baseline runs store verbatim Open-i Findings/Impression text in generations.jsonl.
  if [[ "$name" == "generations.jsonl" ]] && { [[ "$ID" == *-n1-* ]] || [[ -f "$SRC/n1_summary.json" ]]; }; then
    return 1
  fi
  for item in "${ALLOW_EXACT[@]}"; do [[ "$name" == "$item" ]] && return 0; done
  for item in "${ALLOW_GLOBS[@]}"; do
    # shellcheck disable=SC2053  # glob match on purpose
    [[ "$name" == $item ]] && return 0
  done
  return 1
}

files=()
for path in "$SRC"/*; do
  [[ -f "$path" && ! -L "$path" ]] || continue
  name="$(basename -- "$path")"
  if ! allowed "$name"; then
    is_never_push "$name" || printf 'push_results: warning: skipping unallow-listed file %s\n' "$name" >&2
    continue
  fi
  size="$(stat -c %s -- "$path")"
  (( size <= MAX_BYTES )) || die "$name is $size bytes (over 50 MiB); not pushed"
  files+=("$name")
done
(( ${#files[@]} > 0 )) || die "no allow-listed files in $SRC"

committed=0
rollback() {
  if [[ "$committed" != 1 && -d "$DEST" ]]; then
    git -C "$RESULTS" reset -q -- "$KIND/$ID" 2>/dev/null || true
    rm -rf -- "$DEST"
  fi
}
trap rollback EXIT
mkdir -p "$RESULTS/$KIND"
mkdir "$DEST"
# DRAC / Lustre /project safety: avoid `cp -p` preserving personal group (triggers false
# Disk quota exceeded on /project; inherit setgid def-<pi> group instead).
for name in "${files[@]}"; do cp --no-preserve=ownership,mode -- "$SRC/$name" "$DEST/$name"; done
(cd "$DEST" && sha256sum -- "${files[@]}" | sort -k2 > SHA256SUMS)

git -C "$RESULTS" add -- "$KIND/$ID"
git -C "$RESULTS" commit -q -m "results: $KIND/$ID" -- "$KIND/$ID"
committed=1
if [[ "${PUSH_RESULTS_SKIP_PUSH:-0}" != "1" ]]; then
  git -C "$RESULTS" push -q
fi
printf 'pushed %s/%s (%d files)\n' "$KIND" "$ID" "${#files[@]}"
