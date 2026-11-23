# PLACEHOLDERS (generated; do not edit)

Every config value that is not `spec`/`decided`, per arm, as a pilot run sees it.
Regenerate: `python -m vlsft.placeholders --write PLACEHOLDERS.md` (M0 spec §2.5).

## Arm A1

22 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `data.cohort.require` | ['findings', 'impression', 'img_frontal'] | candidate | P0 | user | register #5 (single candidate, pinned D-094); research/01_dataset.md §3 |
| `data.cohort.views` | 'frontal_only' | candidate | P0 | user | register #6 (pinned D-094); TA Q10 |
| `frozen.monitor_ids` | '???' | **missing** | P3 | user | D-113: drawn once at P0, then frozen; research/pilot_rule_keys_choice.md l.592 |
| `frozen.split` | '???' | **missing** | every run after P0 | user | D-089, D-144: {version, sha256} set at the P0 sign-off |
| `lrcheck.edge_value_loses` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G3 |
| `lrcheck.seed_gap_definition` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G5 |
| `lrcheck.single_survivor` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G2 |
| `lrcheck.step_down_extended_grid` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4b |
| `lrcheck.step_down_no_unflagged_lower` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4a |
| `lrcheck.vetoed_default` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G1 (second ask before P7) |
| `medoid.method` | '???' | **missing** | P8 (pilot medoid pass) | user | M1 spec §4.5: medoid research v3 owed (D-149's selection step) |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `shadow.ci_level` | '???' | **missing** | P7 | user | G7 |
| `shadow.loss_gap_resamples` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_metrics` | '???' | **missing** | P7 | user | G7; research/early_stopping_text_arm.md §6.4 names ROUGE-L, copy and template rates |
| `shadow.monitor_resample_unit` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_resamples` | '???' | **missing** | P7 | user | G7 |
| `split.final_scheme` | '???' | **missing** | P8 freeze | user | D-114: P8 chooses 70_10_20 or 60_10_30; nothing reads it before |
| `split.fold_map` | {'T20': [0, 1], 'T10': [2], 'V': [3], 'R': [4, 5, 6, 7, 8, 9]} | candidate | P0 | user | register #8 (candidate [Claude]); 10 folds, then the seeded permutation |
| `split_rule.power_grid.resid_share` | '???' | **missing** | P8 (before V is scored) | user | same as sd_case |
| `split_rule.power_grid.sd_case` | '???' | **missing** | P8 (before V is scored) | user | D-153 item 5 freezes the grid; no file recommends values (research/s1_flags_choice.md l.199). Research before P8 |
| `stats.identical_delta_verdict` | '???' | **missing** | final analysis | user | M2 spec I-I5; research/m2_lrcheck_gaps_choice.md G6 |

## Arm Bt

22 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `data.cohort.require` | ['findings', 'impression', 'img_frontal'] | candidate | P0 | user | register #5 (single candidate, pinned D-094); research/01_dataset.md §3 |
| `data.cohort.views` | 'frontal_only' | candidate | P0 | user | register #6 (pinned D-094); TA Q10 |
| `frozen.monitor_ids` | '???' | **missing** | P3 | user | D-113: drawn once at P0, then frozen; research/pilot_rule_keys_choice.md l.592 |
| `frozen.split` | '???' | **missing** | every run after P0 | user | D-089, D-144: {version, sha256} set at the P0 sign-off |
| `lrcheck.edge_value_loses` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G3 |
| `lrcheck.seed_gap_definition` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G5 |
| `lrcheck.single_survivor` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G2 |
| `lrcheck.step_down_extended_grid` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4b |
| `lrcheck.step_down_no_unflagged_lower` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4a |
| `lrcheck.vetoed_default` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G1 (second ask before P7) |
| `medoid.method` | '???' | **missing** | P8 (pilot medoid pass) | user | M1 spec §4.5: medoid research v3 owed (D-149's selection step) |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `shadow.ci_level` | '???' | **missing** | P7 | user | G7 |
| `shadow.loss_gap_resamples` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_metrics` | '???' | **missing** | P7 | user | G7; research/early_stopping_text_arm.md §6.4 names ROUGE-L, copy and template rates |
| `shadow.monitor_resample_unit` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_resamples` | '???' | **missing** | P7 | user | G7 |
| `split.final_scheme` | '???' | **missing** | P8 freeze | user | D-114: P8 chooses 70_10_20 or 60_10_30; nothing reads it before |
| `split.fold_map` | {'T20': [0, 1], 'T10': [2], 'V': [3], 'R': [4, 5, 6, 7, 8, 9]} | candidate | P0 | user | register #8 (candidate [Claude]); 10 folds, then the seeded permutation |
| `split_rule.power_grid.resid_share` | '???' | **missing** | P8 (before V is scored) | user | same as sd_case |
| `split_rule.power_grid.sd_case` | '???' | **missing** | P8 (before V is scored) | user | D-153 item 5 freezes the grid; no file recommends values (research/s1_flags_choice.md l.199). Research before P8 |
| `stats.identical_delta_verdict` | '???' | **missing** | final analysis | user | M2 spec I-I5; research/m2_lrcheck_gaps_choice.md G6 |
