# PLACEHOLDERS (generated; do not edit)

Every config value that is not `spec`/`decided`, per arm, as a pilot run sees it.
Regenerate: `python -m vlsft.placeholders --write PLACEHOLDERS.md` (M0 spec §2.5).

## Arm A1

8 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `analysis.final.copy_empty_gap_points` | 2 | candidate | final analysis (F5) | user | D-180 item 4: 'sensitive to empty outputs' if 0-token rates differ by more than 2 points (plan section 11; P-3) |
| `analysis.final.drop_rate_threshold` | '???' | **missing** | final analysis (F5) | user | D-130: drop-rate threshold for co-reporting the available-seed view; a placeholder set after P2 (plan section 11; G-8) |
| `analysis.final.helped_hurt_epsilon` | '???' | **missing** | final analysis (F5) | user | D-127 item 1 / D-073: per primary, 0 if the identical-settings validation rerun is 100% identical, else the 95th percentile of \|Delta\| over the rerun pairs (plan sections 7.5, 17 F5) |
| `analysis.final.ir_candidates` | {'shared_head_min_per_group': 50, 'effusion_min_positives': 30} | candidate | image-reliance readouts (F5) | user | D-255 (plan sections 7.7, 7.9, 7.11): candidate values, revisable only before the final models' V outputs are scored (P-4) |
| `analysis.final.missing_gap_points` | 2 | candidate | final analysis (F5) | user | D-080 item 3 / D-130: 'sensitive to missingness' if missing rates differ by more than 2 points (plan section 11; G-8, P-3) |
| `analysis.final.reading_set` | {'budget_min': 480, 'floor_min': 200, 'shares': {'CG': 0.4, 'CR': 0.2, 'X': 0.2, 'O': 0.2}, 'minutes_per_case': {'CG': 2.5, 'CR': 2.5, 'X': 2, 'O': 2}, 'pair_minutes': 2, 'replication': 0.25, 'mismatch_bins': {'high': 70, 'low': 30}} | candidate | reading set (F4) | user | D-165 item 10 (research/reading_set_choice.md R4, R5, R7): judgement values frozen after the pilot dry run, before any main-run test output (plan section 15; G-16, F4) |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `split_rule.power_grid.sd_case` | '???' | **missing** | ablation A20 only | user | UNUSED by the D-023 read since D-231 (exact lookup in spread at the realised n, no u grid); needed only if ablation A20 builds the D-153 u grid (vlsft.s1_grid). D-153 item 5 |

## Arm Bt

8 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `analysis.final.copy_empty_gap_points` | 2 | candidate | final analysis (F5) | user | D-180 item 4: 'sensitive to empty outputs' if 0-token rates differ by more than 2 points (plan section 11; P-3) |
| `analysis.final.drop_rate_threshold` | '???' | **missing** | final analysis (F5) | user | D-130: drop-rate threshold for co-reporting the available-seed view; a placeholder set after P2 (plan section 11; G-8) |
| `analysis.final.helped_hurt_epsilon` | '???' | **missing** | final analysis (F5) | user | D-127 item 1 / D-073: per primary, 0 if the identical-settings validation rerun is 100% identical, else the 95th percentile of \|Delta\| over the rerun pairs (plan sections 7.5, 17 F5) |
| `analysis.final.ir_candidates` | {'shared_head_min_per_group': 50, 'effusion_min_positives': 30} | candidate | image-reliance readouts (F5) | user | D-255 (plan sections 7.7, 7.9, 7.11): candidate values, revisable only before the final models' V outputs are scored (P-4) |
| `analysis.final.missing_gap_points` | 2 | candidate | final analysis (F5) | user | D-080 item 3 / D-130: 'sensitive to missingness' if missing rates differ by more than 2 points (plan section 11; G-8, P-3) |
| `analysis.final.reading_set` | {'budget_min': 480, 'floor_min': 200, 'shares': {'CG': 0.4, 'CR': 0.2, 'X': 0.2, 'O': 0.2}, 'minutes_per_case': {'CG': 2.5, 'CR': 2.5, 'X': 2, 'O': 2}, 'pair_minutes': 2, 'replication': 0.25, 'mismatch_bins': {'high': 70, 'low': 30}} | candidate | reading set (F4) | user | D-165 item 10 (research/reading_set_choice.md R4, R5, R7): judgement values frozen after the pilot dry run, before any main-run test output (plan section 15; G-16, F4) |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `split_rule.power_grid.sd_case` | '???' | **missing** | ablation A20 only | user | UNUSED by the D-023 read since D-231 (exact lookup in spread at the realised n, no u grid); needed only if ablation A20 builds the D-153 u grid (vlsft.s1_grid). D-153 item 5 |
