# PLACEHOLDERS (generated; do not edit)

Every config value that is not `spec`/`decided`, per arm, as a pilot run sees it.
Regenerate: `python -m vlsft.placeholders --write PLACEHOLDERS.md` (M0 spec §2.5).

## Arm A1

2 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `split_rule.power_grid.sd_case` | '???' | **missing** | ablation A20 only | user | UNUSED by the D-023 read since D-231 (exact lookup in spread at the realised n, no u grid); needed only if ablation A20 builds the D-153 u grid (vlsft.s1_grid). D-153 item 5 |

## Arm Bt

2 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `split_rule.power_grid.sd_case` | '???' | **missing** | ablation A20 only | user | UNUSED by the D-023 read since D-231 (exact lookup in spread at the realised n, no u grid); needed only if ablation A20 builds the D-153 u grid (vlsft.s1_grid). D-153 item 5 |
