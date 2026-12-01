# PLACEHOLDERS (generated; do not edit)

Every config value that is not `spec`/`decided`, per arm, as a pilot run sees it.
Regenerate: `python -m vlsft.placeholders --write PLACEHOLDERS.md` (M0 spec §2.5).

## Arm A1

17 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `analysis.final.copy_empty_gap_points` | 2 | candidate | final analysis (F5) | user | D-180 item 4: 'sensitive to empty outputs' if 0-token rates differ by more than 2 points (plan section 11; P-3) |
| `analysis.final.drop_rate_threshold` | '???' | **missing** | final analysis (F5) | user | D-130: drop-rate threshold for co-reporting the available-seed view; a placeholder set after P2 (plan section 11; G-8) |
| `analysis.final.helped_hurt_epsilon` | '???' | **missing** | final analysis (F5) | user | D-127 item 1 / D-073: per primary, 0 if the identical-settings validation rerun is 100% identical, else the 95th percentile of \|Delta\| over the rerun pairs (plan sections 7.5, 17 F5) |
| `analysis.final.ir_candidates` | {'shared_head_min_per_group': 50, 'effusion_min_positives': 30} | candidate | image-reliance readouts (F5) | user | D-255 (plan sections 7.7, 7.9, 7.11): candidate values, revisable only before the final models' V outputs are scored (P-4) |
| `analysis.final.missing_gap_points` | 2 | candidate | final analysis (F5) | user | D-080 item 3 / D-130: 'sensitive to missingness' if missing rates differ by more than 2 points (plan section 11; G-8, P-3) |
| `analysis.final.reading_set` | {'budget_min': 480, 'floor_min': 200, 'shares': {'CG': 0.4, 'CR': 0.2, 'X': 0.2, 'O': 0.2}, 'minutes_per_case': {'CG': 2.5, 'CR': 2.5, 'X': 2, 'O': 2}, 'pair_minutes': 2, 'replication': 0.25, 'mismatch_bins': {'high': 70, 'low': 30}} | candidate | reading set (F4) | user | D-165 item 10 (research/reading_set_choice.md R4, R5, R7): judgement values frozen after the pilot dry run, before any main-run test output (plan section 15; G-16, F4) |
| `analysis.final.worst_case_quantile` | 0.95 | candidate | final analysis (F5) | user | D-080 item 2: worst-case imputation at the arm's 95th-percentile count (plan section 11; G-8, P-3) |
| `generation.max_new_tokens` | 128 | candidate | P1 | user | guide §3 row 18 (>99% of impressions); D-093 cap-hit rule |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `scoring.green.fallback_trigger_hours` | 48 | candidate | after P2 timing | user | M5 spec §5 C1: projected main-run GREEN wall-clock on one card; our judgement; a fallback to batch 8 needs the user's OK (D-072 style) |
| `scoring.green.near_cap_margin` | 8 | candidate | P2 | Claude (rule 19) | M5 spec §3.3 (descriptive guard only; [inferred]) |
| `scoring.green.none_pattern` | {'errors': '^\\s*No\\b[^\\n]*\\berrors?\\b', 'matched': '^\\s*No\\b[^\\n]*\\bfindings?\\b'} | candidate | P2 | Claude (rule 19) | M5 spec §3.3 rule 2; case-insensitive; checked against real judge texts at P2 |
| `scoring.models.pins` | {'StanfordAIMI/RRG_scorers': '6646433b3ad83a10f6e141db76d0ece44312b236', 'bert-base-uncased': '86b5e0934494bd15c9632b12f734a8a67f723594', 'distilbert-base-uncased': '12040accade4e8a0f71eabdb258fecc2e7e948be', 'distilroberta-base': 'fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b', 'IAMJB/RadEvalModernBERT': '95c7f8b916f9082afa8b830623403cd798b496de', 'Angelakeke/RaTE-NER-Deberta': '66d4b8189374f9b137e1b8633951ca4b4d758673', 'FremyCompany/BioLORD-2023-C': '4bb5abd13930002136e3a5750b84474763c775c5', 'StanfordAIMI/SRR-BERT-Leaves-with-Statuses': 'aaae29ea9fa94b70815411c9d72fd48078e89cef', 'microsoft/BiomedVLP-CXR-BERT-general': '6172dbfa7c061d635a4b86761b80e324e1995496', 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext': 'e1354b7a3a09615f6aba48dfad4b7a613eef7062', 'stanfordnlp/stanza-en': '03960e981a2e7e86151a898a8e675d2026cecc73'} | candidate | scorer warm-up | user | HF API commit shas 2026-11-22/23 (research/radeval_version_choice.md §4.2); P2 warm-up on the container 2026-11-27 (track p2-scoring): every earlier pin MATCH; NEW, recorded here: PubMedBERT (original RadGraph backbone, radcliq/radgraph_radcliq) at refs/main and stanza-en at tag v1.15.0 (temporal, shell tests only); RadGraph-XL backbone = BiomedVLP-CXR-BERT-general (M5 spec §2.4) |
| `scoring.models.scorers_dir` | 'models/scorers-v1' | candidate | scorer warm-up | Claude (rule 19) | M5 spec §2.4; P-M5-3 (lands with D-173's tree change) |
| `scoring.parallel_cards` | False | candidate | main-run scoring | Claude (rule 19) | M5 spec §3.5: true only if the §3.9 cross-card pass shows identical judge text on every pair |
| `scoring.too_short.as_missing` | False | candidate | after P2 | user | D-080 item 4: true if P2 shows an empty hypothesis gets 0 significant errors |
| `split_rule.power_grid.sd_case` | '???' | **missing** | ablation A20 only | user | UNUSED by the D-023 read since D-231 (exact lookup in spread at the realised n, no u grid); needed only if ablation A20 builds the D-153 u grid (vlsft.s1_grid). D-153 item 5 |

## Arm Bt

17 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `analysis.final.copy_empty_gap_points` | 2 | candidate | final analysis (F5) | user | D-180 item 4: 'sensitive to empty outputs' if 0-token rates differ by more than 2 points (plan section 11; P-3) |
| `analysis.final.drop_rate_threshold` | '???' | **missing** | final analysis (F5) | user | D-130: drop-rate threshold for co-reporting the available-seed view; a placeholder set after P2 (plan section 11; G-8) |
| `analysis.final.helped_hurt_epsilon` | '???' | **missing** | final analysis (F5) | user | D-127 item 1 / D-073: per primary, 0 if the identical-settings validation rerun is 100% identical, else the 95th percentile of \|Delta\| over the rerun pairs (plan sections 7.5, 17 F5) |
| `analysis.final.ir_candidates` | {'shared_head_min_per_group': 50, 'effusion_min_positives': 30} | candidate | image-reliance readouts (F5) | user | D-255 (plan sections 7.7, 7.9, 7.11): candidate values, revisable only before the final models' V outputs are scored (P-4) |
| `analysis.final.missing_gap_points` | 2 | candidate | final analysis (F5) | user | D-080 item 3 / D-130: 'sensitive to missingness' if missing rates differ by more than 2 points (plan section 11; G-8, P-3) |
| `analysis.final.reading_set` | {'budget_min': 480, 'floor_min': 200, 'shares': {'CG': 0.4, 'CR': 0.2, 'X': 0.2, 'O': 0.2}, 'minutes_per_case': {'CG': 2.5, 'CR': 2.5, 'X': 2, 'O': 2}, 'pair_minutes': 2, 'replication': 0.25, 'mismatch_bins': {'high': 70, 'low': 30}} | candidate | reading set (F4) | user | D-165 item 10 (research/reading_set_choice.md R4, R5, R7): judgement values frozen after the pilot dry run, before any main-run test output (plan section 15; G-16, F4) |
| `analysis.final.worst_case_quantile` | 0.95 | candidate | final analysis (F5) | user | D-080 item 2: worst-case imputation at the arm's 95th-percentile count (plan section 11; G-8, P-3) |
| `generation.max_new_tokens` | 128 | candidate | P1 | user | guide §3 row 18 (>99% of impressions); D-093 cap-hit rule |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `scoring.green.fallback_trigger_hours` | 48 | candidate | after P2 timing | user | M5 spec §5 C1: projected main-run GREEN wall-clock on one card; our judgement; a fallback to batch 8 needs the user's OK (D-072 style) |
| `scoring.green.near_cap_margin` | 8 | candidate | P2 | Claude (rule 19) | M5 spec §3.3 (descriptive guard only; [inferred]) |
| `scoring.green.none_pattern` | {'errors': '^\\s*No\\b[^\\n]*\\berrors?\\b', 'matched': '^\\s*No\\b[^\\n]*\\bfindings?\\b'} | candidate | P2 | Claude (rule 19) | M5 spec §3.3 rule 2; case-insensitive; checked against real judge texts at P2 |
| `scoring.models.pins` | {'StanfordAIMI/RRG_scorers': '6646433b3ad83a10f6e141db76d0ece44312b236', 'bert-base-uncased': '86b5e0934494bd15c9632b12f734a8a67f723594', 'distilbert-base-uncased': '12040accade4e8a0f71eabdb258fecc2e7e948be', 'distilroberta-base': 'fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b', 'IAMJB/RadEvalModernBERT': '95c7f8b916f9082afa8b830623403cd798b496de', 'Angelakeke/RaTE-NER-Deberta': '66d4b8189374f9b137e1b8633951ca4b4d758673', 'FremyCompany/BioLORD-2023-C': '4bb5abd13930002136e3a5750b84474763c775c5', 'StanfordAIMI/SRR-BERT-Leaves-with-Statuses': 'aaae29ea9fa94b70815411c9d72fd48078e89cef', 'microsoft/BiomedVLP-CXR-BERT-general': '6172dbfa7c061d635a4b86761b80e324e1995496', 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext': 'e1354b7a3a09615f6aba48dfad4b7a613eef7062', 'stanfordnlp/stanza-en': '03960e981a2e7e86151a898a8e675d2026cecc73'} | candidate | scorer warm-up | user | HF API commit shas 2026-11-22/23 (research/radeval_version_choice.md §4.2); P2 warm-up on the container 2026-11-27 (track p2-scoring): every earlier pin MATCH; NEW, recorded here: PubMedBERT (original RadGraph backbone, radcliq/radgraph_radcliq) at refs/main and stanza-en at tag v1.15.0 (temporal, shell tests only); RadGraph-XL backbone = BiomedVLP-CXR-BERT-general (M5 spec §2.4) |
| `scoring.models.scorers_dir` | 'models/scorers-v1' | candidate | scorer warm-up | Claude (rule 19) | M5 spec §2.4; P-M5-3 (lands with D-173's tree change) |
| `scoring.parallel_cards` | False | candidate | main-run scoring | Claude (rule 19) | M5 spec §3.5: true only if the §3.9 cross-card pass shows identical judge text on every pair |
| `scoring.too_short.as_missing` | False | candidate | after P2 | user | D-080 item 4: true if P2 shows an empty hypothesis gets 0 significant errors |
| `split_rule.power_grid.sd_case` | '???' | **missing** | ablation A20 only | user | UNUSED by the D-023 read since D-231 (exact lookup in spread at the realised n, no u grid); needed only if ablation A20 builds the D-153 u grid (vlsft.s1_grid). D-153 item 5 |
