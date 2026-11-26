# PLACEHOLDERS (generated; do not edit)

Every config value that is not `spec`/`decided`, per arm, as a pilot run sees it.
Regenerate: `python -m vlsft.placeholders --write PLACEHOLDERS.md` (M0 spec §2.5).

## Arm A1

39 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `analysis.positive_control_lexicon` | '???' | **missing** | before P2's swap check (vlsft.refpool) | user | D-147: the lexicon (incl. IU generic normal phrases) and eligibility string rules, fixed before P2's swap check; research in track tau-lexicon (research/d147_lexicon_choice.md); a versioned configs/ data file once decided |
| `data.cohort.require` | ['findings', 'impression', 'img_frontal'] | candidate | P0 | user | register #5 (single candidate, pinned D-094); research/01_dataset.md §3 |
| `data.views` | 'frontal_only' | candidate | P0 | user | register #6 (pinned D-094); TA Q10 |
| `generation.max_new_tokens` | 128 | candidate | P1 | user | guide §3 row 18 (>99% of impressions); D-093 cap-hit rule |
| `lora.bias` | 'none' | candidate | P3 | user | guide §3 row 19 (framework default, stated); plan l.913-935 asserts it |
| `lrcheck.edge_value_loses` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G3 |
| `lrcheck.flags.ma_rise_strict` | True | candidate | P7 | user | D-067 says 'rising'; strictly greater than the previous average is our reading (the Trainer logs loss rounded, so ties occur). Can move the LR through D-098 |
| `lrcheck.flags.ma_window_after_warmup` | True | candidate | P7 | user | D-067 'after warm-up': our reading is that the averaging window holds post-warm-up steps only (false: windows may reach into warm-up, rises still counted only after it). Can move the LR through D-098 |
| `lrcheck.flags.spike_window` | 20 | candidate | P7 | user | Wortsman's running window is unknown (research/pilot_instability_and_collapse_thresholds.md l.199); 20 post-warm-up steps, matching ma_window, is our choice; report-only, never moves the LR |
| `lrcheck.seed_gap_definition` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G5 |
| `lrcheck.single_survivor` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G2 |
| `lrcheck.step_down_extended_grid` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4b |
| `lrcheck.step_down_no_unflagged_lower` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4a |
| `lrcheck.vetoed_default` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G1 (second ask before P7) |
| `optim.lr` | 0.0001 | candidate | P3 | P7 | D-057 default; P7 (the LR check) chooses it per arm; --lr overrides it per run |
| `optim.max_grad_norm` | 1.0 | candidate | P3 | user | guide §3 row 12 (framework default, stated); one global norm over LoRA + merger |
| `optim.name` | 'adamw_torch_fused' | candidate | P3 | user | D-074 says set optim explicitly; this is transformers 4.57.6's default at torch >= 2.8 (D-074 consequences) |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `scoring.green.fallback_trigger_hours` | 48 | candidate | after P2 timing | user | M5 spec §5 C1: projected main-run GREEN wall-clock on one card; our judgement; a fallback to batch 8 needs the user's OK (D-072 style) |
| `scoring.green.near_cap_margin` | 8 | candidate | P2 | Claude (rule 19) | M5 spec §3.3 (descriptive guard only; [inferred]) |
| `scoring.green.none_pattern` | {'errors': '^\\s*No\\b[^\\n]*\\berrors?\\b', 'matched': '^\\s*No\\b[^\\n]*\\bfindings?\\b'} | candidate | P2 | Claude (rule 19) | M5 spec §3.3 rule 2; case-insensitive; checked against real judge texts at P2 |
| `scoring.models.pins` | {'StanfordAIMI/RRG_scorers': '6646433b3ad83a10f6e141db76d0ece44312b236', 'bert-base-uncased': '86b5e0934494bd15c9632b12f734a8a67f723594', 'distilbert-base-uncased': '12040accade4e8a0f71eabdb258fecc2e7e948be', 'distilroberta-base': 'fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b', 'IAMJB/RadEvalModernBERT': '95c7f8b916f9082afa8b830623403cd798b496de', 'Angelakeke/RaTE-NER-Deberta': '66d4b8189374f9b137e1b8633951ca4b4d758673', 'FremyCompany/BioLORD-2023-C': '4bb5abd13930002136e3a5750b84474763c775c5', 'StanfordAIMI/SRR-BERT-Leaves-with-Statuses': 'aaae29ea9fa94b70815411c9d72fd48078e89cef', 'microsoft/BiomedVLP-CXR-BERT-general': '6172dbfa7c061d635a4b86761b80e324e1995496'} | candidate | scorer warm-up | user | HF API commit shas 2026-11-22/23 (research/radeval_version_choice.md §4.2); the RadGraph-XL backbone is added at the warm-up; checked at the warm-up (M5 spec §2.4) |
| `scoring.models.scorers_dir` | 'models/scorers-v1' | candidate | scorer warm-up | Claude (rule 19) | M5 spec §2.4; P-M5-3 (lands with D-173's tree change) |
| `scoring.parallel_cards` | False | candidate | main-run scoring | Claude (rule 19) | M5 spec §3.5: true only if the §3.9 cross-card pass shows identical judge text on every pair |
| `scoring.too_short.as_missing` | False | candidate | after P2 | user | D-080 item 4: true if P2 shows an empty hypothesis gets 0 significant errors |
| `shadow.ci_level` | '???' | **missing** | P7 | user | G7 |
| `shadow.loss_gap_resamples` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_metrics` | '???' | **missing** | P7 | user | G7; research/early_stopping_text_arm.md §6.4 names ROUGE-L, copy and template rates |
| `shadow.monitor_resample_unit` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_resamples` | '???' | **missing** | P7 | user | G7 |
| `split.final_scheme` | '???' | **missing** | P8 freeze | user | D-114: P8 chooses 70_10_20 or 60_10_30; nothing reads it before |
| `split.fold_map` | {'T20': [0, 1], 'T10': [2], 'V': [3], 'R': [4, 5, 6, 7, 8, 9]} | candidate | P0 | user | register #8 (candidate [Claude]); 10 folds, then the seeded permutation |
| `split.n_folds` | 10 | candidate | P0 | user | register #8 (candidate [Claude]) |
| `split_rule.power_grid.resid_share` | '???' | **missing** | P8 (before V is scored) | user | same as sd_case |
| `split_rule.power_grid.sd_case` | '???' | **missing** | P8 (before V is scored) | user | D-153 item 5 freezes the grid; no file recommends values (research/s1_flags_choice.md l.199). Research before P8 |
| `split_rule.power_grid_draws` | 100000 | candidate | P8 (before V is scored) | user | research/d153_power_grid_values_choice.md §4 (100k: MCSE 0.0013 at power 0.8, about 20 s per n); inside D-153's >= 10,000; not yet accepted |
| `stats.identical_delta_verdict` | '???' | **missing** | final analysis | user | M2 spec I-I5; research/m2_lrcheck_gaps_choice.md G6 |
| `train.grad_accum` | 1 | candidate | P6 | user | guide §3 row 7; at 1 the Trainer's GA loss scaling is moot (build note TL;DR 10) |
| `train.per_device_batch` | 16 | candidate | P6 | user | guide §3 row 7 (effective 16, same split every arm); S-run S4: A1 batch 16 fits one A100 (28.15 GiB); D-092: #38 set from the image arm's P6 memory |

## Arm Bt

39 value(s) not final.

| Key | Value | Status | Needed by | Decides | Source |
|---|---|---|---|---|---|
| `analysis.positive_control_lexicon` | '???' | **missing** | before P2's swap check (vlsft.refpool) | user | D-147: the lexicon (incl. IU generic normal phrases) and eligibility string rules, fixed before P2's swap check; research in track tau-lexicon (research/d147_lexicon_choice.md); a versioned configs/ data file once decided |
| `data.cohort.require` | ['findings', 'impression', 'img_frontal'] | candidate | P0 | user | register #5 (single candidate, pinned D-094); research/01_dataset.md §3 |
| `data.views` | 'frontal_only' | candidate | P0 | user | register #6 (pinned D-094); TA Q10 |
| `generation.max_new_tokens` | 128 | candidate | P1 | user | guide §3 row 18 (>99% of impressions); D-093 cap-hit rule |
| `lora.bias` | 'none' | candidate | P3 | user | guide §3 row 19 (framework default, stated); plan l.913-935 asserts it |
| `lrcheck.edge_value_loses` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G3 |
| `lrcheck.flags.ma_rise_strict` | True | candidate | P7 | user | D-067 says 'rising'; strictly greater than the previous average is our reading (the Trainer logs loss rounded, so ties occur). Can move the LR through D-098 |
| `lrcheck.flags.ma_window_after_warmup` | True | candidate | P7 | user | D-067 'after warm-up': our reading is that the averaging window holds post-warm-up steps only (false: windows may reach into warm-up, rises still counted only after it). Can move the LR through D-098 |
| `lrcheck.flags.spike_window` | 20 | candidate | P7 | user | Wortsman's running window is unknown (research/pilot_instability_and_collapse_thresholds.md l.199); 20 post-warm-up steps, matching ma_window, is our choice; report-only, never moves the LR |
| `lrcheck.seed_gap_definition` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G5 |
| `lrcheck.single_survivor` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G2 |
| `lrcheck.step_down_extended_grid` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4b |
| `lrcheck.step_down_no_unflagged_lower` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G4a |
| `lrcheck.vetoed_default` | '???' | **missing** | P7 | user | research/m2_lrcheck_gaps_choice.md G1 (second ask before P7) |
| `optim.lr` | 0.0001 | candidate | P3 | P7 | D-057 default; P7 (the LR check) chooses it per arm; --lr overrides it per run |
| `optim.max_grad_norm` | 1.0 | candidate | P3 | user | guide §3 row 12 (framework default, stated); one global norm over LoRA + merger |
| `optim.name` | 'adamw_torch_fused' | candidate | P3 | user | D-074 says set optim explicitly; this is transformers 4.57.6's default at torch >= 2.8 (D-074 consequences) |
| `prompt.image_only_user_text` | 'impression:' | candidate | P2 | user | D-081 as amended by D-116; P2 plumbing only (D-168); TA Q2 |
| `scoring.green.fallback_trigger_hours` | 48 | candidate | after P2 timing | user | M5 spec §5 C1: projected main-run GREEN wall-clock on one card; our judgement; a fallback to batch 8 needs the user's OK (D-072 style) |
| `scoring.green.near_cap_margin` | 8 | candidate | P2 | Claude (rule 19) | M5 spec §3.3 (descriptive guard only; [inferred]) |
| `scoring.green.none_pattern` | {'errors': '^\\s*No\\b[^\\n]*\\berrors?\\b', 'matched': '^\\s*No\\b[^\\n]*\\bfindings?\\b'} | candidate | P2 | Claude (rule 19) | M5 spec §3.3 rule 2; case-insensitive; checked against real judge texts at P2 |
| `scoring.models.pins` | {'StanfordAIMI/RRG_scorers': '6646433b3ad83a10f6e141db76d0ece44312b236', 'bert-base-uncased': '86b5e0934494bd15c9632b12f734a8a67f723594', 'distilbert-base-uncased': '12040accade4e8a0f71eabdb258fecc2e7e948be', 'distilroberta-base': 'fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b', 'IAMJB/RadEvalModernBERT': '95c7f8b916f9082afa8b830623403cd798b496de', 'Angelakeke/RaTE-NER-Deberta': '66d4b8189374f9b137e1b8633951ca4b4d758673', 'FremyCompany/BioLORD-2023-C': '4bb5abd13930002136e3a5750b84474763c775c5', 'StanfordAIMI/SRR-BERT-Leaves-with-Statuses': 'aaae29ea9fa94b70815411c9d72fd48078e89cef', 'microsoft/BiomedVLP-CXR-BERT-general': '6172dbfa7c061d635a4b86761b80e324e1995496'} | candidate | scorer warm-up | user | HF API commit shas 2026-11-22/23 (research/radeval_version_choice.md §4.2); the RadGraph-XL backbone is added at the warm-up; checked at the warm-up (M5 spec §2.4) |
| `scoring.models.scorers_dir` | 'models/scorers-v1' | candidate | scorer warm-up | Claude (rule 19) | M5 spec §2.4; P-M5-3 (lands with D-173's tree change) |
| `scoring.parallel_cards` | False | candidate | main-run scoring | Claude (rule 19) | M5 spec §3.5: true only if the §3.9 cross-card pass shows identical judge text on every pair |
| `scoring.too_short.as_missing` | False | candidate | after P2 | user | D-080 item 4: true if P2 shows an empty hypothesis gets 0 significant errors |
| `shadow.ci_level` | '???' | **missing** | P7 | user | G7 |
| `shadow.loss_gap_resamples` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_metrics` | '???' | **missing** | P7 | user | G7; research/early_stopping_text_arm.md §6.4 names ROUGE-L, copy and template rates |
| `shadow.monitor_resample_unit` | '???' | **missing** | P7 | user | G7 |
| `shadow.monitor_resamples` | '???' | **missing** | P7 | user | G7 |
| `split.final_scheme` | '???' | **missing** | P8 freeze | user | D-114: P8 chooses 70_10_20 or 60_10_30; nothing reads it before |
| `split.fold_map` | {'T20': [0, 1], 'T10': [2], 'V': [3], 'R': [4, 5, 6, 7, 8, 9]} | candidate | P0 | user | register #8 (candidate [Claude]); 10 folds, then the seeded permutation |
| `split.n_folds` | 10 | candidate | P0 | user | register #8 (candidate [Claude]) |
| `split_rule.power_grid.resid_share` | '???' | **missing** | P8 (before V is scored) | user | same as sd_case |
| `split_rule.power_grid.sd_case` | '???' | **missing** | P8 (before V is scored) | user | D-153 item 5 freezes the grid; no file recommends values (research/s1_flags_choice.md l.199). Research before P8 |
| `split_rule.power_grid_draws` | 100000 | candidate | P8 (before V is scored) | user | research/d153_power_grid_values_choice.md §4 (100k: MCSE 0.0013 at power 0.8, about 20 s per n); inside D-153's >= 10,000; not yet accepted |
| `stats.identical_delta_verdict` | '???' | **missing** | final analysis | user | M2 spec I-I5; research/m2_lrcheck_gaps_choice.md G6 |
| `train.grad_accum` | 1 | candidate | P6 | user | guide §3 row 7; at 1 the Trainer's GA loss scaling is moot (build note TL;DR 10) |
| `train.per_device_batch` | 16 | candidate | P6 | user | guide §3 row 7 (effective 16, same split every arm); S-run S4: A1 batch 16 fits one A100 (28.15 GiB); D-092: #38 set from the image arm's P6 memory |
