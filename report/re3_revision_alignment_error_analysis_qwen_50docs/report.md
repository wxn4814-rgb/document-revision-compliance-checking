# Re3-Sci Alignment Error Analysis

- Run: `report\re3_revision_alignment_experiment_qwen_50docs`
- Baseline comparison: `report\re3_revision_alignment_experiment_baseline_50docs_v2`

## Source Metrics

| Metric | Value |
|---|---:|
| Precision | 0.463110 |
| Recall / Coverage | 0.784263 |
| F1 | 0.582343 |
| Action Macro-F1 | 0.589100 |

## Counts

| Count | Value |
|---|---:|
| gold_edits | 2313 |
| predictions | 11195 |
| matched_gold_edits | 1814 |
| missed_gold_edits | 499 |
| false_positive_predictions | 2103 |

## Miss Reasons

| Reason | Count |
|---|---:|
| same_pair_wrong_action | 202 |
| source_and_target_seen_separately | 196 |
| no_related_prediction | 43 |
| added_sentence_not_predicted | 30 |
| deleted_sentence_not_predicted | 18 |
| source_seen_target_missing | 6 |
| target_seen_source_missing | 4 |

## Miss Reasons By Action

### Add

| Reason | Count |
|---|---:|
| same_pair_wrong_action | 60 |
| added_sentence_not_predicted | 30 |

### Delete

| Reason | Count |
|---|---:|
| same_pair_wrong_action | 59 |
| deleted_sentence_not_predicted | 18 |

### Modify

| Reason | Count |
|---|---:|
| source_and_target_seen_separately | 196 |
| same_pair_wrong_action | 83 |
| no_related_prediction | 43 |
| source_seen_target_missing | 6 |
| target_seen_source_missing | 4 |

## Baseline Comparison

| Category | Count |
|---|---:|
| baseline_only | 73 |
| both_covered | 1740 |
| both_missed | 426 |
| ours_only | 74 |

## Output Files

- `error_summary.json`: aggregate diagnostic statistics
- `matched_gold_edits.jsonl`: gold edits covered by the run
- `missed_gold_edits.jsonl`: uncovered gold edits with miss reasons
- `false_positive_evidence_units.jsonl`: predicted evidence not matched to gold
- `baseline_comparison_misses.jsonl`: gold edits missed by this run and their baseline comparison category
