# v3 (8 categories): validation report and one-time test result for the five new categories

Config `configs/final_config_v3.json` (sha256 `260c880dd3cd44bb...`). Reader: DeBERTa-v3-base, joint model on 8 categories, 3-seed logit ensemble (seeds 42, 43, 44), frozen word embeddings, RTX 2050 4 GB (peak 2,655 MiB per training run, about 41 min per seed). Validation: 81 contracts. Test: 102 contracts, read once, for the five new categories only.

## Validation (tuned here: k, presence threshold, span threshold, uncertain band)

| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |
|---|---|---|
| B1_rules | 0.7572 [0.7052, 0.7991] | 0.4025 [0.3672, 0.4398] |
| B2_bm25_k10_rules | 0.7329 [0.685, 0.775] | 0.3772 [0.343, 0.415] |
| B3_reader_all_chunks | 0.9634 [0.9481, 0.9769] | 0.804 [0.7793, 0.8303] |
| Full_bm25_topk_reader | 0.9698 [0.9557, 0.9822] | 0.8041 [0.7743, 0.8316] |

5-fold CV estimate of the whole tuning procedure on validation (Full): presence 0.9493, span 0.7688. Uncertain band: 2.0 logits.

### Per category (validation, Full system) next to the v2 ensemble for the three original categories

| Category | k | Presence F1 | Span F1 | v2 presence F1 | v2 span F1 |
|---|---:|---:|---:|---:|---:|
| Governing Law | 80 | 1.0 | 0.9865 | 1.0 | 0.9799 |
| Expiration Date | 80 | 0.9606 | 0.869 | 0.9531 | 0.8456 |
| Anti-Assignment | 160 | 0.9915 | 0.7692 | 0.9915 | 0.7676 |
| Cap On Liability | 160 | 0.9804 | 0.744 | - | - |
| Termination For Convenience | 20 | 0.8923 | 0.7711 | - | - |
| Renewal Term | 10 | 0.9811 | 0.9455 | - | - |
| Audit Rights | 40 | 0.9639 | 0.6524 | - | - |
| License Grant | 160 | 0.9885 | 0.6953 | - | - |

The three original categories do not get worse on validation. Their TEST results remain those of v1/v2 and are not re-run.

## Test result for the five new categories (one run, nothing changed afterwards)

| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |
|---|---|---|
| B1_rules | 0.7415 [0.6757, 0.8003] | 0.4307 [0.3745, 0.4857] |
| B2_bm25_k10_rules | 0.7049 [0.6385, 0.7616] | 0.3859 [0.3276, 0.4419] |
| B3_reader_all_chunks | 0.8767 [0.8376, 0.9122] | 0.6824 [0.6319, 0.7292] |
| Full_bm25_topk_reader | 0.8664 [0.8261, 0.9052] | 0.6728 [0.6267, 0.7176] |

| Category | Presence P | Presence R | Presence F1 | Span F1 | Substring OK |
|---|---:|---:|---:|---:|---:|
| Cap On Liability | 0.8269 | 0.9773 | 0.8958 | 0.6957 | 1.0 |
| Termination For Convenience | 0.6842 | 0.8966 | 0.7761 | 0.6667 | 1.0 |
| Renewal Term | 0.75 | 0.9231 | 0.8276 | 0.7302 | 1.0 |
| Audit Rights | 1.0 | 0.8421 | 0.9143 | 0.6235 | 1.0 |
| License Grant | 0.9375 | 0.9 | 0.9184 | 0.6479 | 1.0 |

Paired differences (contract-level bootstrap): {"Full_bm25_topk_reader - B1_rules [presence macro F1]": {"mean": 0.1265, "ci95": [0.0607, 0.1914]}, "Full_bm25_topk_reader - B1_rules [span macro F1]": {"mean": 0.2434, "ci95": [0.1915, 0.3015]}, "Full_bm25_topk_reader - B2_bm25_k10_rules [presence macro F1]": {"mean": 0.1632, "ci95": [0.0932, 0.2323]}, "Full_bm25_topk_reader - B2_bm25_k10_rules [span macro F1]": {"mean": 0.2875, "ci95": [0.2355, 0.3481]}, "Full_bm25_topk_reader - B3_reader_all_chunks [presence macro F1]": {"mean": -0.0101, "ci95": [-0.0308, 0.0057]}, "Full_bm25_topk_reader - B3_reader_all_chunks [span macro F1]": {"mean": -0.0096, "ci95": [-0.0337, 0.0117]}}

## Reading the validation-to-test gap
- Validation presence macro F1 over the five new categories alone is 0.961 (span 0.762); on test it is 0.866 (span 0.673). The test value is below the validation bootstrap interval, so it is not sampling noise of the validation set only.
- Test recall is high (0.84-0.98) and test precision is lower (Termination For Convenience 0.68, Cap On Liability 0.83): thresholds fitted on 26-50 validation positives per category lean towards recall and do not transfer perfectly. No threshold was changed after seeing test (rule of the project).
- The reader alone (B3, all chunks) is as good as with BM25 retrieval (difference within the interval): retrieval gives speed, not accuracy.
- The reader beats the rule baseline by about 0.13 presence F1 and 0.24 span F1 (intervals exclude 0).

## Error analysis of the new categories (validation, `scripts/error_analysis.py`, `reports/gate_v3_error_summary.json`)
- Presence errors are few on validation (Cap On Liability 2 FP; Termination For Convenience 6 FP, 1 FN; Renewal Term 1 FP; Audit Rights 1 FP, 2 FN; License Grant 1 FN).
- Termination For Convenience false positives are mostly other termination clauses (termination for cause, insurance cancellation notice, agent termination rights): same words, different legal meaning.
- Cap On Liability false positives are carve-outs and disclaimers ('in no event shall the Agent be required to...') that look like limitation sentences.
- Audit Rights false positives include quality inspections (a licensor inspecting services), false negatives include books-and-records obligations written as 'make available'.
- Span metrics are lower than presence for Audit Rights, License Grant and Cap On Liability: gold spans in these categories are multi-sentence and long; the model often returns the key sentence only (partial overlap) or misses one of several spans.
- Expiration Date and Renewal Term share a sentence in 23% of train cases; both findings may point at the same text by design.

## Not done
- Legal-BERT secondary reader, BM25 paraphrase ablation and cross-template robustness (optional A2) were not run.
