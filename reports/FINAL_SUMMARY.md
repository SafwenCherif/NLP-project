# ContractLens — final summary (Gates 0–7)

Decision-support prototype for clause finding in English commercial contracts. Not legal advice; a human reviews every finding. Every number below is copied from a file produced by a script in this repository (see "Trace").

## 1. What was built
- Data: CUAD v1 (Hendrycks et al., arXiv:2103.06268, CC BY 4.0). Contract-level split: train 326 / validation 81 / test 102 contracts (`configs/splits/split_v1.json`).
- System: contract → 256-wordpiece chunks with exact character offsets → BM25 retrieval of the top-k chunks per category → extractive QA reader (DeBERTa-v3-base, MIT licence, word embeddings frozen, trained 3 epochs on train only) → span merge → present / absent / uncertain with a confidence and a review flag. Every evidence span is an exact slice of the contract (substring check = 1.000 in every evaluation).
- Categories: Governing Law, Expiration Date, Anti-Assignment (the minimum set the proposal requires).
- Local review app (`scripts/run_app.py`) with JSON and CSV export; no contract text stored.

## 2. Test results (run once, 102 contracts, frozen config `5e290a1cdc3d…`)
| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |
|---|---|---|
| B1 rules | 0.791 (0.746–0.836) | 0.455 (0.403–0.509) |
| B2 BM25 k=10 + rules | 0.764 (0.713–0.811) | 0.486 (0.441–0.532) |
| B3 reader, all chunks | 0.971 (0.951–0.987) | 0.851 (0.818–0.884) |
| **Full: BM25 top-k + reader (frozen main system)** | 0.971 (0.951–0.987) | 0.820 (0.784–0.858) |
| Full + uncertain band | 0.965 (0.947–0.981) | 0.811 (0.775–0.851) |

| Category (Full system, test) | Presence P | R | F1 | Span F1 |
|---|---|---|---|---|
| Governing Law | 1.000 | 0.988 | 0.994 | 0.931 |
| Expiration Date | 0.951 | 0.987 | 0.969 | 0.846 |
| Anti-Assignment | 0.958 | 0.944 | 0.951 | 0.682 |

- Full vs rules (B1): presence +0.181, span +0.366; both intervals exclude zero (`reports/test_results.json`).
- On test, reading every chunk (B3) has slightly better span F1 than the frozen BM25 + reader system (difference -0.031, 95% CI [-0.0545, -0.007]); presence is identical. BM25 filtering therefore gave no benefit. The frozen system was not switched after seeing this.
- Sensitivity to the near-duplicate test contract (Ideanomics, decision D1): without it the Full system gives presence 0.971 and span 0.820 (101 contracts).

## 3. Validation results (used for all tuning; optimistic in-sample)
| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |
|---|---|---|
| B1 rules | 0.792 (0.738–0.836) | 0.391 (0.340–0.448) |
| B2 BM25 k=10 + rules | 0.765 (0.708–0.812) | 0.422 (0.376–0.478) |
| B3 reader, all chunks | 0.982 (0.966–0.994) | 0.860 (0.822–0.896) |
| **Full: BM25 top-k + reader (frozen main system)** | 0.982 (0.966–0.994) | 0.865 (0.825–0.901) |
| Full + uncertain band | 0.969 (0.949–0.987) | 0.866 (0.825–0.902) |

5-fold cross-validated estimate of the tuned Full pipeline on validation: presence 0.962, span 0.829.

## 4. Weak points (from Gate 6, validation)
- Presence is almost solved on these categories; span quality is the weak part: Anti-Assignment misses additional spans in contracts with several assignment clauses (97 gold spans, 72 predicted), Expiration Date often picks a different term sentence than the annotator or misses a definition located elsewhere.
- Token-F1 matching does not detect a reversed party ("Franchisor may assign" vs "Franchisee may not assign").
- Details and the proposed (not applied) fix: `reports/gate6_error_analysis.md`.

## 5. Limits to state in the report
- Three categories only; single seed; thresholds tuned on 81 validation contracts.
- Small error counts (7 false positives, 0 false negatives on validation): no percentages of error types.
- Span metric (token F1 ≥ 0.5, one-to-one) is a project choice, not an official CUAD metric.
- English only; no PDF or scanned input; the confidence calibration is display-only and fitted in-sample on validation.
- Test errors were not analysed.

## 6. Trace (number → file → script)
| Item | File | Script |
|---|---|---|
| Data audit, split | `reports/data_audit.md`, `configs/splits/split_v1.json` | `scripts/audit_cuad.py` |
| Chunking | `reports/chunking_report.md`, `configs/chunking.json` | `scripts/build_chunks.py` |
| Baselines B1/B2 | `reports/baselines_results.json` | `scripts/run_baselines.py` |
| Memory smoke test | `reports/smoke_test_*.json` | `scripts/smoke_test_reader.py` |
| Training (seed 42) | `checkpoints/base_seed42_e3/train_run.json` | `scripts/train_reader.py --out checkpoints/base_seed42_e3 --epochs 3` |
| Validation tuning, B3, comparison | `reports/gate5_results.json`, `reports/gate5_validation_report.md` | `scripts/infer_reader.py`, `scripts/tune_eval.py`, `scripts/write_gate5_report.py` |
| Frozen configuration | `configs/final_config.json` | `scripts/write_gate5_report.py` |
| Test (once) | `reports/test_results.json` | `scripts/run_final_test.py` |
| Error analysis | `reports/gate6_error_analysis.md` | `scripts/error_analysis.py` |
| App | `INSTRUCTIONS.md` | `scripts/run_app.py` |

## 7. Reproduce from a clean folder (about 1.5 hours on the RTX 2050, plus downloads)
1. `python3 -m venv .venv`, install torch, transformers, huggingface_hub, sentencepiece, protobuf, pytest (versions in `progress/1_progress_gates_0_to_4.md` section 1).
2. `.venv/bin/python -I scripts/download_cuad.py` (hash-checked), then `scripts/audit_cuad.py`, `scripts/build_chunks.py`, `scripts/run_baselines.py`.
3. `.venv/bin/python -I scripts/train_reader.py --out checkpoints/base_seed42_e3 --epochs 3` (about 17 minutes).
4. `scripts/infer_reader.py --ckpt checkpoints/base_seed42_e3/epoch3.pt --split val --out data/processed/cands_val_e3_epoch3.jsonl`, then `scripts/tune_eval.py --cands run3ep_epoch3=data/processed/cands_val_e3_epoch3.jsonl`, `scripts/write_gate5_report.py`. (The published run also compared two 2-epoch checkpoints; a rerun with only the 3-epoch file reaches the same choice but the config hash will differ because the checkpoint file differs.) GPU kernels are not guaranteed bit-identical across machines, so expect small differences.
5. `scripts/fit_calibration.py`, then `scripts/run_app.py`.

## 8. Licences and attribution
- DeBERTa-v3-base @ `8ccc9b6f…` and DeBERTa-v3-small @ `a36c7390…`: MIT (checked on the Hub metadata on 2026-12-03). 
- CUAD: CC BY 4.0 (Hendrycks, Burns, Chen, Ball; arXiv:2103.06268). 
- AI assistance: Claude Code wrote most of the code under the student's direction; the student must read and be able to explain every component before submission.

## 9. Hardening (Gate 8) — v2, validation-only evidence
Details: `progress/3_progress_gate8_hardening.md`, `reports/gate8_results.json`, `reports/gate8_seed_comparison.json`.
- Seed stability (validation, 3 models trained with seeds 42/43/44): presence macro F1 0.9815 / 0.9812 / 0.9767, span 0.8595 / 0.8532 / 0.8425. The result does not depend on seed luck; the earlier "single seed" limit is lifted.
- v2 = logit-averaging ensemble of the three seeds, thresholds retuned on validation (`configs/final_config_v2.json`). Validation, in-sample: presence 0.9815, span 0.8644; 5-fold CV: 0.968 / 0.840 (single model v1: 0.962 / 0.829). The difference is small and within the noise of 81 contracts.
- A relative span-selection rule was tried and rejected (+0.005, noise).
- **v2 test run (authorised deviation, `reports/test_results_v2.json`):** presence macro F1 0.974 (95% CI 0.957–0.990), span 0.834 (0.805–0.868); with the uncertain band 0.975 / 0.833. v1 (official, run once): 0.971 / 0.820. v2 is at least as good but not significantly better; reading all chunks (B3, ensemble) still has slightly better span F1 (0.851) than BM25 + reader. Both runs are reported; the test set is spent and must not be used again for any decision.
- App: v2 by default, offline after the first download, batch mode (`scripts/analyze_folder.py`), 75 tests.

## 10. Specification conformance and extra metrics
`reports/spec_conformance.md` (line-by-line check against the proposal and the specification) and `reports/spec_metrics_val.json`, `reports/spec_metrics_test.json` (Recall@k, valid-record / substring / duplicate / abstention rates, risk-coverage, AURC). Valid-record rate 1.000, substring rate 1.000, duplicate-span rate 0.000 on validation and test.


## 10. Extensions (branch `extensions`, tags `ext-categories-v1`, `ext-pdf-v1`)
**Eight categories (v3, `configs/final_config_v3.json`).** Cap On Liability, Termination For Convenience, Renewal Term, Audit Rights, License Grant were added (at least 123 train and 26 test positive contracts each). One joint DeBERTa-v3-base reader, 3-seed ensemble, same recipe, 2,655 MiB peak on the 4 GB GPU.
- Validation (81 contracts, tuned here): presence macro F1 0.970, span 0.804 over 8 categories; the old three do not get worse than v2.
- Test, five new categories only, read once: presence macro F1 0.866 [0.826, 0.905], span 0.673 [0.627, 0.718]; rules 0.742 / 0.431; reader on all chunks 0.877 / 0.682. Validation for the same five was 0.961 / 0.762: thresholds fitted on 26-50 positives per category do not transfer fully; recall on test stays 0.84-0.98, precision falls (`reports/gate_v3_validation_report.md`). The old three categories keep their v1/v2 test results; they were not re-run.
- Expiration Date and Renewal Term share a sentence in 23% of train cases and are kept as independent questions.

**PDF input.** `pdftotext -layout` text matches the labelled JSON text almost word for word (median 100%, 461 of 506 PDFs at 99% or more; 96-97% of gold spans map reliably; `reports/pdf_alignment.md`). On 80 validation PDFs the frozen v3 system gets presence 0.960 / span 0.799 (JSON text: 0.970 / 0.804; `reports/pdf_end_to_end_val.json`). The app accepts text-layer PDFs with page numbers; scanned PDFs are refused (no OCR).

**Vigilance points (optional, partly done).** Template baseline: 100% valid JSON and exact citations. Qwen2.5-1.5B zero-shot: 85% valid JSON, 56% of points with an exact quote; one-shot: 37% valid. LoRA fine-tuning and the blind human evaluation have not been run (they need human cards and annotators). See `reports/vigilance_design_note.md`.

Not built: Docker image (no daemon on this machine).

**Update: full 8-category test table.** With the student's approval the original three categories were also run once under the frozen v3 config (labelled second test read, `reports/test_results_v3_original_categories.json`). Result: presence 0.974, span 0.853 for the three (v2: 0.974 / 0.834); over all eight categories presence macro F1 0.907 and span 0.740 (`reports/test_table_v3_all_categories.md`).
