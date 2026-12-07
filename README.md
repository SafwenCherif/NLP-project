# ContractLens — evidence-grounded clause finding for contract review

![ContractLens review app](app.jpg)

**Decision-support prototype, not legal advice.** ContractLens reads the text of an English commercial contract and, for eight clause types (Governing Law, Expiration Date, Anti-Assignment, Cap On Liability, Termination For Convenience, Renewal Term, Audit Rights, License Grant), reports **present / absent / uncertain** with **exact evidence spans** (character offsets into the contract), a confidence value and a review flag. A human reviewer accepts, corrects or rejects each finding and exports JSON or CSV. It never accepts or rejects a contract. Everything runs locally; contract text is kept in memory only.

Module: NLP, 2026–2027. Data: CUAD v1 (Hendrycks, Burns, Chen, Ball; arXiv:2103.06268; CC BY 4.0). AI assistance (Claude Code) was used while writing the code; it is disclosed in the project report as the course requires.

## What it does (pipeline)
contract text → chunks of 256 wordpieces with exact offsets → BM25 retrieval of the top-k chunks per clause → extractive QA reader (DeBERTa-v3-base, word embeddings frozen, 3-seed ensemble) → span merge → present/absent/uncertain decision with validation-tuned thresholds → record validated against `schemas/review_record.schema.json` and a substring check (`text == contract[start_char:end_char]`).

Output record (spec section 3.2):
```json
{"contract_title": "...", "findings": [{"clause_type": "governing_law", "clause_label": "Governing Law",
  "status": "present", "evidence_spans": [{"text": "...", "start_char": 123, "end_char": 167}],
  "confidence": 0.98, "review_required": false}]}
```

## Results (CUAD, contract-level split: train 326 / validation 81 / test 102 contracts)
Test, macro over the three clause types (95% bootstrap CI over contracts); details in `reports/FINAL_SUMMARY.md`:

| System | Presence F1 | Span F1 |
|---|---|---|
| Rules | 0.791 | 0.455 |
| **v1: BM25 + single reader (official, run once)** | **0.971** | **0.820** |
| v2: BM25 + 3-seed ensemble (authorised second run) | 0.974 | 0.834 |

**v3 (8 categories, default config `configs/final_config_v3.json`)**, test split read once for the five new categories only (details: `reports/gate_v3_validation_report.md`):

| System (five new categories, test) | Presence F1 | Span F1 |
|---|---|---|
| Rules | 0.742 | 0.431 |
| Reader on all chunks | 0.877 | 0.682 |
| **BM25 + 3-seed joint reader** | **0.866** | **0.673** |

**All eight categories on test (v3, `reports/test_table_v3_all_categories.md`): presence macro F1 0.907, span macro F1 0.740** (rules 0.760 / 0.440). The original three under the v3 model score 0.974 / 0.853 (v2: 0.974 / 0.834), so the joint model did not hurt them; this was a second, authorised test read for those three.

Validation scores for the same five categories are higher (0.961 / 0.762): thresholds tuned on 81 contracts transfer imperfectly, with lower precision on test (see the report). The three original categories keep the v1/v2 test results above; v3 does not make them worse on validation.

Limits: English only, scanned PDFs refused (no OCR); Expiration Date and multi-clause Anti-Assignment are the weak spots (`reports/gate6_error_analysis.md`).

## Optional extension: vigilance points
For Cap On Liability and Termination For Convenience, `scripts/vigilance_generate.py` writes short reviewer hints that must each quote the clause exactly (points without an exact quote are rejected automatically). Three approaches are compared on 40 test clauses (`reports/vigilance_auto_metrics.json`, design in `reports/vigilance_design_note.md`): templates (100% valid JSON and quotes), Qwen2.5-1.5B zero-shot (85% valid, 56% quoted) and a QLoRA adapter trained on template cards (99% valid, 85% quoted). Quality was scored once by an AI judge on 90 blind items (fidelity / relevance / actionability: template 3.9 / 3.2 / 2.8, zero-shot 3.3 / 2.1 / 1.8, adapter 3.9 / 2.8 / 2.3); this is a stand-in with a single scorer, not the two-human evaluation the proposal asks for (`reports/vigilance_ai_judge_report.md`). Needs `peft`, `accelerate`, `bitsandbytes` (see `requirements.txt`).

**In the app:** select a Cap On Liability or Termination For Convenience finding that has evidence, then press "Template hints" (instant) or "AI adapter hints" (the QLoRA adapter, runs on the GPU in 4-bit, about 5-10 s; the clause readers are parked on the CPU for the moment and come back afterwards; on a machine without a GPU it falls back to the CPU, 15-60 s). Every hint shows its exact quote; invalid hints are rejected automatically and counted. Fetch the adapter with `scripts/fetch_checkpoints.py --config vigilance`.

## Install
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
GPU: tested on an NVIDIA RTX 2050 (4 GB). Training needs about 2.6 GB, the v2 ensemble app about 3.1 GB. A Dockerfile exists but was **not built or tested** (no Docker daemon on the development machine).

## Get the data and models (hash-checked; needs internet once)
```bash
.venv/bin/python -I scripts/download_cuad.py          # CUAD files, SHA-256 verified against the pins
.venv/bin/python -I scripts/audit_cuad.py              # data audit, canonical tables, split (reports/data_audit.md)
.venv/bin/python -I scripts/build_chunks.py            # chunks with offsets
```
Model revisions are pinned in `configs/model.json` (DeBERTa-v3-base `8ccc9b6f…`, MIT licence). Checkpoints are not in the repository (about 700 MB each). They are kept in a private Hugging Face repository: after `hf auth login`, run `.venv/bin/python -I scripts/fetch_checkpoints.py` (pinned commit, SHA-256 verified; `--check` verifies offline), then `.venv/bin/python -I scripts/smoke_check.py`. Or train them with `scripts/train_reader.py` (below). PDF upload needs the poppler tools (`pdftotext`, `pdfinfo`; apt package `poppler-utils`).

## Run the review app
```bash
.venv/bin/python -I scripts/run_app.py       # then open http://127.0.0.1:8765  (add --cpu if the GPU is busy)
```
Paste a contract or choose a `.txt` file, or a text-layer `.pdf` (text is extracted locally with poppler; scanned PDFs are refused; evidence shows page numbers), press Analyze, click a finding to see its evidence highlighted, change the status or add/remove evidence by selecting text, then export JSON or CSV. The app refuses to start if the config or a checkpoint no longer matches its SHA-256. Use `--config configs/final_config.json` for the single-model system behind the official test result.

Batch mode without the browser:
```bash
.venv/bin/python -I scripts/analyze_folder.py --input my_contracts/ --out results/
```

## Reproduce the experiments
```bash
.venv/bin/python -I scripts/run_baselines.py --cats v3                                        # rules + BM25 baselines (validation; v0 = three categories)
.venv/bin/python -I scripts/train_reader.py --out checkpoints/base_seed42_e3 --epochs 3 --seed 42    # ~17 min each; seeds 43, 44 for v2; add `--cats v3` for the 8-category reader (`scripts/chain_v3.sh`)
.venv/bin/python -I scripts/infer_reader.py --ckpt checkpoints/base_seed42_e3/epoch3.pt --split val --out data/processed/cands_val_e3_epoch3.jsonl
.venv/bin/python -I scripts/tune_eval.py --cands run3ep_epoch3=data/processed/cands_val_e3_epoch3.jsonl   # tuning on validation only
.venv/bin/python -I scripts/write_gate5_report.py                                          # reports + configs/final_config.json
```
The test split is read only by `scripts/run_final_test.py` (it refuses a second run without a deviation note). Every reported number traces to a script, a config and the fixed split in `configs/splits/split_v1.json`; see the trace table in `reports/FINAL_SUMMARY.md`. GPU kernels are not bit-identical across machines: expect small differences.

## Tests
```bash
.venv/bin/python -m pytest -q tests/       # 78 tests: offsets, chunking, features, baselines, export/schema, app pipeline
```

## Repository map
`src/contractlens/` (io, preprocess, retrieve, qa, evaluate, export, app) · `scripts/` (entry points) · `configs/` (pins, split, frozen configs) · `schemas/` · `reports/` (results)

## Ethics and privacy
No external API receives contract text. The app binds to 127.0.0.1, works offline after the first download, stores no contract, and logs no contract text. Public contract text can still be sensitive: do not publish raw CUAD files or checkpoints (`.gitignore` excludes them). CUAD is CC BY 4.0: cite the paper above.
