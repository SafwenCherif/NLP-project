# ContractLens — evidence-grounded clause finding for contract review

**Decision-support prototype, not legal advice.** ContractLens reads the text of an English commercial contract and, for three clause types (Governing Law, Expiration Date, Anti-Assignment), reports **present / absent / uncertain** with **exact evidence spans** (character offsets into the contract), a confidence value and a review flag. A human reviewer accepts, corrects or rejects each finding and exports JSON or CSV. It never accepts or rejects a contract. Everything runs locally; contract text is kept in memory only.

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

Limits: three clause types, English only, no PDF/OCR; Expiration Date and multi-clause Anti-Assignment are the weak spots (`reports/gate6_error_analysis.md`).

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
Model revisions are pinned in `configs/model.json` (DeBERTa-v3-base `8ccc9b6f…`, MIT licence). Checkpoints are not in the repository (about 3.5 GB): train them with `scripts/train_reader.py` (below).

## Run the review app
```bash
.venv/bin/python -I scripts/run_app.py       # then open http://127.0.0.1:8765  (add --cpu if the GPU is busy)
```
Paste a contract or choose a `.txt` file, press Analyze, click a finding to see its evidence highlighted, change the status or add/remove evidence by selecting text, then export JSON or CSV. The app refuses to start if the config or a checkpoint no longer matches its SHA-256. Use `--config configs/final_config.json` for the single-model system behind the official test result.

Batch mode without the browser:
```bash
.venv/bin/python -I scripts/analyze_folder.py --input my_contracts/ --out results/
```

## Reproduce the experiments
```bash
.venv/bin/python -I scripts/run_baselines.py                                               # rules + BM25 baselines (validation)
.venv/bin/python -I scripts/train_reader.py --out checkpoints/base_seed42_e3 --epochs 3 --seed 42    # ~17 min each; seeds 43, 44 for v2
.venv/bin/python -I scripts/infer_reader.py --ckpt checkpoints/base_seed42_e3/epoch3.pt --split val --out data/processed/cands_val_e3_epoch3.jsonl
.venv/bin/python -I scripts/tune_eval.py --cands run3ep_epoch3=data/processed/cands_val_e3_epoch3.jsonl   # tuning on validation only
.venv/bin/python -I scripts/write_gate5_report.py                                          # reports + configs/final_config.json
```
The test split is read only by `scripts/run_final_test.py` (it refuses a second run without a deviation note). Every reported number traces to a script, a config and the fixed split in `configs/splits/split_v1.json`; see the trace table in `reports/FINAL_SUMMARY.md`. GPU kernels are not bit-identical across machines: expect small differences.

## Tests
```bash
.venv/bin/python -m pytest -q tests/       # 76 tests: offsets, chunking, features, baselines, export/schema, app pipeline
```

## Repository map
`src/contractlens/` (io, preprocess, retrieve, qa, evaluate, export, app) · `scripts/` (entry points) · `configs/` (pins, split, frozen configs) · `schemas/` · `reports/` (results)

## Ethics and privacy
No external API receives contract text. The app binds to 127.0.0.1, works offline after the first download, stores no contract, and logs no contract text. Public contract text can still be sensitive: do not publish raw CUAD files or checkpoints (`.gitignore` excludes them). CUAD is CC BY 4.0: cite the paper above.
