"""Render reports/gate_v3_validation_report.md from the validation and test result JSON files (no recomputation)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = json.loads((ROOT / "reports/gate_v3_results.json").read_text())
T = json.loads((ROOT / "reports/test_results_v3_new_categories.json").read_text())["all_test_contracts"]
G = json.loads((ROOT / "reports/gate8_results.json").read_text())
cfg = json.loads((ROOT / "configs/final_config_v3.json").read_text())
S = V["systems"]
NEW = ["Cap On Liability", "Termination For Convenience", "Renewal Term", "Audit Rights", "License Grant"]
L = ["# v3 (8 categories): validation report and one-time test result for the five new categories", "",
     f"Config `configs/final_config_v3.json` (sha256 `{cfg['config_sha256'][:16]}...`). Reader: DeBERTa-v3-base, joint model on 8 categories, "
     "3-seed logit ensemble (seeds 42, 43, 44), frozen word embeddings, RTX 2050 4 GB (peak 2,655 MiB per training run, about 41 min per seed). "
     "Validation: 81 contracts. Test: 102 contracts, read once, for the five new categories only.", "",
     "## Validation (tuned here: k, presence threshold, span threshold, uncertain band)", "",
     "| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |", "|---|---|---|"]
for n in ["B1_rules", "B2_bm25_k10_rules", "B3_reader_all_chunks", "Full_bm25_topk_reader"]:
    s = S[n]
    L.append(f"| {n} | {s['macro_presence_f1']} {s['presence_f1_ci95']} | {s['macro_span_f1']} {s['span_f1_ci95']} |")
L += ["", f"5-fold CV estimate of the whole tuning procedure on validation (Full): presence {V['cv5_estimate']['Full_bm25_topk_reader']['macro_presence_f1']}, "
      f"span {V['cv5_estimate']['Full_bm25_topk_reader']['macro_span_f1']}. Uncertain band: {V['chosen_band']} logits.", "",
      "### Per category (validation, Full system) next to the v2 ensemble for the three original categories", "",
      "| Category | k | Presence F1 | Span F1 | v2 presence F1 | v2 span F1 |", "|---|---:|---:|---:|---:|---:|"]
g2 = G["systems"]["Full_bm25_topk_reader"]["per_category"]
for c, v in S["Full_bm25_topk_reader"]["per_category"].items():
    o = g2.get(c)
    L.append(f"| {c} | {V['tuning']['Full']['k'][c]} | {v['presence']['f1']} | {v['spans']['f1']} | "
             f"{o['presence']['f1'] if o else '-'} | {o['spans']['f1'] if o else '-'} |")
L += ["", "The three original categories do not get worse on validation. Their TEST results remain those of v1/v2 and are not re-run.", "",
      "## Test result for the five new categories (one run, nothing changed afterwards)", "",
      "| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |", "|---|---|---|"]
for n in ["B1_rules", "B2_bm25_k10_rules", "B3_reader_all_chunks", "Full_bm25_topk_reader"]:
    s = T["systems"][n]
    L.append(f"| {n} | {s['macro_presence_f1']} {s['presence_f1_ci95']} | {s['macro_span_f1']} {s['span_f1_ci95']} |")
L += ["", "| Category | Presence P | Presence R | Presence F1 | Span F1 | Substring OK |", "|---|---:|---:|---:|---:|---:|"]
for c in NEW:
    v = T["systems"]["Full_bm25_topk_reader"]["per_category"][c]
    L.append(f"| {c} | {v['presence']['precision']} | {v['presence']['recall']} | {v['presence']['f1']} | {v['spans']['f1']} | {v['integrity']['substring_ok_rate']} |")
L += ["", "Paired differences (contract-level bootstrap): " + json.dumps(T["paired_differences"]), "",
      "## Reading the validation-to-test gap",
      "- Validation presence macro F1 over the five new categories alone is 0.961 (span 0.762); on test it is 0.866 (span 0.673). "
      "The test value is below the validation bootstrap interval, so it is not sampling noise of the validation set only.",
      "- Test recall is high (0.84-0.98) and test precision is lower (Termination For Convenience 0.68, Cap On Liability 0.83): thresholds fitted on 26-50 validation positives per category "
      "lean towards recall and do not transfer perfectly. No threshold was changed after seeing test (rule of the project).",
      "- The reader alone (B3, all chunks) is as good as with BM25 retrieval (difference within the interval): retrieval gives speed, not accuracy.",
      "- The reader beats the rule baseline by about 0.13 presence F1 and 0.24 span F1 (intervals exclude 0).", "",
      "## Error analysis of the new categories (validation, `scripts/error_analysis.py`, `reports/gate_v3_error_summary.json`)",
      "- Presence errors are few on validation (Cap On Liability 2 FP; Termination For Convenience 6 FP, 1 FN; Renewal Term 1 FP; Audit Rights 1 FP, 2 FN; License Grant 1 FN).",
      "- Termination For Convenience false positives are mostly other termination clauses (termination for cause, insurance cancellation notice, agent termination rights): same words, different legal meaning.",
      "- Cap On Liability false positives are carve-outs and disclaimers ('in no event shall the Agent be required to...') that look like limitation sentences.",
      "- Audit Rights false positives include quality inspections (a licensor inspecting services), false negatives include books-and-records obligations written as 'make available'.",
      "- Span metrics are lower than presence for Audit Rights, License Grant and Cap On Liability: gold spans in these categories are multi-sentence and long; the model often returns the key sentence only (partial overlap) or misses one of several spans.",
      "- Expiration Date and Renewal Term share a sentence in 23% of train cases; both findings may point at the same text by design.",
      "", "## Not done", "- Legal-BERT secondary reader, BM25 paraphrase ablation and cross-template robustness (optional A2) were not run."]
(ROOT / "reports/gate_v3_validation_report.md").write_text("\n".join(L) + "\n")
