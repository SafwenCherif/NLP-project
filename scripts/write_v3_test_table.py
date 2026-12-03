"""Combine the two v3 test result files (original three categories, five new categories) into one 8-category table
(reports/test_table_v3_all_categories.md). Reads result files only; nothing is recomputed."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = json.loads((ROOT / "reports/test_results_v3_original_categories.json").read_text())["all_test_contracts"]
B = json.loads((ROOT / "reports/test_results_v3_new_categories.json").read_text())["all_test_contracts"]
V2 = json.loads((ROOT / "reports/test_results_v2.json").read_text())["all_test_contracts"]["systems"]["Full_bm25_topk_reader"]
rows = []
for res in (A, B):
    for c, v in res["systems"]["Full_bm25_topk_reader"]["per_category"].items():
        rows.append((c, v["presence"]["precision"], v["presence"]["recall"], v["presence"]["f1"], v["spans"]["f1"], v["integrity"]["substring_ok_rate"]))
pf = sum(r[3] for r in rows) / len(rows)
sf = sum(r[4] for r in rows) / len(rows)
b1 = [v for res in (A, B) for v in res["systems"]["B1_rules"]["per_category"].values()]
L = ["# v3 test results, all eight categories (102 test contracts)", "",
     "Frozen config `configs/final_config_v3.json`. Two test reads, both labelled: the five new categories (first and only run for them, `reports/test_results_v3_new_categories.json`) and the three original categories "
     "(second test read for them, authorised by the student, `reports/test_results_v3_original_categories.json`). No setting was changed between the runs.", "",
     "| Category | Presence P | Presence R | Presence F1 | Span F1 | Substring OK |", "|---|---:|---:|---:|---:|---:|"]
for r in rows:
    L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
L += ["", f"**Macro over the 8 categories (Full system): presence F1 {pf:.3f}, span F1 {sf:.3f}.**",
      f"Macro of the rule baseline B1 over the same 8: presence {sum(x['presence']['f1'] for x in b1) / 8:.3f}, span {sum(x['spans']['f1'] for x in b1) / 8:.3f}.", "",
      "| Group | Presence macro F1 [95% CI] | Span macro F1 [95% CI] |", "|---|---|---|",
      f"| Original three, v3 model | {A['systems']['Full_bm25_topk_reader']['macro_presence_f1']} {A['systems']['Full_bm25_topk_reader']['presence_f1_ci95']} | {A['systems']['Full_bm25_topk_reader']['macro_span_f1']} {A['systems']['Full_bm25_topk_reader']['span_f1_ci95']} |",
      f"| Original three, v2 model (earlier run) | {V2['macro_presence_f1']} {V2['presence_f1_ci95']} | {V2['macro_span_f1']} {V2['span_f1_ci95']} |",
      f"| New five, v3 model | {B['systems']['Full_bm25_topk_reader']['macro_presence_f1']} {B['systems']['Full_bm25_topk_reader']['presence_f1_ci95']} | {B['systems']['Full_bm25_topk_reader']['macro_span_f1']} {B['systems']['Full_bm25_topk_reader']['span_f1_ci95']} |", "",
      "Reading: the joint model did not hurt the original three categories on test (presence the same, span slightly higher than v2, inside the intervals). The new five categories remain clearly weaker than the original three (see `reports/gate_v3_validation_report.md` for the discussion of the validation-to-test gap)."]
(ROOT / "reports/test_table_v3_all_categories.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
