"""Metrics required by the specification (section 7.6) that the tuning scripts did not report:
Recall@k of BM25 retrieval, output integrity (valid-JSON rate on real records, substring rate,
duplicate-span rate, abstention rate) and the risk-coverage curve / AURC.
Computed from STORED candidates of the frozen v2 system; nothing is tuned or re-run on the model.
  validation: data/processed/cands_val_ens3.jsonl     test (report only): data/processed/cands_test_v2.jsonl
Usage: python -I scripts/spec_metrics.py val|test
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import tune_eval as T
from contractlens.export.records import CLAUSE_IDS, validate_record
from contractlens.io.loaders import load_questions, load_split
from contractlens.qa.decode import best_margin, decide, select_spans
from contractlens.retrieve.bm25 import BM25, tokenize

split = sys.argv[1]
assert split in ("val", "test")
CFG_PATH = sys.argv[2] if len(sys.argv) > 2 else "configs/final_config_v2.json"
cfg = json.loads((ROOT / CFG_PATH).read_text())
V0 = cfg["categories"]
T.CATS[:] = V0
ONLY = sys.argv[5].split(",") if len(sys.argv) > 5 else None   # restrict to some categories (test run of the new ones only)
if ONLY:
    V0[:] = [c for c in V0 if c in ONLY]
    T.CATS[:] = V0
OUT_NAME = sys.argv[4] if len(sys.argv) > 4 else f"reports/spec_metrics_{split}.json"
cal = json.loads((ROOT / cfg["calibration_file"]).read_text())["per_category"]
ks, D, band = cfg["retrieval"]["k_per_category"], cfg["decoding"], cfg["uncertain_band"]["half_width_logits"]
cands_path = sys.argv[3] if len(sys.argv) > 3 else ("data/processed/cands_val_ens3.jsonl" if split == "val" else "data/processed/cands_test_v2.jsonl")

ctx = T.Ctx.__new__(T.Ctx)
ctx.titles, ctx.contexts, ctx.chunks, g = load_split(split, allow_test=(split == "test"))
ctx.gold = {k: [{"text": s["text"], "start_char": s["start"], "end_char": s["end"]} for s in v] for k, v in g.items()}
ctx.questions = load_questions()
tr_t, tr_c, tr_ch, _ = load_split("train")
bm = BM25([tokenize(tr_c[t][c["char_start"]:c["char_end"]]) for t in tr_t for c in tr_ch[t]])
ctx.rank = {}
for t in ctx.titles:
    toks = [tokenize(ctx.contexts[t][c["char_start"]:c["char_end"]]) for c in ctx.chunks[t]]
    for cat in V0:
        ctx.rank[(t, cat)] = bm.rank(tokenize(ctx.questions[cat]), toks, len(toks))
cands = T.load_cands(cands_path)
K_GRID = [1, 3, 5, 10, 20, 40, 80, 160]
cache = T.fill_cache(ctx, cands, sorted(set(K_GRID) | set(ks.values())))

out = {"split": split, "system": f"frozen ({CFG_PATH})", "n_contracts": len(ctx.titles)}

# ---- Recall@k of BM25: at least one of the top-k chunks fully contains / overlaps a gold span
rec_k = {}
for cat in V0:
    pos = [t for t in ctx.titles if ctx.gold.get((t, cat))]
    row = {}
    for k in K_GRID:
        full = anyo = 0
        for t in pos:
            cs = ctx.chunks[t]
            top = ctx.rank[(t, cat)][:k]
            g_ = ctx.gold[(t, cat)]
            full += any(any(cs[i]["char_start"] <= s["start_char"] and s["end_char"] <= cs[i]["char_end"] for i in top) for s in g_)
            anyo += any(any(cs[i]["char_start"] < s["end_char"] and cs[i]["char_end"] > s["start_char"] for i in top) for s in g_)
        row[str(k)] = {"recall_full": round(full / len(pos), 4), "recall_overlap": round(anyo / len(pos), 4)}
    rec_k[cat] = {"positive_contracts": len(pos), **row}
out["bm25_recall_at_k"] = rec_k
out["bm25_recall_at_frozen_k"] = {c: rec_k[c][str(ks[c])]["recall_full"] if str(ks[c]) in rec_k[c] else None for c in V0}

# ---- Output integrity on real records
def confidence(cat, m, status):
    a = cal[cat]["slope_a"]
    z = max(-30.0, min(30.0, a * ((-30 if m is None else m) - D["tau_present_per_category"][cat])))
    p = min(0.98, max(0.02, 1 / (1 + math.exp(-z))))
    return p if status == "present" else (1 - p if status == "absent" else max(p, 1 - p))

valid = total = sub_ok = sub_tot = dup = spans_n = abstain = findings_n = 0
rows = []   # for risk-coverage: (category, confidence_distance, error)
errs = []
for t in ctx.titles:
    findings = []
    for cat in V0:
        cs = cache[(t, cat, ks[cat])]
        m = best_margin(cs)
        status = decide(m, D["tau_present_per_category"][cat], band)
        kept = select_spans(cs, D["tau_span_per_category"][cat], D["spans_per_chunk_per_category"][cat]) if m is not None else []
        ev = [{"text": ctx.contexts[t][a:b], "start_char": a, "end_char": b} for _, a, b in kept] if status != "absent" else []
        findings.append({"clause_type": CLAUSE_IDS[cat], "clause_label": cat, "status": status, "evidence_spans": ev,
                         "confidence": round(confidence(cat, m, status), 3), "review_required": status == "uncertain"})
        findings_n += 1
        abstain += status == "uncertain"
        seen = set()
        for s in ev:
            sub_tot += 1
            sub_ok += ctx.contexts[t][s["start_char"]:s["end_char"]] == s["text"]
            dup += (s["start_char"], s["end_char"]) in seen
            seen.add((s["start_char"], s["end_char"]))
            spans_n += 1
        # hard decision for the risk-coverage curve
        hard = m is not None and m >= D["tau_present_per_category"][cat]
        rows.append((cat, abs((m if m is not None else -30) - D["tau_present_per_category"][cat]), int(hard != bool(ctx.gold.get((t, cat))))))
    total += 1
    try:
        validate_record({"contract_title": t, "findings": findings}, ctx.contexts[t])
        valid += 1
        json.loads(json.dumps({"contract_title": t, "findings": findings}))
    except ValueError as e:
        errs.append(str(e)[:120])
out["output_integrity"] = {"records": total, "valid_record_rate": round(valid / total, 4), "validation_errors": errs[:5],
                           "evidence_substring_rate": round(sub_ok / sub_tot, 4) if sub_tot else None,
                           "duplicate_span_rate": round(dup / spans_n, 4) if spans_n else 0.0,
                           "abstention_rate": round(abstain / findings_n, 4), "findings": findings_n}

# ---- Risk-coverage (confidence = distance of the best margin from the presence threshold)
def curve(rs):
    rs = sorted(rs, key=lambda r: -r[1])
    n = len(rs)
    errs_cum = 0
    pts = []
    risk_at = {}
    for i, r in enumerate(rs, 1):
        errs_cum += r[2]
        pts.append(errs_cum / i)
    for cov in (1.0, 0.9, 0.8, 0.7, 0.5):
        j = max(1, int(round(cov * n)))
        risk_at[str(cov)] = round(pts[j - 1], 4)
    return {"n": n, "overall_error_rate": round(sum(r[2] for r in rs) / n, 4),
            "risk_at_coverage": risk_at, "AURC": round(sum(pts) / n, 4)}
out["risk_coverage"] = {"pooled": curve(rows), **{c: curve([r for r in rows if r[0] == c]) for c in V0},
                        "note": "error = hard presence decision (best margin >= tau) differs from gold; confidence = |margin - tau|; "
                                "a flat AURC equal to the overall error would mean confidence carries no information"}
(ROOT / OUT_NAME).write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("output_integrity", "bm25_recall_at_frozen_k", "risk_coverage")}, indent=1)[:2600])
