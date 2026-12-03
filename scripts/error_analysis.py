"""Gate 6: error analysis of the FROZEN system (configs/final_config.json) on VALIDATION.
Nothing is tuned here. Writes data/processed/errors_val.jsonl (all errors, with raw text) and
reports/gate6_error_summary.json (counts). Observations are measured; hypotheses are written by hand
in reports/gate6_error_analysis.md.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import tune_eval as T  # noqa: E402
from contractlens.evaluate.metrics import match_spans, token_f1  # noqa: E402
from contractlens.io.loaders import V0  # noqa: E402
from contractlens.qa.decode import best_margin, decide  # noqa: E402

cfg = json.loads((ROOT / (sys.argv[1] if len(sys.argv) > 1 else "configs/final_config.json")).read_text())
ks = cfg["retrieval"]["k_per_category"]
D = cfg["decoding"]
band = cfg["uncertain_band"]["half_width_logits"]
params = {c: {"tau": D["tau_present_per_category"][c], "tau_span": D["tau_span_per_category"][c],
              "n_per_chunk": D["spans_per_chunk_per_category"][c]} for c in V0}
ctx = T.Ctx()
cands = T.load_cands((sys.argv[2] if len(sys.argv) > 2 else "data/processed/cands_val_e3_epoch3.jsonl"))
cache = T.fill_cache(ctx, cands, sorted(set(ks.values())))

errors, counts = [], Counter()
totals = Counter()
for cat in V0:
    p = params[cat]
    preds = T.predict(ctx, cands, cat, ks[cat], p["tau"], 0.0, p["tau_span"], p["n_per_chunk"], cache)
    for t in ctx.titles:
        status, spans = preds[t]
        gold = ctx.gold.get((t, cat), [])
        cs = cache[(t, cat, ks[cat])]
        m = best_margin(cs)
        m_band = decide(m, p["tau"], band)
        cn = ctx.chunks[t]
        retrieved = ctx.rank[(t, cat)][:ks[cat]]
        base = {"contract_title": t, "category": cat, "margin": None if m is None else round(m, 2),
                "band_status": m_band, "n_chunks": len(cn)}
        totals[cat] += 1
        if gold:
            totals[cat + "_pos"] += 1
        # presence errors
        if status == "present" and not gold:
            counts[(cat, "false_positive_presence")] += 1
            errors.append({**base, "type": "false_positive_presence",
                           "pred": [s["text"] for s in spans], "gold": []})
        if status != "present" and gold:
            counts[(cat, "false_negative_presence")] += 1
            errors.append({**base, "type": "false_negative_presence", "pred": [],
                           "gold": [g["text"] for g in gold]})
        if not gold or not spans:
            continue
        # missed retrieval: no gold span fully inside a retrieved chunk
        def in_ret(g):
            return any(cn[i]["char_start"] <= g["start_char"] and g["end_char"] <= cn[i]["char_end"] for i in retrieved)
        miss = [g for g in gold if not in_ret(g)]
        if miss:
            counts[(cat, "gold_span_outside_retrieved_chunks")] += len(miss)
        # span-level
        matches, f1s = match_spans([s["text"] for s in spans], [g["text"] for g in gold])
        mp = {i for i, _ in matches}
        mg = {j for _, j in matches}
        totals[cat + "_gold_spans"] += len(gold)
        totals[cat + "_pred_spans"] += len(spans)
        for i, s in enumerate(spans):
            if i in mp:
                continue
            best = max(((token_f1(s["text"], g["text"]), j) for j, g in enumerate(gold)), default=(0, None))
            ov = [g for g in gold if min(s["end_char"], g["end_char"]) > max(s["start_char"], g["start_char"])]
            if best[0] > 0:
                kind = "partial_span_overlap"
                g = gold[best[1]]
                rel = "pred_longer" if len(s["text"]) > len(g["text"]) else "pred_shorter"
            elif ov:
                kind, rel = "partial_span_overlap", "char_overlap_low_token_f1"
            else:
                kind, rel = "spurious_span_no_gold_overlap", ""
            counts[(cat, kind)] += 1
            if rel:
                counts[(cat, kind + ":" + rel)] += 1
            errors.append({**base, "type": kind, "relation": rel, "pred": [s["text"]],
                           "best_token_f1": round(best[0], 3),
                           "gold": [g["text"] for g in gold]})
        for j, g in enumerate(gold):
            if j in mg:
                continue
            lost = not in_ret(g)
            counts[(cat, "gold_span_unmatched")] += 1
            if lost:
                counts[(cat, "gold_span_unmatched:outside_retrieved_chunks")] += 1
            if len(g["text"]) > 1000:
                counts[(cat, "gold_span_unmatched:gold_over_1000_chars")] += 1
            errors.append({**base, "type": "gold_span_unmatched", "gold": [g["text"]],
                           "pred": [s["text"] for s in spans], "gold_chars": len(g["text"]),
                           "outside_retrieved_chunks": lost})
with (ROOT / (sys.argv[3] if len(sys.argv) > 3 else "data/processed/errors_val.jsonl")).open("w") as f:
    for e in errors:
        f.write(json.dumps(e) + "\n")
# length statistics of matched vs gold
summ = {"errors_total": len(errors), "totals": dict(totals),
        "counts": {f"{c} | {k}": v for (c, k), v in sorted(counts.items())}}
(ROOT / (sys.argv[4] if len(sys.argv) > 4 else "reports/gate6_error_summary.json")).write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=1))
