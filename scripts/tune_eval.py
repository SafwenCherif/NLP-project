"""Gate 5: tune on VALIDATION only, compare B1 / B2 / B3 / full system, write reports.

Inputs: cached reader candidates for each checkpoint (scripts/infer_reader.py, split val).
Tuned on validation only: checkpoint, k per category (BM25 top-k), presence threshold tau per
category, span threshold and spans-per-chunk, the uncertain band. The test split is never read.

  .venv/bin/python -I scripts/tune_eval.py --cands epoch1=data/processed/cands_val_epoch1.jsonl epoch2=...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.evaluate.metrics import CatCounts, prf, summarise, tally  # noqa: E402
from contractlens.io.loaders import CATSETS, PROC, V0, jsonl, load_questions, load_split  # noqa: E402
from contractlens.qa.decode import best_margin, decide, select_spans  # noqa: E402
from contractlens.retrieve.bm25 import BM25, tokenize  # noqa: E402

CATS = list(V0)  # category set; main() / run_final_test.py rebind it in place from --cats
BASE_SUFFIX = ""
K_GRID = [1, 3, 5, 10, 20, 40, 80, 160]
N_GRID = [1, 2, 3]
TAU_S_GRID = [-99.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
BAND_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
ABSTAIN_BUDGET = 0.10
FIELDS = ["pres_tp", "pres_fp", "pres_fn", "pred_spans", "gold_spans", "span_matched", "span_exact",
          "span_f1_sum", "substring_ok", "substring_total", "dup_spans", "abstained", "findings"]


def add(a: CatCounts, b: CatCounts):
    for f in FIELDS:
        setattr(a, f, getattr(a, f) + getattr(b, f))


def macro(per_cat: dict[str, CatCounts]):
    pf, sf = [], []
    for c in CATS:
        s = summarise(per_cat[c])
        pf.append(s["presence"]["f1"])
        sf.append(s["spans"]["f1"])
    return sum(pf) / len(pf), sum(sf) / len(sf)


def span_dict(ctx, s, e):
    return {"text": ctx[s:e], "start_char": s, "end_char": e}


class Ctx:
    def __init__(self):
        self.titles, self.contexts, self.chunks, g = load_split("val")
        self.gold = {k: [{"text": s["text"], "start_char": s["start"], "end_char": s["end"]} for s in v]
                     for k, v in g.items()}
        self.questions = load_questions()
        tr_titles, tr_ctx, tr_chunks, _ = load_split("train")
        bm = BM25([tokenize(tr_ctx[t][c["char_start"]:c["char_end"]]) for t in tr_titles for c in tr_chunks[t]])
        self.rank = {}
        for t in self.titles:
            toks = [tokenize(self.contexts[t][c["char_start"]:c["char_end"]]) for c in self.chunks[t]]
            for cat in CATS:
                self.rank[(t, cat)] = bm.rank(tokenize(self.questions[cat]), toks, len(toks))


def load_cands(path):
    d = defaultdict(dict)
    for r in jsonl(ROOT / path):
        d[(r["contract_title"], r["category"])][r["chunk_index"]] = r
    return d


def cands_for(ctx, cands, t, cat, k):
    order = ctx.rank[(t, cat)] if k == "all" else ctx.rank[(t, cat)][:k]
    return [cands[(t, cat)][i] for i in order]


def predict(ctx, cands, cat, k, tau, band, tau_s, n_per_chunk, cache):
    """Returns {title: (status, spans)} for one category."""
    out = {}
    for t in ctx.titles:
        cs = cache[(t, cat, k)]
        m = best_margin(cs)
        status = decide(m, tau, band)
        spans = []
        if status == "present":
            for _, gs, ge in select_spans(cs, tau_s, n_per_chunk):
                spans.append(span_dict(ctx.contexts[t], gs, ge))
        out[t] = (status, spans)
    return out


def score_cat(ctx, cat, preds):
    total = CatCounts()
    per_title = {}
    for t, (status, spans) in preds.items():
        c = CatCounts()
        tally(c, status, spans, ctx.gold.get((t, cat), []), ctx.contexts[t])
        per_title[t] = c
        add(total, c)
    return total, per_title


def tune_tau(margins: dict[str, float | None], gold_pos: dict[str, bool]):
    """Presence-F1-optimal threshold (hard decision). Ties -> middle of the best interval."""
    vals = sorted({m for m in margins.values() if m is not None})
    if not vals:
        return 0.0
    cand = [vals[0] - 1.0] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1.0]
    scored = []
    for tau in cand:
        tp = fp = fn = 0
        for t, m in margins.items():
            pred = m is not None and m >= tau
            if pred and gold_pos[t]:
                tp += 1
            elif pred:
                fp += 1
            elif gold_pos[t]:
                fn += 1
        scored.append((prf(tp, fp, fn)[2], tau))
    best = max(s for s, _ in scored)
    taus = [t for s, t in scored if abs(s - best) < 1e-12]
    return taus[len(taus) // 2], best


def fit_cat(ctx, cands, cat, k, titles, cache):
    """Fit tau (presence F1) then (tau_s, n) by span F1 on `titles`. Returns params + score."""
    margins = {t: best_margin(cache[(t, cat, k)]) for t in titles}
    gp = {t: bool(ctx.gold.get((t, cat))) for t in titles}
    tau, pf = tune_tau(margins, gp)
    best = None
    for n in N_GRID:
        for ts in TAU_S_GRID:
            sub = Ctx.__new__(Ctx)
            sub.__dict__.update(ctx.__dict__)
            sub.titles = titles
            c, _ = score_cat(sub, cat, predict(sub, cands, cat, k, tau, 0.0, ts, n, cache))
            sp = summarise(c)["spans"]["f1"]
            key = (sp, -n, -TAU_S_GRID.index(ts))
            if best is None or key > best[0]:
                best = (key, ts, n)
    return {"tau": tau, "tau_span": best[1], "n_per_chunk": best[2]}, pf, best[0][0]


def fill_cache(ctx, cands, ks):
    cache = {}
    for t in ctx.titles:
        for cat in CATS:
            for k in ks:
                cache[(t, cat, k)] = cands_for(ctx, cands, t, cat, k)
    return cache


def eval_system(ctx, cands, ks_per_cat, params, band, cache, titles=None):
    per_cat, per_title = {}, {}
    sub = Ctx.__new__(Ctx)
    sub.__dict__.update(ctx.__dict__)
    if titles is not None:
        sub.titles = titles
    for cat in CATS:
        p = params[cat]
        c, pt = score_cat(sub, cat, predict(sub, cands, cat, ks_per_cat[cat], p["tau"], band,
                                            p["tau_span"], p["n_per_chunk"], cache))
        per_cat[cat], per_title[cat] = c, pt
    return per_cat, per_title


PF_TOLERANCE = 0.01  # presence-F1 differences below this are one contract or less: treat as ties


def tune_system(ctx, cands, ks_options, cache, titles):
    """For each category pick k (from ks_options) then params. Rule: among the k whose presence
    F1 is within PF_TOLERANCE of the best, take the best span F1; ties -> smaller k."""
    ks, params, info = {}, {}, {}
    for cat in CATS:
        rows = []
        for k in ks_options:
            p, pf, sf = fit_cat(ctx, cands, cat, k, titles, cache)
            rows.append((k, pf, sf, p))
            info.setdefault(cat, {})[str(k)] = {"presence_f1": round(pf, 4), "span_f1": round(sf, 4), **p}
        top = max(r[1] for r in rows)
        ok = [r for r in rows if r[1] >= top - PF_TOLERANCE]
        best = max(ok, key=lambda r: (round(r[2], 6), -(10**6 if r[0] == "all" else r[0])))
        ks[cat], params[cat] = best[0], best[3]
    return ks, params, info


def bootstrap(per_title_by_system, titles, n=1000, seed=0):
    """Paired contract-level bootstrap of macro presence F1 and macro span F1.
    per_title_by_system[name][cat][title] = CatCounts."""
    rng = random.Random(seed)
    names = list(per_title_by_system)
    draws = {nm: {"pf": [], "sf": []} for nm in names}
    for _ in range(n):
        sample = rng.choices(titles, k=len(titles))
        for nm in names:
            cats = {}
            for cat in CATS:
                tot = CatCounts()
                for t in sample:
                    add(tot, per_title_by_system[nm][cat][t])
                cats[cat] = tot
            pf, sf = macro(cats)
            draws[nm]["pf"].append(pf)
            draws[nm]["sf"].append(sf)

    def ci(v):
        v = sorted(v)
        return [round(v[int(0.025 * (len(v) - 1))], 4), round(v[int(0.975 * (len(v) - 1))], 4)]
    out = {nm: {"presence_f1_ci95": ci(draws[nm]["pf"]), "span_f1_ci95": ci(draws[nm]["sf"])} for nm in names}
    return out, draws


def load_baseline_preds(ctx, name):
    preds = defaultdict(dict)
    for r in jsonl(PROC / f"preds_val_{name}{BASE_SUFFIX}.jsonl"):
        preds[r["category"]][r["contract_title"]] = (r["status"], r["spans"])
    return preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out-json", default="reports/gate5_results.json")
    ap.add_argument("--cats", choices=sorted(CATSETS), default="v0")
    args = ap.parse_args()
    global BASE_SUFFIX
    CATS[:] = CATSETS[args.cats]
    BASE_SUFFIX = "" if args.cats == "v0" else "_v3"
    ctx = Ctx()
    titles = ctx.titles
    ks_full = K_GRID
    result: dict = {"split": "validation", "n_contracts": len(titles), "k_grid": K_GRID,
                    "checkpoint_selection": {}}

    # ---- 1. checkpoint selection on validation: B3 (all chunks), tuned, same protocol per checkpoint
    all_cands, caches = {}, {}
    for kv in args.cands:
        name, path = kv.split("=", 1)
        cands = load_cands(path)
        all_cands[name] = (cands, path)
        caches[name] = fill_cache(ctx, cands, ["all"] + ks_full)
    best_name, best_key = None, None
    for name, (cands, path) in all_cands.items():
        ks, params, _ = tune_system(ctx, cands, ["all"], caches[name], titles)
        pc, _ = eval_system(ctx, cands, ks, params, 0.0, caches[name])
        pf, sf = macro(pc)
        result["checkpoint_selection"][name] = {"B3_presence_macro_f1": round(pf, 4),
                                                "B3_span_macro_f1": round(sf, 4), "cands": path}
        key = (round(pf, 6), round(sf, 6))
        if best_key is None or key > best_key:
            best_key, best_name = key, name
    result["chosen_checkpoint"] = best_name
    result["checkpoint_rule"] = "max B3 macro presence F1 on validation, then macro span F1"
    cands, cands_path = all_cands[best_name]
    cache = caches[best_name]

    # ---- 2. B3: all chunks, no BM25
    ks3, params3, info3 = tune_system(ctx, cands, ["all"], cache, titles)
    # ---- 3. full system: BM25 top-k (k per category) + reader
    ksF, paramsF, infoF = tune_system(ctx, cands, ks_full, cache, titles)
    edge = {c: ksF[c] for c in CATS if ksF[c] == ks_full[-1]}
    result["k_at_grid_edge"] = edge

    # ---- 4. uncertain band: largest band with macro abstention <= budget (review-workload policy)
    band_table = []
    for w in BAND_GRID:
        pc, _ = eval_system(ctx, cands, ksF, paramsF, w, cache)
        ab = sum(pc[c].abstained for c in CATS) / sum(pc[c].findings for c in CATS)
        # accuracy among decided (present vs absent) findings
        dec = corr = 0
        for cat in CATS:
            for t in titles:
                st, _ = predict(ctx, cands, cat, ksF[cat], paramsF[cat]["tau"], w, 99.0, 1, cache)[t]
                if st == "uncertain":
                    continue
                dec += 1
                corr += int((st == "present") == bool(ctx.gold.get((t, cat))))
        band_table.append({"band": w, "abstention_rate": round(ab, 4),
                           "accuracy_on_decided": round(corr / dec, 4) if dec else None,
                           "decided": dec})
    ok = [r for r in band_table if r["abstention_rate"] <= ABSTAIN_BUDGET]
    band = max(r["band"] for r in ok)
    result["band_table"] = band_table
    result["chosen_band"] = band
    result["band_rule"] = f"largest band with macro abstention <= {ABSTAIN_BUDGET} (review budget)"

    # ---- 5. evaluate all systems on validation (hard decisions for comparability)
    per_title = {}
    summaries = {}
    b1 = load_baseline_preds(ctx, "B1")
    b2 = load_baseline_preds(ctx, "B2_k10")
    for name, preds in [("B1_rules", b1), ("B2_bm25_k10_rules", b2)]:
        pc, pt = {}, {}
        for cat in CATS:
            pc[cat], pt[cat] = score_cat(ctx, cat, preds[cat])
        summaries[name], per_title[name] = (pc, None), pt
    pc3, pt3 = eval_system(ctx, cands, ks3, params3, 0.0, cache)
    summaries["B3_reader_all_chunks"], per_title["B3_reader_all_chunks"] = (pc3, None), pt3
    pcF, ptF = eval_system(ctx, cands, ksF, paramsF, 0.0, cache)
    summaries["Full_bm25_topk_reader"], per_title["Full_bm25_topk_reader"] = (pcF, None), ptF
    pcU, ptU = eval_system(ctx, cands, ksF, paramsF, band, cache)
    summaries["Full_with_uncertain_band"], per_title["Full_with_uncertain_band"] = (pcU, None), ptU

    ci, draws = bootstrap(per_title, titles)
    sys_out = {}
    for name, (pc, _) in summaries.items():
        pf, sf = macro(pc)
        sys_out[name] = {"per_category": {c: summarise(pc[c]) for c in CATS},
                         "macro_presence_f1": round(pf, 4), "macro_span_f1": round(sf, 4), **ci[name]}
    diffs = {}
    for a, b in [("Full_bm25_topk_reader", "B1_rules"), ("Full_bm25_topk_reader", "B2_bm25_k10_rules"),
                 ("Full_bm25_topk_reader", "B3_reader_all_chunks"), ("B3_reader_all_chunks", "B1_rules")]:
        for m in ("pf", "sf"):
            d = sorted(x - y for x, y in zip(draws[a][m], draws[b][m]))
            diffs[f"{a} - {b} [{ 'presence' if m == 'pf' else 'span'} macro F1]"] = {
                "mean": round(sum(d) / len(d), 4),
                "ci95": [round(d[int(0.025 * (len(d) - 1))], 4), round(d[int(0.975 * (len(d) - 1))], 4)]}
    result["systems"] = sys_out
    result["paired_differences"] = diffs
    # integrity
    result["integrity_substring_ok_rate"] = {
        n: {c: sys_out[n]["per_category"][c]["integrity"]["substring_ok_rate"] for c in CATS} for n in sys_out}

    # ---- 6. 5-fold cross-validated estimate of the tuned pipeline (honest, no in-sample tuning)
    rng = random.Random(0)
    shuffled = titles[:]
    rng.shuffle(shuffled)
    folds = [shuffled[i::5] for i in range(5)]
    for label, ks_opts in [("B3_reader_all_chunks", ["all"]), ("Full_bm25_topk_reader", ks_full)]:
        pooled = {c: CatCounts() for c in CATS}
        for f in range(5):
            held = set(folds[f])
            fit_titles = [t for t in titles if t not in held]
            ks, params, _ = tune_system(ctx, cands, ks_opts, cache, fit_titles)
            pc, _ = eval_system(ctx, cands, ks, params, 0.0, cache, titles=sorted(held))
            for c in CATS:
                add(pooled[c], pc[c])
        pf, sf = macro(pooled)
        result.setdefault("cv5_estimate", {})[label] = {"macro_presence_f1": round(pf, 4),
                                                         "macro_span_f1": round(sf, 4),
                                                         "per_category_presence_f1": {
                                                             c: summarise(pooled[c])["presence"]["f1"] for c in CATS}}
    # ---- 7. tuning tables
    result["tuning"] = {"B3": {"k": ks3, "params": params3, "grid": info3},
                        "Full": {"k": ksF, "params": paramsF, "grid": infoF}}
    result["abstain_budget"] = ABSTAIN_BUDGET
    result["decoding"] = {"n_best_per_chunk_cached": 5, "max_answer_tokens": 160,
                          "merge_overlap_fraction_of_shorter": 0.5}
    result["cands_file"] = cands_path
    Path(ROOT / args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"chosen_checkpoint": best_name, "ckpt_sel": result["checkpoint_selection"],
                      "k": ksF, "band": band,
                      "macro": {n: [v["macro_presence_f1"], v["macro_span_f1"]] for n, v in sys_out.items()},
                      "cv5": result["cv5_estimate"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
