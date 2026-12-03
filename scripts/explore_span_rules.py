"""Post-hoc exploration (VALIDATION only): does a different rule for choosing extra evidence spans help?
Presence decisions are the frozen ones; only the span list changes. 5-fold CV over validation contracts
(rule parameters fitted on 4/5, scored on 1/5), same folds as tune_eval.
  R0 = frozen rule: best span + spans with margin >= tau_span.
  R1 = relative rule: best span + spans with margin >= max(floor, best - delta).
"""
import json, random, sys, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import tune_eval as T
from contractlens.evaluate.metrics import CatCounts, summarise, tally
from contractlens.io.loaders import V0
from contractlens.qa.decode import best_margin, overlap_fraction_of_shorter

cands_path = sys.argv[1]
cfg = json.loads((ROOT / "configs/final_config.json").read_text())
ks = cfg["retrieval"]["k_per_category"]; D = cfg["decoding"]
ctx = T.Ctx(); cands = T.load_cands(cands_path)
cache = T.fill_cache(ctx, cands, sorted(set(ks.values())))

def select(cs, floor, delta, n):
    pool = []
    for c in cs:
        for gs, ge, sc in sorted(c["spans"], key=lambda s: -s[2])[:n]:
            pool.append((sc - c["null"], gs, ge))
    pool.sort(key=lambda x: -x[0])
    kept = []
    for m, gs, ge in pool:
        if kept and (m < floor or m < pool[0][0] - delta):
            continue
        if any(overlap_fraction_of_shorter((gs, ge), (k[1], k[2])) > .5 for k in kept):
            continue
        kept.append((m, gs, ge))
    return kept

def score(cat, titles, rule):
    tot = CatCounts()
    for t in titles:
        cs = cache[(t, cat, ks[cat])]
        m = best_margin(cs)
        present = m is not None and m >= D["tau_present_per_category"][cat]
        sp = []
        if present:
            sp = [T.span_dict(ctx.contexts[t], a, b) for _, a, b in rule(cs)]
        tally(tot, "present" if present else "absent", sp, ctx.gold.get((t, cat), []), ctx.contexts[t])
    return summarise(tot)["spans"]["f1"], tot

R0 = lambda cat: [(f"R0 tau_span={ts} n={n}", (lambda cs, ts=ts, n=n: select(cs, ts, 1e9, n))) for ts in T.TAU_S_GRID for n in (1, 2, 3)]
R1 = lambda cat: [(f"R1 floor={fl} delta={dl} n=3", (lambda cs, fl=fl, dl=dl: select(cs, fl, dl, 3)))
                  for fl in (-99, 0, 4, 8, 10, 12) for dl in (1, 2, 3, 4, 6, 8)]
rng = random.Random(0); titles = ctx.titles[:]; rng.shuffle(titles)
folds = [titles[i::5] for i in range(5)]
out = {}
for name, fam in (("R0_frozen_rule", R0), ("R1_relative_rule", R1)):
    pooled = {c: CatCounts() for c in V0}
    for f in range(5):
        fit = [t for t in titles if t not in set(folds[f])]
        for cat in V0:
            best = max(fam(cat), key=lambda r: score(cat, fit, r[1])[0])
            _, c = score(cat, folds[f], best[1])
            for fld in T.FIELDS:
                setattr(pooled[cat], fld, getattr(pooled[cat], fld) + getattr(c, fld))
    per = {c: summarise(pooled[c])["spans"]["f1"] for c in V0}
    out[name] = {"span_macro_f1_cv": round(sum(per.values()) / 3, 4), "per_category": per}
    print(name, out[name], flush=True)
