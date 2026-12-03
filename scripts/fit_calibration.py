"""Gate 7 helper: fit a one-parameter calibrator P(present) = sigmoid(a * (margin - tau)) per category
on VALIDATION only (tau is the frozen threshold). Display-only: it does not change any decision.
Writes configs/calibration.json with in-sample log-loss, Brier and ECE (optimistic: same 81 contracts)."""
import json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import tune_eval as T
from contractlens.qa.decode import best_margin

cfg = json.loads((ROOT / (sys.argv[1] if len(sys.argv) > 1 else "configs/final_config.json")).read_text())
CATS = cfg["categories"]
T.CATS[:] = CATS
ctx = T.Ctx()
cands = T.load_cands((sys.argv[2] if len(sys.argv) > 2 else "data/processed/cands_val_e3_epoch3.jsonl"))
ks = cfg["retrieval"]["k_per_category"]
cache = T.fill_cache(ctx, cands, sorted(set(ks.values())))
sig = lambda z: 1 / (1 + math.exp(-max(-30, min(30, z))))
out = {"note": "fitted on validation only; display-only; in-sample metrics are optimistic", "per_category": {}}
for cat in CATS:
    tau = cfg["decoding"]["tau_present_per_category"][cat]
    data = []
    for t in ctx.titles:
        m = best_margin(cache[(t, cat, ks[cat])])
        data.append((-30.0 if m is None else m, 1 if ctx.gold.get((t, cat)) else 0))
    def ll(a):
        s = 0
        for m, y in data:
            p = min(max(sig(a * (m - tau)), 1e-6), 1 - 1e-6)
            s -= y * math.log(p) + (1 - y) * math.log(1 - p)
        return s / len(data)
    grid = [0.02 * i for i in range(1, 101)]
    a = min(grid, key=ll)
    ps = [sig(a * (m - tau)) for m, _ in data]
    brier = sum((p - y) ** 2 for p, (_, y) in zip(ps, data)) / len(data)
    bins = [[] for _ in range(5)]
    for p, (_, y) in zip(ps, data):
        bins[min(4, int(p * 5))].append((p, y))
    ece = sum(len(b) / len(data) * abs(sum(p for p, _ in b) / len(b) - sum(y for _, y in b) / len(b)) for b in bins if b)
    out["per_category"][cat] = {"tau": tau, "slope_a": a, "logloss": round(ll(a), 4), "brier": round(brier, 4), "ece_5bins": round(ece, 4)}
(ROOT / (sys.argv[3] if len(sys.argv) > 3 else "configs/calibration.json")).write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
