"""Gate 7 check: the app pipeline reproduces the Gate 5 validation decisions (validation contracts only)."""
import json, sys, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import tune_eval as T
from contractlens.io.loaders import V0
CFGP = sys.argv[2] if len(sys.argv) > 2 else "configs/final_config_v2.json"
cfg = json.loads((ROOT / CFGP).read_text())
ks = cfg["retrieval"]["k_per_category"]; D = cfg["decoding"]; band = cfg["uncertain_band"]["half_width_logits"]
ctx = T.Ctx(); cands = T.load_cands(sys.argv[3] if len(sys.argv) > 3 else "data/processed/cands_val_ens3.jsonl")
cache = T.fill_cache(ctx, cands, sorted(set(ks.values())))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
titles = ctx.titles[::max(1, len(ctx.titles) // n)][:n]
exp = {}
for cat in V0:
    p = T.predict(ctx, cands, cat, ks[cat], D["tau_present_per_category"][cat], band, D["tau_span_per_category"][cat],
                  D["spans_per_chunk_per_category"][cat], cache)
    for t in titles:
        exp[(t, cat)] = p[t]
same_status = same_spans = tot = 0
for t in titles:
    req = urllib.request.Request("http://127.0.0.1:8765/api/analyze", data=json.dumps({"text": ctx.contexts[t]}).encode())
    rec = json.load(urllib.request.urlopen(req, timeout=600))
    for f in rec["findings"]:
        st, sp = exp[(t, f["clause_label"])]
        tot += 1
        same_status += st == f["status"]
        if st == "present":
            same_spans += sorted((s["start_char"], s["end_char"]) for s in f["evidence_spans"]) == sorted((s["start_char"], s["end_char"]) for s in sp)
        else:
            same_spans += 1
    print(t[:50], rec["metadata"]["seconds"], "s", [(f["clause_label"][:4], f["status"], f["confidence"]) for f in rec["findings"]], flush=True)
print(f"status identical {same_status}/{tot}; spans identical {same_spans}/{tot}")
