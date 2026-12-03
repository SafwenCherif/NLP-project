"""Gate 5 FINAL RUN: the one and only test-set evaluation.

Reads configs/final_config.json, verifies the config hash and checkpoint hash, runs the reader on
the test contracts, decodes with the frozen settings, and writes reports/test_results.json.
Refuses to run twice. Nothing is tuned here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import tune_eval as T  # noqa: E402
from contractlens.evaluate.metrics import CatCounts, summarise  # noqa: E402
from contractlens.io.loaders import CATSETS, PROC, V0, load_questions, load_split  # noqa: E402
from contractlens.retrieve.bm25 import BM25, tokenize  # noqa: E402

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default="configs/final_config.json")
_ap.add_argument("--out", default="reports/test_results.json")
_ap.add_argument("--val-results", default="reports/gate5_results.json", help="validation results holding the B3 parameters")
_ap.add_argument("--only", choices=sorted(CATSETS), default=None, help="score and run only this category set (e.g. v1 = the five extension categories)")
_ap.add_argument("--baseline-suffix", default="", help="unused; kept for symmetry")
_ap.add_argument("--deviation-note", default=None, help="required for any run after the first test run")
_args = _ap.parse_args()
OUT = ROOT / _args.out
CATS = list(V0)  # rebound in main() from the config / --only
IDEANOMICS = "IdeanomicsInc_20151124_8-K_EX-10.2_9354744_EX-10.2_Content License Agreement"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise SystemExit("reports/test_results.json exists: the test set is run once only")
    cfg = json.loads((ROOT / _args.config).read_text())
    claimed = cfg.pop("config_sha256")
    assert hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == claimed, "config hash mismatch"
    cks = cfg["reader"].get("checkpoints") or [{"path": cfg["reader"]["checkpoint"], "sha256": cfg["reader"]["checkpoint_sha256"]}]
    for c in cks:
        assert sha256(ROOT / c["path"]) == c["sha256"], f"checkpoint hash mismatch {c['path']}"
    if OUT.name != "test_results.json":
        assert _args.deviation_note, "a second test run must carry --deviation-note"
    assert sha256(ROOT / "configs/splits/split_v1.json") == cfg["split_file_sha256"], "split changed"

    CATS[:] = CATSETS[_args.only] if _args.only else cfg["categories"]
    T.CATS[:] = CATS
    cands_path = {"test_results.json": "data/processed/cands_test_final.jsonl",
                  "test_results_v2.json": "data/processed/cands_test_v2.jsonl"}.get(
        OUT.name, f"data/processed/cands_{OUT.stem}.jsonl")
    cats_arg = _args.only or ("v3" if len(CATS) == len(CATSETS["v3"]) else "v0")
    subprocess.run([sys.executable, "-I", "scripts/infer_reader.py", "--ckpt", ",".join(c["path"] for c in cks),
                    "--cats", cats_arg, "--split", "test", "--final-test", "--out", cands_path], cwd=ROOT, check=True)

    ctx = T.Ctx.__new__(T.Ctx)
    ctx.titles, ctx.contexts, ctx.chunks, g = load_split("test", allow_test=True)
    ctx.gold = {k: [{"text": s["text"], "start_char": s["start"], "end_char": s["end"]} for s in v] for k, v in g.items()}
    ctx.questions = load_questions()
    tr_t, tr_c, tr_ch, _ = load_split("train")
    bm = BM25([tokenize(tr_c[t][c["char_start"]:c["char_end"]]) for t in tr_t for c in tr_ch[t]])
    ctx.rank = {}
    toks = {}
    for t in ctx.titles:
        toks[t] = [tokenize(ctx.contexts[t][c["char_start"]:c["char_end"]]) for c in ctx.chunks[t]]
        for cat in CATS:
            ctx.rank[(t, cat)] = bm.rank(tokenize(ctx.questions[cat]), toks[t], len(toks[t]))
    cands = T.load_cands(cands_path)

    ks = cfg["retrieval"]["k_per_category"]
    D = cfg["decoding"]
    params = {c: {"tau": D["tau_present_per_category"][c], "tau_span": D["tau_span_per_category"][c],
                  "n_per_chunk": D["spans_per_chunk_per_category"][c]} for c in CATS}
    band = cfg["uncertain_band"]["half_width_logits"]
    val = json.loads((ROOT / _args.val_results).read_text())
    p3 = val["tuning"]["B3"]["params"]
    cache = T.fill_cache(ctx, cands, sorted(set(ks.values())) + ["all"])

    # baselines B1 / B2 (rules; no tuning except B2 k=10 fixed on validation)
    from contractlens.qa.rules import rule_spans
    b1, b2 = {c: {} for c in CATS}, {c: {} for c in CATS}
    for t in ctx.titles:
        cx = ctx.contexts[t]
        for cat in CATS:
            sp = [T.span_dict(cx, s, e) for s, e in rule_spans(cx, cat)]
            b1[cat][t] = ("present" if sp else "absent", sp)
            top = ctx.rank[(t, cat)][:10]
            u = {}
            for i in top:
                c = ctx.chunks[t][i]
                for s, e in rule_spans(cx, cat, c["char_start"], c["char_end"]):
                    u[(s, e)] = T.span_dict(cx, s, e)
            sp2 = sorted(u.values(), key=lambda d: d["start_char"])
            b2[cat][t] = ("present" if sp2 else "absent", sp2)

    def run_all(titles):
        sub = T.Ctx.__new__(T.Ctx); sub.__dict__.update(ctx.__dict__); sub.titles = titles
        systems = {}
        for name, preds in [("B1_rules", b1), ("B2_bm25_k10_rules", b2)]:
            pc, pt = {}, {}
            for cat in CATS:
                pc[cat], pt[cat] = T.score_cat(sub, cat, {t: preds[cat][t] for t in titles})
            systems[name] = (pc, pt)
        systems["B3_reader_all_chunks"] = T.eval_system(sub, cands, {c: "all" for c in CATS}, p3, 0.0, cache, titles)
        systems["Full_bm25_topk_reader"] = T.eval_system(sub, cands, ks, params, 0.0, cache, titles)
        systems["Full_with_uncertain_band"] = T.eval_system(sub, cands, ks, params, band, cache, titles)
        return systems

    def report(titles):
        systems = run_all(titles)
        ptb = {n: v[1] for n, v in systems.items()}
        ci, draws = T.bootstrap(ptb, titles)
        out = {}
        for n, (pc, _) in systems.items():
            pf, sf = T.macro(pc)
            out[n] = {"per_category": {c: summarise(pc[c]) for c in CATS}, "macro_presence_f1": round(pf, 4),
                      "macro_span_f1": round(sf, 4), **ci[n]}
        diffs = {}
        for a, b in [("Full_bm25_topk_reader", "B1_rules"), ("Full_bm25_topk_reader", "B2_bm25_k10_rules"),
                     ("Full_bm25_topk_reader", "B3_reader_all_chunks")]:
            for m, lab in (("pf", "presence"), ("sf", "span")):
                d = sorted(x - y for x, y in zip(draws[a][m], draws[b][m]))
                diffs[f"{a} - {b} [{lab} macro F1]"] = {"mean": round(sum(d) / len(d), 4),
                    "ci95": [round(d[int(0.025 * (len(d) - 1))], 4), round(d[int(0.975 * (len(d) - 1))], 4)]}
        return {"n_contracts": len(titles), "systems": out, "paired_differences": diffs}

    all_titles = ctx.titles
    res = {"split": "test", "config_sha256": claimed, "checkpoints": cks, "deviation_note": _args.deviation_note, "config_file": _args.config,
           "note": "single final run; no setting changed after seeing these numbers",
           "all_test_contracts": report(all_titles),
           "sensitivity_without_ideanomics_D1": {"excluded": IDEANOMICS,
                                                 **report([t for t in all_titles if t != IDEANOMICS])}}
    assert IDEANOMICS in all_titles
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for key in ("all_test_contracts", "sensitivity_without_ideanomics_D1"):
        print(key, res[key]["n_contracts"])
        for n, v in res[key]["systems"].items():
            print(f"  {n}: presence {v['macro_presence_f1']} {v['presence_f1_ci95']}  span {v['macro_span_f1']} {v['span_f1_ci95']}  substring",
                  {c: v['per_category'][c]['integrity']['substring_ok_rate'] for c in CATS})
        print("  ", res[key]["paired_differences"])


if __name__ == "__main__":
    main()
