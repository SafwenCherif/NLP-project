"""Gate 3: rules (B1) and BM25 + rules (B2) baselines.

Protocol
  * Rules (B1) were written before any validation label was viewed; train is used
    only as a development check (printed, labelled DEV).
  * BM25 IDF statistics are fitted on TRAIN chunks only.
  * k (chunks retrieved per contract) is chosen on VALIDATION, by macro presence F1
    over the three V0 categories; ties go to the smaller k.
  * The test split is never read. Its titles are asserted absent.
  * Reported numbers are on validation; train numbers are for development only.

Run with:  .venv/bin/python -I scripts/run_baselines.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.evaluate.metrics import (  # noqa: E402
    CatCounts, bootstrap_macro_presence_f1, prf, summarise, tally,
)
from contractlens.qa.rules import rule_spans  # noqa: E402
from contractlens.retrieve.bm25 import BM25, tokenize  # noqa: E402

PROC = ROOT / "data/processed"
CONFIGS = ROOT / "configs"
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
from contractlens.io.loaders import CATSETS, V0, V1  # noqa: E402

CATS = list(V0)  # set from --cats in main()
SUFFIX = ""
K_GRID = [1, 3, 5, 10]


def jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def span_dict(ctx: str, s: int, e: int) -> dict:
    return {"text": ctx[s:e], "start_char": s, "end_char": e}


def main() -> int:
    global SUFFIX
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", choices=sorted(CATSETS), default="v0")
    a = ap.parse_args()
    CATS[:] = CATSETS[a.cats]
    SUFFIX = "" if a.cats == "v0" else "_v3"
    CATS_RECALL = CATS + [c for c in V1 if c not in CATS]
    split = json.loads((CONFIGS / "splits/split_v1.json").read_text())
    train_titles = set(split["train_titles"])
    val_titles = set(split["val_titles"])
    test_titles = set(split["test_titles"])
    questions = json.loads((CONFIGS / "categories.json").read_text())["categories"]

    contexts = {r["contract_title"]: r["context"] for r in jsonl(PROC / "contexts.jsonl")
                if r["contract_title"] in train_titles | val_titles}
    chunks = defaultdict(list)
    for r in jsonl(PROC / "chunks.jsonl"):
        if r["contract_title"] in contexts:
            chunks[r["contract_title"]].append(r)
    for t in chunks:
        chunks[t].sort(key=lambda r: r["chunk_index"])

    gold = defaultdict(list)  # (title, category) -> gold spans
    for r in jsonl(PROC / "canonical_train_val.jsonl"):
        t = r["contract_title"]
        if t in contexts:
            for s in r["answer_spans"]:
                gold[(t, r["category"])].append({"text": s["text"], "start_char": s["start"],
                                                 "end_char": s["end"]})
    assert not set(contexts) & test_titles, "test contracts must not be used in Gate 3"

    # BM25 statistics from TRAIN chunks only
    train_docs = []
    for t in train_titles:
        ctx = contexts[t]
        for c in chunks[t]:
            train_docs.append(tokenize(ctx[c["char_start"]:c["char_end"]]))
    bm25 = BM25(train_docs)

    def chunk_tokens(t: str):
        ctx = contexts[t]
        return [tokenize(ctx[c["char_start"]:c["char_end"]]) for c in chunks[t]]

    cache_tokens = {t: chunk_tokens(t) for t in contexts}

    def run_b1(titles):
        preds = {}
        for t in titles:
            ctx = contexts[t]
            for cat in CATS:
                sp = [span_dict(ctx, s, e) for s, e in rule_spans(ctx, cat)]
                preds[(t, cat)] = ("present" if sp else "absent", sp)
        return preds

    def run_b2(titles, k):
        preds = {}
        for t in titles:
            ctx = contexts[t]
            cs_list = chunks[t]
            for cat in CATS:
                q = tokenize(questions[cat])
                top = bm25.rank(q, cache_tokens[t], k)
                spans = []
                for i in top:
                    c = cs_list[i]
                    for s, e in rule_spans(ctx, cat, c["char_start"], c["char_end"]):
                        spans.append(span_dict(ctx, s, e))
                # merge duplicates produced by overlapping retrieved chunks
                uniq = {(d["start_char"], d["end_char"]): d for d in spans}
                sp = sorted(uniq.values(), key=lambda d: d["start_char"])
                preds[(t, cat)] = ("present" if sp else "absent", sp)
        return preds

    def evaluate(preds, titles, cats):
        counts = {c: CatCounts() for c in cats}
        per_title = defaultdict(dict)
        for t in sorted(titles):
            ctx = contexts[t]
            for cat in cats:
                status, sp = preds[(t, cat)]
                g = gold.get((t, cat), [])
                tally(counts[cat], status, sp, g, ctx)
                pred_pos, gold_pos = status == "present", bool(g)
                per_title[t][cat] = (int(pred_pos and gold_pos), int(pred_pos and not gold_pos),
                                     int(not pred_pos and gold_pos))
        summary = {c: summarise(counts[c]) for c in cats}
        macro = {
            "presence_f1": round(sum(summary[c]["presence"]["f1"] for c in cats) / len(cats), 4),
            "span_f1": round(sum(summary[c]["spans"]["f1"] for c in cats) / len(cats), 4),
        }
        return summary, macro, per_title

    def recall_at_k(titles, cats, k):
        out = {}
        for cat in cats:
            hits_full = hits_any = pos = 0
            for t in titles:
                g = gold.get((t, cat), [])
                if not g:
                    continue
                pos += 1
                top = bm25.rank(tokenize(questions[cat]), cache_tokens[t], k)
                cs_list = chunks[t]
                full = any(
                    any(cs_list[i]["char_start"] <= s["start_char"]
                        and s["end_char"] <= cs_list[i]["char_end"] for i in top)
                    for s in g)
                anyo = any(
                    any(cs_list[i]["char_start"] < s["end_char"]
                        and cs_list[i]["char_end"] > s["start_char"] for i in top)
                    for s in g)
                hits_full += int(full)
                hits_any += int(anyo)
            out[cat] = {"positive_contracts": pos,
                        "recall_full": round(hits_full / pos, 4) if pos else None,
                        "recall_overlap": round(hits_any / pos, 4) if pos else None}
        return out

    results = {"protocol": "rules fitted by reading general legal phrasing (train as DEV check); "
                           "BM25 IDF from train; k chosen on validation; test never read",
               "k_grid": K_GRID, "dev_train": {}, "validation": {}}

    # ---- DEV (train): sanity check only
    b1_tr = run_b1(train_titles)
    s_tr, m_tr, _ = evaluate(b1_tr, train_titles, CATS)
    results["dev_train"]["B1"] = {"summary": s_tr, "macro": m_tr}

    # ---- VALIDATION
    b1_v = run_b1(val_titles)
    s_v, m_v, pt_v = evaluate(b1_v, val_titles, CATS)
    ci_b1 = bootstrap_macro_presence_f1(pt_v, CATS)
    results["validation"]["B1"] = {"summary": s_v, "macro": m_v, "presence_macro_f1_ci95": ci_b1}

    b2_val = {}
    for k in K_GRID:
        preds = run_b2(val_titles, k)
        s, m, pt = evaluate(preds, val_titles, CATS)
        b2_val[k] = (preds, s, m, pt)
        results["validation"][f"B2_k{k}"] = {
            "summary": s, "macro": m,
            "presence_macro_f1_ci95": bootstrap_macro_presence_f1(pt, CATS),
        }
    best_k = max(K_GRID, key=lambda k: (b2_val[k][2]["presence_f1"], -k))
    results["validation"]["chosen_k"] = best_k
    results["validation"]["chosen_k_rule"] = "max macro presence F1 over CATS on validation; ties -> smaller k"

    results["validation"]["retrieval_recall"] = {
        f"k{k}": recall_at_k(val_titles, CATS_RECALL, k) for k in K_GRID}
    results["dev_train"]["retrieval_recall"] = {
        f"k{k}": recall_at_k(train_titles, CATS_RECALL, k) for k in K_GRID}

    # ---- write predictions (validation) for the chosen k and B1
    for name, preds in [("B1", b1_v), (f"B2_k{best_k}", b2_val[best_k][0]), ("B2_k10", b2_val[10][0])]:
        with (PROC / f"preds_val_{name}{SUFFIX}.jsonl").open("w", encoding="utf-8") as f:
            for (t, cat), (status, sp) in sorted(preds.items()):
                f.write(json.dumps({"contract_title": t, "category": cat, "status": status,
                                    "spans": sp}, ensure_ascii=False) + "\n")

    (REPORTS / f"baselines_results{SUFFIX}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- report
    L = ["# Gate 3 — baselines (rules B1, BM25 + rules B2)", "",
         "Scope: the three CATS categories for the span and presence metrics. Retrieval recall is also "
         "reported for the five proposed V1 categories (retrieval needs no rules).",
         "Protocol: rules were written from legal phrasing before viewing validation labels; train "
         "is a development check only; BM25 IDF from train chunks; k chosen on validation; "
         "test never read.", "",
         f"**Chosen k for B2 (validation): {best_k}.**", "",
         "## Validation: presence and spans (CATS, contract-level)", "",
         "| System | Category | Presence P | Presence R | Presence F1 | Span P | Span R | Span F1 | "
         "Exact match (matched) | Substring OK | Abstain |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def rows(name, summary):
        for c in CATS:
            p = summary[c]["presence"]
            s = summary[c]["spans"]
            i = summary[c]["integrity"]
            L.append(f"| {name} | {c} | {p['precision']} | {p['recall']} | {p['f1']} | "
                     f"{s['precision']} | {s['recall']} | {s['f1']} | "
                     f"{s['exact_match_among_matched']} | {i['substring_ok_rate']} | "
                     f"{i['abstention_rate']} |")

    rows("B1 rules", s_v)
    rows(f"B2 BM25 k={best_k}", b2_val[best_k][1])
    L += ["", "Macro over CATS:", ""]
    L.append(f"- B1 presence macro F1 {m_v['presence_f1']} (95% CI by contract {ci_b1}); "
             f"span macro F1 {m_v['span_f1']}")
    ci_b2 = results["validation"][f"B2_k{best_k}"]["presence_macro_f1_ci95"]
    L.append(f"- B2 (k={best_k}) presence macro F1 {b2_val[best_k][2]['presence_f1']} "
             f"(95% CI {ci_b2}); span macro F1 {b2_val[best_k][2]['span_f1']}")
    L += ["", "## Validation: choice of k (CATS macro)", "",
          "| k | Presence macro F1 | Span macro F1 | Presence CI 95% |",
          "|---:|---:|---:|---|"]
    for k in K_GRID:
        m = b2_val[k][2]
        L.append(f"| {k} | {m['presence_f1']} | {m['span_f1']} | "
                 f"{results['validation'][f'B2_k{k}']['presence_macro_f1_ci95']} |")
    L += ["", "## Validation: retrieval recall (any retrieved chunk fully contains a gold span)", "",
          "| Category | Positive contracts | " + " | ".join(f"k={k}" for k in K_GRID) + " |",
          "|---|---:|" + "---:|" * len(K_GRID)]
    for cat in CATS_RECALL:
        pos = results["validation"]["retrieval_recall"][f"k{K_GRID[0]}"][cat]["positive_contracts"]
        vals = " | ".join(
            str(results["validation"]["retrieval_recall"][f"k{k}"][cat]["recall_full"])
            for k in K_GRID)
        L.append(f"| {cat} | {pos} | {vals} |")
    L += ["", "## Development check on TRAIN (B1 only; not used for any decision)", "",
          f"- B1 presence macro F1 {m_tr['presence_f1']}, span macro F1 {m_tr['span_f1']} "
          "(rules were read against general phrasing and checked here; not tuned)."]
    L += ["", "## Notes", "",
          "- Exact-match and token-F1 span metrics use greedy one-to-one matching (token F1 ≥ 0.5). "
          "Greedy is an approximation of the optimal assignment; it is stated in the report.",
          "- Abstention is zero by construction: baselines return present or absent only. "
          "Uncertainty is a Gate 4 output.",
          "- Substring OK must be 1.0. Any lower value is a bug."]
    (REPORTS / f"baselines_report{SUFFIX}.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print(json.dumps({"best_k": best_k, "B1_val_macro": m_v,
                      "B2_val_macro": {k: b2_val[k][2] for k in K_GRID},
                      "test_titles_touched": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
