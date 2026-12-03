"""Gate 2: build contract chunks with character offsets.

Steps
  1. Measure the longest CUAD question in tokens and derive the chunk budget that
     keeps [CLS] question [SEP] chunk [SEP] within the reader's max_seq_len (configs/model.json).
  2. For each candidate window length that fits the budget, chunk all 510 contracts
     (same overlap for every candidate) and measure how many gold spans lie fully
     inside one chunk.
  3. Choose the window on VALIDATION spans only: highest fully-contained rate;
     ties go to the shorter window. Test spans are reported, never used for the choice.
  4. Write data/processed/chunks.jsonl (offsets only; text is context[char_start:char_end])
     and configs/chunking.json; write reports/chunking_report.md.

Run with:  .venv/bin/python -I scripts/build_chunks.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from contractlens.preprocess.chunking import (  # noqa: E402
    chunk_text, make_windows, paragraph_break_chars, reader_budget, span_containment,
    token_offsets,
)

PROC = ROOT / "data/processed"
CONFIGS = ROOT / "configs"
REPORTS = ROOT / "reports"
MODEL = json.loads((CONFIGS / "model.json").read_text())["tokenizer_and_reader"]
MAX_SEQ_LEN = 384
OVERLAP = 64
CANDIDATES = [256, 320, 384]
V0 = ["Governing Law", "Expiration Date", "Anti-Assignment"]


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL["hub_id"], revision=MODEL["revision"])
    assert tok.is_fast, "fast tokenizer with offsets is required"

    # 1. question budget
    questions = json.loads((CONFIGS / "categories.json").read_text())["categories"]
    q_lens = {c: len(tok(q, add_special_tokens=False)["input_ids"]) for c, q in questions.items()}
    max_q = max(q_lens.values())
    budget = reader_budget(MAX_SEQ_LEN, max_q, special_tokens=3)
    candidates = [w for w in CANDIDATES if w <= budget]

    # 2. contexts and token offsets (tokenised once, reused by every candidate)
    split_doc = json.loads((CONFIGS / "splits/split_v1.json").read_text())
    in_split = set(split_doc["train_titles"]) | set(split_doc["val_titles"]) | set(split_doc["test_titles"])
    # the D2-dropped duplicate copy is in contexts.jsonl but in no split: excluded here
    contexts = {r["contract_title"]: r["context"] for r in load_jsonl(PROC / "contexts.jsonl")
                if r["contract_title"] in in_split}
    excluded_titles = len(in_split) - len(contexts)
    assert excluded_titles == 0, "every split title must have a context"
    token_cache = {}
    breaks = {}
    for t, ctx in contexts.items():
        token_cache[t] = token_offsets(tok, ctx)
        breaks[t] = paragraph_break_chars(ctx)

    split_of = {}
    for t in split_doc["train_titles"]:
        split_of[t] = "train"
    for t in split_doc["val_titles"]:
        split_of[t] = "val"
    for t in split_doc["test_titles"]:
        split_of[t] = "test"

    # gold spans, grouped by split (from the canonical tables)
    spans = []  # (split, title, category, start, end)
    for row in load_jsonl(PROC / "canonical_train_val.jsonl"):
        for s in row["answer_spans"]:
            spans.append((split_of[row["contract_title"]], row["contract_title"],
                          row["category"], s["start"], s["end"]))
    for row in load_jsonl(PROC / "canonical_test.jsonl"):
        for s in row["answer_spans"]:
            spans.append(("test", row["contract_title"], row["category"], s["start"], s["end"]))

    # 3. candidate evaluation
    results = {}
    chunks_by_w = {}
    # all three windows are measured for information; only those within budget can be chosen
    for w in CANDIDATES:
        per_title = {}
        for t in contexts:
            starts, ends = token_cache[t]
            per_title[t] = make_windows(starts, ends, breaks[t], window=w, overlap=OVERLAP)
        chunks_by_w[w] = per_title
        bounds = {t: ([c.char_start for c in cs], [c.char_end for c in cs])
                  for t, cs in per_title.items()}
        agg = defaultdict(lambda: {"spans": 0, "fully": 0, "overlap_only": 0, "none": 0})
        v0 = defaultdict(lambda: {"spans": 0, "fully": 0})
        for split, t, cat, a, b in spans:
            cs, ce = bounds[t]
            fully, overlaps = span_containment(cs, ce, a, b)
            for key in (split, "all"):
                agg[key]["spans"] += 1
                agg[key]["fully"] += int(fully)
                agg[key]["overlap_only"] += int(overlaps and not fully)
                agg[key]["none"] += int(not overlaps)
            if cat in V0:
                v0[split]["spans"] += 1
                v0[split]["fully"] += int(fully)
        n_chunks = sum(len(v) for v in per_title.values())
        chunks_per_contract = sorted(len(v) for v in per_title.values())
        results[w] = {
            "window": w, "overlap": OVERLAP, "n_chunks": n_chunks,
            "chunks_per_contract_min_median_max": [chunks_per_contract[0],
                                                   chunks_per_contract[len(chunks_per_contract) // 2],
                                                   chunks_per_contract[-1]],
            "coverage": {k: {**v, "fully_rate": round(v["fully"] / v["spans"], 4)}
                         for k, v in agg.items()},
            "v0_fully_rate": {k: round(v["fully"] / v["spans"], 4) for k, v in v0.items()},
        }

    # 4. choose on validation only
    chosen = max(candidates, key=lambda w: (results[w]["coverage"]["val"]["fully_rate"], -w))
    for w in CANDIDATES:
        results[w]["within_reader_budget"] = w <= budget

    # 5. write chunks for the chosen window and check invariants on every contract
    chunks = chunks_by_w[chosen]
    n_bad = 0
    with (PROC / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for t in sorted(contexts):
            ctx = contexts[t]
            cs_list = chunks[t]
            for c in cs_list:
                if not (0 < c.char_end - c.char_start and ctx[c.char_start:c.char_end]
                        == chunk_text(ctx, c)):
                    n_bad += 1
                f.write(json.dumps({
                    "chunk_id": f"{t}::{c.index:04d}", "contract_title": t,
                    "chunk_index": c.index, "char_start": c.char_start, "char_end": c.char_end,
                    "n_tokens": c.token_end - c.token_start, "split": split_of[t],
                    "is_first": c.index == 0, "is_last": c.index == len(cs_list) - 1,
                }, ensure_ascii=False) + "\n")
    # coverage invariant: every token is inside some chunk
    uncovered = 0
    for t in contexts:
        starts, ends = token_cache[t]
        cs = chunks[t]
        if not cs:
            uncovered += 1
            continue
        if cs[0].token_start != 0 or cs[-1].token_end != len(starts):
            uncovered += 1
        for a, b in zip(cs, cs[1:]):
            if b.token_start > a.token_end:
                uncovered += 1

    config = {
        "chosen_window": chosen,
        "overlap": OVERLAP,
        "candidates_tested": candidates,
        "candidates_excluded_by_budget": [w for w in CANDIDATES if w > budget],
        "max_question_tokens": max_q,
        "reader_max_seq_len": MAX_SEQ_LEN,
        "reader_chunk_budget": budget,
        "selection_rule": "maximise fully-contained gold-span rate on VALIDATION; ties -> shorter window",
        "invariant_failures": {"text_slices": n_bad, "coverage_gaps": uncovered},
        "results": results,
        "tokenizer": MODEL,
    }
    (CONFIGS / "chunking.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # report
    L = ["# Gate 2 — chunking report", "",
         f"Chosen window: **{chosen} wordpieces**, overlap {OVERLAP} (configs/chunking.json).",
         f"Question budget: longest CUAD question is {max_q} tokens; reader max_seq_len {MAX_SEQ_LEN} "
         f"leaves {budget} tokens for a chunk ([CLS] question [SEP] chunk [SEP]). "
         f"Candidates excluded by the budget: {config['candidates_excluded_by_budget'] or 'none'}.",
         f"Questions longer than {MAX_SEQ_LEN - 3 - 320} tokens rule out a 320 window: "
         + ", ".join(f"{c} ({n})" for c, n in sorted(q_lens.items(), key=lambda x: -x[1])
                     if n > MAX_SEQ_LEN - 3 - 320) + ".",
         "",
         f"Invariants on all {len(contexts)} contracts in the splits for the chosen window "
         "(the D2-dropped duplicate copy is excluded): "
         f"text slices wrong = {n_bad}, coverage gaps = {uncovered}.",
         "",
         "## Candidates (selection on validation only)", "",
         "| Window | Chunks | Chunks/contract min/median/max | Val fully-contained | Train fully-contained | "
         "Test fully-contained (report only) | Val none | V0 val fully |",
         "|---:|---:|---|---:|---:|---:|---:|---:|"]
    for w in CANDIDATES:
        r = results[w]
        c = r["coverage"]
        tag = "" if r["within_reader_budget"] else " (exceeds budget; info only)"
        L.append(f"| {w}{tag} | {r['n_chunks']} | {r['chunks_per_contract_min_median_max']} | "
                 f"{c['val']['fully_rate']} ({c['val']['fully']}/{c['val']['spans']}) | "
                 f"{c['train']['fully_rate']} | {c['test']['fully_rate']} | {c['val']['none']} | "
                 f"{r['v0_fully_rate'].get('val')} |")
    L += ["", "Span counts: " + ", ".join(
        f"{k}: {results[candidates[0]]['coverage'][k]['spans']}" for k in ["train", "val", "test"]),
        "",
        "Spans not fully inside any chunk are either longer than the window or cross a window "
        "edge. The overlap lets most cross-edge spans fit in the next window; the rest are "
        "listed under decision D4.",
        "",
        "Note: test coverage is printed for information. It did not influence the choice."]
    (REPORTS / "chunking_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print(json.dumps({"chosen": chosen, "budget": budget, "max_q": max_q,
                      "val_fully": {w: results[w]["coverage"]["val"]["fully_rate"]
                                    for w in candidates},
                      "invariants": config["invariant_failures"]}, indent=2))
    return 0 if n_bad == 0 and uncovered == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
