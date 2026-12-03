"""Load the processed tables for a given split. The TEST split is only loadable through
`load_split(..., allow_test=True)`, so no development script can read it by accident."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data/processed"
CONFIGS = ROOT / "configs"
V0 = ["Governing Law", "Expiration Date", "Anti-Assignment"]
V1 = ["Cap On Liability", "Termination For Convenience", "Renewal Term", "Audit Rights", "License Grant"]
V3 = V0 + V1
CATSETS = {"v0": V0, "v1": V1, "v3": V3}   # v1 = the five extension categories only (used for their one test run)


def jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_split(name: str, allow_test: bool = False):
    """name in {'train','val','test'}. Returns (titles, contexts, chunks, gold)
    with gold[(title, category)] = [{'start','end','text'}]."""
    if name == "test" and not allow_test:
        raise PermissionError("the test split may only be read by the final frozen run")
    split = json.loads((CONFIGS / "splits/split_v1.json").read_text())
    titles = set(split[f"{name}_titles"])
    contexts = {r["contract_title"]: r["context"] for r in jsonl(PROC / "contexts.jsonl")
                if r["contract_title"] in titles}
    chunks = defaultdict(list)
    for r in jsonl(PROC / "chunks.jsonl"):
        if r["contract_title"] in titles:
            chunks[r["contract_title"]].append(r)
    for t in chunks:
        chunks[t].sort(key=lambda r: r["chunk_index"])
    gold = defaultdict(list)
    table = "canonical_test.jsonl" if name == "test" else "canonical_train_val.jsonl"
    for r in jsonl(PROC / table):
        if r["contract_title"] in titles:
            for s in r["answer_spans"]:
                gold[(r["contract_title"], r["category"])].append(
                    {"start": s["start"], "end": s["end"], "text": s["text"]})
    return sorted(titles), contexts, chunks, gold


def load_questions() -> dict:
    return json.loads((CONFIGS / "categories.json").read_text())["categories"]
