"""Part A1: support counts and span overlap between categories, on TRAIN contracts only.
Answers: are Expiration Date and Renewal Term (and the other new categories) separable by their gold spans?
  .venv/bin/python -I scripts/category_overlap.py  ->  reports/category_overlap_train.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from contractlens.io.loaders import V3, load_split  # noqa: E402

titles, _, _, gold = load_split("train")
pos = {c: {t for t in titles if gold.get((t, c))} for c in V3}
out = {"split": "train", "contracts": len(titles), "positives": {c: len(pos[c]) for c in V3}, "pairs": {}}
for i, a in enumerate(V3):
    for b in V3[i + 1:]:
        both = pos[a] & pos[b]
        ov = n_a = 0
        for t in both:
            for sa in gold[(t, a)]:
                n_a += 1
                ov += any(sa["start"] < sb["end"] and sb["start"] < sa["end"] for sb in gold[(t, b)])
        if ov:
            out["pairs"][f"{a} | {b}"] = {"both_positive_contracts": len(both), "spans_of_first_overlapping_second": ov,
                                           "spans_of_first_in_shared_contracts": n_a}
(ROOT / "reports/category_overlap_train.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
