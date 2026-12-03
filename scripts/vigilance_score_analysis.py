"""Analyse the blind scores of >= 2 annotators once the pages are filled in.
  .venv/bin/python -I scripts/vigilance_score_analysis.py data/processed/vigilance/blind_eval_key.json scoresA.json scoresB.json [...]
Prints mean score per system and question, and quadratic-weighted Cohen's kappa between each pair of annotators
(per question and overall). Writes reports/vigilance_human_eval.json.
"""
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Q = ["fid", "rel", "act", "nolc"]
key = {k["n"]: k for k in json.loads(Path(sys.argv[1]).read_text())}
ann = [json.loads(Path(p).read_text()) for p in sys.argv[2:]]


def wkappa(a, b, k=5):
    n = len(a)
    O = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x - 1][y - 1] += 1
    ra = [sum(r) for r in O]
    rb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2
    num = sum(w(i, j) * O[i][j] for i in range(k) for j in range(k))
    den = sum(w(i, j) * ra[i] * rb[j] / n for i in range(k) for j in range(k))
    return None if den == 0 else round(1 - num / den, 3)


out = {"means": {}, "kappa": {}}
means = defaultdict(lambda: defaultdict(list))
for A in ann:
    for n, sc in A["scores"].items():
        m = key[int(n)]["mode"]
        for q in Q:
            if q in sc:
                means[m][q].append(sc[q])
out["means"] = {m: {q: round(sum(v) / len(v), 2) for q, v in d.items()} for m, d in means.items()}
for (i, A), (j, B) in itertools.combinations(enumerate(ann), 2):
    common = [n for n in A["scores"] if n in B["scores"] and all(q in A["scores"][n] and q in B["scores"][n] for q in Q)]
    res = {q: wkappa([A["scores"][n][q] for n in common], [B["scores"][n][q] for n in common]) for q in Q}
    res["all"] = wkappa([A["scores"][n][q] for n in common for q in Q], [B["scores"][n][q] for n in common for q in Q])
    out["kappa"][f"{A.get('annotator', i)} vs {B.get('annotator', j)}"] = {"items": len(common), **res}
(ROOT / "reports/vigilance_human_eval.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
