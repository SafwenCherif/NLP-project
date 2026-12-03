"""Automatic metrics for the vigilance outputs (all approaches): valid-JSON rate, exact-citation rate, points per clause,
share of clauses with at least one accepted point, rejection reasons, and stability over sampling seeds
(mean Jaccard overlap of the cited quotes between two seeds for the same clause).
  .venv/bin/python -I scripts/vigilance_metrics.py data/processed/vigilance/out_*.jsonl  ->  reports/vigilance_auto_metrics.json
"""
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
res = {}
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    mode = rows[0]["mode"]
    n = len(rows)
    valid = sum(isinstance(r["parsed"], dict) and isinstance(r["parsed"].get("points"), list) for r in rows)
    tot = sum(len(r["parsed"]["points"]) for r in rows if isinstance(r["parsed"], dict) and isinstance(r["parsed"].get("points"), list))
    acc = sum(len(r["accepted_points"]) for r in rows)
    why = Counter(w.split(": ", 1)[-1] for r in rows for w in r["rejections"])
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append({p["evidence"] for p in r["accepted_points"]})
    jac = []
    for sets in by.values():
        for a, b in itertools.combinations(sets, 2):
            if a or b:
                jac.append(len(a & b) / len(a | b))
    res[mode] = {"outputs": n, "valid_json_rate": round(valid / n, 3), "points_proposed": tot, "points_accepted": acc,
                 "exact_citation_rate_of_points": round(acc / tot, 3) if tot else None,
                 "accepted_points_per_output": round(acc / n, 2),
                 "outputs_with_at_least_one_accepted_point": round(sum(bool(r["accepted_points"]) for r in rows) / n, 3),
                 "seed_stability_jaccard_of_quotes": round(sum(jac) / len(jac), 3) if jac else None,
                 "rejection_reasons": dict(why.most_common())}
(ROOT / "reports/vigilance_auto_metrics.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
