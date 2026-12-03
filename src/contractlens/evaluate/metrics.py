"""Evaluation metrics.

Unit of evaluation: (contract, category). Presence is contract-level. Span
metrics match predicted spans one-to-one to gold spans by token F1 (greedy by
descending F1, threshold 0.5). Bootstrap intervals resample CONTRACTS.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass

MATCH_F1 = 0.5
_WORD = re.compile(r"\w+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def token_f1(a: str, b: str) -> float:
    ta, tb = Counter(words(a)), Counter(words(b))
    if not ta or not tb:
        return 0.0
    overlap = sum((ta & tb).values())
    if overlap == 0:
        return 0.0
    p = overlap / sum(ta.values())
    r = overlap / sum(tb.values())
    return 2 * p * r / (p + r)


def normalise_for_exact(text: str) -> str:
    return " ".join(words(text))


def match_spans(pred: list[str], gold: list[str], thr: float = MATCH_F1):
    """Greedy one-to-one matching by descending token F1. Returns (matches, f1s)."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            f = token_f1(p, g)
            if f >= thr:
                pairs.append((f, i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_p, used_g = set(), set()
    matches, f1s = [], []
    for f, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j))
        f1s.append(f)
    return matches, f1s


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


@dataclass
class CatCounts:
    pres_tp: int = 0
    pres_fp: int = 0
    pres_fn: int = 0
    pred_spans: int = 0
    gold_spans: int = 0
    span_matched: int = 0       # matched pairs (F1 >= threshold)
    span_exact: int = 0         # matched pairs with identical normalised text
    span_f1_sum: float = 0.0
    substring_ok: int = 0
    substring_total: int = 0
    dup_spans: int = 0
    abstained: int = 0
    findings: int = 0


def tally(counts: CatCounts, pred_status: str, pred_spans: list[dict],
          gold_spans: list[dict], context: str) -> None:
    gold_present = bool(gold_spans)
    pred_present = pred_status == "present"
    counts.findings += 1
    if pred_status == "uncertain":
        counts.abstained += 1
    if pred_present and gold_present:
        counts.pres_tp += 1
    elif pred_present:
        counts.pres_fp += 1
    elif gold_present:
        counts.pres_fn += 1
    # integrity: every predicted span must be an exact slice of the original text
    seen = set()
    for sp in pred_spans:
        counts.substring_total += 1
        if context[sp["start_char"]:sp["end_char"]] == sp["text"]:
            counts.substring_ok += 1
        key = (sp["start_char"], sp["end_char"])
        if key in seen:
            counts.dup_spans += 1
        seen.add(key)
    counts.pred_spans += len(pred_spans)
    counts.gold_spans += len(gold_spans)
    if pred_spans and gold_spans:
        matches, f1s = match_spans([p["text"] for p in pred_spans],
                                   [g["text"] for g in gold_spans])
        counts.span_matched += len(matches)
        counts.span_f1_sum += sum(f1s)
        for i, j in matches:
            if normalise_for_exact(pred_spans[i]["text"]) == normalise_for_exact(gold_spans[j]["text"]):
                counts.span_exact += 1


def summarise(c: CatCounts) -> dict:
    pp, pr, pf = prf(c.pres_tp, c.pres_fp, c.pres_fn)
    sp = c.span_matched / c.pred_spans if c.pred_spans else 0.0
    sr = c.span_matched / c.gold_spans if c.gold_spans else 0.0
    sf = 2 * sp * sr / (sp + sr) if sp + sr else 0.0
    return {
        "findings": c.findings,
        "presence": {"tp": c.pres_tp, "fp": c.pres_fp, "fn": c.pres_fn,
                     "precision": round(pp, 4), "recall": round(pr, 4), "f1": round(pf, 4)},
        "spans": {"predicted": c.pred_spans, "gold": c.gold_spans, "matched": c.span_matched,
                  "precision": round(sp, 4), "recall": round(sr, 4), "f1": round(sf, 4),
                  "exact_match_among_matched": round(c.span_exact / c.span_matched, 4)
                  if c.span_matched else None,
                  "mean_token_f1_matched": round(c.span_f1_sum / c.span_matched, 4)
                  if c.span_matched else None},
        "integrity": {"substring_ok_rate": round(c.substring_ok / c.substring_total, 4)
                      if c.substring_total else None,
                      "duplicate_span_rate": round(c.dup_spans / c.pred_spans, 4)
                      if c.pred_spans else 0.0,
                      "abstention_rate": round(c.abstained / c.findings, 4) if c.findings else 0.0},
    }


def bootstrap_macro_presence_f1(per_title: dict[str, dict[str, tuple[int, int, int]]],
                                categories: list[str], n: int = 1000, seed: int = 0):
    """95% percentile CI of macro presence F1, resampling contracts with replacement.

    per_title[title][category] = (tp, fp, fn).
    """
    titles = sorted(per_title)
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        sample = rng.choices(titles, k=len(titles))
        f1s = []
        for c in categories:
            tp = fp = fn = 0
            for t in sample:
                a, b, d = per_title[t].get(c, (0, 0, 0))
                tp += a
                fp += b
                fn += d
            f1s.append(prf(tp, fp, fn)[2])
        values.append(sum(f1s) / len(f1s))
    values.sort()
    lo = values[int(0.025 * (n - 1))]
    hi = values[int(0.975 * (n - 1))]
    return round(lo, 4), round(hi, 4)
