"""Decoding: reader logits -> n-best spans with global character offsets; and the
present / absent / uncertain decision.

Every returned span is a slice of the original contract: text == context[start:end].
Scores are raw logits (start + end). The null score is the [CLS] pair (index 0).
The margin of a span = span score - null score of the SAME chunk; larger = more answer-like.
"""

from __future__ import annotations

import numpy as np


def nbest_spans(start_logits, end_logits, ctx_offsets, chunk_text: str, n_best: int = 5,
                max_tokens: int = 160, top_idx: int = 20):
    """Return (null_score, [(local_start, local_end, score), ...]) for one chunk.
    ctx_offsets: per token (s, e) chunk-local or None (question / special tokens)."""
    s = np.asarray(start_logits, dtype=np.float64)
    e = np.asarray(end_logits, dtype=np.float64)
    null = float(s[0] + e[0])
    valid = [i for i, o in enumerate(ctx_offsets) if o is not None]
    if not valid:
        return null, []
    v = np.array(valid)
    si = v[np.argsort(-s[v])[:top_idx]]
    ei = v[np.argsort(-e[v])[:top_idx]]
    cands = []
    for a in si:
        for b in ei:
            if b < a or b - a + 1 > max_tokens:
                continue
            cands.append((float(s[a] + e[b]), int(a), int(b)))
    cands.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for score, a, b in cands:
        ls, le = ctx_offsets[a][0], ctx_offsets[b][1]
        while ls < le and chunk_text[ls].isspace():
            ls += 1
        while le > ls and chunk_text[le - 1].isspace():
            le -= 1
        if le <= ls or (ls, le) in seen:
            continue
        seen.add((ls, le))
        out.append((ls, le, score))
        if len(out) >= n_best:
            break
    return null, out


def overlap_fraction_of_shorter(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    return inter / min(a[1] - a[0], b[1] - b[0])


def best_margin(cands: list[dict]) -> float | None:
    """cands: [{'null': float, 'spans': [[gs, ge, score], ...]}, ...] for the retrieved chunks.
    Returns the largest span margin, or None if there is no span at all."""
    best = None
    for c in cands:
        for _, _, sc in c["spans"]:
            m = sc - c["null"]
            if best is None or m > best:
                best = m
    return best


def select_spans(cands: list[dict], tau_span: float, n_per_chunk: int, overlap: float = 0.5):
    """The best span always; further spans with margin >= tau_span (at most n_per_chunk per
    chunk); overlapping spans (more than `overlap` of the shorter) are dropped."""
    pool = []
    for c in cands:
        ranked = sorted(c["spans"], key=lambda s: -s[2])[:n_per_chunk]
        for gs, ge, sc in ranked:
            pool.append((sc - c["null"], gs, ge))
    pool.sort(key=lambda x: -x[0])
    kept: list[tuple[float, int, int]] = []
    for m, gs, ge in pool:
        if kept and m < tau_span:
            continue
        if any(overlap_fraction_of_shorter((gs, ge), (k[1], k[2])) > overlap for k in kept):
            continue
        kept.append((m, gs, ge))
    return kept


def decide(margin: float | None, tau: float, band: float) -> str:
    """present if margin >= tau + band; absent if margin <= tau - band; else uncertain."""
    if margin is None:
        return "absent" if band == 0 else "uncertain"
    if margin >= tau + band:
        return "present"
    if margin <= tau - band:
        return "absent"
    return "uncertain"
