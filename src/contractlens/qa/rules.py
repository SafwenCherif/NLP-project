"""Rules baseline B1 and sentence-span helper.

The patterns were written from general legal phrasing, before any validation
label was viewed. They were checked on TRAIN only (scripts/run_baselines.py
prints train numbers as a development check). They are not tuned on validation.

A match becomes the sentence that contains it, clipped to the allowed window
(the whole contract for B1; one retrieved chunk for B2).
"""

from __future__ import annotations

import re

RULES: dict[str, list[str]] = {
    "Governing Law": [
        r"\bgoverned\s+by\b",
        r"\bgoverning\s+law\b",
        r"\bconstrued\s+(?:in\s+accordance\s+with|under|according\s+to)\b",
        r"\blaws?\s+of\s+the\s+(?:state|commonwealth|republic|province|country|kingdom)\b",
    ],
    "Expiration Date": [
        r"\bexpire[sd]?\s+on\b",
        r"\bexpiration\s+date\b",
        r"\bshall\s+(?:expire|terminate)\s+on\b",
        r"\b(?:initial\s+term|term\s+of\s+this\s+agreement)\b[^.;\n]{0,160}?"
        r"\b(?:expire[sd]?|expiration|ends?)\b",
    ],
    "Anti-Assignment": [
        r"\b(?:not|no|never)\s+(?:be\s+)?(?:assign|transfer)\w*\b",
        r"\b(?:assign|transfer)\w*\b[^.;\n]{0,120}?\bwithout\s+(?:the\s+)?(?:prior\s+)?"
        r"(?:written\s+)?consent\b",
        r"\bassign(?:able|ment)?\b[^.;\n]{0,80}\bconsent\b",
    ],
    # --- extension categories (written from general legal phrasing; checked on TRAIN only) ---
    "Cap On Liability": [
        r"\b(?:total|aggregate|maximum|entire)\s+(?:cumulative\s+)?liability\b",
        r"\bliability\b[^.;\n]{0,160}?\b(?:shall|will|may)\s+not\s+exceed\b",
        r"\bin\s+no\s+event\b[^.;\n]{0,200}?\b(?:exceed|in\s+excess\s+of)\b",
        r"\blimit(?:ed|ation)?\s+of\s+liability\b",
    ],
    "Termination For Convenience": [
        r"\bterminate\b[^.;\n]{0,120}?\b(?:for\s+convenience|without\s+cause|for\s+any\s+reason|for\s+no\s+reason)\b",
        r"\bterminate\b[^.;\n]{0,120}?\bupon\s+(?:\w+\s+){0,3}(?:\(?\d+\)?\s+)?(?:days?|months?)\W{0,3}\s*(?:prior\s+)?(?:written\s+)?notice\b",
        r"\bat\s+any\s+time\b[^.;\n]{0,80}?\bterminate\b",
    ],
    "Renewal Term": [
        r"\bautomatically\s+(?:renew|extend)\w*\b",
        r"\b(?:renew|extend)(?:ed|al)?\b[^.;\n]{0,120}?\b(?:successive|additional|further)\b",
        r"\brenewal\s+terms?\b",
        r"\bsuccessive\s+(?:\w+\s+){0,2}(?:terms?|periods?)\b",
    ],
    "Audit Rights": [
        r"\baudit(?:s|ed|ing)?\b[^.;\n]{0,160}?\b(?:books|records|accounts|facilit\w+|premises)\b",
        r"\b(?:books|records|accounts)\b[^.;\n]{0,160}?\b(?:audit|inspect|examin)\w*\b",
        r"\bright\s+to\s+(?:audit|inspect)\b",
    ],
    "License Grant": [
        r"\bhereby\s+grants?\b",
        r"\bgrants?\s+(?:to\s+)?(?:\w+\s+){0,4}(?:a|an)\s+(?:\w+[\s,-]+){0,6}license\b",
        r"\blicen[sc]e\s+to\s+(?:use|make|sell|distribute|reproduce)\b",
    ],
}

COMPILED = {c: [re.compile(p, re.IGNORECASE) for p in pats] for c, pats in RULES.items()}
BOUNDARY = frozenset(".;\n")
MAX_SPAN_CHARS = 1200
CONTEXT_PAD = 400


def sentence_span(ctx: str, a: int, b: int, lo: int = 0, hi: int | None = None) -> tuple[int, int]:
    """Sentence containing ctx[a:b], clipped to [lo, hi). Returns (start, end)."""
    hi = len(ctx) if hi is None else hi
    s = a
    while s > lo and ctx[s - 1] not in BOUNDARY:
        s -= 1
    e = b
    while e < hi and ctx[e] not in BOUNDARY:
        e += 1
    if e < hi:
        e += 1  # keep the closing boundary character
    while s < e and ctx[s].isspace():
        s += 1
    while e > s and ctx[e - 1].isspace():
        e -= 1
    if e - s > MAX_SPAN_CHARS:  # very long sentence: keep the neighbourhood of the match
        s = max(lo, a - CONTEXT_PAD)
        e = min(hi, b + CONTEXT_PAD)
    return s, e


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(intervals):
        if out and s < out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def rule_spans(ctx: str, category: str, lo: int = 0, hi: int | None = None) -> list[tuple[int, int]]:
    """Rule-matched evidence spans for `category`, restricted to ctx[lo:hi].

    A match counts only if it lies fully inside the window.
    """
    hi = len(ctx) if hi is None else hi
    found = []
    for pat in COMPILED[category]:
        for m in pat.finditer(ctx, lo, hi):
            s, e = sentence_span(ctx, m.start(), m.end(), lo, hi)
            if e > s:
                found.append((s, e))
    return merge_intervals(found)
