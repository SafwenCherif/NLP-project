"""Word-level alignment of two renderings of the same document (for example the CUAD JSON text and the text
extracted from the CUAD PDF). Used to MEASURE how close PDF extraction is to the labelled text and to carry
offsets from one text to the other for DISPLAY. It is never used to create training labels.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

_WORD = re.compile(r"\S+")
_NORM = re.compile(r"\W+", re.UNICODE)


def words(text: str) -> tuple[list[str], list[int], list[int]]:
    """Normalised words (case-folded, punctuation removed; words that become empty are dropped) with the
    character start/end of each word in `text`."""
    norm, starts, ends = [], [], []
    for m in _WORD.finditer(text):
        n = _NORM.sub("", m.group().lower())
        if n:
            norm.append(n)
            starts.append(m.start())
            ends.append(m.end())
    return norm, starts, ends


@dataclass
class Alignment:
    a_starts: list[int]
    a_ends: list[int]
    b_starts: list[int]
    b_ends: list[int]
    a_to_b: list[int]            # index of the matched word in b, or -1
    n_a: int
    n_b: int
    matched: int

    @property
    def rate_a(self) -> float:
        return self.matched / self.n_a if self.n_a else 0.0

    @property
    def rate_b(self) -> float:
        return self.matched / self.n_b if self.n_b else 0.0

    def map_span(self, s: int, e: int, min_coverage: float = 0.8, max_stretch: float = 1.5):
        """Map the span [s, e) of text A to text B. Returns (start_b, end_b, coverage, reliable).
        coverage = share of the words of the span that have a match; reliable needs coverage >= min_coverage
        and a matched region of B that is not much longer than the span (no jump over a gap)."""
        import bisect
        i0 = bisect.bisect_left(self.a_starts, s)
        i1 = bisect.bisect_left(self.a_starts, e)
        idx = list(range(i0, i1))
        if not idx:
            return None, None, 0.0, False
        hit = [self.a_to_b[i] for i in idx if self.a_to_b[i] >= 0]
        cov = len(hit) / len(idx)
        if not hit:
            return None, None, 0.0, False
        lo, hi = min(hit), max(hit)
        reliable = cov >= min_coverage and (hi - lo + 1) <= max_stretch * len(idx) + 5
        return self.b_starts[lo], self.b_ends[hi], round(cov, 4), reliable


def align(a_text: str, b_text: str) -> Alignment:
    aw, a_s, a_e = words(a_text)
    bw, b_s, b_e = words(b_text)
    a_to_b = [-1] * len(aw)
    matched = 0
    sm = difflib.SequenceMatcher(None, aw, bw, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            a_to_b[blk.a + k] = blk.b + k
        matched += blk.size
    return Alignment(a_s, a_e, b_s, b_e, a_to_b, len(aw), len(bw), matched)
