"""BM25 passage retrieval (baseline B2).

IDF statistics are fitted on TRAIN chunks only. The score of a
chunk is computed with those statistics; the query is the exact CUAD question.
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = frozenset("""
a an and are as at be been by for from has have had in into is it its of on or
that the this these those to was were will with shall may any such under which
their there they them his her than then also not no
""".split())
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        total = sum(len(d) for d in docs)
        self.avgdl = total / self.n_docs if self.n_docs else 0.0
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = self.n_docs
        self.idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: list[str], doc: list[str]) -> float:
        if not doc or not query or self.avgdl == 0:
            return 0.0
        tf = Counter(doc)
        dl = len(doc)
        norm = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
        s = 0.0
        for q in set(query):
            f = tf.get(q, 0)
            if f:
                s += self.idf.get(q, 0.0) * f * (self.k1 + 1.0) / (f + norm)
        return s

    def rank(self, query: list[str], docs: list[list[str]], k: int) -> list[int]:
        """Indices of the top-k documents (ties broken by lower index)."""
        scores = [self.score(query, d) for d in docs]
        order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))
        return order[:k]
