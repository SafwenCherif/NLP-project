"""Tests for rules (B1), BM25 (B2) and metrics. Synthetic inputs only; no data needed."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.evaluate.metrics import (  # noqa: E402
    CatCounts, bootstrap_macro_presence_f1, match_spans, prf, summarise, tally, token_f1,
)
from contractlens.qa.rules import merge_intervals, rule_spans, sentence_span  # noqa: E402
from contractlens.retrieve.bm25 import BM25, tokenize  # noqa: E402


# ---- rules -----------------------------------------------------------------

GL = ("ARTICLE 9. This Agreement shall be governed by the laws of the State of New York, "
      "without regard to conflict of law principles. Notices shall be in writing.")


def test_governing_law_rule_finds_the_sentence():
    spans = rule_spans(GL, "Governing Law")
    assert len(spans) == 1
    s, e = spans[0]
    text = GL[s:e]
    assert text.startswith("This Agreement shall be governed")
    assert text.endswith("principles.")
    assert "Notices" not in text


def test_no_match_gives_no_spans():
    assert rule_spans("The parties agree to meet quarterly.", "Governing Law") == []


def test_anti_assignment_rule():
    text = "Consultant may not assign this Agreement without prior written consent of Company."
    spans = rule_spans(text, "Anti-Assignment")
    assert spans and "assign" in text[spans[0][0]:spans[0][1]]


def test_expiration_rule_requires_date_context():
    assert rule_spans("The Agreement expires on December 31, 2025.", "Expiration Date")
    assert rule_spans("The Company expired its option.", "Expiration Date") == []


def test_rule_window_is_respected():
    # the match lies outside the window [lo, hi): nothing must be returned
    text = "governed by the laws of Ohio. " + "x" * 200
    assert rule_spans(text, "Governing Law", lo=100, hi=len(text)) == []


def test_sentence_span_clipped_to_window():
    text = "First sentence. Second part governed by the laws of Ohio and more. Third."
    a = text.index("governed")
    s, e = sentence_span(text, a, a + 8, lo=text.index("Second"), hi=text.index("Third"))
    assert s >= text.index("Second") and e <= text.index("Third")


def test_merge_intervals_union():
    assert merge_intervals([(5, 10), (0, 3), (8, 12), (20, 25)]) == [(0, 3), (5, 12), (20, 25)]


# ---- BM25 ------------------------------------------------------------------

def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("The Agreement, shall be governed!") == ["agreement", "governed"]


def test_bm25_prefers_the_chunk_with_query_terms():
    docs = [tokenize("general recitals about the business and its history"),
            tokenize("this agreement is governed by the laws of delaware"),
            tokenize("payment terms and invoices")]
    index = BM25(docs)
    q = tokenize("governed by delaware")  # lexical match only; no stemming
    assert index.rank(q, docs, k=1) == [1]


def test_bm25_idf_rare_terms_weigh_more():
    docs = [["common", "rare"], ["common"], ["common"], ["common"]]
    index = BM25(docs)
    assert index.idf["rare"] > index.idf["common"]


def test_bm25_rank_is_deterministic_on_ties():
    docs = [["a"], ["a"], ["b"]]
    index = BM25(docs)
    assert index.rank(["a"], docs, k=2) == [0, 1]


def test_bm25_empty_inputs():
    index = BM25([["x"]])
    assert index.score([], ["x"]) == 0.0
    assert index.score(["x"], []) == 0.0


# ---- metrics ---------------------------------------------------------------

def test_token_f1_values():
    assert token_f1("a b c", "a b c") == 1.0
    assert token_f1("a b", "c d") == 0.0
    assert abs(token_f1("a b c d", "a b") - 2 * 0.5 * 1.0 / 1.5) < 1e-9


def test_match_spans_is_one_to_one():
    matches, f1s = match_spans(["the law of Ohio", "the law of Ohio"], ["the law of Ohio"])
    assert len(matches) == 1 and matches[0] == (0, 0)


def test_match_spans_threshold():
    matches, _ = match_spans(["alpha beta gamma delta"], ["alpha"])
    assert matches == []  # F1 = 2*0.25*1/(1.25) = 0.4 < 0.5


def test_prf_edge_cases():
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)
    p, r, f = prf(2, 2, 2)
    assert (p, r) == (0.5, 0.5) and f == 0.5


def test_tally_and_summary_on_toy_contract():
    ctx = "Governing law: governed by the laws of Ohio. Other text."
    a = ctx.index("governed by")
    b = ctx.index("Ohio.") + len("Ohio.")
    gold = [{"text": ctx[a:b], "start_char": a, "end_char": b}]
    assert gold[0]["text"] == "governed by the laws of Ohio."
    pred = [{"text": ctx[a:b], "start_char": a, "end_char": b}]
    c = CatCounts()
    tally(c, "present", pred, gold, ctx)
    tally(c, "absent", [], [], ctx)
    s = summarise(c)
    assert s["presence"]["tp"] == 1 and s["presence"]["f1"] == 1.0
    assert s["spans"]["matched"] == 1 and s["spans"]["exact_match_among_matched"] == 1.0
    assert s["integrity"]["substring_ok_rate"] == 1.0


def test_integrity_detects_non_substring_span():
    ctx = "The laws of Ohio apply."
    bad = [{"text": "laws of Texas", "start_char": 4, "end_char": 16}]
    c = CatCounts()
    tally(c, "present", bad, [], ctx)
    assert summarise(c)["integrity"]["substring_ok_rate"] == 0.0


def test_bootstrap_is_deterministic_and_bounded():
    per_title = {f"t{i}": {"Governing Law": (1, 0, 0) if i % 2 else (0, 0, 1)} for i in range(10)}
    a = bootstrap_macro_presence_f1(per_title, ["Governing Law"], n=200, seed=0)
    b = bootstrap_macro_presence_f1(per_title, ["Governing Law"], n=200, seed=0)
    assert a == b and 0.0 <= a[0] <= a[1] <= 1.0
