"""Tests for QA feature construction (src/contractlens/qa/features.py).

Uses the pinned DeBERTa-v3-small tokenizer; skipped if it is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.qa.features import build_features  # noqa: E402

MODEL = "microsoft/deberta-v3-small"
REV = "a36c739020e01763fe789b4b85e2df55d6180012"
Q = "Which state or country's law governs the interpretation of the contract?"
CHUNK = ("ARTICLE 9. This Agreement shall be governed by the laws of the State of New York, "
         "without regard to conflict of law principles. Notices shall be in writing.")


@pytest.fixture(scope="module")
def tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL, revision=REV)
    except Exception as exc:
        pytest.skip(f"pinned tokenizer unavailable: {exc}")


def test_no_answer_points_to_cls(tokenizer):
    feats, st = build_features(tokenizer, Q, CHUNK, [], max_len=384)
    assert len(feats) == 1
    f = feats[0]
    assert not f.positive and f.start == 0 and f.end == 0
    assert st["positive_spans"] == 0


def test_positive_span_decodes_to_gold_text(tokenizer):
    gold_text = "governed by the laws of the State of New York"
    s = CHUNK.index(gold_text)
    feats, st = build_features(tokenizer, Q, CHUNK, [(s, s + len(gold_text), gold_text)], max_len=384)
    assert len(feats) == 1 and feats[0].positive
    f = feats[0]
    s_tok = f.context_offsets[f.start][0]
    e_tok = f.context_offsets[f.end][1]
    decoded = CHUNK[s_tok:e_tok]
    assert decoded.strip() == gold_text
    assert st["misaligned"] == 0


def test_multi_span_gives_one_positive_feature_per_span(tokenizer):
    a = "This Agreement shall be governed by the laws of Ohio."
    b = "Any dispute shall be governed by the laws of Delaware."
    chunk = a + " Other text here. " + b
    golds = [(0, len(a), a), (chunk.index(b), chunk.index(b) + len(b), b)]
    feats, st = build_features(tokenizer, Q, chunk, golds, max_len=384)
    positives = [f for f in feats if f.positive]
    assert len(positives) == 2
    assert st["positive_spans"] == 2
    texts = {f.target_text for f in positives}
    assert texts == {a, b}


def test_misaligned_span_is_not_labelled_as_no_answer(tokenizer):
    # a span that starts inside a word: must not become a 'no answer' example
    chunk = "The Agreement is governed by the laws of Ohio."
    s = chunk.index("overned") + 1  # starts mid-word
    feats, st = build_features(tokenizer, Q, chunk, [(s, s + 10, "x")], max_len=384)
    assert all(f.positive or st.get("chunk_dropped_all_spans_misaligned", 0) == 1 for f in feats)
    assert not any((not f.positive) for f in feats if st["positive_spans"] > 0)


def test_input_layout_is_question_then_chunk(tokenizer):
    feats, _ = build_features(tokenizer, Q, CHUNK, [], max_len=384)
    f = feats[0]
    assert f.input_ids[0] == tokenizer.cls_token_id
    assert f.context_offsets[0] is None  # [CLS] is not a chunk token
    assert any(o is not None for o in f.context_offsets)
    assert len(f.input_ids) <= 384
