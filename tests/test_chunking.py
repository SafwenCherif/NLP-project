"""Offset and invariant tests for src/contractlens/preprocess/chunking.py.

Synthetic tests need no model and no data. Tokenizer tests use the pinned
DeBERTa-v3-small tokenizer (cached locally after the first download) and are
skipped if it is unavailable.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.preprocess.chunking import (  # noqa: E402
    chunk_contract, chunk_text, make_windows, paragraph_break_chars, reader_budget,
    span_containment, token_offsets,
)

MODEL = "microsoft/deberta-v3-small"
REV = "a36c739020e01763fe789b4b85e2df55d6180012"


def unit_tokens(n: int):
    """n tokens, each one character wide: token i covers [i, i+1)."""
    return list(range(n)), list(range(1, n + 1))


def assert_invariants(chunks, n_tokens: int, window: int, overlap: int):
    assert chunks, "no chunks"
    assert chunks[0].token_start == 0
    assert chunks[-1].token_end == n_tokens, "last window must reach the end"
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.token_start > prev.token_start, "windows must move forward"
        assert cur.token_end > prev.token_end
        assert cur.token_start <= prev.token_end, "no gap between windows"
        assert prev.token_end - cur.token_start >= 1, "consecutive windows must overlap"
    for c in chunks:
        assert 0 < c.token_end - c.token_start <= window
        assert c.char_start < c.char_end
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_budget_formula():
    assert reader_budget(384, 60) == 321
    assert reader_budget(384, 64, 3) == 317


def test_fixed_windows_without_breaks_have_exact_overlap():
    starts, ends = unit_tokens(1000)
    chunks = make_windows(starts, ends, [], window=320, overlap=64)
    assert_invariants(chunks, 1000, 320, 64)
    for prev, cur in zip(chunks, chunks[1:-1]):
        assert prev.token_end - cur.token_start == 64
        assert prev.token_end - prev.token_start == 320


def test_short_text_is_one_chunk():
    starts, ends = unit_tokens(10)
    chunks = make_windows(starts, ends, [], window=320, overlap=64)
    assert len(chunks) == 1 and chunks[0].token_end == 10


def test_empty_text_has_no_chunks():
    assert make_windows([], [], [], window=320, overlap=64) == []


@pytest.mark.parametrize("seed", range(20))
def test_random_break_positions_keep_invariants(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 3000)
    starts, ends = unit_tokens(n)
    breaks = sorted(rng.sample(range(1, n + 1), k=min(n, rng.randint(0, 30))))
    chunks = make_windows(starts, ends, breaks, window=320, overlap=64)
    assert_invariants(chunks, n, 320, 64)


def test_window_ends_at_a_paragraph_break_in_its_second_half():
    starts, ends = unit_tokens(600)
    # paragraph starts at token 250 (second half of a 320 window beginning at 0)
    chunks = make_windows(starts, ends, [250], window=320, overlap=64)
    assert chunks[0].token_end == 250
    assert_invariants(chunks, 600, 320, 64)


def test_break_in_first_half_is_ignored():
    starts, ends = unit_tokens(600)
    chunks = make_windows(starts, ends, [50], window=320, overlap=64)
    assert chunks[0].token_end == 320


def test_largest_break_in_second_half_is_chosen():
    starts, ends = unit_tokens(600)
    chunks = make_windows(starts, ends, [200, 300], window=320, overlap=64)
    assert chunks[0].token_end == 300


def test_char_offsets_match_token_offsets_for_unit_tokens():
    starts, ends = unit_tokens(500)
    chunks = make_windows(starts, ends, [], window=320, overlap=64)
    for c in chunks:
        assert c.char_start == c.token_start
        assert c.char_end == c.token_end


def test_paragraph_break_detection():
    text = "First paragraph.\n\nSecond one.\n  \nThird.\nNot a break."
    breaks = paragraph_break_chars(text)
    assert [text[b:b + 6] for b in breaks] == ["Second", "Third."]


def test_span_containment_cases():
    cs = [0, 100, 200]
    ce = [150, 250, 350]
    assert span_containment(cs, ce, 10, 40) == (True, True)     # inside chunk 0
    assert span_containment(cs, ce, 120, 130) == (True, True)   # inside chunk 1
    assert span_containment(cs, ce, 140, 160) == (True, True)   # inside chunk 1 although near chunk 0's end
    assert span_containment(cs, ce, 90, 200) == (False, True)   # crosses chunk 0 end and chunk 1 start
    assert span_containment(cs, ce, 400, 420) == (False, False) # after the last chunk
    assert span_containment(cs, ce, 0, 350) == (False, True)    # longer than any chunk


def test_span_containment_random_agrees_with_brute_force():
    rng = random.Random(7)
    starts, ends = unit_tokens(2000)
    chunks = make_windows(starts, ends, sorted(rng.sample(range(1, 2000), 40)), 320, 64)
    cs = [c.char_start for c in chunks]
    ce = [c.char_end for c in chunks]
    for _ in range(500):
        a = rng.randint(0, 1990)
        b = rng.randint(a + 1, min(2000, a + 400))
        brute_full = any(c.char_start <= a and c.char_end >= b for c in chunks)
        brute_any = any(c.char_start < b and c.char_end > a for c in chunks)
        assert span_containment(cs, ce, a, b) == (brute_full, brute_any)


def test_invalid_parameters_rejected():
    starts, ends = unit_tokens(100)
    with pytest.raises(ValueError):
        make_windows(starts, ends, [], window=64, overlap=40)  # overlap >= window/2
    with pytest.raises(ValueError):
        make_windows(starts, ends[:-1], [], window=64, overlap=8)


# ---- tokenizer-backed tests -------------------------------------------------

@pytest.fixture(scope="module")
def tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL, revision=REV)
    except Exception as exc:  # no network and no cache
        pytest.skip(f"pinned tokenizer unavailable: {exc}")


def test_real_tokenizer_offsets_are_inside_raw_text(tokenizer):
    text = "This Agreement is governed by the laws of  the State of New York.\n\n" \
           "Either party may terminate on  thirty (30) days' notice.\n\n" + "Lorem ipsum dolor. " * 200
    starts, ends = token_offsets(tokenizer, text)
    assert len(starts) == len(ends) > 100
    assert all(0 <= s < e <= len(text) for s, e in zip(starts, ends))
    assert all(a <= b for a, b in zip(starts, starts[1:]))


def test_real_tokenizer_chunks_are_raw_slices(tokenizer):
    text = ("Clause number one says something about governing law and the state of Delaware. " * 40
            + "\n\n" + "Clause two concerns assignment; no assignment without consent. " * 60)
    chunks = chunk_contract(text, tokenizer, window=320, overlap=64)
    assert len(chunks) >= 2
    starts, ends = token_offsets(tokenizer, text)
    assert_invariants(chunks, len(starts), 320, 64)
    for c in chunks:
        assert text[c.char_start:c.char_end] == chunk_text(text, c)


def test_real_contracts_from_disk_satisfy_invariants(tokenizer):
    path = ROOT / "data/processed/contexts.jsonl"
    if not path.exists():
        pytest.skip("run scripts/audit_cuad.py first")
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            rows.append(json.loads(line))
            if len(rows) >= 8:
                break
    for row in rows:
        ctx = row["context"]
        starts, ends = token_offsets(tokenizer, ctx)
        chunks = make_windows(starts, ends, paragraph_break_chars(ctx), 320, 64)
        assert_invariants(chunks, len(starts), 320, 64)
        for c in chunks:
            assert ctx[c.char_start:c.char_end] == chunk_text(ctx, c)
