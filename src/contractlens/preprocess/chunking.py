"""Chunking with character offsets.

The chunker works on token offsets into the RAW contract text, so every chunk is
a slice of the original `context` and every local offset maps back by adding
`char_start`. No text is normalised here.

Window rule:
  * window length `window` tokens, consecutive windows share `overlap` tokens;
  * a window ends at a paragraph break when one falls in its second half
    (the largest acceptable break is used), so clauses are less often cut;
  * coverage is guaranteed: every token belongs to at least one window.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

BLANK_LINE = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True)
class Chunk:
    index: int
    char_start: int   # inclusive, in raw context
    char_end: int     # exclusive, in raw context
    token_start: int  # first token index (inclusive)
    token_end: int    # last token index (exclusive)


def paragraph_break_chars(context: str) -> list[int]:
    """Character index where each new paragraph begins (after a blank line)."""
    return [m.end() for m in BLANK_LINE.finditer(context)]


def token_offsets(tokenizer, text: str) -> tuple[list[int], list[int]]:
    """Token start/end character offsets into `text`, zero-length tokens dropped.

    Requires a fast tokenizer (offset mapping). Special tokens are not added.
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    starts, ends = [], []
    for s, e in enc["offset_mapping"]:
        if e > s:
            starts.append(s)
            ends.append(e)
    return starts, ends


def make_windows(token_starts: list[int], token_ends: list[int], break_chars: list[int],
                 window: int, overlap: int) -> list[Chunk]:
    if window <= 0 or overlap < 0 or overlap >= window // 2:
        raise ValueError("need 0 <= overlap < window/2 so that every window makes progress")
    n = len(token_starts)
    if len(token_ends) != n:
        raise ValueError("token_starts and token_ends differ in length")
    if n == 0:
        return []
    # token index of the first token that starts at or after each paragraph break
    cut_tokens = sorted({bisect.bisect_left(token_starts, b) for b in break_chars})
    chunks: list[Chunk] = []
    s = 0
    while True:
        e = min(s + window, n)
        if e < n:
            lo = s + window // 2
            candidates = [t for t in cut_tokens if lo < t <= e]
            if candidates:
                e = candidates[-1]
        chunks.append(Chunk(index=len(chunks), char_start=token_starts[s],
                            char_end=token_ends[e - 1], token_start=s, token_end=e))
        if e >= n:
            break
        s = max(e - overlap, s + 1)
    return chunks


def chunk_text(context: str, chunk: Chunk) -> str:
    return context[chunk.char_start:chunk.char_end]


def chunk_contract(context: str, tokenizer, window: int, overlap: int) -> list[Chunk]:
    starts, ends = token_offsets(tokenizer, context)
    return make_windows(starts, ends, paragraph_break_chars(context), window, overlap)


def span_containment(chunk_starts: list[int], chunk_ends: list[int],
                     span_start: int, span_end: int) -> tuple[bool, bool]:
    """(fully inside one chunk, overlaps any chunk) for a gold span [start, end).

    `chunk_starts` and `chunk_ends` must be sorted ascending, as produced by
    make_windows (both are monotone because windows only move forward).
    """
    # fully inside: the chunk with the largest start <= span_start must end >= span_end
    i = bisect.bisect_right(chunk_starts, span_start) - 1
    fully = i >= 0 and chunk_ends[i] >= span_end
    # any overlap: the first chunk ending after span_start must start before span_end
    j = bisect.bisect_right(chunk_ends, span_start)
    overlaps = j < len(chunk_ends) and chunk_starts[j] < span_end
    return fully, overlaps


def reader_budget(max_seq_len: int, max_question_tokens: int, special_tokens: int = 3) -> int:
    """Largest chunk length that keeps [CLS] question [SEP] chunk [SEP] within max_seq_len."""
    return max_seq_len - max_question_tokens - special_tokens
