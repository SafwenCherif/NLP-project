"""Extractive-QA features: (question, chunk) -> input ids and start/end labels.

Conventions:
  * input = [CLS] question [SEP] chunk [SEP]; the chunk is a raw slice of the contract;
  * no answer in the chunk -> start = end = 0 (the [CLS] index, SQuAD-v2 style);
  * each gold span fully inside the chunk gives one POSITIVE feature, so multi-span
    categories keep every span (no first-span-only shortcut);
  * a span is labelled only if the decoded token span equals the gold text after
    stripping surrounding whitespace (SentencePiece tokens may carry a leading space);
    any other span is counted as misaligned and NOT labelled, never silently moved.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QAFeature:
    input_ids: list[int]
    attention_mask: list[int]
    token_type_ids: list[int] | None
    start: int
    end: int
    positive: bool
    context_offsets: list[tuple[int, int] | None]  # per token: chunk-local (s, e) or None
    target_text: str | None                        # gold text this feature points at


def encode_pair(tokenizer, question: str, chunk: str, max_len: int):
    enc = tokenizer(question, chunk, truncation="only_second", max_length=max_len,
                    return_offsets_mapping=True)
    seq_ids = enc.sequence_ids()
    offs = enc["offset_mapping"]
    ctx_offsets = [(s, e) if seq_ids[i] == 1 else None for i, (s, e) in enumerate(offs)]
    return enc, ctx_offsets


def build_features(tokenizer, question: str, chunk: str, gold_local: list[tuple[int, int, str]],
                   max_len: int = 384) -> tuple[list[QAFeature], dict]:
    """gold_local: list of (local_start, local_end, text) fully inside `chunk`.

    Returns (features, stats). stats counts alignment outcomes so the caller can report them.
    """
    enc, ctx_offsets = encode_pair(tokenizer, question, chunk, max_len)
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    ttype = enc.get("token_type_ids")
    stats = {"positive_spans": len(gold_local), "aligned_exact": 0, "aligned_loose": 0,
             "misaligned": 0, "truncated_outside_window": 0}
    feats: list[QAFeature] = []
    ctx_idx = [i for i, o in enumerate(ctx_offsets) if o is not None]
    if not ctx_idx:
        raise ValueError("no chunk tokens survived truncation")
    if ctx_idx[-1] + 1 < len(ids) - 1:  # the chunk was cut before its end
        stats["truncated_outside_window"] += 1

    for s, e, text in gold_local:
        st = en = None
        for i in ctx_idx:
            os_, oe = ctx_offsets[i]
            if st is None and oe > s:
                st = i
            if os_ < e:
                en = i
        if st is None or en is None or en < st:
            stats["misaligned"] += 1
            continue
        s_tok = ctx_offsets[st][0]
        e_tok = ctx_offsets[en][1]
        decoded = chunk[s_tok:e_tok]
        if s_tok == s and e_tok == e:
            stats["aligned_exact"] += 1
        elif decoded.strip() == text.strip():
            stats["aligned_loose"] += 1  # differs only by surrounding whitespace (SentencePiece)
        else:
            stats["misaligned"] += 1  # decoded span differs from gold: not labelled
            continue
        feats.append(QAFeature(ids, mask, ttype, st, en, True, ctx_offsets, text))

    if not feats and not gold_local:
        feats.append(QAFeature(ids, mask, ttype, 0, 0, False, ctx_offsets, None))  # true no-answer
    elif not feats:
        stats["chunk_dropped_all_spans_misaligned"] = 1  # never label as no-answer
    return feats, stats
