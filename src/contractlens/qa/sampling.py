"""Training-example construction with negative sampling (Gate 5).

Positives: every gold span fully inside a chunk gives one positive feature for each
chunk that fully contains it (a span in the 64-token overlap is seen in both chunks,
as it will be at inference time).
Negatives: chunks that do not overlap ANY gold span of that (contract, category).
A chunk that only partly overlaps a gold span is never used as a negative.
Per category, the number of negatives is `neg_ratio` times the number of positive
chunks. Half are "hard" (BM25 top-ranked non-answer chunks of the same contract) and half
are random non-answer chunks. Only TRAIN contracts may be passed in.
"""

from __future__ import annotations

import random
from collections import defaultdict

from contractlens.qa.features import QAFeature, build_features


def chunk_gold_relations(starts: list[int], ends: list[int], spans: list[dict]):
    """For one (contract, category): which chunks fully contain which gold spans, and which
    chunks overlap any gold span at all.

    Returns (per_chunk_full: {chunk_idx: [span, ...]}, overlapping: set[chunk_idx],
    not_in_any_chunk: int)."""
    per_chunk: dict[int, list[dict]] = defaultdict(list)
    overlapping: set[int] = set()
    lost = 0
    for sp in spans:
        found = False
        for i in range(len(starts)):
            if starts[i] < sp["end"] and sp["start"] < ends[i]:
                overlapping.add(i)
            if starts[i] <= sp["start"] and sp["end"] <= ends[i]:
                per_chunk[i].append(sp)
                found = True
        if not found:
            lost += 1
    return per_chunk, overlapping, lost


def pick_negatives(pool_hard: list, pool_rand: list, n_total: int, rng: random.Random):
    """Half hard, half random (hard fills what random cannot and vice versa)."""
    n_hard = min(len(pool_hard), n_total // 2)
    n_rand = min(len(pool_rand), n_total - n_hard)
    n_hard = min(len(pool_hard), n_total - n_rand)
    hard = rng.sample(pool_hard, n_hard)
    rand = rng.sample(pool_rand, n_rand)
    return hard, rand


def build_train_examples(tokenizer, contexts, chunks, gold, questions, categories, bm25_rank,
                         max_len: int = 384, neg_ratio: int = 3, hard_top: int = 10,
                         seed: int = 42):
    """contexts: title -> text (train only); chunks: title -> sorted chunk rows;
    gold: (title, cat) -> [{'start','end','text'}]; bm25_rank(title, cat) -> chunk indices
    ranked by BM25 (best first). Returns (features, stats)."""
    rng = random.Random(seed)
    feats: list[QAFeature] = []
    stats: dict = {"per_category": {}}
    for cat in categories:
        q = questions[cat]
        pos_feats: list[QAFeature] = []
        hard_pool, rand_pool = [], []
        st = {"gold_spans": 0, "gold_not_in_any_chunk": 0, "positive_chunks": 0,
              "aligned_exact": 0, "aligned_after_strip": 0, "misaligned": 0,
              "chunks_dropped_all_misaligned": 0, "positive_features": 0,
              "negative_pool_hard": 0, "negative_pool_random": 0, "contracts_with_gold": 0}
        for t in sorted(contexts):
            ctx = contexts[t]
            cs = chunks[t]
            starts = [c["char_start"] for c in cs]
            ends = [c["char_end"] for c in cs]
            spans = gold.get((t, cat), [])
            if spans:
                st["contracts_with_gold"] += 1
            st["gold_spans"] += len(spans)
            per_chunk, overlapping, lost = chunk_gold_relations(starts, ends, spans)
            st["gold_not_in_any_chunk"] += lost
            for i, sps in sorted(per_chunk.items()):
                st["positive_chunks"] += 1
                local = [(s["start"] - starts[i], s["end"] - starts[i], s["text"]) for s in sps]
                fs, a = build_features(tokenizer, q, ctx[starts[i]:ends[i]], local, max_len)
                st["aligned_exact"] += a["aligned_exact"]
                st["aligned_after_strip"] += a["aligned_loose"]
                st["misaligned"] += a["misaligned"]
                st["chunks_dropped_all_misaligned"] += a.get("chunk_dropped_all_spans_misaligned", 0)
                pos_feats.extend(f for f in fs if f.positive)
            ranked = bm25_rank(t, cat)
            hard_idx = [i for i in ranked[:hard_top] if i not in overlapping]
            hard_set = set(hard_idx)
            for i in hard_idx:
                hard_pool.append((t, i))
            for i in range(len(cs)):
                if i not in overlapping and i not in hard_set:
                    rand_pool.append((t, i))
        st["positive_features"] = len(pos_feats)
        st["negative_pool_hard"] = len(hard_pool)
        st["negative_pool_random"] = len(rand_pool)
        n_total = neg_ratio * st["positive_chunks"]
        hard, rand = pick_negatives(hard_pool, rand_pool, n_total, rng)
        neg_feats: list[QAFeature] = []
        for t, i in hard + rand:
            c = chunks[t][i]
            fs, _ = build_features(tokenizer, q, contexts[t][c["char_start"]:c["char_end"]], [], max_len)
            neg_feats.extend(fs)
        st["negatives_hard"] = len(hard)
        st["negatives_random"] = len(rand)
        st["negative_features"] = len(neg_feats)
        st["negative_to_positive_chunk_ratio_realised"] = round(
            len(neg_feats) / max(1, st["positive_chunks"]), 3)
        stats["per_category"][cat] = st
        feats.extend(pos_feats)
        feats.extend(neg_feats)
    stats["total_features"] = len(feats)
    stats["total_positive"] = sum(f.positive for f in feats)
    stats["total_negative"] = sum(not f.positive for f in feats)
    return feats, stats
