import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import random

from contractlens.qa.decode import best_margin, decide, nbest_spans, select_spans
from contractlens.qa.sampling import chunk_gold_relations, pick_negatives


def test_gold_relations_full_partial_lost():
    starts, ends = [0, 50, 100], [60, 110, 160]
    spans = [{"start": 52, "end": 58}, {"start": 55, "end": 70}, {"start": 500, "end": 510}]
    per, ov, lost = chunk_gold_relations(starts, ends, spans)
    assert sorted(per) == [0, 1]           # first span is in chunks 0 and 1 (overlap)
    assert per[1] == [spans[0], spans[1]] and per[0] == [spans[0]]
    assert ov == {0, 1}                    # partial overlap with chunk 0 counts as overlapping
    assert lost == 1


def test_pick_negatives_ratio_and_disjoint():
    rng = random.Random(0)
    hard, rand = pick_negatives(list(range(10)), list(range(100, 200)), 20, rng)
    assert len(hard) == 10 and len(rand) == 10
    hard, rand = pick_negatives(list(range(3)), list(range(100, 200)), 20, rng)
    assert len(hard) == 3 and len(rand) == 17


def test_nbest_maps_to_trimmed_slice_and_null():
    text = "Hello world, this is law."
    offs = [None, None, (0, 5), (5, 11), (11, 12), (12, 17), None]
    s = [9.0, 0, 3, 1, 0, 0, 0]
    e = [9.0, 0, 0, 5, 0, 0, 0]
    null, spans = nbest_spans(s, e, offs, text, n_best=3)
    assert null == 18.0
    a, b, sc = spans[0]
    assert text[a:b] == "Hello world" and sc == 8.0   # leading/trailing blanks never included
    assert all(not text[x:y].startswith(" ") for x, y, _ in spans)


def test_decide_and_select():
    assert decide(2.0, 0.0, 1.0) == "present"
    assert decide(-2.0, 0.0, 1.0) == "absent"
    assert decide(0.5, 0.0, 1.0) == "uncertain"
    assert decide(0.1, 0.0, 0.0) == "present"
    cands = [{"null": 0.0, "spans": [[0, 10, 5.0], [2, 9, 4.0], [30, 40, 3.0]]},
             {"null": 1.0, "spans": [[1, 10, 4.5]]}]
    assert best_margin(cands) == 5.0
    kept = select_spans(cands, tau_span=2.0, n_per_chunk=3)
    assert [(g, h) for _, g, h in kept] == [(0, 10), (30, 40)]   # overlaps dropped
    only_best = select_spans(cands, tau_span=99.0, n_per_chunk=3)
    assert len(only_best) == 1                                    # best span is always kept
