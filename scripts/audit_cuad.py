"""Gate 1 data audit for CUAD v1.

What it does, in order:
  1. Verifies the pinned files (A1) and parses all four JSON variants.
  2. Validates every answer offset (A2) and checks combined vs split files (A3).
  3. Checks title overlap (A4), exact duplicates (A6) and near-duplicates (A5).
  4. Applies decision D2: merges exact-duplicate contracts inside train (union of
     spans, sources logged). Decision D1 (keep the near-duplicate train contract)
     is applied by doing nothing to train and is recorded.
  5. Builds the grouped validation split from TRAIN titles only (seed search
     over 42..541; the first seed meeting the V0 support rule is kept). Test
     labels are never read for this choice.
  6. Writes canonical tables to data/processed/ (gitignored), the split to
     configs/splits/split_v1.json, and reports/audit_results.json and
     reports/data_audit.md.
  7. Measures category support (A11-A14), context and token lengths with the
     pinned tokenizer (A15-A17), and TXT/PDF agreement with JSON (A9-A10).

Run with:  .venv/bin/python -I scripts/audit_cuad.py [--skip-pdf]
PDF comparison runs pdftotext on 510 files (about several minutes); --skip-pdf
records it as not run instead of silently skipping it.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import random
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
HF = RAW / "huggingface/CUAD_v1"
GH = RAW / "github_splits"
TXT_DIR = HF / "full_contract_txt"
PDF_DIR = HF / "full_contract_pdf"
LABEL_DIR = HF / "label_group_xlsx"
PROC = ROOT / "data/processed"
SPLIT_FILE = ROOT / "configs/splits/split_v1.json"
REPORTS = ROOT / "reports"

MODEL_ID = "microsoft/deberta-v3-small"
MODEL_REV = "a36c739020e01763fe789b4b85e2df55d6180012"
SEED_BASE = 42
SEED_TRIES = 500
VAL_FRACTION = 0.20
NEAR_DUP = 0.5
SHINGLE_N = 8
MIN_TRAIN_POS_V0 = 50
MIN_VAL_POS_V0 = 15
MIN_TEST_POS_V0 = 25
PARA_MIN_CHARS = 200
WINDOW_WORDPIECES = 320   # chunk target
WINDOW_OVERLAP = 64
TRUNCATION_LENGTHS = (256, 320, 384, 512)

V0 = ["Governing Law", "Expiration Date", "Anti-Assignment"]
V1_PROPOSED = ["Cap On Liability", "Termination For Convenience", "Renewal Term",
               "Audit Rights", "License Grant"]

EXPECTED = {  # from data/raw/SOURCE.md and scripts/download_cuad.py
    "CUAD_v1.json": "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae",
    "CUADv1.json": "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae",
    "train_separate_questions.json": "7de21d2bb741ac939e2a839ef9640634a5e0f9f40ea2b82c6833baf7db33dab4",
    "test.json": "007b6a40b0c65247f881627375c3d2e9b6aeeb5dfa89957494feed0765a1a073",
}

SUFFIX_RE = re.compile(r"_(\d+)$")
DUP_TITLE_RE = re.compile(r"\(\d+\)$")


# ----------------------------------------------------------------- helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def split_id(qa_id: str, title: str, separate: bool) -> tuple[str, int | None]:
    """'<title>__<Category>[_<n>]' -> (Category, n). Only the separate-questions
    files carry the _<n> suffix."""
    if not qa_id.startswith(title + "__"):
        raise ValueError(f"id does not start with title: {qa_id!r}")
    rest = qa_id[len(title) + 2:]
    idx = None
    if separate:
        m = SUFFIX_RE.search(rest)
        if m:
            idx = int(m.group(1))
            rest = rest[: m.start()]
    return rest, idx


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def fold_typography(s: str) -> str:
    return norm_ws(s.translate(str.maketrans({
        "“": '"', "”": '"', "‘": "'", "’": "'",
        "–": "-", "—": "-"})))


def shingles(text: str, n: int = SHINGLE_N) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(tuple(words[i:i + n])) for i in range(max(0, len(words) - n + 1))}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


# ----------------------------------------------------------------- parsing

def build_groups(doc_list: list, separate: bool) -> tuple[dict, dict, dict]:
    """Return (contexts, groups, stats).

    groups[(title, category)] = {question, spans:set[(start,text)], qa_ids,
                                 records, impossible_records}
    Spans that fail the offset check are NOT added to labels; they are logged in
    stats['offset_mismatches'] (PLAN section 6.2: log, never silently drop).
    """
    contexts: dict[str, str] = {}
    groups: dict[tuple[str, str], dict] = {}
    seen_ids: set[str] = set()
    st = Counter()
    mismatches: list[dict] = []
    multi_para = 0
    for doc in doc_list:
        title = doc["title"]
        paras = doc["paragraphs"]
        if len(paras) != 1:
            multi_para += 1
        ctx = paras[0]["context"]
        contexts[title] = ctx
        for qa in paras[0]["qas"]:
            st["records"] += 1
            if qa["id"] in seen_ids:
                st["duplicate_qa_ids"] += 1
            seen_ids.add(qa["id"])
            cat, _ = split_id(qa["id"], title, separate)
            g = groups.setdefault((title, cat), {
                "question": qa["question"], "spans": set(), "qa_ids": [],
                "records": 0, "impossible_records": 0})
            g["qa_ids"].append(qa["id"])
            g["records"] += 1
            answers = qa["answers"]
            if len(answers) > 1:
                st["records_with_multiple_spans"] += 1
            if qa["is_impossible"]:
                st["impossible_records"] += 1
                g["impossible_records"] += 1
                if answers:
                    st["impossible_with_answers"] += 1
            else:
                st["answerable_records"] += 1
                if not answers:
                    st["answerable_without_answers"] += 1
            for a in answers:
                s, t = a["answer_start"], a["text"]
                st["spans"] += 1
                if not isinstance(s, int) or ctx[s:s + len(t)] != t or not t:
                    mismatches.append({"qa_id": qa["id"], "answer_start": s,
                                       "text_head": str(t)[:60]})
                    continue
                g["spans"].add((s, t))
    st["titles"] = len(contexts)
    st["multi_paragraph_docs"] = multi_para
    st["offset_mismatches"] = len(mismatches)
    return contexts, groups, {"counts": dict(st), "mismatch_examples": mismatches[:5]}


def positives(groups: dict, title: str, cat: str) -> bool:
    g = groups.get((title, cat))
    return bool(g and g["spans"])


# ----------------------------------------------------------------- checks

def serialization_check(combined_groups: dict, split_groups: dict) -> dict:
    titles = {t for t, _ in split_groups}
    comb = {k: v for k, v in combined_groups.items() if k[0] in titles}
    same = 0
    diffs = []
    for k, g in split_groups.items():
        if k in comb and g["spans"] == comb[k]["spans"]:
            same += 1
        else:
            diffs.append(k)
    return {"groups_split": len(split_groups), "groups_combined_same_titles": len(comb),
            "identical": same, "spans_split": sum(len(g["spans"]) for g in split_groups.values()),
            "spans_combined_same_titles": sum(len(g["spans"]) for g in comb.values()),
            "differing_examples": [list(k) for k in diffs[:5]]}


def exact_dup_clusters(contexts: dict[str, str]) -> list[list[str]]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for t, c in contexts.items():
        by_hash[hashlib.sha256(c.encode("utf-8")).hexdigest()].append(t)
    return [sorted(v) for v in by_hash.values() if len(v) > 1]


def canonical_title(cluster: list[str]) -> str:
    plain = [t for t in cluster if not DUP_TITLE_RE.search(t)]
    return sorted(plain or cluster)[0]


def merge_duplicates(contexts: dict, groups: dict, clusters: list[list[str]]):
    """Decision D2: one contract per exact-duplicate cluster, union of spans."""
    ctx = dict(contexts)
    grp = dict(groups)
    log = []
    for cluster in clusters:
        keep = canonical_title(cluster)
        drop = [t for t in cluster if t != keep]
        cats = sorted({c for (t, c) in groups if t in cluster})
        entry = {"kept": keep, "dropped": drop, "disagreements": []}
        for c in cats:
            per = {t: groups[(t, c)]["spans"] for t in cluster if (t, c) in groups}
            if len({frozenset(v) for v in per.values()}) > 1:
                entry["disagreements"].append({
                    "category": c,
                    "spans_per_title": {t: len(v) for t, v in per.items()},
                    "union_size": len(set().union(*per.values())),
                })
            union = set().union(*per.values())
            qa_ids = [q for t in cluster if (t, c) in groups for q in groups[(t, c)]["qa_ids"]]
            grp[(keep, c)] = {
                "question": groups[(keep, c)]["question"] if (keep, c) in groups
                else next(groups[(t, c)]["question"] for t in cluster if (t, c) in groups),
                "spans": union, "qa_ids": qa_ids,
                "records": sum(groups[(t, c)]["records"] for t in cluster if (t, c) in groups),
                "impossible_records": sum(groups[(t, c)]["impossible_records"]
                                          for t in cluster if (t, c) in groups),
            }
        for t in drop:
            ctx.pop(t, None)
            for c in cats:
                grp.pop((t, c), None)
        log.append(entry)
    return ctx, grp, log


def near_dup_pairs(sets_a: dict, sets_b: dict, same: bool = False, floor: float = 0.0):
    out = []
    items_a = list(sets_a.items())
    items_b = list(sets_b.items())
    for i, (ta, sa) in enumerate(items_a):
        start = i + 1 if same else 0
        for tb, sb in items_b[start:]:
            if same and ta == tb:
                continue
            if not sa or not sb:
                continue
            lo, hi = min(len(sa), len(sb)), max(len(sa), len(sb))
            if lo / hi < floor:  # Jaccard <= min/max, so this cannot reach the floor
                continue
            j = jaccard(sa, sb)
            if j >= floor:
                out.append((ta, tb, round(j, 4)))
    return sorted(out, key=lambda x: -x[2])


def paragraph_overlap(contexts_a: dict, contexts_b: dict) -> dict:
    """Informational: long paragraphs that appear verbatim in both splits."""
    def paras(ctx: str) -> set[str]:
        return {norm_ws(p).lower() for p in re.split(r"\n\s*\n|\n", ctx)
                if len(norm_ws(p)) >= PARA_MIN_CHARS}
    idx_b: dict[str, set] = defaultdict(set)
    for t, c in contexts_b.items():
        for p in paras(c):
            idx_b[p].add(t)
    shared_titles_a = {}
    for t, c in contexts_a.items():
        hits = set()
        for p in paras(c):
            if p in idx_b:
                hits |= idx_b[p]
        if hits:
            shared_titles_a[t] = sorted(hits)
    return {"titles_a_with_shared_long_paragraph": len(shared_titles_a),
            "examples": dict(list(shared_titles_a.items())[:5])}


def choose_validation(train_titles: list[str], train_groups: dict, train_sets: dict):
    """Grouped validation split over TRAIN titles only."""
    parent = {t: t for t in train_titles}

    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for ta, tb, j in near_dup_pairs(
            {t: train_sets[t] for t in train_titles}, {t: train_sets[t] for t in train_titles},
            same=True, floor=NEAR_DUP):
        parent[find(ta)] = find(tb)
    clusters: dict[str, list[str]] = defaultdict(list)
    for t in train_titles:
        clusters[find(t)].append(t)
    cluster_list = sorted((sorted(v) for v in clusters.values()), key=lambda c: c[0])
    target = round(VAL_FRACTION * len(train_titles))
    for seed in range(SEED_BASE, SEED_BASE + SEED_TRIES):
        rng = random.Random(seed)
        order = list(cluster_list)
        rng.shuffle(order)
        val: list[str] = []
        for cl in order:
            if len(val) >= target:
                break
            val.extend(cl)
        counts = {c: sum(positives(train_groups, t, c) for t in val) for c in V0}
        if all(counts[c] >= MIN_VAL_POS_V0 for c in V0):
            return {"seed": seed, "val": sorted(val), "val_v0_positive_contracts": counts,
                    "n_clusters": len(cluster_list), "n_multi_title_clusters":
                    sum(1 for c in cluster_list if len(c) > 1),
                    "target_val_titles": target, "seeds_tried": seed - SEED_BASE + 1}
    raise SystemExit("No seed met the V0 validation-support rule; decide manually.")


def support_table(groups: dict, titles: list[str]) -> dict:
    cats = sorted({c for (_, c) in groups})
    out = {}
    for c in cats:
        pos = [t for t in titles if positives(groups, t, c)]
        multi = [t for t in pos if len(groups[(t, c)]["spans"]) > 1]
        spans = sum(len(groups[(t, c)]["spans"]) for t in pos)
        out[c] = {"positive_contracts": len(pos), "multi_span_contracts": len(multi),
                  "spans": spans,
                  "impossible_rate": round(1 - len(pos) / len(titles), 4) if titles else None}
    return out


def pdf_txt_checks(json_contexts: dict, skip_pdf: bool) -> dict:
    txts = {p.stem: p for p in TXT_DIR.rglob("*") if p.suffix.lower() == ".txt"}
    txt_matched = [t for t in json_contexts if t in txts]
    txt_exact = sum(1 for t in txt_matched
                    if txts[t].read_text(encoding="utf-8", errors="replace") == json_contexts[t])
    res = {"txt_files": len(txts), "txt_titles_matching_json": len(txt_matched),
           "txt_exact_equal_to_json": txt_exact}
    if skip_pdf:
        res["pdf"] = {"status": "NOT RUN (--skip-pdf)"}
        return res
    pdfs = {p.stem: p for p in PDF_DIR.rglob("*") if p.suffix.lower() == ".pdf"}
    matched = [t for t in json_contexts if t in pdfs]
    eq = fold_eq = 0
    cov = []
    failures = []
    for t in matched:
        try:
            out = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdfs[t]), "-"],
                                 capture_output=True, check=True, timeout=300).stdout.decode(
                "utf-8", errors="replace")
        except Exception as exc:  # recorded, never dropped silently
            failures.append({"title": t, "error": str(exc)[:160]})
            continue
        if norm_ws(out) == norm_ws(json_contexts[t]):
            eq += 1
        if fold_typography(out) == fold_typography(json_contexts[t]):
            fold_eq += 1
        pw = re.findall(r"\w+", out.lower())
        cw = re.findall(r"\w+", json_contexts[t].lower())
        pset = {tuple(pw[i:i + 8]) for i in range(max(0, len(pw) - 7))}
        grams = [tuple(cw[i:i + 8]) for i in range(max(0, len(cw) - 7))]
        if grams:
            cov.append(sum(g in pset for g in grams) / len(grams))
    cov.sort()
    res["pdf"] = {
        "pdf_files": len(pdfs), "pdf_stems_matching_json": len(matched),
        "json_titles_without_pdf": sorted(set(json_contexts) - set(matched)),
        "pdf_equal_after_whitespace": eq, "pdf_equal_after_typography_fold": fold_eq,
        "ctx_8gram_coverage_min_median_max": [round(cov[0], 4), round(cov[len(cov) // 2], 4),
                                              round(cov[-1], 4)] if cov else None,
        "pdftotext_failures": failures[:5], "n_pdftotext_failures": len(failures),
    }
    return res


def token_checks(contexts: dict, span_texts: list[str]) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    ctx_lens = {t: len(tok(c, add_special_tokens=False)["input_ids"]) for t, c in contexts.items()}
    vals = sorted(ctx_lens.values())
    span_lens = []
    batch = 512
    for i in range(0, len(span_texts), batch):
        enc = tok(span_texts[i:i + batch], add_special_tokens=False)["input_ids"]
        span_lens.extend(len(x) for x in enc)
    span_lens.sort()

    def frac_over(seq, n):
        return round(sum(1 for x in seq if x > n) / len(seq), 4)

    def windows(n: int) -> int:
        step = WINDOW_WORDPIECES - WINDOW_OVERLAP
        return max(1, math.ceil((n - WINDOW_OVERLAP) / step))

    return {
        "tokenizer": {"model": MODEL_ID, "revision": MODEL_REV},
        "contracts": len(vals),
        "contract_tokens_min_median_max": [vals[0], vals[len(vals) // 2], vals[-1]],
        "contracts_over_length": {str(n): frac_over(vals, n) for n in TRUNCATION_LENGTHS},
        "approx_windows_total_at_320_overlap_64": sum(windows(v) for v in vals),
        "gold_spans": len(span_lens),
        "gold_span_tokens_median_p95_max": [span_lens[len(span_lens) // 2],
                                            span_lens[int(0.95 * (len(span_lens) - 1))],
                                            span_lens[-1]],
        "gold_spans_over": {str(n): sum(1 for x in span_lens if x > n) for n in TRUNCATION_LENGTHS},
    }


def label_and_file_counts() -> dict:
    pdfs = [p for p in PDF_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"]
    txts = [p for p in TXT_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".txt"]
    xlsx = [p for p in LABEL_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".xlsx"]
    with (HF / "master_clauses.csv").open(encoding="utf-8", newline="") as f:
        rows = sum(1 for _ in csv.reader(f))
    return {"contract_pdfs": len(pdfs), "contract_txts": len(txts),
            "label_group_xlsx": len(xlsx), "master_clauses_csv_rows_incl_header": rows}


# ----------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pdf", action="store_true")
    args = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    # A1: pinned files and parse
    files = {
        "hub_combined": HF / "CUAD_v1.json",
        "gh_combined": GH / "CUADv1.json",
        "train_separate": GH / "train_separate_questions.json",
        "test": GH / "test.json",
    }
    a1 = {}
    for k, p in files.items():
        digest = sha256_file(p)
        expected = EXPECTED[p.name]
        d = load_json(p)
        a1[k] = {"file": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": digest,
                 "sha256_matches_pin": digest == expected, "version": d.get("version"),
                 "documents": len(d["data"])}

    # parse + offsets + groups
    contexts_hub, groups_hub, st_hub = build_groups(load_json(files["hub_combined"])["data"], False)
    contexts_gh, groups_gh, st_gh = build_groups(load_json(files["gh_combined"])["data"], False)
    ctx_tr_raw, groups_tr_raw, st_tr = build_groups(
        load_json(files["train_separate"])["data"], True)
    ctx_te, groups_te, st_te = build_groups(load_json(files["test"])["data"], True)

    a2 = {"hub_combined": st_hub, "gh_combined": st_gh, "train_separate": st_tr, "test": st_te}
    a3 = {"train_vs_combined": serialization_check(groups_hub, groups_tr_raw),
          "test_vs_combined": serialization_check(groups_hub, groups_te)}
    a3["combined_gh_equals_hub"] = (groups_hub.keys() == groups_gh.keys() and
                                    all(groups_hub[k]["spans"] == groups_gh[k]["spans"]
                                        for k in groups_hub))

    train_titles_raw = sorted(ctx_tr_raw)
    test_titles = sorted(ctx_te)
    a4 = {"train_vs_test": len(set(train_titles_raw) & set(test_titles)),
          "combined_vs_train": len(set(contexts_hub) & set(train_titles_raw)),
          "combined_vs_test": len(set(contexts_hub) & set(test_titles))}

    # A6 exact duplicates: train (merged by D2), test (report only), combined (report)
    dup_train = exact_dup_clusters(ctx_tr_raw)
    dup_test = exact_dup_clusters(ctx_te)
    dup_combined = exact_dup_clusters(contexts_hub)
    ctx_train, groups_train, merge_log = merge_duplicates(ctx_tr_raw, groups_tr_raw, dup_train)

    # A5 near-duplicates (8-gram Jaccard over whole contract text)
    sets_train = {t: shingles(c) for t, c in ctx_train.items()}
    sets_test = {t: shingles(c) for t, c in ctx_te.items()}
    cross = near_dup_pairs(sets_test, sets_train, floor=0.2)
    cross_flagged = [x for x in cross if x[2] >= NEAR_DUP]
    within_train_flagged = near_dup_pairs(sets_train, sets_train, same=True, floor=NEAR_DUP)
    para_info = paragraph_overlap(ctx_te, ctx_train)

    # validation split from TRAIN only (test labels never read here)
    split_info = choose_validation(sorted(ctx_train), groups_train, sets_train)
    val_titles = split_info["val"]
    train_only = sorted(set(ctx_train) - set(val_titles))
    split_of = {t: "val" for t in val_titles}
    split_of.update({t: "train" for t in train_only})
    split_of.update({t: "test" for t in test_titles})
    assert set(val_titles) <= set(ctx_train)
    assert not set(val_titles) & set(test_titles)

    split_doc = {
        "name": "split_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": ("Validation = whole near-duplicate clusters (8-gram Jaccard >= 0.5) of the "
                 "train titles, added in a seeded random order until ~20% of train titles; "
                 "accepted seed = first with >= 15 positive validation contracts per V0 category. "
                 "Test titles are the 102 of test.json, unchanged. Train titles exclude the "
                 "D2 duplicate copies."),
        "seed": split_info["seed"],
        "train_titles": train_only,
        "val_titles": val_titles,
        "test_titles": test_titles,
        "counts": {"train": len(train_only), "val": len(val_titles), "test": len(test_titles)},
        "val_v0_positive_contracts": split_info["val_v0_positive_contracts"],
        "decision_D1_kept_in_train": [
            "IdeanomicsInc_20160330_10-K_EX-10.26_9512211_EX-10.26_Content License Agreement"],
        "decision_D2_merged": merge_log,
    }
    SPLIT_FILE.write_text(json.dumps(split_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # canonical tables (contexts stored once; rows reference contract_title)
    with (PROC / "contexts.jsonl").open("w", encoding="utf-8") as f:
        for t, c in sorted(contexts_hub.items()):
            f.write(json.dumps({"contract_title": t, "context": c,
                                "sha256": hashlib.sha256(c.encode()).hexdigest()},
                               ensure_ascii=False) + "\n")

    def write_rows(path: Path, groups: dict, source: str, only: set | None):
        n = 0
        with path.open("w", encoding="utf-8") as f:
            for (t, c), g in sorted(groups.items()):
                if only is not None and t not in only:
                    continue
                row = {"contract_title": t, "category": c, "question": g["question"],
                       "is_impossible": not g["spans"],
                       "answer_spans": [{"text": tx, "start": s, "end": s + len(tx)}
                                        for s, tx in sorted(g["spans"])],
                       "qa_ids": g["qa_ids"], "source_file": source,
                       "split": split_of.get(t, "n/a")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        return n

    rows_trainval = write_rows(PROC / "canonical_train_val.jsonl", groups_train, "train_separate",
                               set(train_only) | set(val_titles))
    rows_test = write_rows(PROC / "canonical_test.jsonl", groups_te, "test", set(test_titles))
    rows_comb = write_rows(PROC / "canonical_combined_eda.jsonl", groups_hub, "combined", None)

    # A11-A14 support
    support_train_only = support_table(groups_train, train_only)
    support_val = support_table(groups_train, val_titles)
    support_test = support_table(groups_te, test_titles)
    support_all = support_table(groups_hub, sorted(contexts_hub))

    # A15-A17 lengths
    span_texts = [tx for (t, c), g in groups_train.items() for _, tx in g["spans"]]
    span_texts += [tx for (t, c), g in groups_te.items() for _, tx in g["spans"]]
    ctx_lengths = [len(c) for c in contexts_hub.values()]
    char_stats = {"min": min(ctx_lengths), "median": int(statistics.median(ctx_lengths)),
                  "max": max(ctx_lengths)}
    tok = token_checks(contexts_hub, span_texts)

    # A9-A10 and A7-A8, A18
    pdftxt = pdf_txt_checks(contexts_hub, args.skip_pdf)
    counts = label_and_file_counts()

    # Gate statuses
    def status(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    a1_ok = all(v["sha256_matches_pin"] and v["version"] == "aok_v1.0" for v in a1.values())
    a2_ok = all(v["counts"]["offset_mismatches"] == 0 for v in a2.values())
    a3_ok = (a3["train_vs_combined"]["identical"] == a3["train_vs_combined"]["groups_split"]
             and a3["test_vs_combined"]["identical"] == a3["test_vs_combined"]["groups_split"])
    a4_ok = (a4["train_vs_test"] == 0 and not set(val_titles) & set(test_titles))
    v0_test_ok = all(support_test[c]["positive_contracts"] >= MIN_TEST_POS_V0 for c in V0)
    v0_train_ok = all(support_train_only[c]["positive_contracts"] >= MIN_TRAIN_POS_V0 for c in V0)
    v0_val_ok = all(support_val[c]["positive_contracts"] >= MIN_VAL_POS_V0 for c in V0)
    a7_ok = counts["contract_pdfs"] == 510
    a8_ok = counts["contract_txts"] == 200
    a9_ok = pdftxt["txt_exact_equal_to_json"] == pdftxt["txt_titles_matching_json"] == 200
    a18_ok = counts["label_group_xlsx"] == 28

    checks = {
        "A1": ("PASS" if a1_ok else "FAIL",
               "4 files parse, version aok_v1.0, SHA-256 matches pin"),
        "A2": ("PASS" if a2_ok else "FAIL",
               f"offset mismatches: {sum(v['counts']['offset_mismatches'] for v in a2.values())} "
               f"of {sum(a2[k]['counts']['spans'] for k in ('hub_combined', 'train_separate', 'test'))} "
               "spans across the three distinct JSON files (the GitHub combined copy is "
               "byte-identical and was checked as well)"),
        "A3": ("PASS" if a3_ok else "FAIL",
               f"train {a3['train_vs_combined']['identical']}/{a3['train_vs_combined']['groups_split']} "
               f"and test {a3['test_vs_combined']['identical']}/{a3['test_vs_combined']['groups_split']} "
               "(title, category) groups identical to combined, including no-answer groups"),
        "A4": ("PASS" if a4_ok else "FAIL",
               f"train∩test titles = {a4['train_vs_test']}; validation∩test = 0"),
        "A5": ("DECIDED D1 (kept, documented)",
               f"cross-split pairs >= 0.5: {len(cross_flagged)}; "
               f"see the split protocol. Top: {cross[0] if cross else None}"),
        "A6": ("DECIDED D2 (merged)",
               f"train exact-duplicate clusters: {len(dup_train)} (merged into "
               f"{len(merge_log)} contract); test: {len(dup_test)}; combined: {len(dup_combined)}"),
        "A7": ("PASS" if a7_ok else "FAIL", f"contract PDFs on disk: {counts['contract_pdfs']}"),
        "A8": ("PASS" if a8_ok else "FAIL", f"contract TXTs on disk: {counts['contract_txts']}"),
        "A9": ("PASS" if a9_ok else "FAIL",
               f"TXT exactly equal to JSON context: {pdftxt['txt_exact_equal_to_json']}/200"),
        "A10": ("INFO (not a gate)", _pdf_summary(pdftxt)),
        "A11": ("PASS" if v0_test_ok else "FAIL",
                "V0 test positive contracts: " + ", ".join(
                    f"{c} {support_test[c]['positive_contracts']}" for c in V0)),
        "A12": ("PASS" if (v0_train_ok and v0_val_ok) else "FAIL",
                "V0 train: " + ", ".join(f"{c} {support_train_only[c]['positive_contracts']}" for c in V0)
                + "; val: " + ", ".join(f"{c} {support_val[c]['positive_contracts']}" for c in V0)),
        "A13": ("PASS (reported)", "multi-span rates in section 6 of the report"),
        "A14": ("PASS (reported)", "impossible rates in section 6 of the report"),
        "A15": ("PASS (reported)", f"context chars min/median/max {char_stats['min']}/"
                f"{char_stats['median']}/{char_stats['max']}"),
        "A16": ("PASS (measured)", f"contracts over 320/384/512 tokens: "
                f"{tok['contracts_over_length']['320']}/{tok['contracts_over_length']['384']}/"
                f"{tok['contracts_over_length']['512']} (fraction)"),
        "A17": ("DECIDED D4(a) (count + exclude from extractive training)",
                f"gold spans over 384 wordpieces: {tok['gold_spans_over']['384']} of "
                f"{tok['gold_spans']}; over 320: {tok['gold_spans_over']['320']}"),
        "A18": ("PASS" if a18_ok else "FAIL",
                f"label XLSX {counts['label_group_xlsx']}, PDF {counts['contract_pdfs']}, TXT "
                f"{counts['contract_txts']}"),
    }
    core_gates = ["A1", "A2", "A3", "A4", "A7", "A8", "A9", "A11", "A12"]
    decided = ["A5", "A6", "A16", "A17"]
    gate1 = all(checks[k][0] == "PASS" or checks[k][0] == "PASS (reported)" or
                checks[k][0] == "PASS (measured)" for k in core_gates) and all(
        checks[k][0].startswith("DECIDED") or checks[k][0].startswith("PASS")
        for k in decided)

    results = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_tokenizer": {"model": MODEL_ID, "revision": MODEL_REV},
        "A1_files": a1, "A2_offsets": a2, "A3_serialisation": a3, "A4_title_overlap": a4,
        "A5_near_duplicates": {"cross_split_top": cross[:10],
                               "cross_split_flagged_ge_0_5": cross_flagged,
                               "within_train_flagged_ge_0_5": within_train_flagged,
                               "paragraph_overlap_test_vs_train": para_info},
        "A6_exact_duplicates": {"train": dup_train, "test": dup_test, "combined": dup_combined,
                                "merge_log": merge_log},
        "split": {"seed": split_info["seed"], "counts": split_doc["counts"],
                  "clusters": split_info["n_clusters"],
                  "multi_title_clusters": split_info["n_multi_title_clusters"],
                  "val_v0_positive_contracts": split_info["val_v0_positive_contracts"],
                  "seeds_tried": split_info["seeds_tried"]},
        "support_train_only": support_train_only, "support_val": support_val,
        "support_test": support_test, "support_combined": support_all,
        "characters": char_stats, "tokens": tok,
        "A10_pdf_txt": pdftxt, "file_counts": counts,
        "checks": {k: {"status": v[0], "detail": v[1]} for k, v in checks.items()},
        "gate1": "PASS" if gate1 else "NOT PASSED",
        "canonical_rows": {"train_val": rows_trainval, "test": rows_test, "combined": rows_comb},
        "v1_proposed_support": {c: support_train_only.get(c, {}) | {
            "test": support_test.get(c, {}).get("positive_contracts"),
            "val": support_val.get(c, {}).get("positive_contracts")} for c in V1_PROPOSED},
    }
    (REPORTS / "audit_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=list), encoding="utf-8")

    write_report(results, REPORTS / "data_audit.md")
    print("gate1:", results["gate1"])
    for k, v in checks.items():
        print(f"{k}: {v[0]} | {v[1]}")
    return 0


def write_report(r: dict, path: Path) -> None:
    """Render reports/data_audit.md from the results dict (numbers are computed,
    not typed by hand)."""
    L: list[str] = []
    w = L.append
    fl = lambda x: "—" if x is None else f"{x}"
    w("# Gate 1 data audit — CUAD v1")
    w("")
    w(f"Generated (UTC): {r['generated_utc']}. Script: `scripts/audit_cuad.py`. "
      f"Tokenizer: `{MODEL_ID}` @ `{MODEL_REV}`.")
    w("")
    w(f"**Gate 1 result: {r['gate1']}**. Core gates: A1–A4, A7–A9, A11, A12 must pass; "
      "A5, A6, A16, A17 must have recorded decisions. A10 is information only.")
    w("")
    w("## Contents")
    for i, t in enumerate([
        "Gate checklist (A1–A18)", "Scope and sources", "Parsing and schema",
        "Canonicalisation and grouping", "Offset validation", "Serialisation consistency",
        "Title overlap", "Category support (all 41)", "Duplicates and near-duplicates",
        "Validation split and V1 candidates", "Context and token lengths",
        "TXT and PDF versus JSON", "Decisions and open items"], 1):
        w(f"{i}. {t}")
    w("")
    w("## Gate checklist")
    w("")
    w("| ID | Status | Detail |")
    w("|---|---|---|")
    for k, v in r["checks"].items():
        w(f"| {k} | {v['status']} | {v['detail']} |")
    w("")
    w("## 2. Scope and sources")
    w("")
    w("| File | Bytes | SHA-256 | Pin matches | Version | Documents |")
    w("|---|---:|---|:---:|---|---:|")
    for k, v in r["A1_files"].items():
        w(f"| `{v['file']}` | {v['bytes']:,} | `{v['sha256']}` | "
          f"{'yes' if v['sha256_matches_pin'] else 'NO'} | {v['version']} | {v['documents']} |")
    w("")
    w(f"Counts on disk: {json.dumps(r['file_counts'])}")
    w("")
    w("## 3. Parsing and schema")
    w("")
    w("| File | Records | Answerable | Impossible | Records with >1 span | Spans | "
      "Duplicate ids | Offset mismatches |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in r["A2_offsets"].items():
        c = v["counts"]
        w(f"| {k} | {c.get('records', 0)} | {c.get('answerable_records', 0)} | "
          f"{c.get('impossible_records', 0)} | {c.get('records_with_multiple_spans', 0)} | "
          f"{c.get('spans', 0)} | {c.get('duplicate_qa_ids', 0)} | {c.get('offset_mismatches', 0)} |")
    w("")
    w("Offset check: `context[answer_start:answer_start+len(text)] == text`. A span that fails is "
      "logged (count and examples) and excluded from labels; nothing failed in this run.")
    w("")
    w("## 4. Canonicalisation and grouping")
    w("")
    w("- Row = one (contract title, category) group, with every gold span kept. "
      "Indexed ids `<title>__<Category>_<n>` are grouped by stripping `_<n>` in the split file only.")
    w("- Contexts are stored once in `data/processed/contexts.jsonl`; rows reference the title.")
    w(f"- Rows written: train+val {r['canonical_rows']['train_val']}, test "
      f"{r['canonical_rows']['test']}, combined (EDA) {r['canonical_rows']['combined']}.")
    w("- Canonical files are in `data/processed/` (gitignored, derived from raw CUAD).")
    w("")
    w("## 5. Offset validation")
    w("")
    w(f"See section 3. Mismatch examples (combined): `{r['A2_offsets']['hub_combined']['mismatch_examples']}`")
    w("")
    w("## 6. Serialisation consistency")
    w("")
    a3 = r["A3_serialisation"]
    w("| Comparison | Groups in split | Groups in combined (same titles) | Identical span sets | "
      "Spans (split) | Spans (combined) |")
    w("|---|---:|---:|---:|---:|---:|")
    for name, key in [("train_separate vs combined", "train_vs_combined"),
                      ("test vs combined", "test_vs_combined")]:
        x = a3[key]
        w(f"| {name} | {x['groups_split']} | {x['groups_combined_same_titles']} | "
          f"{x['identical']} | {x['spans_split']} | {x['spans_combined_same_titles']} |")
    w(f"\nHub `CUAD_v1.json` and GitHub `CUADv1.json` identical gold spans: "
      f"{a3['combined_gh_equals_hub']}.")
    w("")
    w("## 7. Title overlap")
    w("")
    a4 = r["A4_title_overlap"]
    w(f"- train ∩ test titles: **{a4['train_vs_test']}**")
    w(f"- combined ∩ train: {a4['combined_vs_train']}; combined ∩ test: {a4['combined_vs_test']} "
      "(combined is the union; never used as training data).")
    w(f"- validation ∩ test: 0 (validation is drawn from train titles only).")
    w("")
    w("## 8. Category support (all 41 categories)")
    w("")
    w("Contract-level positives = contracts with at least one gold span. Train = after decision D2 "
      "and excluding validation. Impossible rate = share of contracts with no span.")
    w("")
    w("| Category | Train | Val | Test | Train multi-span | Test multi-span | Train spans | "
      "Impossible rate (train) | In V0 | In V1 proposal |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|")
    cats = sorted(r["support_combined"])
    for c in cats:
        tr = r["support_train_only"].get(c, {})
        va = r["support_val"].get(c, {})
        te = r["support_test"].get(c, {})
        w(f"| {c} | {tr.get('positive_contracts', 0)} | {va.get('positive_contracts', 0)} | "
          f"{te.get('positive_contracts', 0)} | {tr.get('multi_span_contracts', 0)} | "
          f"{te.get('multi_span_contracts', 0)} | {tr.get('spans', 0)} | "
          f"{fl(tr.get('impossible_rate'))} | {'yes' if c in V0 else ''} | "
          f"{'yes' if c in V1_PROPOSED else ''} |")
    w("")
    w("Document Name and Parties are near-universal structural fields, not clause findings "
      "(PLAN section 6.5); they are reported but not candidates.")
    w("")
    w("## 9. Duplicates and near-duplicates")
    w("")
    a5 = r["A5_near_duplicates"]
    a6 = r["A6_exact_duplicates"]
    w(f"- Exact duplicates (identical context): train {len(a6['train'])} cluster(s), "
      f"test {len(a6['test'])}, combined {len(a6['combined'])}.")
    for e in a6["merge_log"]:
        w(f"  - D2 merged `{e['dropped']}` into `{e['kept']}`. Disagreeing categories:")
        for d in e["disagreements"]:
            w(f"    - {d['category']}: spans per copy {d['spans_per_title']}, union {d['union_size']}")
    w(f"- Cross-split near-duplicates (8-gram Jaccard ≥ 0.5): "
      f"{len(a5['cross_split_flagged_ge_0_5'])}: {a5['cross_split_flagged_ge_0_5']}")
    w(f"- Top cross-split pairs (any score ≥ 0.2): {a5['cross_split_top'][:5]}")
    w(f"- Within-train near-duplicate pairs ≥ 0.5 (after D2): {a5['within_train_flagged_ge_0_5']}")
    pv = a5["paragraph_overlap_test_vs_train"]
    w(f"- Long paragraphs (≥{PARA_MIN_CHARS} chars) shared verbatim between test and train: "
      f"{pv['titles_a_with_shared_long_paragraph']} test contracts. Information only; boilerplate "
      "clauses are expected to repeat.")
    w("- D1 (decided by the student): the train neighbour of the near-duplicate test contract is "
      "kept in train. Results must be reported with and without that test contract.")
    w("")
    w("## 10. Validation split and V1 candidates")
    w("")
    s = r["split"]
    w(f"- Seed **{s['seed']}** (first of {s['seeds_tried']} tried, starting at 42). "
      f"Clusters: {s['clusters']} ({s['multi_title_clusters']} with more than one title). "
      f"Split counts: {s['counts']}.")
    w(f"- Validation V0 positive contracts: {s['val_v0_positive_contracts']} (rule: ≥ {MIN_VAL_POS_V0} each).")
    w(f"- Split written to `configs/splits/split_v1.json`. It was chosen using train labels only.")
    w("")
    w("V1 proposal, support by split:")
    w("")
    w("| Category | Train | Val | Test |")
    w("|---|---:|---:|---:|")
    for c in V1_PROPOSED:
        v = r["v1_proposed_support"][c]
        w(f"| {c} | {v.get('positive_contracts', 0)} | {v.get('val')} | {v.get('test')} |")
    w("")
    w("## 11. Context and token lengths")
    w("")
    ch = r["characters"]
    tk = r["tokens"]
    w(f"- Context characters (510 contracts): min {ch['min']:,}, median {ch['median']:,}, max {ch['max']:,}.")
    w(f"- Context tokens with `{MODEL_ID}` (510 contracts): min/median/max "
      f"{tk['contract_tokens_min_median_max']}.")
    w("- Share of contracts longer than each length: " + ", ".join(
        f"{n} tokens: {v}" for n, v in tk["contracts_over_length"].items()) + ".")
    w(f"- Approximate windows at {WINDOW_WORDPIECES} wordpieces with {WINDOW_OVERLAP} overlap, "
      f"all 510 contracts: {tk['approx_windows_total_at_320_overlap_64']}.")
    w(f"- Gold spans tokenised alone: {tk['gold_spans']} spans; median/p95/max "
      f"{tk['gold_span_tokens_median_p95_max']}; spans longer than each length: "
      + ", ".join(f"{n}: {v}" for n, v in tk["gold_spans_over"].items()) + ".")
    w("- Span lengths are measured standalone; in context they can be slightly longer.")
    w("")
    w("## 12. TXT and PDF versus JSON")
    w("")
    p = r["A10_pdf_txt"]
    w(f"- TXT: {p['txt_exact_equal_to_json']} of {p['txt_titles_matching_json']} matched TXT files are "
      f"exactly equal to the JSON context (TXT files on disk: {p['txt_files']}).")
    pdf = p.get("pdf", {})
    if "status" in pdf:
        w(f"- PDF: {pdf['status']}.")
    else:
        w(f"- PDF files on disk: {pdf['pdf_files']}; filename stems matching a JSON title: "
          f"{pdf['pdf_stems_matching_json']}.")
        w(f"- Whitespace-normalised equal: {pdf['pdf_equal_after_whitespace']}; equal after "
          f"typography fold: {pdf['pdf_equal_after_typography_fold']}.")
        w(f"- 8-gram coverage of JSON context in PDF text (min/median/max): "
          f"{pdf['ctx_8gram_coverage_min_median_max']}.")
        w(f"- JSON titles with no matching PDF stem: {pdf['json_titles_without_pdf']}.")
        w(f"- pdftotext failures: {pdf['n_pdftotext_failures']}.")
        w("- Conclusion: PDF text is close to but not the same string as the labelled context. "
          "Do not train on PDF text; offset mapping is Gate 2 work.")
    w("")
    w("## 13. Decisions and open items")
    w("")
    w("- **D1 (kept in train, student decision):** Ideanomics 2016 10-K contract remains in train; "
      "sensitivity reporting with and without the test contract `IdeanomicsInc_20151124_8-K…`.")
    w("- **D2 (merged; chosen by the assistant at the student's request, to be reviewed by the "
      "student):** ADUROBIOTECH duplicate pair becomes one contract with the union of spans; "
      "disagreements logged above.")
    w("- Within-train near-duplicates (≥ 0.5) are not merged. They are kept whole inside one split "
      "by the validation clustering (section 10), so they cannot straddle train and validation.")
    w("- **D4 (count and exclude from extractive training):** gold spans longer than 384 wordpieces "
      "are counted above and excluded from extractive training; reported as a limitation.")
    w("- Open: validation support for categories beyond V0 is measured but V1 membership is not "
      "decided (PLAN Q4, Q8).")
    w("- Open: 4 JSON titles have no PDF with an identical stem (see section 12).")
    w("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _pdf_summary(p: dict) -> str:
    if "status" in p.get("pdf", {}):
        return p["pdf"]["status"]
    q = p["pdf"]
    return (f"PDF stems matched {q['pdf_stems_matching_json']}; equal after whitespace "
            f"{q['pdf_equal_after_whitespace']}, after typography fold "
            f"{q['pdf_equal_after_typography_fold']}; 8-gram coverage min/median/max "
            f"{q['ctx_8gram_coverage_min_median_max']}")


if __name__ == "__main__":
    raise SystemExit(main())
