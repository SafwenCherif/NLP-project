"""Session-0 inspection of the CUAD v1 JSON files (read-only).

Purpose: produce the observed numbers quoted in the data notes and write
them to reports/session0_inspection.json. This is NOT the Gate 1 audit
(scripts/audit_cuad.py, next session). It only verifies schema, counts,
offsets, title overlap, category support and TXT-vs-JSON for the sample.

Run with:  .venv/bin/python -I scripts/inspect_cuad_session0.py
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "data/raw/huggingface/CUAD_v1"
GH = ROOT / "data/raw/github_splits"
TXT_DIR = ROOT / "data/raw/huggingface/CUAD_v1/full_contract_txt"
PDF_DIR = ROOT / "data/raw/huggingface/CUAD_v1/full_contract_pdf"
OUT = ROOT / "reports/session0_inspection.json"

SUFFIX_RE = re.compile(r"_(\d+)$")
V0 = ["Governing Law", "Expiration Date", "Anti-Assignment"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_id(qa_id: str, title: str, separate: bool):
    """Return (category, index) from '<title>__<Category>[_<n>]'."""
    assert qa_id.startswith(title + "__"), (qa_id, title)
    rest = qa_id[len(title) + 2 :]
    index = None
    if separate:
        m = SUFFIX_RE.search(rest)
        if m:
            index = int(m.group(1))
            rest = rest[: m.start()]
    return rest, index


def load(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def analyse_file(path: Path, separate: bool) -> dict:
    d = load(path)
    docs = d["data"]
    titles = [doc["title"] for doc in docs]
    n_paras = Counter(len(doc["paragraphs"]) for doc in docs)
    qa_total = 0
    answerable = 0
    impossible = 0
    multi_answer_qas = 0
    max_answers = 0
    ids_seen = set()
    dup_ids = 0
    mismatches = []
    impossible_with_answers = 0
    answerable_no_answers = 0
    categories = set()
    # (title, category) -> list of answers across indexed QAs
    groups = defaultdict(list)
    group_impossible = defaultdict(bool)
    ctx_lengths = []
    for doc in docs:
        for para in doc["paragraphs"]:
            ctx = para["context"]
            ctx_lengths.append(len(ctx))
            for qa in para["qas"]:
                qa_total += 1
                if qa["id"] in ids_seen:
                    dup_ids += 1
                ids_seen.add(qa["id"])
                cat, idx = parse_id(qa["id"], doc["title"], separate)
                categories.add(cat)
                answers = qa["answers"]
                imp = bool(qa["is_impossible"])
                if imp:
                    impossible += 1
                    if answers:
                        impossible_with_answers += 1
                else:
                    if answers:
                        answerable += 1
                    else:
                        answerable_no_answers += 1
                max_answers = max(max_answers, len(answers))
                if len(answers) > 1:
                    multi_answer_qas += 1
                for a in answers:
                    t, s = a["text"], a["answer_start"]
                    if not isinstance(s, int) or ctx[s : s + len(t)] != t:
                        mismatches.append(
                            {"id": qa["id"], "answer_start": s, "text": t[:80]}
                        )
                    groups[(doc["title"], cat)].append((s, t))
                if imp or not answers:
                    group_impossible[(doc["title"], cat)] = True
    # contract-level positive sets
    positives = defaultdict(set)
    for (title, cat), spans in groups.items():
        if spans:
            positives[cat].add(title)
    span_counts = Counter(len(v) for v in groups.values())
    multi_span_groups = sum(1 for v in groups.values() if len(v) > 1)
    return {
        "file": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "version": d.get("version"),
        "n_documents": len(docs),
        "n_unique_titles": len(set(titles)),
        "paragraphs_per_doc": dict(n_paras),
        "n_qa_records": qa_total,
        "n_distinct_qa_ids": len(ids_seen),
        "duplicate_qa_ids": dup_ids,
        "n_answerable_records": answerable,
        "n_answerable_records_without_answers": answerable_no_answers,
        "n_impossible_records": impossible,
        "n_impossible_with_answers": impossible_with_answers,
        "n_records_with_multiple_answers": multi_answer_qas,
        "max_answers_in_one_record": max_answers,
        "n_categories_parsed": len(categories),
        "n_title_category_groups": len(groups),
        "n_groups_with_multiple_gold_spans": multi_span_groups,
        "gold_span_count_histogram_per_group": dict(sorted(span_counts.items())),
        "n_offset_checked_spans": sum(len(v) for v in groups.values()),
        "n_offset_mismatches": len(mismatches),
        "offset_mismatch_examples": mismatches[:5],
        "context_chars_min_median_max": [
            min(ctx_lengths),
            sorted(ctx_lengths)[len(ctx_lengths) // 2],
            max(ctx_lengths),
        ],
        "_positives_by_category": {k: sorted(v) for k, v in positives.items()},
        "_titles": titles,
        "_categories": sorted(categories),
    }


def strip_internal(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if not k.startswith("_")}


def overlap(a: set, b: set) -> int:
    return len(a & b)


def shingles(text: str, n: int = 8) -> set:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def cross_split_near_duplicates(train_docs: dict, test_docs: dict, threshold=0.5):
    """Max 8-gram Jaccard between each test contract and any train contract."""
    train_sh = {t: shingles(c) for t, c in train_docs.items()}
    results = []
    for t, c in test_docs.items():
        s = shingles(c)
        best_title, best = None, 0.0
        for tt, ts in train_sh.items():
            if not s or not ts:
                continue
            j = len(s & ts) / len(s | ts)
            if j > best:
                best_title, best = tt, j
        results.append({"test_title": t, "max_jaccard_train": round(best, 4),
                        "nearest_train_title": best_title})
    flagged = [r for r in results if r["max_jaccard_train"] >= threshold]
    return {
        "threshold": threshold,
        "n_test_contracts_checked": len(results),
        "n_test_contracts_with_train_neighbour_ge_threshold": len(flagged),
        "top5": sorted(results, key=lambda r: -r["max_jaccard_train"])[:5],
    }


def txt_vs_json(json_docs: dict) -> dict:
    txts = sorted(TXT_DIR.rglob("*.txt"))
    stems = {p.stem: p for p in txts}
    matched = [t for t in json_docs if t in stems]
    exact = norm = 0
    ratios = []
    samples = []
    for title in matched:
        raw = stems[title].read_text(encoding="utf-8", errors="replace")
        ctx = json_docs[title]
        if raw == ctx:
            exact += 1
        if re.sub(r"\s+", " ", raw).strip() == re.sub(r"\s+", " ", ctx).strip():
            norm += 1
        r = difflib.SequenceMatcher(None, re.sub(r"\s+", " ", raw)[:20000],
                                    re.sub(r"\s+", " ", ctx)[:20000],
                                    autojunk=False).ratio()
        ratios.append(r)
    ratios.sort()
    return {
        "n_txt_files": len(txts),
        "n_txt_titles_matching_json_title": len(matched),
        "n_txt_unmatched_to_json": len(txts) - len(matched),
        "n_exact_equal_to_json_context": exact,
        "n_equal_after_whitespace_normalisation": norm,
        "similarity_first20k_chars_min_median_max": [
            round(ratios[0], 4) if ratios else None,
            round(ratios[len(ratios) // 2], 4) if ratios else None,
            round(ratios[-1], 4) if ratios else None,
        ],
        "n_pdf_files_on_disk_full_contract_pdf": sum(
            1 for p in PDF_DIR.rglob("*") if p.suffix.lower() == ".pdf"
        ),
    }


def pdf_vs_json(json_docs: dict) -> dict:
    """Whitespace-normalised comparison of pdftotext output with JSON context.

    Diagnostic only: shows how close PDF text is to the labelled context.
    Offsets from the JSON are NOT transferred to PDF text by this check.
    """
    import subprocess

    pdfs = sorted(p for p in PDF_DIR.rglob("*") if p.suffix.lower() == ".pdf")
    by_stem = {p.stem: p for p in pdfs}
    matched = [t for t in json_docs if t in by_stem]
    norm_equal = 0
    fold_equal = 0
    coverage = []
    failures = []
    n = lambda s: re.sub(r"\s+", " ", s).strip()

    def fold(s: str) -> str:
        # typographic quotes/dashes -> ASCII (the JSON uses ASCII quotes)
        table = str.maketrans({"“": '"', "”": '"', "‘": "'",
                               "’": "'", "–": "-", "—": "-"})
        return n(s.translate(table))

    for title in matched:
        try:
            out = subprocess.run(
                ["pdftotext", "-enc", "UTF-8", str(by_stem[title]), "-"],
                capture_output=True, check=True, timeout=120,
            ).stdout.decode("utf-8", errors="replace")
        except Exception as exc:  # record, never silently drop
            failures.append({"title": title, "error": str(exc)[:200]})
            continue
        a, b = n(out), n(json_docs[title])
        if a == b:
            norm_equal += 1
        if fold(out) == fold(json_docs[title]):
            fold_equal += 1
        wp = re.findall(r"\w+", out.lower())
        wc = re.findall(r"\w+", json_docs[title].lower())
        pset = {tuple(wp[i : i + 8]) for i in range(max(0, len(wp) - 7))}
        sh = [tuple(wc[i : i + 8]) for i in range(max(0, len(wc) - 7))]
        if sh:
            coverage.append(sum(s in pset for s in sh) / len(sh))
    coverage.sort()
    return {
        "n_pdf_files_on_disk": len(pdfs),
        "n_pdf_stems_matching_json_title": len(matched),
        "n_json_titles_without_pdf": len(json_docs) - len(matched),
        "n_pdf_text_equal_to_json_context_after_whitespace_norm": norm_equal,
        "n_pdf_text_equal_after_whitespace_and_quote_dash_fold": fold_equal,
        "ctx_8gram_coverage_in_pdf_text_min_median_max": [
            round(coverage[0], 4) if coverage else None,
            round(coverage[len(coverage) // 2], 4) if coverage else None,
            round(coverage[-1], 4) if coverage else None,
        ],
        "n_pdftotext_failures": len(failures),
        "pdftotext_failure_examples": failures[:5],
    }


def serialization_consistency() -> dict:
    """Do the combined file and the separate-questions files carry identical
    gold spans per (title, category)? Compares sets of (text, answer_start)."""

    def grouped(path: Path, separate: bool):
        out = defaultdict(set)
        for doc in load(path)["data"]:
            for qa in doc["paragraphs"][0]["qas"]:
                cat, _ = parse_id(qa["id"], doc["title"], separate)
                for a in qa["answers"]:
                    out[(doc["title"], cat)].add((a["text"], a["answer_start"]))
        return out

    comb = grouped(HF / "CUAD_v1.json", False)
    res = {}
    for name, path, sep in [
        ("train", GH / "train_separate_questions.json", True),
        ("test", GH / "test.json", False),
    ]:
        part = grouped(path, sep)
        titles = {t for t, _ in part}
        comb_part = {k: v for k, v in comb.items() if k[0] in titles}
        res[name] = {
            "groups_in_split_file": len(part),
            "groups_in_combined_for_same_titles": len(comb_part),
            "groups_with_identical_span_sets": sum(
                1 for k in part if k in comb_part and part[k] == comb_part[k]
            ),
            "spans_in_split_file": sum(len(v) for v in part.values()),
            "spans_in_combined_for_same_titles": sum(len(v) for v in comb_part.values()),
        }
    return res


def master_clauses_summary(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return {"file": str(path.relative_to(ROOT)), "n_rows_including_header": len(rows),
            "header_first_12": rows[0][:12] if rows else []}


def main() -> int:
    files = {
        "hf_CUAD_v1.json": (HF / "CUAD_v1.json", False),
        "gh_CUADv1.json": (GH / "CUADv1.json", False),
        "gh_train_separate_questions.json": (GH / "train_separate_questions.json", True),
        "gh_test.json": (GH / "test.json", True),
    }
    summaries = {}
    for name, (path, sep) in files.items():
        if not path.exists():
            print("MISSING", path, file=sys.stderr)
            return 2
        summaries[name] = analyse_file(path, sep)

    train_t = set(summaries["gh_train_separate_questions.json"]["_titles"])
    test_t = set(summaries["gh_test.json"]["_titles"])
    comb_t = set(summaries["hf_CUAD_v1.json"]["_titles"])
    overlap_report = {
        "train_vs_test_title_overlap": overlap(train_t, test_t),
        "combined_vs_train_overlap": overlap(comb_t, train_t),
        "combined_vs_test_overlap": overlap(comb_t, test_t),
        "combined_titles": len(comb_t),
        "hf_combined_equals_github_combined_titles": comb_t
        == set(summaries["gh_CUADv1.json"]["_titles"]),
        "hf_and_github_combined_sha256_equal": summaries["hf_CUAD_v1.json"]["sha256"]
        == summaries["gh_CUADv1.json"]["sha256"],
    }

    # category support: contracts with >=1 gold span, per split
    cats_all = set(summaries["hf_CUAD_v1.json"]["_categories"])
    support = {}
    for cat in sorted(cats_all):
        tr = set(summaries["gh_train_separate_questions.json"]["_positives_by_category"].get(cat, []))
        te = set(summaries["gh_test.json"]["_positives_by_category"].get(cat, []))
        support[cat] = {"train_positive_contracts": len(tr), "test_positive_contracts": len(te)}

    # near-duplicates (train vs test) using the JSON contexts
    def ctx_by_title(path, separate):
        d = load(path)
        return {doc["title"]: doc["paragraphs"][0]["context"] for doc in d["data"]}

    train_ctx = ctx_by_title(GH / "train_separate_questions.json", True)
    test_ctx = ctx_by_title(GH / "test.json", True)
    neardup = cross_split_near_duplicates(train_ctx, test_ctx)

    # exact context duplicates within the combined file
    comb_ctx = ctx_by_title(HF / "CUAD_v1.json", False)
    norm_hash = defaultdict(list)
    for t, c in comb_ctx.items():
        norm_hash[hashlib.sha256(re.sub(r"\s+", " ", c.lower()).strip().encode()).hexdigest()].append(t)
    exact_dup_groups = [v for v in norm_hash.values() if len(v) > 1]

    tx = txt_vs_json(comb_ctx)
    pdfc = pdf_vs_json(comb_ctx)
    consist = serialization_consistency()
    mc = master_clauses_summary(HF / "master_clauses.csv")

    report = {
        "generated_by": "scripts/inspect_cuad_session0.py",
        "files": {k: strip_internal(v) for k, v in summaries.items()},
        "title_overlap": overlap_report,
        "category_support_v0_and_candidates": {c: support[c] for c in support},
        "v0_categories": V0,
        "near_duplicates_test_vs_train_8gram_jaccard": neardup,
        "exact_normalised_context_duplicate_groups_in_combined": exact_dup_groups,
        "txt_vs_json_combined_context": tx,
        "pdf_vs_json_combined_context": pdfc,
        "serialization_consistency_combined_vs_split_files": consist,
        "master_clauses_csv": mc,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}")
    print(json.dumps({k: report[k] for k in ["title_overlap", "v0_categories"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
