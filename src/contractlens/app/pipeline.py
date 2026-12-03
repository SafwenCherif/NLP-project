"""Inference pipeline for the local app: raw text -> validated findings.

Uses only the frozen configuration (configs/final_config.json) and local files. Contract text
stays in memory and is never written or logged.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # after the first download the app never touches the network

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()  # the loader's UNEXPECTED/MISSING report is expected

from contractlens.export.records import CLAUSE_IDS, CLAUSE_NAMES, validate_record
from contractlens.io.loaders import PROC, jsonl, load_questions, load_split
from contractlens.preprocess.chunking import make_windows, paragraph_break_chars, token_offsets
from contractlens.qa.decode import best_margin, decide, nbest_spans, select_spans
from contractlens.qa.features import encode_pair
from contractlens.retrieve.bm25 import BM25, tokenize

ROOT = Path(__file__).resolve().parents[3]
MAX_CHARS = 2_000_000
STOP = {"the", "and", "of", "to", "in", "shall", "this", "agreement", "party", "that"}


class Analyzer:
    def __init__(self, device: str | None = None, verify_checkpoint: bool = True,
                 config_path: str | None = None):
        if config_path is None:  # default: the newest frozen config present (v3, else v2, else v1)
            config_path = next(c for c in ("configs/final_config_v3.json", "configs/final_config_v2.json",
                                           "configs/final_config.json") if (ROOT / c).exists())
        self.config_path = config_path
        raw = json.loads((ROOT / config_path).read_text())
        claimed = raw.pop("config_sha256")
        if hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != claimed:
            raise RuntimeError(f"{config_path} does not match its hash")
        self.cfg, self.cfg_hash = raw, claimed
        self.cats = list(raw["categories"])
        r = raw["reader"]
        cks = r.get("checkpoints") or [{"path": r["checkpoint"], "sha256": r["checkpoint_sha256"]}]
        if verify_checkpoint:
            for c in cks:
                h = hashlib.sha256()
                with (ROOT / c["path"]).open("rb") as f:
                    for b in iter(lambda: f.read(1 << 22), b""):
                        h.update(b)
                if h.hexdigest() != c["sha256"]:
                    raise RuntimeError(f"checkpoint hash mismatch: {c['path']}")
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(r["hub_id"], revision=r["revision"])
        self.models = []
        for c in cks:  # several checkpoints = logit-averaging ensemble
            m = AutoModelForQuestionAnswering.from_pretrained(r["hub_id"], revision=r["revision"],
                                                              dtype=torch.float32)
            m.load_state_dict(torch.load(ROOT / c["path"], map_location="cpu"))
            self.models.append(m.to(self.dev).eval())
        self.questions = load_questions()
        titles, ctxs, chunks, _ = load_split("train")
        self.bm25 = BM25([tokenize(ctxs[t][c["char_start"]:c["char_end"]]) for t in titles for c in chunks[t]])
        self.calib = json.loads((ROOT / raw.get("calibration_file", "configs/calibration.json")).read_text())["per_category"]
        self.D = raw["decoding"]
        self.band = raw["uncertain_band"]["half_width_logits"]
        self.ks = raw["retrieval"]["k_per_category"]

    # ------------------------------------------------ temporary GPU hand-over (used by the vigilance adapter)
    def park(self):
        """Move the reader models to the CPU to free the GPU. Callers must hold the app lock; analysis must not run meanwhile."""
        if self.dev.type == "cuda":
            for m in self.models:
                m.to("cpu")
            torch.cuda.empty_cache()

    def unpark(self):
        if self.dev.type == "cuda":
            for m in self.models:
                m.to(self.dev)

    # ---------------------------------------------------------------- helpers
    def _chunks(self, text: str):
        starts, ends = token_offsets(self.tok, text)
        if not starts:
            return []
        ch = make_windows(starts, ends, paragraph_break_chars(text), window=256, overlap=64)
        return [(c.char_start, c.char_end) for c in ch]

    def _read(self, question: str, chunk_text: str):
        enc, offs = encode_pair(self.tok, question, chunk_text, 384)
        return enc["input_ids"], offs

    def _confidence(self, cat: str, margin: float | None, status: str):
        if margin is None:
            p = 0.0
        else:
            a = self.calib[cat]["slope_a"]
            z = max(-30.0, min(30.0, a * (margin - self.D["tau_present_per_category"][cat])))
            p = 1 / (1 + math.exp(-z))
        p = min(0.98, max(0.02, p))  # never claim certainty (Governing Law is separable on validation)
        conf = p if status == "present" else (1 - p if status == "absent" else max(p, 1 - p))
        return round(conf, 3), round(p, 3)

    # ---------------------------------------------------------------- main
    def analyze(self, text: str, categories: list[str] | None = None, label: str = "pasted text") -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty text")
        if len(text) > MAX_CHARS:
            raise ValueError(f"text longer than {MAX_CHARS} characters")
        cats = [CLAUSE_NAMES.get(c, c) for c in (categories or self.cats)]   # accept snake_case ids or CUAD names
        bad = [c for c in cats if c not in self.cats]
        if bad:
            raise ValueError(f"unsupported categories: {bad}")
        t0 = time.time()
        warnings = []
        words = re.findall(r"[a-z]+", text[:20000].lower())
        if words and sum(w in STOP for w in words) / len(words) < 0.08:
            warnings.append("The text does not look like English contract prose; results may be unreliable.")
        spans = self._chunks(text)
        if not spans:
            raise ValueError("no tokens found in text")
        chunk_texts = [text[a:b] for a, b in spans]
        ctoks = [tokenize(c) for c in chunk_texts]
        findings = []
        for cat in cats:
            q = self.questions[cat]
            k = self.ks[cat]
            top = self.bm25.rank(tokenize(q), ctoks, k)
            cands = []
            batch = []
            for i in top:
                ids, offs = self._read(q, chunk_texts[i])
                batch.append((i, ids, offs))
            for bi in range(0, len(batch), 16):
                part = batch[bi:bi + 16]
                n = max(len(x[1]) for x in part)
                ids = torch.full((len(part), n), self.tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(part), n), dtype=torch.long)
                for r, (_, x, _) in enumerate(part):
                    ids[r, :len(x)] = torch.tensor(x)
                    mask[r, :len(x)] = 1
                with torch.no_grad():
                    sl = el = 0
                    for model in self.models:
                        if self.dev.type == "cuda":
                            with torch.autocast("cuda", dtype=torch.float16):
                                o = model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev))
                        else:
                            o = model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev))
                        sl = sl + o.start_logits.float() / len(self.models)
                        el = el + o.end_logits.float() / len(self.models)
                sl, el = sl.cpu().numpy(), el.cpu().numpy()
                for r, (i, x, offs) in enumerate(part):
                    null, sp = nbest_spans(sl[r, :len(x)], el[r, :len(x)], offs, chunk_texts[i],
                                           D_NBEST, D_MAXTOK)
                    cs = spans[i][0]
                    cands.append({"null": null, "spans": [[cs + a, cs + b, s] for a, b, s in sp]})
            m = best_margin(cands)
            status = decide(m, self.D["tau_present_per_category"][cat], self.band)
            kept = select_spans(cands, self.D["tau_span_per_category"][cat],
                                self.D["spans_per_chunk_per_category"][cat]) if m is not None else []
            ev = [{"text": text[a:b], "start_char": a, "end_char": b} for _, a, b in kept]
            if status == "absent":
                ev = []
            conf, p = self._confidence(cat, m, status)
            findings.append({"clause_type": CLAUSE_IDS[cat], "clause_label": cat, "status": status, "evidence_spans": ev,
                             "confidence": conf, "review_required": status == "uncertain" or conf < 0.9,
                             "probability_present": p, "best_margin": None if m is None else round(m, 2),
                             "candidate_span": ({"text": text[kept[0][1]:kept[0][2]], "start_char": kept[0][1],
                                                 "end_char": kept[0][2]} if kept and status == "absent" else None),
                             "chunks_read": len(top)})
        rec = {"contract_title": label,
               "findings": findings,
               "warnings": warnings,
               "metadata": {"tool": "ContractLens decision-support prototype (not legal advice)",
                            "config_sha256": self.cfg_hash, "reader": self.cfg["reader"]["revision"], "ensemble_size": len(self.models),
                            "n_chunks": len(spans), "n_characters": len(text),
                            "seconds": round(time.time() - t0, 1),
                            "contract_text_stored": False}}
        validate_record(rec, text)
        return rec


D_NBEST = 5
D_MAXTOK = 160
