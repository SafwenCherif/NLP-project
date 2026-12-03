"""Vigilance points for the review app: template method (instant) and the QLoRA adapter (small local LLM, on demand).

The adapter runs on the CPU in fp32 so that it never competes with the clause reader for the 4 GB GPU.
Every result is validated: valid JSON, every quote an exact substring of the evidence span, short, no legal-claim wording.
Decision support only; not legal advice.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from contractlens.vigilance.points import CLAUSES, parse_json_output, template_points, validate_points
from contractlens.vigilance.prompts import CFG, messages

ROOT = Path(__file__).resolve().parents[3]
MAX_CLAUSE_CHARS = 1800          # the adapter was trained on clauses of at most 300 words / 512 tokens
MAX_SPANS = 2


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class VigilanceService:
    def __init__(self):
        self._tok = None
        self._model = None
        self.adapter_cfg = CFG["adapter"]

    # ------------------------------------------------------------ template
    def template(self, clause_type: str, spans: list[str]) -> dict:
        out = template_points(clause_type, spans)
        ok, why = validate_points(out, spans, clause_type)
        return {"method": "template", "points": ok, "rejected": len(why), "seconds": 0.0}

    # ------------------------------------------------------------ adapter
    def adapter_available(self) -> bool:
        return (ROOT / self.adapter_cfg["path"] / "adapter_model.safetensors").exists()

    def _load(self):
        if self._model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        apath = ROOT / self.adapter_cfg["path"]
        if not self.adapter_available():
            raise ValueError("the vigilance adapter is not on this machine: run scripts/fetch_checkpoints.py --config vigilance")
        if _sha(apath / "adapter_model.safetensors") != self.adapter_cfg["sha256"]:
            raise RuntimeError("vigilance adapter hash mismatch")
        L = CFG["llm"]
        self._tok = AutoTokenizer.from_pretrained(L["hub_id"], revision=L["revision"])
        base = AutoModelForCausalLM.from_pretrained(L["hub_id"], revision=L["revision"], dtype=torch.float32)
        self._model = PeftModel.from_pretrained(base, str(apath)).eval()

    def adapter(self, clause_type: str, spans: list[str]) -> dict:
        import torch
        t0 = time.time()
        self._load()
        points, rejected, invalid = [], 0, 0
        for sp in spans[:MAX_SPANS]:
            text = sp if len(sp) <= MAX_CLAUSE_CHARS else sp[:MAX_CLAUSE_CHARS].rsplit(None, 1)[0]   # a prefix keeps quotes exact
            ids = self._tok.apply_chat_template(messages(clause_type, text, 0), add_generation_prompt=True,
                                                return_tensors="pt", return_dict=True)
            with torch.no_grad():
                out = self._model.generate(**ids, max_new_tokens=CFG["max_new_tokens"], do_sample=False,
                                           pad_token_id=self._tok.eos_token_id)
            raw = self._tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            parsed = parse_json_output(raw)
            ok, why = validate_points(parsed, [sp], clause_type)
            invalid += int(parsed is None)
            points += ok
            rejected += len(why)
        seen, uniq = set(), []
        for p in points:
            if p["evidence"] not in seen:
                seen.add(p["evidence"])
                uniq.append(p)
        return {"method": "adapter", "points": uniq[:4], "rejected": rejected, "invalid_json": invalid,
                "seconds": round(time.time() - t0, 1)}

    def run(self, method: str, clause_type: str, spans: list[str]) -> dict:
        if clause_type not in CLAUSES:
            raise ValueError(f"vigilance points exist only for: {', '.join(CLAUSES)}")
        spans = [s for s in spans if isinstance(s, str) and s.strip()]
        if not spans:
            raise ValueError("no evidence text: the finding has no evidence span")
        if sum(len(s) for s in spans) > 40000:
            raise ValueError("evidence too long")
        if method == "template":
            return self.template(clause_type, spans)
        if method == "adapter":
            return self.adapter(clause_type, spans)
        raise ValueError("method must be 'template' or 'adapter'")
