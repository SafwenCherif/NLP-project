"""Vigilance points for the review app: template method (instant) and the QLoRA adapter (small local LLM, on demand).

On a CUDA machine the adapter runs on the GPU in 4-bit (as trained) after the clause readers are parked on the CPU for the duration of the call (they come back afterwards); without a GPU, or if that fails, it runs on the CPU in fp32.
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
        self._verified = False
        self.last_gpu_error = None
        self.adapter_cfg = CFG["adapter"]

    # ------------------------------------------------------------ template
    def template(self, clause_type: str, spans: list[str]) -> dict:
        out = template_points(clause_type, spans)
        ok, why = validate_points(out, spans, clause_type)
        return {"method": "template", "points": ok, "rejected": len(why), "seconds": 0.0}

    # ------------------------------------------------------------ adapter
    def adapter_available(self) -> bool:
        return (ROOT / self.adapter_cfg["path"] / "adapter_model.safetensors").exists()

    def _gen(self, model, tok, clause_type: str, spans: list[str]) -> dict:
        import torch
        dev = next(model.parameters()).device
        points, rejected, invalid = [], 0, 0
        for sp in spans[:MAX_SPANS]:
            text = sp if len(sp) <= MAX_CLAUSE_CHARS else sp[:MAX_CLAUSE_CHARS].rsplit(None, 1)[0]   # a prefix keeps quotes exact
            ids = tok.apply_chat_template(messages(clause_type, text, 0), add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to(dev)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=CFG["max_new_tokens"], do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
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
        return {"points": uniq[:4], "rejected": rejected, "invalid_json": invalid}

    def _check_adapter(self) -> Path:
        apath = ROOT / self.adapter_cfg["path"]
        if not self.adapter_available():
            raise ValueError("the vigilance adapter is not on this machine: run scripts/fetch_checkpoints.py --config vigilance")
        if not self._verified:
            if _sha(apath / "adapter_model.safetensors") != self.adapter_cfg["sha256"]:
                raise RuntimeError("vigilance adapter hash mismatch")
            self._verified = True
        return apath

    def _adapter_gpu(self, clause_type: str, spans: list[str], analyzer) -> dict:
        """4-bit base + adapter on the GPU (the way it was trained). The clause readers are parked on the CPU meanwhile."""
        import gc

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        apath = self._check_adapter()
        L = CFG["llm"]
        analyzer.park()
        model = None
        try:
            tok = AutoTokenizer.from_pretrained(L["hub_id"], revision=L["revision"])
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True)
            base = AutoModelForCausalLM.from_pretrained(L["hub_id"], revision=L["revision"], quantization_config=q, device_map={"": 0})
            model = PeftModel.from_pretrained(base, str(apath)).eval()
            return self._gen(model, tok, clause_type, spans)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            analyzer.unpark()

    def _adapter_cpu(self, clause_type: str, spans: list[str]) -> dict:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        apath = self._check_adapter()
        if self._model is None:
            L = CFG["llm"]
            self._tok = AutoTokenizer.from_pretrained(L["hub_id"], revision=L["revision"])
            base = AutoModelForCausalLM.from_pretrained(L["hub_id"], revision=L["revision"], dtype=torch.float32)
            self._model = PeftModel.from_pretrained(base, str(apath)).eval()
        return self._gen(self._model, self._tok, clause_type, spans)

    def adapter(self, clause_type: str, spans: list[str], analyzer=None) -> dict:
        t0 = time.time()
        device = "cpu"
        res = None
        if analyzer is not None and analyzer.dev.type == "cuda":
            try:
                res, device = self._adapter_gpu(clause_type, spans, analyzer), "gpu"
            except Exception as e:  # noqa: BLE001 - e.g. out of memory: fall back to the CPU path instead of failing
                self.last_gpu_error = f"{type(e).__name__}: {str(e)[:120]}"
        if res is None:
            res = self._adapter_cpu(clause_type, spans)
        return {"method": "adapter", "device": device, **res, "seconds": round(time.time() - t0, 1)}

    def run(self, method: str, clause_type: str, spans: list[str], analyzer=None) -> dict:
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
            return self.adapter(clause_type, spans, analyzer)
        raise ValueError("method must be 'template' or 'adapter'")
