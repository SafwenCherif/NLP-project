"""Vigilance points: output contract, automatic validation, and the template baseline (approach a).

A vigilance point is {"point", "evidence", "hint"}. `evidence` must be an exact substring of the evidence
span(s) the classifier produced; a point whose evidence is not found is rejected automatically.
"""

from __future__ import annotations

import json
import re

CLAUSES = ("cap_on_liability", "termination_for_convenience")
MAX_WORDS = 40
LEGAL_CLAIM = re.compile(r"\b(illegal|unlawful|void|unenforceable|violates?|is unconscionable|courts? will|by law you must)\b", re.I)


def validate_points(obj, spans: list[str], clause_type: str) -> tuple[list[dict], list[str]]:
    """Return (accepted_points, rejection_reasons). `obj` is the parsed model output (dict) or None."""
    reasons: list[str] = []
    if not isinstance(obj, dict) or not isinstance(obj.get("points"), list):
        return [], ["not a JSON object with a 'points' list"]
    if obj.get("clause_type") not in (None, clause_type):
        reasons.append("wrong clause_type")
    ok = []
    for i, p in enumerate(obj["points"]):
        if not isinstance(p, dict) or not all(isinstance(p.get(k), str) for k in ("point", "evidence")):
            reasons.append(f"point {i}: missing fields")
            continue
        ev = p["evidence"].strip()
        if not ev or not any(ev in s for s in spans):
            reasons.append(f"point {i}: evidence is not an exact quote of the span")
            continue
        text = p["point"] + " " + str(p.get("hint", ""))
        if len(p["point"].split()) > MAX_WORDS or len(str(p.get("hint", "")).split()) > MAX_WORDS:
            reasons.append(f"point {i}: too long")
            continue
        if LEGAL_CLAIM.search(text):
            reasons.append(f"point {i}: unfounded legal claim wording")
            continue
        ok.append({"point": p["point"].strip(), "evidence": ev, "hint": str(p.get("hint", "")).strip()})
    return ok, reasons


def parse_json_output(text: str):
    """Parse the first JSON object in a model output; None if there is none."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- (a) template baseline
_NUM = r"(?:\d+|[a-z\-]+\s*\(\d+\))"
FEATURES: dict[str, list[tuple[str, str, str, str]]] = {
    # (name, regex, point template, hint) ; the evidence is the regex match itself
    "cap_on_liability": [
        ("amount", r"\$\s?[\d,\.]+(?:\s?(?:million|thousand))?|(?:fees|amounts|charges)\s+(?:paid|payable|received)[^.;]{0,60}",
         "The cap is expressed through this amount or reference.", "Check that the amount or reference period is adequate for the real exposure."),
        ("period", r"(?:preceding|prior to|during)\s+(?:the\s+)?(?:" + _NUM + r"|\w+)[\s-]*(?:\(\d+\)\s*)?(?:months?|years?)",
         "The cap depends on a look-back period.", "Check whether the period is long enough and who chooses its start."),
        ("carve_out", r"(?:except|excluding|other than|notwithstanding|provided,? however)[^.;]{0,120}",
         "Exceptions or carve-outs to the cap are listed.", "Check which losses stay uncapped (confidentiality, IP, indemnity, wilful misconduct)."),
        ("indirect", r"(?:consequential|indirect|incidental|special|punitive|exemplary)\s+damages|loss of (?:profits?|revenue|data)",
         "Some types of loss are excluded.", "Check that the excluded losses are acceptable for this deal."),
        ("one_sided", r"(?:the\s+)?(?:Supplier|Vendor|Licensor|Company|Provider|Consultant|Contractor)\s+(?:shall|will)\s+not\s+be\s+liable[^.;]{0,80}",
         "The limitation seems to protect one party.", "Check whether the other party is protected in the same way."),
        ("claims_time", r"(?:claims?|actions?|proceedings?)\s+(?:must|shall|may)[^.;]{0,60}(?:within|no later than)[^.;]{0,50}",
         "A time limit for bringing claims is set.", "Check that the claim period gives enough time to discover problems."),
    ],
    "termination_for_convenience": [
        ("notice", r"(?:" + _NUM + r"|\w+)[\s-]*(?:\(\d+\)\s*)?(?:calendar\s+|business\s+)?(?:days?|months?)(?:'|’)?\s+(?:prior\s+|advance\s+)?(?:written\s+)?notice",
         "Termination requires a notice period.", "Check that the notice length gives time to replace the service or recover costs."),
        ("who", r"(?:either|any|each)\s+(?:party|Party)\s+(?:may|shall have the right to)\s+terminate|(?:Customer|Client|Licensee|Company|Licensor|Supplier|Distributor|Manufacturer|Agent)\s+may\s+terminate",
         "This names who may terminate.", "Check whether the right is mutual or only for one party."),
        ("for_any_reason", r"(?:for\s+convenience|without\s+cause|for\s+any\s+reason|for\s+no\s+reason|at\s+any\s+time)",
         "Termination does not need a stated cause.", "Check for waiting periods, minimum terms or conditions attached to this right."),
        ("fees", r"(?:termination\s+fee|early\s+termination|pay\s+[^.;]{0,60}terminat\w+|refund[^.;]{0,50}|reimburse[^.;]{0,50})",
         "Money may be due or refunded on termination.", "Check who pays what, and whether prepaid amounts come back."),
        ("timing", r"(?:not\s+(?:earlier|sooner)\s+than|after\s+the\s+(?:first|initial)[^.;]{0,40}|during\s+the\s+initial\s+term|until\s+[^.;]{0,40})",
         "The right can only be used at certain times.", "Check the minimum term or lock-in period."),
    ],
}


def _first_words(text: str, n: int) -> str:
    """First n words, copied from the original text (internal blanks preserved so the quote stays exact)."""
    ms = list(re.finditer(r"\S+", text))
    return text[ms[0].start():ms[min(n, len(ms)) - 1].end()] if ms else ""


def template_points(clause_type: str, spans: list[str], max_points: int = 4) -> dict:
    """Approach (a): hand-written features -> points. Every point quotes the text that triggered it."""
    out = []
    for name, rx, point, hint in FEATURES[clause_type]:
        for s in spans:
            m = re.search(rx, s, re.I)
            if m:
                out.append({"point": point, "evidence": m.group(0).strip(), "hint": hint})
                break
    if not out and spans:
        out.append({"point": "No standard negotiation feature was recognised in this clause.",
                    "evidence": _first_words(spans[0], 25), "hint": "Read the clause fully; consider asking a lawyer."})
    return {"clause_type": clause_type, "points": out[:max_points]}
