"""Build the two small offline web pages the human parts of the vigilance extension need.

  .venv/bin/python -I scripts/prepare_vigilance_material.py cards     # review/edit draft vigilance cards (TRAIN clauses)
  .venv/bin/python -I scripts/prepare_vigilance_material.py eval OUT1.jsonl OUT2.jsonl OUT3.jsonl   # blind scoring sheet (TEST clauses)

Each page is one self-contained HTML file (no server, no network): open it in a browser, work, press "Download JSON",
and send/keep the downloaded file. Progress is also kept in the browser (localStorage) so the page can be closed.
Output goes to data/processed/vigilance/ (ignored by git: it contains contract text).
"""
from __future__ import annotations

import html
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
EVAL_PER_TYPE = 15
OUTD = ROOT / "data/processed/vigilance"

STYLE = """<style>body{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:20px auto;padding:0 12px;color:#1d2330}
.card{border:1px solid #d9dde5;border-radius:8px;padding:12px;margin:14px 0}.clause{white-space:pre-wrap;background:#f6f7f9;padding:8px;border-radius:6px;font-size:13px}
input[type=text],textarea{width:100%;box-sizing:border-box;font:inherit;border:1px solid #c5cad5;border-radius:6px;padding:4px}
.pt{border-left:3px solid #2457c5;padding-left:8px;margin:8px 0}button{font:inherit;padding:5px 12px;border:1px solid #c5cad5;border-radius:6px;background:#fff;cursor:pointer}
.bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #d9dde5}.bad{color:#b3261e}.mut{color:#5b6475;font-size:13px}</style>"""


def cards_page():
    from vigilance_generate import pick_clauses
    from contractlens.vigilance.points import template_points
    clauses = pick_clauses("train")
    items = [{"id": c["id"], "clause_type": c["clause_type"], "title": c["title"], "text": c["text"],
              "points": template_points(c["clause_type"], [c["text"]])["points"], "status": "draft"} for c in clauses]
    page = f"""<!doctype html><meta charset=utf-8><title>Vigilance cards</title>{STYLE}
<div class=bar><b>Vigilance cards (train clauses)</b> &nbsp; <span id=prog class=mut></span> &nbsp; <button onclick=dl()>Download JSON</button></div>
<p class=mut>For each clause: read it, then fix the draft points. A point = what to watch (max 25 words), <b>evidence</b> = words copied EXACTLY from the clause
(red warning if not found), hint = what to check or ask for (max 25 words). Do not write what the law requires. Delete weak points, add missing ones, press
"Done" when the card is good. 40 cards per clause type are the target; 20 are enough for a first run.</p><div id=root></div>
<script>
const KEY="vig_cards_v1"; let D=JSON.parse(localStorage.getItem(KEY)||"null")||{json.dumps(items)};
const E=s=>s.replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
function save(){{localStorage.setItem(KEY,JSON.stringify(D));prog()}}
function prog(){{document.getElementById("prog").textContent=D.filter(c=>c.status==="done").length+" / "+D.length+" done"}}
function render(){{const r=document.getElementById("root");r.innerHTML="";D.forEach((c,i)=>{{const d=document.createElement("div");d.className="card";
 let h="<b>"+E(c.clause_type)+"</b> <span class=mut>"+E(c.id)+" · "+(c.status==="done"?"DONE":"draft")+"</span><div class=clause>"+E(c.text)+"</div>";
 c.points.forEach((p,j)=>{{const bad=!c.text.includes(p.evidence||"");
  h+="<div class=pt>Point<input type=text value=\\""+E(p.point)+"\\" onchange=\\"D["+i+"].points["+j+"].point=this.value;save()\\">"+
  "Evidence (exact quote) "+(bad?"<span class=bad>not found in the clause</span>":"")+"<input type=text value=\\""+E(p.evidence)+"\\" onchange=\\"D["+i+"].points["+j+"].evidence=this.value;save();render()\\">"+
  "Hint<input type=text value=\\""+E(p.hint||"")+"\\" onchange=\\"D["+i+"].points["+j+"].hint=this.value;save()\\"><button onclick=\\"D["+i+"].points.splice("+j+",1);save();render()\\">Delete point</button></div>"}});
 h+="<button onclick=\\"D["+i+"].points.push({{point:'',evidence:'',hint:''}});save();render()\\">Add point</button> <button onclick=\\"D["+i+"].status='done';save();render()\\">Done</button>";
 d.innerHTML=h;r.appendChild(d)}});prog()}}
function dl(){{const ok=D.filter(c=>c.status==="done"&&c.points.every(p=>c.text.includes(p.evidence)&&p.evidence));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(ok,null,1)],{{type:"application/json"}}));a.download="vigilance_cards_done.json";a.click()}}
render();</script>"""
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "cards_review.html").write_text(page)
    print("wrote", OUTD / "cards_review.html", len(items), "cards")


def eval_page(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in (ROOT / p).read_text().splitlines() if l.strip()]
    rng = random.Random(2026)
    sheet, key = [], []
    for r in rows:
        if int(r["id"].rsplit("-", 1)[1]) >= EVAL_PER_TYPE or r["mode"] == "fewshot":   # 15 clauses per type, 3 systems (few-shot is excluded: it is mostly invalid JSON)
            continue
        if r["mode"] != "template" and r["seed"] != 101:     # one sample per clause and system on the sheet; other seeds feed stability
            continue
        sheet.append({"clause_type": r["clause_type"], "text": r["text"], "points": r["accepted_points"]})
        key.append({"mode": r["mode"], "id": r["id"]})
    order = list(range(len(sheet)))
    rng.shuffle(order)
    sheet = [dict(sheet[i], n=k + 1) for k, i in enumerate(order)]
    key = [dict(key[i], n=k + 1) for k, i in enumerate(order)]
    (OUTD / "blind_eval_key.json").write_text(json.dumps(key))      # never shown to annotators
    page = f"""<!doctype html><meta charset=utf-8><title>Blind scoring</title>{STYLE}
<div class=bar><b>Blind scoring</b> &nbsp; Annotator name: <input id=who type=text style="width:160px"> <span id=prog class=mut></span> <button onclick=dl()>Download JSON</button></div>
<p class=mut>Score every item 1 (bad) to 5 (very good) on four questions. <b>Fidelity</b>: do the points say what the clause really says? <b>Relevance</b>: are they the things a reviewer should check?
<b>Actionability</b>: could a reviewer act on the hint? <b>No unfounded legal claims</b>: 5 = no claim about what the law requires or what will happen; 1 = clear unfounded claims.
If an item has no points, score 1 on relevance and actionability, 5 on fidelity and on no unfounded claims. You do not know which system wrote what.</p><div id=root></div>
<script>
const S={json.dumps(sheet)}; const KEY="blind_v1"; let A=JSON.parse(localStorage.getItem(KEY)||"{{}}");
const E=s=>s.replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]));
const Q=[["fid","Fidelity"],["rel","Relevance"],["act","Actionability"],["nolc","No unfounded legal claims"]];
function set(n,q,v){{(A[n]=A[n]||{{}})[q]=v;localStorage.setItem(KEY,JSON.stringify(A));prog()}}
function prog(){{document.getElementById("prog").textContent=S.filter(s=>A[s.n]&&Q.every(q=>A[s.n][q[0]])).length+" / "+S.length+" scored"}}
const r=document.getElementById("root");S.forEach(s=>{{const d=document.createElement("div");d.className="card";
 let h="<b>Item "+s.n+"</b> <span class=mut>"+E(s.clause_type)+"</span><div class=clause>"+E(s.text)+"</div><ol>";
 s.points.forEach(p=>h+="<li>"+E(p.point)+" <i class=mut>(quote: “"+E(p.evidence)+"”)</i><br><span class=mut>Hint: "+E(p.hint||"")+"</span></li>");
 if(!s.points.length)h+="<li class=mut>(no points)</li>"; h+="</ol>";
 Q.forEach(q=>{{h+=q[1]+": ";for(let v=1;v<=5;v++)h+="<label><input type=radio name=r"+s.n+q[0]+" "+((A[s.n]||{{}})[q[0]]===v?"checked":"")+" onclick=\\"set("+s.n+",'"+q[0]+"',"+v+")\\">"+v+"</label> ";h+="<br>"}});
 d.innerHTML=h;r.appendChild(d)}});prog();
function dl(){{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({{annotator:document.getElementById("who").value,scores:A}},null,1)],{{type:"application/json"}}));a.download="blind_scores_"+(document.getElementById("who").value||"annotator")+".json";a.click()}}
</script>"""
    (OUTD / "blind_eval.html").write_text(page)
    print("wrote", OUTD / "blind_eval.html", len(sheet), "items")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("cards", "eval"):
        raise SystemExit(__doc__)
    cards_page() if sys.argv[1] == "cards" else eval_page(sys.argv[2:])
