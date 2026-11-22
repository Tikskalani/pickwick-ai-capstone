"""A small web page and JSON API for trying the triage model in a browser.

  GET  /              the page
  POST /api/classify  {"text": "..."} -> verdict
  GET  /api/health    model mode and thresholds
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .model import Triage

app = FastAPI(title="Pickwick AI emergency triage", version="1.0.0")


@lru_cache(maxsize=1)
def triage() -> Triage:
    return Triage()


class Sentence(BaseModel):
    text: str = Field(min_length=1, max_length=500)


@app.get("/api/health")
def health() -> dict:
    t = triage()
    return {"ok": True, "mode": t.mode, "thresholds": t.card["thresholds"]}


@app.post("/api/classify")
def classify(body: Sentence) -> dict:
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="empty sentence")
    return triage().classify(body.text).as_dict()


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pickwick AI · Emergency triage</title>
<style>
:root{--ink:#0e1116;--page:#f4f5f1;--pilot:#2a3ff5;--muted:#5b6472;--line:#d9dcd3}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 Calibri,"Segoe UI",system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:40px 16px}h1{font-size:32px;margin:0 0 4px}p.lead{color:var(--muted);margin:0 0 24px}
form{display:flex;gap:8px;flex-wrap:wrap}input{flex:1 1 320px;font:inherit;padding:12px 14px;border:1px solid var(--line);border-radius:8px;background:#fff}
button{font:inherit;font-weight:700;padding:12px 18px;border:0;border-radius:8px;background:var(--pilot);color:#fff;cursor:pointer}
.chips{margin:14px 0 24px;display:flex;gap:8px;flex-wrap:wrap}.chips button{background:#fff;color:var(--ink);border:1px solid var(--line);font-weight:400;padding:6px 12px}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:20px;display:none}
.tier{display:inline-block;font-weight:700;padding:4px 12px;border-radius:999px;color:#fff}
.EMERGENCY{background:#b3261e}.CHECK{background:#c2571a}.ROUTINE{background:#2e7d5b}
dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;margin:16px 0 0}dt{color:var(--muted)}
footer{margin-top:32px;color:var(--muted);font-size:14px}
</style></head><body><main>
<h1>Emergency triage</h1>
<p class="lead">Type what a caller might say, in English or Spanish. The rule looks for named hazards;
the model catches other wordings. Part of the Pickwick AI capstone (ITAI 2277).</p>
<form id="f"><input id="t" placeholder="e.g. It smells like rotten eggs in the basement" maxlength="500" required>
<button>Classify</button></form>
<div class="chips" id="chips"></div>
<div class="card" id="out"><span class="tier" id="tier"></span>
<dl><dt>Rule found</dt><dd id="hz"></dd><dt>Model probability</dt><dd id="p"></dd>
<dt>Mode</dt><dd id="mode"></dd><dt>Words that mattered</dt><dd id="why"></dd></dl></div>
<footer>EMERGENCY: the rule named a hazard. CHECK: only the model fired, so the receptionist would ask one
safety question. ROUTINE: neither fired. A research demo, not a safety device: in a real emergency, call 911.</footer>
</main><script>
const ex=["I smell gas in the kitchen","It reeks of rotten eggs in the laundry room","La alarma de monóxido está sonando",
"My AC stopped cooling this afternoon","The smoke alarm goes off when I cook bacon"];
const chips=document.getElementById("chips");
ex.forEach(s=>{const b=document.createElement("button");b.type="button";b.textContent=s;b.onclick=()=>{t.value=s;go()};chips.append(b)});
async function go(){const r=await fetch("/api/classify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:t.value})});
if(!r.ok)return;const v=await r.json();const tier=document.getElementById("tier");tier.textContent=v.tier;tier.className="tier "+v.tier;
document.getElementById("hz").textContent=v.hazard||"none";
document.getElementById("p").textContent=v.probability.toFixed(2)+" (threshold "+v.threshold.toFixed(2)+")";
document.getElementById("mode").textContent=v.mode;
document.getElementById("why").textContent=v.top_words.map(w=>w[0]+" "+(w[1]>0?"+":"")+w[1]).join(", ")||"no known words";
document.getElementById("out").style.display="block"}
document.getElementById("f").onsubmit=e=>{e.preventDefault();go()};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return PAGE
