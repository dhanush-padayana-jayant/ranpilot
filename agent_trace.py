"""Execution traces: every thought, tool call, observation and the final decision, with which steps it relied on."""
import json
from dataclasses import dataclass, field, asdict


@dataclass
class Trace:
    trace_id: str
    cell_id: str
    ts: str
    steps: list = field(default_factory=list)

    def add(self, **step):
        step["i"] = len(self.steps)
        self.steps.append(step)
        return step["i"]

    def to_dict(self):
        return asdict(self)

    def to_json(self, **kw):
        return json.dumps(self.to_dict(), default=str, **kw)

    @classmethod
    def from_dict(cls, d):
        return cls(d["trace_id"], d["cell_id"], d["ts"], d["steps"])


_HTML = """<!doctype html><meta charset="utf-8"><title>ranpilot trace viewer</title>
<style>body{font:15px system-ui;margin:24px;background:#0d1117;color:#e6edf3}select,input{font:inherit}
.s{border:1px solid #30363d;border-radius:8px;padding:10px 14px;margin:8px 0;background:#161b22}.s.cur{border-color:#58a6ff}
.t{color:#8b949e}.k{color:#58a6ff}.bad{color:#f85149}.ok{color:#3fb950}pre{margin:4px 0;white-space:pre-wrap;color:#c9d1d9}</style>
<h2>Agent trace viewer</h2><p class="t">Drag the slider to step backwards and forwards through the agent's decision.</p>
<select id="sel"></select> <input id="sl" type="range" min="0" value="0" style="width:320px"> <span id="lab"></span><div id="out"></div>
<script>const T=__DATA__;const sel=document.getElementById('sel'),sl=document.getElementById('sl'),out=document.getElementById('out'),lab=document.getElementById('lab');
T.forEach((t,i)=>{const o=document.createElement('option');o.value=i;o.textContent=t.cell_id+' @ '+t.ts;sel.appendChild(o)});
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function draw(){const t=T[sel.value];sl.max=t.steps.length-1;const n=+sl.value;lab.textContent='step '+n+' / '+(t.steps.length-1);
out.innerHTML=t.steps.slice(0,n+1).map(s=>{const c=s.i===n?' cur':'';let h='<div class="s'+c+'"><b>#'+s.i+' '+esc(s.type)+'</b>';
if(s.thought)h+='<div class="t">'+esc(s.thought)+'</div>';
if(s.tool)h+='<div><span class="k">'+esc(s.tool)+'</span>('+esc(JSON.stringify(s.args||{}))+')</div>';
if(s.observation)h+='<pre>'+esc(JSON.stringify(s.observation))+'</pre>';
if(s.action)h+='<div>decision: <b>'+esc(s.action)+'</b></div><div>'+esc(s.rationale||'')+'</div>';
if(s.cites&&s.cites.length)h+='<div class="t">relies on steps '+s.cites.map(x=>'#'+x).join(', ')+'</div>';
if(s.verification)h+='<div class="'+(s.verification.ok?'ok':'bad')+'">verification: '+(s.verification.ok?'passed':'failed - '+esc(s.verification.problems.join('; ')))+'</div>';
return h+'</div>'}).join('')}
sel.onchange=()=>{sl.value=0;draw()};sl.oninput=draw;draw();</script>"""


def to_html(traces):
    data = json.dumps([t.to_dict() if hasattr(t, "to_dict") else t for t in traces], default=str).replace("</", "<\\/")
    return _HTML.replace("__DATA__", data)
