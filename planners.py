"""Planners decide the next step. RulePlanner is deterministic and needs no model; LLMPlanner wraps any chat function."""
import json, re
from dataclasses import dataclass, field
from world import CAPACITY_ASLEEP
import tools


@dataclass
class Call:
    tool: str
    args: dict = field(default_factory=dict)
    thought: str = ""


@dataclass
class Final:
    action: str            # sleep_secondary_carrier | keep_awake | escalate_inspection
    rationale: str
    thought: str = ""


def _obs(steps, tool, horizon=None):
    for s in steps:
        if s.get("type") == "tool" and s["tool"] == tool and (horizon is None or s["args"].get("horizon") == horizon):
            return s["observation"]
    return None


class RulePlanner:
    """Check health first, then forecast, and sleep only when the conformal UPPER bound stays under the sleeping capacity."""
    def __init__(self, guard=True):
        self.guard = guard

    def step(self, ctx):
        steps, tau = ctx["steps"], ctx["tau"]
        if _obs(steps, "get_context") is None:
            return Call("get_context", {}, "Start with the cell's current KPIs.")
        a = _obs(steps, "detect_anomaly")
        if a is None:
            return Call("detect_anomaly", {}, "Check whether the cell looks healthy before touching its carriers.")
        if a["flag"]:
            return Final("escalate_inspection",
                         f"Anomaly score {a['score']} is at or above the alert threshold {a['threshold']}. Keep the cell awake and send it for inspection.",
                         "A flagged cell must never be put to sleep.")
        f = _obs(steps, "forecast", 1)
        if f is None:
            return Call("forecast", {"horizon": 1}, "Healthy cell, so forecast next-hour load with an interval.")
        cap = f["capacity_asleep"]
        ok_point = f["pred"] < tau
        ok_guard = f["hi"] < cap
        if ok_point and (ok_guard or not self.guard):
            return Final("sleep_secondary_carrier",
                         f"Forecast next-hour load is {f['pred']}% (90% interval {f['lo']} to {f['hi']}%), below the sleep threshold {tau}%; "
                         f"the upper bound {f['hi']}% is under the {cap}% capacity that remains while asleep. Anomaly score {a['score']} is below {a['threshold']}.")
        if ok_point:
            return Final("keep_awake",
                         f"Forecast {f['pred']}% is below {tau}%, but the interval's upper bound {f['hi']}% is not under the {cap}% sleeping capacity, so the risk of a congestion breach is too high.")
        return Final("keep_awake", f"Forecast next-hour load {f['pred']}% is not below the sleep threshold {tau}%.")


SYSTEM_PROMPT = """You operate a cell-sleep policy for a mobile network. Decide whether to put the secondary carrier of ONE cell to sleep for the next hour.
Reply with exactly one JSON object per turn, either
  {{"thought": "...", "tool": "<name>", "args": {{...}}}}   to call a tool, or
  {{"thought": "...", "final": {{"action": "sleep_secondary_carrier|keep_awake|escalate_inspection", "rationale": "..."}}}}.
Tools: {tools}
Rules: never sleep a cell that is flagged anomalous; sleep only if the forecast is below {tau}% AND the forecast interval's upper bound is below the sleeping capacity.
Every number in your rationale must be copied from tool observations. Do not invent numbers."""


class LLMPlanner:
    """Drives the same tools with a language model. `llm(messages) -> str` is any chat function (not tied to a vendor).
    Output is parsed and then independently verified by the Agent, so a wrong or made-up answer is overridden."""
    def __init__(self, llm, max_retries=1):
        self.llm, self.max_retries = llm, max_retries

    def step(self, ctx):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(tools=json.dumps(tools.schema()), tau=ctx["tau"])},
                {"role": "user", "content": f"Cell {ctx['cell_id']} at {ctx['ts']}. History: {json.dumps(ctx['steps'], default=str)}"}]
        for _ in range(self.max_retries + 1):
            txt = self.llm(msgs)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                obj = json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                if "final" in obj and isinstance(obj["final"], dict):
                    fi = obj["final"]
                    return Final(str(fi.get("action", "")), str(fi.get("rationale", "")), str(obj.get("thought", "")))
                if "tool" in obj:
                    return Call(str(obj["tool"]), obj.get("args") or {}, str(obj.get("thought", "")))
            msgs.append({"role": "user", "content": "That was not valid JSON in the required format. Reply with one JSON object only."})
        return Final("keep_awake", "Planner output could not be parsed, so the safe default (keep awake) applies.")


class ScriptedLLM:
    """A fake chat function that replays canned replies. Used in tests and demos; it is NOT a real model."""
    def __init__(self, replies):
        self.replies, self.i = list(replies), 0

    def __call__(self, messages):
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r
