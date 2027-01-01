"""The agent loop plus an independent verifier that can override a planner's decision."""
import itertools, time
import pandas as pd

import tools
from agent_trace import Trace
import grounding
from world import CAPACITY_ASLEEP

ACTIONS = ("sleep_secondary_carrier", "keep_awake", "escalate_inspection")
_ids = itertools.count(1)


def verify(action, rationale, steps, tau):
    """Return a list of problems. An empty list means the decision is supported by the evidence in the trace."""
    problems = []
    if action not in ACTIONS:
        return [f"unknown action {action!r}"]
    anom = next((s["observation"] for s in steps if s.get("type") == "tool" and s["tool"] == "detect_anomaly"), None)
    fc = next((s["observation"] for s in steps if s.get("type") == "tool" and s["tool"] == "forecast" and s["args"].get("horizon") == 1), None)
    if action == "sleep_secondary_carrier":
        if anom is None:
            problems.append("sleep proposed without checking for anomalies")
        elif anom["flag"]:
            problems.append("sleep proposed for a cell flagged as anomalous")
        if fc is None:
            problems.append("sleep proposed without a next-hour forecast")
        else:
            if not fc["pred"] < tau:
                problems.append(f"forecast {fc['pred']} is not below tau {tau}")
            if not fc["hi"] < fc["capacity_asleep"]:
                problems.append(f"interval upper bound {fc['hi']} is not below sleeping capacity {fc['capacity_asleep']}")
    if action == "escalate_inspection" and not (anom and anom["flag"]):
        problems.append("escalation without an anomaly flag")
    bad = grounding.ungrounded(rationale, steps, constants=(tau, CAPACITY_ASLEEP, 90))
    if bad:
        problems.append(f"numbers in the rationale not found in any observation: {bad}")
    return problems


class Agent:
    def __init__(self, net, planner, tau=40.0, max_steps=8, keep_trace=True):
        self.net, self.planner, self.tau, self.max_steps, self.keep_trace = net, planner, tau, max_steps, keep_trace

    def run(self, cell_id, ts):
        ts = pd.Timestamp(ts)
        tr = Trace(f"t{next(_ids):06d}", cell_id, str(ts))
        steps = tr.steps
        final = None
        for _ in range(self.max_steps):
            out = self.planner.step({"cell_id": cell_id, "ts": str(ts), "tau": self.tau, "steps": steps})
            if hasattr(out, "tool"):
                t0 = time.perf_counter()
                try:
                    obs = tools.call(self.net, out.tool, cell_id, ts, out.args)
                except (KeyError, ValueError, TypeError) as e:
                    obs = {"error": f"{type(e).__name__}: {e}"}
                tr.add(type="tool", thought=out.thought, tool=out.tool, args=out.args, observation=obs,
                       cites=[len(steps) - 1] if steps else [], ms=round((time.perf_counter() - t0) * 1000, 3))
            else:
                final = out
                break
        if final is None:
            from planners import Final
            final = Final("keep_awake", "Step budget exhausted without a decision, so the safe default (keep awake) applies.")
        cites = [s["i"] for s in steps if s.get("type") == "tool" and "error" not in s["observation"]]
        problems = verify(final.action, final.rationale, steps, self.tau)
        action, rationale = final.action, final.rationale
        overridden = bool(problems)
        if overridden:
            action = "keep_awake"
            rationale = "Proposed decision rejected by the verifier (" + "; ".join(problems) + "). Safe default: keep awake."
        tr.add(type="final", thought=final.thought, action=action, rationale=rationale, cites=cites,
               verification={"ok": not overridden, "problems": problems, "proposed_action": final.action})
        return {"action": action, "rationale": rationale, "overridden": overridden, "problems": problems, "trace": tr}
