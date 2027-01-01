"""FastAPI service: ask the copilot for a decision on one cell-hour and get the full trace back."""
import os
from typing import Optional
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agent import Agent
from planners import RulePlanner
from agent_trace import to_html


class DecideRequest(BaseModel):
    cell_id: str = Field(pattern=r"^cell_\d+$")
    ts: Optional[str] = None
    tau_sleep: float = Field(default=40.0, ge=0, le=100)


def create_app(net=None):
    app = FastAPI(title="ranpilot: verified network-ops copilot (simulated data)")
    state = {"net": net, "traces": {}}

    def network():
        if state["net"] is None:
            from world import Network
            state["net"] = Network.build(n_cells=int(os.environ.get("RANPILOT_CELLS", 40)), n_days=int(os.environ.get("RANPILOT_DAYS", 84)))
        return state["net"]

    @app.get("/health")
    def health():
        return {"status": "ok", "network_loaded": state["net"] is not None}

    @app.get("/cells")
    def cells():
        n = network()
        return {"cells": sorted({c for c, _ in n.keys()}), "first_ts": str(min(t for _, t in n.keys())), "last_ts": str(max(t for _, t in n.keys()))}

    @app.post("/decide")
    def decide(req: DecideRequest):
        n = network()
        ts = pd.Timestamp(req.ts) if req.ts else max(t for c, t in n.keys() if c == req.cell_id) if any(c == req.cell_id for c, _ in n.keys()) else None
        if ts is None:
            raise HTTPException(404, f"unknown cell {req.cell_id}")
        try:
            r = Agent(n, RulePlanner(), tau=req.tau_sleep).run(req.cell_id, ts)
        except KeyError as e:
            raise HTTPException(404, str(e))
        tr = r["trace"]; state["traces"][tr.trace_id] = tr
        return {"action": r["action"], "rationale": r["rationale"], "overridden": r["overridden"], "trace_id": tr.trace_id, "trace": tr.to_dict()}

    @app.get("/trace/{trace_id}")
    def trace(trace_id: str):
        if trace_id not in state["traces"]:
            raise HTTPException(404, "unknown trace")
        return state["traces"][trace_id].to_dict()

    @app.get("/trace/{trace_id}/view", response_class=HTMLResponse)
    def view(trace_id: str):
        if trace_id not in state["traces"]:
            raise HTTPException(404, "unknown trace")
        return to_html([state["traces"][trace_id]])

    return app


app = create_app()
