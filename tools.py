"""Tools the agent can call. They read only information available at decision time."""
import pandas as pd
from world import CAPACITY_ASLEEP


def _r(x, n=2):
    return round(float(x), n)


def get_context(net, cell_id, ts):
    o = net.observe(cell_id, ts)
    return {"cell_id": cell_id, "hour": int(pd.Timestamp(ts).hour), "dow": int(o["dow"]), "prb_util": _r(o["prb_util"]),
            "active_users": int(o["active_users"]), "dl_throughput_mbps": _r(o["dl_throughput_mbps"])}


def detect_anomaly(net, cell_id, ts):
    o = net.observe(cell_id, ts)
    return {"score": _r(o["anom_score"], 3), "threshold": _r(net.threshold, 3), "flag": bool(o["anom_score"] >= net.threshold)}


def forecast(net, cell_id, ts, horizon=1):
    if horizon not in (1, 24):
        raise ValueError("horizon must be 1 or 24")
    o = net.observe(cell_id, ts)
    return {"horizon_h": int(horizon), "pred": _r(o[f"pred_{horizon}h"], 1), "lo": _r(o[f"lo_{horizon}h"], 1), "hi": _r(o[f"hi_{horizon}h"], 1),
            "confidence": int(round((1 - net.alpha) * 100)), "capacity_asleep": CAPACITY_ASLEEP}


TOOLS = {
    "get_context": (get_context, "Current KPIs of the cell (PRB utilisation %, active users, downlink throughput).", {}),
    "detect_anomaly": (detect_anomaly, "Isolation-Forest anomaly score for the cell now, the alert threshold and whether it is flagged.", {}),
    "forecast": (forecast, "Forecast PRB utilisation % for a horizon (1 or 24 hours ahead) with a conformal 90% interval [lo, hi] "
                 "and the PRB capacity that remains while the secondary carrier sleeps.", {"horizon": "1 or 24"}),
}


def call(net, name, cell_id, ts, args):
    if name not in TOOLS:
        raise KeyError(f"unknown tool {name!r}")
    return TOOLS[name][0](net, cell_id, ts, **(args or {}))


def schema():
    return [{"name": n, "description": d, "args": a} for n, (_, d, a) in TOOLS.items()]
