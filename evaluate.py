"""Compare sleep policies on the held-out 14 days and write results/ (tables, plot, traces, viewer)."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from world import Network, CAPACITY_ASLEEP
from agent import Agent
from planners import RulePlanner
import energy_policy as ep
from agent_trace import to_html

OUT = "."   # flat layout: outputs sit next to the code
TAUS = (20, 30, 40, 50, 60)


def score(actual, sleep, anomalous):
    r = ep.evaluate(actual, sleep)
    r["anomaly_hours_while_asleep"] = int((sleep & anomalous).sum())
    return r


def main(n_cells=40, n_days=84):
    os.makedirs(OUT, exist_ok=True)
    net = Network.build(n_cells=n_cells, n_days=n_days)
    T = net.table
    actual = T.y_1h.values; anom_true = T.is_anomaly.astype(bool).values
    flag = (T.anom_score.values >= net.threshold)
    ok = ~np.isnan(actual); T = T[ok].reset_index(drop=True); actual, anom_true, flag = actual[ok], anom_true[ok], flag[ok]
    P, HI = T.pred_1h.round(1).values, T.hi_1h.round(1).values   # the agent's tools report 1-decimal values
    rows = []
    for tau in TAUS:
        pols = {
            "point forecast only": P < tau,
            "point + anomaly check (rApp)": (P < tau) & ~flag,
            "conformal-guarded (no agent)": (P < tau) & (HI < CAPACITY_ASLEEP) & ~flag,
        }
        ag = Agent(net, RulePlanner(guard=True), tau=tau)
        decisions = [ag.run(c, t)["action"] for c, t in zip(T.cell_id, T.ts)]
        pols["copilot agent (verified, traced)"] = np.array([d == "sleep_secondary_carrier" for d in decisions])
        esc = np.array([d == "escalate_inspection" for d in decisions])
        for name, sl in pols.items():
            r = score(actual, sl, anom_true); r.update(policy=name, tau_sleep=tau); rows.append(r)
        if tau == 40:
            agent_esc = dict(escalations=int(esc.sum()), true_anomaly_hours=int(anom_true.sum()),
                             escalated_true_anomalies=int((esc & anom_true).sum()))
            # consistency: the agent must equal the vectorised guarded rule
            assert (pols["copilot agent (verified, traced)"] == pols["conformal-guarded (no agent)"]).all()
    R = pd.DataFrame(rows)[["policy", "tau_sleep", "energy_saved_pct", "sleep_hours_pct", "sla_violation_pct_of_all_hours",
                            "sla_violation_pct_of_sleep_hours", "violations", "anomaly_hours_while_asleep"]]
    R.to_csv(f"{OUT}/policy_comparison.csv", index=False, float_format="%.3f")
    print(R.round(2).to_string(index=False))

    # plot: energy saved vs violations per policy
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for name, g in R.groupby("policy", sort=False):
        ax[0].plot(g.sla_violation_pct_of_all_hours, g.energy_saved_pct, "o-", label=name)
    ax[0].set(xlabel="SLA violations (% of all cell-hours)", ylabel="energy saved (%)", title="Policies across sleep thresholds (20-60 % PRB)"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    g = R[R.tau_sleep == 50]
    ax[1].bar(range(len(g)), g.violations, color=["#8b949e", "#58a6ff", "#bc8cff", "#3fb950"])
    ax[1].set_xticks(range(len(g))); ax[1].set_xticklabels([p.replace(" (", "\n(").replace(" + ", "\n+ ") for p in g.policy], fontsize=7)
    ax[1].set(ylabel="SLA violations (count)", title="Violations at tau = 50 % PRB"); plt.tight_layout(); plt.savefig(f"{OUT}/policy_comparison.png", dpi=130)

    # sample traces + viewer
    ag = Agent(net, RulePlanner(), tau=40); samples = []
    want = {"sleep_secondary_carrier": 2, "keep_awake": 2, "escalate_inspection": 2}
    for c, t in zip(T.cell_id, T.ts):
        r = ag.run(c, t)
        if want.get(r["action"], 0) > 0:
            want[r["action"]] -= 1; samples.append(r["trace"])
        if not any(want.values()): break
    open(f"{OUT}/trace_viewer.html", "w").write(to_html(samples))
    json.dump([s.to_dict() for s in samples], open(f"{OUT}/sample_traces.json", "w"), indent=1, default=str)

    summary = dict(n_cells=n_cells, n_days=n_days, test_decisions=int(len(T)), forecast_and_conformal=net.stats,
                   anomaly_threshold=net.threshold, agent_escalations_at_tau40=agent_esc)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
