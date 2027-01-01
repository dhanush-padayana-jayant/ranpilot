# ranpilot — a verified, traceable network-ops copilot (simulated RAN)

An agent that decides, hour by hour, whether a cell's secondary carrier may be put to sleep to save energy. It calls tools (KPIs, anomaly score, load forecast with a calibrated interval), writes a rationale, and then an **independent verifier** checks that rationale against the evidence. If the decision is unsafe or cites a number no tool returned, it is overridden to "keep awake". Every decision leaves a **trace** you can replay in a browser.

> **Honest scope.** All data is **synthetic** (a simulator inherited from my [O-RAN energy-saving rApp](https://github.com/dhanush-padayana-jayant/oran-energy-saving-rapp)). Nothing here has touched a real network. The language-model planner is implemented and unit-tested **only with a scripted fake model**; it has **not** been run against a real LLM. The default planner is a deterministic rule planner.

## What is in the box

| Piece | File | What it does |
|---|---|---|
| Simulated network + models | `world.py`, `data_gen.py`, `pipeline.py`, `build_features.sql`, `forecaster.py`, `anomaly.py` | Hourly KPIs per cell, DuckDB features, LightGBM 1 h / 24 h forecasts, Isolation Forest anomaly score |
| Calibrated uncertainty | `conformal.py` | Split-conformal 90 % intervals, calibrated on a separate validation block |
| Tools | `tools.py` | `get_context`, `detect_anomaly`, `forecast`. They expose observations only, never the hidden truth |
| Planners | `planners.py` | `RulePlanner` (deterministic) and `LLMPlanner` (any chat function, JSON tool-call protocol) |
| Agent + verifier | `agent.py`, `grounding.py` | Loop with step budget; verifier enforces safety rules and that **every number in the rationale appears in a tool observation** |
| Traces | `agent_trace.py` | Each step cites the earlier steps it used; JSON export and a self-contained HTML viewer (`trace_viewer.html`) |
| Service | `api.py` | FastAPI: `POST /decide`, `GET /trace/id`, `GET /trace/id/view`, `/health`, `/cells` |
| Evaluation | `evaluate.py` | Four policies over the 14 held-out days |
| Tests | `test_copilot.py` | 17 tests, all passing |

## Safety rules the verifier enforces

- never sleep a cell flagged as anomalous (it is escalated for inspection instead);
- sleep only if the forecast is below the sleep threshold **and the upper end of the 90 % interval is below the capacity that remains while the carrier sleeps** (50 % PRB);
- every number in a rationale must be found in a tool observation, a tool argument or a configured constant;
- unknown actions, missing evidence, unparseable planner output or an exhausted step budget all fall back to **keep awake**.

## Results (simulated data, 40 cells × 84 days, 13,400 held-out cell-hours)

Forecast quality on the test block: 1 h sMAPE 15.0 %, 24 h sMAPE 15.1 %. Conformal 90 % interval coverage: 89.8 % (1 h), 89.8 % (24 h).

![policy comparison](policy_comparison.png)

Sleep threshold tau = 50 % PRB (the case where the guard matters):

| Policy | Energy saved % | Hours asleep % | SLA violations (count) | Violations % of cell-hours | Anomalous hours put to sleep |
|---|---|---|---|---|---|
| point forecast only | 31.6 | 78.9 | 260 | 1.94 | 228 |
| point + anomaly check (rApp) | 30.0 | 75.1 | 242 | 1.81 | 15 |
| conformal-guarded (no agent) | 27.5 | 68.8 | 20 | 0.15 | 15 |
| copilot agent (verified, traced) | 27.5 | 68.8 | 20 | 0.15 | 15 |

Sleep threshold tau = 40 % PRB:

| Policy | Energy saved % | Hours asleep % | SLA violations (count) | Violations % of cell-hours | Anomalous hours put to sleep |
|---|---|---|---|---|---|
| point forecast only | 27.4 | 68.6 | 5 | 0.04 | 215 |
| point + anomaly check (rApp) | 26.1 | 65.2 | 3 | 0.02 | 15 |
| conformal-guarded (no agent) | 26.1 | 65.2 | 3 | 0.02 | 15 |
| copilot agent (verified, traced) | 26.1 | 65.2 | 3 | 0.02 | 15 |

Full table for tau = 20 to 60: `policy_comparison.csv`.

How to read this, including what is not impressive:

- At tau = 50 the guard cuts SLA violations from 242 to 20 (the rApp rule) while still saving 27.5 % energy versus 30.0 %. At tau = 60 the guard makes the policy identical to tau = 50, because the interval rule, not the threshold, is what binds.
- At tau <= 40 the guard changes nothing; the policies tie. The benefit only appears when the operator pushes the threshold up.
- The guarded policy still has 20 violations (0.15 % of cell-hours) at tau >= 50. The interval covers ~90 %, not 100 %.
- The "copilot agent" row equals the plain conformal-guarded rule by construction (the evaluation asserts this). The agent adds **auditability**, not extra energy savings.
- Anomaly escalation at tau = 40: 1359 escalations, 263 of 278 true anomaly hours caught (recall 95 %, precision 19 %). Many false alarms.
- The anomalies are injected by the simulator, so detection numbers say nothing about real faults.

## Quick start

```bash
pip install -r requirements.txt
pytest -q                      # 17 tests
python evaluate.py             # writes the tables, plot, sample traces and trace_viewer.html next to the code (~10 s)
uvicorn api:app                # then POST /decide {"cell_id": "cell_000", "tau_sleep": 40}
```

To use a real model: `Agent(net, LLMPlanner(my_chat_fn), tau=40)` where `my_chat_fn(messages) -> str`. The verifier protects against wrong output, but this path is untested against a live model. Testing it is the first item in `ROADMAP.md`.

## Limitations

- Synthetic data only; no real KPIs, no real O-RAN interfaces (E2/A1/O1).
- The decision horizon is one hour; the 24 h forecast tool exists but the rule planner does not use it.
- The grounding check verifies numbers, not reasoning quality or units.
- Files are flat (no package layout) for now; see `CONTRIBUTING.md`.

## Authors

Built by Dhanush Padayana Jayant (simulator, forecasting, energy policy, agent core). The LLM-planner, retrieval and grounding-evaluation work is open for collaboration; see `ROADMAP.md`.

MIT licence.
