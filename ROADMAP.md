# Roadmap

Workstreams are split so two people can work in parallel without colliding.

## A. Language-model planner (`planners.py`, `agent.py`)  — good fit for an LLM/agents researcher
- [ ] Run `LLMPlanner` against a real model and report how often the verifier overrides it. The current tests use a scripted fake model only.
- [ ] Prompt and tool-schema iteration; compare models and temperature settings.
- [ ] Add `forecast(horizon=24)` planning (e.g. "can this cell sleep overnight?").
- [ ] Failure taxonomy: wrong tool, malformed JSON, ignored evidence, invented numbers.

## B. Retrieval over runbooks
- [ ] Add a `search_runbook(query)` tool over a small, clearly licensed set of operations documents.
- [ ] Require rationales to cite runbook passages; extend `grounding.py` to check quoted text.

## C. Grounding and hallucination evaluation (`grounding.py`, new `eval_grounding.py`)
- [ ] Build a benchmark of adversarial scripted planner outputs (fabricated numbers, wrong units, flipped comparisons) and measure verifier precision/recall.
- [ ] Unit-aware and comparison-aware checks ("below" vs "above").
- [ ] Trace-level metrics: fraction of steps cited, evidence coverage per decision.

## D. Simulator, forecasting and policy (`world.py`, `forecaster.py`, `energy_policy.py`)
- [ ] Bigger and more realistic traffic (events, handovers, neighbouring cells).
- [ ] Multi-cell decisions with shared capacity.
- [ ] 24 h conformal with adaptive (online) recalibration.

## E. Engineering
- [ ] Restructure into a package (`ranpilot/`), config files, CI.
- [ ] Dockerfile and a build check.
- [ ] Persist traces; add a trace diff view.
