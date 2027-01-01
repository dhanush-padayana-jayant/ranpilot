import json
import numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient

from world import Network, CAPACITY_ASLEEP
from agent import Agent, verify
from planners import RulePlanner, LLMPlanner, ScriptedLLM
from conformal import conformal_quantile, SplitConformal, coverage
import grounding, tools, api
from agent_trace import Trace, to_html


@pytest.fixture(scope="module")
def net():
    return Network.build(n_cells=6, n_days=56)


def first_where(net, cond, limit=4000):
    for k in net.keys()[:limit]:
        o = net.observe(*k)
        if cond(o):
            return k
    raise AssertionError("no matching row")


# ---------- conformal ----------
def test_conformal_quantile_is_finite_sample_corrected():
    assert conformal_quantile(np.arange(1, 10), alpha=0.1) == 9.0          # ceil(10*0.9)=9 -> 9th smallest
    assert conformal_quantile(np.arange(1, 101), alpha=0.1) == 91.0        # ceil(101*0.9)=91


def test_conformal_coverage_on_iid_data():
    rng = np.random.RandomState(0)
    y = rng.normal(50, 5, 20000); pred = np.full_like(y, 50.0)
    cf = SplitConformal(0.1).fit(y[:10000], pred[:10000]); lo, hi = cf.interval(pred[10000:])
    assert abs(coverage(y[10000:], lo, hi) - 0.9) < 0.015


def test_network_interval_coverage_is_close_to_nominal(net):
    assert 0.83 < net.stats["coverage_1h"] < 0.95


# ---------- grounding ----------
def test_grounding_accepts_copied_numbers_and_rejects_invented_ones():
    steps = [{"type": "tool", "tool": "forecast", "args": {"horizon": 1}, "observation": {"pred": 23.5, "hi": 30.6}}]
    assert grounding.ungrounded("forecast 23.5 with upper bound 30.6 for 1 h", steps) == []
    assert grounding.ungrounded("forecast 19.0", steps) == [19.0]
    assert grounding.ungrounded("threshold 40", steps, constants=(40,)) == []


# ---------- agent + verifier ----------
def test_rule_agent_returns_grounded_verified_decision(net):
    k = first_where(net, lambda o: o["pred_1h"] < 25 and o["hi_1h"] < 45 and o["anom_score"] < net.threshold)
    r = Agent(net, RulePlanner(), tau=40).run(*k)
    assert r["action"] == "sleep_secondary_carrier" and not r["overridden"]
    assert [s["type"] for s in r["trace"].steps] == ["tool", "tool", "tool", "final"]
    assert r["trace"].steps[-1]["verification"]["ok"]


def test_agent_never_sleeps_flagged_cells_or_when_upper_bound_reaches_capacity(net):
    ag = Agent(net, RulePlanner(), tau=60)
    for k in net.keys()[:1500]:
        r = ag.run(*k); o = net.observe(*k)
        if r["action"] == "sleep_secondary_carrier":
            assert o["anom_score"] < net.threshold
            assert round(o["hi_1h"], 1) < CAPACITY_ASLEEP


def test_llm_path_sleep_without_evidence_is_overridden(net):
    k = net.keys()[500]
    llm = ScriptedLLM([json.dumps({"thought": "looks quiet", "final": {"action": "sleep_secondary_carrier", "rationale": "Load is low."}})])
    r = Agent(net, LLMPlanner(llm), tau=40).run(*k)
    assert r["action"] == "keep_awake" and r["overridden"]
    assert any("without checking" in p or "without a next-hour" in p for p in r["problems"])


def test_llm_path_hallucinated_number_is_overridden(net):
    k = first_where(net, lambda o: o["pred_1h"] < 25 and o["hi_1h"] < 45 and o["anom_score"] < net.threshold)
    replies = [json.dumps({"tool": "detect_anomaly", "args": {}}), json.dumps({"tool": "forecast", "args": {"horizon": 1}}),
               json.dumps({"final": {"action": "sleep_secondary_carrier", "rationale": "Forecast load is 7.3% so sleeping is safe."}})]
    r = Agent(net, LLMPlanner(ScriptedLLM(replies)), tau=40).run(*k)
    assert r["overridden"] and r["action"] == "keep_awake"
    assert any("not found in any observation" in p for p in r["problems"])


def test_llm_path_correct_answer_is_accepted(net):
    k = first_where(net, lambda o: o["pred_1h"] < 25 and o["hi_1h"] < 45 and o["anom_score"] < net.threshold)
    f = tools.forecast(net, *k, horizon=1)
    replies = [json.dumps({"tool": "detect_anomaly", "args": {}}), json.dumps({"tool": "forecast", "args": {"horizon": 1}}),
               json.dumps({"final": {"action": "sleep_secondary_carrier", "rationale": f"Forecast {f['pred']}% with upper bound {f['hi']}% is below the limits."}})]
    r = Agent(net, LLMPlanner(ScriptedLLM(replies)), tau=40).run(*k)
    assert r["action"] == "sleep_secondary_carrier" and not r["overridden"]


def test_unparseable_llm_output_falls_back_to_keep_awake(net):
    r = Agent(net, LLMPlanner(ScriptedLLM(["I think we should sleep it!"])), tau=40).run(*net.keys()[10])
    assert r["action"] == "keep_awake"


def test_unknown_tool_is_reported_not_crashed(net):
    llm = ScriptedLLM([json.dumps({"tool": "reboot_cell", "args": {}}), json.dumps({"final": {"action": "keep_awake", "rationale": "Unable to proceed."}})])
    r = Agent(net, LLMPlanner(llm), tau=40).run(*net.keys()[10])
    assert "error" in r["trace"].steps[0]["observation"] and r["action"] == "keep_awake"


def test_verify_rejects_escalation_without_flag_and_unknown_actions():
    assert verify("explode", "", [], 40)
    assert verify("escalate_inspection", "x", [], 40)


# ---------- no look-ahead ----------
def test_tools_never_expose_hidden_truth(net):
    k = net.keys()[100]
    for name in ("get_context", "detect_anomaly"):
        assert not {"y_1h", "y_24h", "is_anomaly"} & set(tools.call(net, name, *k, {}).keys())
    assert not {"y_1h", "is_anomaly"} & set(tools.forecast(net, *k, horizon=1).keys())


def test_decisions_do_not_depend_on_hidden_truth(net):
    ks = net.keys()[200:260]
    before = [Agent(net, RulePlanner(), tau=40).run(*k)["action"] for k in ks]
    saved = dict(net._truth)
    net._truth = {k: {**v, "y_1h": 999.0, "is_anomaly": True} for k, v in saved.items()}
    after = [Agent(net, RulePlanner(), tau=40).run(*k)["action"] for k in ks]
    net._truth = saved
    assert before == after


# ---------- trace + api ----------
def test_trace_roundtrip_and_html(net):
    tr = Agent(net, RulePlanner(), tau=40).run(*net.keys()[50])["trace"]
    back = Trace.from_dict(json.loads(tr.to_json()))
    assert back.steps == json.loads(json.dumps(tr.steps, default=str))
    assert "Agent trace viewer" in to_html([tr]) and tr.cell_id in to_html([tr])


def test_api_decide_and_trace(net):
    c = TestClient(api.create_app(net)); cell = net.keys()[0][0]
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/decide", json={"cell_id": cell, "tau_sleep": 40}); assert r.status_code == 200
    j = r.json(); assert j["action"] in ("sleep_secondary_carrier", "keep_awake", "escalate_inspection")
    assert c.get(f"/trace/{j['trace_id']}").json()["cell_id"] == cell
    assert "<script>" in c.get(f"/trace/{j['trace_id']}/view").text


def test_api_validation(net):
    c = TestClient(api.create_app(net))
    assert c.post("/decide", json={"cell_id": "not a cell id; x"}).status_code == 422
    assert c.post("/decide", json={"cell_id": "cell_0", "tau_sleep": 500}).status_code == 422
    assert c.post("/decide", json={"cell_id": "cell_99999"}).status_code == 404
    assert c.get("/trace/nope").status_code == 404
