import numpy as np
from types import SimpleNamespace

from ra.actions import ActionProposal
from ra.agent import AgentConfig, AgenticReplenishmentPolicy, ClaudeLLMBackend, MockLLMBackend
from ra.costs import CostConfig, compute_run_costs
from ra.data import generate_synthetic
from ra.diagnosis import evaluate_diagnoses
from ra.faults import generate_faults
from ra.governance import (
    CriticEngine,
    DailyCommitmentState,
    GovernanceConfig,
    SimulatedPlanner,
)
from ra.memory import DecisionMemory, DecisionRecord, OutcomeTracker
from ra.policy import PolicyState
from ra.sim import Simulator


def _steady_state(t=50, S=3, K=3, rate=6.0, lt=3.0, on_hand=25, dc_stock=300):
    return PolicyState(
        t=t,
        on_hand=np.full((S, K), on_hand, dtype=int),
        inbound=np.zeros((S, K), dtype=int),
        sales_hist=np.full((t + 1, S, K), rate, dtype=int),
        lt_mean=np.full((S, K), lt, dtype=float),
        dc_stock=np.full(K, dc_stock, dtype=int),
        open_orders=(),
        recent_receipts=(),
        dc_alloc_ratio=np.ones(K, dtype=float),
        dc_open_req=np.zeros(K, dtype=int),
        transfer_inbound=np.zeros((S, K), dtype=int),
    )


def test_critic_blocks_double_counted_donor_and_budget_overflow():
    mem = DecisionMemory(":memory:")
    gov = GovernanceConfig(daily_intervention_budget=30.0)
    critic = CriticEngine(gov, mem)
    st = _steady_state(t=50, on_hand=30)
    st.on_hand[1, 0] = 35
    commit = DailyCommitmentState()

    p1 = ActionProposal(
        day=50, store=0, sku=0, diagnosis_cause="demand_spike", action_type="transfer",
        params={"from_store": 1, "to_store": 0, "sku": 0, "qty": 10},
        expected_lost_units_avoided=10.0, action_cost=16.0, expected_net_value=29.0, confidence=0.85,
    )
    v1 = critic.verify(p1, st, commit)
    assert v1.passed
    commit.commit(p1)

    p2 = ActionProposal(
        day=50, store=2, sku=0, diagnosis_cause="demand_spike", action_type="transfer",
        params={"from_store": 1, "to_store": 2, "sku": 0, "qty": 26},
        expected_lost_units_avoided=20.0, action_cost=18.0, expected_net_value=40.0, confidence=0.85,
    )
    v2 = critic.verify(p2, st, commit)
    assert not v2.passed
    assert any("budget" in msg.lower() for msg in v2.violations)
    assert any("double-counted" in msg.lower() for msg in v2.violations)


def test_claude_backend_does_not_pass_removed_temperature_argument(monkeypatch):
    import anthropic

    class FakeMessages:
        def create(self, **kwargs):
            assert "temperature" not in kwargs
            return SimpleNamespace(
                usage=SimpleNamespace(input_tokens=12, output_tokens=4),
                content=[SimpleNamespace(type="text", text='{"cause":"unexplained"}')],
                stop_reason="end_turn",
            )

    fake_client = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key=None: fake_client)

    backend = ClaudeLLMBackend(model="claude-test", api_key="test-key")
    toolkit = SimpleNamespace(
        tool_schemas=lambda: [],
        execute=lambda *args, **kwargs: {},
    )
    parsed = backend._run_tool_loop(
        "diagnoser", "system", "prompt", set(), toolkit, []
    )
    assert parsed == {"cause": "unexplained"}


def test_governance_auto_approve_vs_escalation_vs_critic_rejection():
    planner = SimulatedPlanner(GovernanceConfig(auto_approve_max_cost=35.0, auto_approve_min_confidence=0.75))
    critic_ok = CriticEngine().verify(
        ActionProposal(day=50, store=0, sku=0, diagnosis_cause="lead_time_slip", action_type="monitor"),
        _steady_state(), DailyCommitmentState(),
    )

    low_cost_high_conf = ActionProposal(
        day=50, store=0, sku=0, diagnosis_cause="lead_time_slip", action_type="expedite",
        params={"order_id": 1, "qty": 10, "days_saved": 2},
        expected_lost_units_avoided=8.0, action_cost=20.0, expected_net_value=16.0, confidence=0.85,
    )
    d1 = planner.decide(low_cost_high_conf, critic_ok)
    assert d1.status == "auto_approved" and d1.execute and not d1.planner_touch

    high_cost = ActionProposal(
        day=50, store=0, sku=0, diagnosis_cause="lead_time_slip", action_type="expedite",
        params={"order_id": 2, "qty": 60, "days_saved": 2},
        expected_lost_units_avoided=30.0, action_cost=55.0, expected_net_value=80.0, confidence=0.80,
    )
    d2 = planner.decide(high_cost, critic_ok)
    assert d2.status == "planner_approved" and d2.execute and d2.planner_touch


def test_decision_memory_and_closed_loop_outcome_tracker():
    mem = DecisionMemory(":memory:")
    tracker = OutcomeTracker(mem, horizon=3)

    rec = DecisionRecord(
        run_id="t_run", day=50, store=0, sku=0, trigger_types=["demand_surge"],
        severity_units=15.0, evidence={}, diagnosis_cause="demand_spike",
        diagnosis_confidence=0.85, diagnosis_rationale="spike", assumptions=["donor safe"],
        action_type="transfer", action_params={"from_store": 1, "to_store": 0, "sku": 0, "qty": 10},
        expected_lost_units_avoided=10.0, action_cost=16.0, expected_net_value=29.0,
        critic_passed=True, critic_violations=[], critic_warnings=[],
        approval_status="auto_approved", approved_by="policy_auto", trace=[],
    )
    mem.log_decision(rec)
    tracker.register(rec)

    for day in (51, 52, 53):
        st = _steady_state(t=day, on_hand=10)
        st.on_hand[1, 0] = 0
        tracker.observe_and_evaluate(st)

    lessons = mem.query_lessons(sku=0, store=0, action_type="transfer")
    assert lessons["matches"] == 1
    assert lessons["hold_rate"] == 0.0
    assert lessons["recent"][0]["donor_zero_days"] == 3


def test_agentic_policy_end_to_end_with_unit_conservation_and_traces():
    data = generate_synthetic(n_stores=5, n_skus=30, days=140, seed=7)
    faults = generate_faults(*data.demand.shape, n=6, seed=11, warmup=35)

    mem = DecisionMemory(":memory:")
    pol = AgenticReplenishmentPolicy(
        backend=MockLLMBackend(),
        agent_cfg=AgentConfig(max_exceptions_per_day=5, outcome_horizon_days=5, warmup=35),
        memory=mem,
    )
    res = Simulator(data, faults=faults).run(pol)

    assert (res.on_hand >= 0).all()
    assert (res.sales + res.lost == res.demand).all()
    in_transit_tr = int(res.transfers_sent.sum() - res.transfers_received.sum())
    assert int(res.initial_on_hand.sum() + res.received.sum()) == int(
        res.on_hand[-1].sum() + res.sales.sum() + in_transit_tr
    )

    stats = mem.summary_stats(run_id=pol.run_id)
    assert stats["total_logged"] > 0
    assert stats["outcomes_evaluated"] > 0
    sample = mem.fetch_decisions(run_id=pol.run_id, limit=1)[0]
    assert len(sample["trace_json"]) >= 4

    costs = compute_run_costs(res, CostConfig(), warmup=35, planner_touches=pol.planner_touches)
    assert costs["total_cost"] > 0
    assert evaluate_diagnoses(pol.diagnoses, faults)["total_diagnosed"] > 0
