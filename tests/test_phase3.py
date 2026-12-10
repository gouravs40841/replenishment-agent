import numpy as np

from ra.actions import ActionGenerator
from ra.costs import CostConfig, compute_run_costs
from ra.data import generate_synthetic
from ra.detectors import ExceptionEvent
from ra.diagnosis import CausalDiagnoser, Diagnosis, evaluate_diagnoses
from ra.faults import generate_faults
from ra.policy import (
    BaselinePolicy,
    ExpediteAction,
    Order,
    PolicyActions,
    PolicyState,
    TransferAction,
)
from ra.rule_policy import RuleBasedExceptionPolicy
from ra.sim import Simulator


def _steady_state(t=50, S=4, K=5, rate=10.0, lt=3.0, on_hand=30, dc_stock=400):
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


def test_simulator_expedite_and_transfer_conserve_units():
    data = generate_synthetic(n_stores=4, n_skus=20, days=100, seed=7)
    faults = generate_faults(*data.demand.shape, n=6, seed=11)

    class ActionTestPolicy(BaselinePolicy):
        def act(self, st):
            q = self.order_quantities(st)
            exps, trs = [], []
            if st.t == 55 and st.open_orders:
                exps.append(ExpediteAction(order_id=st.open_orders[0].order_id, days_saved=2))
            if st.t == 60:
                best_k = int(np.argmax(st.on_hand[0]))
                if st.on_hand[0, best_k] >= 2:
                    trs.append(TransferAction(from_store=0, to_store=1, sku=best_k, qty=2))
            if st.t == 99:
                best_k = int(np.argmax(st.on_hand[0]))
                if st.on_hand[0, best_k] >= 2:
                    trs.append(TransferAction(from_store=0, to_store=2, sku=best_k, qty=2))
            return PolicyActions(order_quantities=q, expedites=tuple(exps), transfers=tuple(trs))

    res = Simulator(data, faults=faults).run(ActionTestPolicy())
    assert (res.on_hand >= 0).all()
    assert (res.sales + res.lost == res.demand).all()
    in_transit_tr = int(res.transfers_sent.sum() - res.transfers_received.sum())
    assert in_transit_tr == int(res.final_transfer_inbound.sum())
    assert (
        int(res.initial_on_hand.sum() + res.received.sum())
        == int(res.on_hand[-1].sum() + res.sales.sum() + in_transit_tr)
    )
    assert len(res.transfer_log) >= 1


def test_diagnoser_distinguishes_causes_and_leaves_noise_unexplained():
    diag = CausalDiagnoser()

    st1 = _steady_state(t=50, on_hand=8)
    st1.open_orders = (Order(0, store=0, sku=1, qty=25, order_day=45, expected_arrival=48),)
    ev1 = [ExceptionEvent(50, 0, 1, "late_order", 20.0, {})]
    assert diag.diagnose_day(st1, ev1)[0].cause == "lead_time_slip"

    st2 = _steady_state(t=60, rate=8.0, on_hand=20)
    st2.sales_hist[56:61, 0, 2] = 22
    ev2 = [ExceptionEvent(60, 0, 2, "demand_surge", 30.0, {})]
    assert diag.diagnose_day(st2, ev2)[0].cause == "demand_spike"

    st3 = _steady_state(t=50, on_hand=5, dc_stock=10)
    st3.dc_alloc_ratio[3] = 0.4
    st3.dc_open_req[3] = 50
    ev3 = [ExceptionEvent(50, 1, 3, "projected_stockout", 15.0, {})]
    assert diag.diagnose_day(st3, ev3)[0].cause == "dc_shortage"

    st4 = _steady_state(t=50, rate=10.0, on_hand=5)
    ev4 = [ExceptionEvent(50, 2, 4, "projected_stockout", 12.0, {})]
    assert diag.diagnose_day(st4, ev4)[0].cause == "unexplained"


def test_action_generator_proposes_positive_roi_transfer_and_respects_donor_floor():
    gen = ActionGenerator(CostConfig())
    st = _steady_state(t=55, S=3, K=2, rate=6.0, lt=3.0, on_hand=2)
    st.on_hand[1, 0] = 60
    st.on_hand[2, 0] = 5

    d = Diagnosis(day=55, store=0, sku=0, cause="demand_spike", confidence=0.85,
                  severity_units=18.0, trigger_types=("demand_surge",))
    base_q = np.zeros((3, 2), dtype=int)
    proposals = gen.propose(d, st, base_q)
    tr = [p for p in proposals if p.action_type == "transfer"]
    assert len(tr) == 1
    assert tr[0].params["from_store"] == 1
    assert tr[0].expected_net_value > 0.0


def test_rule_based_policy_end_to_end_and_cost_accounting():
    data = generate_synthetic(n_stores=6, n_skus=40, days=180, seed=7)
    faults = generate_faults(*data.demand.shape, n=9, seed=11, warmup=35)
    pol = RuleBasedExceptionPolicy(warmup=35)
    res = Simulator(data, faults=faults).run(pol)

    in_transit_tr = int(res.transfers_sent.sum() - res.transfers_received.sum())
    assert int(res.initial_on_hand.sum() + res.received.sum()) == int(
        res.on_hand[-1].sum() + res.sales.sum() + in_transit_tr
    )
    costs = compute_run_costs(res, CostConfig(), warmup=35)
    assert costs["total_cost"] > 0
    diag_scores = evaluate_diagnoses(pol.diagnoses, faults)
    assert diag_scores["total_diagnosed"] > 0
