import numpy as np

from ra.data import generate_synthetic
from ra.detectors import DetectorSuite, ObservingPolicy, exceptions_to_dataframe
from ra.eval_detectors import evaluate_detectors
from ra.faults import generate_faults
from ra.policy import BaselinePolicy, Order, PolicyState
from ra.sim import Simulator


def _steady_state(t=50, S=3, K=4, daily_rate=10.0, lt=3.0, on_hand=35, dc_stock=300):
    sales = np.full((t + 1, S, K), daily_rate, dtype=int)
    oh = np.full((S, K), on_hand, dtype=int)
    inb = np.zeros((S, K), dtype=int)
    lt_mean = np.full((S, K), lt, dtype=float)
    dc = np.full(K, dc_stock, dtype=int)
    return PolicyState(
        t=t, on_hand=oh, inbound=inb, sales_hist=sales, lt_mean=lt_mean, dc_stock=dc,
        open_orders=(), recent_receipts=(), dc_alloc_ratio=np.ones(K), dc_open_req=np.zeros(K, int),
    )


def test_late_order_detector_fires_on_overdue_and_not_normal():
    suite = DetectorSuite()
    st = _steady_state(t=50)
    st.open_orders = (Order(0, store=0, sku=1, qty=15, order_day=47, expected_arrival=50),)
    st.inbound[0, 1] = 15
    assert not [e for e in suite.detect(st) if e.exc_type == "late_order"]

    st.open_orders = (Order(1, store=0, sku=1, qty=15, order_day=46, expected_arrival=49),)
    events = [e for e in suite.detect(st) if e.exc_type == "late_order"]
    assert len(events) == 1 and events[0].store == 0 and events[0].sku == 1


def test_projected_stockout_excludes_overdue_inbound():
    suite = DetectorSuite()
    st = _steady_state(t=50, daily_rate=10.0, lt=3.0, on_hand=10)
    st.open_orders = (Order(0, store=1, sku=2, qty=25, order_day=45, expected_arrival=48),)
    st.inbound[1, 2] = 25
    events = [e for e in suite.detect(st) if e.exc_type == "projected_stockout" and e.store == 1 and e.sku == 2]
    assert len(events) == 1 and events[0].severity_units >= 19.0


def test_demand_surge_and_bias_detectors_fire_on_spike():
    suite = DetectorSuite()
    st = _steady_state(t=60, daily_rate=8.0, on_hand=80)
    st.sales_hist[54:61, 0, 0] = 20
    events = suite.detect(st)
    types = {e.exc_type for e in events if e.store == 0 and e.sku == 0}
    assert "demand_surge" in types
    assert "forecast_bias_spike" in types


def test_overstock_detector_fires_on_excess_cover():
    suite = DetectorSuite()
    st = _steady_state(t=50, daily_rate=2.0, on_hand=80)
    events = [e for e in suite.detect(st) if e.exc_type == "overstock"]
    assert len(events) == 12


def test_dc_constraint_detector_fires_on_rationing():
    suite = DetectorSuite()
    st = _steady_state(t=50)
    st.dc_alloc_ratio[2] = 0.6
    st.dc_open_req[2] = 40
    events = [e for e in suite.detect(st) if e.exc_type == "dc_constraint"]
    assert len(events) == 1 and events[0].store is None and events[0].sku == 2


def test_end_to_end_detector_recall_on_default_world():
    data = generate_synthetic(n_stores=6, n_skus=60, days=220, seed=7)
    T, S, K = data.demand.shape
    faults = generate_faults(T, S, K, n=9, seed=11, warmup=35)
    obs = ObservingPolicy(BaselinePolicy(), DetectorSuite(), warmup=35)
    Simulator(data, faults=faults).run(obs)

    df = exceptions_to_dataframe(obs.exceptions)
    assert set(["day", "store", "sku", "exc_type", "severity_units", "evidence"]).issubset(df.columns)

    report = evaluate_detectors(obs.exceptions, faults, T, S, K, warmup=35)
    assert report["episode_recall_any"] >= 0.65
    assert report["by_detector"]["late_order"]["precision"] >= 0.85
