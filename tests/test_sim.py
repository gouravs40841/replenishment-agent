import numpy as np
import pandas as pd

from ra.data import generate_synthetic, load_m5
from ra.faults import generate_faults
from ra.metrics import summarize
from ra.policy import BaselinePolicy
from ra.sim import Simulator


def small():
    return generate_synthetic(n_stores=4, n_skus=30, days=120)


def test_demand_is_sales_plus_lost():
    res = Simulator(small()).run(BaselinePolicy())
    assert (res.sales + res.lost == res.demand).all()
    assert (res.sales <= res.demand).all() and (res.on_hand >= 0).all()


def test_units_are_conserved():
    data = small()
    res = Simulator(data, faults=generate_faults(*data.demand.shape, n=6)).run(BaselinePolicy())
    assert (res.initial_on_hand.sum() + res.received.sum()
            == res.on_hand[-1].sum() + res.sales.sum())


def test_faults_hurt_service():
    data = generate_synthetic(n_stores=6, n_skus=60, days=250)
    base = summarize(Simulator(data).run(BaselinePolicy()))
    hit = summarize(Simulator(data, faults=generate_faults(*data.demand.shape, n=9)).run(BaselinePolicy()))
    assert hit["fill_rate"] < base["fill_rate"]


def test_m5_loader_shape(tmp_path):
    days = [f"d_{i}" for i in range(1, 6)]
    rows = [{"item_id": i, "store_id": s, **{d: (n + 1) for n, d in enumerate(days)}}
            for i in ("A", "B") for s in ("CA_1", "TX_1")]
    pd.DataFrame(rows).to_csv(tmp_path / "s.csv", index=False)
    pd.DataFrame({"d": days, "date": pd.date_range("2016-01-01", periods=5).astype(str)}).to_csv(
        tmp_path / "c.csv", index=False)
    data = load_m5(tmp_path / "s.csv", tmp_path / "c.csv", n_skus=2)
    assert data.demand.shape == (5, 2, 2) and data.demand[4, 0, 0] == 5


def test_order_ledger_conservation():
    data = small()
    res = Simulator(data, faults=generate_faults(*data.demand.shape, n=6)).run(BaselinePolicy())
    delivered_qty = sum(o.qty for o in res.orders if o.actual_arrival is not None)
    assert delivered_qty == int(res.received.sum())
    assert sum(o.qty for o in res.orders) == int(res.shipped.sum())
    assert all(o.actual_arrival >= o.order_day + 1 for o in res.orders if o.actual_arrival is not None)


def test_policy_never_sees_future_arrival_dates():
    class SpyPolicy(BaselinePolicy):
        def order_quantities(self, st):
            assert all(o.actual_arrival is None for o in st.open_orders)
            assert all(o.actual_arrival is not None and o.actual_arrival <= st.t for o in st.recent_receipts)
            assert sum(o.qty for o in st.open_orders) == int(st.inbound.sum())
            return super().order_quantities(st)

    data = small()
    Simulator(data, faults=generate_faults(*data.demand.shape, n=6)).run(SpyPolicy())
