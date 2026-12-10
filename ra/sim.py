"""Day-by-day simulator: one DC feeding S stores across K SKUs.

Order of events each day:
1. Store DC receipts and inter-store transfers arrive.
2. DC receives supplier shipment (subject to dc_shortage fault).
3. Demand occurs (subject to demand_spike fault); unmet demand is lost.
4. Policy decides order quantities plus optional expedites and transfers.
   4b. Expedites shorten remaining lead time of eligible open orders.
   4c. Transfers deduct donor stock immediately and schedule recipient arrival.
5. DC allocates orders (pro-rata floor if constrained).
6. Shipments receive lead time (base +- 1 + lead_time_slip fault).
7. DC reorders from supplier.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace

import numpy as np

from .policy import (
    ExpediteRecord,
    Order,
    PolicyActions,
    PolicyState,
    TransferRecord,
)


@dataclass
class SimConfig:
    dc_lead_time: int = 7
    dc_safety_days: int = 5
    initial_cover_days: float = 10.0
    dc_initial_cover_days: float = 20.0
    seed: int = 3
    receipt_history_days: int = 14
    transfer_lead_time: int = 1


@dataclass
class SimResult:
    demand: np.ndarray
    sales: np.ndarray
    lost: np.ndarray
    on_hand: np.ndarray       # end of day
    shipped: np.ndarray       # DC -> store, by order day
    received: np.ndarray      # DC -> store receipts, by arrival day
    dc_stock: np.ndarray      # (T, K)
    initial_on_hand: np.ndarray
    faults: list = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)
    requested: np.ndarray | None = None               # (T, S, K)
    dc_alloc_ratio: np.ndarray | None = None          # (T, K)
    lt_nominal: np.ndarray | None = None              # (S, K)
    transfers_sent: np.ndarray | None = None          # (T, S, K)
    transfers_received: np.ndarray | None = None      # (T, S, K)
    final_transfer_inbound: np.ndarray | None = None  # (S, K)
    expedite_log: list[ExpediteRecord] = field(default_factory=list)
    transfer_log: list[TransferRecord] = field(default_factory=list)


class Simulator:
    def __init__(self, data, cfg=None, faults=()):
        self.data, self.cfg, self.faults = data, cfg or SimConfig(), list(faults)
        T, S, K = data.demand.shape
        rng = np.random.default_rng(self.cfg.seed)
        self.lt_base = np.broadcast_to(rng.integers(2, 5, size=(S, 1)), (S, K)).astype(int)
        self.masks = {}
        for f in self.faults:
            m = np.zeros((S, K), bool)
            m[np.ix_(f.stores, f.skus)] = True
            self.masks[f.id] = m

    def _active(self, kind, t):
        return [f for f in self.faults if f.kind == kind and f.start <= t < f.end]

    def run(self, policy):
        d, cfg = self.data.demand, self.cfg
        T, S, K = d.shape
        rng = np.random.default_rng(cfg.seed + 1)
        pad = T + 40

        store_arr = np.zeros((pad, S, K), int)
        transfer_arr = np.zeros((pad, S, K), int)
        dc_planned = np.zeros((pad, K), int)
        on_hand = np.round(d[:28].mean(0) * cfg.initial_cover_days).astype(int)
        initial = on_hand.copy()
        inbound = np.zeros((S, K), int)
        transfer_inbound = np.zeros((S, K), int)
        dc_stock = np.round(d[:28].sum(1).mean(0) * cfg.dc_initial_cover_days).astype(int)
        dc_inbound = np.zeros(K, int)

        sales = np.zeros((T, S, K), int)
        true_dem = np.zeros((T, S, K), int)
        oh_hist = np.zeros((T, S, K), int)
        shipped_hist = np.zeros((T, S, K), int)
        requested_hist = np.zeros((T, S, K), int)
        received = np.zeros((T, S, K), int)
        tr_sent_hist = np.zeros((T, S, K), int)
        tr_recv_hist = np.zeros((T, S, K), int)
        dc_hist = np.zeros((T, K), int)
        dc_alloc_hist = np.ones((T, K), float)
        lt_nominal = self.lt_base.astype(float)

        # Private order ledger: scheduled arrival dates never leave Simulator
        next_order_id = 0
        all_orders: list[Order] = []
        open_orders: dict[int, Order] = {}
        order_sched_day: dict[int, int] = {}
        arrivals_by_day: dict[int, list[int]] = defaultdict(list)
        recent_receipts: deque[Order] = deque()

        expedite_log: list[ExpediteRecord] = []
        transfer_log: list[TransferRecord] = []

        prev_alloc_ratio = np.ones(K, float)
        prev_req = np.zeros(K, int)

        for t in range(T):
            # 1a. DC->store receipts arrive
            arr = store_arr[t]
            on_hand += arr
            inbound -= arr
            received[t] = arr

            for oid in arrivals_by_day.pop(t, ()):
                o = open_orders.pop(oid)
                order_sched_day.pop(oid, None)
                delivered = replace(o, actual_arrival=t)
                all_orders[oid] = delivered
                recent_receipts.append(delivered)

            cutoff = t - cfg.receipt_history_days
            while recent_receipts and recent_receipts[0].actual_arrival < cutoff:
                recent_receipts.popleft()

            # 1b. Store-to-store transfers arrive
            tr_arr = transfer_arr[t]
            on_hand += tr_arr
            transfer_inbound -= tr_arr
            tr_recv_hist[t] = tr_arr

            # 2. DC receives supplier shipment
            planned = dc_planned[t]
            factor = np.ones(K)
            for f in self._active("dc_shortage", t):
                factor[f.skus] = np.minimum(factor[f.skus], f.magnitude)
            dc_stock += np.floor(planned * factor).astype(int)
            dc_inbound -= planned

            # 3. Demand occurs (lost sales, no backorders)
            mult = np.ones((S, K))
            for f in self._active("demand_spike", t):
                mult[self.masks[f.id]] *= f.magnitude
            dem = np.round(d[t] * mult).astype(int)
            s = np.minimum(on_hand, dem)
            on_hand -= s
            sales[t], true_dem[t] = s, dem

            # 4. Policy observes state and produces actions
            state = PolicyState(
                t=t,
                on_hand=on_hand.copy(),
                inbound=inbound.copy(),
                sales_hist=sales[:t + 1],
                lt_mean=lt_nominal,
                dc_stock=dc_stock.copy(),
                open_orders=tuple(open_orders.values()),
                recent_receipts=tuple(recent_receipts),
                dc_alloc_ratio=prev_alloc_ratio.copy(),
                dc_open_req=prev_req.copy(),
                dc_lead_time=cfg.dc_lead_time,
                transfer_inbound=transfer_inbound.copy(),
                transfer_lead_time=cfg.transfer_lead_time,
            )
            if hasattr(policy, "act"):
                actions = policy.act(state)
            else:
                actions = PolicyActions(order_quantities=policy.order_quantities(state))

            # 4b. Execute expedites (only on open, non-expedited orders arriving after t+1)
            for exp in actions.expedites:
                oid = exp.order_id
                if oid not in open_orders or exp.days_saved <= 0:
                    continue
                o = open_orders[oid]
                if o.expedited:
                    continue
                old_sched = order_sched_day[oid]
                new_sched = max(t + 1, old_sched - int(exp.days_saved))
                saved = old_sched - new_sched
                if saved <= 0:
                    continue
                store_arr[old_sched, o.store, o.sku] -= o.qty
                store_arr[new_sched, o.store, o.sku] += o.qty
                arrivals_by_day[old_sched].remove(oid)
                arrivals_by_day[new_sched].append(oid)
                order_sched_day[oid] = new_sched
                # Update observable metadata without leaking hidden slip length
                new_exp_arr = max(t + 1, o.expected_arrival - int(exp.days_saved))
                updated = replace(o, expected_arrival=new_exp_arr, expedited=True, expedited_day=t)
                open_orders[oid] = updated
                all_orders[oid] = updated
                expedite_log.append(ExpediteRecord(t, oid, o.store, o.sku, o.qty, saved))

            # 4c. Execute store-to-store transfers (hard physical floor on donor stock)
            for tr in actions.transfers:
                if tr.from_store == tr.to_store or tr.qty <= 0:
                    continue
                if not (0 <= tr.from_store < S and 0 <= tr.to_store < S and 0 <= tr.sku < K):
                    continue
                avail = int(on_hand[tr.from_store, tr.sku])
                actual_qty = min(int(tr.qty), avail)
                if actual_qty <= 0:
                    continue
                on_hand[tr.from_store, tr.sku] -= actual_qty
                tr_sent_hist[t, tr.from_store, tr.sku] += actual_qty
                arr_day = min(t + max(1, cfg.transfer_lead_time), pad - 1)
                transfer_arr[arr_day, tr.to_store, tr.sku] += actual_qty
                transfer_inbound[tr.to_store, tr.sku] += actual_qty
                transfer_log.append(TransferRecord(t, tr.from_store, tr.to_store, tr.sku, actual_qty, arr_day))

            # 5. DC allocates store replenishment orders
            q = np.maximum(0, np.asarray(actions.order_quantities)).astype(int)
            requested_hist[t] = q
            req = q.sum(0)
            ratio = np.where(req > 0, np.minimum(1.0, dc_stock / np.maximum(req, 1)), 0.0)
            ship = np.floor(q * ratio).astype(int)
            dc_stock -= ship.sum(0)

            obs_ratio = np.where(req > 0, ship.sum(0) / np.maximum(req, 1), 1.0)
            dc_alloc_hist[t] = obs_ratio
            prev_alloc_ratio = obs_ratio
            prev_req = req

            # 6. Shipments assigned lead time (RNG call identical to Phase 1)
            slip = np.zeros((S, K), int)
            for f in self._active("lead_time_slip", t):
                slip[self.masks[f.id]] += int(f.magnitude)
            lt = np.maximum(1, self.lt_base + rng.integers(-1, 2, (S, K))) + slip
            si, ki = np.nonzero(ship)
            sched_days = np.minimum(t + lt[si, ki], pad - 1)
            np.add.at(store_arr, (sched_days, si, ki), ship[si, ki])
            inbound += ship
            shipped_hist[t] = ship

            lt_base_vals = self.lt_base[si, ki]
            ship_vals = ship[si, ki]
            req_vals = q[si, ki]
            for s_idx, k_idx, q_ship, q_req, exp_lt, arr_day in zip(
                si.tolist(), ki.tolist(), ship_vals.tolist(),
                req_vals.tolist(), lt_base_vals.tolist(), sched_days.tolist()
            ):
                order = Order(
                    order_id=next_order_id,
                    store=s_idx,
                    sku=k_idx,
                    qty=q_ship,
                    order_day=t,
                    expected_arrival=t + exp_lt,
                    actual_arrival=None,
                    qty_requested=q_req,
                )
                all_orders.append(order)
                open_orders[next_order_id] = order
                order_sched_day[next_order_id] = arr_day
                arrivals_by_day[arr_day].append(next_order_id)
                next_order_id += 1

            # 7. DC reorders from supplier
            lo = max(0, t + 1 - 28)
            mu_dc = sales[lo:t + 1].sum(1).mean(0)
            target = np.ceil(mu_dc * (cfg.dc_lead_time + 1 + cfg.dc_safety_days))
            oq = np.maximum(0, target - (dc_stock + dc_inbound)).astype(int)
            dc_planned[min(t + cfg.dc_lead_time, pad - 1)] += oq
            dc_inbound += oq

            oh_hist[t], dc_hist[t] = on_hand, dc_stock

        return SimResult(
            demand=true_dem,
            sales=sales,
            lost=true_dem - sales,
            on_hand=oh_hist,
            shipped=shipped_hist,
            received=received,
            dc_stock=dc_hist,
            initial_on_hand=initial,
            faults=self.faults,
            orders=all_orders,
            requested=requested_hist,
            dc_alloc_ratio=dc_alloc_hist,
            lt_nominal=lt_nominal,
            transfers_sent=tr_sent_hist,
            transfers_received=tr_recv_hist,
            final_transfer_inbound=transfer_inbound.copy(),
            expedite_log=expedite_log,
            transfer_log=transfer_log,
        )
