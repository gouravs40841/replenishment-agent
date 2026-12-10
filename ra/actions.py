"""ROI-ranked replenishment action generator (Phase 3)."""
from dataclasses import dataclass, field

import numpy as np

from .costs import CostConfig
from .diagnosis import Diagnosis
from .policy import PolicyState


@dataclass(frozen=True, slots=True)
class ActionProposal:
    day: int
    store: int | None
    sku: int
    diagnosis_cause: str
    action_type: str                 # "expedite" | "transfer" | "adjust_order" | "monitor"
    params: dict = field(default_factory=dict)
    expected_lost_units_avoided: float = 0.0
    action_cost: float = 0.0
    holding_cost_delta: float = 0.0
    expected_net_value: float = 0.0
    confidence: float = 0.0
    rationale: str = ""


@dataclass
class ActionConfig:
    expedite_days_saved: int = 2
    donor_safety_cover_days: float = 2.0
    max_order_raise_mult: float = 2.5
    min_net_value_usd: float = 2.0
    overstock_hold_horizon_days: int = 10
    dc_reserve_fraction: float = 0.15


class ActionGenerator:
    """Generates and ranks candidate actions for a Diagnosis using CostConfig."""

    def __init__(self, cost_cfg: CostConfig | None = None, cfg: ActionConfig | None = None):
        self.cost = cost_cfg or CostConfig()
        self.cfg = cfg or ActionConfig()

    def propose(
        self,
        diag: Diagnosis,
        st: PolicyState,
        baseline_orders: np.ndarray,
        committed_donor: dict[tuple[int, int], int] | None = None,
        committed_dc: dict[int, int] | None = None,
        expedited_ids: set[int] | None = None,
    ) -> list[ActionProposal]:
        committed_donor = committed_donor or {}
        committed_dc = committed_dc or {}
        expedited_ids = expedited_ids or set()

        candidates: list[ActionProposal] = [
            ActionProposal(
                day=st.t, store=diag.store, sku=diag.sku, diagnosis_cause=diag.cause,
                action_type="monitor", expected_net_value=0.0, confidence=diag.confidence,
                rationale="Monitor without incurring intervention cost.",
            )
        ]

        if diag.store is None:
            return candidates

        s, k = diag.store, diag.sku
        t = st.t
        mu_28 = float(st.sales_hist[max(0, t + 1 - 28):t + 1, s, k].mean())
        mu_4 = float(st.sales_hist[max(0, t + 1 - 4):t + 1, s, k].mean())
        lt_nom = float(st.lt_mean[s, k])

        if diag.cause == "demand_spike" or (diag.cause == "compound" and "demand_spike" in (diag.secondary_cause or "")):
            mu_eff = max(mu_28, 0.7 * mu_4 + 0.3 * mu_28)
        else:
            mu_eff = max(mu_28, 0.1)

        if diag.cause == "overstock_excess":
            base_q = int(baseline_orders[s, k])
            if base_q > 0:
                hold_saved = base_q * self.cost.holding_cost_per_unit_day * self.cfg.overstock_hold_horizon_days
                candidates.append(ActionProposal(
                    day=t, store=s, sku=k, diagnosis_cause=diag.cause,
                    action_type="adjust_order",
                    params={"order_delta": -base_q, "new_order_qty": 0},
                    expected_lost_units_avoided=0.0, action_cost=0.0,
                    holding_cost_delta=-round(hold_saved, 2),
                    expected_net_value=round(hold_saved, 2),
                    confidence=diag.confidence,
                    rationale=f"Suppress baseline order of {base_q}u to bleed down overstock.",
                ))
            return sorted(candidates, key=lambda p: p.expected_net_value, reverse=True)

        tr_inb = int(st.transfer_inbound[s, k]) if st.transfer_inbound is not None else 0
        on_hand = int(st.on_hand[s, k])
        rel_inb = sum(
            o.qty for o in st.open_orders
            if o.store == s and o.sku == k and o.expected_arrival <= t + int(round(lt_nom)) and (t - o.expected_arrival) < 1
        )
        deficit = max(diag.severity_units, max(0.0, mu_eff * lt_nom - (on_hand + rel_inb + tr_inb)))

        # Candidate A: Expedite an eligible open order
        open_lane = [
            o for o in st.open_orders
            if o.store == s and o.sku == k and not o.expedited and o.order_id not in expedited_ids
        ]
        open_lane.sort(key=lambda o: (o.expected_arrival, -o.qty))
        for o in open_lane[:2]:
            days_saved = self.cfg.expedite_days_saved
            cover_days = on_hand / max(mu_eff, 1e-6)
            risk_days = max(0.0, min(float(days_saved), max(1.0, float(o.expected_arrival - t) + 2.0) - cover_days))
            if diag.cause == "lead_time_slip" or (t - o.expected_arrival) >= 1:
                risk_days = max(risk_days, min(float(days_saved), max(0.5, float(days_saved) - max(0.0, cover_days - 1.0))))
            avoided = min(float(o.qty), max(0.0, mu_eff * risk_days))
            adj_avoided = avoided * (0.5 + 0.5 * diag.confidence)
            cost = self.cost.expedite_fixed_fee + self.cost.expedite_unit_cost * o.qty
            hold_delta = o.qty * self.cost.holding_cost_per_unit_day * days_saved
            net = adj_avoided * self.cost.lost_margin_per_unit - cost - hold_delta
            candidates.append(ActionProposal(
                day=t, store=s, sku=k, diagnosis_cause=diag.cause,
                action_type="expedite",
                params={"order_id": o.order_id, "qty": o.qty, "days_saved": days_saved},
                expected_lost_units_avoided=round(adj_avoided, 2),
                action_cost=round(cost, 2),
                holding_cost_delta=round(hold_delta, 2),
                expected_net_value=round(net, 2),
                confidence=diag.confidence,
                rationale=f"Expedite open order #{o.order_id} ({o.qty}u) by {days_saved}d to cover {mu_eff:.1f}u/d burn.",
            ))

        # Candidate B: Store-to-store transfer from highest-surplus safe donor
        if deficit >= 2.0:
            best_donor = self._find_best_donor(s, k, st, committed_donor)
            if best_donor is not None:
                donor_store, donor_surplus, donor_doc = best_donor
                tr_qty = int(min(np.ceil(deficit), donor_surplus))
                if tr_qty >= 2:
                    days_covered = max(0.0, lt_nom - st.transfer_lead_time)
                    avoided = min(float(tr_qty), max(float(tr_qty) * 0.85, mu_eff * days_covered))
                    adj_avoided = avoided * (0.5 + 0.5 * diag.confidence)
                    cost = self.cost.transfer_fixed_fee + self.cost.transfer_unit_cost * tr_qty
                    hold_delta = -tr_qty * self.cost.holding_cost_per_unit_day * 2.0
                    net = adj_avoided * self.cost.lost_margin_per_unit - cost - hold_delta
                    candidates.append(ActionProposal(
                        day=t, store=s, sku=k, diagnosis_cause=diag.cause,
                        action_type="transfer",
                        params={"from_store": donor_store, "to_store": s, "sku": k, "qty": tr_qty},
                        expected_lost_units_avoided=round(adj_avoided, 2),
                        action_cost=round(cost, 2),
                        holding_cost_delta=round(hold_delta, 2),
                        expected_net_value=round(net, 2),
                        confidence=diag.confidence,
                        rationale=(
                            f"Transfer {tr_qty}u from Store {donor_store} ({donor_doc:.1f}d cover) "
                            f"arriving in {st.transfer_lead_time}d."
                        ),
                    ))

        # Candidate C: Raise today's replenishment order
        if diag.cause in ("demand_spike", "lead_time_slip", "compound"):
            dc_avail = max(0, int(st.dc_stock[k] * (1.0 - self.cfg.dc_reserve_fraction)) - committed_dc.get(k, 0))
            base_q = int(baseline_orders[s, k])
            if dc_avail > 0:
                if diag.cause == "demand_spike":
                    extra_need = int(np.ceil(max(0.0, (mu_eff - mu_28) * (lt_nom + 2.0))))
                else:
                    lt_extra = max(2.0, float(diag.evidence.get("lt_drift_days", 2.0)))
                    extra_need = int(np.ceil(mu_eff * lt_extra))
                cap = int(np.ceil(self.cfg.max_order_raise_mult * max(mu_28, 1.0) * lt_nom))
                delta = min(extra_need, dc_avail, max(0, cap - base_q))
                if delta >= 2:
                    avoided = delta * 0.65 * (0.5 + 0.5 * diag.confidence)
                    hold_delta = delta * self.cost.holding_cost_per_unit_day * 5.0
                    net = avoided * self.cost.lost_margin_per_unit - hold_delta
                    candidates.append(ActionProposal(
                        day=t, store=s, sku=k, diagnosis_cause=diag.cause,
                        action_type="adjust_order",
                        params={"order_delta": delta, "new_order_qty": base_q + delta},
                        expected_lost_units_avoided=round(avoided, 2),
                        action_cost=0.0,
                        holding_cost_delta=round(hold_delta, 2),
                        expected_net_value=round(net, 2),
                        confidence=diag.confidence,
                        rationale=f"Raise order by +{delta}u (to {base_q + delta}u) for {diag.cause}; DC has {dc_avail}u free.",
                    ))

        return sorted(candidates, key=lambda p: p.expected_net_value, reverse=True)

    def _find_best_donor(
        self,
        recipient: int,
        sku: int,
        st: PolicyState,
        committed_donor: dict[tuple[int, int], int],
    ) -> tuple[int, int, float] | None:
        S = st.on_hand.shape[0]
        lo = max(0, st.t + 1 - 28)
        lo_4 = max(0, st.t + 1 - 4)
        mu_28 = st.sales_hist[lo:st.t + 1, :, sku].mean(axis=0)
        sd_28 = st.sales_hist[lo:st.t + 1, :, sku].std(axis=0)
        mu_4 = st.sales_hist[lo_4:st.t + 1, :, sku].mean(axis=0)

        best = None
        best_doc = -1.0
        for d_store in range(S):
            if d_store == recipient:
                continue
            if mu_28[d_store] > 0 and mu_4[d_store] > 1.5 * mu_28[d_store]:
                continue
            avail_oh = int(st.on_hand[d_store, sku]) - committed_donor.get((d_store, sku), 0)
            if avail_oh <= 2:
                continue
            L_d = float(st.lt_mean[d_store, sku]) + 1.0 + self.cfg.donor_safety_cover_days
            floor_stock = int(np.ceil(mu_28[d_store] * L_d + 1.65 * sd_28[d_store] * np.sqrt(L_d)))
            surplus = avail_oh - floor_stock
            if surplus >= 2:
                doc = avail_oh / max(float(mu_28[d_store]), 0.1)
                if doc > best_doc:
                    best_doc = doc
                    best = (d_store, surplus, doc)
        return best
