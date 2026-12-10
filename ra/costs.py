"""Centralized economic assumptions for action ranking and Phase 6 evaluation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CostConfig:
    """All supply chain cost parameters in USD per unit / per event."""
    holding_cost_per_unit_day: float = 0.02   # ~25% annual carrying cost on ~$29 unit cost
    lost_margin_per_unit: float = 4.50        # gross margin lost per unit of unmet demand
    expedite_fixed_fee: float = 15.00         # fixed carrier/handling fee per expedited order
    expedite_unit_cost: float = 0.50          # incremental expedite freight per unit
    transfer_fixed_fee: float = 12.00         # fixed dispatch fee per store-to-store transfer
    transfer_unit_cost: float = 0.40          # incremental handling/transport per transferred unit
    planner_touch_cost: float = 5.00          # operational cost per human planner escalation


def compute_run_costs(res, cfg: CostConfig | None = None, warmup: int = 35, planner_touches: int = 0) -> dict:
    """Compute itemized post-warmup supply chain costs from a SimResult."""
    c = cfg or CostConfig()
    oh_units_days = float(res.on_hand[warmup:].sum())
    lost_units = float(res.lost[warmup:].sum())

    exp_post = [e for e in getattr(res, "expedite_log", ()) if e.day >= warmup]
    tr_post = [t for t in getattr(res, "transfer_log", ()) if t.day >= warmup]

    holding_cost = oh_units_days * c.holding_cost_per_unit_day
    lost_margin_cost = lost_units * c.lost_margin_per_unit
    expedite_cost = sum(c.expedite_fixed_fee + c.expedite_unit_cost * e.qty for e in exp_post)
    transfer_cost = sum(c.transfer_fixed_fee + c.transfer_unit_cost * t.qty for t in tr_post)
    touch_cost = planner_touches * c.planner_touch_cost
    total_cost = holding_cost + lost_margin_cost + expedite_cost + transfer_cost + touch_cost

    return {
        "holding_cost": round(holding_cost, 2),
        "lost_margin_cost": round(lost_margin_cost, 2),
        "expedite_cost": round(expedite_cost, 2),
        "transfer_cost": round(transfer_cost, 2),
        "planner_touch_cost": round(touch_cost, 2),
        "total_cost": round(total_cost, 2),
        "expedite_count": len(exp_post),
        "expedite_units": int(sum(e.qty for e in exp_post)),
        "transfer_count": len(tr_post),
        "transfer_units": int(sum(t.qty for t in tr_post)),
    }
