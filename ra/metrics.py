import numpy as np


def summarize(res, warmup=35):
    d, s, lost, oh = (a[warmup:] for a in (res.demand, res.sales, res.lost, res.on_hand))
    has_demand = d > 0
    return {
        "fill_rate": float(s.sum() / d.sum()),
        "stockout_rate": float(((lost > 0) & has_demand).sum() / has_demand.sum()),
        "lost_units": int(lost.sum()),
        "avg_inventory_units": float(oh.sum(axis=(1, 2)).mean()),
        "days_of_cover": float(oh.sum(axis=(1, 2)).mean() / d.sum(axis=(1, 2)).mean()),
    }
