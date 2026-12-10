"""Demand data structures: synthetic M5-like generator and Kaggle M5 CSV loader."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DemandData:
    demand: np.ndarray        # (T, S, K) integer units
    dates: list[str]          # length T (ISO date strings)
    stores: list[str]         # length S
    skus: list[str]           # length K


def generate_synthetic(
    n_stores: int = 10,
    n_skus: int = 200,
    days: int = 400,
    start: str = "2025-01-01",
    seed: int = 7,
) -> DemandData:
    """Generate synthetic daily retail demand [T, S, K] imitating M5 characteristics.

    Includes lognormal SKU base rates (many slow/intermittent movers), store factors,
    day-of-week weights, annual sine seasonality with per-SKU random phase, mild trend,
    chain-wide 7-day promo windows (~1.6x uplift, ~1 per 90 days per SKU), and
    negative binomial noise via a gamma-Poisson mixture.
    """
    rng = np.random.default_rng(seed)

    # Lognormal SKU base rates (many slow/intermittent movers, some fast movers)
    sku_rate = rng.lognormal(mean=-0.35, sigma=1.15, size=(1, 1, n_skus))
    sku_rate = np.clip(sku_rate, 0.05, 35.0)

    # Store traffic multipliers
    store_factor = rng.lognormal(mean=0.0, sigma=0.25, size=(1, n_stores, 1))

    # Day-of-week weights (higher Fri-Sun)
    dow_pattern = np.array([0.88, 0.86, 0.90, 0.94, 1.08, 1.22, 1.12], dtype=float)
    t_idx = np.arange(days)
    dow_w = dow_pattern[t_idx % 7][:, None, None]

    # Yearly sine seasonality with random phase and amplitude per SKU
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, 1, n_skus))
    amp = rng.uniform(0.08, 0.25, size=(1, 1, n_skus))
    season = 1.0 + amp * np.sin(2.0 * np.pi * t_idx[:, None, None] / 365.0 + phase)

    # Mild per-SKU linear trend over horizon
    slope = rng.uniform(-0.08, 0.12, size=(1, 1, n_skus))
    trend = 1.0 + slope * (t_idx[:, None, None] / max(days - 1, 1))

    # Chain-wide promo windows: 7 days, ~1.6x uplift, ~1 per 90 days per SKU
    promo = np.ones((days, 1, n_skus), dtype=float)
    n_promos_avg = max(1.0, days / 90.0)
    for k in range(n_skus):
        n_p = int(rng.poisson(n_promos_avg))
        for _ in range(n_p):
            p_start = int(rng.integers(0, max(1, days - 7)))
            uplift = float(rng.uniform(1.45, 1.75))
            promo[p_start:min(days, p_start + 7), 0, k] = np.maximum(
                promo[p_start:min(days, p_start + 7), 0, k], uplift
            )

    lam = np.maximum(1e-4, sku_rate * store_factor * dow_w * season * trend * promo)

    # Negative binomial via Gamma-Poisson mixture (overdispersion k_disp)
    k_disp = 3.0
    gamma_rate = rng.gamma(shape=k_disp, scale=lam / k_disp)
    demand = rng.poisson(gamma_rate).astype(int)

    dates = pd.date_range(start=start, periods=days, freq="D").strftime("%Y-%m-%d").tolist()
    stores = [f"STORE_{s:02d}" for s in range(n_stores)]
    skus = [f"SKU_{k:03d}" for k in range(n_skus)]
    return DemandData(demand=demand, dates=dates, stores=stores, skus=skus)


def load_m5(
    sales_path,
    calendar_path,
    n_skus: int = 200,
) -> DemandData:
    """Load Kaggle M5 sales_train_evaluation.csv and calendar.csv into DemandData.

    Keeps the top `n_skus` highest-volume items across all stores and returns
    a [T, S, K] integer demand array interchangeable with generate_synthetic().
    """
    sales_df = pd.read_csv(sales_path)
    cal_df = pd.read_csv(calendar_path)

    day_cols = [c for c in sales_df.columns if c.startswith("d_")]
    day_cols.sort(key=lambda c: int(c.split("_")[1]))

    cal_map = dict(zip(cal_df["d"].astype(str), cal_df["date"].astype(str)))
    dates = [cal_map.get(d, d) for d in day_cols]

    # Select top n_skus items by total unit volume (tie-break deterministically by item_id)
    sales_df["_total"] = sales_df[day_cols].sum(axis=1)
    item_totals = (
        sales_df.groupby("item_id", as_index=False)["_total"]
        .sum()
        .sort_values(by=["_total", "item_id"], ascending=[False, True])
    )
    top_skus = item_totals["item_id"].head(n_skus).tolist()

    sub = sales_df[sales_df["item_id"].isin(top_skus)].copy()
    stores = sorted(sub["store_id"].unique().tolist())
    skus = top_skus

    T, S, K = len(day_cols), len(stores), len(skus)
    store_idx = {s: i for i, s in enumerate(stores)}
    sku_idx = {k: i for i, k in enumerate(skus)}

    arr = np.zeros((T, S, K), dtype=int)
    vals = sub[day_cols].to_numpy(dtype=int)
    for row_i, (st_id, it_id) in enumerate(zip(sub["store_id"], sub["item_id"])):
        arr[:, store_idx[st_id], sku_idx[it_id]] = vals[row_i]

    return DemandData(demand=arr, dates=dates, stores=stores, skus=skus)
