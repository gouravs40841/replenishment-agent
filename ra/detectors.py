"""Deterministic Phase 2 exception detectors (no LLM).

All detectors operate strictly on observable PolicyState fields.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .policy import PolicyState

EXCEPTION_TYPES = (
    "projected_stockout",
    "overstock",
    "late_order",
    "demand_surge",
    "dc_constraint",
    "forecast_bias_spike",
)


@dataclass(frozen=True, slots=True)
class ExceptionEvent:
    day: int
    store: int | None          # None for DC / network-wide SKU exceptions
    sku: int
    exc_type: str
    severity_units: float      # expected lost units (or excess units for overstock)
    evidence: dict = field(default_factory=dict)


@dataclass
class DetectorConfig:
    base_window: int = 28
    base_lag: int = 7                 # lag baseline so recent surge does not contaminate itself
    z_safety: float = 1.65

    # 1. Projected stockout
    stockout_min_lost_units: float = 2.0
    stockout_ss_fraction: float = 0.0

    # 2. Overstock
    overstock_doc_threshold: float = 25.0
    overstock_min_units: int = 15
    overstock_trend_cap: float = 1.20

    # 3. Late order
    late_grace_days: int = 1          # after Step 1 receipts, >=1 clears normal +-1d jitter
    lt_drift_window: int = 10
    lt_drift_min_receipts: int = 3
    lt_drift_days: float = 1.5

    # 4. Demand surge
    surge_window: int = 3
    surge_ratio_threshold: float = 1.85
    surge_daily_ratio: float = 1.50
    surge_min_elevated_days: int = 2
    surge_z_threshold: float = 2.5
    surge_min_units: float = 6.0

    # 5. DC constraint
    dc_alloc_threshold: float = 0.999
    dc_cover_days_threshold: float = 2.5
    dc_min_network_daily_demand: float = 2.0

    # 6. Forecast bias spike
    bias_window: int = 7
    bias_ts_threshold: float = 5.0
    bias_min_cum_error: float = 6.0
    bias_min_rel_error: float = 0.45


def _estimate_dow_multipliers(sales_hist: np.ndarray, end_excl: int) -> np.ndarray:
    """Estimate 7-day seasonal factors from pooled network sales prior to `end_excl`."""
    if end_excl < 14:
        return np.ones(7, float)
    daily_tot = sales_hist[:end_excl].sum(axis=(1, 2)).astype(float)
    overall = daily_tot.mean()
    if overall <= 0:
        return np.ones(7, float)
    days = np.arange(end_excl) % 7
    mult = np.ones(7, float)
    for dow in range(7):
        vals = daily_tot[days == dow]
        if len(vals) > 0:
            mult[dow] = vals.mean() / overall
    return np.clip(mult, 0.5, 2.0)


class DetectorSuite:
    """Runs all six replenishment exception detectors on a single day's PolicyState."""

    def __init__(self, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig()

    def detect(self, st: PolicyState) -> list[ExceptionEvent]:
        events: list[ExceptionEvent] = []
        t = st.t
        S, K = st.on_hand.shape
        cfg = self.cfg

        lo_rec = max(0, t + 1 - cfg.base_window)
        h_rec = st.sales_hist[lo_rec:t + 1]
        mu_rec = h_rec.mean(axis=0)
        sd_rec = h_rec.std(axis=0)

        lag_end = max(1, t + 1 - cfg.base_lag)
        lag_start = max(0, lag_end - cfg.base_window)
        h_base = st.sales_hist[lag_start:lag_end]
        mu_base = h_base.mean(axis=0)
        sd_base = h_base.std(axis=0)
        dow_mult = _estimate_dow_multipliers(st.sales_hist, lag_end)

        reliable_in_L = np.zeros((S, K), float)
        overdue_qty = np.zeros((S, K), int)
        overdue_cnt = np.zeros((S, K), int)
        max_days_late = np.zeros((S, K), int)
        lt_int = np.rint(st.lt_mean).astype(int)

        for o in st.open_orders:
            days_late = t - o.expected_arrival
            if days_late >= cfg.late_grace_days:
                overdue_qty[o.store, o.sku] += o.qty
                overdue_cnt[o.store, o.sku] += 1
                if days_late > max_days_late[o.store, o.sku]:
                    max_days_late[o.store, o.sku] = days_late
            elif o.expected_arrival <= t + lt_int[o.store, o.sku]:
                reliable_in_L[o.store, o.sku] += o.qty

        events.extend(self._detect_projected_stockout(st, mu_rec, sd_rec, reliable_in_L, overdue_qty))
        events.extend(self._detect_overstock(st, mu_rec, sd_rec))
        events.extend(self._detect_late_order(st, mu_rec, overdue_qty, overdue_cnt, max_days_late))

        if t + 1 >= cfg.base_lag + cfg.surge_window:
            events.extend(self._detect_demand_surge(st, mu_base, sd_base, dow_mult))

        events.extend(self._detect_dc_constraint(st, mu_rec))

        if t + 1 >= cfg.base_lag + cfg.bias_window:
            events.extend(self._detect_forecast_bias(st, mu_base, dow_mult))

        return events

    def _detect_projected_stockout(
        self,
        st: PolicyState,
        mu: np.ndarray,
        sd: np.ndarray,
        reliable_in_L: np.ndarray,
        overdue_qty: np.ndarray,
    ) -> list[ExceptionEvent]:
        cfg = self.cfg
        L = st.lt_mean
        forecast_L = mu * L
        ss = cfg.z_safety * sd * np.sqrt(L)
        tr_inb = st.transfer_inbound if st.transfer_inbound is not None else 0
        proj_end = st.on_hand + reliable_in_L + tr_inb - forecast_L
        exp_lost = np.maximum(0.0, -proj_end)

        mask = (proj_end < cfg.stockout_ss_fraction * ss) & (exp_lost >= cfg.stockout_min_lost_units)
        si, ki = np.nonzero(mask)
        out = []
        for s, k in zip(si.tolist(), ki.tolist()):
            out.append(ExceptionEvent(
                day=st.t,
                store=s,
                sku=k,
                exc_type="projected_stockout",
                severity_units=round(float(exp_lost[s, k]), 2),
                evidence={
                    "on_hand": int(st.on_hand[s, k]),
                    "reliable_inbound_L": int(reliable_in_L[s, k]),
                    "overdue_inbound": int(overdue_qty[s, k]),
                    "forecast_L": round(float(forecast_L[s, k]), 2),
                    "safety_stock": round(float(ss[s, k]), 2),
                    "projected_end_inv": round(float(proj_end[s, k]), 2),
                    "lt_mean": float(L[s, k]),
                },
            ))
        return out

    def _detect_overstock(
        self,
        st: PolicyState,
        mu_28: np.ndarray,
        sd_28: np.ndarray,
    ) -> list[ExceptionEvent]:
        cfg = self.cfg
        mu_7 = st.sales_hist[max(0, st.t + 1 - 7):st.t + 1].mean(axis=0)
        inv_pos = st.on_hand + st.inbound
        doc = inv_pos / np.maximum(mu_28, 1e-6)
        no_surge = mu_7 <= cfg.overstock_trend_cap * np.maximum(mu_28, 1e-6)
        mask = (
            (mu_28 > 0.0)
            & (doc > cfg.overstock_doc_threshold)
            & (st.on_hand >= cfg.overstock_min_units)
            & no_surge
        )
        L = st.lt_mean + 1.0
        target = mu_28 * L + cfg.z_safety * sd_28 * np.sqrt(L)
        excess = np.maximum(0.0, inv_pos - target)

        si, ki = np.nonzero(mask)
        out = []
        for s, k in zip(si.tolist(), ki.tolist()):
            out.append(ExceptionEvent(
                day=st.t,
                store=s,
                sku=k,
                exc_type="overstock",
                severity_units=round(float(excess[s, k]), 2),
                evidence={
                    "on_hand": int(st.on_hand[s, k]),
                    "inbound": int(st.inbound[s, k]),
                    "days_of_cover": round(float(doc[s, k]), 1),
                    "mu_28": round(float(mu_28[s, k]), 2),
                    "mu_7": round(float(mu_7[s, k]), 2),
                    "excess_units": round(float(excess[s, k]), 2),
                },
            ))
        return out

    def _detect_late_order(
        self,
        st: PolicyState,
        mu: np.ndarray,
        overdue_qty: np.ndarray,
        overdue_cnt: np.ndarray,
        max_days_late: np.ndarray,
    ) -> list[ExceptionEvent]:
        cfg = self.cfg
        cutoff = st.t - cfg.lt_drift_window
        lane_lts: dict[tuple[int, int], list[int]] = defaultdict(list)
        for o in st.recent_receipts:
            if o.actual_arrival is not None and o.actual_arrival >= cutoff:
                lane_lts[(o.store, o.sku)].append(o.actual_arrival - o.order_day)

        drift_lanes: dict[tuple[int, int], tuple[float, int]] = {}
        for (s, k), lts in lane_lts.items():
            if len(lts) >= cfg.lt_drift_min_receipts:
                avg_lt = float(sum(lts)) / len(lts)
                if avg_lt - st.lt_mean[s, k] >= cfg.lt_drift_days:
                    drift_lanes[(s, k)] = (avg_lt, len(lts))

        overdue_lanes = set(zip(*np.nonzero(overdue_cnt > 0)))
        flagged = overdue_lanes | set(drift_lanes.keys())

        out = []
        for s, k in sorted(flagged):
            avg_lt, n_rec = drift_lanes.get((s, k), (float(st.lt_mean[s, k]), 0))
            delay_days = max(float(max_days_late[s, k]), max(0.0, avg_lt - float(st.lt_mean[s, k])))
            burn = float(mu[s, k]) * (float(st.lt_mean[s, k]) + delay_days)
            sev = max(0.0, burn - float(st.on_hand[s, k]))
            if sev == 0.0:
                sev = min(float(overdue_qty[s, k]), float(mu[s, k]) * delay_days)
            out.append(ExceptionEvent(
                day=st.t,
                store=int(s),
                sku=int(k),
                exc_type="late_order",
                severity_units=round(float(sev), 2),
                evidence={
                    "overdue_orders": int(overdue_cnt[s, k]),
                    "overdue_units": int(overdue_qty[s, k]),
                    "max_days_late": int(max_days_late[s, k]),
                    "recent_avg_lt": round(avg_lt, 2),
                    "recent_receipt_count": int(n_rec),
                    "lt_nominal": float(st.lt_mean[s, k]),
                },
            ))
        return out

    def _detect_demand_surge(
        self,
        st: PolicyState,
        mu_base: np.ndarray,
        sd_base: np.ndarray,
        dow_mult: np.ndarray,
    ) -> list[ExceptionEvent]:
        cfg = self.cfg
        W = cfg.surge_window
        t = st.t
        days = np.arange(t - W + 1, t + 1)
        weights = dow_mult[days % 7][:, None, None]
        obs_win = st.sales_hist[t - W + 1:t + 1].astype(float)
        exp_win = mu_base[None, :, :] * weights

        obs_sum = obs_win.sum(axis=0)
        exp_sum = exp_win.sum(axis=0)
        ratio = obs_sum / np.maximum(exp_sum, 1e-6)
        denom_sd = np.maximum(sd_base * np.sqrt(W), np.sqrt(np.maximum(exp_sum, 1.0)))
        z_score = (obs_sum - exp_sum) / denom_sd

        elevated_days = ((obs_win >= cfg.surge_daily_ratio * exp_win) & (obs_win >= exp_win + 1.0)).sum(axis=0)
        chain_med_ratio = np.median(ratio, axis=0)

        mask = (
            (mu_base > 0.0)
            & (obs_sum >= cfg.surge_min_units)
            & (ratio >= cfg.surge_ratio_threshold)
            & (z_score >= cfg.surge_z_threshold)
            & (elevated_days >= cfg.surge_min_elevated_days)
        )
        excess_daily = np.maximum(0.0, (obs_sum - exp_sum) / W)
        sev = excess_daily * st.lt_mean

        si, ki = np.nonzero(mask)
        out = []
        for s, k in zip(si.tolist(), ki.tolist()):
            out.append(ExceptionEvent(
                day=t,
                store=s,
                sku=k,
                exc_type="demand_surge",
                severity_units=round(float(sev[s, k]), 2),
                evidence={
                    "obs_sum": int(obs_sum[s, k]),
                    "exp_sum": round(float(exp_sum[s, k]), 2),
                    "ratio": round(float(ratio[s, k]), 2),
                    "z_score": round(float(z_score[s, k]), 2),
                    "elevated_days": int(elevated_days[s, k]),
                    "window_days": W,
                    "chain_median_ratio": round(float(chain_med_ratio[k]), 2),
                },
            ))
        return out

    def _detect_dc_constraint(
        self,
        st: PolicyState,
        mu_rec: np.ndarray,
    ) -> list[ExceptionEvent]:
        cfg = self.cfg
        K = st.dc_stock.shape[0]
        alloc = st.dc_alloc_ratio if st.dc_alloc_ratio is not None else np.ones(K, float)
        open_req = st.dc_open_req if st.dc_open_req is not None else np.zeros(K, float)
        mu_net = mu_rec.sum(axis=0)
        dc_cover = st.dc_stock / np.maximum(mu_net, 1e-6)

        rationed = alloc < cfg.dc_alloc_threshold
        under_req = (open_req > 0) & (st.dc_stock < open_req)
        low_cover = (mu_net >= cfg.dc_min_network_daily_demand) & (dc_cover < cfg.dc_cover_days_threshold)
        mask = rationed | under_req | low_cover

        out = []
        for k in np.nonzero(mask)[0].tolist():
            unfilled = float(open_req[k]) * (1.0 - float(alloc[k]))
            cover_gap = max(0.0, (cfg.dc_cover_days_threshold - float(dc_cover[k])) * float(mu_net[k]))
            req_gap = max(0.0, float(open_req[k]) - float(st.dc_stock[k]))
            sev = max(unfilled, cover_gap, req_gap)
            out.append(ExceptionEvent(
                day=st.t,
                store=None,
                sku=k,
                exc_type="dc_constraint",
                severity_units=round(float(sev), 2),
                evidence={
                    "dc_stock": int(st.dc_stock[k]),
                    "dc_alloc_ratio": round(float(alloc[k]), 3),
                    "prev_open_req": int(open_req[k]),
                    "network_daily_demand": round(float(mu_net[k]), 2),
                    "dc_cover_days": round(float(dc_cover[k]), 2),
                    "rationed": bool(rationed[k]),
                },
            ))
        return out

    def _detect_forecast_bias(
        self,
        st: PolicyState,
        mu_base: np.ndarray,
        dow_mult: np.ndarray,
    ) -> list[ExceptionEvent]:
        cfg = self.cfg
        W = cfg.bias_window
        t = st.t
        days = np.arange(t - W + 1, t + 1)
        weights = dow_mult[days % 7][:, None, None]
        obs_win = st.sales_hist[t - W + 1:t + 1].astype(float)
        exp_win = mu_base[None, :, :] * weights

        err = obs_win - exp_win
        cum_err = err.sum(axis=0)
        mad = np.abs(err).mean(axis=0)
        ts = cum_err / np.maximum(mad, 1.0)
        exp_sum = exp_win.sum(axis=0)
        rel_err = np.abs(cum_err) / np.maximum(exp_sum, 1.0)

        mask = (
            (mu_base > 0.0)
            & (np.abs(ts) >= cfg.bias_ts_threshold)
            & (np.abs(cum_err) >= cfg.bias_min_cum_error)
            & (rel_err >= cfg.bias_min_rel_error)
        )
        sev = (np.abs(cum_err) / W) * st.lt_mean

        si, ki = np.nonzero(mask)
        out = []
        for s, k in zip(si.tolist(), ki.tolist()):
            direction = "under_forecast" if cum_err[s, k] > 0 else "over_forecast"
            out.append(ExceptionEvent(
                day=t,
                store=s,
                sku=k,
                exc_type="forecast_bias_spike",
                severity_units=round(float(sev[s, k]), 2),
                evidence={
                    "tracking_signal": round(float(ts[s, k]), 2),
                    "cum_error": round(float(cum_err[s, k]), 2),
                    "mad": round(float(mad[s, k]), 2),
                    "direction": direction,
                    "window_days": W,
                },
            ))
        return out


class ObservingPolicy:
    """Wraps any policy to run DetectorSuite daily on PolicyState without altering orders."""

    def __init__(self, inner_policy, detector_suite: DetectorSuite | None = None, warmup: int = 35):
        self.inner_policy = inner_policy
        self.detector_suite = detector_suite or DetectorSuite()
        self.warmup = warmup
        self.exceptions: list[ExceptionEvent] = []

    def order_quantities(self, st: PolicyState):
        if st.t >= self.warmup:
            self.exceptions.extend(self.detector_suite.detect(st))
        return self.inner_policy.order_quantities(st)


def exceptions_to_dataframe(events: list[ExceptionEvent]) -> pd.DataFrame:
    """Convert ExceptionEvent list into a flat table for analysis and reporting."""
    if not events:
        return pd.DataFrame(columns=["day", "store", "sku", "exc_type", "severity_units", "evidence"])
    return pd.DataFrame([
        {
            "day": e.day,
            "store": e.store,
            "sku": e.sku,
            "exc_type": e.exc_type,
            "severity_units": e.severity_units,
            "evidence": e.evidence,
        }
        for e in events
    ])
