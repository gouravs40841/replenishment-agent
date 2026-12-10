"""Deterministic causal diagnosis engine (Phase 3) and ground-truth scorer."""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .detectors import ExceptionEvent, _estimate_dow_multipliers
from .faults import Fault
from .policy import PolicyState

CAUSES = (
    "lead_time_slip",
    "demand_spike",
    "dc_shortage",
    "compound",
    "overstock_excess",
    "unexplained",
)


@dataclass(frozen=True, slots=True)
class Diagnosis:
    day: int
    store: int | None
    sku: int
    cause: str
    confidence: float
    severity_units: float
    trigger_types: tuple[str, ...]
    secondary_cause: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    rationale: str = ""


@dataclass
class DiagnoserConfig:
    base_window: int = 28
    base_lag: int = 7
    short_window: int = 4
    min_cause_score: float = 0.45
    compound_second_score: float = 0.55
    promo_ratio_gap: float = 1.30


class CausalDiagnoser:
    """Scores causal hypotheses using strictly observable PolicyState and daily exceptions."""

    def __init__(self, cfg: DiagnoserConfig | None = None):
        self.cfg = cfg or DiagnoserConfig()

    def diagnose_day(self, st: PolicyState, events: list[ExceptionEvent]) -> list[Diagnosis]:
        if not events:
            return []

        cfg = self.cfg
        t = st.t
        S, K = st.on_hand.shape

        lo_rec = max(0, t + 1 - cfg.base_window)
        mu_rec = st.sales_hist[lo_rec:t + 1].mean(axis=0)

        lag_end = max(1, t + 1 - cfg.base_lag)
        lag_start = max(0, lag_end - cfg.base_window)
        h_base = st.sales_hist[lag_start:lag_end]
        mu_base = h_base.mean(axis=0)
        sd_base = h_base.std(axis=0)
        dow_mult = _estimate_dow_multipliers(st.sales_hist, lag_end)

        W = min(cfg.short_window, t + 1)
        days = np.arange(t - W + 1, t + 1)
        weights = dow_mult[days % 7][:, None, None]
        obs_short = st.sales_hist[t - W + 1:t + 1].sum(axis=0).astype(float)
        exp_short = (mu_base[None, :, :] * weights).sum(axis=0)
        demand_ratio = obs_short / np.maximum(exp_short, 1e-6)
        denom_sd = np.maximum(sd_base * np.sqrt(W), np.sqrt(np.maximum(exp_short, 1.0)))
        demand_z = (obs_short - exp_short) / denom_sd
        chain_med_ratio = np.median(demand_ratio, axis=0)

        overdue_cnt = np.zeros((S, K), int)
        max_late = np.zeros((S, K), int)
        for o in st.open_orders:
            late = t - o.expected_arrival
            if late >= 1:
                overdue_cnt[o.store, o.sku] += 1
                if late > max_late[o.store, o.sku]:
                    max_late[o.store, o.sku] = late

        lane_lts: dict[tuple[int, int], list[int]] = defaultdict(list)
        for o in st.recent_receipts:
            if o.actual_arrival is not None and o.actual_arrival >= t - 10:
                lane_lts[(o.store, o.sku)].append(o.actual_arrival - o.order_day)

        lt_drift = np.zeros((S, K), float)
        for (s, k), lts in lane_lts.items():
            if len(lts) >= 2:
                lt_drift[s, k] = (sum(lts) / len(lts)) - float(st.lt_mean[s, k])

        store_late_sku_count = ((overdue_cnt > 0) | (lt_drift >= 1.5)).sum(axis=1)

        dc_alloc = st.dc_alloc_ratio if st.dc_alloc_ratio is not None else np.ones(K, float)
        dc_req = st.dc_open_req if st.dc_open_req is not None else np.zeros(K, int)
        mu_net = mu_rec.sum(axis=0)
        dc_cover = st.dc_stock / np.maximum(mu_net, 1e-6)

        grouped: dict[tuple[int | None, int], list[ExceptionEvent]] = defaultdict(list)
        for e in events:
            grouped[(e.store, e.sku)].append(e)

        diagnoses: list[Diagnosis] = []
        for (store, sku), lane_events in sorted(
            grouped.items(), key=lambda x: (x[0][0] is None, x[0][0] or -1, x[0][1])
        ):
            trig = tuple(sorted({e.exc_type for e in lane_events}))
            sev = max(e.severity_units for e in lane_events)

            if set(trig) == {"overstock"}:
                ov_ev = lane_events[0].evidence
                doc = float(ov_ev.get("days_of_cover", 0.0))
                conf = min(0.95, 0.60 + 0.01 * max(0.0, doc - 25.0))
                diagnoses.append(Diagnosis(
                    day=t, store=store, sku=sku, cause="overstock_excess",
                    confidence=round(conf, 3), severity_units=round(sev, 2),
                    trigger_types=trig, scores={"overstock_excess": round(conf, 3)},
                    evidence=dict(ov_ev),
                    rationale=f"Inventory cover at {doc:.1f}d with flat/declining recent sales.",
                ))
                continue

            if store is None:
                s_dc = self._score_dc(dc_alloc[sku], dc_cover[sku], int(st.dc_stock[sku]), int(dc_req[sku]))
                cause = "dc_shortage" if s_dc >= cfg.min_cause_score else "unexplained"
                conf = s_dc if cause == "dc_shortage" else round(1.0 - s_dc, 3)
                diagnoses.append(Diagnosis(
                    day=t, store=None, sku=sku, cause=cause,
                    confidence=round(conf, 3), severity_units=round(sev, 2),
                    trigger_types=trig, scores={"dc_shortage": round(s_dc, 3)},
                    evidence={
                        "dc_alloc_ratio": round(float(dc_alloc[sku]), 3),
                        "dc_cover_days": round(float(dc_cover[sku]), 2),
                        "dc_stock": int(st.dc_stock[sku]),
                        "dc_open_req": int(dc_req[sku]),
                    },
                    rationale=(
                        f"DC fill ratio {dc_alloc[sku]:.2f}, cover {dc_cover[sku]:.1f}d "
                        f"({int(st.dc_stock[sku])}u vs {int(dc_req[sku])}u open req)."
                    ),
                ))
                continue

            s_slip = self._score_slip(
                max_late=int(max_late[store, sku]),
                overdue_cnt=int(overdue_cnt[store, sku]),
                drift=float(lt_drift[store, sku]),
                store_late_skus=int(store_late_sku_count[store]),
                demand_ratio=float(demand_ratio[store, sku]),
            )
            s_spike, promo_flag = self._score_spike(
                ratio=float(demand_ratio[store, sku]),
                z=float(demand_z[store, sku]),
                obs_short=float(obs_short[store, sku]),
                chain_med=float(chain_med_ratio[sku]),
                receipts_on_time=(max_late[store, sku] == 0 and lt_drift[store, sku] < 1.2),
                has_surge_event=("demand_surge" in trig or "forecast_bias_spike" in trig),
            )
            s_dc = self._score_dc(dc_alloc[sku], dc_cover[sku], int(st.dc_stock[sku]), int(dc_req[sku]))

            scores = {
                "lead_time_slip": round(s_slip, 3),
                "demand_spike": round(s_spike, 3),
                "dc_shortage": round(s_dc, 3),
            }
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            top_cause, top_score = ranked[0]
            sec_cause, sec_score = ranked[1]

            if top_score < cfg.min_cause_score:
                cause = "unexplained"
                secondary = None
                conf = round(max(0.50, 1.0 - top_score), 3)
                rationale = (
                    f"No strong fault signature (max_late={int(max_late[store, sku])}d, "
                    f"dem_ratio={demand_ratio[store, sku]:.2f}, dc_alloc={dc_alloc[sku]:.2f}); "
                    f"treating as normal demand/timing variance."
                )
            elif sec_score >= cfg.compound_second_score:
                cause = "compound"
                secondary = f"{top_cause}+{sec_cause}"
                conf = round(min(0.95, 0.5 * (top_score + sec_score)), 3)
                rationale = f"Concurrent signals: {top_cause} ({top_score:.2f}) + {sec_cause} ({sec_score:.2f})."
            else:
                cause = top_cause
                secondary = sec_cause if sec_score >= 0.35 else None
                margin = top_score - sec_score
                conf = round(min(0.98, max(0.45, top_score * (0.85 + 0.15 * min(1.0, margin / 0.4)))), 3)
                rationale = self._build_rationale(
                    cause, max_late[store, sku], lt_drift[store, sku],
                    demand_ratio[store, sku], chain_med_ratio[sku], dc_alloc[sku], dc_cover[sku],
                )

            diagnoses.append(Diagnosis(
                day=t, store=store, sku=sku, cause=cause, confidence=conf,
                severity_units=round(sev, 2), trigger_types=trig,
                secondary_cause=secondary, scores=scores,
                evidence={
                    "max_days_late": int(max_late[store, sku]),
                    "overdue_orders": int(overdue_cnt[store, sku]),
                    "lt_drift_days": round(float(lt_drift[store, sku]), 2),
                    "store_late_sku_count": int(store_late_sku_count[store]),
                    "demand_ratio_4d": round(float(demand_ratio[store, sku]), 2),
                    "demand_z_4d": round(float(demand_z[store, sku]), 2),
                    "chain_median_ratio": round(float(chain_med_ratio[sku]), 2),
                    "chain_promo_suspected": bool(promo_flag),
                    "dc_alloc_ratio": round(float(dc_alloc[sku]), 3),
                    "dc_cover_days": round(float(dc_cover[sku]), 2),
                },
                rationale=rationale,
            ))

        return diagnoses

    def _score_slip(self, max_late: int, overdue_cnt: int, drift: float,
                    store_late_skus: int, demand_ratio: float) -> float:
        score = 0.0
        if max_late >= 2:
            score += 0.60
        elif max_late == 1:
            score += 0.42
        if overdue_cnt >= 2:
            score += 0.12
        if drift >= 2.0:
            score += 0.45
        elif drift >= 1.5:
            score += 0.30
        if score > 0.0 and store_late_skus >= 3:
            score += 0.15
        if score > 0.0 and demand_ratio < 1.35:
            score += 0.08
        return float(min(0.98, score))

    def _score_spike(self, ratio: float, z: float, obs_short: float, chain_med: float,
                     receipts_on_time: bool, has_surge_event: bool) -> tuple[float, bool]:
        if obs_short < 4.0 or ratio < 1.45:
            return 0.0, False
        score = 0.0
        if ratio >= 2.0 and z >= 2.5:
            score += 0.65
        elif ratio >= 1.70 and z >= 2.0:
            score += 0.48
        elif has_surge_event and ratio >= 1.50:
            score += 0.35

        rel_to_chain = ratio / max(chain_med, 1.0)
        promo_suspected = (chain_med >= 1.35 and rel_to_chain < self.cfg.promo_ratio_gap)
        if promo_suspected:
            score *= 0.45
        elif rel_to_chain >= self.cfg.promo_ratio_gap:
            score += 0.18

        if score > 0.0 and receipts_on_time:
            score += 0.12
        return float(min(0.98, score)), promo_suspected

    def _score_dc(self, alloc_ratio: float, dc_cover: float, dc_stock: int, dc_req: int) -> float:
        score = 0.0
        if alloc_ratio < 0.75:
            score += 0.85
        elif alloc_ratio < 0.99:
            score += 0.68
        if dc_req > 0 and dc_stock < dc_req:
            score += 0.25
        if dc_cover < 1.5:
            score += 0.55
        elif dc_cover < 2.5:
            score += 0.35
        return float(min(0.98, score))

    @staticmethod
    def _build_rationale(cause, max_late, drift, ratio, chain_med, alloc, dc_cover) -> str:
        if cause == "lead_time_slip":
            return f"Open order {int(max_late)}d overdue / LT drift +{drift:.1f}d while demand ratio is {ratio:.2f}x."
        if cause == "demand_spike":
            return f"Local sales running {ratio:.2f}x baseline (chain median {chain_med:.2f}x) with receipts on time."
        return f"DC fill ratio at {alloc:.2f} and DC cover down to {dc_cover:.1f}d across network."


def evaluate_diagnoses(
    diagnoses: list[Diagnosis],
    faults: list[Fault],
    echo_days: int = 10,
) -> dict:
    """Score causal diagnosis accuracy against ground-truth injected faults."""
    relevant = [d for d in diagnoses if d.cause != "overstock_excess"]
    if not relevant:
        return {"total_diagnosed": 0, "accuracy": 0.0, "episode_correct_diagnosis_rate": 0.0, "confusion": {}}

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    correct = 0

    for d in relevant:
        active_kinds = set()
        for f in faults:
            if not (f.start <= d.day < f.end + echo_days):
                continue
            if d.sku not in f.skus:
                continue
            if d.store is None:
                if f.kind == "dc_shortage":
                    active_kinds.add(f.kind)
            elif d.store in f.stores:
                active_kinds.add(f.kind)

        if not active_kinds:
            truth = "unexplained"
        elif len(active_kinds) == 1:
            truth = next(iter(active_kinds))
        else:
            truth = "compound"

        confusion[truth][d.cause] += 1
        if d.cause == truth or (d.cause == "compound" and truth in (d.secondary_cause or "")):
            correct += 1
        elif truth == "compound" and d.cause in active_kinds:
            correct += 1

    ep_correct = 0
    for f in faults:
        hit = any(
            (f.start <= d.day < f.end + echo_days)
            and (d.sku in f.skus)
            and (d.store is None if f.kind == "dc_shortage" else d.store in f.stores or d.store is None)
            and (d.cause == f.kind or (d.cause == "compound" and f.kind in (d.secondary_cause or "")))
            for d in relevant
        )
        if hit:
            ep_correct += 1

    return {
        "total_diagnosed": len(relevant),
        "accuracy": round(correct / len(relevant), 4),
        "episode_correct_diagnosis_rate": round(ep_correct / len(faults), 4) if faults else 0.0,
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }
