"""Ground-truth evaluation of Phase 2 exception detectors against injected Faults."""
import numpy as np

from .detectors import ExceptionEvent
from .faults import Fault

PRIMARY_DETECTORS: dict[str, set[str]] = {
    "lead_time_slip": {"late_order"},
    "demand_spike": {"demand_surge", "forecast_bias_spike"},
    "dc_shortage": {"dc_constraint"},
}

FAULT_DETECTORS = {"late_order", "demand_surge", "dc_constraint", "forecast_bias_spike", "projected_stockout"}


def _event_matches_fault(e: ExceptionEvent, f: Fault, echo_days: int, allowed_types: set[str]) -> bool:
    if e.exc_type not in allowed_types:
        return False
    if not (f.start <= e.day < f.end + echo_days):
        return False
    if e.sku not in f.skus:
        return False
    if e.store is None:
        return f.kind == "dc_shortage"
    return e.store in f.stores


def evaluate_detectors(
    events: list[ExceptionEvent],
    faults: list[Fault],
    T: int,
    S: int,
    K: int,
    warmup: int = 35,
    echo_days: int = 10,
) -> dict:
    """Score exception alerts against injected ground-truth faults."""
    post_warmup = [e for e in events if e.day >= warmup]

    episode_primary_hits = 0
    episode_any_hits = 0
    ttds_primary: list[int] = []
    ttds_any: list[int] = []
    by_kind: dict[str, dict] = {
        k: {"episodes": 0, "primary_hits": 0, "any_hits": 0, "lanes_total": 0,
            "lanes_primary_hits": 0, "ttds_primary": [], "ttds_any": []}
        for k in PRIMARY_DETECTORS
    }

    total_lanes = 0
    total_lanes_hit_primary = 0

    for f in faults:
        stats = by_kind[f.kind]
        stats["episodes"] += 1
        prim_types = PRIMARY_DETECTORS[f.kind]
        any_types = prim_types | {"projected_stockout"}

        prim_matches = [e for e in post_warmup if _event_matches_fault(e, f, echo_days, prim_types)]
        any_matches = [e for e in post_warmup if _event_matches_fault(e, f, echo_days, any_types)]

        if prim_matches:
            episode_primary_hits += 1
            stats["primary_hits"] += 1
            ttd = min(e.day for e in prim_matches) - f.start
            ttds_primary.append(ttd)
            stats["ttds_primary"].append(ttd)
        if any_matches:
            episode_any_hits += 1
            stats["any_hits"] += 1
            ttd_any = min(e.day for e in any_matches) - f.start
            ttds_any.append(ttd_any)
            stats["ttds_any"].append(ttd_any)

        if f.kind == "dc_shortage":
            affected = set(f.skus)
            hit_skus = {e.sku for e in prim_matches}
            n_lanes, n_hit = len(affected), len(affected & hit_skus)
        else:
            affected = {(s, k) for s in f.stores for k in f.skus}
            hit_pairs = {(e.store, e.sku) for e in prim_matches if e.store is not None}
            n_lanes, n_hit = len(affected), len(affected & hit_pairs)

        total_lanes += n_lanes
        total_lanes_hit_primary += n_hit
        stats["lanes_total"] += n_lanes
        stats["lanes_primary_hits"] += n_hit

    per_detector = {}
    fault_tp = 0
    fault_total = 0

    for det_type in sorted({e.exc_type for e in post_warmup} | FAULT_DETECTORS):
        det_events = [e for e in post_warmup if e.exc_type == det_type]
        if det_type == "overstock":
            per_detector[det_type] = {"count": len(det_events), "tp": None, "precision": None}
            continue
        tp = 0
        for e in det_events:
            matched = any(
                _event_matches_fault(
                    e, f, echo_days,
                    PRIMARY_DETECTORS[f.kind] | {"projected_stockout"},
                )
                for f in faults
            )
            if matched:
                tp += 1
        prec = float(tp / len(det_events)) if det_events else 1.0
        per_detector[det_type] = {"count": len(det_events), "tp": tp, "precision": round(prec, 4)}
        if det_type in FAULT_DETECTORS:
            fault_tp += tp
            fault_total += len(det_events)

    active_days = max(1, T - warmup)
    total_lane_days = active_days * S * K
    fault_fp = fault_total - fault_tp
    fp_per_1k = 1000.0 * fault_fp / total_lane_days

    n_faults = len(faults)
    kind_summary = {}
    for k, st in by_kind.items():
        ep = st["episodes"]
        kind_summary[k] = {
            "episodes": ep,
            "episode_recall_primary": round(st["primary_hits"] / ep, 4) if ep else 0.0,
            "episode_recall_any": round(st["any_hits"] / ep, 4) if ep else 0.0,
            "lane_recall_primary": round(st["lanes_primary_hits"] / st["lanes_total"], 4) if st["lanes_total"] else 0.0,
            "mean_ttd_primary": round(float(np.mean(st["ttds_primary"])), 2) if st["ttds_primary"] else None,
            "median_ttd_primary": round(float(np.median(st["ttds_primary"])), 2) if st["ttds_primary"] else None,
            "mean_ttd_any": round(float(np.mean(st["ttds_any"])), 2) if st["ttds_any"] else None,
        }

    return {
        "total_events": len(post_warmup),
        "fault_detector_events": fault_total,
        "fault_detector_tp": fault_tp,
        "overall_precision": round(fault_tp / fault_total, 4) if fault_total else 1.0,
        "fp_per_1k_lane_days": round(fp_per_1k, 4),
        "episode_recall_primary": round(episode_primary_hits / n_faults, 4) if n_faults else 0.0,
        "episode_recall_any": round(episode_any_hits / n_faults, 4) if n_faults else 0.0,
        "lane_recall_primary": round(total_lanes_hit_primary / total_lanes, 4) if total_lanes else 0.0,
        "mean_ttd_primary": round(float(np.mean(ttds_primary)), 2) if ttds_primary else None,
        "median_ttd_primary": round(float(np.median(ttds_primary)), 2) if ttds_primary else None,
        "by_fault_kind": kind_summary,
        "by_detector": per_detector,
    }
