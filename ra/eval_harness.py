"""Phase 6 multi-seed 3-arm evaluation harness."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .agent import AgentConfig, AgenticReplenishmentPolicy, MockLLMBackend
from .costs import CostConfig, compute_run_costs
from .data import DemandData, generate_synthetic, load_m5
from .diagnosis import evaluate_diagnoses
from .faults import KINDS, Fault, generate_faults
from .governance import GovernanceConfig
from .memory import DecisionMemory
from .metrics import summarize
from .policy import BaselinePolicy
from .rule_policy import RuleBasedExceptionPolicy
from .sim import SimConfig, Simulator

DEFAULT_SEEDS: tuple[tuple[int, int, int], ...] = (
    (7, 11, 3),
    (17, 21, 13),
    (27, 31, 23),
    (37, 41, 33),
    (47, 51, 43),
)


@dataclass(frozen=True)
class EvalConfig:
    n_stores: int = 10
    n_skus: int = 200
    days: int = 400
    n_faults: int = 12
    warmup: int = 35
    echo_days: int = 10
    seeds: tuple[tuple[int, int, int], ...] = DEFAULT_SEEDS
    m5_sales_path: str | None = None
    m5_calendar_path: str | None = None
    m5_store_limit: int | None = None


def summarize_affected_lanes(res, faults: list[Fault], echo_days: int = 10) -> dict[str, Any]:
    """Measure fill rate and lost units strictly on fault-affected lanes (window + echo)."""
    T, S, K = res.demand.shape
    any_mask = np.zeros((T, S, K), dtype=bool)
    by_kind: dict[str, dict[str, float]] = {}

    for kind in KINDS:
        kind_mask = np.zeros((T, S, K), dtype=bool)
        for f in faults:
            if f.kind != kind:
                continue
            lo = max(0, f.start)
            hi = min(T, f.end + echo_days)
            if hi <= lo:
                continue
            kind_mask[np.ix_(range(lo, hi), f.stores, f.skus)] = True
            any_mask[np.ix_(range(lo, hi), f.stores, f.skus)] = True

        dem = float(res.demand[kind_mask].sum())
        sales = float(res.sales[kind_mask].sum())
        lost = float(res.lost[kind_mask].sum())
        by_kind[kind] = {
            "fill_rate": round(sales / dem, 4) if dem > 0 else 1.0,
            "lost_units": int(lost),
            "demand_units": int(dem),
        }

    all_dem = float(res.demand[any_mask].sum())
    all_sales = float(res.sales[any_mask].sum())
    all_lost = float(res.lost[any_mask].sum())
    return {
        "affected_fill_rate": round(all_sales / all_dem, 4) if all_dem > 0 else 1.0,
        "affected_lost_units": int(all_lost),
        "by_kind": by_kind,
    }


def _load_data_for_seed(cfg: EvalConfig, data_seed: int) -> DemandData:
    if cfg.m5_sales_path and cfg.m5_calendar_path:
        data = load_m5(cfg.m5_sales_path, cfg.m5_calendar_path, n_skus=cfg.n_skus)
        if cfg.m5_store_limit is not None and cfg.m5_store_limit < data.demand.shape[1]:
            n_s = cfg.m5_store_limit
            data = replace(data, demand=data.demand[:, :n_s, :], stores=data.stores[:n_s])
        return data
    return generate_synthetic(
        n_stores=cfg.n_stores,
        n_skus=cfg.n_skus,
        days=cfg.days,
        seed=data_seed,
    )


def _flatten_arm_run(
    res,
    faults: list[Fault],
    cost_cfg: CostConfig,
    warmup: int,
    echo_days: int,
    planner_touches: int = 0,
    diagnoses: list | None = None,
    llm_calls: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    memory_stats: dict | None = None,
) -> dict[str, Any]:
    svc = summarize(res, warmup=warmup)
    aff = summarize_affected_lanes(res, faults, echo_days=echo_days)
    costs = compute_run_costs(res, cost_cfg, warmup=warmup, planner_touches=planner_touches)
    diag = evaluate_diagnoses(diagnoses, faults, echo_days=echo_days) if diagnoses is not None else None

    return {
        "fill_rate": round(svc["fill_rate"], 5),
        "stockout_rate": round(svc["stockout_rate"], 5),
        "lost_units": svc["lost_units"],
        "avg_inventory_units": round(svc["avg_inventory_units"], 2),
        "days_of_cover": round(svc["days_of_cover"], 3),
        "affected_fill_rate": aff["affected_fill_rate"],
        "affected_lost_units": aff["affected_lost_units"],
        "slip_fill_rate": aff["by_kind"]["lead_time_slip"]["fill_rate"],
        "spike_fill_rate": aff["by_kind"]["demand_spike"]["fill_rate"],
        "dc_shortage_fill_rate": aff["by_kind"]["dc_shortage"]["fill_rate"],
        "total_cost": costs["total_cost"],
        "holding_cost": costs["holding_cost"],
        "lost_margin_cost": costs["lost_margin_cost"],
        "expedite_cost": costs["expedite_cost"],
        "transfer_cost": costs["transfer_cost"],
        "planner_touch_cost": costs["planner_touch_cost"],
        "expedite_count": costs["expedite_count"],
        "transfer_count": costs["transfer_count"],
        "planner_touches": int(planner_touches),
        "diagnosis_accuracy": diag["accuracy"] if diag else None,
        "episode_correct_diagnosis_rate": diag["episode_correct_diagnosis_rate"] if diag else None,
        "llm_calls": int(llm_calls),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "assumption_hold_rate": (memory_stats or {}).get("assumption_hold_rate"),
    }


AGGREGATE_KEYS = (
    "fill_rate",
    "stockout_rate",
    "lost_units",
    "avg_inventory_units",
    "days_of_cover",
    "affected_fill_rate",
    "affected_lost_units",
    "slip_fill_rate",
    "spike_fill_rate",
    "dc_shortage_fill_rate",
    "total_cost",
    "holding_cost",
    "lost_margin_cost",
    "expedite_cost",
    "transfer_cost",
    "planner_touches",
    "diagnosis_accuracy",
    "episode_correct_diagnosis_rate",
    "llm_calls",
    "assumption_hold_rate",
)


def aggregate_seed_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    summary: dict[str, dict[str, float | None]] = {}
    for k in AGGREGATE_KEYS:
        vals = [float(r[k]) for r in runs if r.get(k) is not None]
        if not vals:
            summary[k] = {"mean": None, "std": None, "min": None, "max": None}
            continue
        arr = np.asarray(vals, dtype=float)
        summary[k] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }
    return summary


def build_honest_findings(agg: dict[str, dict[str, dict[str, float | None]]]) -> list[str]:
    base, rule, agent = agg["baseline"], agg["rule_based"], agg["agent"]
    findings: list[str] = []

    def _m(arm, key):
        return arm[key]["mean"]

    aff_vs_base = (_m(agent, "affected_fill_rate") - _m(base, "affected_fill_rate")) * 100.0
    cost_vs_base = _m(agent, "total_cost") - _m(base, "total_cost")
    findings.append(
        f"Agent vs. Baseline: affected-lane fill rate changed by {aff_vs_base:+.2f} pp "
        f"({_m(base, 'affected_fill_rate'):.4f} -> {_m(agent, 'affected_fill_rate'):.4f}); "
        f"total cost changed by ${cost_vs_base:+,.2f} "
        f"(${_m(base, 'total_cost'):,.2f} -> ${_m(agent, 'total_cost'):,.2f})."
    )

    aff_vs_rule = (_m(agent, "affected_fill_rate") - _m(rule, "affected_fill_rate")) * 100.0
    cost_vs_rule = _m(agent, "total_cost") - _m(rule, "total_cost")
    lost_vs_rule = _m(agent, "lost_units") - _m(rule, "lost_units")

    if cost_vs_rule < -1.0 and aff_vs_rule >= -0.05:
        findings.append(
            f"Agent OUTPERFORMS Rule-Based on total cost (${cost_vs_rule:+,.2f}) with "
            f"affected-lane fill rate delta {aff_vs_rule:+.2f} pp and {lost_vs_rule:+.1f} lost units."
        )
    elif aff_vs_rule > 0.15 and cost_vs_rule <= 50.0:
        findings.append(
            f"Agent IMPROVES affected-lane service over Rule-Based ({aff_vs_rule:+.2f} pp, "
            f"{lost_vs_rule:+.1f} lost units) at a cost delta of ${cost_vs_rule:+,.2f}."
        )
    else:
        findings.append(
            f"HONEST FINDING — Agent does NOT beat Rule-Based on pure operational metrics: "
            f"affected-lane fill rate delta is {aff_vs_rule:+.2f} pp, lost units delta is {lost_vs_rule:+.1f}, "
            f"and total cost delta is ${cost_vs_rule:+,.2f} (with {_m(agent, 'planner_touches'):.1f} planner touches/run vs 0 for unguarded rules). "
            f"Value of the agentic layer in this configuration is governance, explainability, and closed-loop decision memory rather than raw service lift."
        )

    r_acc, a_acc = _m(rule, "diagnosis_accuracy"), _m(agent, "diagnosis_accuracy")
    if r_acc is not None and a_acc is not None:
        acc_diff = (a_acc - r_acc) * 100.0
        verdict = "beats" if acc_diff > 0.5 else ("matches" if abs(acc_diff) <= 0.5 else "trails")
        findings.append(
            f"Diagnosis accuracy: Agent ({a_acc:.2%}) {verdict} Rule-Based ({r_acc:.2%}) "
            f"by {acc_diff:+.2f} pp across injected faults."
        )

    return findings


def run_evaluation(
    eval_cfg: EvalConfig | None = None,
    cost_cfg: CostConfig | None = None,
    gov_cfg: GovernanceConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    backend_factory: Callable[[], Any] | None = None,
    persist_last_seed_db: str | None = None,
) -> dict[str, Any]:
    cfg = eval_cfg or EvalConfig()
    cost = cost_cfg or CostConfig()
    gov = gov_cfg or GovernanceConfig()
    acfg = agent_cfg or AgentConfig(warmup=cfg.warmup)
    make_backend = backend_factory or MockLLMBackend

    arm_runs: dict[str, list[dict[str, Any]]] = {"baseline": [], "rule_based": [], "agent": []}
    seed_records: list[dict[str, Any]] = []

    for idx, (data_seed, fault_seed, sim_seed) in enumerate(cfg.seeds):
        data = _load_data_for_seed(cfg, data_seed)
        T, S, K = data.demand.shape
        faults = generate_faults(T, S, K, n=cfg.n_faults, seed=fault_seed, warmup=cfg.warmup)
        sim_cfg = SimConfig(seed=sim_seed)

        base_res = Simulator(data, cfg=sim_cfg, faults=faults).run(BaselinePolicy())
        base_m = _flatten_arm_run(base_res, faults, cost, cfg.warmup, cfg.echo_days)

        rule_pol = RuleBasedExceptionPolicy(warmup=cfg.warmup)
        rule_res = Simulator(data, cfg=sim_cfg, faults=faults).run(rule_pol)
        rule_m = _flatten_arm_run(
            rule_res, faults, cost, cfg.warmup, cfg.echo_days,
            planner_touches=0, diagnoses=rule_pol.diagnoses,
        )

        is_last = idx == len(cfg.seeds) - 1
        db_target = persist_last_seed_db if (is_last and persist_last_seed_db) else ":memory:"
        mem = DecisionMemory(db_target)
        backend = make_backend()
        agent_pol = AgenticReplenishmentPolicy(
            backend=backend,
            cost_cfg=cost,
            gov_cfg=gov,
            agent_cfg=acfg,
            memory=mem,
            run_id=f"eval_s{data_seed}_f{fault_seed}",
        )
        agent_res = Simulator(data, cfg=sim_cfg, faults=faults).run(agent_pol)
        mem_stats = mem.summary_stats(run_id=agent_pol.run_id)
        agent_m = _flatten_arm_run(
            agent_res, faults, cost, cfg.warmup, cfg.echo_days,
            planner_touches=agent_pol.planner_touches,
            diagnoses=agent_pol.diagnoses,
            llm_calls=backend.calls,
            input_tokens=backend.input_tokens,
            output_tokens=backend.output_tokens,
            memory_stats=mem_stats,
        )
        mem.close()

        arm_runs["baseline"].append(base_m)
        arm_runs["rule_based"].append(rule_m)
        arm_runs["agent"].append(agent_m)
        seed_records.append({
            "seeds": {"data": data_seed, "fault": fault_seed, "sim": sim_seed},
            "shape": {"days": T, "stores": S, "skus": K},
            "baseline": base_m,
            "rule_based": rule_m,
            "agent": agent_m,
        })

    aggregated = {arm: aggregate_seed_runs(runs) for arm, runs in arm_runs.items()}
    findings = build_honest_findings(aggregated)

    return {
        "config": {
            "dataset": "m5" if cfg.m5_sales_path else "synthetic",
            "n_seeds": len(cfg.seeds),
            "seeds": [list(s) for s in cfg.seeds],
            "n_faults": cfg.n_faults,
            "warmup": cfg.warmup,
            "echo_days": cfg.echo_days,
            "cost_config": cost.__dict__,
        },
        "aggregated": aggregated,
        "findings": findings,
        "per_seed": seed_records,
    }


def format_markdown_report(results: dict[str, Any]) -> str:
    agg = results["aggregated"]
    cfg = results["config"]

    def _cell(arm: str, key: str, fmt: str = ".4f") -> str:
        item = agg[arm][key]
        if item["mean"] is None:
            return "—"
        return f"{item['mean']:{fmt}} ± {item['std']:{fmt}}"

    rows = [
        ("Network Fill Rate", "fill_rate", ".4f"),
        ("Stockout Rate", "stockout_rate", ".4f"),
        ("Total Lost Units", "lost_units", ",.1f"),
        ("Avg Inventory (units)", "avg_inventory_units", ",.1f"),
        ("Days of Cover", "days_of_cover", ".2f"),
        ("Affected-Lane Fill Rate", "affected_fill_rate", ".4f"),
        ("  ↳ Lead Time Slip Fill Rate", "slip_fill_rate", ".4f"),
        ("  ↳ Demand Spike Fill Rate", "spike_fill_rate", ".4f"),
        ("  ↳ DC Shortage Fill Rate", "dc_shortage_fill_rate", ".4f"),
        ("Total Supply Chain Cost ($)", "total_cost", ",.2f"),
        ("Planner Touches / Run", "planner_touches", ".1f"),
        ("Diagnosis Accuracy", "diagnosis_accuracy", ".4f"),
        ("Episode Correct Diagnosis Rate", "episode_correct_diagnosis_rate", ".4f"),
        ("Post-Mortem Assumption Hold Rate", "assumption_hold_rate", ".4f"),
    ]

    lines = [
        f"# Phase 6 Evaluation Report ({cfg['dataset'].upper()}, {cfg['n_seeds']} seeds)",
        "",
        "| Metric | Baseline | Rule-Based (No LLM) | Agentic Loop |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label, key, fmt in rows:
        lines.append(f"| {label} | {_cell('baseline', key, fmt)} | {_cell('rule_based', key, fmt)} | {_cell('agent', key, fmt)} |")

    lines.extend(["", "## Key Findings", ""])
    for f in results["findings"]:
        lines.append(f"- {f}")
    lines.append("")
    return "\n".join(lines)


def save_results(results: dict[str, Any], json_path: str, md_path: str | None = None) -> None:
    Path(json_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if md_path:
        Path(md_path).write_text(format_markdown_report(results), encoding="utf-8")
