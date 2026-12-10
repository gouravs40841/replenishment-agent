"""Hard constraint Critic engine and human-in-the-loop / simulated approval governance."""
from dataclasses import dataclass, field

from .actions import ActionProposal
from .memory import DecisionMemory
from .policy import PolicyState


@dataclass(frozen=True)
class GovernanceConfig:
    auto_approve_max_cost: float = 40.0
    auto_approve_min_confidence: float = 0.72
    escalate_cost_threshold: float = 95.0
    daily_intervention_budget: float = 350.0
    max_daily_expedites: int = 10
    max_daily_transfers: int = 10
    min_net_value_usd: float = 2.0
    donor_min_cover_days: float = 3.0
    dc_reserve_fraction: float = 0.10
    memory_min_samples: int = 2
    memory_warn_hold_rate: float = 0.35


@dataclass
class DailyCommitmentState:
    committed_donor: dict[tuple[int, int], int] = field(default_factory=dict)
    committed_dc: dict[int, int] = field(default_factory=dict)
    expedited_order_ids: set[int] = field(default_factory=set)
    daily_spend: float = 0.0
    expedite_count: int = 0
    transfer_count: int = 0

    def commit(self, prop: ActionProposal) -> None:
        if prop.action_type == "expedite":
            self.expedited_order_ids.add(int(prop.params["order_id"]))
            self.daily_spend += prop.action_cost
            self.expedite_count += 1
        elif prop.action_type == "transfer":
            fs = int(prop.params["from_store"])
            sku = int(prop.params["sku"])
            qty = int(prop.params["qty"])
            self.committed_donor[(fs, sku)] = self.committed_donor.get((fs, sku), 0) + qty
            self.daily_spend += prop.action_cost
            self.transfer_count += 1
        elif prop.action_type == "adjust_order":
            delta = int(prop.params.get("order_delta", 0))
            if delta > 0:
                self.committed_dc[prop.sku] = self.committed_dc.get(prop.sku, 0) + delta


@dataclass(frozen=True)
class CriticVerdict:
    passed: bool
    violations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    summary: str = ""


@dataclass(frozen=True)
class ApprovalDecision:
    status: str
    approved_by: str
    execute: bool
    planner_touch: bool
    reason: str


class CriticEngine:
    """Deterministic constraint checker: budget, DC availability, double-counted stock, ROI, memory."""

    def __init__(self, cfg: GovernanceConfig | None = None, memory: DecisionMemory | None = None):
        self.cfg = cfg or GovernanceConfig()
        self.memory = memory

    def verify(
        self,
        prop: ActionProposal,
        st: PolicyState,
        commitments: DailyCommitmentState,
    ) -> CriticVerdict:
        cfg = self.cfg
        violations: list[str] = []
        warnings: list[str] = []

        if prop.action_type == "monitor":
            return CriticVerdict(passed=True, summary="Monitor action passes all constraints.")

        if prop.action_cost > 0 and prop.expected_net_value < cfg.min_net_value_usd:
            violations.append(
                f"Expected net value (${prop.expected_net_value:.2f}) below minimum ROI floor (${cfg.min_net_value_usd:.2f})."
            )

        if prop.action_cost > 0 and (commitments.daily_spend + prop.action_cost) > cfg.daily_intervention_budget:
            violations.append(
                f"Daily spend ${commitments.daily_spend + prop.action_cost:.2f} exceeds budget ${cfg.daily_intervention_budget:.2f}."
            )

        if prop.action_type == "expedite":
            oid = int(prop.params.get("order_id", -1))
            if commitments.expedite_count >= cfg.max_daily_expedites:
                violations.append(f"Daily expedite cap ({cfg.max_daily_expedites}) reached.")
            if oid in commitments.expedited_order_ids:
                violations.append(f"Order #{oid} already expedited today.")
            matching = [o for o in st.open_orders if o.order_id == oid]
            if not matching:
                violations.append(f"Order #{oid} is not an active open order.")
            elif matching[0].expedited:
                violations.append(f"Order #{oid} was already expedited on day {matching[0].expedited_day}.")

        elif prop.action_type == "transfer":
            fs = int(prop.params.get("from_store", -1))
            ts = int(prop.params.get("to_store", -1))
            sku = int(prop.params.get("sku", -1))
            qty = int(prop.params.get("qty", 0))
            S, K = st.on_hand.shape
            if commitments.transfer_count >= cfg.max_daily_transfers:
                violations.append(f"Daily transfer cap ({cfg.max_daily_transfers}) reached.")
            if not (0 <= fs < S and 0 <= ts < S and 0 <= sku < K) or fs == ts or qty <= 0:
                violations.append("Invalid transfer store/SKU/quantity parameters.")
            else:
                avail = int(st.on_hand[fs, sku]) - commitments.committed_donor.get((fs, sku), 0)
                if qty > avail:
                    violations.append(
                        f"Double-counted donor stock: requested {qty}u from Store {fs}, only {avail}u uncommitted."
                    )
                else:
                    lo = max(0, st.t + 1 - 28)
                    donor_mu = float(st.sales_hist[lo:st.t + 1, fs, sku].mean())
                    post_cover = (avail - qty) / max(donor_mu, 0.1)
                    if donor_mu > 0.2 and post_cover < cfg.donor_min_cover_days:
                        violations.append(
                            f"Donor Store {fs} post-transfer cover ({post_cover:.1f}d) drops below {cfg.donor_min_cover_days:.1f}d floor."
                        )

        elif prop.action_type == "adjust_order":
            delta = int(prop.params.get("order_delta", 0))
            if delta > 0:
                dc_free = int(st.dc_stock[prop.sku] * (1.0 - cfg.dc_reserve_fraction)) - commitments.committed_dc.get(prop.sku, 0)
                if delta > max(0, dc_free):
                    violations.append(
                        f"DC availability violated for SKU {prop.sku}: raise +{delta}u exceeds free DC pool ({max(0, dc_free)}u)."
                    )
                if st.dc_alloc_ratio is not None and float(st.dc_alloc_ratio[prop.sku]) < 0.90:
                    violations.append(
                        f"DC is actively rationing SKU {prop.sku} (fill ratio {float(st.dc_alloc_ratio[prop.sku]):.2f}); raising order will amplify rationing."
                    )

        if self.memory is not None and prop.store is not None:
            hist = self.memory.query_lessons(sku=prop.sku, store=prop.store, action_type=prop.action_type, limit=5)
            if hist["matches"] >= cfg.memory_min_samples and hist["hold_rate"] is not None:
                if hist["hold_rate"] < cfg.memory_warn_hold_rate:
                    warnings.append(
                        f"Decision Memory warning: {prop.action_type} on Store {prop.store}/SKU {prop.sku} "
                        f"held only {hist['hold_rate']:.0%} over last {hist['matches']} attempts."
                    )

        passed = len(violations) == 0
        summary = (
            "All hard constraints passed." + (f" Warnings: {'; '.join(warnings)}" if warnings else "")
            if passed else
            "Rejected by Critic: " + "; ".join(violations)
        )
        return CriticVerdict(passed=passed, violations=tuple(violations), warnings=tuple(warnings), summary=summary)


class SimulatedPlanner:
    """Implements tiered approval rules: auto-approve, escalate to planner, or reject on critic objection."""

    def __init__(self, cfg: GovernanceConfig | None = None, interactive: bool = False):
        self.cfg = cfg or GovernanceConfig()
        self.interactive = interactive

    def decide(self, prop: ActionProposal, verdict: CriticVerdict) -> ApprovalDecision:
        cfg = self.cfg

        if not verdict.passed:
            return ApprovalDecision(
                status="rejected_by_critic",
                approved_by="critic_guardrail",
                execute=False,
                planner_touch=False,
                reason=verdict.summary,
            )

        if prop.action_type == "monitor":
            return ApprovalDecision(
                status="auto_approved",
                approved_by="policy_auto",
                execute=True,
                planner_touch=False,
                reason="Monitoring requires no spend or intervention.",
            )

        if (
            prop.action_cost <= cfg.auto_approve_max_cost
            and prop.confidence >= cfg.auto_approve_min_confidence
            and not verdict.warnings
        ):
            return ApprovalDecision(
                status="auto_approved",
                approved_by="policy_auto",
                execute=True,
                planner_touch=False,
                reason=f"Auto-approved: cost ${prop.action_cost:.2f} <= ${cfg.auto_approve_max_cost:.2f}, conf {prop.confidence:.2f}.",
            )

        if self.interactive:
            return ApprovalDecision(
                status="pending_human",
                approved_by="awaiting_planner",
                execute=False,
                planner_touch=True,
                reason="Escalated to planner inbox (cost/confidence/memory threshold).",
            )

        has_mem_warning = len(verdict.warnings) > 0
        if has_mem_warning and prop.expected_net_value < 25.0:
            return ApprovalDecision(
                status="rejected_by_planner",
                approved_by="simulated_planner",
                execute=False,
                planner_touch=True,
                reason="Planner rejected due to Decision Memory failure warning and modest ROI.",
            )
        if prop.action_cost > cfg.escalate_cost_threshold and (prop.confidence < 0.65 or prop.expected_net_value < 30.0):
            return ApprovalDecision(
                status="rejected_by_planner",
                approved_by="simulated_planner",
                execute=False,
                planner_touch=True,
                reason=f"Senior escalation rejected: high spend (${prop.action_cost:.2f}) without strong confidence/ROI.",
            )
        if prop.confidence < 0.50 or prop.expected_net_value < cfg.min_net_value_usd:
            return ApprovalDecision(
                status="rejected_by_planner",
                approved_by="simulated_planner",
                execute=False,
                planner_touch=True,
                reason=f"Planner rejected: insufficient confidence ({prop.confidence:.2f}) or net value (${prop.expected_net_value:.2f}).",
            )

        status = "escalated_approved" if prop.action_cost > cfg.escalate_cost_threshold else "planner_approved"
        return ApprovalDecision(
            status=status,
            approved_by="simulated_planner",
            execute=True,
            planner_touch=True,
            reason=f"Planner approved ({status}) after review: net value ${prop.expected_net_value:.2f}, conf {prop.confidence:.2f}.",
        )
