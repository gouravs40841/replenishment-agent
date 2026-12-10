"""Compact, deterministic tool suite for the replenishment agent."""
import time
from typing import Any

import numpy as np

from .actions import ActionGenerator, ActionProposal
from .detectors import DetectorSuite, ExceptionEvent
from .diagnosis import CausalDiagnoser, Diagnosis
from .governance import CriticEngine, DailyCommitmentState
from .memory import DecisionMemory
from .policy import PolicyState


class ReplenishmentToolkit:
    """Binds daily PolicyState, live commitments, and DecisionMemory to compact LLM tools."""

    def __init__(
        self,
        st: PolicyState,
        baseline_orders: np.ndarray,
        detectors: DetectorSuite,
        diagnoser: CausalDiagnoser,
        action_gen: ActionGenerator,
        critic: CriticEngine,
        memory: DecisionMemory,
        commitments: DailyCommitmentState,
    ):
        self.st = st
        self.baseline_orders = baseline_orders
        self.detectors = detectors
        self.diagnoser = diagnoser
        self.action_gen = action_gen
        self.critic = critic
        self.memory = memory
        self.commitments = commitments

        self._last_candidates: dict[tuple[int | None, int], list[ActionProposal]] = {}
        self._cached_events: list[ExceptionEvent] | None = None

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "inspect_lane_evidence",
                "description": "Return compact inventory, sales velocity, open order lateness, lead-time drift, and DC status for one (store, sku) lane.",
                "input_schema": {
                    "type": "object",
                    "properties": {"store": {"type": "integer"}, "sku": {"type": "integer"}},
                    "required": ["store", "sku"],
                },
            },
            {
                "name": "check_network_context",
                "description": "Compare all stores for one SKU (on-hand, days of cover, 4d/28d sales ratio, DC stock) to detect chain-wide promos, DC rationing, or donor stores.",
                "input_schema": {
                    "type": "object",
                    "properties": {"sku": {"type": "integer"}},
                    "required": ["sku"],
                },
            },
            {
                "name": "run_causal_scorer",
                "description": "Run deterministic causal signature scorer on a (store, sku) lane to get baseline cause scores and confidence.",
                "input_schema": {
                    "type": "object",
                    "properties": {"store": {"type": "integer"}, "sku": {"type": "integer"}},
                    "required": ["store", "sku"],
                },
            },
            {
                "name": "query_decision_memory",
                "description": "Retrieve past approved decisions and whether their assumptions held for a SKU (optionally filtered by store, cause, or action_type).",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "integer"},
                        "store": {"type": ["integer", "null"]},
                        "cause": {"type": ["string", "null"]},
                        "action_type": {"type": ["string", "null"]},
                    },
                    "required": ["sku"],
                },
            },
            {
                "name": "generate_action_candidates",
                "description": "Generate ROI-ranked replenishment actions (expedite, transfer, adjust_order, monitor) with exact USD cost and net value.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "store": {"type": "integer"},
                        "sku": {"type": "integer"},
                        "cause": {"type": "string"},
                        "confidence": {"type": "number"},
                        "severity_units": {"type": "number"},
                    },
                    "required": ["store", "sku", "cause", "confidence", "severity_units"],
                },
            },
            {
                "name": "verify_constraints",
                "description": "Run hard Critic checks (budget, DC pool, donor double-counting, donor safety floor, memory warnings) on a candidate index.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "store": {"type": "integer"},
                        "sku": {"type": "integer"},
                        "candidate_index": {"type": "integer"},
                    },
                    "required": ["store", "sku", "candidate_index"],
                },
            },
        ]

    def execute(self, name: str, args: dict[str, Any], trace: list[dict[str, Any]]) -> dict[str, Any]:
        t0 = time.perf_counter()
        fn = getattr(self, name, None)
        if fn is None:
            result = {"error": f"Unknown tool: {name}"}
        else:
            result = fn(**args)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append({
            "role": "tool",
            "tool": name,
            "args": args,
            "output": result,
            "latency_ms": elapsed_ms,
        })
        return result

    def scan_exceptions(self) -> list[ExceptionEvent]:
        if self._cached_events is None:
            self._cached_events = self.detectors.detect(self.st)
        return self._cached_events

    def inspect_lane_evidence(self, store: int, sku: int) -> dict[str, Any]:
        st = self.st
        t = st.t
        mu_28 = float(st.sales_hist[max(0, t + 1 - 28):t + 1, store, sku].mean())
        mu_4 = float(st.sales_hist[max(0, t + 1 - 4):t + 1, store, sku].mean())
        lag_end = max(1, t + 1 - 7)
        mu_lag = float(st.sales_hist[max(0, lag_end - 28):lag_end, store, sku].mean())

        open_lane = [
            {
                "order_id": o.order_id,
                "qty": o.qty,
                "expected_arrival": o.expected_arrival,
                "days_late": max(0, t - o.expected_arrival),
                "expedited": o.expedited,
            }
            for o in st.open_orders
            if o.store == store and o.sku == sku
        ]
        rec_lts = [
            o.actual_arrival - o.order_day
            for o in st.recent_receipts
            if o.store == store and o.sku == sku and o.actual_arrival is not None
        ]
        dc_alloc = float(st.dc_alloc_ratio[sku]) if st.dc_alloc_ratio is not None else 1.0
        tr_inb = int(st.transfer_inbound[store, sku]) if st.transfer_inbound is not None else 0

        return {
            "day": t,
            "store": store,
            "sku": sku,
            "on_hand": int(st.on_hand[store, sku]),
            "inbound_dc": int(st.inbound[store, sku]),
            "inbound_transfer": tr_inb,
            "baseline_order_today": int(self.baseline_orders[store, sku]),
            "lt_nominal": float(st.lt_mean[store, sku]),
            "mu_28": round(mu_28, 2),
            "mu_lag28": round(mu_lag, 2),
            "mu_4": round(mu_4, 2),
            "ratio_4_vs_lag": round(mu_4 / max(mu_lag, 0.1), 2),
            "doc_on_hand": round(int(st.on_hand[store, sku]) / max(mu_28, 0.1), 1),
            "open_orders": open_lane[:5],
            "recent_realized_lts": rec_lts[-5:],
            "dc_stock": int(st.dc_stock[sku]),
            "dc_alloc_ratio": round(dc_alloc, 3),
        }

    def check_network_context(self, sku: int) -> dict[str, Any]:
        st = self.st
        t = st.t
        S = st.on_hand.shape[0]
        mu_28 = st.sales_hist[max(0, t + 1 - 28):t + 1, :, sku].mean(axis=0)
        mu_4 = st.sales_hist[max(0, t + 1 - 4):t + 1, :, sku].mean(axis=0)
        ratios = mu_4 / np.maximum(mu_28, 0.1)

        stores_summary = []
        for s in range(S):
            avail = int(st.on_hand[s, sku]) - self.commitments.committed_donor.get((s, sku), 0)
            stores_summary.append({
                "store": s,
                "oh_free": avail,
                "doc": round(avail / max(float(mu_28[s]), 0.1), 1),
                "ratio_4v28": round(float(ratios[s]), 2),
            })

        net_mu = float(mu_28.sum())
        dc_alloc = float(st.dc_alloc_ratio[sku]) if st.dc_alloc_ratio is not None else 1.0
        return {
            "sku": sku,
            "dc_stock": int(st.dc_stock[sku]),
            "dc_committed_today": self.commitments.committed_dc.get(sku, 0),
            "dc_cover_days": round(int(st.dc_stock[sku]) / max(net_mu, 0.1), 2),
            "dc_alloc_ratio": round(dc_alloc, 3),
            "chain_median_ratio": round(float(np.median(ratios)), 2),
            "stores": stores_summary,
        }

    def run_causal_scorer(self, store: int, sku: int) -> dict[str, Any]:
        events = [e for e in self.scan_exceptions() if e.store == store and e.sku == sku]
        if not events:
            events = [ExceptionEvent(self.st.t, store, sku, "projected_stockout", 1.0, {})]
        diags = self.diagnoser.diagnose_day(self.st, events)
        d = diags[0]
        return {
            "cause": d.cause,
            "secondary_cause": d.secondary_cause,
            "confidence": d.confidence,
            "scores": d.scores,
            "rationale": d.rationale,
            "evidence": d.evidence,
        }

    def query_decision_memory(
        self,
        sku: int,
        store: int | None = None,
        cause: str | None = None,
        action_type: str | None = None,
    ) -> dict[str, Any]:
        return self.memory.query_lessons(sku=sku, store=store, cause=cause, action_type=action_type, limit=5)

    def generate_action_candidates(
        self,
        store: int,
        sku: int,
        cause: str,
        confidence: float,
        severity_units: float,
    ) -> dict[str, Any]:
        diag = Diagnosis(
            day=self.st.t, store=store, sku=sku, cause=cause,
            confidence=float(confidence), severity_units=float(severity_units),
            trigger_types=(),
        )
        props = self.action_gen.propose(
            diag,
            self.st,
            self.baseline_orders,
            committed_donor=self.commitments.committed_donor,
            committed_dc=self.commitments.committed_dc,
            expedited_ids=self.commitments.expedited_order_ids,
        )
        self._last_candidates[(store, sku)] = props
        return {
            "candidates": [
                {
                    "index": idx,
                    "action_type": p.action_type,
                    "params": p.params,
                    "avoided_units": p.expected_lost_units_avoided,
                    "action_cost": p.action_cost,
                    "expected_net_value": p.expected_net_value,
                    "rationale": p.rationale,
                }
                for idx, p in enumerate(props)
            ]
        }

    def verify_constraints(self, store: int, sku: int, candidate_index: int) -> dict[str, Any]:
        props = self._last_candidates.get((store, sku), [])
        if not (0 <= candidate_index < len(props)):
            return {"passed": False, "violations": ["Invalid candidate_index."], "warnings": [], "summary": "Invalid index."}
        verdict = self.critic.verify(props[candidate_index], self.st, self.commitments)
        return {
            "passed": verdict.passed,
            "violations": list(verdict.violations),
            "warnings": list(verdict.warnings),
            "summary": verdict.summary,
        }

    def get_candidate(self, store: int, sku: int, candidate_index: int) -> ActionProposal:
        props = self._last_candidates.get((store, sku), [])
        if 0 <= candidate_index < len(props):
            return props[candidate_index]
        return ActionProposal(
            day=self.st.t, store=store, sku=sku, diagnosis_cause="unexplained",
            action_type="monitor", rationale="Fallback monitor.",
        )
