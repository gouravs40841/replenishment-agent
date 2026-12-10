"""Multi-agent replenishment exception loop (Phase 4) wired to Phase 5 governance & memory."""
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from typing import Any, TypedDict
import uuid

import numpy as np

from .actions import ActionConfig, ActionGenerator, ActionProposal
from .costs import CostConfig
from .detectors import DetectorConfig, DetectorSuite, ExceptionEvent
from .diagnosis import CausalDiagnoser, DiagnoserConfig, Diagnosis
from .governance import (
    ApprovalDecision,
    CriticEngine,
    CriticVerdict,
    DailyCommitmentState,
    GovernanceConfig,
    SimulatedPlanner,
)
from .memory import DecisionMemory, DecisionRecord, OutcomeTracker
from .policy import (
    BaselinePolicy,
    ExpediteAction,
    PolicyActions,
    PolicyState,
    TransferAction,
)
from .tools import ReplenishmentToolkit

try:
    from langgraph.graph import END, StateGraph
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


class ExceptionGraphState(TypedDict, total=False):
    day: int
    store: int
    sku: int
    trigger_types: list[str]
    severity_units: float
    cause: str
    confidence: float
    assumptions: list[str]
    diagnosis_rationale: str
    evidence_snapshot: dict[str, Any]
    candidate_index: int
    proposal: ActionProposal
    critic_verdict: CriticVerdict
    retries: int
    rejected_indices: list[int]
    approval: ApprovalDecision
    trace: list[dict[str, Any]]


@dataclass
class AgentConfig:
    model: str = "claude-sonnet-5-5"
    max_exceptions_per_day: int = 8
    min_severity_units: float = 3.0
    max_critic_retries: int = 2
    max_tool_rounds: int = 4
    outcome_horizon_days: int = 5
    warmup: int = 35
    interactive: bool = False


class MockLLMBackend:
    """Offline deterministic tool-calling backend implementing the exact same protocol as Claude."""

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def run_diagnoser(self, state: ExceptionGraphState, toolkit: ReplenishmentToolkit) -> dict[str, Any]:
        self.calls += 1
        s, k = state["store"], state["sku"]
        trace = state["trace"]
        ev = toolkit.execute("inspect_lane_evidence", {"store": s, "sku": k}, trace)
        net = toolkit.execute("check_network_context", {"sku": k}, trace)
        scored = toolkit.execute("run_causal_scorer", {"store": s, "sku": k}, trace)
        mem = toolkit.execute("query_decision_memory", {"sku": k, "store": s, "cause": scored["cause"]}, trace)

        cause = scored["cause"]
        conf = float(scored["confidence"])
        if mem["matches"] >= 2 and mem["hold_rate"] is not None and mem["hold_rate"] < 0.35:
            conf = round(max(0.40, conf - 0.12), 3)

        assumptions = [
            f"Root cause is {cause} (chain_med_ratio={net['chain_median_ratio']}, dc_alloc={net['dc_alloc_ratio']}).",
            f"Lane demand velocity continues near {ev['mu_4']}u/d (28d avg {ev['mu_28']}u/d).",
        ]
        result = {
            "cause": cause,
            "confidence": conf,
            "assumptions": assumptions,
            "rationale": scored["rationale"],
            "evidence_snapshot": ev,
        }
        trace.append({"role": "assistant", "node": "diagnoser", "backend": "mock", "content": result})
        return result

    def run_recommender(self, state: ExceptionGraphState, toolkit: ReplenishmentToolkit) -> dict[str, Any]:
        self.calls += 1
        s, k = state["store"], state["sku"]
        trace = state["trace"]
        rejected = set(state.get("rejected_indices", []))

        cand_resp = toolkit.execute(
            "generate_action_candidates",
            {
                "store": s,
                "sku": k,
                "cause": state["cause"],
                "confidence": state["confidence"],
                "severity_units": state["severity_units"],
            },
            trace,
        )
        candidates = cand_resp["candidates"]

        chosen_idx = len(candidates) - 1
        chosen_reason = "No viable non-monitor candidate passed prior review."
        for c in candidates:
            idx = c["index"]
            if idx in rejected:
                continue
            if c["action_type"] != "monitor":
                mem = toolkit.execute(
                    "query_decision_memory",
                    {"sku": k, "store": s, "action_type": c["action_type"]},
                    trace,
                )
                if mem["matches"] >= 2 and mem["hold_rate"] is not None and mem["hold_rate"] < 0.30 and c["expected_net_value"] < 25.0:
                    continue
            chosen_idx = idx
            chosen_reason = c["rationale"]
            break

        result = {"candidate_index": chosen_idx, "rationale": chosen_reason}
        trace.append({"role": "assistant", "node": "recommender", "backend": "mock", "content": result})
        return result


class ClaudeLLMBackend:
    """Real Anthropic Claude tool-use backend with full message & token logging."""

    def __init__(self, model: str = "claude-sonnet-5-5", api_key: str | None = None, max_tool_rounds: int = 4):
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("Install `anthropic` (`pip install anthropic`) to use ClaudeLLMBackend.") from exc
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY is required for ClaudeLLMBackend.")
        self.client = anthropic.Anthropic(api_key=key)
        self.model = model
        self.max_tool_rounds = max_tool_rounds
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def _run_tool_loop(
        self,
        node_name: str,
        system_prompt: str,
        user_prompt: str,
        allowed_tools: set[str],
        toolkit: ReplenishmentToolkit,
        trace: list[dict[str, Any]],
    ) -> dict[str, Any]:
        tools = [t for t in toolkit.tool_schemas() if t["name"] in allowed_tools]
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        trace.append({"role": "user", "node": node_name, "content": user_prompt})

        final_text = "{}"
        for _ in range(self.max_tool_rounds):
            self.calls += 1
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=700,
                system=system_prompt,
                tools=tools,
                messages=messages,
            )
            self.input_tokens += getattr(resp.usage, "input_tokens", 0)
            self.output_tokens += getattr(resp.usage, "output_tokens", 0)

            serialized_blocks = []
            tool_uses = []
            text_parts = []
            for b in resp.content:
                if b.type == "text":
                    text_parts.append(b.text)
                    serialized_blocks.append({"type": "text", "text": b.text})
                elif b.type == "tool_use":
                    tool_uses.append(b)
                    serialized_blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})

            trace.append({
                "role": "assistant",
                "node": node_name,
                "stop_reason": resp.stop_reason,
                "content": serialized_blocks,
            })
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use" or not tool_uses:
                final_text = "\n".join(text_parts)
                break

            tool_results = []
            for tu in tool_uses:
                out = toolkit.execute(tu.name, dict(tu.input), trace)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": json.dumps(out),
                })
            messages.append({"role": "user", "content": tool_results})

        return self._parse_json(final_text)

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        text = text.strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        return {}

    def run_diagnoser(self, state: ExceptionGraphState, toolkit: ReplenishmentToolkit) -> dict[str, Any]:
        s, k = state["store"], state["sku"]
        system = (
            "You are the Diagnoser specialist in a retail replenishment exception agent. "
            "Use tools to gather lane evidence, network context, causal scorer output, and decision memory. "
            "Never invent numbers or perform manual math—rely on tool outputs. "
            "Do NOT force normal noise into a fault; label weak signals 'unexplained'. "
            "Respond ONLY with valid JSON: "
            '{"cause": "lead_time_slip|demand_spike|dc_shortage|compound|overstock_excess|unexplained", '
            '"confidence": 0.0-1.0, "assumptions": ["..."], "rationale": "..."}'
        )
        prompt = (
            f"Day {state['day']} exception on Store {s}, SKU {k}. "
            f"Triggers: {state['trigger_types']}, severity: {state['severity_units']} units. "
            f"Investigate using tools and output your JSON diagnosis."
        )
        parsed = self._run_tool_loop(
            "diagnoser", system, prompt,
            {"inspect_lane_evidence", "check_network_context", "run_causal_scorer", "query_decision_memory"},
            toolkit, state["trace"],
        )
        if "cause" not in parsed:
            fb = toolkit.execute("run_causal_scorer", {"store": s, "sku": k}, state["trace"])
            parsed = {
                "cause": fb["cause"],
                "confidence": fb["confidence"],
                "assumptions": ["Fallback to deterministic causal scorer."],
                "rationale": fb["rationale"],
            }
        ev = toolkit.inspect_lane_evidence(s, k)
        parsed["evidence_snapshot"] = ev
        parsed.setdefault("assumptions", [])
        parsed.setdefault("rationale", "")
        parsed["confidence"] = float(np.clip(float(parsed.get("confidence", 0.5)), 0.0, 1.0))
        return parsed

    def run_recommender(self, state: ExceptionGraphState, toolkit: ReplenishmentToolkit) -> dict[str, Any]:
        s, k = state["store"], state["sku"]
        rejected = state.get("rejected_indices", [])
        critic_fb = state["critic_verdict"].summary if "critic_verdict" in state else "None"
        system = (
            "You are the Recommender specialist in a retail replenishment exception agent. "
            "Call generate_action_candidates (and optionally query_decision_memory) and pick the best "
            "candidate_index. Never fabricate quantities or costs. If Critic rejected a prior index, "
            "do NOT pick any index in rejected_indices; choose a valid alternative or monitor. "
            'Respond ONLY with valid JSON: {"candidate_index": int, "rationale": "..."}'
        )
        prompt = (
            f"Store {s}, SKU {k} | Diagnosis: {state['cause']} (conf={state['confidence']}, "
            f"severity={state['severity_units']}u). Rejected candidate indices so far: {rejected}. "
            f"Prior Critic feedback: {critic_fb}. Select the best candidate_index."
        )
        parsed = self._run_tool_loop(
            "recommender", system, prompt,
            {"generate_action_candidates", "query_decision_memory"},
            toolkit, state["trace"],
        )
        idx = int(parsed.get("candidate_index", 0))
        if idx in rejected:
            cands = toolkit._last_candidates.get((s, k), [])
            for i in range(len(cands)):
                if i not in rejected:
                    idx = i
                    break
        return {"candidate_index": idx, "rationale": parsed.get("rationale", "")}


class ReplenishmentAgentGraph:
    """Orchestrates Diagnoser -> Recommender <-> Critic -> Governance for one exception."""

    def __init__(
        self,
        backend: MockLLMBackend | ClaudeLLMBackend,
        planner: SimulatedPlanner,
        cfg: AgentConfig,
    ):
        self.backend = backend
        self.planner = planner
        self.cfg = cfg

    def run_for_exception(
        self,
        initial_state: ExceptionGraphState,
        toolkit: ReplenishmentToolkit,
    ) -> ExceptionGraphState:
        def diagnoser_node(st: ExceptionGraphState) -> dict[str, Any]:
            out = self.backend.run_diagnoser(st, toolkit)
            return {
                "cause": out["cause"],
                "confidence": out["confidence"],
                "assumptions": out["assumptions"],
                "diagnosis_rationale": out["rationale"],
                "evidence_snapshot": out["evidence_snapshot"],
            }

        def recommender_node(st: ExceptionGraphState) -> dict[str, Any]:
            out = self.backend.run_recommender(st, toolkit)
            idx = int(out["candidate_index"])
            prop = toolkit.get_candidate(st["store"], st["sku"], idx)
            return {"candidate_index": idx, "proposal": prop}

        def critic_node(st: ExceptionGraphState) -> dict[str, Any]:
            res = toolkit.execute(
                "verify_constraints",
                {"store": st["store"], "sku": st["sku"], "candidate_index": st["candidate_index"]},
                st["trace"],
            )
            verdict = CriticVerdict(
                passed=bool(res["passed"]),
                violations=tuple(res["violations"]),
                warnings=tuple(res["warnings"]),
                summary=str(res["summary"]),
            )
            rejected = list(st.get("rejected_indices", []))
            retries = int(st.get("retries", 0))
            if not verdict.passed:
                rejected.append(st["candidate_index"])
                retries += 1
            return {
                "critic_verdict": verdict,
                "rejected_indices": rejected,
                "retries": retries,
            }

        def route_after_critic(st: ExceptionGraphState) -> str:
            if not st["critic_verdict"].passed and st["retries"] <= self.cfg.max_critic_retries:
                return "recommender"
            return "governance"

        def governance_node(st: ExceptionGraphState) -> dict[str, Any]:
            decision = self.planner.decide(st["proposal"], st["critic_verdict"])
            st["trace"].append({
                "role": "governance",
                "status": decision.status,
                "approved_by": decision.approved_by,
                "execute": decision.execute,
                "planner_touch": decision.planner_touch,
                "reason": decision.reason,
            })
            return {"approval": decision}

        if HAS_LANGGRAPH:
            builder = StateGraph(ExceptionGraphState)
            builder.add_node("diagnoser", diagnoser_node)
            builder.add_node("recommender", recommender_node)
            builder.add_node("critic", critic_node)
            builder.add_node("governance", governance_node)
            builder.set_entry_point("diagnoser")
            builder.add_edge("diagnoser", "recommender")
            builder.add_edge("recommender", "critic")
            builder.add_conditional_edges("critic", route_after_critic, {
                "recommender": "recommender",
                "governance": "governance",
            })
            builder.add_edge("governance", END)
            graph = builder.compile()
            return graph.invoke(initial_state)

        cur = dict(initial_state)
        cur.update(diagnoser_node(cur))
        while True:
            cur.update(recommender_node(cur))
            cur.update(critic_node(cur))
            if route_after_critic(cur) == "governance":
                break
        cur.update(governance_node(cur))
        return cur  # type: ignore[return-value]


class AgenticReplenishmentPolicy:
    """Drop-in Simulator policy connecting Detector -> Multi-Agent Graph -> Governance -> Memory."""

    def __init__(
        self,
        backend: MockLLMBackend | ClaudeLLMBackend | None = None,
        base_policy=None,
        detector_suite: DetectorSuite | None = None,
        diagnoser: CausalDiagnoser | None = None,
        action_gen: ActionGenerator | None = None,
        cost_cfg: CostConfig | None = None,
        gov_cfg: GovernanceConfig | None = None,
        agent_cfg: AgentConfig | None = None,
        memory: DecisionMemory | None = None,
        run_id: str | None = None,
    ):
        self.agent_cfg = agent_cfg or AgentConfig()
        self.gov_cfg = gov_cfg or GovernanceConfig()
        self.cost_cfg = cost_cfg or CostConfig()
        self.base_policy = base_policy or BaselinePolicy()
        self.detectors = detector_suite or DetectorSuite(DetectorConfig())
        self.diagnoser = diagnoser or CausalDiagnoser(DiagnoserConfig())
        self.action_gen = action_gen or ActionGenerator(self.cost_cfg, ActionConfig())
        self.memory = memory or DecisionMemory(":memory:")
        self.critic = CriticEngine(self.gov_cfg, self.memory)
        self.planner = SimulatedPlanner(self.gov_cfg, interactive=self.agent_cfg.interactive)
        self.backend = backend or MockLLMBackend()
        self.graph = ReplenishmentAgentGraph(self.backend, self.planner, self.agent_cfg)
        self.outcome_tracker = OutcomeTracker(self.memory, horizon=self.agent_cfg.outcome_horizon_days)
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"

        self.exceptions: list[ExceptionEvent] = []
        self.diagnoses: list[Diagnosis] = []
        self.planner_touches: int = 0
        self.applied_proposals: list[ActionProposal] = []

    def act(self, st: PolicyState) -> PolicyActions:
        self.outcome_tracker.observe_and_evaluate(st)

        base_q = np.maximum(0, np.asarray(self.base_policy.order_quantities(st))).astype(int)
        if st.t < self.agent_cfg.warmup:
            return PolicyActions(order_quantities=base_q)

        adj_q = base_q.copy()
        commitments = DailyCommitmentState()
        toolkit = ReplenishmentToolkit(
            st=st,
            baseline_orders=adj_q,
            detectors=self.detectors,
            diagnoser=self.diagnoser,
            action_gen=self.action_gen,
            critic=self.critic,
            memory=self.memory,
            commitments=commitments,
        )

        events = toolkit.scan_exceptions()
        self.exceptions.extend(events)
        if not events:
            return PolicyActions(order_quantities=adj_q)

        grouped: dict[tuple[int, int], list[ExceptionEvent]] = defaultdict(list)
        dc_events: list[ExceptionEvent] = []
        for e in events:
            if e.store is None:
                dc_events.append(e)
            else:
                grouped[(e.store, e.sku)].append(e)

        if dc_events:
            dc_diags = self.diagnoser.diagnose_day(st, dc_events)
            self.diagnoses.extend(dc_diags)

        ranked_lanes = sorted(
            grouped.items(),
            key=lambda kv: max(e.severity_units for e in kv[1]),
            reverse=True,
        )
        prioritized = [
            (lane, evs) for lane, evs in ranked_lanes
            if max(e.severity_units for e in evs) >= self.agent_cfg.min_severity_units
        ][:self.agent_cfg.max_exceptions_per_day]

        expedites: list[ExpediteAction] = []
        transfers: list[TransferAction] = []

        for (store, sku), lane_evs in prioritized:
            trig = sorted({e.exc_type for e in lane_evs})
            sev = round(max(e.severity_units for e in lane_evs), 2)
            init_state: ExceptionGraphState = {
                "day": st.t,
                "store": store,
                "sku": sku,
                "trigger_types": trig,
                "severity_units": sev,
                "retries": 0,
                "rejected_indices": [],
                "trace": [],
            }
            final_state = self.graph.run_for_exception(init_state, toolkit)

            prop: ActionProposal = final_state["proposal"]
            verdict: CriticVerdict = final_state["critic_verdict"]
            approval: ApprovalDecision = final_state["approval"]

            if approval.planner_touch:
                self.planner_touches += 1

            self.diagnoses.append(Diagnosis(
                day=st.t, store=store, sku=sku,
                cause=final_state["cause"],
                confidence=float(final_state["confidence"]),
                severity_units=sev,
                trigger_types=tuple(trig),
                rationale=final_state.get("diagnosis_rationale", ""),
            ))

            rec = DecisionRecord(
                run_id=self.run_id, day=st.t, store=store, sku=sku,
                trigger_types=trig, severity_units=sev,
                evidence=final_state.get("evidence_snapshot", {}),
                diagnosis_cause=final_state["cause"],
                diagnosis_confidence=float(final_state["confidence"]),
                diagnosis_rationale=final_state.get("diagnosis_rationale", ""),
                assumptions=final_state.get("assumptions", []),
                action_type=prop.action_type,
                action_params=prop.params,
                expected_lost_units_avoided=prop.expected_lost_units_avoided,
                action_cost=prop.action_cost,
                expected_net_value=prop.expected_net_value,
                critic_passed=verdict.passed,
                critic_violations=list(verdict.violations),
                critic_warnings=list(verdict.warnings),
                approval_status=approval.status,
                approved_by=approval.approved_by,
                trace=final_state["trace"],
            )
            self.memory.log_decision(rec)
            self.outcome_tracker.register(rec)

            if approval.execute and prop.action_type != "monitor":
                commitments.commit(prop)
                self.applied_proposals.append(prop)
                if prop.action_type == "expedite":
                    expedites.append(ExpediteAction(
                        order_id=int(prop.params["order_id"]),
                        days_saved=int(prop.params["days_saved"]),
                    ))
                elif prop.action_type == "transfer":
                    transfers.append(TransferAction(
                        from_store=int(prop.params["from_store"]),
                        to_store=int(prop.params["to_store"]),
                        sku=int(prop.params["sku"]),
                        qty=int(prop.params["qty"]),
                    ))
                elif prop.action_type == "adjust_order":
                    delta = int(prop.params["order_delta"])
                    adj_q[store, sku] = max(0, int(adj_q[store, sku]) + delta)

        return PolicyActions(
            order_quantities=adj_q,
            expedites=tuple(expedites),
            transfers=tuple(transfers),
        )
