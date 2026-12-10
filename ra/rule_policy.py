"""Rule-based exception handling policy (no LLM). Serves as Arm 2 in Phase 6."""
import numpy as np

from .actions import ActionConfig, ActionGenerator, ActionProposal
from .costs import CostConfig
from .detectors import DetectorConfig, DetectorSuite, ExceptionEvent
from .diagnosis import CausalDiagnoser, DiagnoserConfig, Diagnosis
from .policy import (
    BaselinePolicy,
    ExpediteAction,
    PolicyActions,
    PolicyState,
    TransferAction,
)


class RuleBasedExceptionPolicy:
    """Applies top ROI-positive proposals from the deterministic Phase 3 stack."""

    def __init__(
        self,
        base_policy=None,
        detector_suite: DetectorSuite | None = None,
        diagnoser: CausalDiagnoser | None = None,
        action_generator: ActionGenerator | None = None,
        warmup: int = 35,
        min_confidence: float = 0.50,
        min_net_value: float = 2.0,
    ):
        self.base_policy = base_policy or BaselinePolicy()
        self.detectors = detector_suite or DetectorSuite(DetectorConfig())
        self.diagnoser = diagnoser or CausalDiagnoser(DiagnoserConfig())
        self.generator = action_generator or ActionGenerator(CostConfig(), ActionConfig())
        self.warmup = warmup
        self.min_confidence = min_confidence
        self.min_net_value = min_net_value

        self.exceptions: list[ExceptionEvent] = []
        self.diagnoses: list[Diagnosis] = []
        self.applied_proposals: list[ActionProposal] = []

    def act(self, st: PolicyState) -> PolicyActions:
        base_q = np.maximum(0, np.asarray(self.base_policy.order_quantities(st))).astype(int)
        if st.t < self.warmup:
            return PolicyActions(order_quantities=base_q)

        events = self.detectors.detect(st)
        self.exceptions.extend(events)
        diags = self.diagnoser.diagnose_day(st, events)
        self.diagnoses.extend(diags)

        if not diags:
            return PolicyActions(order_quantities=base_q)

        diags_sorted = sorted(diags, key=lambda d: d.severity_units, reverse=True)

        adj_q = base_q.copy()
        expedites: list[ExpediteAction] = []
        transfers: list[TransferAction] = []
        committed_donor: dict[tuple[int, int], int] = {}
        committed_dc: dict[int, int] = {}
        expedited_ids: set[int] = set()

        for diag in diags_sorted:
            if diag.store is None:
                continue
            proposals = self.generator.propose(
                diag, st, adj_q,
                committed_donor=committed_donor,
                committed_dc=committed_dc,
                expedited_ids=expedited_ids,
            )
            best = proposals[0]
            if best.action_type == "monitor":
                continue
            if best.confidence < self.min_confidence or best.expected_net_value < self.min_net_value:
                continue

            if best.action_type == "expedite":
                oid = int(best.params["order_id"])
                expedites.append(ExpediteAction(order_id=oid, days_saved=int(best.params["days_saved"])))
                expedited_ids.add(oid)
                self.applied_proposals.append(best)

            elif best.action_type == "transfer":
                fs, ts, sku, qty = (
                    int(best.params["from_store"]),
                    int(best.params["to_store"]),
                    int(best.params["sku"]),
                    int(best.params["qty"]),
                )
                transfers.append(TransferAction(from_store=fs, to_store=ts, sku=sku, qty=qty))
                committed_donor[(fs, sku)] = committed_donor.get((fs, sku), 0) + qty
                self.applied_proposals.append(best)

            elif best.action_type == "adjust_order":
                delta = int(best.params["order_delta"])
                adj_q[diag.store, diag.sku] = max(0, int(adj_q[diag.store, diag.sku]) + delta)
                if delta > 0:
                    committed_dc[diag.sku] = committed_dc.get(diag.sku, 0) + delta
                self.applied_proposals.append(best)

        return PolicyActions(
            order_quantities=adj_q,
            expedites=tuple(expedites),
            transfers=tuple(transfers),
        )
