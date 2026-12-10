"""Persistent SQLite Decision Memory and closed-loop post-mortem outcome evaluator."""
from collections import deque
from dataclasses import dataclass, field
import json
import sqlite3
from typing import Any

import numpy as np

from .policy import PolicyState


@dataclass
class DecisionRecord:
    run_id: str
    day: int
    store: int | None
    sku: int
    trigger_types: list[str]
    severity_units: float
    evidence: dict[str, Any]
    diagnosis_cause: str
    diagnosis_confidence: float
    diagnosis_rationale: str
    assumptions: list[str]
    action_type: str
    action_params: dict[str, Any]
    expected_lost_units_avoided: float
    action_cost: float
    expected_net_value: float
    critic_passed: bool
    critic_violations: list[str]
    critic_warnings: list[str]
    approval_status: str
    approved_by: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    decision_id: int | None = None
    outcome_recorded: bool = False
    outcome_day: int | None = None
    actual_zero_oh_days: int | None = None
    actual_donor_zero_oh_days: int | None = None
    actual_sales_post: int | None = None
    assumption_held: bool | None = None
    outcome_summary: str = ""


class DecisionMemory:
    """SQLite store for decisions, audit traces, and post-mortem outcome lessons."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                day INTEGER NOT NULL,
                store INTEGER,
                sku INTEGER NOT NULL,
                trigger_types TEXT NOT NULL,
                severity_units REAL NOT NULL,
                evidence_json TEXT NOT NULL,
                diagnosis_cause TEXT NOT NULL,
                diagnosis_confidence REAL NOT NULL,
                diagnosis_rationale TEXT NOT NULL,
                assumptions_json TEXT NOT NULL,
                action_type TEXT NOT NULL,
                action_params_json TEXT NOT NULL,
                expected_lost_units_avoided REAL NOT NULL,
                action_cost REAL NOT NULL,
                expected_net_value REAL NOT NULL,
                critic_passed INTEGER NOT NULL,
                critic_violations_json TEXT NOT NULL,
                critic_warnings_json TEXT NOT NULL,
                approval_status TEXT NOT NULL,
                approved_by TEXT NOT NULL,
                trace_json TEXT NOT NULL,
                outcome_recorded INTEGER NOT NULL DEFAULT 0,
                outcome_day INTEGER,
                actual_zero_oh_days INTEGER,
                actual_donor_zero_oh_days INTEGER,
                actual_sales_post INTEGER,
                assumption_held INTEGER,
                outcome_summary TEXT DEFAULT ''
            )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_dec_sku_cause ON decisions(sku, diagnosis_cause, action_type)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_dec_run_day ON decisions(run_id, day)")
        self.conn.commit()

    def log_decision(self, rec: DecisionRecord) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO decisions (
                run_id, day, store, sku, trigger_types, severity_units, evidence_json,
                diagnosis_cause, diagnosis_confidence, diagnosis_rationale, assumptions_json,
                action_type, action_params_json, expected_lost_units_avoided, action_cost,
                expected_net_value, critic_passed, critic_violations_json, critic_warnings_json,
                approval_status, approved_by, trace_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.run_id, rec.day, rec.store, rec.sku,
                json.dumps(rec.trigger_types), rec.severity_units, json.dumps(rec.evidence),
                rec.diagnosis_cause, rec.diagnosis_confidence, rec.diagnosis_rationale,
                json.dumps(rec.assumptions), rec.action_type, json.dumps(rec.action_params),
                rec.expected_lost_units_avoided, rec.action_cost, rec.expected_net_value,
                int(rec.critic_passed), json.dumps(rec.critic_violations),
                json.dumps(rec.critic_warnings), rec.approval_status, rec.approved_by,
                json.dumps(rec.trace),
            ),
        )
        self.conn.commit()
        rec.decision_id = int(cur.lastrowid)
        return rec.decision_id

    def update_approval(self, decision_id: int, approval_status: str, approved_by: str, note: str = "") -> None:
        if note:
            row = self.conn.execute("SELECT outcome_summary FROM decisions WHERE decision_id=?", (decision_id,)).fetchone()
            prev = row["outcome_summary"] if row and row["outcome_summary"] else ""
            merged = f"{prev} | Planner: {note}".strip(" |")
            self.conn.execute(
                "UPDATE decisions SET approval_status=?, approved_by=?, outcome_summary=? WHERE decision_id=?",
                (approval_status, approved_by, merged, decision_id),
            )
        else:
            self.conn.execute(
                "UPDATE decisions SET approval_status=?, approved_by=? WHERE decision_id=?",
                (approval_status, approved_by, decision_id),
            )
        self.conn.commit()

    def record_outcome(
        self,
        decision_id: int,
        outcome_day: int,
        actual_zero_oh_days: int,
        actual_donor_zero_oh_days: int | None,
        actual_sales_post: int,
        assumption_held: bool,
        outcome_summary: str,
    ) -> None:
        self.conn.execute(
            """
            UPDATE decisions
            SET outcome_recorded=1, outcome_day=?, actual_zero_oh_days=?,
                actual_donor_zero_oh_days=?, actual_sales_post=?,
                assumption_held=?, outcome_summary=?
            WHERE decision_id=?
            """,
            (
                outcome_day, actual_zero_oh_days, actual_donor_zero_oh_days,
                actual_sales_post, int(assumption_held), outcome_summary, decision_id,
            ),
        )
        self.conn.commit()

    def query_lessons(
        self,
        sku: int,
        store: int | None = None,
        cause: str | None = None,
        action_type: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        clauses = ["outcome_recorded = 1", "sku = ?", "approval_status IN ('auto_approved','planner_approved','escalated_approved')"]
        params: list[Any] = [sku]
        if store is not None:
            clauses.append("(store = ? OR store IS NULL)")
            params.append(store)
        if cause is not None:
            clauses.append("diagnosis_cause = ?")
            params.append(cause)
        if action_type is not None:
            clauses.append("action_type = ?")
            params.append(action_type)

        sql = f"""
            SELECT decision_id, day, store, diagnosis_cause, action_type, action_cost,
                   expected_net_value, assumption_held, actual_zero_oh_days,
                   actual_donor_zero_oh_days, outcome_summary
            FROM decisions
            WHERE {' AND '.join(clauses)}
            ORDER BY decision_id DESC
            LIMIT ?
        """
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        if not rows:
            return {"matches": 0, "hold_rate": None, "recent": []}

        held_cnt = sum(int(r["assumption_held"]) for r in rows if r["assumption_held"] is not None)
        recent = [
            {
                "day": r["day"],
                "store": r["store"],
                "cause": r["diagnosis_cause"],
                "action": r["action_type"],
                "cost": r["action_cost"],
                "held": bool(r["assumption_held"]),
                "zero_oh_days": r["actual_zero_oh_days"],
                "donor_zero_days": r["actual_donor_zero_oh_days"],
                "summary": r["outcome_summary"],
            }
            for r in rows
        ]
        return {
            "matches": len(rows),
            "hold_rate": round(held_cnt / len(rows), 3),
            "recent": recent,
        }

    def fetch_decisions(self, run_id: str | None = None, status: str | None = None, limit: int = 200) -> list[dict]:
        clauses, params = [], []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if status is not None:
            clauses.append("approval_status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM decisions {where} ORDER BY day DESC, severity_units DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("trigger_types", "evidence_json", "assumptions_json", "action_params_json",
                      "critic_violations_json", "critic_warnings_json", "trace_json"):
                d[k] = json.loads(d[k])
            out.append(d)
        return out

    def summary_stats(self, run_id: str | None = None) -> dict[str, Any]:
        where = "WHERE run_id = ?" if run_id else ""
        params = [run_id] if run_id else []
        rows = self.conn.execute(
            f"SELECT approval_status, outcome_recorded, assumption_held FROM decisions {where}",
            params,
        ).fetchall()
        status_counts: dict[str, int] = {}
        eval_total, eval_held = 0, 0
        for r in rows:
            st = r["approval_status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            if r["outcome_recorded"]:
                eval_total += 1
                eval_held += int(r["assumption_held"] or 0)
        return {
            "total_logged": len(rows),
            "by_status": status_counts,
            "outcomes_evaluated": eval_total,
            "assumption_hold_rate": round(eval_held / eval_total, 4) if eval_total else None,
        }

    def close(self) -> None:
        self.conn.close()


class OutcomeTracker:
    """Evaluates approved decisions `horizon` days later from observable PolicyState only."""

    def __init__(self, memory: DecisionMemory, horizon: int = 5):
        self.memory = memory
        self.horizon = horizon
        self._pending: deque[dict[str, Any]] = deque()
        self._oh_by_day: dict[int, np.ndarray] = {}
        self._sales_by_day: dict[int, np.ndarray] = {}

    def register(self, rec: DecisionRecord) -> None:
        if rec.decision_id is None:
            return
        if rec.approval_status not in ("auto_approved", "planner_approved", "escalated_approved"):
            return
        self._pending.append({
            "decision_id": rec.decision_id,
            "day": rec.day,
            "eval_day": rec.day + self.horizon,
            "store": rec.store,
            "sku": rec.sku,
            "action_type": rec.action_type,
            "params": rec.action_params,
            "cause": rec.diagnosis_cause,
        })

    def observe_and_evaluate(self, st: PolicyState) -> int:
        t = st.t
        self._oh_by_day[t] = st.on_hand.copy()
        self._sales_by_day[t] = st.sales_hist[t].copy()

        oldest_keep = t - (self.horizon + 5)
        for old_day in [d for d in self._oh_by_day if d < oldest_keep]:
            self._oh_by_day.pop(old_day, None)
            self._sales_by_day.pop(old_day, None)

        scored = 0
        while self._pending and self._pending[0]["eval_day"] <= t:
            item = self._pending.popleft()
            self._evaluate_one(item, t, st)
            scored += 1
        return scored

    def _evaluate_one(self, item: dict[str, Any], eval_day: int, st: PolicyState) -> None:
        s, k = item["store"], item["sku"]
        start_d = item["day"] + 1
        window = [d for d in range(start_d, eval_day + 1) if d in self._oh_by_day]

        if s is None or not window:
            self.memory.record_outcome(
                item["decision_id"], eval_day, 0, None, 0, True,
                "Network/DC monitoring horizon elapsed.",
            )
            return

        zero_oh_days = sum(1 for d in window if int(self._oh_by_day[d][s, k]) == 0)
        sales_post = sum(int(self._sales_by_day[d][s, k]) for d in window)
        donor_zero_days: int | None = None
        action = item["action_type"]

        if action == "transfer":
            fs = int(item["params"]["from_store"])
            donor_zero_days = sum(1 for d in window if int(self._oh_by_day[d][fs, k]) == 0)
            held = (zero_oh_days <= 1) and (donor_zero_days <= 1)
            if donor_zero_days > 1:
                summary = f"Transfer starved donor Store {fs} ({donor_zero_days}d at 0 OH); recipient {zero_oh_days}d at 0 OH."
            elif zero_oh_days > 1:
                summary = f"Recipient Store {s} still stocked out {zero_oh_days}d despite transfer."
            else:
                summary = f"Transfer held: recipient {zero_oh_days}d at 0 OH, donor {donor_zero_days}d at 0 OH."

        elif action == "expedite":
            held = zero_oh_days <= 1
            summary = (
                f"Expedite held: Store {s} had {zero_oh_days}d at 0 OH ({sales_post}u sold over {len(window)}d)."
                if held else
                f"Expedite insufficient: Store {s} hit 0 OH on {zero_oh_days}/{len(window)}d."
            )

        elif action == "adjust_order":
            delta = int(item["params"].get("order_delta", 0))
            if delta < 0:
                held = zero_oh_days == 0
                summary = (
                    f"Order cut held: Store {s} bled down stock with 0 stockout days."
                    if held else
                    f"Order cut too aggressive: Store {s} hit 0 OH on {zero_oh_days}d."
                )
            else:
                end_oh = int(self._oh_by_day[window[-1]][s, k])
                avg_sales = max(sales_post / max(len(window), 1), 0.1)
                end_doc = end_oh / avg_sales
                held = (zero_oh_days <= 1) and (end_doc <= 22.0)
                summary = (
                    f"Order raise held: {zero_oh_days}d at 0 OH, ending cover {end_doc:.1f}d."
                    if held else
                    f"Order raise missed target: {zero_oh_days}d at 0 OH, ending cover {end_doc:.1f}d."
                )
        else:
            held = zero_oh_days == 0
            summary = (
                f"Monitor held: 0 stockout days over {len(window)}d."
                if held else
                f"Monitor missed risk: Store {s} hit 0 OH on {zero_oh_days}/{len(window)}d."
            )

        self.memory.record_outcome(
            decision_id=item["decision_id"],
            outcome_day=eval_day,
            actual_zero_oh_days=zero_oh_days,
            actual_donor_zero_oh_days=donor_zero_days,
            actual_sales_post=sales_post,
            assumption_held=held,
            outcome_summary=summary,
        )
