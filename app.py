"""Phase 7: Streamlit Planner Exception Inbox, Decision Memory & Benchmark UI.

Launch with:
    streamlit run app.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ra.agent import AgentConfig, AgenticReplenishmentPolicy, ClaudeLLMBackend, MockLLMBackend
from ra.costs import CostConfig, compute_run_costs
from ra.data import generate_synthetic
from ra.diagnosis import evaluate_diagnoses
from ra.faults import generate_faults
from ra.governance import GovernanceConfig
from ra.memory import DecisionMemory
from ra.metrics import summarize
from ra.sim import SimConfig, Simulator

DEFAULT_DB = "decision_memory.db"
DEFAULT_EVAL_JSON = "eval_results.json"

st.set_page_config(
    page_title="Replenishment Exception Agent — Planner Inbox",
    layout="wide",
)


def _get_memory(db_path: str) -> DecisionMemory:
    if "memory_path" not in st.session_state or st.session_state["memory_path"] != db_path:
        st.session_state["memory"] = DecisionMemory(db_path)
        st.session_state["memory_path"] = db_path
    return st.session_state["memory"]


def _build_evidence_chart(res, data, decision: dict, show_truth: bool = False) -> go.Figure:
    s = decision["store"]
    k = decision["sku"]
    day = int(decision["day"])
    T = res.demand.shape[0]
    lo = max(0, day - 28)
    hi = min(T, day + 11)
    xs = list(range(lo, hi))

    oh = res.on_hand[lo:hi, s, k]
    sales = res.sales[lo:hi, s, k]
    recv = res.received[lo:hi, s, k] + (res.transfers_received[lo:hi, s, k] if res.transfers_received is not None else 0)

    fcst = []
    for d_idx in xs:
        w_lo = max(0, d_idx + 1 - 28)
        fcst.append(float(res.sales[w_lo:d_idx + 1, s, k].mean()))

    dc_stk = res.dc_stock[lo:hi, k]
    dc_ratio = res.dc_alloc_ratio[lo:hi, k] if res.dc_alloc_ratio is not None else np.ones(len(xs))

    store_label = data.stores[s] if s < len(data.stores) else f"Store {s}"
    sku_label = data.skus[k] if k < len(data.skus) else f"SKU {k}"

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        row_heights=[0.65, 0.35],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        subplot_titles=(
            f"{store_label} / {sku_label} — On-Hand, Observed Sales, 28d Forecast & Receipts",
            f"{sku_label} — DC Stock & Allocation Fill Ratio",
        ),
    )

    fig.add_trace(go.Scatter(x=xs, y=oh, name="On-Hand", mode="lines+markers", line=dict(width=2.5, color="#1f77b4")), row=1, col=1)
    fig.add_trace(go.Scatter(x=xs, y=fcst, name="28d Forecast", mode="lines", line=dict(dash="dash", color="#ff7f0e")), row=1, col=1)
    fig.add_trace(go.Bar(x=xs, y=sales, name="Observed Sales", opacity=0.45, marker_color="#2ca02c"), row=1, col=1)
    fig.add_trace(go.Scatter(x=xs, y=recv, name="Receipts Arrived", mode="markers", marker=dict(symbol="triangle-up", size=10, color="#9467bd")), row=1, col=1)

    fig.add_trace(go.Scatter(x=xs, y=dc_stk, name="DC Stock", mode="lines", line=dict(color="#17becf")), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=xs, y=dc_ratio, name="DC Fill Ratio", mode="lines", line=dict(color="#d62728", dash="dot")), row=2, col=1, secondary_y=True)

    fig.add_vline(x=day, line_width=2, line_dash="dash", line_color="#e377c2", annotation_text=f"Alert Day {day}")

    if show_truth and getattr(res, "faults", None):
        for f in res.faults:
            if k in f.skus and (s in f.stores or f.kind == "dc_shortage"):
                if f.end >= lo and f.start <= hi:
                    fig.add_vrect(
                        x0=max(lo, f.start), x1=min(hi - 1, f.end),
                        fillcolor="rgba(255, 0, 0, 0.12)", line_width=0,
                        annotation_text=f"Ground Truth: {f.kind}",
                        annotation_position="top left",
                    )

    fig.update_yaxes(title_text="Units", row=1, col=1)
    fig.update_yaxes(title_text="DC Units", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Fill Ratio", range=[0, 1.08], row=2, col=1, secondary_y=True)
    fig.update_xaxes(title_text="Simulation Day", row=2, col=1)
    fig.update_layout(height=500, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", y=1.08))
    return fig


st.sidebar.title("Replenishment Agent Controls")
db_path = st.sidebar.text_input("Decision Memory SQLite DB", value=DEFAULT_DB)
memory = _get_memory(db_path)

with st.sidebar.expander("Run New Simulation", expanded=("sim_result" not in st.session_state)):
    n_stores = st.slider("Stores", 4, 10, 6)
    n_skus = st.slider("SKUs", 20, 200, 60, step=10)
    days = st.slider("Days", 100, 400, 180, step=20)
    n_faults = st.slider("Injected Faults", 3, 18, 9)
    seed_data = st.number_input("Data Seed", value=7, step=1)
    seed_fault = st.number_input("Fault Seed", value=11, step=1)
    max_exc = st.slider("Max Exceptions / Day", 2, 12, 5)
    interactive_mode = st.checkbox(
        "Interactive Planner Inbox Mode (hold escalated actions as pending_human)",
        value=True,
    )
    backend_choice = st.radio("LLM Backend", ["Mock (Offline, $0)", "Claude API (Live)"], index=0)
    run_btn = st.button("Run Simulation", type="primary", use_container_width=True)

if run_btn:
    with st.spinner("Running simulator & multi-agent exception loop..."):
        data = generate_synthetic(n_stores=n_stores, n_skus=n_skus, days=days, seed=int(seed_data))
        faults = generate_faults(days, n_stores, n_skus, n=n_faults, seed=int(seed_fault), warmup=35)
        if backend_choice.startswith("Claude"):
            if not os.environ.get("ANTHROPIC_API_KEY"):
                st.sidebar.error("Set ANTHROPIC_API_KEY in your environment before selecting Claude API.")
                st.stop()
            backend = ClaudeLLMBackend()
        else:
            backend = MockLLMBackend()

        pol = AgenticReplenishmentPolicy(
            backend=backend,
            cost_cfg=CostConfig(),
            gov_cfg=GovernanceConfig(),
            agent_cfg=AgentConfig(max_exceptions_per_day=max_exc, interactive=interactive_mode, warmup=35),
            memory=memory,
        )
        res = Simulator(data, cfg=SimConfig(seed=3), faults=faults).run(pol)

        st.session_state["sim_result"] = res
        st.session_state["sim_data"] = data
        st.session_state["sim_run_id"] = pol.run_id
        st.session_state["sim_summary"] = {
            "service": summarize(res, warmup=35),
            "costs": compute_run_costs(res, CostConfig(), warmup=35, planner_touches=pol.planner_touches),
            "diagnosis": evaluate_diagnoses(pol.diagnoses, faults),
            "planner_touches": pol.planner_touches,
        }
    st.sidebar.success(f"Completed run `{pol.run_id}`.")

st.title("Retail Replenishment Exception Agent")

if "sim_summary" in st.session_state:
    sm = st.session_state["sim_summary"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Fill Rate", f"{sm['service']['fill_rate']:.3%}")
    c2.metric("Lost Units", f"{sm['service']['lost_units']:,}")
    c3.metric("Total Cost", f"${sm['costs']['total_cost']:,.0f}")
    c4.metric("Diagnosis Accuracy", f"{sm['diagnosis']['accuracy']:.1%}")
    c5.metric("Planner Touches", f"{sm['planner_touches']}")

tab_inbox, tab_history, tab_bench = st.tabs([
    "Exception Inbox",
    "Decision Memory & Post-Mortems",
    "3-Arm Benchmark (Phase 6)",
])

with tab_inbox:
    active_run = st.session_state.get("sim_run_id")
    scope_all = st.checkbox("Show decisions across all runs in SQLite DB", value=(active_run is None))
    rows = memory.fetch_decisions(run_id=None if scope_all else active_run, limit=500)

    if not rows:
        st.info("No logged exceptions yet. Click **Run Simulation** in the sidebar to populate the inbox.")
    else:
        df = pd.DataFrame([
            {
                "decision_id": r["decision_id"],
                "day": r["day"],
                "store": r["store"],
                "sku": r["sku"],
                "triggers": ", ".join(r["trigger_types"]),
                "severity_units": r["severity_units"],
                "cause": r["diagnosis_cause"],
                "confidence": r["diagnosis_confidence"],
                "action": r["action_type"],
                "cost_usd": r["action_cost"],
                "net_value_usd": r["expected_net_value"],
                "critic": "PASS" if r["critic_passed"] else "FAIL",
                "status": r["approval_status"],
            }
            for r in rows
        ])

        fc1, fc2, fc3, fc4 = st.columns(4)
        status_opts = sorted(df["status"].unique().tolist())
        default_statuses = ["pending_human"] if "pending_human" in status_opts else status_opts
        sel_status = fc1.multiselect("Status", status_opts, default=default_statuses)
        sel_cause = fc2.multiselect("Diagnosis", sorted(df["cause"].unique().tolist()), default=sorted(df["cause"].unique().tolist()))
        sel_action = fc3.multiselect("Proposed Action", sorted(df["action"].unique().tolist()), default=sorted(df["action"].unique().tolist()))
        sort_by = fc4.selectbox("Sort By", ["severity_units", "net_value_usd", "day", "confidence"], index=0)

        filt = df[
            df["status"].isin(sel_status)
            & df["cause"].isin(sel_cause)
            & df["action"].isin(sel_action)
        ].sort_values(by=sort_by, ascending=False)

        st.dataframe(filt, use_container_width=True, hide_index=True, height=260)

        if not filt.empty:
            row_map = {r["decision_id"]: r for r in rows}
            selected_id = st.selectbox(
                "Inspect Exception Decision ID",
                filt["decision_id"].tolist(),
                format_func=lambda did: (
                    f"#{did} | Day {row_map[did]['day']} | Store {row_map[did]['store']} / SKU {row_map[did]['sku']} "
                    f"| {row_map[did]['diagnosis_cause']} -> {row_map[did]['action_type']} "
                    f"(Sev {row_map[did]['severity_units']}u, Net ${row_map[did]['expected_net_value']:.2f}, {row_map[did]['approval_status']})"
                ),
            )
            dec = row_map[selected_id]

            left, right = st.columns([1.4, 1.0])
            with left:
                if "sim_result" in st.session_state and dec["store"] is not None:
                    show_truth = st.checkbox("Evaluator Overlay: Show Ground-Truth Fault Window", value=False)
                    fig = _build_evidence_chart(st.session_state["sim_result"], st.session_state["sim_data"], dec, show_truth=show_truth)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.subheader("Observable Evidence Snapshot")
                    st.json(dec["evidence_json"])

            with right:
                st.subheader("Diagnosis & Proposal")
                st.markdown(f"**Cause:** `{dec['diagnosis_cause']}` (confidence `{dec['diagnosis_confidence']:.2f}`)")
                st.markdown(f"**Rationale:** {dec['diagnosis_rationale']}")
                if dec["assumptions_json"]:
                    st.markdown("**Assumptions Logged:**")
                    for a in dec["assumptions_json"]:
                        st.markdown(f"- {a}")

                st.divider()
                st.markdown(
                    f"**Proposed Action:** `{dec['action_type']}` | "
                    f"**Cost:** `${dec['action_cost']:.2f}` | "
                    f"**Avoided Lost Units:** `{dec['expected_lost_units_avoided']:.1f}` | "
                    f"**Expected Net Value:** `${dec['expected_net_value']:.2f}`"
                )
                if dec["action_params_json"]:
                    st.code(json.dumps(dec["action_params_json"], indent=2), language="json")

                st.subheader("Critic Constraint Check")
                if dec["critic_passed"]:
                    st.success("Critic PASSED all hard constraints.")
                else:
                    for v in dec["critic_violations_json"]:
                        st.error(v)
                for w in dec["critic_warnings_json"]:
                    st.warning(w)

                st.subheader("Planner Decision")
                st.caption(f"Current status: `{dec['approval_status']}` (by `{dec['approved_by']}`)")
                note = st.text_input("Planner note (optional)", key=f"note_{selected_id}")
                b1, b2 = st.columns(2)
                if b1.button("Approve Action", key=f"app_{selected_id}", type="primary", use_container_width=True, disabled=not dec["critic_passed"]):
                    memory.update_approval(selected_id, "planner_approved", "human_planner", note=note)
                    st.success(f"Decision #{selected_id} approved and saved to Decision Memory.")
                    st.rerun()
                if b2.button("Reject Action", key=f"rej_{selected_id}", use_container_width=True):
                    memory.update_approval(selected_id, "rejected_by_planner", "human_planner", note=note)
                    st.warning(f"Decision #{selected_id} rejected and saved to Decision Memory.")
                    st.rerun()

            with st.expander("Full Agent Audit Trace (Tool Calls & Model Messages)"):
                st.json(dec["trace_json"])

with tab_history:
    all_hist = memory.fetch_decisions(limit=500)
    stats = memory.summary_stats()

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Decisions Logged", stats["total_logged"])
    m2.metric("Outcomes Evaluated (t + horizon)", stats["outcomes_evaluated"])
    hold = stats["assumption_hold_rate"]
    m3.metric("Assumption Hold Rate", f"{hold:.1%}" if hold is not None else "Pending")

    if all_hist:
        hdf = pd.DataFrame([
            {
                "id": r["decision_id"],
                "run_id": r["run_id"],
                "day": r["day"],
                "store": r["store"],
                "sku": r["sku"],
                "cause": r["diagnosis_cause"],
                "action": r["action_type"],
                "status": r["approval_status"],
                "approved_by": r["approved_by"],
                "net_value": r["expected_net_value"],
                "evaluated": bool(r["outcome_recorded"]),
                "assumption_held": None if not r["outcome_recorded"] else bool(r["assumption_held"]),
                "zero_oh_days": r["actual_zero_oh_days"],
                "donor_zero_days": r["actual_donor_zero_oh_days"],
                "outcome_summary": r["outcome_summary"],
            }
            for r in all_hist
        ])

        eval_df = hdf[hdf["evaluated"] & hdf["assumption_held"].notna()]
        if not eval_df.empty:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Assumption Hold Rate by Action Type")
                by_act = eval_df.groupby("action")["assumption_held"].agg(["count", "mean"]).reset_index()
                by_act["mean"] = (by_act["mean"] * 100).round(1)
                by_act.columns = ["Action", "Evaluated", "Hold Rate (%)"]
                st.dataframe(by_act, use_container_width=True, hide_index=True)
            with c2:
                st.subheader("Assumption Hold Rate by Diagnosed Cause")
                by_cause = eval_df.groupby("cause")["assumption_held"].agg(["count", "mean"]).reset_index()
                by_cause["mean"] = (by_cause["mean"] * 100).round(1)
                by_cause.columns = ["Cause", "Evaluated", "Hold Rate (%)"]
                st.dataframe(by_cause, use_container_width=True, hide_index=True)

        st.subheader("Full Decision Audit Log")
        st.dataframe(hdf, use_container_width=True, hide_index=True)
    else:
        st.info("Decision Memory database is empty.")

with tab_bench:
    eval_file = Path(st.text_input("Phase 6 JSON Report Path", value=DEFAULT_EVAL_JSON))
    if not eval_file.exists():
        st.info("No Phase 6 evaluation file found yet. Run this command to generate it:")
        st.code("python run_phase6.py --n-seeds 5 --out-json eval_results.json --out-md EVALUATION.md", language="bash")
    else:
        res6 = json.loads(eval_file.read_text(encoding="utf-8"))
        agg = res6["aggregated"]
        st.subheader(f"3-Arm Comparison ({res6['config']['dataset'].upper()}, {res6['config']['n_seeds']} seeds)")

        metrics_show = [
            ("Network Fill Rate", "fill_rate"),
            ("Affected-Lane Fill Rate", "affected_fill_rate"),
            ("Lead Time Slip Fill Rate", "slip_fill_rate"),
            ("Demand Spike Fill Rate", "spike_fill_rate"),
            ("DC Shortage Fill Rate", "dc_shortage_fill_rate"),
            ("Lost Units", "lost_units"),
            ("Total Supply Chain Cost ($)", "total_cost"),
            ("Planner Touches", "planner_touches"),
            ("Diagnosis Accuracy", "diagnosis_accuracy"),
        ]
        comp_rows = []
        for label, key in metrics_show:
            row = {"Metric": label}
            for arm_label, arm_key in [("Baseline", "baseline"), ("Rule-Based", "rule_based"), ("Agent", "agent")]:
                v = agg[arm_key][key]
                row[arm_label] = "—" if v["mean"] is None else f"{v['mean']:.4f} ± {v['std']:.4f}"
            comp_rows.append(row)
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        kinds = ["affected_fill_rate", "slip_fill_rate", "spike_fill_rate", "dc_shortage_fill_rate"]
        kind_labels = ["All Affected Lanes", "Lead Time Slips", "Demand Spikes", "DC Shortages"]
        bar_fig = go.Figure()
        for arm_label, arm_key in [("Baseline", "baseline"), ("Rule-Based", "rule_based"), ("Agent", "agent")]:
            bar_fig.add_trace(go.Bar(
                name=arm_label,
                x=kind_labels,
                y=[agg[arm_key][k]["mean"] for k in kinds],
                error_y=dict(type="data", array=[agg[arm_key][k]["std"] for k in kinds]),
            ))
        bar_fig.update_layout(barmode="group", yaxis_title="Fill Rate", yaxis_range=[0.6, 1.0], height=380)
        st.plotly_chart(bar_fig, use_container_width=True)

        st.subheader("Automated Findings")
        for f in res6["findings"]:
            st.markdown(f"- {f}")
