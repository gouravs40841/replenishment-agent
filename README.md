# Retail Replenishment Exception Agent

An end-to-end agentic AI system for retail replenishment planning. Each simulated day, the system scans a multi-store, single-DC retail network, detects replenishment exceptions strictly from observable state, diagnoses root causes, proposes ROI-ranked interventions (expedites, store-to-store transfers, order adjustments), verifies hard physical and budget constraints via a Critic layer, routes decisions through human-in-the-loop governance, and logs closed-loop post-mortem outcomes into a SQLite Decision Memory.

## Architecture

1. **Simulation & Data (`ra/data.py`, `ra/sim.py`, `ra/faults.py`):** Vectorized `[days, stores, SKUs]` simulator supporting interchangeable synthetic demand and Kaggle M5 Walmart retail sales, non-leaking per-order shipment tracking, expedite/transfer hooks, and ground-truth fault injection (`lead_time_slip`, `demand_spike`, `dc_shortage`). Policies remain strictly blind to injected faults.
2. **Deterministic Tools (`ra/detectors.py`, `ra/diagnosis.py`, `ra/actions.py`, `ra/costs.py`):** Six calibrated exception detectors (projected stockout, overstock, late order, demand surge, DC constraint, forecast bias spike), multi-signal causal diagnosis engine (never forces fault-free noise into a fake cause), and ROI-ranked action generator.
3. **Multi-Agent Loop (`ra/tools.py`, `ra/agent.py`):** LangGraph `StateGraph` orchestrating **Detector -> Diagnoser -> Recommender <-> Critic -> Governance** using Anthropic Claude tool use (default `claude-sonnet-5-5`), plus an offline `MockLLMBackend` for deterministic zero-cost testing. All arithmetic stays in Python tools; every tool call and LLM message is logged.
4. **Governance & Decision Memory (`ra/governance.py`, `ra/memory.py`):** Hard Critic verification (budget cap, DC availability, donor double-counting, donor safety floor, historical failure warnings), tiered approval rules, SQLite audit log, and closed-loop post-mortem scoring (`t + horizon`) written back to memory.
5. **3-Arm Multi-Seed Evaluation (`ra/eval_harness.py`, `run_phase6.py`):** Benchmarks **Baseline**, **Rule-Based (no LLM)**, and **Agentic** arms across multiple explicit seeds with honest delta reporting.
6. **Planner Exception Inbox (`app.py`):** Streamlit front end with sortable exception queue, interactive Plotly lane evidence charts, Critic checks, Approve/Reject controls, Decision Memory analytics, and Phase 6 benchmark charts.

## Economic Cost Assumptions (`ra/costs.py`)

| Parameter | Value | Basis |
| :--- | ---: | :--- |
| `holding_cost_per_unit_day` | `$0.02` | ~25% annual carrying cost on ~$29 unit cost |
| `lost_margin_per_unit` | `$4.50` | Gross margin forfeited per unmet demand unit |
| `expedite_fixed_fee` | `$15.00` | Fixed carrier/handling surcharge per expedited shipment |
| `expedite_unit_cost` | `$0.50` | Incremental expedited freight per unit |
| `transfer_fixed_fee` | `$12.00` | Fixed dispatch fee per store-to-store transfer |
| `transfer_unit_cost` | `$0.40` | Incremental inter-store handling per unit |
| `planner_touch_cost` | `$5.00` | Operational cost per human planner escalation |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run full unit & invariant test suite (Phases 1-6)
python -m pytest -v

# 2. Phase 1 baseline (clean vs 12 injected faults)
python run_baseline.py

# 3. Phase 2 detector precision / recall / TTD scorecard
python run_phase2.py

# 4. Phase 3 baseline vs rule-based comparison
python run_phase3.py

# 5. Phase 4+5 agentic run (offline mock or live --claude)
python run_phase4_5.py
# export ANTHROPIC_API_KEY="sk-ant-..."
# python run_phase4_5.py --claude --days 120

# 6. Phase 6 multi-seed 3-arm benchmark (generates eval_results.json + EVALUATION.md)
python run_phase6.py --n-seeds 5

# 7. Launch Phase 7 Streamlit Planner Exception Inbox
streamlit run app.py
```

## Running on Real Kaggle M5 Data

Download `sales_train_evaluation.csv` and `calendar.csv` from the Kaggle M5 Forecasting competition and run:

```bash
python run_phase6.py \
  --m5-sales data/sales_train_evaluation.csv \
  --m5-calendar data/calendar.csv \
  --skus 200 \
  --n-seeds 3 \
  --out-json eval_results_m5.json \
  --out-md EVALUATION_M5.md
```
