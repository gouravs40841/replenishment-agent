"""Run Phase 4+5 agentic loop (offline mock by default, or pass --claude for live API)."""
import argparse
import json

from ra.agent import AgentConfig, AgenticReplenishmentPolicy, ClaudeLLMBackend, MockLLMBackend
from ra.costs import CostConfig, compute_run_costs
from ra.data import generate_synthetic
from ra.diagnosis import evaluate_diagnoses
from ra.faults import generate_faults
from ra.memory import DecisionMemory
from ra.metrics import summarize
from ra.sim import Simulator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--claude", action="store_true", help="Use live Anthropic Claude API (requires ANTHROPIC_API_KEY).")
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--db", default="decision_memory.db", help="SQLite path for persistent Decision Memory.")
    parser.add_argument("--days", type=int, default=160)
    args = parser.parse_args()

    data = generate_synthetic(n_stores=6, n_skus=50, days=args.days, seed=7)
    T, S, K = data.demand.shape
    faults = generate_faults(T, S, K, n=9, seed=11, warmup=35)

    backend = ClaudeLLMBackend(model=args.model) if args.claude else MockLLMBackend()
    mem = DecisionMemory(args.db)
    pol = AgenticReplenishmentPolicy(
        backend=backend,
        agent_cfg=AgentConfig(model=args.model, max_exceptions_per_day=5, warmup=35),
        memory=mem,
    )
    res = Simulator(data, faults=faults).run(pol)

    report = {
        "run_id": pol.run_id,
        "backend": "claude" if args.claude else "mock",
        "llm_calls": backend.calls,
        "tokens": {"input": backend.input_tokens, "output": backend.output_tokens},
        "planner_touches": pol.planner_touches,
        "service": summarize(res, warmup=35),
        "costs": compute_run_costs(res, CostConfig(), warmup=35, planner_touches=pol.planner_touches),
        "diagnosis": evaluate_diagnoses(pol.diagnoses, faults),
        "memory_summary": mem.summary_stats(run_id=pol.run_id),
    }
    print(json.dumps(report, indent=2))
    mem.close()


if __name__ == "__main__":
    main()
