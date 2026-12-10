"""CLI entrypoint for Phase 6 multi-seed 3-arm evaluation."""
import argparse

from ra.agent import AgentConfig, ClaudeLLMBackend, MockLLMBackend
from ra.eval_harness import (
    DEFAULT_SEEDS,
    EvalConfig,
    format_markdown_report,
    run_evaluation,
    save_results,
)


def main():
    parser = argparse.ArgumentParser(description="Run Phase 6 3-arm multi-seed benchmark.")
    parser.add_argument("--claude", action="store_true", help="Use live Anthropic Claude API (needs ANTHROPIC_API_KEY).")
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--n-seeds", type=int, default=5, help="Number of seed triplets (1..5).")
    parser.add_argument("--stores", type=int, default=10)
    parser.add_argument("--skus", type=int, default=200)
    parser.add_argument("--days", type=int, default=400)
    parser.add_argument("--faults", type=int, default=12)
    parser.add_argument("--max-exc-per-day", type=int, default=8)
    parser.add_argument("--m5-sales", default=None, help="Path to Kaggle M5 sales_train_evaluation.csv")
    parser.add_argument("--m5-calendar", default=None, help="Path to Kaggle M5 calendar.csv")
    parser.add_argument("--m5-store-limit", type=int, default=None, help="Optional subset of M5 stores (e.g. 5)")
    parser.add_argument("--out-json", default="eval_results.json")
    parser.add_argument("--out-md", default="EVALUATION.md")
    parser.add_argument("--db", default="decision_memory.db", help="Persist last seed's decisions for Streamlit.")
    args = parser.parse_args()

    seeds = DEFAULT_SEEDS[: max(1, min(args.n_seeds, len(DEFAULT_SEEDS)))]
    eval_cfg = EvalConfig(
        n_stores=args.stores,
        n_skus=args.skus,
        days=args.days,
        n_faults=args.faults,
        seeds=seeds,
        m5_sales_path=args.m5_sales,
        m5_calendar_path=args.m5_calendar,
        m5_store_limit=args.m5_store_limit,
    )
    agent_cfg = AgentConfig(model=args.model, max_exceptions_per_day=args.max_exc_per_day)
    backend_factory = (lambda: ClaudeLLMBackend(model=args.model)) if args.claude else MockLLMBackend

    results = run_evaluation(
        eval_cfg=eval_cfg,
        agent_cfg=agent_cfg,
        backend_factory=backend_factory,
        persist_last_seed_db=args.db,
    )
    save_results(results, args.out_json, args.out_md)
    print(format_markdown_report(results))
    print(f"Saved JSON -> {args.out_json} | Markdown -> {args.out_md} | Decision Memory -> {args.db}")


if __name__ == "__main__":
    main()
