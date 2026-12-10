import pandas as pd

from ra.agent import AgentConfig
from ra.eval_harness import (
    EvalConfig,
    format_markdown_report,
    run_evaluation,
    save_results,
)


def test_three_arm_multi_seed_harness_runs_and_reports_spread(tmp_path):
    cfg = EvalConfig(
        n_stores=4,
        n_skus=20,
        days=110,
        n_faults=6,
        warmup=35,
        seeds=((7, 11, 3), (17, 21, 13)),
    )
    res = run_evaluation(
        eval_cfg=cfg,
        agent_cfg=AgentConfig(max_exceptions_per_day=4, warmup=35),
        persist_last_seed_db=str(tmp_path / "mem.db"),
    )

    assert set(res["aggregated"].keys()) == {"baseline", "rule_based", "agent"}
    assert len(res["per_seed"]) == 2
    assert len(res["findings"]) >= 2

    for arm in ("baseline", "rule_based", "agent"):
        assert res["aggregated"][arm]["fill_rate"]["mean"] is not None
        assert res["aggregated"][arm]["affected_fill_rate"]["std"] is not None
        assert res["aggregated"][arm]["total_cost"]["mean"] > 0

    assert res["aggregated"]["rule_based"]["diagnosis_accuracy"]["mean"] is not None
    assert res["aggregated"]["agent"]["diagnosis_accuracy"]["mean"] is not None

    md = format_markdown_report(res)
    assert "| Network Fill Rate |" in md
    assert "## Key Findings" in md

    save_results(res, str(tmp_path / "eval.json"), str(tmp_path / "EVAL.md"))
    assert (tmp_path / "eval.json").exists()
    assert (tmp_path / "EVAL.md").exists()


def test_harness_accepts_m5_csv_files_and_store_subset(tmp_path):
    days = [f"d_{i}" for i in range(1, 91)]
    rows = []
    for item_idx in range(6):
        for store_id in ("CA_1", "CA_2", "TX_1"):
            rows.append({
                "item_id": f"FOODS_{item_idx}",
                "store_id": store_id,
                **{d: 5 + (n % 4) for n, d in enumerate(days)},
            })
    s_path = tmp_path / "sales.csv"
    c_path = tmp_path / "cal.csv"
    pd.DataFrame(rows).to_csv(s_path, index=False)
    pd.DataFrame({"d": days, "date": pd.date_range("2016-01-01", periods=len(days)).astype(str)}).to_csv(
        c_path, index=False
    )

    cfg = EvalConfig(
        n_skus=5,
        n_faults=3,
        warmup=35,
        seeds=((7, 11, 3),),
        m5_sales_path=str(s_path),
        m5_calendar_path=str(c_path),
        m5_store_limit=2,
    )
    res = run_evaluation(eval_cfg=cfg, agent_cfg=AgentConfig(max_exceptions_per_day=3, warmup=35))
    assert res["config"]["dataset"] == "m5"
    assert res["per_seed"][0]["shape"] == {"days": 90, "stores": 2, "skus": 5}
