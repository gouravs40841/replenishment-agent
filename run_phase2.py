"""Run Phase 2 detector benchmark against the default 12-fault simulation."""
import json

from ra.data import generate_synthetic
from ra.detectors import DetectorSuite, ObservingPolicy, exceptions_to_dataframe
from ra.eval_detectors import evaluate_detectors
from ra.faults import generate_faults
from ra.metrics import summarize
from ra.policy import BaselinePolicy
from ra.sim import Simulator


def main():
    data = generate_synthetic()
    T, S, K = data.demand.shape
    faults = generate_faults(T, S, K, n=12, seed=11, warmup=35)

    obs_policy = ObservingPolicy(BaselinePolicy(), DetectorSuite(), warmup=35)
    res = Simulator(data, faults=faults).run(obs_policy)

    df = exceptions_to_dataframe(obs_policy.exceptions)
    report = evaluate_detectors(obs_policy.exceptions, faults, T, S, K, warmup=35)

    print("=== Simulation Metrics (12 Faults) ===")
    print(json.dumps(summarize(res), indent=2))
    print(f"\nTotal orders tracked: {len(res.orders):,}")
    print(f"Total exception events (>= day 35): {len(df):,}")
    print("\n=== Detector Counts ===")
    print(df["exc_type"].value_counts().to_string())
    print("\n=== Phase 2 Detector Scorecard ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
