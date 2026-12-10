"""Run Phase 1 baseline simulation (clean vs. 12 injected faults)."""
import json

from ra.data import generate_synthetic
from ra.eval_harness import summarize_affected_lanes
from ra.faults import generate_faults
from ra.metrics import summarize
from ra.policy import BaselinePolicy
from ra.sim import Simulator


def main():
    data = generate_synthetic()
    T, S, K = data.demand.shape
    faults = generate_faults(T, S, K, n=12, seed=11, warmup=35)

    clean = Simulator(data).run(BaselinePolicy())
    hit = Simulator(data, faults=faults).run(BaselinePolicy())

    print("=== Clean Run (No Faults) ===")
    print(json.dumps(summarize(clean), indent=2))
    print("\n=== 12 Injected Faults (Network Totals) ===")
    print(json.dumps(summarize(hit), indent=2))
    print("\n=== 12 Injected Faults (Affected Lanes + 10d Echo) ===")
    print(json.dumps(summarize_affected_lanes(hit, faults), indent=2))


if __name__ == "__main__":
    main()
