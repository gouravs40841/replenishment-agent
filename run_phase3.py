"""Compare Baseline vs. Rule-Based Exception Handler (Phase 3) on default 12-fault world."""
import json

from ra.costs import CostConfig, compute_run_costs
from ra.data import generate_synthetic
from ra.diagnosis import evaluate_diagnoses
from ra.faults import generate_faults
from ra.metrics import summarize
from ra.policy import BaselinePolicy
from ra.rule_policy import RuleBasedExceptionPolicy
from ra.sim import Simulator


def main():
    data = generate_synthetic()
    T, S, K = data.demand.shape
    faults = generate_faults(T, S, K, n=12, seed=11, warmup=35)
    cost_cfg = CostConfig()

    base_res = Simulator(data, faults=faults).run(BaselinePolicy())
    rule_pol = RuleBasedExceptionPolicy(warmup=35)
    rule_res = Simulator(data, faults=faults).run(rule_pol)

    report = {
        "baseline": {
            "service": summarize(base_res, warmup=35),
            "costs": compute_run_costs(base_res, cost_cfg, warmup=35),
        },
        "rule_based": {
            "service": summarize(rule_res, warmup=35),
            "costs": compute_run_costs(rule_res, cost_cfg, warmup=35),
            "applied_actions": len(rule_pol.applied_proposals),
            "diagnosis_accuracy": evaluate_diagnoses(rule_pol.diagnoses, faults),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
