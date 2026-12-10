"""Injected disruptions. The policy never sees these, so each one is a real
surprise, and we keep them as ground truth to score the agent's diagnoses later."""
from dataclasses import dataclass

import numpy as np

KINDS = ("lead_time_slip", "demand_spike", "dc_shortage")


@dataclass
class Fault:
    id: int
    kind: str
    start: int
    end: int
    stores: list
    skus: list
    magnitude: float  # slip: extra days | spike: multiplier | shortage: fraction of DC receipts delivered


def generate_faults(T, S, K, n=12, seed=11, warmup=35):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        kind = KINDS[i % 3]
        if kind == "lead_time_slip":
            dur, mag = int(rng.integers(10, 21)), float(rng.integers(3, 7))
            stores = rng.choice(S, size=int(rng.integers(1, min(4, S + 1))), replace=False)
            skus = rng.choice(K, size=int(rng.integers(min(5, K), min(16, K + 1))), replace=False)
        elif kind == "demand_spike":
            dur, mag = int(rng.integers(7, 15)), float(rng.uniform(2.0, 3.0))
            stores = rng.choice(S, size=int(rng.integers(1, min(4, S + 1))), replace=False)
            skus = rng.choice(K, size=int(rng.integers(min(3, K), min(11, K + 1))), replace=False)
        else:
            dur, mag = 14, float(rng.uniform(0.2, 0.5))
            stores = np.arange(S)
            skus = rng.choice(K, size=int(rng.integers(min(5, K), min(16, K + 1))), replace=False)
        start = int(rng.integers(warmup, max(warmup + 1, T - dur - 10)))
        out.append(Fault(i, kind, start, start + dur, sorted(stores.tolist()), sorted(skus.tolist()), mag))
    return out
