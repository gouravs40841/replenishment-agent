"""Policy interface, observable order/transfer records, action hooks, and baseline policy."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Order:
    """Observable DC->store shipment record. Never exposes the hidden scheduled arrival."""
    order_id: int
    store: int
    sku: int
    qty: int
    order_day: int
    expected_arrival: int
    actual_arrival: int | None = None
    qty_requested: int = 0
    expedited: bool = False
    expedited_day: int | None = None


@dataclass(frozen=True, slots=True)
class ExpediteAction:
    """Request to shorten remaining transit time of an open DC->store order."""
    order_id: int
    days_saved: int = 2


@dataclass(frozen=True, slots=True)
class TransferAction:
    """Request to reallocate on-hand stock from one store to another."""
    from_store: int
    to_store: int
    sku: int
    qty: int


@dataclass(frozen=True, slots=True)
class ExpediteRecord:
    """Executed expedite logged by Simulator."""
    day: int
    order_id: int
    store: int
    sku: int
    qty: int
    days_saved_actual: int


@dataclass(frozen=True, slots=True)
class TransferRecord:
    """Executed store-to-store transfer logged by Simulator."""
    day: int
    from_store: int
    to_store: int
    sku: int
    qty: int
    arrival_day: int


@dataclass(frozen=True)
class PolicyActions:
    """Full daily decision bundle returned by policies that implement `act(state)`."""
    order_quantities: np.ndarray
    expedites: tuple[ExpediteAction, ...] = ()
    transfers: tuple[TransferAction, ...] = ()


@dataclass
class PolicyState:
    t: int
    on_hand: np.ndarray                          # (S, K) after today's sales
    inbound: np.ndarray                          # (S, K) DC->store units on order
    sales_hist: np.ndarray                       # (t+1, S, K) observed sales (censored by stockouts)
    lt_mean: np.ndarray                          # (S, K) nominal lead time the planner believes in
    dc_stock: np.ndarray                         # (K,)
    open_orders: tuple[Order, ...] = ()          # in-transit DC->store orders
    recent_receipts: tuple[Order, ...] = ()      # DC->store receipts in trailing window
    dc_alloc_ratio: np.ndarray | None = None     # (K,) previous day's DC fill ratio
    dc_open_req: np.ndarray | None = None        # (K,) previous day's total store requests
    dc_lead_time: int = 7
    transfer_inbound: np.ndarray | None = None   # (S, K) store-to-store transfer units in transit
    transfer_lead_time: int = 1


class BaselinePolicy:
    """Order-up-to: target = mu * (L + review) + z * sigma * sqrt(L + review),
    with mu and sigma from a trailing window. This is the 'no agent' control."""

    def __init__(self, window=28, z=1.65, review=1):
        self.window, self.z, self.review = window, z, review

    def order_quantities(self, st: PolicyState) -> np.ndarray:
        h = st.sales_hist[max(0, st.t + 1 - self.window):]
        mu, sd = h.mean(0), h.std(0)
        L = st.lt_mean + self.review
        target = mu * L + self.z * sd * np.sqrt(L)
        tr_inb = st.transfer_inbound if st.transfer_inbound is not None else 0
        return np.ceil(np.maximum(0, target - (st.on_hand + st.inbound + tr_inb)))
