"""Exact, self-financing portfolio accounting.

One kernel turns daily asset returns and a schedule of target weights into
net returns, and every backtest in the Quant Lab books its P&L through it.

Conventions
-----------
* Row ``t`` of ``returns`` is the simple return earned over day ``t``.
* Row ``t`` of ``targets`` is either all ``NaN`` (hold: no trade) or the
  weights to trade to *before* day ``t``'s return, i.e. at the previous close.
  The caller must only use information available at that close.
* Weights are fractions of post-cost NAV. Whatever they leave over is cash,
  which earns zero.
* Between trades, weights drift with prices:
  ``w' = w * (1 + r) / (1 + w @ r)``. A fixed-mix strategy therefore has to
  trade at every rebalance to undo drift, and pays for it.
* A trade from drifted weights ``d`` to target ``w`` costs
  ``f = c * sum|(1 - f) * w - d|`` of day-start NAV, where ``c`` is the cost
  rate. The commission is paid out of the traded NAV, so ``f`` appears on both
  sides; it is solved as a fixed point, which is a contraction whenever
  ``c * sum|w| < 1``.
* Day ``t``'s net return is ``(1 - f_t) * (1 + w_t @ r_t) - 1``.

The kernel agrees with the sealed holdout study's independent implementation
(:func:`drr_framework.finance.holdout.statistics.portfolio`) on every
daily-rebalanced path, and with a currency-denominated reference ledger on
arbitrary schedules; ``tests/test_quant_correctness.py`` checks both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

_MAX_FEE_ITERATIONS = 200


@dataclass(frozen=True)
class Ledger:
    """Day-by-day result of :func:`simulate_ledger`. Arrays have one row per day."""

    #: Return after commissions, as a fraction of day-start NAV.
    net_returns: np.ndarray
    #: Return of the weights held over the day, before commissions.
    gross_returns: np.ndarray
    #: Sum of absolute trades, in units of day-start NAV (two-way).
    turnover: np.ndarray
    #: Commission paid, in units of day-start NAV.
    costs: np.ndarray
    #: Weights held over each day, as fractions of post-cost NAV.
    held_weights: np.ndarray
    #: Whether a trade was scheduled at the start of each day.
    traded: np.ndarray

    @property
    def nav(self) -> np.ndarray:
        """NAV path starting from 1.0, one entry longer than the daily arrays."""
        return np.concatenate(([1.0], np.cumprod(1.0 + self.net_returns)))


def max_drawdown_from_returns(returns: np.ndarray) -> float:
    """Worst peak-to-trough loss of the wealth path ``1, (1 + r_1), ...``.

    The initial capital is the first peak. Starting the path at ``1 + r_1``
    instead hides a first-day loss entirely.
    """
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + np.asarray(returns, dtype=float))))
    return float(np.min(wealth / np.maximum.accumulate(wealth) - 1.0))


def _solve_fee(target: np.ndarray, drifted: np.ndarray, rate: float) -> float:
    """Solve ``f = rate * sum|(1 - f) * target - drifted|`` for the commission."""
    if rate == 0.0:
        return 0.0
    fee = rate * float(np.abs(target - drifted).sum())
    for _ in range(_MAX_FEE_ITERATIONS):
        next_fee = rate * float(np.abs((1.0 - fee) * target - drifted).sum())
        if abs(next_fee - fee) <= 4.0 * np.finfo(float).eps * max(next_fee, 1e-300):
            return next_fee
        fee = next_fee
    raise ValueError("Transaction-cost fixed point did not converge")


def simulate_ledger(
    returns: np.ndarray,
    targets: np.ndarray,
    *,
    cost_bps: float,
    initial_weights: Optional[np.ndarray] = None,
    liquidate_at_end: bool = False,
) -> Ledger:
    """Book a schedule of target weights against daily returns.

    Args:
        returns: ``(n_days, n_assets)`` simple returns, each greater than -100%.
        targets: ``(n_days, n_assets)`` target weights; an all-``NaN`` row
            means hold. Rows may not be partially ``NaN``.
        cost_bps: Commission per unit of two-way turnover, in basis points.
        initial_weights: Weights held before the first day. ``None`` starts
            from cash, so building the first position is paid for.
        liquidate_at_end: Sell everything after the final day's return and
            charge the commission to the final day (the holdout convention).

    Returns:
        A :class:`Ledger`.
    """
    r = np.asarray(returns, dtype=float)
    w = np.asarray(targets, dtype=float)
    if r.ndim != 2 or w.shape != r.shape:
        raise ValueError(f"returns and targets must share a 2D shape; got {r.shape} and {w.shape}")
    if not np.isfinite(r).all():
        raise ValueError("returns must be finite")
    if (r <= -1.0).any():
        raise ValueError("A return at or below -100% wipes out the position")
    if not 0.0 <= cost_bps < 10_000.0:
        raise ValueError("cost_bps must be in [0, 10000)")

    hold = np.isnan(w)
    trade = ~hold.any(axis=1)
    if (hold.any(axis=1) & ~hold.all(axis=1)).any():
        raise ValueError("A target row is partially NaN; use all-NaN to hold")
    if not np.isfinite(w[trade]).all():
        raise ValueError("Target weights must be finite")

    rate = cost_bps / 10_000.0
    if trade.any() and rate * float(np.abs(w[trade]).sum(axis=1).max()) >= 1.0:
        raise ValueError("cost rate times gross exposure must be below 1")

    n_days, n_assets = r.shape
    drifted = np.zeros(n_assets) if initial_weights is None else np.asarray(initial_weights, float)
    if drifted.shape != (n_assets,) or not np.isfinite(drifted).all():
        raise ValueError("initial_weights must be a finite vector with one weight per asset")

    net = np.empty(n_days)
    gross = np.empty(n_days)
    turnover = np.zeros(n_days)
    costs = np.zeros(n_days)
    held = np.empty((n_days, n_assets))

    for day in range(n_days):
        if trade[day]:
            target = w[day]
            fee = _solve_fee(target, drifted, rate)
            traded = float(np.abs((1.0 - fee) * target - drifted).sum())
            # One more fixed-point step pins cost == rate * turnover exactly.
            fee = rate * traded
            position = target
        else:
            traded, fee, position = 0.0, 0.0, drifted
        day_gross = float(position @ r[day])
        growth = 1.0 + day_gross
        if growth <= 0.0:
            raise ValueError(f"Portfolio NAV is wiped out on day {day}")
        held[day] = position
        gross[day] = day_gross
        turnover[day] = traded
        costs[day] = fee
        net[day] = (1.0 - fee) * growth - 1.0
        drifted = position * (1.0 + r[day]) / growth

    if liquidate_at_end and n_days:
        exit_turnover = float(np.abs(drifted).sum())
        exit_fee = rate * exit_turnover
        terminal = 1.0 + net[-1]
        net[-1] = terminal * (1.0 - exit_fee) - 1.0
        turnover[-1] += terminal * exit_turnover
        costs[-1] += terminal * exit_fee

    return Ledger(
        net_returns=net,
        gross_returns=gross,
        turnover=turnover,
        costs=costs,
        held_weights=held,
        traded=trade,
    )
