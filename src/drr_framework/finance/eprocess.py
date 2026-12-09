"""Anytime-valid evidence that a trading record earns predictable net profit.

A fixed-horizon *t*-test may be read once. A forward record that is checked every
month, and stopped when it looks good, needs a test whose error rate survives
peeking. This module provides one: a betting e-process.

Null hypothesis
    Every period's net return ``x_t`` has conditional mean at most zero given
    everything known before the period: ``E[x_t | F_{t-1}] <= 0``. It is the
    natural "no predictable net profit" null for a strategy whose positions are
    fixed before the period starts. Heteroskedasticity, heavy tails and
    volatility clustering are allowed.

Statistic
    For each betting fraction ``lam_t`` fixed before period ``t`` the wealth
    ``prod(1 + lam_s * x_s)`` is a nonnegative supermartingale under the null,
    provided that every ``1 + lam_s * x_s`` is positive. Half of the initial
    wealth is spread equally over fixed fractions in :data:`LAMBDAS`; the other
    half bets a predictable plug-in fraction, a growth-optimal ratio of the
    running mean to the running second moment of past returns, shrunk towards
    zero by ``prior_periods`` pseudo-observations and capped at the largest fixed
    fraction. A fixed-weight average of supermartingales is a supermartingale, so
    by Ville's inequality ``P(sup_t E_t >= 1 / alpha) <= alpha``: the record may
    be inspected after every period and stopped at any time, and the false-claim
    rate stays at most ``alpha``.

Maintained assumption
    The bound ``1 + lam_t * x_t > 0`` is an assumption about the strategy's worst
    single-period loss: with the largest fraction 4, a loss above 25% in one
    period. A path that violates it is wiped out (its wealth is set to zero) and
    the violation is reported, because validity is then no longer guaranteed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

#: Fixed betting fractions of the mixture and their equal prior weights.
LAMBDAS = (0.5, 1.0, 2.0, 3.0, 4.0)
ALPHA = 0.05
PLUGIN_WEIGHT = 0.5
PRIOR_PERIODS = 90


@dataclass(frozen=True)
class EProcess:
    """Path of the mixture e-process ``E_0 = 1, E_1, ..., E_n``."""

    path: np.ndarray
    #: First period index (1-based count of periods) at which ``E >= 1/alpha``.
    crossed_at: Optional[int]
    threshold: float
    #: Periods in which some ``1 + lam * x`` was not positive.
    bound_violations: int
    max_value: float

    @property
    def final(self) -> float:
        return float(self.path[-1])

    def summary(self) -> dict:
        return {
            "periods": int(len(self.path) - 1),
            "final_e_value": self.final,
            "max_e_value": self.max_value,
            "threshold": self.threshold,
            "crossed_at_period": self.crossed_at,
            "bound_violations": self.bound_violations,
        }


def plugin_fractions(x: np.ndarray, prior_sd: float, cap: float, prior_periods: int) -> np.ndarray:
    """Betting fraction for period ``t`` from periods before ``t`` only."""
    previous = np.concatenate(([0.0], np.cumsum(x)[:-1]))
    previous_sq = np.concatenate(([0.0], np.cumsum(x * x)[:-1]))
    seen = np.arange(len(x)) + prior_periods
    mean = previous / seen
    second = (previous_sq + prior_periods * prior_sd**2) / seen
    return np.clip(mean / second, 0.0, cap)


def betting_eprocess(
    returns: Sequence[float],
    prior_sd: float,
    lambdas: Sequence[float] = LAMBDAS,
    alpha: float = ALPHA,
    plugin_weight: float = PLUGIN_WEIGHT,
    prior_periods: int = PRIOR_PERIODS,
) -> EProcess:
    """Fixed-weight mixture of fixed-fraction and plug-in betting wealths.

    ``prior_sd`` is the per-period return scale the plug-in assumes before it
    has data, for example the strategy's target volatility per period.
    """
    x = np.asarray(returns, dtype=float)
    lam = np.asarray(lambdas, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("returns must be a finite one-dimensional sequence")
    if lam.ndim != 1 or len(lam) == 0 or (lam <= 0).any() or not np.isfinite(lam).all():
        raise ValueError("betting fractions must be positive and finite")
    if not 0 < alpha < 1 or not 0 <= plugin_weight <= 1:
        raise ValueError("alpha must lie in (0, 1) and plugin_weight in [0, 1]")
    if not prior_sd > 0 or prior_periods < 1:
        raise ValueError("prior_sd must be positive and prior_periods at least one")
    fractions = np.column_stack(
        [
            np.broadcast_to(lam, (len(x), len(lam))),
            plugin_fractions(x, prior_sd, lam.max(), prior_periods),
        ]
    )
    weights = np.append(np.full(len(lam), (1 - plugin_weight) / len(lam)), plugin_weight)
    factors = 1.0 + fractions * x[:, None]
    violated = factors <= 0
    logs = np.log(np.where(violated, 1.0, factors))
    logs[violated] = -np.inf
    log_wealth = np.vstack([np.zeros(len(weights)), np.cumsum(logs, axis=0)])
    peak = np.max(log_wealth, axis=1)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    path = np.exp(peak) * (np.exp(log_wealth - peak[:, None]) @ weights)
    threshold = 1.0 / alpha
    hits = np.flatnonzero(path >= threshold)
    return EProcess(
        path=path,
        crossed_at=int(hits[0]) if len(hits) else None,
        threshold=threshold,
        bound_violations=int(violated.any(axis=1).sum()),
        max_value=float(path.max()),
    )


def crossing_distribution(
    returns: Sequence[float],
    horizon: int,
    prior_sd: float,
    *,
    mean_shift: Optional[float] = None,
    block: int = 20,
    replicates: int = 2000,
    seed: int = 0,
    lambdas: Sequence[float] = LAMBDAS,
    alpha: float = ALPHA,
) -> dict:
    """How soon would a record like this one cross the threshold?

    Circular moving blocks resample the supplied returns. With ``mean_shift``
    their mean is first replaced by that value (zero checks size; a shrunk
    effect plans a forward test); without it the observed mean is kept. Returns the crossing probability within
    ``horizon`` periods and quantiles of the crossing time among crossings.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < block or not np.isfinite(x).all():
        raise ValueError("Need a finite return history at least one block long")
    if mean_shift is not None:
        x = x - x.mean() + mean_shift
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(horizon / block))
    times = []
    for _ in range(replicates):
        starts = rng.integers(0, len(x), size=n_blocks)
        idx = ((starts[:, None] + np.arange(block)) % len(x)).reshape(-1)[:horizon]
        crossed = betting_eprocess(x[idx], prior_sd, lambdas, alpha).crossed_at
        if crossed is not None:
            times.append(crossed)
    times = np.asarray(times, dtype=float)
    return {
        "horizon_periods": int(horizon),
        "mean_per_period": float(x.mean()),
        "replicates": int(replicates),
        "crossing_probability": float(len(times) / replicates),
        "crossing_time_quantiles": (
            {q: float(np.quantile(times, float(q))) for q in ("0.25", "0.5", "0.75")}
            if len(times)
            else None
        ),
    }
