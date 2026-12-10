"""Prospective tests for E[X_t | past] <= 0 under explicit support or moment assumptions.

The hash-pinned finance.eprocess module reproduces the sealed 2026 experiment.
Use this module for new grades. See experiments/perp_alpha/forward_validity.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .eprocess import ALPHA, LAMBDAS, PLUGIN_WEIGHT, PRIOR_PERIODS, plugin_fractions


@dataclass(frozen=True)
class ForwardEvidence:
    """Log wealth including time zero. On a support breach only the pre-breach prefix is computed."""

    method: str
    validity: str
    periods: int
    log_path: np.ndarray
    assumption: str
    bound: float
    bound_violations: int = 0
    first_violation_period: Optional[int] = None

    @property
    def diagnostic_crossing(self) -> Optional[int]:
        hits = np.flatnonzero(self.log_path >= np.log(1 / ALPHA))
        return int(hits[0]) if hits.size else None

    @property
    def crossed_at(self) -> Optional[int]:
        return self.diagnostic_crossing if self.validity == "CONDITIONAL" else None

    @property
    def status(self) -> str:
        if self.validity != "CONDITIONAL":
            return self.validity
        return "SIGNIFICANT_NET_PROFIT" if self.crossed_at is not None else "PENDING"

    def summary(self) -> dict:
        def e_value(log_value):
            if self.validity != "CONDITIONAL" or log_value > np.log(np.finfo(float).max):
                return None
            return float(np.exp(log_value))

        final = float(self.log_path[-1])
        peak = float(np.max(self.log_path))
        return {
            "method": self.method,
            "validity": self.validity,
            "assumption": self.assumption,
            "bound": self.bound,
            "periods": self.periods,
            "threshold": 1 / ALPHA,
            "final_e_value": e_value(final),
            "max_e_value": e_value(peak),
            "crossed_at_period": self.crossed_at,
            "bound_violations": self.bound_violations,
            "first_violation_period": self.first_violation_period,
            "diagnostic_periods": len(self.log_path) - 1,
            "diagnostic_final_log_wealth": final if np.isfinite(final) else None,
            "diagnostic_max_log_wealth": peak,
            "diagnostic_crossed_at_period": self.diagnostic_crossing,
        }


def _returns(values: Sequence[float]) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("returns must be a finite one-dimensional sequence")
    return x


def bounded_evidence(
    returns: Sequence[float],
    prior_sd: float,
    *,
    max_loss: float,
    support_guaranteed: bool = False,
) -> ForwardEvidence:
    """Linear mixture on raw returns. Each predictable stake is capped at 1/max_loss.

    A claim requires an ex-ante guarantee X_t >= -max_loss on every possible
    outcome. A declared planning assumption alone leaves the result diagnostic.
    Any observed breach suppresses the claim on the whole record, including old hits.
    """
    x = _returns(returns)
    if not np.isfinite([max_loss, prior_sd]).all() or min(max_loss, prior_sd) <= 0:
        raise ValueError("max_loss and prior_sd must be finite and positive")
    if not isinstance(support_guaranteed, bool):
        raise ValueError("support_guaranteed must be a boolean")
    breaches = np.flatnonzero(x < -max_loss)
    stop = int(breaches[0]) if breaches.size else len(x)
    prefix = x[:stop]
    validity = "CONDITIONAL" if support_guaranteed else "UNVERIFIED_LOSS_BOUND"
    if breaches.size:
        validity = "LOSS_BOUND_VIOLATED"

    path = np.zeros(stop + 1)
    if stop:
        # Avoid taking the reciprocal of a tiny bound when no cap is needed.
        cap = max(LAMBDAS)
        if max_loss > 1 / cap:
            cap = 1.0 / max_loss
            if cap * max_loss > 1:
                cap = float(np.nextafter(cap, 0))
        fixed = np.minimum(LAMBDAS, cap)
        weights = np.append(np.full(len(fixed), (1 - PLUGIN_WEIGHT) / len(fixed)), PLUGIN_WEIGHT)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            plugin = plugin_fractions(prefix, prior_sd, cap, PRIOR_PERIODS)
            stakes = np.column_stack((np.broadcast_to(fixed, (stop, len(fixed))), plugin))
            # log(0) = -inf: exactly zero wealth is valid and absorbing.
            with np.errstate(divide="ignore"):
                increments = np.log1p(stakes * prefix[:, None])
            log_accounts = np.cumsum(increments, axis=0) + np.log(weights)
            path[1:] = np.logaddexp.reduce(log_accounts, axis=1)
    return ForwardEvidence(
        "bounded_linear_mixture",
        validity,
        len(x),
        path,
        "almost_sure_max_loss",
        max_loss,
        len(breaches),
        stop + 1 if breaches.size else None,
    )


def moment_evidence(
    returns: Sequence[float], *, second_moment: float, fraction: float = 4.0
) -> ForwardEvidence:
    """Catoni-style factors under a known E[X_t^2 | past] <= second_moment.

    Both inputs must be fixed before observing the record. The target is the
    original conditional mean. A target volatility or sample variance is insufficient.
    """
    x = _returns(returns)
    if not np.isfinite([fraction, second_moment]).all() or min(fraction, second_moment) <= 0:
        raise ValueError("fraction and second_moment must be finite and positive")
    log_fraction = np.log(fraction)
    with np.errstate(divide="ignore"):
        log_abs_u = log_fraction + np.log(np.abs(x))
    # log(1 + |u| + u^2/2) without squaring an extreme observation.
    magnitude = np.logaddexp(0, np.logaddexp(log_abs_u, 2 * log_abs_u - np.log(2)))
    penalty = np.logaddexp(0, 2 * log_fraction + np.log(second_moment) - np.log(2))
    increments = np.sign(x) * magnitude - penalty
    return ForwardEvidence(
        "catoni_second_moment",
        "CONDITIONAL",
        len(x),
        np.r_[0.0, np.cumsum(increments)],
        "conditional_raw_second_moment_upper_bound",
        second_moment,
    )
