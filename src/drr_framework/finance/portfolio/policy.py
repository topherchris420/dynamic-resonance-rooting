"""
Portfolio Policy, Constraints, and Conversions.
"""

from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from ..types import MarketResonanceState


def annual_to_daily_rf(annual_rf: float, trading_days: int = 252) -> float:
    """Convert annualized risk-free rate to daily compounding rate."""
    if annual_rf < -1.0:
        raise ValueError("Annual risk-free rate cannot be less than -100%.")
    return float((1.0 + annual_rf) ** (1.0 / trading_days) - 1.0)


_THRESHOLD_TYPES = ("fixed", "expanding_percentile", "rolling_percentile", "z_score")


class PortfolioRegimePolicy:
    """
    Policy abstraction mapping MarketResonanceState to a portfolio risk policy mode.

    Modes supported: 'standard' (e.g. Mean-Variance) vs 'high_resonance' (e.g. CVaR).

    Threshold types:
    - 'fixed': Fixed threshold on mean_depth
    - 'expanding_percentile': Percentile threshold computed over expanding historical history
    - 'rolling_percentile': Percentile threshold computed over rolling historical window
    - 'z_score': Z-score threshold computed over historical history

    The policy is stateful: every decision appends its metric to the history
    that later thresholds use. One instance therefore belongs to one pass
    through time. Reusing it for a second pass lets that pass's early decisions
    see the first pass's later states; call :meth:`reset` or build a new one.
    """

    def __init__(
        self,
        threshold_type: str = "expanding_percentile",
        fixed_threshold: float = 0.70,
        percentile: float = 80.0,
        rolling_window: int = 252,
        z_threshold: float = 1.0,
        metric_name: str = "mean_depth",
    ):
        if threshold_type not in _THRESHOLD_TYPES:
            raise ValueError(f"Unknown threshold_type: {threshold_type}")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError("percentile must be in [0, 100]")
        if rolling_window < 1:
            raise ValueError("rolling_window must be at least 1")
        self.threshold_type = threshold_type
        self.fixed_threshold = fixed_threshold
        self.percentile = percentile
        self.rolling_window = rolling_window
        self.z_threshold = z_threshold
        self.metric_name = metric_name

        self._history: List[float] = []

    def reset(self) -> None:
        """Forget every earlier state, as at the start of a new pass through time."""
        self._history = []

    def choose_policy(self, state: MarketResonanceState) -> str:
        """
        Determine policy mode ('standard' vs 'high_resonance') using only history available up to t.

        The current state's metric joins the history only AFTER the threshold
        for t has been computed, so a decision never sees its own input twice.
        """
        current_val = getattr(state, self.metric_name, state.mean_depth)

        if self.threshold_type == "fixed" or len(self._history) < 10:
            # Fixed rule, and the warm-up fallback for the adaptive rules.
            is_high = current_val > self.fixed_threshold
        elif self.threshold_type == "expanding_percentile":
            is_high = current_val > float(np.percentile(self._history, self.percentile))
        elif self.threshold_type == "rolling_percentile":
            window = self._history[-self.rolling_window :]
            is_high = current_val > float(np.percentile(window, self.percentile))
        else:  # z_score
            hist = np.array(self._history)
            std = np.std(hist)
            z = (current_val - np.mean(hist)) / std if std > 1e-8 else 0.0
            is_high = z > self.z_threshold

        self._history.append(current_val)

        return "high_resonance" if is_high else "standard"


#: Backward-compatible name; both names refer to the single implementation.
DRRRegimePortfolioPolicy = PortfolioRegimePolicy
