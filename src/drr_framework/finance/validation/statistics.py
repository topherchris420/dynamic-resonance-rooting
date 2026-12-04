"""
Statistical Validation & Negative Controls Module.

Implements rigorous statistical testing (Pearson/Spearman correlations, Newey-West HAC standard errors,
FDR p-value corrections) and dependence-preserving negative controls (circularly rotated features)
for DRR market signals.
"""

import logging
from typing import Dict, Any, Sequence, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from ..labels import forward_realized_volatility, overlap_lag

logger = logging.getLogger(__name__)


def calculate_hac_standard_errors(
    x: pd.Series,
    y: pd.Series,
    max_lag: int = 5,
) -> Tuple[float, float, float]:
    """
    Compute OLS regression coefficient and Newey-West / HAC heteroskedasticity and autocorrelation robust standard error.

    Returns:
        Tuple of (beta_coefficient, hac_std_error, t_statistic).
    """
    valid = x.notna() & y.notna()
    x_c, y_c = x[valid].to_numpy(), y[valid].to_numpy()
    n = len(x_c)

    if n < 10:
        return 0.0, 1.0, 0.0

    X = np.column_stack([np.ones(n), x_c])
    beta = np.linalg.lstsq(X, y_c, rcond=None)[0]
    residuals = y_c - X @ beta

    # Compute HAC covariance matrix
    xtx_inv = np.linalg.inv(X.T @ X)
    S = (X.T * residuals) @ (X * residuals[:, None]) / n

    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma = (X[lag:].T * residuals[lag:]) @ (X[:-lag] * residuals[:-lag, None]) / n
        S += weight * (gamma + gamma.T)

    hac_cov = n * (xtx_inv @ S @ xtx_inv)
    hac_se = np.sqrt(max(1e-12, hac_cov[1, 1]))
    t_stat = beta[1] / hac_se if hac_se > 1e-8 else 0.0

    return float(beta[1]), float(hac_se), float(t_stat)


def benjamini_hochberg_fdr(
    p_values: Sequence[float], alpha: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Benjamini-Hochberg False Discovery Rate (FDR) procedure to control for multiple hypothesis testing.

    Returns:
        Tuple of (boolean array indicating significance, adjusted p-values).
    """
    pvals = np.asarray(p_values, dtype=float)
    n = len(pvals)
    if n == 0:
        return np.array([]), np.array([])

    sorted_idx = np.argsort(pvals)
    sorted_pvals = pvals[sorted_idx]

    # Calculate adjusted p-values
    adj_pvals = np.zeros(n)
    cum_min = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        adj_p = (sorted_pvals[i] * n) / rank
        cum_min = min(cum_min, adj_p)
        adj_pvals[i] = cum_min

    adj_pvals = np.clip(adj_pvals, 0.0, 1.0)

    # Re-order to original sequence
    reordered_adj_pvals = np.zeros(n)
    reordered_adj_pvals[sorted_idx] = adj_pvals
    is_significant = reordered_adj_pvals <= alpha

    return is_significant, reordered_adj_pvals


def circular_shift_rank_ic_test(
    x: np.ndarray,
    y: np.ndarray,
    min_shift: int,
    n_rotations: int,
    rng: np.random.Generator,
) -> Optional[Tuple[float, float, np.ndarray]]:
    """Spearman IC of ``x`` with ``y`` and its two-sided p-value under circular rotation.

    ``x`` is rotated by offsets in ``[min_shift, n - min_shift]``, which keeps
    its autocorrelation and marginal distribution and breaks only its alignment
    with ``y``. Pick ``min_shift`` at least as long as the overlap between
    consecutive targets. Spearman IC is the Pearson correlation of ranks, and
    ranking commutes with rotation, so every rotated IC is one dot product of
    standardized rank vectors. The p-value carries the +1 correction.

    When there are no more admissible offsets ``K = n - 2 min_shift + 1`` than
    ``n_rotations``, every offset is used once and ``rng`` is not consumed. The
    p-value is then ``(1 + #{|IC_s| >= |IC|}) / (K + 1)`` with no Monte Carlo
    error, and it can never fall below ``1 / (K + 1)``. Drawing with replacement
    from so few offsets reported ``1 / (n_rotations + 1)`` whenever the observed
    alignment beat all of them: 23% false alarms at nominal 5% with ``K = 11``
    (``docs/null-calibration-study.md``, H4). Otherwise ``n_rotations`` offsets
    are drawn uniformly with replacement.

    The test is not exact for an ordinary stationary signal. The exclusion band
    and the wrap-around seam make it over-reject when either series is
    persistent and ``n`` is small; the calibration study measured 5–16% at a
    nominal 5% on stationary AR(1) nulls. Treat its p-value as approximate.

    Returns:
        ``(ic, p_value, null_ics)``, or ``None`` when either input is constant.
        ``null_ics`` has ``min(K, n_rotations)`` entries.
    """
    x_rank = stats.rankdata(np.asarray(x, dtype=float))
    y_rank = stats.rankdata(np.asarray(y, dtype=float))
    n = len(x_rank)
    if len(y_rank) != n:
        raise ValueError("x and y must have the same length")
    if n - 2 * min_shift < 1 or min_shift < 1:
        raise ValueError("Series too short for the requested minimum rotation")
    if np.ptp(x_rank) == 0 or np.ptp(y_rank) == 0:
        return None
    zx = (x_rank - x_rank.mean()) / x_rank.std()
    zy = (y_rank - y_rank.mean()) / y_rank.std()
    ic = float(np.mean(zx * zy))
    admissible = n - 2 * min_shift + 1
    if admissible <= n_rotations:
        shifts = np.arange(min_shift, n - min_shift + 1)
    else:
        shifts = rng.integers(min_shift, n - min_shift + 1, size=n_rotations)
    null = np.array([np.mean(np.roll(zx, int(shift)) * zy) for shift in shifts])
    p_value = (1.0 + float(np.sum(np.abs(null) >= abs(ic)))) / (len(shifts) + 1.0)
    return ic, p_value, null


def run_negative_controls(
    drr_states: pd.DataFrame,
    market_returns: pd.DataFrame,
    horizon: int = 20,
    n_shuffles: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Test the signal's rank IC with forward volatility against a dependence-preserving null.

    The forward volatility target is built on the native return grid and then
    read at the signal dates. The null rotates the signal circularly by a
    uniformly drawn offset that is at least one full forward window away from
    zero in both directions. Rotation keeps the signal's autocorrelation and
    marginal distribution and breaks only its alignment with the target, which
    is the hypothesis under test.

    A date shuffle, the previous null, destroys the signal's autocorrelation.
    Two independent but persistent series then look far more aligned than a
    shuffle can explain: on an AR(1) signal (phi = 0.97) against an independent
    persistent volatility process it rejected 73.5% of true nulls at a nominal
    5% level. The p-value carries the +1 correction,
    ``(1 + #{|IC_null| >= |IC_obs|}) / (n_shuffles + 1)``, so it is never zero.

    Args:
        drr_states: Signals indexed by date; ``mean_depth`` is used when present.
        market_returns: Asset returns on their native grid.
        horizon: Forward window length in grid rows.
        n_shuffles: Number of circular rotations drawn for the null.
        seed: Seed for the rotations.
    """
    if drr_states.empty or market_returns.empty:
        return {"status": "insufficient_data"}
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be at least 1")

    common_idx = drr_states.index.intersection(market_returns.index).sort_values()
    if len(common_idx) < 30:
        return {"status": "insufficient_data"}

    states_df = drr_states.loc[common_idx]
    fwd_vol = forward_realized_volatility(market_returns, horizon).loc[common_idx]

    x_orig = states_df["mean_depth"] if "mean_depth" in states_df.columns else states_df.iloc[:, 0]
    valid = x_orig.notna() & fwd_vol.notna()

    if valid.sum() < 10:
        return {"status": "insufficient_valid_samples"}

    n = int(valid.sum())
    min_shift = overlap_lag(common_idx[valid.to_numpy()], market_returns.index, horizon) + 1
    if n - 2 * min_shift < 1:
        return {"status": "insufficient_valid_samples"}

    test = circular_shift_rank_ic_test(
        x_orig[valid].to_numpy(),
        fwd_vol[valid].to_numpy(),
        min_shift=min_shift,
        n_rotations=n_shuffles,
        rng=np.random.default_rng(seed),
    )
    if test is None:
        return {"status": "constant_input"}
    orig_ic, p_value_empirical, shuffled_array = test

    return {
        "original_spearman_ic": orig_ic,
        "shuffled_ic_mean": float(np.mean(shuffled_array)),
        "shuffled_ic_std": float(np.std(shuffled_array)),
        "empirical_p_value": float(p_value_empirical),
        "minimum_attainable_p_value": 1.0 / (n_shuffles + 1.0),
        "is_statistically_distinct": bool(p_value_empirical < 0.05),
        "null_model": "circular_shift",
        "minimum_shift": int(min_shift),
        "n_observations": int(n),
    }
