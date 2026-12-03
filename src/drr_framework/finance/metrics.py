"""
Performance Metrics & Statistical Validation Module for DRR Quant Lab.

Calculates risk/return metrics (CAGR, Volatility, Sharpe, Sortino, Max Drawdown, Calmar, VaR, CVaR, Turnover)
and performs statistical validation testing the predictive relationship between DRR resonance metrics
and forward market behavior (realized vol, drawdowns, correlations).
"""

import logging
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .accounting import max_drawdown_from_returns
from .labels import forward_max_drawdown, forward_realized_volatility, overlap_lag
from .validation.statistics import calculate_hac_standard_errors, circular_shift_rank_ic_test

logger = logging.getLogger(__name__)


def calculate_performance_metrics(
    returns: pd.Series,
    gross_returns: Optional[pd.Series] = None,
    annual_rf: float = 0.04,
    trading_days: int = 252,
    turnover: Optional[pd.Series] = None,
    regimes: Optional[pd.Series] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive quantitative financial performance metrics for a return series.

    Returns:
        Dict containing CAGR, Volatility, Sharpe, Sortino, Max Drawdown, Calmar, VaR 95%, CVaR 95%,
        Turnover, Transaction Costs, Regime Switches, Average Holding Period.
    """
    if returns.empty:
        raise ValueError("Return series is empty.")

    r = returns.dropna()
    n_days = len(r)

    if n_days == 0:
        raise ValueError("No valid returns to compute metrics.")

    daily_rf = (1.0 + annual_rf) ** (1.0 / trading_days) - 1.0

    # Cumulative Return & CAGR
    cum_return = float((1.0 + r).prod())
    years = n_days / trading_days
    cagr = float(cum_return ** (1.0 / years) - 1.0) if years > 0 and cum_return > 0 else 0.0

    # Annualized Volatility
    ann_vol = float(r.std() * np.sqrt(trading_days))

    # Sharpe Ratio
    excess_mean_daily = float((r - daily_rf).mean())
    daily_std = float(r.std())
    sharpe = (
        float((excess_mean_daily / daily_std) * np.sqrt(trading_days)) if daily_std > 1e-8 else 0.0
    )

    # Sortino Ratio
    downside_returns = r[r < daily_rf] - daily_rf
    downside_std = (
        float(np.sqrt(np.mean(downside_returns**2))) if len(downside_returns) > 0 else 0.0
    )
    sortino = (
        float((excess_mean_daily / downside_std) * np.sqrt(trading_days))
        if downside_std > 1e-8
        else 0.0
    )

    # Max Drawdown & Calmar Ratio. The path starts at the initial capital of
    # 1.0, so a loss on the first day is a drawdown from that capital.
    max_drawdown = max_drawdown_from_returns(r.to_numpy())  # Negative number e.g. -0.20
    calmar = float(cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-8 else 0.0

    # VaR 95% and CVaR 95% (Historical)
    var_95 = float(-np.percentile(r, 5))
    tail_losses = r[r <= -var_95]
    cvar_95 = float(-tail_losses.mean()) if len(tail_losses) > 0 else var_95

    # Turnover & Transaction Costs
    avg_turnover = float(turnover.mean()) if turnover is not None and not turnover.empty else 0.0
    total_turnover = float(turnover.sum()) if turnover is not None and not turnover.empty else 0.0
    traded = turnover[turnover > 0] if turnover is not None else pd.Series(dtype=float)
    avg_rebalance_turnover = float(traded.mean()) if len(traded) else 0.0

    if gross_returns is not None and not gross_returns.empty:
        total_tc = float((gross_returns - r).sum())
    else:
        total_tc = 0.0

    # Regime switches and holding periods
    if regimes is not None and not regimes.empty:
        switches = int((regimes != regimes.shift(1)).sum() - 1)
        switches = max(0, switches)
        n_periods = len(regimes)
        avg_holding_period = float(n_periods / (switches + 1))
    else:
        switches = 0
        avg_holding_period = float(n_days)

    return {
        "cagr": cagr,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "historical_var_95": var_95,
        "historical_cvar_95": cvar_95,
        "average_turnover": avg_turnover,
        "average_rebalance_turnover": avg_rebalance_turnover,
        "total_turnover": total_turnover,
        "total_transaction_costs": total_tc,
        "regime_switches": switches,
        "average_holding_period_days": avg_holding_period,
    }


def _is_constant_series(s: pd.Series) -> bool:
    """Check if a series is constant or near-constant using scale-independent criteria."""
    if len(s) <= 1:
        return True
    s_min = float(s.min())
    s_max = float(s.max())
    if s_min == s_max or bool(np.isclose(s_min, s_max, rtol=1e-14, atol=0.0)):
        return True
    ptp = s_max - s_min
    s_mean = float(s.mean())
    if abs(s_mean) > 0 and (ptp / abs(s_mean)) < 1e-12:
        return True
    return False


def _hac_slope_test(x: pd.Series, y: pd.Series, lag: int) -> Tuple[float, float]:
    """Newey-West t-statistic and two-sided p-value for the slope of ``y`` on ``x``.

    Both series are standardized first; the slope t-statistic is invariant to
    that, and it keeps ``X'X`` well conditioned for tiny or huge scales.
    """
    xs = (x - x.mean()) / x.std(ddof=0)
    ys = (y - y.mean()) / y.std(ddof=0)
    _, _, t_stat = calculate_hac_standard_errors(xs, ys, max_lag=lag)
    return float(t_stat), float(2.0 * stats.norm.sf(abs(t_stat)))


def _rotation_pvalue(
    x: pd.Series, y: pd.Series, min_shift: int, n_rotations: int, rng: np.random.Generator
) -> float:
    """Rotation p-value for the rank IC, or 1.0 when too short to rotate."""
    if n_rotations < 1 or len(x) - 2 * min_shift < 1:
        return 1.0
    test = circular_shift_rank_ic_test(x.to_numpy(), y.to_numpy(), min_shift, n_rotations, rng)
    return 1.0 if test is None else float(test[1])


def validate_drr_predictive_signal(
    drr_states: pd.DataFrame,
    market_returns: pd.DataFrame,
    horizons: Sequence[int] = (5, 20, 60),
    n_rotations: int = 199,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Perform statistical analysis on the relationship between DRR resonance metrics at time t
    and forward market behavior (forward realized volatility and forward maximum drawdown).

    Forward targets are built on the full return grid of ``market_returns`` and
    only then read at the signal dates: the ``h``-day forward volatility at a
    monthly signal date is the volatility of the next ``h`` *trading days*, not
    of the next ``h`` signal dates. Consecutive forward windows overlap and DRR
    states are persistent, so the i.i.d. Pearson and Spearman p-values are
    reported only for reference. Two dependence-aware tests sit beside them:

    * ``fwd_vol_hac_pvalue``: a Newey-West slope test whose lag covers the
      overlap (``hac_lag``). It still over-rejects when both series are nearly
      integrated (the spurious-regression problem).
    * ``fwd_vol_rotation_pvalue``: the signal is rotated circularly against
      the target, keeping its autocorrelation, with ``n_rotations`` draws.
      Prefer this one for persistent signals.

    Args:
        drr_states: DataFrame containing DRR state variables indexed by timestamp
            (columns: mean_depth, network_density, depth_dispersion, agent_belief)
        market_returns: DataFrame of asset returns on their native (e.g. daily)
            grid, indexed by timestamp
        horizons: List of forward trading horizons (e.g., 5, 20, 60 days)
        n_rotations: Circular rotations drawn for the rotation p-value.
        seed: Seed for the rotations.

    Returns:
        Dict containing Pearson, Spearman rank correlations, and i.i.d., HAC and rotation p-values.
    """
    if drr_states.empty or market_returns.empty:
        return {"status": "insufficient_data"}

    # Align timestamps
    common_idx = drr_states.index.intersection(market_returns.index).sort_values()
    if len(common_idx) < 30:
        return {"status": "insufficient_aligned_data"}

    states_df = drr_states.loc[common_idx]
    grid = market_returns.index
    market_path = market_returns.mean(axis=1)

    results = {}
    rng = np.random.default_rng(seed)

    for horizon in horizons:
        # Built on the daily grid, then sampled at the signal dates.
        fwd_vol = forward_realized_volatility(market_returns, horizon).loc[common_idx]
        fwd_dd = forward_max_drawdown(market_path, horizon).loc[common_idx]
        hac_lag = overlap_lag(common_idx, grid, horizon)

        horizon_results = {}

        for col in ["mean_depth", "network_density", "depth_dispersion"]:
            if col not in states_df.columns:
                continue

            x = states_df[col]
            valid_mask_vol = x.notna() & fwd_vol.notna()
            valid_mask_dd = x.notna() & fwd_dd.notna()

            # Volatility relationships
            if (
                valid_mask_vol.sum() > 10
                and not _is_constant_series(x[valid_mask_vol])
                and not _is_constant_series(fwd_vol[valid_mask_vol])
            ):
                p_corr, p_pval = stats.pearsonr(x[valid_mask_vol], fwd_vol[valid_mask_vol])
                s_corr, s_pval = stats.spearmanr(x[valid_mask_vol], fwd_vol[valid_mask_vol])
                hac_t, hac_p = _hac_slope_test(x[valid_mask_vol], fwd_vol[valid_mask_vol], hac_lag)
                rotation_p = _rotation_pvalue(
                    x[valid_mask_vol], fwd_vol[valid_mask_vol], hac_lag + 1, n_rotations, rng
                )
            else:
                p_corr, p_pval, s_corr, s_pval = 0.0, 1.0, 0.0, 1.0
                hac_t, hac_p, rotation_p = 0.0, 1.0, 1.0

            # Drawdown relationships
            if (
                valid_mask_dd.sum() > 10
                and not _is_constant_series(x[valid_mask_dd])
                and not _is_constant_series(fwd_dd[valid_mask_dd])
            ):
                dd_p_corr, dd_p_pval = stats.pearsonr(x[valid_mask_dd], fwd_dd[valid_mask_dd])
                _, dd_hac_p = _hac_slope_test(x[valid_mask_dd], fwd_dd[valid_mask_dd], hac_lag)
            else:
                dd_p_corr, dd_p_pval, dd_hac_p = 0.0, 1.0, 1.0

            horizon_results[col] = {
                "fwd_vol_pearson_corr": float(p_corr),
                "fwd_vol_pearson_pvalue": float(p_pval),
                "fwd_vol_spearman_corr": float(s_corr),
                "fwd_vol_spearman_pvalue": float(s_pval),
                "fwd_vol_hac_tstat": hac_t,
                "fwd_vol_hac_pvalue": hac_p,
                "fwd_vol_rotation_pvalue": rotation_p,
                "fwd_drawdown_pearson_corr": float(dd_p_corr),
                "fwd_drawdown_pvalue": float(dd_p_pval),
                "fwd_drawdown_hac_pvalue": dd_hac_p,
                "hac_lag": hac_lag,
                "n_observations": int(valid_mask_vol.sum()),
            }

        results[f"horizon_{horizon}d"] = horizon_results

    return results
