"""Forward-looking labels and purged train/test splits.

Two rules keep a forward label honest:

1. **Build it on the native grid, then sample.** A label such as "realized
   volatility over the next 20 trading days" must be computed on the daily
   return series and only then read at the (say, monthly) signal dates.
   Rolling over a subsampled series silently changes both the window and the
   horizon.
2. **Purge the boundary.** A training label that is still being realized when
   the test period starts shares returns with the test labels. Such rows are
   dropped from training.

Every label at row ``t`` covers rows ``t + 1 .. t + horizon`` of its grid and is
``NaN`` where that window is incomplete.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar, Union

import numpy as np
import pandas as pd

Frame = TypeVar("Frame", pd.Series, pd.DataFrame)


def _check_horizon(horizon: int) -> None:
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")


def forward_window_std(values: Frame, horizon: int, ddof: int = 1) -> Frame:
    """Sample standard deviation of rows ``t + 1 .. t + horizon``, at row ``t``."""
    _check_horizon(horizon)
    return values.rolling(window=horizon, min_periods=horizon).std(ddof=ddof).shift(-horizon)


def forward_sum(values: Frame, horizon: int) -> Frame:
    """Sum of rows ``t + 1 .. t + horizon``, at row ``t``."""
    _check_horizon(horizon)
    return values.rolling(window=horizon, min_periods=horizon).sum().shift(-horizon)


def forward_realized_volatility(returns: pd.DataFrame, horizon: int) -> pd.Series:
    """Cross-asset mean of each asset's forward ``horizon``-day return volatility."""
    return forward_window_std(returns, horizon).mean(axis=1, skipna=False)


def forward_max_drawdown(returns: pd.Series, horizon: int) -> pd.Series:
    """Worst peak-to-trough loss over the next ``horizon`` days, at row ``t``.

    Wealth at the decision (after row ``t``'s return) is the starting peak, so
    a loss on the first forward day counts in full. Values are ``<= 0``.
    """
    _check_horizon(horizon)
    values = np.asarray(returns, dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) > horizon:
        wealth = np.cumprod(1.0 + values)
        windows = np.lib.stride_tricks.sliding_window_view(wealth, horizon + 1)
        relative = windows / np.maximum.accumulate(windows, axis=1)
        out[: len(windows)] = relative.min(axis=1) - 1.0
    return pd.Series(out, index=returns.index, name=returns.name)


def overlap_lag(sample_dates: pd.DatetimeIndex, grid: pd.DatetimeIndex, horizon: int) -> int:
    """Number of sample steps over which consecutive forward windows overlap.

    A label spanning ``horizon`` grid rows, sampled every ``k`` rows, shares
    returns with the next ``ceil(horizon / k) - 1`` labels. A Newey-West
    estimator needs at least that many lags; this returns at least 1.
    """
    _check_horizon(horizon)
    positions = grid.get_indexer(sample_dates)
    if (positions < 0).any():
        raise ValueError("Every sample date must lie on the grid")
    spacing = float(np.median(np.diff(positions))) if len(positions) > 1 else float(horizon)
    return max(1, int(np.ceil(horizon / max(spacing, 1.0))) - 1)


@dataclass(frozen=True)
class PurgedSplit:
    """Chronological split whose training labels end before the test period."""

    train: pd.DatetimeIndex
    test: pd.DatetimeIndex
    #: Training rows dropped because their label window reached the test period.
    purged: int
    #: Grid date on which the last kept training label is fully realized.
    last_train_label_end: pd.Timestamp


def purged_chronological_split(
    samples: Union[pd.DatetimeIndex, pd.Index],
    grid: pd.DatetimeIndex,
    horizon: int,
    train_ratio: float,
) -> PurgedSplit:
    """Split ``samples`` in time, purging training rows whose labels overlap the test set.

    Args:
        samples: Sorted dates with a complete forward label.
        grid: The native return grid the labels were computed on.
        horizon: Label length in grid rows.
        train_ratio: Fraction of ``samples`` before the split point.
    """
    _check_horizon(horizon)
    samples = pd.DatetimeIndex(samples)
    if not samples.is_monotonic_increasing or samples.has_duplicates:
        raise ValueError("samples must be strictly increasing")
    positions = grid.get_indexer(samples)
    if (positions < 0).any():
        raise ValueError("Every sample date must lie on the grid")
    if (positions + horizon >= len(grid)).any():
        raise ValueError("A sample's label window runs past the end of the grid")
    n_train = int(len(samples) * train_ratio)
    if not 0 < n_train < len(samples):
        raise ValueError("train_ratio leaves an empty training or test set")

    test = samples[n_train:]
    label_end = grid[positions[:n_train] + horizon]
    keep = np.asarray(label_end < test[0])
    if not keep.any():
        raise ValueError("Purging removed every training row; use a shorter horizon")
    train = samples[:n_train][keep]
    return PurgedSplit(
        train=train,
        test=test,
        purged=int(n_train - keep.sum()),
        last_train_label_end=pd.Timestamp(label_end[keep][-1]),
    )
