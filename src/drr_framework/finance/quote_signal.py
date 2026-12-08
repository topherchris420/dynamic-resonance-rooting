"""Causal one-second quote features and one-share taker execution, in cents.

Each book row is [best ask (cents), ask shares, best bid (cents), bid shares].
Features require consecutive one-second snapshots of a continuous trading session.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from drr_framework.rooting import RootingAnalyzer


def _book(value):
    book = np.asarray(value, dtype=float)
    if book.ndim != 2 or book.shape[1] != 4 or not len(book):
        raise ValueError("Expected nonempty [ask, ask size, bid, bid size] rows")
    if not np.isfinite(book).all() or (book <= 0).any() or (book[:, 0] <= book[:, 2]).any():
        raise ValueError("Expected finite positive sizes and prices, with ask above bid")
    return book


def asof_seconds(event_times, event_books, grid):
    """Sample the final displayed state at each second, respecting source order for ties."""
    times = np.asarray(event_times, dtype=float)
    books = np.asarray(event_books)
    grid = np.asarray(grid)
    if (
        times.ndim != 1
        or not len(times)
        or len(times) != len(books)
        or not np.isfinite(times).all()
        or (np.diff(times) < 0).any()
    ):
        raise ValueError("Expected aligned books and nondecreasing finite event times")
    if (
        grid.ndim != 1
        or not len(grid)
        or not np.issubdtype(grid.dtype, np.integer)
        or (np.diff(grid) != 1).any()
        or grid[0] < times[0]
        or grid[-1] > times[-1]
    ):
        raise ValueError("One-second grid must lie within the observed session")
    return _book(books[np.searchsorted(times, grid, side="right") - 1])


def forecast_features(book, endpoints, window=60, max_lag=5):
    """Compute one feature row per decision index, using quotes through that index only."""
    book = _book(book)
    idx = np.asarray(endpoints)
    if (
        idx.ndim != 1
        or not len(idx)
        or not np.issubdtype(idx.dtype, np.integer)
        or window < max_lag + 2
        or max_lag < 1
        or idx.min() < max(window, 5)
        or idx.max() >= len(book)
    ):
        raise ValueError("Decision indices need sufficient trailing history and valid lags")
    ask, ask_size, bid, bid_size = book.T
    mid = (bid + ask) / 2
    imbalance = (bid_size - ask_size) / (bid_size + ask_size)
    changes = np.diff(mid, prepend=mid[0])
    inputs = np.column_stack((imbalance, changes))
    analyzer = RootingAnalyzer()
    strength = [
        analyzer.analyze(inputs[i - window + 1 : i + 1], max_lag=max_lag, n_surrogates=0)[
            "score_matrix"
        ][0, 1]
        for i in idx
    ]
    spread = ask[idx] - bid[idx]
    return pd.DataFrame(
        {
            "imbalance": imbalance[idx],
            "imbalance_spread": imbalance[idx] * spread,
            "spread": spread,
            "move_1s": changes[idx],
            "move_5s": mid[idx] - mid[idx - 5],
            "mean_imbalance_5s": imbalance[idx[:, None] - np.arange(5)].mean(axis=1),
            "rooted_imbalance": imbalance[idx] * strength,
        },
        index=idx,
    )


def take_side(forecast, spread, fee_cents):
    """Choose one share long (+1), short (-1) or flat (0) at decision time."""
    forecast, spread = np.asarray(forecast, float), np.asarray(spread, float)
    if (
        forecast.ndim != 1
        or forecast.shape != spread.shape
        or not np.isfinite(forecast).all()
        or not np.isfinite(spread).all()
        or (spread <= 0).any()
        or not np.isfinite(fee_cents)
        or fee_cents < 0
    ):
        raise ValueError("Expected finite predictions, positive spreads and a nonnegative fee")
    hurdle = spread + 2 * fee_cents
    return np.where(forecast > hurdle, 1, np.where(forecast < -hurdle, -1, 0))


def round_trip(side, entry, exit_quotes, fee_cents):
    """Cross both displayed spreads on nonoverlapping trades. Flat decisions earn zero."""
    entry, exit_quotes = _book(entry), _book(exit_quotes)
    side = np.asarray(side)
    if (
        entry.shape != exit_quotes.shape
        or side.shape != (len(entry),)
        or not np.isin(side, [-1, 0, 1]).all()
        or not np.isfinite(fee_cents)
        or fee_cents < 0
    ):
        raise ValueError("Expected aligned quotes, signed one-share sides and a nonnegative fee")
    ask0, bid0 = entry[:, 0], entry[:, 2]
    ask1, bid1 = exit_quotes[:, 0], exit_quotes[:, 2]
    move = ((ask1 - ask0) + (bid1 - bid0)) / 2
    mid_pnl = side * move
    spread_paid = np.abs(side) * ((ask0 - bid0) + (ask1 - bid1)) / 2
    fees = np.abs(side) * 2 * fee_cents
    return pd.DataFrame(
        {
            "side": side,
            "target_cents": move,
            "mid_cents": mid_pnl,
            "spread_cents": spread_paid,
            "fees_cents": fees,
            "net_cents": mid_pnl - spread_paid - fees,
        }
    )
