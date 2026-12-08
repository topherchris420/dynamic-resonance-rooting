"""Autoregressive whitening filters for the whitened rooting statistic.

Lagged correlation between two series with strong rhythm or memory has a wide
null distribution. Smooth series correlate with each other's past by chance,
and a driven series that inherits its driver's memory can appear to lead it.
Whitening removes that problem at its source. For each target series an
autoregressive filter is fitted that turns the target into nearly white
innovations, and the same filter is applied to every candidate source. A
common linear filter ``phi`` preserves a lagged relationship: if
``y = c * x(t - L) + u``, then ``phi y = c * (phi x)(t - L) + phi u``. Because
``phi u`` is nearly white, the null spread shrinks to that of white noise. This
is the generalized-least-squares (Cochrane-Orcutt) transformation applied to
lead-lag detection.

Filters are fitted with Burg's method, which always yields a stable filter,
and the order is chosen by the Akaike information criterion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_TINY = np.finfo(float).tiny

#: Innovation variance below this fraction of a series' own variance counts as
#: zero. At that point the series is deterministic to double precision, and
#: higher orders would only fit rounding error, which differs between machines.
RELATIVE_VARIANCE_FLOOR = 1e-12


def default_whitening_order(n_samples: int) -> int:
    """Largest autoregressive order tried when no cap is given.

    ``floor(10 * log10(n))`` is the default of R's ``ar()``. The bound
    ``(n - 1) // 4`` keeps a short record from spending most of its rows on
    the filter.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    return max(1, min(int(math.floor(10.0 * math.log10(n_samples))), (n_samples - 1) // 4))


def burg_ar(series: np.ndarray, max_order: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """Burg autoregressive fits of orders ``0..max_order`` for one series.

    The series is demeaned first. Returns the prediction-error filters, each
    with ``a[0] == 1`` so that ``e[t] = sum_l a[l] * x[t - l]``, and the
    innovation variance of each order. Every reflection coefficient lies in
    ``[-1, 1]``, so every filter is stable and the variances never increase.
    """
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    forward = x[1:].copy()
    backward = x[:-1].copy()
    a = np.ones(1)
    variance = float(np.dot(x, x) / x.size)
    filters = [a.copy()]
    variances = [variance]
    for _ in range(max_order):
        denominator = float(np.dot(forward, forward) + np.dot(backward, backward))
        k = 0.0 if denominator <= 0.0 else -2.0 * float(np.dot(forward, backward)) / denominator
        k = min(1.0, max(-1.0, k))
        extended = np.append(a, 0.0)
        a = extended + k * extended[::-1]
        variance *= 1.0 - k * k
        forward, backward = (forward + k * backward)[1:], (backward + k * forward)[:-1]
        filters.append(a.copy())
        variances.append(variance)
    return filters, np.asarray(variances)


def select_whitening_filter(series: np.ndarray, max_order: int) -> np.ndarray:
    """Burg filter whose order minimizes AIC, ``n * ln(sigma2_p) + 2p``.

    Variances are floored at :data:`RELATIVE_VARIANCE_FLOOR` times the order-0
    variance, so every order that leaves a numerically zero residual ties and
    the tie goes to the lowest order. A constant series gets order 0.
    """
    filters, variances = burg_ar(series, max_order)
    n_samples = np.asarray(series).size
    floor = max(float(variances[0]) * RELATIVE_VARIANCE_FLOOR, _TINY)
    criteria = n_samples * np.log(np.maximum(variances, floor)) + 2.0 * np.arange(len(variances))
    return filters[int(np.argmin(criteria))]


@dataclass(frozen=True)
class WhitenedTargets:
    """One whitened copy of the data per target series.

    ``blocks[j]`` holds every column filtered by target ``j``'s whitening
    filter, so ``blocks[j][:, j]`` is target ``j``'s innovation sequence.
    Every block starts at row ``max(orders)`` of the original data and has
    ``rows_used`` rows.
    """

    blocks: np.ndarray
    orders: Tuple[int, ...]
    coefficients: Tuple[Tuple[float, ...], ...]
    max_order: int
    rows_used: int

    def metadata(self) -> Dict[str, Any]:
        """JSON-safe description of the filters, for results and reports."""
        return {
            "filter": "target_autoregressive",
            "estimator": "burg",
            "order_selection": "aic",
            "max_order": int(self.max_order),
            "orders": [int(order) for order in self.orders],
            "coefficients": [[float(value) for value in row] for row in self.coefficients],
            "rows_used": int(self.rows_used),
        }


def whiten_targets(data: np.ndarray, max_order: Optional[int] = None) -> WhitenedTargets:
    """Filter every column of ``data`` by each column's whitening filter.

    ``data`` has shape ``(n_samples, n_variables)``. Columns are demeaned, one
    filter per column is chosen by :func:`select_whitening_filter` with orders
    up to ``max_order`` (default :func:`default_whitening_order`), and block
    ``j`` is ``blocks[j][t - P, i] = sum_l a_j[l] * x_i[t - l]`` for
    ``t = P..n-1``, where ``P`` is the largest selected order. Filtering is
    linear: the filter never wraps around the ends of a series.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("data must be a two-dimensional array of shape (n_samples, n_variables)")
    n_samples, n_variables = data.shape
    if n_samples < 2:
        raise ValueError("data needs at least two samples to fit a whitening filter")
    if not np.all(np.isfinite(data)):
        raise ValueError("data contains non-finite values")
    if max_order is None:
        max_order = default_whitening_order(n_samples)
    elif (
        isinstance(max_order, bool)
        or not isinstance(max_order, (int, np.integer))
        or not 0 <= max_order < n_samples
    ):
        raise ValueError("whitening_max_order must be an integer from 0 to n_samples - 1")
    max_order = int(max_order)

    centered = data - data.mean(axis=0)
    filters = [select_whitening_filter(centered[:, j], max_order) for j in range(n_variables)]
    orders = tuple(len(a) - 1 for a in filters)
    first_row = max(orders)
    rows_used = n_samples - first_row
    blocks = np.zeros((n_variables, rows_used, n_variables))
    for target, a in enumerate(filters):
        for lag, coefficient in enumerate(a):
            blocks[target] += coefficient * centered[first_row - lag : n_samples - lag]
    return WhitenedTargets(
        blocks=blocks,
        orders=orders,
        coefficients=tuple(tuple(float(value) for value in a) for a in filters),
        max_order=max_order,
        rows_used=rows_used,
    )
