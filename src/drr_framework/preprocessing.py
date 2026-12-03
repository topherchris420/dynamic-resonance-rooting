"""Causal time-series transformations for DRR inputs."""

from __future__ import annotations

import numpy as np


def fractional_difference(data: np.ndarray, *, order: float, width: int) -> np.ndarray:
    """Apply the first `width` terms of (1 - B)**order independently to each column.

    Accept a time series or a time-by-channel matrix. Output row zero aligns
    with input row width - 1. Truncation leaves nonzero gain at frequency zero.
    """
    values = np.asarray(data, dtype=float)
    if values.ndim not in (1, 2) or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("data must be a nonempty finite time series or time-by-channel matrix.")
    if not 0 < order < 1:
        raise ValueError("fractional order must be between 0 and 1, exclusive.")
    if (
        isinstance(width, bool)
        or not isinstance(width, (int, np.integer))
        or not 2 <= width <= len(values)
    ):
        raise ValueError("fractional width must be an integer from 2 through the input length.")
    weights = np.empty(width)
    weights[0] = 1.0
    for k in range(1, width):
        weights[k] = weights[k - 1] * ((k - 1 - order) / k)
    return np.apply_along_axis(np.convolve, 0, values, weights, "valid")
