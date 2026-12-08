"""Burg autoregressive whitening: the filters the whitened rooting test applies."""

from __future__ import annotations

import json

import numpy as np
import pytest

from drr_framework.whitening import (
    WhitenedTargets,
    burg_ar,
    default_whitening_order,
    select_whitening_filter,
    whiten_targets,
)


def _ar1(n: int, coefficient: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(n + 200)
    series = np.zeros_like(noise)
    for t in range(1, len(noise)):
        series[t] = coefficient * series[t - 1] + noise[t]
    return series[200:]


def test_default_order_cap_follows_r_and_bounds_short_records():
    assert default_whitening_order(512) == 27
    assert default_whitening_order(300) == 24
    assert default_whitening_order(32) == 7
    assert default_whitening_order(5) == 1


def test_burg_recovers_a_long_ar2():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(20_200)
    series = np.zeros_like(noise)
    for t in range(2, len(noise)):
        series[t] = 1.5 * series[t - 1] - 0.75 * series[t - 2] + noise[t]
    series = series[200:]

    a = select_whitening_filter(series, default_whitening_order(len(series)))

    order = len(a) - 1
    assert order >= 2
    np.testing.assert_allclose(a[:3], [1.0, -1.5, 0.75], atol=0.03)
    # Burg and least squares estimate the same filter; on a long record they agree closely.
    lagged = np.column_stack(
        [series[order - lag : len(series) - lag] for lag in range(1, order + 1)]
    )
    current = series[order:]
    fitted = np.linalg.lstsq(lagged - lagged.mean(axis=0), current - current.mean(), rcond=None)[0]
    np.testing.assert_allclose(a, np.concatenate(([1.0], -fitted)), atol=2e-3)


def test_burg_starts_at_the_sample_variance_and_keeps_every_filter_stable():
    series = _ar1(200, 0.97, np.random.default_rng(4))

    filters, variances = burg_ar(series, 10)

    assert [len(a) for a in filters] == list(range(1, 12))
    assert all(a[0] == 1.0 for a in filters)
    assert variances[0] == pytest.approx(np.var(series))
    assert np.all(np.diff(variances) <= 0.0)
    for a in filters[1:]:
        assert np.max(np.abs(np.roots(a))) < 1.0


def test_aic_prefers_a_low_order_on_white_noise():
    white = np.random.default_rng(1).standard_normal(4096)

    assert len(select_whitening_filter(white, 36)) - 1 <= 2


def test_constant_and_noiseless_series_stay_finite():
    assert list(select_whitening_filter(np.full(64, 3.0), 10)) == [1.0]

    sine = np.sin(0.3 * np.arange(256))
    a = select_whitening_filter(sine, 20)

    assert np.all(np.isfinite(a))
    assert len(a) - 1 >= 2
    residual = np.convolve(sine - sine.mean(), a)[len(a) - 1 : len(sine)]
    assert np.var(residual) < 1e-3 * np.var(sine)


def test_blocks_align_with_a_direct_linear_filter():
    rng = np.random.default_rng(5)
    n = 300
    data = np.column_stack(
        [
            _ar1(n, 0.9, rng),
            rng.standard_normal(n),
            np.sin(0.4 * np.arange(n)) + 0.3 * rng.standard_normal(n),
        ]
    ) + np.array([5.0, -2.0, 100.0])

    whitened = whiten_targets(data)

    assert isinstance(whitened, WhitenedTargets)
    first_row = max(whitened.orders)
    assert first_row >= 1
    assert whitened.max_order == 24
    assert whitened.blocks.shape == (3, n - first_row, 3)
    assert whitened.rows_used == n - first_row
    centered = data - data.mean(axis=0)
    for target, coefficients in enumerate(whitened.coefficients):
        assert len(coefficients) == whitened.orders[target] + 1
        assert coefficients[0] == 1.0
        for source in range(3):
            direct = np.convolve(centered[:, source], coefficients)[:n][first_row:]
            np.testing.assert_allclose(
                whitened.blocks[target][:, source], direct, rtol=0.0, atol=1e-12
            )
    assert json.loads(json.dumps(whitened.metadata())) == {
        "filter": "target_autoregressive",
        "estimator": "burg",
        "order_selection": "aic",
        "max_order": 24,
        "orders": list(whitened.orders),
        "coefficients": [list(c) for c in whitened.coefficients],
        "rows_used": n - first_row,
    }


def test_an_explicit_cap_is_honoured_and_order_zero_only_centers():
    data = np.random.default_rng(6).standard_normal((100, 2)).cumsum(axis=0)

    unfiltered = whiten_targets(data, max_order=0)
    capped = whiten_targets(data, max_order=3)

    assert unfiltered.orders == (0, 0) and unfiltered.rows_used == 100
    for target in range(2):
        np.testing.assert_allclose(unfiltered.blocks[target], data - data.mean(axis=0))
    assert capped.max_order == 3 and 1 <= max(capped.orders) <= 3


@pytest.mark.parametrize(
    "data, max_order",
    [
        (np.zeros(50), None),
        (np.zeros((1, 2)), None),
        (np.zeros((50, 2)), -1),
        (np.zeros((50, 2)), 50),
        (np.zeros((50, 2)), 2.5),
        (np.array([[0.0, 1.0], [np.nan, 2.0], [1.0, 3.0]]), None),
    ],
    ids=["one-dimensional", "one-row", "negative-cap", "cap-too-long", "fractional-cap", "nan"],
)
def test_invalid_input_is_rejected(data, max_order):
    with pytest.raises(ValueError):
        whiten_targets(data, max_order=max_order)


def test_a_noiseless_rhythm_gets_a_filter_that_rounding_cannot_change():
    # Past the order where the residual is numerically zero, AIC would fit rounding
    # noise, and two machines or engines would disagree on the filter.
    sine = np.sin(0.3 * np.arange(256))
    nudged = sine + 1e-13 * np.random.default_rng(7).standard_normal(256)

    a = select_whitening_filter(sine, 24)
    b = select_whitening_filter(nudged, 24)

    assert len(a) == len(b)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
