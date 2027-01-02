"""Circular-table surrogate scoring: contract, accuracy and identity with the frozen path."""

import math
from fractions import Fraction

import numpy as np
import pytest

from drr_framework import modules
from drr_framework.circular_surrogates import (
    CircularShiftScores,
    ambiguous_surrogates,
    circular_cross_correlation,
    circular_shift_scores,
    fast_path_supported,
    next_fast_length,
)
from drr_framework.rooting import RootingAnalyzer
from drr_framework.whitening import whiten_targets

FROZEN = modules.RootingAnalyzer


def ar_panel(n, n_variables, phi, seed, lead=None):
    """AR(1) columns; with ``lead=(source, target, lag, weight)`` the source drives the target."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, n_variables))
    data = np.zeros((n, n_variables))
    for t in range(1, n):
        data[t] = phi * data[t - 1] + noise[t]
        if lead is not None and t >= lead[2]:
            data[t, lead[1]] += lead[3] * data[t - lead[2], lead[0]]
    return data


def draw_offsets(n, n_variables, max_lag, n_surrogates, seed):
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            FROZEN._circular_shift_offsets(n, n_variables, max_lag + 1, rng)
            for _ in range(n_surrogates)
        ]
    )


def frozen_scores(data, offsets, max_lag):
    """The frozen statistic on surrogates built the way the frozen path builds them."""
    stack = []
    for row in offsets:
        surrogate = data.copy()
        for index, shift in enumerate(row):
            surrogate[:, index] = np.roll(surrogate[:, index], int(shift))
        stack.append(surrogate)
    return FROZEN._stacked_lagged_correlation_scores(np.stack(stack), max_lag)


def frozen_whitened_scores(blocks, offsets, max_lag):
    n_variables, n_rows, _ = blocks.shape
    targets = np.arange(n_variables)
    stack = []
    for row in offsets:
        surrogate = np.empty_like(blocks)
        for index, shift in enumerate(row):
            surrogate[:, :, index] = np.roll(blocks[:, :, index], int(shift), axis=1)
        stack.append(surrogate)
    stack = np.stack(stack)
    size = stack.shape[0]
    full = FROZEN._stacked_lagged_correlation_scores(
        stack.reshape(size * n_variables, n_rows, n_variables), max_lag
    ).reshape(size, n_variables, n_variables, n_variables)
    return full[:, targets, :, targets].transpose(1, 2, 0)


# ---------------------------------------------------------------------------
# The transform: circular cross-correlation of any length


def direct_circular(sources, targets):
    n = sources.shape[0]
    table = np.empty((sources.shape[1], targets.shape[1], n))
    for a in range(sources.shape[1]):
        for b in range(targets.shape[1]):
            for k in range(n):
                table[a, b, k] = math.fsum(
                    float(sources[u, a]) * float(targets[(u + k) % n, b]) for u in range(n)
                )
    return table


@pytest.mark.parametrize("n", [1, 2, 3, 7, 13, 16, 30, 97, 100, 127])
def test_cross_correlation_matches_the_definition_at_every_length(n):
    rng = np.random.default_rng(n)
    sources = rng.standard_normal((n, 3)) * np.array([1.0, 1e-6, 1e6])
    targets = rng.standard_normal((n, 2))
    table = circular_cross_correlation(sources, targets)
    expected = direct_circular(sources, targets)
    scale = (
        np.sqrt(np.sum(sources**2, axis=0))[:, None, None]
        * np.sqrt(np.sum(targets**2, axis=0))[None, :, None]
    )
    assert table.shape == (3, 2, n)
    assert np.max(np.abs(table - expected) / scale) < 64 * np.finfo(float).eps * max(
        1.0, math.log2(n)
    )


def test_next_fast_length_matches_scipy_for_real_transforms():
    scipy_fft = pytest.importorskip("scipy.fft")
    for target in list(range(1, 3000)) + [8197, 65521, 131071, 1_000_003]:
        assert next_fast_length(target) == scipy_fft.next_fast_len(target, real=True)


@pytest.mark.parametrize("n", [509, 512, 1009, 1000])
def test_padded_and_length_n_routes_agree_with_a_plain_length_n_transform(n):
    # 509 and 1009 are prime (padded and folded); 512 and 1000 are 5-smooth (length n).
    rng = np.random.default_rng(n)
    data = rng.standard_normal((n, 4)) * np.array([1.0, 1e-3, 1e3, 1.0])
    spectrum = np.conj(np.fft.rfft(data, axis=0))[:, :, None] * np.fft.rfft(data, axis=0)[:, None]
    plain = np.moveaxis(np.fft.irfft(spectrum, n=n, axis=0), 0, -1)
    norms = np.sqrt(np.sum(data**2, axis=0))
    error = np.abs(circular_cross_correlation(data, data) - plain)
    assert np.max(error / (norms[:, None, None] * norms[None, :, None])) < 1e-14


def test_positive_lag_pairs_a_source_with_a_later_target():
    n, lead = 101, 7
    source = np.random.default_rng(1).standard_normal(n)
    target = np.roll(source, lead)  # target[t] = source[t - lead]
    table = circular_cross_correlation(source[:, None], target[:, None])[0, 0]
    assert int(np.argmax(table)) == lead
    scipy_signal = pytest.importorskip("scipy.signal")
    full = scipy_signal.correlate(source, target, mode="full")
    # SciPy's convention runs the other way: its peak for this pair is at -lead.
    assert int(np.argmax(full)) - (n - 1) == -lead


def test_constant_and_impulse_inputs_have_closed_forms():
    n = 37
    constant = np.full((n, 1), 2.5)
    np.testing.assert_allclose(circular_cross_correlation(constant, constant)[0, 0], n * 6.25)
    impulses = np.zeros((n, 2))
    impulses[3, 0] = 2.0
    impulses[10, 1] = -1.5
    table = circular_cross_correlation(impulses, impulses)
    expected = np.zeros(n)
    expected[7] = -3.0
    np.testing.assert_allclose(table[0, 1], expected, atol=1e-14)
    np.testing.assert_allclose(table[1, 0][(3 - 10) % n], -3.0, atol=1e-14)


def test_cross_correlation_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="two-dimensional"):
        circular_cross_correlation(np.ones(5), np.ones((5, 1)))
    with pytest.raises(ValueError, match="same number of rows"):
        circular_cross_correlation(np.ones((5, 1)), np.ones((6, 1)))


# ---------------------------------------------------------------------------
# Surrogate scores against the frozen arithmetic


def impulse_panel(n):
    """Noise in columns 0 and 2 and a single impulse in column 1.

    Column 0 is the anchor that every circular-shift surrogate leaves in
    place, so the impulse goes in a column that the surrogates move.
    """
    data = np.random.default_rng(11).standard_normal((n, 3))
    data[:, 1] = 0.0
    data[5, 1] = 1.0
    return data


def _suite():
    t = np.arange(1000.0)
    cases = {
        "prime length": ar_panel(1009, 3, 0.9, 1),
        "small prime": ar_panel(53, 2, 0.5, 2),
        "power of two": ar_panel(1024, 4, 0.95, 3),
        "six channels": np.random.default_rng(4).standard_normal((600, 6)),
        "offset 1e8": ar_panel(997, 3, 0.5, 5) + 1e8,
        "scale 1e-9": ar_panel(331, 3, 0.5, 6) * 1e-9,
        "scale 1e50": ar_panel(331, 3, 0.5, 7) * 1e50,
        "mixed scales": ar_panel(500, 3, 0.7, 8) * np.array([1e-8, 1.0, 1e8]),
        "random walks": np.cumsum(np.random.default_rng(9).standard_normal((800, 3)), axis=0),
        "periodic": np.column_stack(
            [np.sin(2 * np.pi * t / 10), np.cos(2 * np.pi * t / 25), np.sin(t / 7.0)]
        ),
        "small integers": np.random.default_rng(10).integers(-3, 4, size=(512, 3)).astype(float),
    }
    cases["impulse column"] = impulse_panel(997)
    steps = np.random.default_rng(12).standard_normal((700, 3))
    steps[:, 2] = (np.arange(700) >= 650).astype(float)
    cases["late step"] = steps
    return cases


SUITE = _suite()


@pytest.mark.parametrize("name", sorted(SUITE))
def test_table_scores_match_the_frozen_arithmetic_within_a_wide_margin(name):
    data = SUITE[name]
    n, n_variables = data.shape
    max_lag = 4
    assert fast_path_supported(data[None])
    offsets = draw_offsets(n, n_variables, max_lag, 120, seed=n)
    fast = circular_shift_scores(data[None], offsets, max_lag)
    reference = frozen_scores(data, offsets, max_lag)
    clean = ~fast.degenerate
    assert clean.sum() >= 60, "most surrogates should be settled without a recheck"
    error = np.max(np.abs(fast.scores - reference), axis=(1, 2))
    # The tolerance is the certificate margin: measured errors sit far inside it.
    assert np.all(error[clean] <= fast.tolerance[clean] / 1e3)
    assert np.all(fast.tolerance[clean] < 1e-4)


def test_spike_segments_are_flagged_for_an_exact_recheck():
    n, max_lag = 211, 4
    data = impulse_panel(n)
    drawn = draw_offsets(n, 3, max_lag, 200, seed=3)
    # Offsets 202..209 move the impulse (row 5) into the last or first four
    # rows, where some lag excludes it from a segment.
    placed = np.array([[0, shift, 100] for shift in range(202, 210)])
    offsets = np.vstack([drawn, placed])
    fast = circular_shift_scores(data[None], offsets, max_lag)
    # Excluding the impulse leaves a constant segment; those surrogates must
    # not be settled by the table.
    rows = (5 + offsets[:, 1]) % n
    spike_excluded = (rows >= n - max_lag) | (rows < max_lag)
    assert spike_excluded.sum() >= 8
    assert np.all(fast.degenerate[spike_excluded])
    reference = frozen_scores(data, offsets, max_lag)
    clean = ~fast.degenerate
    error = np.max(np.abs(fast.scores - reference), axis=(1, 2))
    assert np.all(error[clean] <= fast.tolerance[clean] / 1e3)


@pytest.mark.parametrize("seed", range(3))
def test_whitened_blocks_match_the_frozen_whitened_arithmetic(seed):
    data = ar_panel(800 + seed, 4, 0.95, seed, lead=(0, 1, 2, 0.3))
    blocks = whiten_targets(data).blocks
    n_rows = blocks.shape[1]
    offsets = draw_offsets(n_rows, 4, 3, 80, seed=seed)
    fast = circular_shift_scores(blocks, offsets, 3)
    reference = frozen_whitened_scores(blocks, offsets, 3)
    clean = ~fast.degenerate
    assert clean.all()
    error = np.max(np.abs(fast.scores - reference), axis=(1, 2))
    assert np.all(error <= fast.tolerance / 1e3)


def exact_squared_correlation(x, y):
    """Squared Pearson correlation computed in exact rational arithmetic."""
    xs = [Fraction(float(v)) for v in x]
    ys = [Fraction(float(v)) for v in y]
    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(xs, ys))
    var_x = sum((a - mean_x) ** 2 for a in xs)
    var_y = sum((b - mean_y) ** 2 for b in ys)
    return cov * cov / (var_x * var_y)


def test_table_scores_agree_with_an_exact_rational_reference():
    data = ar_panel(61, 3, 0.6, 21, lead=(2, 0, 1, 0.5)) * np.array([3.0, 1e-3, 1e4]) + 17.0
    max_lag = 3
    offsets = draw_offsets(61, 3, max_lag, 12, seed=5)
    fast = circular_shift_scores(data[None], offsets, max_lag)
    for s, row in enumerate(offsets):
        rolled = np.column_stack([np.roll(data[:, i], int(a)) for i, a in enumerate(row)])
        for i in range(3):
            for j in range(3):
                if i == j:
                    assert fast.scores[s, i, j] == 0.0
                    continue
                best = max(
                    exact_squared_correlation(rolled[:-lag, i], rolled[lag:, j])
                    for lag in range(1, max_lag + 1)
                )
                assert fast.scores[s, i, j] == pytest.approx(
                    math.sqrt(float(best)), rel=0, abs=1e-13
                )


# ---------------------------------------------------------------------------
# Certification: which surrogates go back to the frozen arithmetic


def test_comparisons_inside_the_tolerance_are_rechecked():
    observed = np.array([[0.0, 0.5], [0.2, 0.0]])
    scores = np.array(
        [
            [[0.0, 0.3], [0.1, 0.0]],  # far from every observed score
            [[0.0, 0.5 + 1e-12], [0.1, 0.0]],  # edge comparison within tolerance
            [[0.0, 0.1], [0.2 - 1e-12, 0.0]],  # family max within tolerance of 0.2
            [[0.0, 0.3], [0.1, 0.0]],  # degenerate segment
        ]
    )
    fast = CircularShiftScores(
        scores=scores,
        tolerance=np.full(4, 1e-9),
        degenerate=np.array([False, False, False, True]),
    )
    assert ambiguous_surrogates(fast, observed).tolist() == [False, True, True, True]


def test_unsupported_data_keeps_the_frozen_arithmetic():
    data = ar_panel(200, 3, 0.5, 1)
    assert fast_path_supported(data[None])
    constant = data.copy()
    constant[:, 1] = 0.1
    assert not fast_path_supported(constant[None])
    assert not fast_path_supported((data * 1e-17)[None])
    assert not fast_path_supported((data * 1e120)[None])
    assert not fast_path_supported((data + 1e12)[None])


# ---------------------------------------------------------------------------
# End to end: identical p-values, edges and random-number use


CONFIGURATIONS = [
    ("lagged_correlation", 300, 3, 2, 49),
    ("lagged_correlation", 1009, 4, 4, 99),
    ("lagged_correlation", 157, 2, 6, 99),
    ("lagged_correlation", 64, 5, 3, 199),
    ("whitened_correlation", 400, 3, 2, 49),
    ("whitened_correlation", 1013, 4, 4, 99),
]


@pytest.mark.parametrize("sampler", ["uniform", "legacy_separated"])
@pytest.mark.parametrize("method, n, n_variables, max_lag, n_surrogates", CONFIGURATIONS)
def test_fast_and_frozen_paths_give_identical_results(
    sampler, method, n, n_variables, max_lag, n_surrogates
):
    data = ar_panel(n, n_variables, 0.9, n, lead=(0, 1, min(2, max_lag), 0.3))
    kwargs = dict(max_lag=max_lag, n_surrogates=n_surrogates, random_state=11, method=method)
    fast = RootingAnalyzer(circular_sampler=sampler)
    result = fast.analyze(data, **kwargs)
    reference = RootingAnalyzer(fast_circular_surrogates=False, circular_sampler=sampler).analyze(
        data, **kwargs
    )
    assert fast.surrogate_report["engine"] == "circular_fft"
    for key in ("score_matrix", "effective_lag", "p_values", "adjusted_p_values"):
        np.testing.assert_array_equal(result[key], reference[key])
    assert result["candidate_edges"] == reference["candidate_edges"]
    assert result["significant_edges"] == reference["significant_edges"]
    if method == "lagged_correlation" and sampler == "legacy_separated":
        frozen = FROZEN().analyze(data, max_lag=max_lag, n_surrogates=n_surrogates, random_state=11)
        np.testing.assert_array_equal(result["p_values"], frozen["p_values"])
        np.testing.assert_array_equal(result["adjusted_p_values"], frozen["adjusted_p_values"])


@pytest.mark.parametrize("name", ["periodic ties", "impulse column", "late step", "offset 1e8"])
@pytest.mark.parametrize("sampler", ["uniform", "legacy_separated"])
def test_hard_inputs_keep_identical_p_values(name, sampler):
    if name == "periodic ties":
        base = np.random.default_rng(3).standard_normal((10, 3))
        data = np.tile(base, (60, 1))  # rolls by multiples of 10 reproduce the data exactly
    elif name == "impulse column":
        data = impulse_panel(101)  # short, so many surrogates exclude the impulse
    else:
        data = SUITE[name]
    fast = RootingAnalyzer(circular_sampler=sampler)
    result = fast.analyze(data, max_lag=3, n_surrogates=299, random_state=2)
    direct = FROZEN() if sampler == "legacy_separated" else RootingAnalyzer(False)
    reference = direct.analyze(data, max_lag=3, n_surrogates=299, random_state=2)
    np.testing.assert_array_equal(result["p_values"], reference["p_values"])
    np.testing.assert_array_equal(result["adjusted_p_values"], reference["adjusted_p_values"])
    assert result["significant_edges"] == reference["significant_edges"]
    if name in ("periodic ties", "impulse column"):
        assert fast.surrogate_report["exact_rechecks"] > 0


def test_random_numbers_are_drawn_exactly_as_the_frozen_path_draws_them():
    data = ar_panel(500, 3, 0.8, 4)
    rng_fast = np.random.default_rng(99)
    rng_frozen = np.random.default_rng(99)
    RootingAnalyzer(circular_sampler="legacy_separated").analyze(
        data, max_lag=3, n_surrogates=57, random_state=rng_fast
    )
    FROZEN().analyze(data, max_lag=3, n_surrogates=57, random_state=rng_frozen)
    assert rng_fast.bit_generator.state == rng_frozen.bit_generator.state


def test_impossible_circular_shift_keeps_the_frozen_error():
    data = ar_panel(9, 3, 0.5, 1)
    for analyzer in (RootingAnalyzer(circular_sampler="legacy_separated"), FROZEN()):
        with pytest.raises(ValueError, match="Circular-shift surrogate assignment is impossible"):
            analyzer.analyze(data, max_lag=3, n_surrogates=5, random_state=0)


@pytest.mark.parametrize(
    "kwargs, engine",
    [
        (dict(surrogate_method="phase_randomization"), "frozen"),
        (dict(surrogate_method="permutation"), "frozen"),
        (dict(n_surrogates=0), "frozen"),
        (dict(), "circular_fft"),
    ],
)
def test_engine_report_names_the_arithmetic_used(kwargs, engine):
    data = ar_panel(300, 3, 0.5, 6)
    options = dict(max_lag=2, n_surrogates=19, random_state=1)
    options.update(kwargs)
    analyzer = RootingAnalyzer()
    analyzer.analyze(data, **options)
    assert analyzer.surrogate_report["engine"] == engine
    tiny = RootingAnalyzer()
    tiny.analyze(data * 1e-17, max_lag=2, n_surrogates=19, random_state=1)
    assert tiny.surrogate_report["engine"] == "frozen"


def test_the_frozen_scorer_does_not_depend_on_batch_composition():
    # Rechecking only the ambiguous surrogates relies on this property.
    rng = np.random.default_rng(0)
    for n, n_variables, max_lag in ((50, 2, 1), (777, 4, 4), (2048, 5, 3)):
        stack = rng.standard_normal((9, n, n_variables)) * 10.0 ** rng.uniform(-4, 4, n_variables)
        full = FROZEN._stacked_lagged_correlation_scores(stack, max_lag)
        for chosen in ([0], [8], [1, 4, 7]):
            part = FROZEN._stacked_lagged_correlation_scores(stack[chosen].copy(), max_lag)
            np.testing.assert_array_equal(part, full[chosen])


# ---------------------------------------------------------------------------
# Contracts and counterexamples of the statistic itself


def test_lead_is_reported_from_source_to_target_with_a_positive_lag():
    data = ar_panel(1200, 2, 0.2, 31, lead=(0, 1, 3, 0.8))
    result = RootingAnalyzer().analyze(data, max_lag=5, n_surrogates=99, random_state=3)
    assert result["effective_lag"][0, 1] == 3
    assert result["score_matrix"][0, 1] > 3 * result["score_matrix"][1, 0]
    assert result["adjusted_p_values"][0, 1] == pytest.approx(0.01)


def test_time_reversal_swaps_source_and_target():
    data = ar_panel(400, 3, 0.7, 8, lead=(0, 2, 2, 0.5))
    forward, forward_lags = FROZEN()._lagged_correlation_scores(data, 4)
    backward, backward_lags = FROZEN()._lagged_correlation_scores(data[::-1].copy(), 4)
    np.testing.assert_allclose(backward, forward.T, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(backward_lags, forward_lags.T)


def test_scores_ignore_affine_changes_including_sign_flips():
    data = ar_panel(300, 3, 0.6, 9)
    changed = data * np.array([-4.0, 1e3, 0.25]) + np.array([5.0, -2e4, 1e3])
    scores, lags = FROZEN()._lagged_correlation_scores(data, 3)
    changed_scores, changed_lags = FROZEN()._lagged_correlation_scores(changed, 3)
    np.testing.assert_allclose(changed_scores, scores, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(changed_lags, lags)


def test_counterexample_scale_invariance_fails_below_machine_epsilon():
    # The frozen constant-column rule is absolute (std <= 2.2e-16), so a
    # rescaling that keeps every correlation in exact arithmetic erases them.
    data = ar_panel(300, 2, 0.5, 10, lead=(0, 1, 1, 0.9))
    unit, _ = FROZEN()._lagged_correlation_scores(data, 2)
    small, _ = FROZEN()._lagged_correlation_scores(data * 1e-17, 2)
    assert unit[0, 1] > 0.5
    assert small[0, 1] == 0.0


def test_counterexample_rounding_can_push_a_score_above_one():
    # Cauchy-Schwarz bounds |r| by 1 in exact arithmetic, not in floating point.
    largest = 0.0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        series = rng.standard_normal(257) * 10.0 ** rng.uniform(-3, 3) + rng.uniform(-1e3, 1e3)
        scores, _ = FROZEN()._lagged_correlation_scores(
            np.column_stack([series[1:], series[:-1]]), 1
        )
        largest = max(largest, scores[0, 1])
    assert 1.0 < largest < 1.0 + 1e-12
