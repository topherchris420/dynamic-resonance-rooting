"""Target-whitened lagged correlation: memory no longer fakes or hides a lead."""

from __future__ import annotations

import numpy as np
import pytest

from drr_framework import DynamicResonanceRooting
from drr_framework.calibration import simulate_ar1, simulate_directed_pair
from drr_framework.rooting import ROOTING_METHODS, RootingAnalyzer
from drr_framework.whitening import whiten_targets

WHITENED = "whitened_correlation"


def _edges(result):
    return [(e["source"], e["target"], e["lag"]) for e in result["significant_edges"]]


@pytest.mark.parametrize("sampler, lagged_hit", [("legacy_separated", False), ("uniform", True)])
def test_replay_and_current_decisions_on_memory_example(sampler, lagged_hit):
    # This sample crossed the threshold when the offset distribution changed.
    data = simulate_directed_pair(512, 0.3, 2, 0.9, np.random.default_rng(2))
    analyzer = RootingAnalyzer(circular_sampler=sampler)
    lagged = analyzer.analyze(data, max_lag=4, n_surrogates=99, random_state=3)
    whitened = analyzer.analyze(data, max_lag=4, n_surrogates=99, random_state=3, method=WHITENED)
    assert (("dim_0", "dim_1", 2) in _edges(lagged)) == lagged_hit
    assert _edges(whitened) == [("dim_0", "dim_1", 2)]


def test_whitened_drops_the_reverse_edge_that_memory_creates():
    # On seed 0 lagged correlation reports dim_1 -> dim_0 although dim_0 drives dim_1.
    data = simulate_directed_pair(512, 0.3, 2, 0.9, np.random.default_rng(0))

    lagged = RootingAnalyzer().analyze(data, max_lag=4, n_surrogates=99, random_state=3)
    whitened = RootingAnalyzer().analyze(
        data, max_lag=4, n_surrogates=99, random_state=3, method=WHITENED
    )

    assert ("dim_1", "dim_0", 1) in _edges(lagged)
    assert not [edge for edge in _edges(whitened) if edge[:2] == ("dim_1", "dim_0")]


def test_whitened_result_keeps_the_contract_and_is_deterministic():
    data = simulate_directed_pair(512, 0.3, 2, 0.5, np.random.default_rng(11))
    analyzer = RootingAnalyzer()

    lagged = analyzer.analyze(data, max_lag=3, n_surrogates=49, random_state=5)
    first = analyzer.analyze(data, max_lag=3, n_surrogates=49, random_state=5, method=WHITENED)
    second = analyzer.analyze(data, max_lag=3, n_surrogates=49, random_state=5, method=WHITENED)

    assert set(first) == set(lagged) | {"whitening"}
    assert first["method"] == WHITENED
    assert first["transfer_entropy"] is first["score_matrix"]
    whitening = first["whitening"]
    assert whitening["filter"] == "target_autoregressive"
    assert whitening["max_order"] == 27
    assert len(whitening["orders"]) == 3
    assert whitening["rows_used"] == 512 - max(whitening["orders"])
    off_diagonal = ~np.eye(3, dtype=bool)
    assert np.all(np.diag(first["score_matrix"]) == 0.0)
    assert np.all(np.diag(first["effective_lag"]) == 0)
    assert set(first["effective_lag"][off_diagonal].tolist()) <= {1, 2, 3}
    raw = first["p_values"][off_diagonal]
    adjusted = first["adjusted_p_values"][off_diagonal]
    assert np.all(adjusted >= raw)
    assert np.all((raw >= 1 / 50) & (raw <= 1.0))
    assert first["minimum_attainable_p_value"] == pytest.approx(1 / 50)
    for key in ("score_matrix", "effective_lag", "p_values", "adjusted_p_values"):
        np.testing.assert_array_equal(first[key], second[key])
    assert first["significant_edges"] == second["significant_edges"]
    assert first["whitening"] == second["whitening"]


@pytest.mark.parametrize(
    "surrogate_method", ["circular_shift", "phase_randomization", "permutation"]
)
def test_every_surrogate_null_runs_on_whitened_blocks(surrogate_method):
    data = simulate_directed_pair(512, 0.6, 2, 0.5, np.random.default_rng(21))

    result = RootingAnalyzer().analyze(
        data,
        max_lag=4,
        n_surrogates=19,
        random_state=8,
        method=WHITENED,
        surrogate_method=surrogate_method,
    )

    assert result["method"] == WHITENED
    assert result["surrogate_method"] == surrogate_method
    off_diagonal = ~np.eye(3, dtype=bool)
    assert np.all(np.isfinite(result["p_values"][off_diagonal]))
    # No surrogate reaches a strong planted edge, so its p-value is the smallest attainable.
    assert result["p_values"][0, 1] == pytest.approx(1 / 20)
    assert ("dim_0", "dim_1", 2) in _edges(result)


def test_whitened_circular_shift_test_holds_its_size_on_long_memory():
    rng = np.random.default_rng(31)
    false_alarms = 0
    for trial in range(40):
        data = simulate_ar1(512, 3, 0.9, rng)
        result = RootingAnalyzer().analyze(
            data, max_lag=4, n_surrogates=19, random_state=trial, method=WHITENED
        )
        assert result["method"] == WHITENED
        false_alarms += bool(result["significant_edges"])
    # Family-wise alpha is 0.05: about 2 of 40; 9 or more has probability below 1e-4.
    assert false_alarms <= 8


def test_short_record_raises_a_clear_error():
    rng = np.random.default_rng(0)
    walks = rng.standard_normal((40, 2)).cumsum(axis=0)
    rhythm = np.sin(0.5 * np.arange(40)) + 0.05 * rng.standard_normal(40)
    data = np.column_stack([walks, rhythm])

    # Only the old design requires 39 retained rows for these shifts.
    RootingAnalyzer().analyze(data, max_lag=12, n_surrogates=9, method=WHITENED)
    RootingAnalyzer().analyze(data, max_lag=12, n_surrogates=9)
    with pytest.raises(ValueError, match="Whitening leaves") as error:
        RootingAnalyzer(circular_sampler="legacy_separated").analyze(
            data, max_lag=12, n_surrogates=9, method=WHITENED
        )
    assert "fewer lags" in str(error.value) and "whitening_max_order" in str(error.value)


def test_explicit_whitening_cap_is_used_and_validated():
    data = simulate_directed_pair(256, 0.3, 2, 0.9, np.random.default_rng(4))

    result = RootingAnalyzer().analyze(data, max_lag=3, method=WHITENED, whitening_max_order=2)

    assert result["whitening"]["max_order"] == 2
    assert max(result["whitening"]["orders"]) <= 2
    with pytest.raises(ValueError, match="whitening_max_order"):
        RootingAnalyzer().analyze(data, max_lag=3, method=WHITENED, whitening_max_order=-1)


def test_unknown_method_is_rejected_instead_of_silently_replaced():
    data = simulate_directed_pair(256, 0.3, 2, 0.5, np.random.default_rng(4))

    assert ROOTING_METHODS == ("lagged_correlation", "transfer_entropy", WHITENED)
    with pytest.raises(ValueError, match="method must be one of"):
        RootingAnalyzer().analyze(data, max_lag=3, method="whitened")


def test_documented_import_runs_the_whitened_statistic():
    from drr_framework import RootingAnalyzer as Documented

    data = simulate_directed_pair(256, 0.3, 2, 0.5, np.random.default_rng(4))
    result = Documented().analyze(data, max_lag=3, method=WHITENED)

    assert result["method"] == WHITENED
    assert "whitening" in result


def test_frozen_analyzer_predates_whitening_as_the_docs_warn():
    from drr_framework import modules

    data = simulate_directed_pair(256, 0.3, 2, 0.5, np.random.default_rng(4))
    result = modules.RootingAnalyzer().analyze(data, max_lag=3, method=WHITENED)

    assert result["method"] == "lagged_correlation"
    assert "whitening" not in result


def test_constant_column_scores_zero():
    data = simulate_directed_pair(256, 0.3, 2, 0.5, np.random.default_rng(6))
    data[:, 2] = 3.0

    result = RootingAnalyzer().analyze(
        data, max_lag=3, n_surrogates=19, random_state=0, method=WHITENED
    )

    assert result["whitening"]["orders"][2] == 0
    assert np.all(result["score_matrix"][:, 2] == 0.0)
    assert np.all(result["score_matrix"][2, :] == 0.0)
    for key in ("score_matrix", "p_values", "adjusted_p_values"):
        assert not np.any(np.isnan(result[key]))


def test_scores_ignore_offset_and_scale():
    # Dyadic values keep data * 7 + 1e9 exact, so any difference is the algorithm's own.
    data = simulate_directed_pair(512, 0.3, 2, 0.9, np.random.default_rng(9))
    data = np.round(data * 1024.0) / 1024.0
    shifted = data * 7.0 + np.array([1e9, -3e8, 5e5])

    plain = RootingAnalyzer().analyze(data, max_lag=4, method=WHITENED)
    priced = RootingAnalyzer().analyze(shifted, max_lag=4, method=WHITENED)

    np.testing.assert_allclose(priced["score_matrix"], plain["score_matrix"], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(priced["effective_lag"], plain["effective_lag"])
    assert priced["whitening"]["orders"] == plain["whitening"]["orders"]


def test_facade_forwards_whitened_method():
    data = simulate_directed_pair(512, 0.3, 2, 0.9, np.random.default_rng(2))

    result = DynamicResonanceRooting(sampling_rate=200).analyze_system(
        data,
        multivariate=True,
        window_size=256,
        state_space=False,
        rooting_max_lag=4,
        rooting_n_surrogates=19,
        rooting_random_state=1,
        rooting_method=WHITENED,
    )

    assert result["rooting_analysis"]["method"] == WHITENED
    assert "whitening" in result["rooting_analysis"]


def _reference_transform(column, method, rng, offset=None):
    if method == "circular_shift":
        return np.roll(column, int(offset))
    if method == "permutation":
        return column[rng]
    spectrum = np.fft.rfft(column)
    return np.fft.irfft(spectrum * rng, n=len(column))


@pytest.mark.parametrize(
    "surrogate_method", ["circular_shift", "phase_randomization", "permutation"]
)
def test_batched_whitened_statistics_match_a_direct_loop(surrogate_method):
    data = simulate_directed_pair(300, 0.2, 1, 0.7, np.random.default_rng(13))
    max_lag, n_surrogates, n_variables = 2, 29, 3
    result = RootingAnalyzer().analyze(
        data,
        max_lag=max_lag,
        n_surrogates=n_surrogates,
        random_state=4,
        method=WHITENED,
        surrogate_method=surrogate_method,
    )
    whitened = whiten_targets(data)
    rows = whitened.rows_used

    def direct_scores(blocks):
        scores = np.zeros((n_variables, n_variables))
        lags = np.zeros((n_variables, n_variables), dtype=int)
        for target in range(n_variables):
            for source in range(n_variables):
                if source == target:
                    continue
                for lag in range(1, max_lag + 1):
                    x = blocks[target][:-lag, source]
                    y = blocks[target][lag:, target]
                    value = abs(np.corrcoef(x, y)[0, 1])
                    if value > scores[source, target]:
                        scores[source, target], lags[source, target] = value, lag
        return scores, lags

    observed, lags = direct_scores(whitened.blocks)
    np.testing.assert_allclose(result["score_matrix"], observed, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result["effective_lag"], lags)

    rng = np.random.default_rng(4)
    exceedances = np.zeros((n_variables, n_variables))
    max_exceedances = np.zeros((n_variables, n_variables))
    off_diagonal = ~np.eye(n_variables, dtype=bool)
    for _ in range(n_surrogates):
        if surrogate_method == "circular_shift":
            offsets = rng.integers(rows, size=n_variables)
            draws = [None] * n_variables
        elif surrogate_method == "permutation":
            offsets = [None] * n_variables
            draws = [rng.permutation(rows) for _ in range(n_variables)]
        else:
            offsets = [None] * n_variables
            rotation = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, (rows // 2 + 1, n_variables)))
            rotation[0] = 1.0
            if rows % 2 == 0:
                rotation[-1] = 1.0
            draws = [rotation[:, i] for i in range(n_variables)]
        surrogate_blocks = np.stack(
            [
                np.column_stack(
                    [
                        _reference_transform(
                            whitened.blocks[target][:, i], surrogate_method, draws[i], offsets[i]
                        )
                        for i in range(n_variables)
                    ]
                )
                for target in range(n_variables)
            ]
        )
        scores, _ = direct_scores(surrogate_blocks)
        exceedances += scores >= observed
        max_exceedances += scores[off_diagonal].max() >= observed
    expected_p = (exceedances + 1) / (n_surrogates + 1)
    expected_adjusted = (max_exceedances + 1) / (n_surrogates + 1)
    np.testing.assert_array_equal(result["p_values"][off_diagonal], expected_p[off_diagonal])
    np.testing.assert_array_equal(
        result["adjusted_p_values"][off_diagonal], expected_adjusted[off_diagonal]
    )
