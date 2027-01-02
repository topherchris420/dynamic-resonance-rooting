"""Randomization checks independent of the FFT implementation and frozen results."""

from itertools import product

import numpy as np
import pytest

from drr_framework import RootingAnalyzer, modules
from scripts.check_circular_calibration import orbit, squared_correlation


def test_exact_size_on_proof_room_example():
    old, ranks, size = orbit()
    assert old == 8
    assert ranks == [4, 4, 4, 4, 6, 6, 8, 8, 11, 11, 11, 13, 13, 14, 15, 16]
    assert float(size) == pytest.approx(5.650663029e-9, abs=1e-17)


@pytest.mark.parametrize("fast", [False, True])
def test_proof_room_p_values_match_independent_integer_oracle(fast):
    grid = list(product(range(4), repeat=2))
    panels = {
        (i, j): np.array([np.roll([0, 1, 3, 7], i), np.roll([0, 2, 5, 11], j)]).T for i, j in grid
    }
    scores = {}
    for key, data in panels.items():
        a, b = data.T
        scores[key] = (squared_correlation(a, b), squared_correlation(b, a))
    options = dict(n_surrogates=99, random_state=20270102)
    draws = np.random.default_rng(options["random_state"]).integers(4, size=(99, 2))
    assert set(map(tuple, draws)) == set(grid)
    legacy_hits = 0
    analyzer = RootingAnalyzer(fast)
    for (i, j), data in panels.items():
        legacy_hits += bool(modules.RootingAnalyzer().analyze(data, **options)["significant_edges"])
        result = analyzer.analyze(data, **options)
        assert (
            result["circular_sampler"] == analyzer.surrogate_report["circular_sampler"] == "uniform"
        )
        rolled = [scores[(i + u) % 4, (j + v) % 4] for u, v in draws]
        for source, observed in enumerate(scores[i, j]):
            pair = source, 1 - source
            assert (
                result["p_values"][pair] == (1 + sum(r[source] >= observed for r in rolled)) / 100
            )
            assert (
                result["adjusted_p_values"][pair]
                == (1 + sum(max(r) >= observed for r in rolled)) / 100
            )
        assert not result["significant_edges"]
    assert legacy_hits == 8


@pytest.mark.parametrize("fast", [False, True])
def test_uniform_handles_many_columns_and_inclusive_identity_ties(fast):
    data = np.asfortranarray(np.random.default_rng(1).normal(size=(7, 5)))
    analyzer = RootingAnalyzer(fast)
    result = analyzer.analyze(data, max_lag=3, n_surrogates=99, random_state=3)
    assert result["inference_available"]
    # Outside the FFT domain, every score ties the observation.
    flat = analyzer.analyze(np.ones_like(data), max_lag=3, n_surrogates=99, random_state=3)
    for key in ("p_values", "adjusted_p_values"):
        np.testing.assert_array_equal(flat[key], np.ones((5, 5)))


def test_sampler_is_explicit_and_other_nulls_do_not_change():
    with pytest.raises(ValueError, match="circular_sampler"):
        RootingAnalyzer(circular_sampler="unknown")
    data = np.random.default_rng(0).normal(size=(51, 3))
    analyzer = RootingAnalyzer()
    for method in ("permutation", "phase_randomization"):
        options = dict(surrogate_method=method, n_surrogates=39, random_state=123)
        result = analyzer.analyze(data, **options)
        legacy = modules.RootingAnalyzer().analyze(data, **options)
        assert "circular_sampler" not in analyzer.surrogate_report
        for key in ("p_values", "adjusted_p_values"):
            np.testing.assert_array_equal(result[key], legacy[key])


def test_direct_surrogates_rotate_every_column_even_for_short_inputs():
    data = np.arange(12.0).reshape(4, 3)
    rng = np.random.default_rng(7)
    expected = np.random.default_rng(7).integers(4, size=(99, 3))
    analyzer = RootingAnalyzer()
    for offsets in expected:
        draw = analyzer._generate_surrogate(data, 1, rng, "circular_shift")
        for j, shift in enumerate(offsets):
            np.testing.assert_array_equal(draw[:, j], np.roll(data[:, j], shift))
    with pytest.raises(ValueError, match="overlapping samples"):
        analyzer.analyze(data, max_lag=3, n_surrogates=99)
