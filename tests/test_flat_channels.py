"""Channels that do not move (a halted instrument, a stuck sensor) carry no lead."""

import numpy as np
import pytest

from drr_framework import RootingAnalyzer, modules

LEVELS = [0.0, 0.1, 1.0, 21.7, 1000.1, 50000.01, -273.15]


def _planted(n=256, lag=2, seed=3):
    noise = np.random.default_rng(seed).standard_normal((n + lag, 2))
    return np.column_stack((noise[lag:, 0], 0.8 * noise[:-lag, 0] + 0.6 * noise[lag:, 1]))


@pytest.mark.parametrize("first", LEVELS)
@pytest.mark.parametrize("second", LEVELS)
def test_two_flat_channels_have_no_lead_at_any_level(first, second):
    data = np.column_stack((np.full(64, first), np.full(64, second)))
    result = RootingAnalyzer().analyze(data, max_lag=5, n_surrogates=19, random_state=0)
    np.testing.assert_array_equal(result["score_matrix"], 0.0)
    assert result["candidate_edges"] == [] and result["significant_edges"] == []


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("surrogates", ["circular_shift", "permutation", "phase_randomization"])
def test_flat_channels_do_not_hide_a_real_lead(fast, surrogates):
    data = np.column_stack((_planted(), np.full(256, 1000.1), np.full(256, 21.7)))
    result = RootingAnalyzer(fast_circular_surrogates=fast).analyze(
        data, max_lag=5, n_surrogates=99, random_state=0, surrogate_method=surrogates
    )
    edges = [(e["source"], e["target"], e["lag"]) for e in result["significant_edges"]]
    assert edges == [("dim_0", "dim_1", 2)]


@pytest.mark.parametrize("moves_at", [0, 1, 4, 59, 62, 63])
def test_a_single_move_at_the_edge_of_a_flat_window(moves_at):
    # Some lag segments contain the move and some are perfectly flat.
    data = np.column_stack((np.full(64, 1000.1), np.full(64, 21.7)))
    data[moves_at] += (5.0, -7.0)
    scores = RootingAnalyzer().analyze(data, max_lag=5, n_surrogates=0)["score_matrix"]
    centred = data - (1000.1, 21.7)
    exact = modules.RootingAnalyzer().analyze(np.round(centred, 9), max_lag=5, n_surrogates=0)
    np.testing.assert_allclose(scores, exact["score_matrix"], rtol=0, atol=1e-9)


def test_moving_channels_are_scored_exactly_as_before():
    rng = np.random.default_rng(8)
    for scale, offset in ((1.0, 0.0), (0.01, 50_000.0), (1e6, -3.0)):
        data = offset + scale * _planted(seed=int(rng.integers(1000)))
        data[:100, 0] = data[0, 0]  # a long pause, but shorter than every lag segment
        for n_surrogates in (0, 49):
            options = {"max_lag": 5, "n_surrogates": n_surrogates, "random_state": 1}
            ours = RootingAnalyzer(
                fast_circular_surrogates=False, circular_sampler="legacy_separated"
            ).analyze(data, **options)
            frozen = modules.RootingAnalyzer().analyze(data, **options)
            for key in ("score_matrix", "effective_lag", "p_values", "adjusted_p_values"):
                np.testing.assert_array_equal(ours[key], frozen[key])

            # The current sampler changes the reference distribution only.
            direct = RootingAnalyzer(fast_circular_surrogates=False).analyze(data, **options)
            fast = RootingAnalyzer().analyze(data, **options)
            for key in ("score_matrix", "effective_lag"):
                np.testing.assert_array_equal(direct[key], frozen[key])
            for key in ("p_values", "adjusted_p_values"):
                np.testing.assert_array_equal(fast[key], direct[key])


def test_input_is_not_modified():
    data = np.column_stack((np.full(64, 1000.1), _planted(64)[:, 0]))
    before = data.copy()
    RootingAnalyzer().analyze(data, max_lag=5, n_surrogates=9, random_state=0)
    np.testing.assert_array_equal(data, before)
