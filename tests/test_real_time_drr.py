"""The streaming analyzer agrees with batch DRR, and fails loudly on bad samples."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from drr_framework import (
    DepthCalculator,
    RealTimeDRR,
    ResonanceDetector,
    RootingAnalyzer,
    generate_coupled_oscillator,
)

FIXTURES = Path(__file__).resolve().parents[1] / "event-engine" / "tests" / "fixtures"


def _tone(n, frequency=12.5, sampling_rate=200.0):
    noise = 0.05 * np.random.default_rng(0).standard_normal(n)
    return np.sin(2 * np.pi * frequency * np.arange(n) / sampling_rate) + noise


def test_both_frequencies_use_the_streams_sampling_rate():
    stream = RealTimeDRR(window_size=256, sampling_rate=200.0)
    for value in _tone(256):
        result = stream.process_data_point(value)
    assert result[0]["resonances"]["dominant_freq"][0] == pytest.approx(12.5)
    assert result[0]["depth"]["target_frequency_hz"] == pytest.approx(12.5, abs=0.1)


def test_default_keeps_reported_resonances_and_depth():
    data = _tone(300)
    stream = RealTimeDRR(window_size=256)
    for value in data:
        result = stream.process_data_point(value)
    window = data[-256:]
    np.testing.assert_array_equal(
        result[0]["resonances"]["dominant_freq"],
        ResonanceDetector().detect(window)["dominant_freq"],
    )
    # Depth does not depend on the unit of time, so only its frequency changes.
    before = DepthCalculator().calculate(window, 256)
    assert result[0]["depth"]["resonance_depth"] == pytest.approx(before["resonance_depth"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_sample_is_refused_and_leaves_the_window_intact(bad):
    data = _tone(400)
    stream = RealTimeDRR(window_size=256, sampling_rate=200.0)
    for value in data[:300]:
        stream.process_data_point(value)
    with pytest.raises(ValueError, match="finite"):
        stream.process_data_point(bad)
    np.testing.assert_array_equal(stream.get_window_data()[:, 0], data[44:300])
    for value in data[300:]:
        assert "error" not in stream.process_data_point(value)[0]


def test_updating_does_no_analysis():
    stream = RealTimeDRR(window_size=16, n_variables=2)

    def fail(*args, **kwargs):
        raise AssertionError("update() ran an analysis")

    stream.resonance_detector.detect = fail
    stream.depth_calculator.calculate = fail
    stream.rooting_analyzer.analyze = fail
    for row in np.random.default_rng(1).standard_normal((40, 2)):
        assert stream.update(row) is None


def test_results_are_available_only_once_the_window_is_full():
    stream = RealTimeDRR(window_size=16, n_variables=2)
    rows = np.random.default_rng(1).standard_normal((16, 2))
    for row in rows[:-1]:
        stream.update(row)
        assert stream.analyze() is None
        assert stream.lead_lag() is None
    stream.update(rows[-1])
    assert len(stream.analyze()) == 2
    assert stream.lead_lag()["score_matrix"].shape == (2, 2)


@pytest.mark.parametrize("draws", [25, 199])
def test_streaming_lead_lag_is_batch_lead_lag_at_every_step(draws):
    _, data = generate_coupled_oscillator(random_state=42)
    options = {"max_lag": 4, "n_surrogates": draws, "random_state": 7}
    planted = ("dim_0", "dim_1", 2)
    hits = []
    stream = RealTimeDRR(window_size=256, n_variables=data.shape[1], sampling_rate=200.0)
    for end, row in enumerate(data, start=1):
        stream.update(row)
        if end >= 256 and end % 50 == 0:
            live = stream.lead_lag(**options)
            batch = RootingAnalyzer().analyze(data[end - 256 : end], **options)
            np.testing.assert_array_equal(live["score_matrix"], batch["score_matrix"])
            np.testing.assert_array_equal(live["adjusted_p_values"], batch["adjusted_p_values"])
            edges = {(e["source"], e["target"], e["lag"]) for e in live["significant_edges"]}
            assert live["effective_lag"][0, 1] == 2
            assert live["significant_edges"] == batch["significant_edges"]
            hits.append(planted in edges)
            if draws == 25:
                # The historical sampler excluded the competing near shifts.
                replay = RootingAnalyzer(circular_sampler="legacy_separated").analyze(
                    data[end - 256 : end], **options
                )
                assert planted in {
                    (e["source"], e["target"], e["lag"]) for e in replay["significant_edges"]
                }
    if draws == 25:
        # One exceedance gives 2/26, above alpha even at the correct lag.
        assert hits == [False, False, True, True, False, False, True, True, True, False, True]
    else:
        assert len(hits) == 11 and all(hits)


def test_lead_lag_needs_two_variables():
    stream = RealTimeDRR(window_size=8)
    for value in range(8):
        stream.update(value)
    with pytest.raises(ValueError, match="at least two variables"):
        stream.lead_lag()


def test_sampling_rate_is_validated():
    for bad in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="sampling_rate"):
            RealTimeDRR(window_size=8, sampling_rate=bad)


def test_rust_fixture_still_matches_the_batch_scorer():
    """The Rust node is tested against these numbers, so they must stay DRR's."""
    samples, scores = runpy.run_path(str(FIXTURES / "make_lead_lag.py"))["render"]()
    assert (FIXTURES / "lead_lag_samples.csv").read_text(encoding="utf-8") == samples
    saved = (FIXTURES / "lead_lag_scores.csv").read_text(encoding="utf-8").splitlines()
    fresh = scores.splitlines()
    assert len(saved) == len(fresh)
    for old, new in zip(saved[1:], fresh[1:]):
        old_case, *old_numbers = old.split(",")
        new_case, *new_numbers = new.split(",")
        assert old_case == new_case
        # Last digits may differ between numerical libraries.
        np.testing.assert_allclose(
            np.array(old_numbers, float), np.array(new_numbers, float), rtol=0, atol=1e-10
        )
