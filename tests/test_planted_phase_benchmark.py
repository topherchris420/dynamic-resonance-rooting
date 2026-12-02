import numpy as np
import pytest

from drr_framework.planted_phase_benchmark import (
    FRACTIONS,
    PLANTED_LAG,
    make_phase_challenge,
    run_benchmark,
)


@pytest.mark.parametrize("samples", [512, 513])
def test_challenge_hides_phase_organization_without_changing_magnitudes(samples):
    x, control, alternatives, counts = make_phase_challenge(samples, 1608)
    x_fft, control_fft = np.fft.rfft(x), np.fft.rfft(control)
    interior = np.arange(1, (samples + 1) // 2)
    delayed_phase = np.angle(x_fft[interior]) - 2 * np.pi * interior * PLANTED_LAG / samples

    def matches(spectrum):
        distance = np.abs(np.exp(1j * (np.angle(spectrum[interior]) - delayed_phase)) - 1)
        return set(interior[distance < 1e-10])

    assert not matches(control_fft)
    previous = set()
    for alt, count in zip(alternatives, counts):
        assert not np.array_equal(alt, control)
        spectrum = np.fft.rfft(alt)
        np.testing.assert_allclose(np.abs(spectrum), np.abs(control_fft), atol=1e-12, rtol=0)
        assert spectrum[0] == pytest.approx(control_fft[0])
        if samples % 2 == 0:
            assert spectrum[-1] == pytest.approx(control_fft[-1])
        matching = matches(spectrum)
        assert len(matching) == count
        assert previous < matching
        previous = matching


def test_benchmark_replays_and_preserves_rate_denominators():
    result = run_benchmark(trials=2, seed=1608)
    assert result == run_benchmark(trials=2, seed=1608)
    assert result["max_absolute_magnitude_mismatch"] < 1e-12
    control, *planted = result["cases"]
    assert control["phase_linked_bins"] == 0
    assert control["false_alarms"] == control["any_holm_rejection"]["count"]
    assert len(planted) == len(FRACTIONS)
    for row in planted:
        joint = row["prespecified_direction_lag_rejection_and_positive_heldout_gain"]
        exact = row["prespecified_direction_lag_rejection"]
        assert 0 <= joint["count"] <= exact["count"] <= 2
        assert joint["count"] + row["misses_at_combined_criterion"] == 2


@pytest.mark.parametrize("samples", [511, 512.0, True])
def test_short_and_noninteger_records_are_not_silently_scored(samples):
    with pytest.raises(ValueError, match="integer"):
        make_phase_challenge(samples, 1608)
