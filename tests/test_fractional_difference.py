"""Causal filtering, warm-up alignment and CSV metadata."""

import json
from pathlib import Path

import numpy as np
import pytest

from drr_framework.csv_analysis import analyze_csv, main
from drr_framework.preprocessing import fractional_difference


def test_weights_alignment_and_no_future_leakage():
    data = np.random.default_rng(7).normal(size=(40, 2))
    # First three (1 - B)^0.5 coefficients, from newest observation to oldest.
    expected = data[2:] - 0.5 * data[1:-1] - 0.125 * data[:-2]
    result = fractional_difference(data, order=0.5, width=3)
    np.testing.assert_allclose(result, expected)
    np.testing.assert_array_equal(result[:23], fractional_difference(data[:25], order=0.5, width=3))
    np.testing.assert_allclose(
        fractional_difference(data[:, 1], order=0.5, width=3), expected[:, 1]
    )


@pytest.mark.parametrize("order", [0, 1, -0.1, 1.1, np.nan, np.inf, True])
def test_bad_order(order):
    with pytest.raises(ValueError, match="order"):
        fractional_difference(np.arange(10), order=order, width=3)


@pytest.mark.parametrize("width", [1, 11, 2.5, True])
def test_bad_width(width):
    with pytest.raises(ValueError, match="width"):
        fractional_difference(np.arange(10), order=0.5, width=width)


def test_csv_fractional_matches_explicit_filter(tmp_path):
    sample = Path(__file__).resolve().parents[1] / "data/raw/coupled_oscillator_sample.csv"
    options = dict(columns=["dim_0", "dim_1"], sampling_rate=200, time_column="time_seconds")
    dest = tmp_path / "result"
    assert (
        main(
            [
                str(sample),
                "--columns",
                *options["columns"],
                "--sampling-rate",
                "200",
                "--time-column",
                "time_seconds",
                "--fractional-order",
                "0.5",
                "--fractional-width",
                "3",
                "--n-surrogates",
                "0",
                "--output-dir",
                str(dest),
            ]
        )
        == 0
    )
    result = json.loads((dest / "analysis.json").read_text())
    provenance = result["provenance"]
    assert provenance["analyzed_rows"] == provenance["input_rows"] - 2
    assert provenance["parameters"]["fractional_width"] == 3
    assert provenance["parameters"]["fractional_order"] == 0.5
    assert "warm-up" in (dest / "report.md").read_text()

    rows = np.genfromtxt(sample, delimiter=",", names=True)
    data = np.column_stack([rows[name] for name in options["columns"]])
    filtered = fractional_difference(data, order=0.5, width=3)
    path = tmp_path / "filtered.csv"
    np.savetxt(
        path,
        np.column_stack((rows["time_seconds"][2:], filtered)),
        delimiter=",",
        header="time_seconds,dim_0,dim_1",
        comments="",
    )
    control = analyze_csv(path, **options, n_surrogates=0)
    assert result["channels"] == control["channels"]
    np.testing.assert_allclose(
        result["rooting"]["score_matrix"],
        control["rooting"]["score_matrix"],
        rtol=1e-13,
        atol=1e-14,
    )
    assert result["rooting"]["effective_lag"] == control["rooting"]["effective_lag"]
    assert result["run_id"] != control["run_id"]
    assert "fractional_order" not in control["provenance"]["parameters"]

    default_width = analyze_csv(sample, **options, fractional_order=0.5, n_surrogates=0)
    assert default_width["provenance"]["analyzed_rows"] == provenance["input_rows"] - 63
    with pytest.raises(ValueError, match="together"):
        analyze_csv(sample, **options, difference=True, fractional_order=0.5)
    with pytest.raises(ValueError, match="requires"):
        analyze_csv(sample, **options, fractional_width=3)


def test_comparison_scores_the_same_timestamps():
    from scripts.compare_walk_preprocessing import N_SCORED, WIDTH, aligned_series

    levels = np.arange(N_SCORED + WIDTH - 1, dtype=float) ** 2
    for method in ("levels", "first_difference", "fractional"):
        result = aligned_series(levels, method)
        assert result.shape == (N_SCORED,)
    np.testing.assert_array_equal(aligned_series(levels, "levels"), levels[WIDTH - 1 :])
    np.testing.assert_array_equal(
        aligned_series(levels, "first_difference"), levels[WIDTH - 1 :] - levels[WIDTH - 2 : -1]
    )
    # A change at the first scored timestamp must appear first and have unit weight.
    perturbed = levels.copy()
    perturbed[WIDTH - 1] += 1
    for method in ("levels", "first_difference", "fractional"):
        assert aligned_series(perturbed, method)[0] - aligned_series(levels, method)[
            0
        ] == pytest.approx(1)
