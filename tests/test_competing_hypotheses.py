import json

import numpy as np
import pytest

from drr_framework.competing_hypotheses import _symbols, analyze_hypotheses, paired_perturbation
from drr_framework.hypothesis_benchmark import fixture_evidence, run_benchmark
from drr_framework.hypothesis_fixtures import make_fixture, spring_impulse_trials


def edge(report, direction="x_to_y", lag=1):
    return next(
        row for row in report["directional"] if (row["direction"], row["lag"]) == (direction, lag)
    )


def test_direction_reversal_and_direction_lag_multiplicity():
    d = make_fixture("direct", seed=100)
    a = fixture_evidence(d)
    b = analyze_hypotheses(d["y"], d["x"])
    forward = edge(a)
    swapped = edge(b, "y_to_x")
    assert forward == {**swapped, "direction": "x_to_y"}
    assert forward["shift_rejected"] and forward["source_gain_bits"] > 0.1
    assert forward["p_shift"] >= a["settings"]["min_raw_p"]
    assert forward["p_holm"] >= forward["p_shift"]
    assert len(a["directional"]) == 6
    assert a["causal_status"] == "not_identified_from_observations"


@pytest.mark.parametrize(("case", "lag", "offset"), [("mediated", 2, 1), ("common_driver", 1, 2)])
def test_control_absorbs_gain_without_claiming_control_type(case, lag, offset):
    row = edge(fixture_evidence(make_fixture(case, seed=100)), lag=lag)
    (selected,) = (item for item in row["controls"] if item["control_lag"] == offset)
    assert row["source_gain_bits"] > 0.2
    assert selected["control_gain_given_history_bits"] > 0.2
    assert selected["source_gain_given_control_bits"] < 0.04
    assert selected["conditional_te_bits"] < row["transfer_entropy_bits"] / 3
    assert not any("p_" in key for key in selected)
    assert row["predictive_models"][0]["model"].startswith("control:")


def test_latent_observations_are_identical_and_do_not_identify_a_path():
    observed = make_fixture("common_driver", seed=100)
    latent = make_fixture("latent_driver", seed=100)
    for axis in ("x", "y"):
        np.testing.assert_array_equal(observed[axis], latent[axis])
    a, b = edge(fixture_evidence(observed)), edge(fixture_evidence(latent))
    assert b["controls"] == []
    assert a["transfer_entropy_bits"] == b["transfer_entropy_bits"]
    assert a["p_holm"] == b["p_holm"]


def test_nonlinear_fixture_can_have_small_linear_correlation_and_predictive_gain():
    d = make_fixture("nonlinear", seed=0)
    report = fixture_evidence(d)
    assert abs(report["association"]["pearson_r"]) < 0.12
    assert edge(report)["shift_rejected"] and edge(report)["source_gain_bits"] > 0.1


def test_short_constant_data_has_no_direction_and_reports_inference_resolution():
    values = np.ones(128)
    r = analyze_hypotheses(values, values, shift_radius=19)
    assert r["association"]["pearson_r"] is None
    assert all(
        row["transfer_entropy_bits"] == 0 and row["p_shift"] == 1 for row in r["directional"]
    )
    assert r["settings"]["shift_comparisons"] == 38
    assert not r["settings"]["holm_first_rejection_possible"]
    assert r["settings"]["shift_aligned_samples"] == 87


def test_symbols_preserve_ternary_controls_and_learn_cuts_from_training_prefix():
    np.testing.assert_array_equal(_symbols(np.array([-1, 0, 1, -1]), 3), [0, 1, 2, 0])
    values = np.arange(12)
    replaced = values.copy()
    replaced[8:] += 1_000
    np.testing.assert_array_equal(_symbols(values, 3, 8)[:8], _symbols(replaced, 3, 8)[:8])


def test_prepared_phase_is_separate_and_constant_offset_does_not_demonstrate_coupling():
    t = np.linspace(0, 40 * np.pi, 256, endpoint=False)
    phase = [t, t + 0.9]
    r = analyze_hypotheses(np.sin(t), np.sin(phase[1]), phases=phase)
    assert r["phase"]["plv_1_to_1"] == pytest.approx(1)
    assert r["phase"]["shift_test"]["p_value"] > 0.1
    assert r["causal_status"] == "not_identified_from_observations"


def test_randomized_sharp_null_exact_and_no_inference_from_matching_alone():
    treated = np.ones((8, 2))
    sham = np.zeros((8, 2))
    r = paired_perturbation(treated, sham, endpoint=0, randomized_within_pairs=True)
    assert r["p_sharp_null"] == 2 / 256
    assert r["mean_effect"] == 1
    assert r["mean_response"] == [1, 1]
    assert paired_perturbation(treated, sham, endpoint=1)["p_sharp_null"] is None
    assert (
        paired_perturbation(sham, sham, endpoint=0, randomized_within_pairs=True)["p_sharp_null"]
        == 1.0
    )


def test_synthetic_springs_have_zero_noiseless_response_only_when_disconnected():
    off = spring_impulse_trials(coupling=0)
    on = spring_impulse_trials(coupling=0.6)
    assert off["noiseless_mean_difference"] == 0
    assert on["noiseless_mean_difference"] == pytest.approx(0.3015, abs=0.001)


def test_replay_is_byte_stable_excluding_only_recorded_timing():
    a = run_benchmark(trials=1, seed=6200, n=512)
    b = run_benchmark(trials=1, seed=6200, n=512)
    for report in (a, b):
        for row in report["observational"]:
            assert row.pop("median_seconds") > 0
            assert row.pop("p95_seconds") > 0
        assert report["synthetic_only"] is True
    assert json.dumps(a, allow_nan=False) == json.dumps(b, allow_nan=False)


@pytest.mark.parametrize("kwargs", [{"max_lag": 0}, {"controls": {"c": [0]}}, {"bins": 9}])
def test_invalid_inputs_rejected(kwargs):
    with pytest.raises(ValueError):
        analyze_hypotheses(np.arange(128), np.arange(128), **kwargs)


def test_constant_training_outcome_abstains_instead_of_hiding_new_regime():
    x = np.random.default_rng(8).normal(size=600)
    y = np.r_[np.zeros(401), x[400:599]]
    row = edge(analyze_hypotheses(x, y))
    assert row["prediction_status"] == "constant_training_outcome"
    assert row["source_gain_bits"] is None
    assert row["predictive_models"] == []


def test_extreme_values_fail_explicitly_and_constant_phase_does_not_run_shift_test():
    x = np.tile([1e308, -1e308], 80)
    with pytest.raises(ValueError, match="rescale"):
        analyze_hypotheses(x, x)
    with pytest.raises(ValueError, match="scaled"):
        paired_perturbation(x[:, None], -x[:, None], endpoint=0)
    data = make_fixture("independent", n=128)
    p = analyze_hypotheses(data["x"], data["y"], phases=[np.zeros(128), np.zeros(128)])["phase"]
    assert p["shift_test"] is None and p["status"] == "constant_phase_input"
