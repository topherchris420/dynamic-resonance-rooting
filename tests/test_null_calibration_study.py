"""The null-calibration study measures what it says, and its committed verdicts replay.

Three layers:

* each test statistic and p-value against a brute-force reference;
* the two mechanisms and the sampling defect the study found, on small
  deterministic simulations that run in seconds;
* the committed artifacts: configuration, seeds, tuning, every hypothesis
  outcome and the recommendation are recomputed from the stored counts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from drr_framework.finance.labels import forward_window_std
from drr_framework.finance.labels import overlap_lag as labels_overlap_lag
from drr_framework.finance.validation import null_calibration as nc
from drr_framework.finance.validation.statistics import circular_shift_rank_ic_test

ROOT = Path(__file__).resolve().parents[1]
TUNING = ROOT / "results" / "expected" / "null_calibration_tuning.json"
STUDY = ROOT / "results" / "expected" / "null_calibration_study.json"
REPORT = ROOT / "results" / "expected" / "null_calibration_study.md"


def _spearman(a, b):
    return float(stats.spearmanr(a, b)[0])


# ------------------------------------------------------------------ statistics


def test_circular_cross_correlation_matches_every_explicit_rotation():
    rng = np.random.default_rng(1)
    zx, zy = rng.normal(size=37), rng.normal(size=37)
    brute = [np.mean(np.roll(zx, s) * zy) for s in range(37)]
    assert nc.circular_cross_correlation(zx, zy) == pytest.approx(brute, abs=1e-14)


def test_forward_target_and_overlap_match_the_quant_lab_labels():
    rng = np.random.default_rng(2)
    returns = rng.normal(size=300) * 0.01
    for horizon in (2, 5, 20, 60):
        ours = nc.forward_volatility(returns, horizon)
        theirs = forward_window_std(pd.Series(returns), horizon).to_numpy()
        np.testing.assert_allclose(ours, theirs, atol=1e-15)
    grid = pd.bdate_range("2010-01-01", periods=2000)
    for horizon, stride in [(2, 1), (5, 1), (20, 1), (60, 1), (5, 5), (20, 5), (60, 5), (60, 21)]:
        assert nc.overlap_lag(horizon, stride) == labels_overlap_lag(
            grid[::stride][:80], grid, horizon
        )


def test_exhaustive_rotation_counts_every_admissible_offset_once():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=41), rng.normal(size=41)
    zx, zy = nc._ranks_z(x), nc._ranks_z(y)
    observed = abs(np.mean(zx * zy))
    for m in (1, 5, 20):
        null = [abs(np.mean(np.roll(zx, s) * zy)) for s in range(m, 41 - m + 1)]
        expected = (1 + sum(v >= observed - 1e-12 for v in null)) / (len(null) + 1)
        assert nc.rotation_exhaustive_pvalue(zx, zy, m) == pytest.approx(expected)


def test_subgroup_rotation_uses_multiples_of_the_band_on_a_truncated_series():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=53), rng.normal(size=53)
    spacing = 5
    xs, ys = x[:50], y[:50]
    zx, zy = nc._zscore(nc._ranks_z(xs)), nc._zscore(nc._ranks_z(ys))
    observed = abs(np.mean(zx * zy))
    null = [abs(np.mean(np.roll(zx, s) * zy)) for s in range(spacing, 50, spacing)]
    expected = (1 + sum(v >= observed - 1e-12 for v in null)) / 10
    assert nc.rotation_subgroup_pvalue(nc._ranks_z(xs), nc._ranks_z(ys), spacing) == pytest.approx(
        expected
    )
    assert len(null) == 9


def test_truncated_time_shift_matches_an_explicit_loop():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=60), rng.normal(size=60)
    radius = 12
    central = y[radius : 60 - radius]
    profile = [
        abs(_spearman(x[radius + d : 60 - radius + d], central)) for d in range(-radius, radius + 1)
    ]
    count = sum(v >= profile[radius] - 1e-12 for v in profile)
    assert nc.tts_pvalue(x, y, radius) == pytest.approx(min(1.0, count / (radius + 1)))
    assert nc.tts_pvalue(x, y, radius, conservative=False) == pytest.approx(
        count / (2 * radius + 1)
    )


def test_block_t_is_a_one_sample_t_test_of_block_rank_ics():
    rng = np.random.default_rng(6)
    x, y = rng.normal(size=97), rng.normal(size=97)
    blocks = np.array_split(np.arange(97), 6)
    ics = [_spearman(x[b], y[b]) for b in blocks]
    expected = stats.ttest_1samp(ics, 0.0).pvalue
    assert nc.block_t_pvalue(x, y, 6) == pytest.approx(expected, rel=1e-10)


def test_stationary_bootstrap_paths_are_wrapped_blocks_of_the_requested_mean_length():
    rng = np.random.default_rng(7)
    idx = nc.stationary_bootstrap_indices(200, 10.0, 400, rng)
    steps = (np.diff(idx, axis=1) % 200) == 1
    assert idx.min() >= 0 and idx.max() < 200
    breaks = (~steps).sum() + idx.shape[0]  # every row also starts a block
    assert idx.size / breaks == pytest.approx(10.0, rel=0.05)


def test_politis_white_length_grows_with_persistence_and_respects_its_cap():
    rng = np.random.default_rng(8)
    white = nc.politis_white_block_length(rng.normal(size=500))
    mild = nc.politis_white_block_length(nc.simulate_signal("ar1", 500, 0.5, rng))
    strong = nc.politis_white_block_length(nc.simulate_signal("ar1", 500, 0.95, rng))
    assert white < mild < strong <= np.ceil(min(3 * np.sqrt(500), 500 / 3))


def test_run_methods_calls_the_frozen_study_rotation():
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=120), rng.normal(size=120)
    seq = nc.trial_seed(1, "development", "unit", 0)
    p = nc.run_methods(x, y, 6, {"rotation_drr": {"method": "rotation_drr"}}, seq, 99)
    frozen = nc.study_rotation_drr(x, y, 6, 99, nc._method_rng(seq, "rotation_drr"))
    assert p["rotation_drr"] == frozen


def test_frozen_rotation_matches_the_library_whenever_offsets_outnumber_draws():
    """The H4 remedy only changes the library when K <= n_rotations."""
    rng = np.random.default_rng(15)
    for n, m, draws in [(120, 6, 99), (400, 20, 99), (252, 12, 199)]:
        x, y = rng.normal(size=n), rng.normal(size=n)
        assert n - 2 * m + 1 > draws
        frozen = nc.study_rotation_drr(x, y, m, draws, np.random.default_rng(n))
        library = circular_shift_rank_ic_test(x, y, m, draws, np.random.default_rng(n))
        assert frozen == library[1]


# ------------------------------------------------------------------ simulators


def test_signals_start_where_they_claim():
    rng = np.random.default_rng(10)
    phi = 0.9
    starts = np.array([nc.simulate_signal("ar1", 3, phi, rng)[0] for _ in range(20_000)])
    assert np.var(starts) == pytest.approx(1 / (1 - phi**2), rel=0.05)
    assert all(nc.simulate_signal("ar1", 3, phi, rng, zero_start=True)[0] == 0 for _ in range(5))


def test_a_circular_signal_has_no_seam():
    """Lag-one covariance across the wrap equals the interior one; for AR(1) it is absent."""
    rng = np.random.default_rng(11)
    phi, n = 0.9, 64
    circ = np.array([nc.simulate_signal("circular_ar1", n, phi, rng) for _ in range(6000)])
    linear = np.array([nc.simulate_signal("ar1", n, phi, rng) for _ in range(6000)])
    interior = np.mean(circ[:, 10] * circ[:, 11])
    assert np.mean(circ[:, -1] * circ[:, 0]) == pytest.approx(interior, rel=0.08)
    assert abs(np.mean(linear[:, -1] * linear[:, 0])) < 0.1 * interior


def test_drawn_trials_have_the_requested_shape_and_no_missing_targets():
    cell = nc._make_cell(nc.DEFAULT_CONFIG, "unit", 1, beta=0.2, stride=5, horizon=60, n=50)
    x, y = nc.draw_trial(cell, np.random.default_rng(12))
    assert x.shape == y.shape == (50,)
    assert np.isfinite(y).all()
    with pytest.raises(ValueError):
        nc.draw_trial(dict(cell, horizon=1), np.random.default_rng(12))


# ------------------------------------------------------------------ mechanisms


def _rotation_rates(signal, phi, n, band, trials, seed):
    rng = np.random.default_rng(seed)
    band_rejections = full_rejections = 0
    for _ in range(trials):
        zx = nc._zscore(nc.simulate_signal(signal, n, phi, rng))
        zy = nc._zscore(nc.simulate_signal("ar1", n, 0.97, rng))
        band_rejections += nc.rotation_exhaustive_pvalue(zx, zy, band) <= 0.05
        full_rejections += nc.rotation_exhaustive_pvalue(zx, zy, 1) <= 0.05
    return band_rejections / trials, full_rejections / trials


def test_full_group_rotation_is_exact_on_a_circular_signal_and_the_band_is_not():
    """H2 in miniature: with rotation exactly valid, excluding near offsets inflates size."""
    band, full = _rotation_rates("circular_ar1", 0.99, 125, 20, trials=3000, seed=13)
    low, high = nc.wilson_interval(round(full * 3000), 3000)
    assert low <= 0.05 <= high
    assert band > 0.08


def test_drawing_offsets_with_replacement_is_anticonservative_when_few_exist():
    """H4 in miniature: K = 5 admissible offsets on i.i.d. data, where rotation is exact."""
    rng = np.random.default_rng(14)
    drr = library = exhaustive = 0
    trials = 1500
    for _ in range(trials):
        x, y = rng.normal(size=30), rng.normal(size=30)
        drr += nc.study_rotation_drr(x, y, 13, 199, rng) <= 0.05
        library += circular_shift_rank_ic_test(x, y, 13, 199, rng)[1] <= 0.05
        exhaustive += nc.rotation_exhaustive_pvalue(nc._ranks_z(x), nc._ranks_z(y), 13) <= 0.05
    assert drr / trials > 0.12  # the observed alignment beats all 5 offsets 1/6 of the time
    assert exhaustive == 0  # the smallest honest p-value is 1/6
    assert library == 0  # the library now enumerates the 5 offsets instead of drawing


def test_library_rotation_enumerates_few_offsets_exactly():
    rng = np.random.default_rng(16)
    for n, m in [(30, 13), (130, 60), (41, 5)]:
        x, y = rng.normal(size=n), rng.normal(size=n)
        state = np.random.default_rng(0)
        before = state.bit_generator.state
        ic, p, null = circular_shift_rank_ic_test(x, y, m, 199, state)
        assert state.bit_generator.state == before  # no draws were needed
        assert len(null) == n - 2 * m + 1
        assert p == pytest.approx(nc.rotation_exhaustive_pvalue(nc._ranks_z(x), nc._ranks_z(y), m))
        assert p >= 1.0 / (n - 2 * m + 2)


# ------------------------------------------------------------------ seeds and runner


def test_phases_never_share_a_generator():
    seeds = {
        phase: nc.trial_seed(20261203, phase, "cell", 0).generate_state(4).tobytes()
        for phase in nc.PHASES
    }
    assert len(set(seeds.values())) == len(nc.PHASES)


def test_results_do_not_depend_on_the_number_of_workers():
    cfg = nc.DEFAULT_CONFIG
    cells = [nc._make_cell(cfg, "unit", 6, n=125), nc._make_cell(cfg, "unit", 5, phi=0.5, n=125)]
    methods = {
        "rotation_drr": {"method": "rotation_drr"},
        "block_t": {"method": "block_t", "blocks": 6},
    }
    one = nc.run_cells(cells, lambda c: methods, root=1, phase="development", alpha=0.05, chunk=2)
    two = nc.run_cells(
        cells, lambda c: methods, root=1, phase="development", alpha=0.05, chunk=4, workers=2
    )
    assert one == two


def test_calibration_runs_end_to_end_on_a_tiny_design():
    cfg = json.loads(json.dumps(nc.DEFAULT_CONFIG))
    cfg["calibration"].update(null_trials=4, power_trials=4, configs=[{"phi": 0.5, "n": 125}])
    artifact = nc.run_calibration(cfg)
    for method, grid in cfg["tuned_methods"].items():
        ((param, values),) = grid.items()
        assert artifact["tuning"][method]["value"] in values
        assert artifact["tuning"][method]["param"] == param


# ------------------------------------------------------------------ committed artifacts


@pytest.fixture(scope="module")
def calibration():
    return json.loads(TUNING.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def study():
    if not STUDY.exists():
        pytest.skip("evaluation artifact not generated yet")
    return json.loads(STUDY.read_text(encoding="utf-8"))


def test_the_committed_tuning_used_the_preregistered_configuration(calibration):
    assert calibration["config"] == json.loads(json.dumps(nc.DEFAULT_CONFIG))
    assert calibration["config_sha256"] == nc.config_sha256(nc.DEFAULT_CONFIG)
    expected = [c["id"] for c in nc.calibration_cells(calibration["config"])]
    assert [r["cell"]["id"] for r in calibration["rows"]] == expected
    assert nc.tune(calibration["rows"], calibration["config"]) == calibration["tuning"]


def test_the_committed_study_froze_tuning_from_the_committed_calibration(study, calibration):
    assert study["calibration_sha256"] == nc._digest(calibration)
    assert study["config_sha256"] == calibration["config_sha256"]
    assert all(nc.integrity_checks(study, calibration).values())
    assert all(study["checks"].values())


def test_every_committed_verdict_replays_from_the_stored_counts(study):
    assert nc.summarize(study) == study["summary"]
    assert nc.evaluate_hypotheses(study) == study["hypotheses"]
    assert nc.recommend(study) == study["recommendation"]


def test_the_committed_report_matches_the_artifacts(study, calibration):
    assert REPORT.read_text(encoding="utf-8") == nc.render_report(study, calibration)


def test_the_first_trials_of_stored_cells_replay_exactly(study):
    cfg = study["config"]
    cells = {c["id"]: c for c in nc.evaluation_cells(cfg)}
    assert len(study["replay_prefix"]) == len(nc.REPLAY_PANELS)
    for cell_id, stored in study["replay_prefix"].items():
        cell = cells[cell_id]
        methods = nc.evaluation_methods(cfg, study["tuning"], cell)
        replayed = nc.trial_pvalues(cell, methods, cfg["seed"], "evaluation", nc.REPLAY_TRIALS)
        for label, values in stored.items():
            np.testing.assert_allclose(
                np.array(replayed[label], dtype=float),
                np.array(values, dtype=float),
                rtol=0,
                atol=1e-12,
            )
