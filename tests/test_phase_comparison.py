import numpy as np
import pandas as pd
import pytest
from scipy.signal import coherence

from drr_framework.competing_hypotheses import analyze_hypotheses
from drr_framework.phase_comparison import (
    LAGS,
    METHODS,
    assigned_lag,
    phase_records,
    run,
    score_pair,
    substream,
    transition_records,
    welch_scores,
)
from drr_framework.phase_comparison_analysis import critical, evaluate, paired_table, rate_table


@pytest.mark.parametrize("n", [512, 513])
@pytest.mark.parametrize("noise", ["clean", "white", "red"])
@pytest.mark.parametrize("lag", [-3, 2])
def test_observed_spectra_match_the_independent_control(n, noise, lag):
    control = list(phase_records(n, noise, 71, 19, lag, False))[0][-1]
    for _, _, mismatch, observed in phase_records(n, noise, 71, 19, lag, True):
        assert mismatch < 1e-11
        for a, b in zip(control, observed):
            np.testing.assert_allclose(abs(np.fft.rfft(a)), abs(np.fft.rfft(b)), atol=1e-11, rtol=0)


@pytest.mark.parametrize("lag", LAGS)
def test_exact_direction_convention_and_welch_reference(lag):
    x = np.random.default_rng(73).normal(size=512)
    y = np.roll(x, lag)
    scores = score_pair(x, y)
    for name in ("xcorr", "welch_phase", "quartile_mi", "fourier_hsic", "drr_te"):
        assert max(scores, key=lambda row: row[name])["lag"] == lag
    _, expected = coherence(x, y, window="hann", nperseg=64, noverlap=32)
    assert welch_scores(x, y)[0] == pytest.approx(expected[1:-1].mean())


def test_drr_scores_reuse_production_evidence():
    pair = list(phase_records(512, "clean", 42, 12, 2, True))[-1][-1]
    rows = {r["lag"]: r for r in score_pair(*pair)}
    for native in analyze_hypotheses(*pair)["directional"]:
        lag = native["lag"] if native["direction"] == "x_to_y" else -native["lag"]
        for col, field in [
            ("drr_te", "transfer_entropy_bits"),
            ("native_p", "p_shift"),
            ("native_holm", "p_holm"),
            ("gain_bits", "source_gain_bits"),
        ]:
            assert rows[lag][col] == native[field]


def test_clean_phase_rotation_places_every_linked_bin_at_assigned_lag():
    for lag in LAGS:
        for _, count, _, (x, y) in phase_records(513, "clean", 71, 19, lag, True):
            cross = np.fft.rfft(y) * np.fft.rfft(x).conj()
            bins = np.arange(1, len(cross))
            aligned = np.exp(1j * (np.angle(cross[bins]) + 2 * np.pi * bins * lag / len(x)))
            assert np.count_nonzero(abs(aligned - 1) < 1e-10) == count


def test_seed_namespaces_and_balanced_assignments():
    seeds = {
        tuple(substream(81, z, split, i, c).generate_state(4))
        for z in range(3)
        for split in ("calibration", "null_audit", "alternative")
        for i in range(12)
        for c in (0, 1, 2)
    }
    assert len(seeds) == 3 * 3 * 12 * 3
    signed = [assigned_lag(81, 0, "alternative", i) for i in range(96)]
    assert all(signed.count(k) == 16 for k in LAGS)


def test_conditional_fixture_encodes_the_transition():
    for lag in LAGS:
        _, _, _, (a, b) = next(transition_records(4096, np.random.default_rng(92), lag, True))
        x, y = (a, b) if lag > 0 else (b, a)
        d = abs(lag)
        agreement = (y[d:] * y[d - 1 : -1] == x[:-d]).mean()
        assert 0.72 < agreement < 0.78
        assert abs(np.corrcoef(y[d:], x[:-d])[0, 1]) < 0.10


def test_critical_matches_add_one_tail_with_ties():
    null = np.tile(np.arange(20), 2)
    threshold = critical(null)
    for s in np.arange(0, 22, 0.25):
        assert (s > threshold) == ((1 + sum(null >= s)) / (1 + len(null)) <= 0.05)
    with pytest.raises(ValueError):
        critical(np.arange(18))


def mock_raw():
    rows = []
    for split, trials in [("calibration", 39), ("null_audit", 1), ("alternative", 3)]:
        for i in range(trials):
            for k in LAGS:
                # Three plants: wrong unique winner, tied winners, one correct winner.
                score = float(i) if split == "calibration" else 0
                if split == "alternative":
                    score = {0: {2: 43, -1: 44}, 1: {2: 44, 1: 44}, 2: {2: 44}}[i].get(k, 0)
                rows.append(
                    dict(
                        fixture="phase",
                        n=512,
                        noise="clean",
                        split=split,
                        trial=i,
                        strength=float(split == "alternative"),
                        designated_lag=2,
                        lag=k,
                        **dict.fromkeys(METHODS, score),
                        welch_msc=0.3,
                        gain_bits=-0.1,
                        native_p=0.02,
                        native_holm=0.04,
                    )
                )
    return pd.DataFrame(rows)


def test_blind_selection_is_independent_of_label_and_known_detection():
    raw = mock_raw()
    results, thresholds = evaluate(raw)
    plants = results[(results.method == "xcorr") & (results.split == "alternative")]
    assert list(plants.known) == [True, True, True]
    assert list(plants.blind_exact) == [False, False, True]
    assert list(plants.sole_exact) == [False, False, True]
    assert plants.reported_lag.iloc[0] == -1 and np.isnan(plants.reported_lag.iloc[1])
    native = results[results.method == "drr_native"]
    assert native.alarm.all() and not native.legacy.any()
    assert (
        results.loc[results.method == "welch_msc", ["known", "blind_exact", "reported_lag"]]
        .isna()
        .all()
        .all()
    )
    assert results.loc[results.split == "null_audit", "blind_exact"].isna().all()
    raw.loc[raw.split != "calibration", "designated_lag"] = -1
    changed, threshold2 = evaluate(raw)
    pd.testing.assert_frame_equal(thresholds, threshold2)
    pd.testing.assert_series_equal(results.reported_lag, changed.reported_lag)
    paired = paired_table(results)
    assert (paired.delta == 0).all() and (paired.holm_p == 1).all()
    assert ((paired.lo < 0) & (paired.hi > 0)).all()
    rates = rate_table(results)
    assert (rates["count"] <= rates.trials).all()
    assert (
        rates[(rates.endpoint == "blind_exact") & (rates.method == "xcorr")].iloc[0]["count"] == 1
    )


def test_unique_winner_can_coexist_with_multiple_rejections():
    raw = mock_raw()
    raw.loc[(raw.split == "alternative") & (raw.trial == 0) & (raw.lag == 2), "xcorr"] = 45
    results, _ = evaluate(raw)
    row = results.query("method=='xcorr' and split=='alternative' and trial==0").iloc[0]
    assert row.blind_exact and not row.sole_exact


def test_cutoffs_ignore_evaluation_scores():
    raw = mock_raw()
    _, before = evaluate(raw)
    raw.loc[raw.split != "calibration", list(METHODS) + ["welch_msc"]] = 1e9
    _, after = evaluate(raw)
    pd.testing.assert_frame_equal(before, after)


def test_family_search_pays_for_all_six_lags():
    raw = mock_raw()
    cal = raw.split == "calibration"
    # Null maxima are high away from the prespecified candidate.
    raw.loc[cal, "xcorr"] = [
        100 if k == LAGS[i % 3] else 0 for i, k in zip(raw.loc[cal, "trial"], raw.loc[cal, "lag"])
    ]
    raw.loc[(~cal) & (raw.lag == 2), "xcorr"] = 100
    out, cut = evaluate(raw)
    assert cut.query("method=='xcorr' and rule=='max'").threshold.item() == 100
    assert out.query("method=='xcorr'").known.all()
    assert not out.query("method=='xcorr'").alarm.any()  # threshold ties never reject


def test_parallel_replay_matches_serial(tmp_path, monkeypatch):
    # Linux fork workers inherit the reduced grid; retain the full critical-value resolution.
    import multiprocessing as mp
    import drr_framework.phase_comparison as benchmark

    if mp.get_start_method() != "fork":
        pytest.skip("small-grid parallel fixture uses fork inheritance")
    monkeypatch.setattr(benchmark, "STRATA", (("phase", 512, "clean"),))
    for workers in (1, 2):
        run(
            tmp_path / str(workers),
            calibration=19,
            null_audit=1,
            alternatives=1,
            root=89,
            workers=workers,
        )
    for name in ("scores.csv.gz", "settings.json"):
        assert (tmp_path / "1" / name).read_bytes() == (tmp_path / "2" / name).read_bytes()
