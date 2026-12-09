import copy

import numpy as np
import pandas as pd
import pytest

from drr_framework.finance.alpha_validation import (
    FACTORS,
    base_scores,
    decay_state,
    evaluate_records,
    forecast_record,
    peer_score,
    rank_ic,
    six_factor_alpha,
    target_weights,
)
from scripts.run_alpha_validation import forward, history_digest, INDUSTRY, FIVE, MOM


def random_panel():
    dates = pd.period_range("1990-01", periods=190, freq="M")
    return pd.DataFrame(
        np.random.default_rng(830).normal(0.005, 0.045, (190, 30)),
        index=dates,
        columns=[f"asset_{i}" for i in range(30)],
    )


def test_future_mutation_cannot_change_selection_scores_weights_or_regime():
    panel = random_panel()
    month = panel.index[-4]
    cutoff = month - 4
    expected = forecast_record(panel.loc[:cutoff], month)
    panel.loc[cutoff + 1 :] = -0.9
    assert forecast_record(panel, month) == expected
    assert all(np.isclose(sum(w), 1.0) for w in expected["weights"].values())
    assert sum(np.asarray(expected["weights"]["adaptive"]) > 0) == 6
    assert expected["information_through"] == str(cutoff)
    with pytest.raises(KeyError):
        forecast_record(panel.drop(index=cutoff - 12), month)


def test_planted_signed_lag_and_constant_null():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(120, 4))
    x[4:, 3] = -x[:-4, 0]
    x[-1, 0] = 4
    assert peer_score(x, 3) < -0.8
    assert peer_score(np.ones((120, 4)), 0) == 0
    scores, _ = base_scores(np.zeros((120, 30)))
    assert all(np.allclose(v, 0) for v in scores.values())
    assert rank_ic([0, 0], [1, -1]) == 0
    with pytest.raises(ValueError):
        rank_ic([1, np.nan], [1, 0])


def test_decay_flag_downgrades_after_sign_reversal_and_keeps_stable_signal():
    reversed_signal = decay_state(np.r_[np.full(12, 0.3), np.full(12, -0.25)])
    assert reversed_signal["decay_flag"] and not reversed_signal["mix_whitened"]
    stable_signal = decay_state(np.full(24, 0.05))
    assert not stable_signal["decay_flag"] and stable_signal["mix_whitened"]
    assert not decay_state(np.zeros(24))["mix_whitened"]
    with pytest.raises(ValueError):
        decay_state(np.ones(23))


def test_factor_exposure_attribution_and_cost_units():
    pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(117)
    factors = pd.DataFrame(rng.normal(0.01, 0.03, (120, 6)), columns=FACTORS)
    net_excess = factors.to_numpy() @ np.linspace(0.1, 0.6, 6) - 0.001
    result = six_factor_alpha(net_excess, factors)
    assert result["annual_alpha"] == pytest.approx(-0.012)
    np.testing.assert_allclose(result["ci95"], [-0.012, -0.012], atol=1e-12)


def test_reject_mismatched_order_or_stored_weights():
    panel = random_panel()
    months = panel.index[-24:]
    scores = np.arange(30)
    weights = target_weights(scores)
    records = [
        dict(
            month=str(m),
            industries=list(panel.columns),
            scores={"momentum": scores},
            weights={"momentum": weights.copy()},
        )
        for m in months
    ]
    factors = pd.DataFrame(0.0, index=months, columns=FACTORS + ["RF"])
    bad = copy.deepcopy(records)
    bad[-1]["industries"].reverse()
    with pytest.raises(ValueError, match="order"):
        evaluate_records(bad, panel, factors)
    records[-1]["weights"]["momentum"][:] = 0
    with pytest.raises(ValueError, match="weights"):
        evaluate_records(records, panel, factors)


def test_empty_forward_ledger_never_reports_success(tmp_path):
    dummy = random_panel()
    state = forward(tmp_path, {INDUSTRY: dummy, FIVE: dummy, MOM: dummy})
    assert not state["verified_receipts"] and "results" not in state
    assert state["status"] in ("PENDING", "INCOMPLETE")


def test_first_public_receipt_authenticates_original_and_rejects_modified_weights():
    import json
    from pathlib import Path
    import shutil
    import subprocess

    from scripts.run_alpha_validation import STUDY, check_receipt

    ca = Path("/etc/ssl/certs/ca-certificates.crt")
    if not shutil.which("openssl") or not ca.is_file():
        pytest.skip("This integration test uses OpenSSL and a system trust bundle")
    record = json.loads((STUDY / "forecasts" / "2027-01.json").read_text())
    assert check_receipt(record, ca).isoformat() == "2026-12-08T21:41:38+00:00"
    record["forecast"]["weights"]["adaptive"][0] += 0.01
    with pytest.raises(subprocess.CalledProcessError):
        check_receipt(record, ca)
