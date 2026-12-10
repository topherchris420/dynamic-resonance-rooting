import hashlib
import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from drr_framework.finance import perp_alpha as pa
from drr_framework.finance.eprocess import betting_eprocess
from drr_framework.finance.forward_evidence import bounded_evidence, moment_evidence
from scripts import issue_perp_alpha as issuer

SD = 0.2 / np.sqrt(365)


def test_rare_crash_null_defeats_even_a_no_observed_violation_guard():
    p = Fraction(1, 100)
    win = p / (1 - p)
    assert -p + (1 - p) * win == 0
    assert (1 - p) * (1 + 4 * win) == Fraction(103, 100)
    t = int(np.ceil(np.log(20) / np.log1p(4 * float(win))))
    assert (1 - float(p)) ** t > 0.46
    wins = np.full(250, float(win))
    assert betting_eprocess(wins, SD).crossed_at is not None
    diagnostic = bounded_evidence(wins, SD, max_loss=0.25)
    assert diagnostic.status == "UNVERIFIED_LOSS_BOUND"
    assert diagnostic.summary()["diagnostic_crossed_at_period"] is not None
    assert diagnostic.crossed_at is None and diagnostic.summary()["final_e_value"] is None


@pytest.mark.parametrize("crash", [0, 50, 249])
def test_breach_anywhere_invalidates_entire_grade(crash):
    x = np.full(250, 0.03)
    x[crash] = -0.251
    evidence = bounded_evidence(x, SD, max_loss=0.25, support_guaranteed=True)
    report = evidence.summary()
    assert evidence.status == "LOSS_BOUND_VIOLATED"
    assert evidence.crossed_at is None and report["max_e_value"] is None
    assert report["first_violation_period"] == crash + 1 and report["bound_violations"] == 1
    assert len(evidence.log_path) == crash + 1


def test_boundary_zero_absorbs_only_its_component_and_mixture_matches_hand_calculation():
    x = [-0.25, 0.02]
    process = bounded_evidence(x, SD, max_loss=0.25, support_guaranteed=True)
    # The plugin starts at zero and stays there after a loss. The 4x account is wiped out.
    fractions = np.array([0.5, 1, 2, 3, 4])
    terminal = 0.5 + 0.1 * sum((1 - 0.25 * fractions) * (1 + 0.02 * fractions))
    assert process.status == "PENDING"
    assert process.summary()["bound_violations"] == 0
    assert np.exp(process.log_path[-1]) == pytest.approx(terminal)


def test_wider_loss_support_caps_every_bet_and_preserves_original_mean_target():
    p = 0.01
    terminal = []
    for x in ([-1.0], [1 / 99]):
        report = bounded_evidence(x, SD, max_loss=1, support_guaranteed=True)
        terminal.append(np.exp(report.log_path[-1]))
    assert terminal[0] == pytest.approx(0.55)
    assert np.dot([p, 1 - p], terminal) == pytest.approx(1)
    x = np.full(400, 0.01)
    assert (
        bounded_evidence(x, SD, max_loss=1, support_guaranteed=True).status
        == "SIGNIFICANT_NET_PROFIT"
    )


def test_moment_process_handles_skewed_null_and_arbitrarily_large_losses():
    m = 1 / 99
    down, up = [np.exp(moment_evidence([r], second_moment=m).log_path[-1]) for r in (-1, 1 / 99)]
    assert down > 0 and 0.01 * down + 0.99 * up <= 1
    report = moment_evidence([-1e200, 1e200], second_moment=m)
    assert np.isfinite(report.log_path).all() and report.log_path[1] < 0
    assert moment_evidence(np.full(200, 0.01), second_moment=0.0001).crossed_at is not None


def test_prefixes_and_empty_record():
    x = np.random.default_rng(35).uniform(-0.1, 0.1, 120)
    for fn in (
        lambda r: bounded_evidence(r, SD, max_loss=0.25, support_guaranteed=True),
        lambda r: moment_evidence(r, second_moment=0.01),
    ):
        np.testing.assert_allclose(fn(x[:50]).log_path, fn(x).log_path[:51])
        assert fn([]).summary()["final_e_value"] == 1 and fn([]).crossed_at is None
    np.testing.assert_allclose(
        np.exp(bounded_evidence(x, SD, max_loss=0.25, support_guaranteed=True).log_path),
        betting_eprocess(x, SD).path,
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, 0.0])
def test_invalid_model_inputs(bad):
    with pytest.raises(ValueError):
        bounded_evidence([], SD, max_loss=bad)
    with pytest.raises(ValueError):
        bounded_evidence([], bad, max_loss=1)
    with pytest.raises(ValueError):
        moment_evidence([], second_moment=bad)
    with pytest.raises(ValueError):
        moment_evidence([], second_moment=1, fraction=bad)


@pytest.mark.parametrize("x", [[np.nan], [np.inf], [[0.1]]])
def test_invalid_returns(x):
    with pytest.raises(ValueError):
        bounded_evidence(x, SD, max_loss=1)
    with pytest.raises(ValueError):
        moment_evidence(x, second_moment=1)


@pytest.mark.parametrize("last_return", [0.03, -0.30, -1.0])
def test_real_grader_never_promotes_unjustified_crossing(tmp_path, monkeypatch, last_return):
    # One initial signed target, then let the real ledger drift. Only receipt and I/O are stubbed.
    days = pd.date_range("2027-01-01", periods=151)
    returns = np.full(150, 0.03)
    returns[-1] = last_return
    close = np.r_[1.0, np.cumprod(1 + returns)][:, None]
    panel = pa.Panel(
        days, ("A",), close, np.ones_like(close), np.zeros_like(close), np.zeros_like(close)
    )
    monkeypatch.setattr(issuer, "forward_days", lambda: days[1:])
    monkeypatch.setattr(pa, "load_panel", lambda p: panel)
    monkeypatch.setattr(issuer, "check_receipt", lambda *args: None)
    day = str(days[1].date())
    (tmp_path / (day + ".json")).write_text(
        json.dumps({"forecast": {"holding_day": day, "symbols": ["A"], "weights": [1.0]}})
    )
    if last_return == -1.0:
        with pytest.raises(ValueError, match="Book wiped out"):
            issuer.grade(tmp_path, tmp_path)
        return
    crash = last_return < -0.25
    result = issuer.grade(tmp_path, tmp_path)
    assert result["status"] == ("LOSS_BOUND_VIOLATED" if crash else "UNVERIFIED_LOSS_BOUND")
    assert result["eprocess"]["diagnostic_crossed_at_period"] is not None
    assert result["eprocess"]["crossed_at_period"] is None
    assert result["eprocess"]["final_e_value"] is None
    assert result["eprocess"]["first_violation_period"] == (150 if crash else None)


def test_registered_method_files_match_sealed_holdout_manifest():
    sealed = json.loads((issuer.ROOT / "results/expected/perp_alpha/holdout.json").read_text())
    for filename, expected in sealed["method"]["files"].items():
        assert hashlib.sha256((issuer.ROOT / filename).read_bytes()).hexdigest() == expected


def test_total_ruin_is_absorbing_and_summary_is_json_safe():
    # With max_loss=2 all five fixed accounts cap at 0.5, as does the plugin after a gain.
    result = bounded_evidence([0.5, -2.0, 5.0], SD, max_loss=2, support_guaranteed=True)
    assert np.isneginf(result.log_path[-2:]).all()
    assert result.summary()["final_e_value"] == 0
    json.dumps(result.summary(), allow_nan=False)


def test_comparison_is_seeded_and_only_runs_eligible_methods():
    from scripts.compare_forward_evidence import compare

    report = compare(replicates=3, horizon=80, seed=123)
    assert report == compare(replicates=3, horizon=80, seed=123)
    for row in report["rows"]:
        if row["law"] == "student_t3":
            assert set(row["methods"]) == {"moment", "double_moment"}
        for result in row["methods"].values():
            assert result["rate"] == result["crossings"] / 3
