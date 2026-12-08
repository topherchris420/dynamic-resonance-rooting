"""DRR-WR-001: the paired whitened-versus-lagged study, and the committed record of it."""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from drr_framework.whitened_rooting import (
    DEFAULT_CONFIG,
    METHODS,
    SCHEMA_VERSION,
    evaluate_hypotheses,
    holm,
    integrity_checks,
    mcnemar_exact,
    render_whitened_rooting_report,
    run_study_row,
    run_whitened_rooting_study,
    simulate_lab_window,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results" / "expected" / "whitened_rooting_study.json"
REPORT = ROOT / "results" / "expected" / "whitened_rooting_study.md"
HYPOTHESES = ["H1", "H2", "H3", "H4", "H5", "H6", "H7"]


def test_mcnemar_and_holm():
    assert mcnemar_exact(0, 10) == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact(10, 0) == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact(2, 8) == pytest.approx(2 * sum(comb(10, k) for k in range(3)) / 2**10)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def _lag_correlation(window: np.ndarray, source: int, target: int, lag: int) -> float:
    return float(np.corrcoef(window[:-lag, source], window[lag:, target])[0, 1])


def test_lab_generator_matches_the_browser_design():
    rng = np.random.default_rng(3)
    defaults = {"lag": 2, "rhythm": 1.0, "noise": 0.3}

    uncoupled = [simulate_lab_window(rng, coupling=0.0, **defaults) for _ in range(60)]
    coupled = [simulate_lab_window(rng, coupling=0.5, **defaults) for _ in range(60)]

    assert uncoupled[0].shape == (512, 3)
    assert abs(np.mean([_lag_correlation(w, 0, 1, 2) for w in uncoupled])) < 0.03
    # dim_1 mixes dim_0(t - lag) with its own unit-variance AR(1) at dim_0's spread.
    spread = np.sqrt(1.0**2 / 2 + 1 + 0.3**2)
    expected = 0.5 * spread / np.sqrt(spread**2 + 0.3**2)
    assert np.mean([_lag_correlation(w, 0, 1, 2) for w in coupled]) == pytest.approx(
        expected, abs=0.03
    )
    assert abs(np.mean([_lag_correlation(w, 0, 2, 2) for w in coupled])) < 0.03

    rhythmic = simulate_lab_window(rng, coupling=0.5, lag=2, rhythm=3.0, noise=0.05)
    frequencies = np.fft.rfftfreq(512, d=1 / 100)
    for channel, hertz in ((0, 7.0), (2, 11.0)):
        power = np.abs(np.fft.rfft(rhythmic[:, channel] - rhythmic[:, channel].mean())) ** 2
        assert abs(frequencies[np.argmax(power)] - hertz) < 0.5
    red = simulate_lab_window(rng, coupling=0.5, lag=2, rhythm=0.0, noise=0.3)
    assert _lag_correlation(red, 0, 0, 1) > 0.6


def _tiny_config() -> dict:
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    config["n_samples"] = 256
    config["n_surrogates"] = 19
    for section in config["sections"].values():
        section["n_trials"] = 4
    return config


def test_small_study_is_deterministic_and_renders():
    first = run_whitened_rooting_study(_tiny_config(), workers=1)
    second = run_whitened_rooting_study(_tiny_config(), workers=2)

    assert first == second
    assert first["schema_version"] == SCHEMA_VERSION
    assert [len(first["sections"][name]) for name in ("size", "memory", "power", "lab")] == [
        8,
        5,
        4,
        6,
    ]
    assert [h["id"] for h in first["hypotheses"]] == HYPOTHESES
    assert {h["outcome"] for h in first["hypotheses"]} <= {"supported", "not_supported"}
    for row in first["sections"]["memory"]:
        assert set(row["methods"]) == set(METHODS)
        for method in METHODS:
            assert row["methods"][method]["exact"]["trials"] == 4
    report = render_whitened_rooting_report(first)
    for heading in ("## Size", "## Memory", "## Power", "## Lab presets", "## Preregistered"):
        assert heading in report
    for hypothesis in HYPOTHESES:
        assert f"| {hypothesis} |" in report
    assert "pilot" in report and "20261208" in report
    for line in report.splitlines():
        if line.startswith("| ") and not line.startswith("| ---"):
            assert not line[2].isdigit(), line


def _artifact() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_committed_study_is_complete_and_matches_its_report():
    artifact = _artifact()

    assert artifact["schema_version"] == SCHEMA_VERSION
    assert artifact["config"] == DEFAULT_CONFIG
    assert all(artifact["checks"].values()), artifact["checks"]
    assert REPORT.read_text(encoding="utf-8") == render_whitened_rooting_report(artifact)


def test_committed_hypotheses_follow_from_committed_rows():
    """An outcome cannot be edited by hand without the rows disagreeing."""
    artifact = _artifact()

    assert artifact["hypotheses"] == evaluate_hypotheses(artifact)
    assert artifact["checks"] == integrity_checks(artifact)
    for rows in artifact["sections"].values():
        for row in rows:
            for method in METHODS:
                record = row["methods"][method]
                for event, trials in record["events"].items():
                    assert record[event]["count"] == len(trials), (row["id"], method, event)
            for event, paired in row["paired"].items():
                whitened = set(row["methods"]["whitened_correlation"]["events"][event])
                lagged = set(row["methods"]["lagged_correlation"]["events"][event])
                assert paired["b"] == len(whitened - lagged)
                assert paired["c"] == len(lagged - whitened)
                assert paired["p_value"] == mcnemar_exact(paired["b"], paired["c"])


@pytest.mark.parametrize("section", ["size", "memory", "power", "lab"])
def test_committed_rows_replay_on_a_prefix(section):
    """Rerun the first trials of one committed row per section and compare exactly."""
    artifact = _artifact()
    row_index = len(artifact["sections"][section]) - 1
    committed = artifact["sections"][section][row_index]

    fresh = run_study_row(artifact["config"], section, row_index, n_trials=3)

    for method in METHODS:
        for event, trials in committed["methods"][method]["events"].items():
            expected = [trial for trial in trials if trial < 3]
            assert fresh["methods"][method]["events"][event] == expected, (method, event)
