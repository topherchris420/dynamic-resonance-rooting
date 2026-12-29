"""drr-analyze reads the signals, clock and rate from the file when it can."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from csv_suggestion_cases import CASES, table
from drr_framework.csv_analysis import analyze_csv, main, suggest_settings

SAMPLE = Path(__file__).resolve().parents[1] / "data/raw/coupled_oscillator_sample.csv"


@pytest.mark.parametrize("name,text,expected", CASES, ids=[case[0] for case in CASES])
def test_file_reading_rules(tmp_path, name, text, expected):
    path = tmp_path / "recording.csv"
    path.write_text(text, encoding="utf-8")
    found = suggest_settings(path)
    assert found["columns"] == expected["columns"]
    assert found["time_column"] == expected["time_column"]
    assert found["sampling_rate"] == expected["sampling_rate"]
    for column in expected.get("skipped", []):
        assert found["skipped"][column]
    if expected["sampling_rate"] is None:
        assert expected["note"] in found["rate_note"]
    else:
        assert found["rate_note"] is None


@pytest.mark.parametrize("name,text,expected", CASES, ids=[case[0] for case in CASES])
def test_every_suggested_rate_is_accepted_by_the_analysis(tmp_path, name, text, expected):
    if expected["sampling_rate"] is None:
        pytest.skip("no rate is suggested for this file")
    path = tmp_path / "recording.csv"
    path.write_text(text, encoding="utf-8")
    found = suggest_settings(path)
    payload = analyze_csv(
        path,
        columns=found["columns"],
        sampling_rate=found["sampling_rate"],
        time_column=found["time_column"],
        window_size=32,
        n_surrogates=0,
    )
    assert payload["provenance"]["parameters"]["time_column"] == expected["time_column"]


def _run_id(folder: Path) -> str:
    return json.loads((folder / "analysis.json").read_text())["run_id"]


def test_one_argument_matches_the_fully_specified_run_and_keeps_both(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main([str(SAMPLE)]) == 0
    out = capsys.readouterr().out
    assert "dim_0, dim_1, dim_2" in out
    assert "time_seconds, 200 Hz" in out
    assert "dim_0 -> dim_1  lag 2 samples" in out
    first = tmp_path / "drr-results" / SAMPLE.stem
    explicit = tmp_path / "explicit"
    args = [str(SAMPLE), "--columns", "dim_0", "dim_1", "dim_2", "--sampling-rate", "200"]
    assert main(args + ["--time-column", "time_seconds", "--output-dir", str(explicit)]) == 0
    assert "Read from the file" not in capsys.readouterr().out
    assert _run_id(first) == _run_id(explicit)
    # A second look must not overwrite or refuse: both results are kept.
    assert main([str(SAMPLE), "--max-lag", "6"]) == 0
    second = tmp_path / "drr-results" / f"{SAMPLE.stem}-2"
    assert _run_id(second) != _run_id(first)
    assert sorted(p.name for p in first.iterdir()) == ["analysis.json", "report.md"]


def test_missing_clock_asks_for_the_rate_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "no_clock.csv"
    path.write_text(dict((c[0], c[1]) for c in CASES)["milliseconds under a plain name"])
    with pytest.raises(SystemExit) as error:
        main([str(path)])
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert "--sampling-rate" in err and "milliseconds" in err and "usage:" not in err
    assert not (tmp_path / "drr-results").exists()
    # The person's own rate settles it. DRR does not then second-guess the clock.
    assert main([str(path), "--sampling-rate", "100"]) == 0
    saved = json.loads((tmp_path / "drr-results/no_clock/analysis.json").read_text())
    assert saved["provenance"]["parameters"]["time_column"] is None
    assert any("regularity was not checked" in w for w in saved["warnings"])


def test_named_clock_is_trusted_to_be_seconds(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "hourly.csv"
    path.write_text(dict((c[0], c[1]) for c in CASES)["milliseconds under a plain name"])
    assert main([str(path), "--time-column", "time"]) == 0
    saved = json.loads((tmp_path / "drr-results/hourly/analysis.json").read_text())
    assert saved["provenance"]["parameters"]["sampling_rate"] == 0.1
    assert saved["provenance"]["parameters"]["columns"] == ["a", "b"]


def test_too_few_signals_explains_what_was_skipped(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "one.csv"
    path.write_text(table("time_s,a,stuck", lambda i: (i / 10, (i * 7) % 11, 1)))
    with pytest.raises(SystemExit):
        main([str(path)])
    err = capsys.readouterr().err
    assert "two signal columns" in err and "stuck" in err and "never changes" in err


def test_short_recordings_get_a_window_that_fits(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "short.csv"
    path.write_text(table("time_s,a,b", lambda i: (i / 10, (i * 7) % 11, (i * i) % 13), rows=100))
    assert main([str(path)]) == 0
    saved = json.loads((tmp_path / "drr-results/short/analysis.json").read_text())
    assert saved["provenance"]["parameters"]["window_size"] == 64
    # A window the person chose is never replaced.
    with pytest.raises(SystemExit):
        main([str(path), "--window-size", "256"])
    assert "exceeds" in capsys.readouterr().err


def test_a_silent_result_says_how_far_it_searched(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "unrelated.csv"
    path.write_text(
        table(
            "time_s,a,b", lambda i: (i / 100, (i * 7919) % 104729 % 97, (i * 6101) % 7907 % 89), 300
        )
    )
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    if "no edge passed" in out:
        assert "delays up to 4 samples (0.04 s)" in out and "--max-lag" in out
    else:  # pragma: no cover - the fixture is fixed, so this would be a real change
        pytest.fail("The unrelated fixture unexpectedly produced an edge")


def test_semicolon_files_name_the_delimiter(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "semicolon.csv"
    path.write_text(SAMPLE.read_text().replace(",", ";"))
    with pytest.raises(SystemExit):
        main([str(path)])
    assert "separated by ';'" in capsys.readouterr().err


def test_a_lag_at_the_end_of_the_range_warns_that_it_may_be_longer(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main([str(SAMPLE), "--max-lag", "2"]) == 0
    assert "may really be longer" in capsys.readouterr().out
    assert main([str(SAMPLE), "--max-lag", "5"]) == 0
    assert "may really be longer" not in capsys.readouterr().out
