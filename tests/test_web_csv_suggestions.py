"""The browser lab reads a file by the same rules as ``drr-analyze``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from csv_suggestion_cases import CASES, table
from drr_framework.csv_analysis import suggest_settings

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is required")


def node(script: str, payload: object) -> object:
    program = (
        "const DRRCSV = require('./assets/web-demo/csv-analysis.js');"
        "const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));" + script
    )
    run = subprocess.run(
        [NODE, "-e", program],
        cwd=ROOT,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(run.stdout)


def suggest(texts):
    return node(
        "console.log(JSON.stringify(input.map(text => DRRCSV.suggest(DRRCSV.parseCSV(text)))))",
        texts,
    )


def test_browser_and_command_line_read_every_case_the_same_way(tmp_path):
    results = suggest([text for _, text, _ in CASES])
    for (name, text, expected), found in zip(CASES, results):
        assert found["columns"] == expected["columns"], name
        assert found["time_column"] == expected["time_column"], name
        assert found["sampling_rate"] == expected["sampling_rate"], name
        assert found["left_out"] == [], name
        path = tmp_path / "recording.csv"
        path.write_text(text, encoding="utf-8")
        python = suggest_settings(path)
        assert {entry["name"]: entry["reason"] for entry in found["skipped"]} == python["skipped"]
        assert found["rate_note"] == python["rate_note"], name


def test_only_the_first_eight_signals_are_taken_and_the_rest_are_named():
    names = [f"s{i}" for i in range(11)]
    text = table(
        "time_s," + ",".join(names),
        lambda i: [i / 10] + [((i + 3 * k) * (7 + 2 * k)) % (23 + k) for k in range(11)],
    )
    (found,) = suggest([text])
    assert found["columns"] == names[:8]
    assert found["left_out"] == names[8:]


def test_the_test_stays_on_for_the_largest_file():
    """8,192 rows of 8 signals must run with inference on, using fewer copies."""
    result = node(
        """
        const fit = DRRCSV.fitSurrogates;
        const header = ['t', ...Array.from({length: 8}, (_, i) => 's' + i)];
        const records = Array.from({length: 8192}, (_, i) => ({line: i + 2, values: []}));
        const copies = fit(8192, 8, 4);
        const settings = {columns: header.slice(1), time_column: null, sampling_rate: 100,
          window_size: 256, max_lag: 4, n_surrogates: copies, random_state: 42, alpha: 0.05,
          difference: false};
        const work = DRRCSV.validate({header, records}, settings).work;
        console.log(JSON.stringify({copies, work, small: fit(400, 3, 4), tight: fit(8192, 8, 64),
          longest: DRRCSV.longestLag(8192, 8), longestSmall: DRRCSV.longestLag(400, 3)}));
        """,
        None,
    )
    assert 19 <= result["copies"] < 99
    assert result["work"] <= 100_000_000
    assert result["small"] == 99
    # Below 19 copies nothing could pass at 0.05, so the count stops there and the
    # work limit reports the problem instead.
    assert result["tight"] == 19
    assert result["longest"] == 5
    assert result["longestSmall"] == 128
