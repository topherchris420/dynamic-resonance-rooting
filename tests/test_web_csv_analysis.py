"""Offline numerical and contract tests of the local browser CSV adapter."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "assets/web-demo/drr-engine.js"
ADAPTER = ROOT / "assets/web-demo/csv-analysis.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def node(script, payload):
    code = (
        f"const CSV = require({json.dumps(str(ADAPTER))});\n"
        f"const DRR = require({json.dumps(str(ENGINE))});\n"
        "const x = JSON.parse(require('fs').readFileSync(0,'utf8'));\n"
        "(async()=>{\n" + script + "\n})().catch(e=>{console.error(e);process.exit(1)});"
    )
    result = subprocess.run(
        [NODE, "-e", code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    return json.loads(result.stdout)


def fixture(n=301):
    rng = np.random.default_rng(2026)
    t = np.arange(n) / 100
    a = rng.normal(size=n) + np.sin(2 * np.pi * 7 * t)
    b = np.roll(a, 3) * -0.7 + rng.normal(size=n) * 0.2
    c = np.sin(2 * np.pi * 11 * t) + rng.normal(size=n) * 0.1
    values = np.column_stack([a, b, c])
    text = (
        "t,a,b,c,unused\n"
        + "\n".join(",".join(map(str, [t[i], *values[i], "not numeric"])) for i in range(n))
        + "\n"
    )
    p = dict(
        columns=["a", "b", "c"],
        time_column="t",
        sampling_rate=100,
        window_size=128,
        max_lag=5,
        n_surrogates=0,
        random_state=42,
        alpha=0.05,
        difference=False,
    )
    return text, values, p


RUN = """
const data = await CSV.loadBytes(new TextEncoder().encode(x.text).buffer);
const result = await CSV.analyze(data,x.settings);
console.log(JSON.stringify(result));
"""


@pytest.mark.parametrize("n", [31, 32, 63, 128, 255, 301, 1024, 4093, 8191, 8192])
def test_exact_complex_fft(n):
    rng = np.random.default_rng(n)
    real, imag = rng.normal(size=(2, n))
    actual = node(
        "const r=Float64Array.from(x.r),i=Float64Array.from(x.i);CSV.fftExact(r,i);"
        "console.log(JSON.stringify({r:Array.from(r),i:Array.from(i)}))",
        {"r": real.tolist(), "i": imag.tolist()},
    )
    expected = np.fft.fft(real + 1j * imag)
    np.testing.assert_allclose(
        np.array(actual["r"]) + 1j * np.array(actual["i"]), expected, rtol=2e-11, atol=2e-10
    )


@pytest.mark.parametrize("difference", [False, True])
def test_full_record_spectrum_and_lag_matrix(difference):
    text, values, p = fixture()
    p["difference"] = difference
    output = node(RUN, {"text": text, "settings": p})
    result = output["payload"]
    if difference:
        values = np.diff(values, axis=0)
    n, k = values.shape
    assert result["provenance"]["input_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert result["provenance"]["analyzed_rows"] == n
    assert result["provenance"]["sampling_regularity"] == "validated"
    for i, ch in enumerate(result["channels"]):
        expected = np.abs(np.fft.rfft(values[:, i] - values[:, i].mean()))
        np.testing.assert_allclose(ch["spectrum"]["spectrum"], expected, atol=2e-10)
        np.testing.assert_allclose(ch["spectrum"]["frequency_axis"], np.fft.rfftfreq(n, 0.01))
        peaks, _ = find_peaks(expected, height=expected.max() * 0.1)
        peaks = peaks[np.argsort(expected[peaks])[::-1]]
        np.testing.assert_allclose(ch["spectrum"]["dominant_freq"], peaks * 100 / n)
        assert 0 <= ch["depth"]["resonance_depth"] <= 1
        assert len(output["plots"][i]["bins"]) <= 320
        assert output["plots"][i]["min"] == values[:, i].min()
        assert output["plots"][i]["max"] == values[:, i].max()
    scores = np.zeros((k, k))
    lags = np.ones((k, k), dtype=int)
    np.fill_diagonal(lags, 0)
    for s in range(k):
        for d in range(k):
            if s == d:
                continue
            for lag in range(1, p["max_lag"] + 1):
                score = abs(np.corrcoef(values[:-lag, s], values[lag:, d])[0, 1])
                if score > scores[s, d]:
                    scores[s, d], lags[s, d] = score, lag
    np.testing.assert_allclose(result["rooting"]["score_matrix"], scores, atol=1e-12)
    np.testing.assert_array_equal(result["rooting"]["effective_lag"], lags)
    assert lags[0, 1] == 3
    assert result["rooting"]["minimum_attainable_p_value"] is None
    assert result["rooting"]["p_values"][0][1] is None
    assert result["rooting"]["significant_edges"] == []


def test_deterministic_engine_replay():
    text, _, p = fixture()
    p["n_surrogates"] = 99
    result = node(
        """
const d=await CSV.loadBytes(new TextEncoder().encode(x.text).buffer);
const a=await CSV.analyze(d,x.settings),b=await CSV.analyze(d,x.settings);
const cols=x.settings.columns.map(c=>d.records.map(r=>Number(r.values[d.header.indexOf(c)])));
const raw=DRR.rooting(cols,{maxLag:x.settings.max_lag,nSurrogates:x.settings.n_surrogates,seed:x.settings.random_state,alpha:x.settings.alpha});
const depths=cols.map((c,i)=>DRR.depth(c,x.settings.window_size,x.settings.sampling_rate,a.payload.channels[i].spectrum.dominant_freq));
console.log(JSON.stringify({a:a.payload,b:b.payload,adjusted:Array.from(raw.adjusted_p_values),depths}));
""",
        {"text": text, "settings": p},
    )
    a = result["a"]
    assert a == result["b"]
    assert len(a["run_id"]) == 64
    assert a["provenance"]["parameters"]["circular_sampler"] == "uniform"
    assert a["rooting"]["minimum_attainable_p_value"] == 0.01
    np.testing.assert_array_equal(
        np.array(a["rooting"]["adjusted_p_values"]).ravel(), result["adjusted"]
    )
    assert [ch["depth"] for ch in a["channels"]] == result["depths"]
    assert all(v >= 0.01 for row in a["rooting"]["p_values"] for v in row)
    assert np.all(np.array(a["rooting"]["adjusted_p_values"]) >= np.array(a["rooting"]["p_values"]))
    assert "raw_samples" not in a and "filename" not in a["provenance"]


def offset_fixture(n=301):
    """Independent, representable fluctuations on a numerically difficult baseline."""
    rng = np.random.default_rng(57)
    values = 1e20 + rng.normal(size=(n, 2)) * 1e5
    _, _, settings = fixture(n)
    settings.update(columns=["a", "b"], time_column=None, max_lag=4)
    return values, settings


def csv_pair(values):
    return "a,b\n" + "\n".join(",".join(map(str, row)) for row in values) + "\n"


REJECT_OR_RUN = """
try {
  const d=await CSV.loadBytes(new TextEncoder().encode(x.text).buffer);
  await CSV.analyze(d,x.settings);
  console.log(JSON.stringify('accepted'));
} catch(e) {console.log(JSON.stringify(e.message));}
"""


def test_large_offset_is_rejected_before_it_can_masquerade_as_correlation():
    values, settings = offset_fixture()
    # The unchanged engine's naive means produce about .94 instead of .10 here.
    # The adapter must abstain rather than publish these misleading scores.
    raw = node(
        "console.log(JSON.stringify(Array.from(DRR.laggedCorrelationScores("
        "x.values.map(c=>Float64Array.from(c)),4).scores)));",
        {"values": values.T.tolist()},
    )
    assert raw[1] > 0.9
    outcome = node(REJECT_OR_RUN, {"text": csv_pair(values), "settings": settings})
    assert "Center columns before analysis" in outcome


@pytest.mark.parametrize("difference", [False, True])
def test_explicit_centering_or_differencing_restores_offset_signal_accuracy(difference):
    values, settings = offset_fixture()
    settings["difference"] = difference
    # Centering is performed explicitly in the input data, never by the adapter.
    submitted = values if difference else values - values[0]
    analyzed = np.diff(values, axis=0) if difference else submitted
    result = node(RUN, {"text": csv_pair(submitted), "settings": settings})["payload"]
    for source, target in [(0, 1), (1, 0)]:
        expected = max(
            abs(np.corrcoef(analyzed[:-lag, source], analyzed[lag:, target])[0, 1])
            for lag in range(1, settings["max_lag"] + 1)
        )
        assert result["rooting"]["score_matrix"][source][target] == pytest.approx(
            expected, abs=1e-12
        )
    assert result["provenance"]["versions"]["adapter"] == "browser-csv-1.1.0"
    assert result["provenance"]["parameters"]["difference"] == difference


def test_conditioning_guard_checks_lag_slices_when_outliers_mask_full_series():
    values, settings = offset_fixture()
    values[-1, 0] = 0
    values[0, 1] = 0
    outcome = node(REJECT_OR_RUN, {"text": csv_pair(values), "settings": settings})
    assert "Center columns before analysis" in outcome


def test_conditioning_guard_covers_unobserved_circular_slices():
    values, settings = offset_fixture(64)
    # Every observed lag slice and both persistence windows contain an outlier;
    # a circular shift can expose 62 large-offset observations without either.
    values[31:33] = 0
    settings.update(window_size=64, max_lag=2)
    assert node(REJECT_OR_RUN, {"text": csv_pair(values), "settings": settings}) == "accepted"
    settings["n_surrogates"] = 1
    outcome = node(REJECT_OR_RUN, {"text": csv_pair(values), "settings": settings})
    assert "Center columns before analysis" in outcome
    centered = values - values[0]
    assert node(REJECT_OR_RUN, {"text": csv_pair(centered), "settings": settings}) == "accepted"


@pytest.mark.parametrize(
    "change,match",
    [
        ({"columns": ["a"]}, "2 to 8"),
        ({"columns": ["a", "a"]}, "distinct"),
        ({"time_column": "a"}, "distinct"),
        ({"sampling_rate": 0}, "Sampling rate"),
        ({"sampling_rate": 99}, "uniformly"),
        ({"window_size": 300}, "power of two"),
        ({"window_size": 512}, "Depth window"),
        ({"max_lag": 0}, "Maximum lag"),
        ({"max_lag": 129, "n_surrogates": 99}, "Maximum lag"),
        ({"max_lag": 64, "n_surrogates": 999}, "Work estimate"),
        ({"alpha": 1}, "Alpha"),
        ({"n_surrogates": -1}, "Surrogate count"),
        ({"random_state": 4294967296}, "Seed"),
    ],
)
def test_reject_settings(change, match):
    text, _, p = fixture()
    p.update(change)
    outcome = node(
        """
try {const d=await CSV.loadBytes(new TextEncoder().encode(x.text).buffer);await CSV.analyze(d,x.settings);console.log(JSON.stringify('accepted'));}
catch(e){console.log(JSON.stringify(e.message));}
""",
        {"text": text, "settings": p},
    )
    assert match in outcome


@pytest.mark.parametrize(
    "mode,match",
    [
        ("duplicate", "unique"),
        ("empty", "nonempty"),
        ("malformed", "quoting"),
        ("short", "32 observations"),
        ("ragged", "wrong number"),
        ("blank", "finite decimal"),
        ("infinite", "finite decimal"),
        ("hex", "finite decimal"),
        ("constant", "constant"),
        ("irregular", "uniformly"),
        ("oversize", "8192"),
        ("invalid_utf8", "valid UTF-8"),
    ],
)
def test_reject_data(mode, match):
    text, _, p = fixture(64)
    p["window_size"] = 32
    lines = text.splitlines()
    parts = lines[1].split(",")
    if mode == "duplicate":
        lines[0] = "t,a,a,c,unused"
    elif mode == "empty":
        lines[0] = "t,,b,c,unused"
    elif mode == "malformed":
        lines[1] += '"'
    elif mode == "short":
        lines = lines[:30]
    elif mode == "ragged":
        lines[1] = ",".join(parts[:-1])
    elif mode in ("blank", "infinite", "hex", "irregular"):
        if mode == "irregular":
            lines[2] = lines[2].replace("0.01,", "0,", 1)
        else:
            parts[1] = {"blank": "", "infinite": "Infinity", "hex": "0x10"}[mode]
            lines[1] = ",".join(parts)
    elif mode == "constant":
        lines = [lines[0]] + [
            ",".join([r.split(",")[0], "2", *r.split(",")[2:]]) for r in lines[1:]
        ]
    elif mode == "oversize":
        lines = [lines[0]] + [lines[1]] * 8193
    outcome = node(
        """
try {const bytes=x.mode==='invalid_utf8'?Uint8Array.from([255,254]).buffer:new TextEncoder().encode(x.text).buffer;
const d=await CSV.loadBytes(bytes);await CSV.analyze(d,x.settings);console.log(JSON.stringify('accepted'));}
catch(e){console.log(JSON.stringify(e.message));}
""",
        {"text": "\n".join(lines) + "\n", "settings": p, "mode": mode},
    )
    assert match in outcome


def test_quoted_headers_bom_crlf_and_unselected_multiline():
    text = '\ufeff"a, name","b""quoted",unused\r\n' + "\r\n".join(
        f'{i},{i*i},"notes\r\nmore notes"' for i in range(32)
    )
    result = node(
        """
const d=await CSV.loadBytes(new TextEncoder().encode(x.text).buffer);
console.log(JSON.stringify({header:d.header,rows:d.records.length,sha:d.sha}));
""",
        {"text": text},
    )
    assert result == {
        "header": ["a, name", 'b"quoted', "unused"],
        "rows": 32,
        "sha": hashlib.sha256(text.encode()).hexdigest(),
    }


def test_engine_provenance_matches_source():
    raw = ENGINE.read_bytes()
    git_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    actual = node("console.log(JSON.stringify(CSV.ENGINE));", {})
    assert git_blob == actual


def test_python_csv_contract_when_installed(tmp_path):
    """CI checks the actual Python API; local fixture has only NumPy/SciPy."""
    module = pytest.importorskip("drr_framework.csv_analysis")
    text, _, p = fixture()
    path = tmp_path / "data.csv"
    path.write_text(text, encoding="utf-8")
    expected = module.analyze_csv(path, **p)
    actual = node(RUN, {"text": text, "settings": p})["payload"]
    for channel in actual["channels"]:
        py = expected["channels"][channel["name"]]
        assert channel["dominant_frequency_hz"] == pytest.approx(py["dominant_frequency_hz"])
        assert channel["depth"]["resonance_depth"] == pytest.approx(
            py["depth"]["resonance_depth"], abs=1e-9
        )
        assert channel["depth"]["target_frequency"] == pytest.approx(
            py["depth"]["target_frequency_hz"], abs=1e-9
        )
        assert channel["depth"]["components"] == pytest.approx(py["depth"]["components"], abs=1e-9)
    np.testing.assert_allclose(
        actual["rooting"]["score_matrix"], expected["rooting"]["score_matrix"], atol=1e-12
    )
    np.testing.assert_array_equal(
        actual["rooting"]["effective_lag"], expected["rooting"]["effective_lag"]
    )


def test_no_time_and_low_surrogate_count_are_explicit():
    text, _, p = fixture()
    p.update(time_column=None, n_surrogates=3)
    result = node(RUN, {"text": text, "settings": p})["payload"]
    assert result["provenance"]["sampling_regularity"] == "unchecked"
    assert result["rooting"]["minimum_attainable_p_value"] == 0.25
    assert any("Too few surrogate draws" in w for w in result["warnings"])
    assert any("regularity was not checked" in w for w in result["warnings"])


def test_byte_limit_precedes_decoding():
    result = node(
        "try {await CSV.loadBytes(new ArrayBuffer(CSV.LIMITS.bytes+1));}"
        "catch(e){console.log(JSON.stringify(e.message));}",
        {},
    )
    assert "2 MiB" in result


def test_page_and_worker_response_policies():
    headers = json.loads((ROOT / "vercel.json").read_text())["headers"]
    policies = {
        entry["source"]: next(
            h["value"] for h in entry["headers"] if h["key"] == "Content-Security-Policy"
        )
        for entry in headers
    }
    assert set(policies) == {"/assets/web-demo/csv-lab.html", "/assets/web-demo/csv-worker.js"}
    assert all("connect-src 'none'" in value for value in policies.values())
    assert "frame-ancestors 'none'" in policies["/assets/web-demo/csv-lab.html"]


def assert_timeline_matches(actual, expected):
    assert actual.keys() == expected.keys()
    assert actual["inference_available"] is expected["inference_available"] is False
    assert actual["trailing_samples"] == expected["trailing_samples"]
    assert len(actual["windows"]) == len(expected["windows"])
    for row, reference in zip(actual["windows"], expected["windows"]):
        assert row.keys() == reference.keys()
        for key, value in reference.items():
            if key == "strongest_pair" and value:
                assert row[key].keys() == value.keys()
                for field in ("source", "target", "lag"):
                    assert row[key][field] == value[field]
                for field in ("score", "lag_seconds"):
                    assert row[key][field] == pytest.approx(value[field], abs=1e-12)
            elif isinstance(value, (dict, float)):
                assert row[key] == pytest.approx(value, abs=1e-12)
            else:
                assert row[key] == value


@pytest.mark.parametrize("difference,time_column", [(False, "t"), (True, "t"), (True, None)])
def test_timeline_matches_descriptive_python(tmp_path, difference, time_column):
    from drr_framework.csv_analysis import analyze_csv

    _, values, p = fixture()
    path = tmp_path / "signals.csv"
    times = 10 + np.arange(len(values)) / 100
    np.savetxt(path, np.column_stack([times, values]), delimiter=",", header="t,a,b,c", comments="")
    p.update(
        difference=difference, time_column=time_column, timeline_step=37, columns=["c", "b", "a"]
    )
    actual = node(RUN, {"text": path.read_text(), "settings": p})["payload"]
    assert_timeline_matches(actual["timeline"], analyze_csv(path, **p)["timeline"])


def test_timeline_gaps_ties_and_future_independence(tmp_path):
    from drr_framework.csv_analysis import analyze_csv

    a, b = np.random.default_rng(91).normal(size=(2, 64))
    left = np.column_stack([a, np.r_[0, 0, a[:-2]]])
    right = np.column_stack([np.r_[0, 0, 0, b[:-3]], b])
    zero = np.zeros_like(left)
    zero[10:12, 0] = zero[40:42, 1] = [1, -1]
    data = np.vstack(
        [left, np.column_stack([a, a]), right, np.column_stack([a, np.ones(64)]), left, zero, right]
    )
    p = dict(
        columns=["a", "b"],
        time_column=None,
        sampling_rate=100,
        window_size=64,
        timeline_step=64,
        max_lag=4,
        n_surrogates=0,
        random_state=42,
        alpha=0.05,
        difference=False,
    )
    path = tmp_path / "switch.csv"
    path.write_text(csv_pair(data))
    actual = node(RUN, {"text": csv_pair(data), "settings": p})["payload"]["timeline"]
    assert_timeline_matches(actual, analyze_csv(path, **p)["timeline"])
    rows = actual["windows"]
    assert [row["status"] for row in rows] == [
        "scored",
        "tied",
        "scored",
        "constant_channel",
        "scored",
        "no_score",
        "scored",
    ]
    assert rows[1]["strongest_pair"] is None and rows[2]["topology_drift"] is not None
    assert all(rows[i]["root_migration"] is None for i in (3, 4, 5, 6))
    data[-64:] = left
    after = node(RUN, {"text": csv_pair(data), "settings": p})["payload"]["timeline"]["windows"]
    assert rows[:-1] == after[:-1] and rows[-1] != after[-1]


def test_timeline_replay_and_whole_record_isolation():
    text, _, p = fixture()
    p.update(n_surrogates=19)
    default = node(RUN, {"text": text, "settings": p})["payload"]
    assert "timeline" not in default and "timeline_step" not in default["provenance"]["parameters"]
    p.update(timeline_step=32)
    run = node(RUN, {"text": text, "settings": p})["payload"]
    assert run == node(RUN, {"text": text, "settings": p})["payload"]
    assert run["rooting"] == default["rooting"] and run["channels"] == default["channels"]
    assert run["rooting"]["inference_available"] and not run["timeline"]["inference_available"]
    assert any("No window-level significance" in w for w in run["warnings"])
    assert run["provenance"]["parameters"]["timeline_step"] == 32
    assert run["provenance"]["work_estimate"] == (301 * 20 + 6 * 128) * 5 * 27
    p.update(timeline_step=33)
    other = node(RUN, {"text": text, "settings": p})["payload"]
    assert len({default["run_id"], run["run_id"], other["run_id"]}) == 3


@pytest.mark.parametrize("step", [0, -1, True, 1.5, 129, None, "32"])
def test_timeline_rejects_invalid_step(step):
    text, _, p = fixture()
    p.update(timeline_step=step)
    assert "Timeline step" in node(REJECT_OR_RUN, {"text": text, "settings": p})


def test_timeline_limits_are_enforced_before_scoring():
    text, _, p = fixture(1014)
    p.update(timeline_step=1)
    assert "512 windows" in node(REJECT_OR_RUN, {"text": text, "settings": p})
    p.update(timeline_step=2, max_lag=126)
    assert "Maximum lag" in node(REJECT_OR_RUN, {"text": text, "settings": p})
    # Each operation fits separately, but the combined work exceeds 100M.
    p.update(max_lag=64, n_surrogates=1)
    assert "Work estimate" in node(REJECT_OR_RUN, {"text": text, "settings": p})
    p.update(n_surrogates=0)
    assert node(REJECT_OR_RUN, {"text": text, "settings": p}) == "accepted"


def test_timeline_checks_local_lag_slices_masked_by_outliers():
    values, p = offset_fixture(256)
    # One far-away point per 64-sample block keeps each depth segment conditioned.
    # At lag 1 the prefix of the first 64-sample window loses its only outlier.
    values[63::64] = 0
    p.update(window_size=64)
    text = csv_pair(values)
    assert node(REJECT_OR_RUN, {"text": text, "settings": p}) == "accepted"
    p.update(timeline_step=64)
    assert "Center columns" in node(REJECT_OR_RUN, {"text": text, "settings": p})


def test_single_window_near_tie_withholds_direction():
    a = np.random.default_rng(37).normal(size=64)
    b = a.copy()
    b[2] += 1e-13
    _, _, p = fixture(64)
    p.update(columns=["a", "b"], time_column=None, timeline_step=1, window_size=64)
    result = node(RUN, {"text": csv_pair(np.column_stack([a, b])), "settings": p})["payload"]
    scores = result["rooting"]["score_matrix"]
    assert 0 < abs(scores[0][1] - scores[1][0]) < scores[0][1] * 1e-12
    (row,) = result["timeline"]["windows"]
    assert row["status"] == "tied" and row["strongest_pair"] is None
    assert row["root_share"] is not None and row["topology_drift"] is None
