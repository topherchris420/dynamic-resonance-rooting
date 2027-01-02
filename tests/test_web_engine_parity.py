"""The landing page's JavaScript engine computes what the Python package computes.

The page at ``index.html`` runs ``assets/web-demo/drr-engine.js`` live in the
browser. These tests execute that file under Node and compare every
deterministic output with :mod:`drr_framework.modules`. They are skipped when
Node is not installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from drr_framework._spectral import hilbert, welch
from drr_framework.calibration import simulate_directed_pair
from drr_framework.modules import DepthCalculator, RootingAnalyzer as Frozen
from drr_framework.rooting import RootingAnalyzer
from drr_framework.whitening import default_whitening_order, select_whitening_filter

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "assets" / "web-demo" / "drr-engine.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def _run_node(script: str, payload: dict) -> dict:
    program = (
        f"const DRR = require({json.dumps(str(ENGINE))});\n"
        "const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        f"{script}\n"
    )
    completed = subprocess.run(
        [NODE, "-e", program],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(completed.stdout)


def _signals() -> dict:
    rng = np.random.default_rng(2026)
    t = np.arange(1024)
    switch = np.where(t < 512, np.sin(2 * np.pi * 0.05 * t), np.sin(2 * np.pi * 0.15 * t))
    return {
        "off_bin_tone": np.sin(2 * np.pi * 0.0671 * t) + 0.2 * rng.standard_normal(1024),
        "frequency_switch": switch + 0.05 * rng.standard_normal(1024),
        "white_noise": rng.standard_normal(1024),
        "red_noise": np.cumsum(rng.standard_normal(1024)) * 0.1 + rng.standard_normal(1024),
        "short_odd_length": np.sin(2 * np.pi * 0.11 * np.arange(301)) + rng.standard_normal(301),
    }


@pytest.mark.parametrize("sampling_rate", [200.0, 1.0])
def test_depth_matches_python_for_every_component(sampling_rate):
    signals = _signals()
    windows = {name: (256 if len(x) >= 1024 else 128) for name, x in signals.items()}
    js = _run_node(
        "const out = {};\n"
        "for (const [name, series] of Object.entries(input.signals)) {\n"
        "  out[name] = DRR.depth(series, input.windows[name], input.fs, null);\n"
        "}\n"
        "process.stdout.write(JSON.stringify(out));",
        {
            "signals": {name: x.tolist() for name, x in signals.items()},
            "windows": windows,
            "fs": sampling_rate,
        },
    )
    calculator = DepthCalculator()
    for name, series in signals.items():
        python = calculator.calculate(series, windows[name], sampling_rate=sampling_rate)
        assert js[name]["method"] == python["method"]
        assert js[name]["target_frequency"] == pytest.approx(
            python["target_frequency_hz"], rel=1e-9, abs=1e-12
        ), name
        for component, value in python["components"].items():
            assert js[name]["components"][component] == pytest.approx(value, abs=1e-9), (
                name,
                component,
            )
        assert js[name]["resonance_depth"] == pytest.approx(python["resonance_depth"], abs=1e-9)


def test_welch_and_hilbert_match_scipy():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(700)
    js = _run_node(
        "const w = DRR.welch(input.x, 50, 128);\n"
        "const h = DRR.hilbert(input.x.slice(0, 256));\n"
        "const g = DRR.hilbert(input.x.slice(0, 255));\n"
        "process.stdout.write(JSON.stringify({freqs: Array.from(w.freqs),\n"
        "  psd: Array.from(w.psd), hre: Array.from(h.re), him: Array.from(h.im),\n"
        "  gre: Array.from(g.re), gim: Array.from(g.im)}));",
        {"x": x.tolist()},
    )
    freqs, psd = welch(x, fs=50.0, nperseg=128)
    np.testing.assert_allclose(js["freqs"], freqs, rtol=1e-12)
    np.testing.assert_allclose(js["psd"], psd, rtol=1e-9, atol=1e-15)
    for key, n in (("h", 256), ("g", 255)):
        analytic = hilbert(x[:n])
        np.testing.assert_allclose(js[f"{key}re"], analytic.real, atol=1e-9)
        np.testing.assert_allclose(js[f"{key}im"], analytic.imag, atol=1e-9)


def test_rooting_scores_lags_and_candidates_match_python():
    rng = np.random.default_rng(9)
    source = rng.standard_normal(600)
    target = 0.6 * np.roll(source, 3) + 0.8 * rng.standard_normal(600)
    data = np.column_stack((source, target, rng.standard_normal(600), np.full(600, 2.0)))
    js = _run_node(
        "const r = DRR.rooting(input.columns, {maxLag: 5, nSurrogates: 0});\n"
        "process.stdout.write(JSON.stringify({scores: Array.from(r.scores),\n"
        "  lags: Array.from(r.lags), threshold: r.edge_threshold,\n"
        "  candidates: r.candidate_edges.map(e => [e.source, e.target, e.lag])}));",
        {"columns": data.T.tolist()},
    )
    python = RootingAnalyzer().analyze(data, max_lag=5, n_surrogates=0)
    np.testing.assert_allclose(js["scores"], python["score_matrix"].ravel(), atol=1e-12)
    assert js["lags"] == python["effective_lag"].ravel().tolist()
    assert js["threshold"] == pytest.approx(python["edge_threshold"], abs=1e-12)
    expected = [
        [int(edge["source"][4:]), int(edge["target"][4:]), edge["lag"]]
        for edge in python["candidate_edges"]
    ]
    assert js["candidates"] == expected


@pytest.mark.parametrize(
    "sampler, draws", [("legacy_separated", 49), ("uniform", 49), ("uniform", 199)]
)
def test_javascript_surrogate_test_holds_its_size_and_finds_real_edges(sampler, draws):
    js = _run_node(
        "const rng = DRR.createRng(11);\n"
        "const trials = 300, n = 256;\n"
        "let nullHits = 0, coupledHits = 0;\n"
        "for (let i = 0; i < trials; i += 1) {\n"
        "  const cols = [0, 1, 2].map(() => Float64Array.from({length: n}, rng.normal));\n"
        "  const r = DRR.rooting(cols, {maxLag: 4, nSurrogates: input.draws, circularSampler: input.sampler, seed: 1000 + i});\n"
        "  if (r.significant_edges.length) nullHits += 1;\n"
        "  const driven = Float64Array.from(cols[1], (v, t) =>\n"
        "    0.5 * cols[0][(t - 2 + n) % n] + 0.866 * v);\n"
        "  const c = DRR.rooting([cols[0], driven, cols[2]], {maxLag: 4, nSurrogates: input.draws, circularSampler: input.sampler,\n"
        "    seed: 5000 + i});\n"
        "  if (c.significant_edges.some(e => e.source === 0 && e.target === 1 && e.lag === 2))\n"
        "    coupledHits += 1;\n"
        "}\n"
        "process.stdout.write(JSON.stringify({nullRate: nullHits / trials,\n"
        "  power: coupledHits / trials}));",
        {"draws": draws, "sampler": sampler},
    )
    assert js["nullRate"] <= 0.09
    if sampler == "uniform" and draws == 49:
        # Near-aligned shifts now count. Preserve this measured power loss
        # explicitly, and check the original power target with more draws.
        assert js["power"] == pytest.approx(244 / 300)
    else:
        assert js["power"] >= 0.95


def test_legacy_javascript_offsets_match_frozen_support():
    js = _run_node(
        "const rng = DRR.createRng(5);\n"
        "const counts = {};\n"
        "for (let i = 0; i < 24000; i += 1) {\n"
        "  const key = DRR.legacySeparatedOffsets(12, 3, 3, rng).join(',');\n"
        "  counts[key] = (counts[key] || 0) + 1;\n"
        "}\n"
        "process.stdout.write(JSON.stringify(counts));",
        {},
    )
    rng = np.random.default_rng(0)
    python_support = {
        ",".join(map(str, Frozen._circular_shift_offsets(12, 3, 3, rng))) for _ in range(5000)
    }
    assert set(js) == python_support
    expected = 24000 / len(js)
    assert max(abs(count - expected) for count in js.values()) < 0.15 * expected


def test_legacy_rooting_output_is_unchanged_for_saved_windows():
    # Windows saved from the live page replay against this engine, so the default
    # statistic, its surrogate draws and its p-values must not move.
    js = _run_node(
        "const crypto = require('crypto');\n"
        "const rng = DRR.createRng(99);\n"
        "const x = Float64Array.from({length: 512}, () => rng.normal());\n"
        "const cols = [x, Float64Array.from(x, (v, t) => 0.6 * (x[t - 2] || 0) + rng.normal()),\n"
        "  Float64Array.from(x, () => rng.normal())];\n"
        "const r = DRR.rooting(cols, {maxLag: 6, nSurrogates: 99, alpha: 0.05, seed: 7, circularSampler: 'legacy_separated'});\n"
        "const text = JSON.stringify(r, (k, v) =>\n"
        "  (v instanceof Float64Array || v instanceof Int32Array) ? Array.from(v) : v);\n"
        "process.stdout.write(JSON.stringify(\n"
        "  {sha: crypto.createHash('sha256').update(text).digest('hex')}));",
        {},
    )
    assert js["sha"] == "b575444c683f131a0be46af310f309de4ea0f384145fc8af9e1aaead029c3a9d"


def _whitening_fixtures() -> dict:
    rng = np.random.default_rng(77)
    noise = rng.standard_normal(712)
    ar = np.zeros(712)
    for t in range(1, 712):
        ar[t] = 0.9 * ar[t - 1] + noise[t]
    return {
        "ar_0.9": ar[200:],
        "white": rng.standard_normal(512),
        "noiseless_sine": np.sin(0.3 * np.arange(256)),
        "sine_plus_noise": np.sin(2 * np.pi * 0.11 * np.arange(301))
        + 0.5 * rng.standard_normal(301),
        "constant": np.full(64, 3.0),
    }


def test_whitening_orders_and_coefficients_match_python():
    fixtures = _whitening_fixtures()
    lengths = [2, 5, 32, 64, 100, 256, 300, 301, 512, 1000, 10000]
    js = _run_node(
        "const filters = {};\n"
        "for (const [name, series] of Object.entries(input.series)) {\n"
        "  const cap = DRR.defaultWhiteningOrder(series.length);\n"
        "  filters[name] = Array.from(DRR.selectWhiteningFilter(Float64Array.from(series), cap));\n"
        "}\n"
        "const caps = input.lengths.map((n) => DRR.defaultWhiteningOrder(n));\n"
        "process.stdout.write(JSON.stringify({filters, caps}));",
        {
            "series": {name: series.tolist() for name, series in fixtures.items()},
            "lengths": lengths,
        },
    )
    assert js["caps"] == [default_whitening_order(n) for n in lengths]
    for name, series in fixtures.items():
        expected = select_whitening_filter(series, default_whitening_order(len(series)))
        assert len(js["filters"][name]) == len(expected), name
        np.testing.assert_allclose(js["filters"][name], expected, rtol=0, atol=1e-9, err_msg=name)


@pytest.mark.parametrize("cap", [None, 2])
def test_whitened_rooting_scores_lags_and_candidates_match_python(cap):
    data = simulate_directed_pair(512, 0.3, 2, 0.9, np.random.default_rng(12))
    js = _run_node(
        "const cols = input.columns.map((c) => Float64Array.from(c));\n"
        "const options = {maxLag: 4, nSurrogates: 0, method: 'whitened_correlation'};\n"
        "if (input.cap !== null) options.whiteningMaxOrder = input.cap;\n"
        "const r = DRR.rooting(cols, options);\n"
        "process.stdout.write(JSON.stringify({method: r.method, scores: Array.from(r.scores),\n"
        "  lags: Array.from(r.lags), threshold: r.edge_threshold, whitening: r.whitening,\n"
        "  candidates: r.candidate_edges.map(e => [e.source, e.target, e.lag])}));",
        {"columns": data.T.tolist(), "cap": cap},
    )
    python = RootingAnalyzer().analyze(
        data, max_lag=4, method="whitened_correlation", whitening_max_order=cap
    )
    assert js["method"] == "whitened_correlation"
    np.testing.assert_allclose(js["scores"], python["score_matrix"].ravel(), rtol=0, atol=1e-9)
    assert js["lags"] == python["effective_lag"].ravel().tolist()
    assert js["threshold"] == pytest.approx(python["edge_threshold"], abs=1e-9)
    expected_whitening = python["whitening"]
    for key in ("orders", "max_order", "rows_used"):
        assert js["whitening"][key] == expected_whitening[key], key
    for js_row, row in zip(js["whitening"]["coefficients"], expected_whitening["coefficients"]):
        np.testing.assert_allclose(js_row, row, rtol=0, atol=1e-9)
    expected = [
        [int(edge["source"][4:]), int(edge["target"][4:]), edge["lag"]]
        for edge in python["candidate_edges"]
    ]
    assert js["candidates"] == expected


def test_javascript_whitened_test_holds_size_and_finds_memory_edge():
    js = _run_node(
        "const rng = DRR.createRng(23);\n"
        "const n = 512;\n"
        "const ar = (length) => {\n"
        "  const out = new Float64Array(length); let x = 0;\n"
        "  for (let t = 0; t < length + 200; t += 1) {\n"
        "    x = 0.9 * x + rng.normal(); if (t >= 200) out[t - 200] = x;\n"
        "  }\n"
        "  return out;\n"
        "};\n"
        "const options = (seed) => ({maxLag: 4, nSurrogates: 99, seed,\n"
        "  method: 'whitened_correlation'});\n"
        "let nullHits = 0, exact = 0, reverse = 0;\n"
        "for (let i = 0; i < 60; i += 1) {\n"
        "  const r = DRR.rooting([ar(n), ar(n), ar(n)], options(100 + i));\n"
        "  if (r.significant_edges.length) nullHits += 1;\n"
        "}\n"
        "const scale = Math.sqrt(1 - 0.81);\n"
        "for (let i = 0; i < 20; i += 1) {\n"
        "  const source = ar(n + 2).map((v) => v * scale);\n"
        "  const own = ar(n + 2).map((v) => v * scale);\n"
        "  const target = new Float64Array(n + 2);\n"
        "  for (let t = 2; t < n + 2; t += 1) target[t] = 0.3 * source[t - 2] + Math.sqrt(0.91) * own[t];\n"
        "  const cols = [source.subarray(2), target.subarray(2), ar(n)];\n"
        "  const r = DRR.rooting(cols, options(500 + i));\n"
        "  if (r.significant_edges.some((e) => e.source === 0 && e.target === 1 && e.lag === 2))\n"
        "    exact += 1;\n"
        "  if (r.significant_edges.some((e) => e.source === 1 && e.target === 0)) reverse += 1;\n"
        "}\n"
        "process.stdout.write(JSON.stringify({nullHits, exact, reverse}));",
        {},
    )
    assert js["nullHits"] <= 8
    assert js["exact"] >= 18
    assert js["reverse"] <= 2


def test_flat_channels_have_no_lead_in_the_browser_either():
    noise = np.random.default_rng(3).standard_normal((258, 2))
    data = np.column_stack(
        (
            noise[2:, 0],
            0.8 * noise[:-2, 0] + 0.6 * noise[2:, 1],
            np.full(256, 1000.1),
            np.full(256, 21.7),
        )
    )
    js = _run_node(
        "const cols = input.data[0].map((_, v) => Float64Array.from(input.data, r => r[v]));\n"
        "const s = DRR.laggedCorrelationScores(cols, 5);\n"
        "process.stdout.write(JSON.stringify({scores: Array.from(s.scores),\n"
        "  lags: Array.from(s.lags)}));",
        {"data": data.tolist()},
    )
    python = RootingAnalyzer().analyze(data, max_lag=5, n_surrogates=0)
    np.testing.assert_allclose(
        np.reshape(js["scores"], (4, 4)), python["score_matrix"], rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(np.reshape(js["lags"], (4, 4)), python["effective_lag"])


def test_browser_full_group_and_four_row_counterexample():
    result = _run_node(
        """
        const rng = DRR.createRng(5);
        const counts = Array(16).fill(0);
        for (let i = 0; i < 32000; i++) {
          const [a,b] = DRR.circularShiftOffsets(4, 2, rng);
          counts[4*a+b]++;
        }
        const shift = (x, s) => x.map((_, t) => x[(t+4-s)%4]);
        const hits = [0,0];
        for (let i=0; i<16; i++) {
          const cols = [shift([0,1,3,7], i>>2), shift([0,2,5,11], i%4)];
          const opts = {nSurrogates:99, seed:20270102};
          hits[0] += DRR.rooting(cols, opts).significant_edges.length;
          hits[1] += DRR.rooting(cols, {...opts, circularSampler:'legacy_separated'}).significant_edges.length;
        }
        process.stdout.write(JSON.stringify({counts, hits}));
        """,
        {},
    )
    assert max(abs(n - 2000) for n in result["counts"]) < 200
    assert result["hits"] == [0, 8]
