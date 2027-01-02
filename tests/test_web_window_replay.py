"""Keep the browser export's replay contract checked without browser dependencies."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_browser_window_replay_accepts_the_same_analysis_and_rejects_changes():
    subprocess.run(
        [
            NODE,
            "-e",
            """
const assert = require('node:assert/strict');
const DRR = require('./assets/web-demo/drr-engine');
const { replay } = require('./scripts/replay_browser_window.cjs');
const rng = DRR.createRng(42);
const x = Array.from({length: 512}, (_, i) => Math.sin(i * 0.4) + rng.normal());
const cols = [x, x.map((_, i) => (x[i - 2] || 0) + 0.1 * rng.normal()),
  x.map(() => rng.normal())];
const options = {maxLag: 6, nSurrogates: 99, alpha: 0.05, seed: 7};
const rooting = DRR.rooting(cols, {...options, circularSampler: 'legacy_separated'});
const welch = DRR.welch(cols[0], 100, 256);
const record = JSON.parse(JSON.stringify({
  schema: 'drr-browser-window-v1',
  window_index: 7,
  sampling_rate_hz: 100,
  depth_window: 256,
  welch_segment: 256,
  channels: cols.map((samples, i) => ({name: 'dim_' + i, samples})),
  analysis: {
    rooting_options: options,
    candidate_edges: rooting.candidate_edges,
    significant_edges: rooting.significant_edges,
    depths: cols.map(c => DRR.depth(c, 256, 100, null)),
    welch_dim_0: { frequencies_hz: Array.from(welch.freqs), psd: Array.from(welch.psd) }
  }
}));
assert.equal(replay(record).reproduced, true);
assert.ok(replay(record).significant_edges.some(e => e.source === 0 && e.target === 1 && e.lag === 2));
record.analysis.depths[0].resonance_depth += 0.01;
assert.deepEqual(replay(record).differences, ['depths']);
record.channels[0].samples[0] = null;
assert.throws(() => replay(record), /valid drr-browser-window/);
""",
        ],
        cwd=ROOT,
        check=True,
        timeout=30,
    )


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_browser_window_replay_checks_the_whitened_comparison_when_present():
    subprocess.run(
        [
            NODE,
            "-e",
            """
const assert = require('node:assert/strict');
const DRR = require('./assets/web-demo/drr-engine');
const { replay } = require('./scripts/replay_browser_window.cjs');
const rng = DRR.createRng(43);
let red = 0;
const x = Array.from({length: 512}, () => (red = 0.8 * red + 0.6 * rng.normal()));
const cols = [x, x.map((_, i) => 0.5 * (x[i - 2] || 0) + 0.8 * rng.normal()),
  x.map(() => rng.normal())];
const options = {maxLag: 6, nSurrogates: 99, alpha: 0.05, seed: 3};
const whitenedOptions = {...options, method: 'whitened_correlation'};
const rooting = DRR.rooting(cols, options);
const whitened = DRR.rooting(cols, whitenedOptions);
const welch = DRR.welch(cols[0], 100, 256);
const base = {
  schema: 'drr-browser-window-v1',
  circular_sampler: 'uniform',
  window_index: 3,
  sampling_rate_hz: 100,
  depth_window: 256,
  welch_segment: 256,
  channels: cols.map((samples, i) => ({name: 'dim_' + i, samples})),
  analysis: {
    rooting_options: options,
    candidate_edges: rooting.candidate_edges,
    significant_edges: rooting.significant_edges,
    depths: cols.map(c => DRR.depth(c, 256, 100, null)),
    welch_dim_0: { frequencies_hz: Array.from(welch.freqs), psd: Array.from(welch.psd) },
    verdict: 'Recovered the true edge',
    whitened: {
      rooting_options: whitenedOptions,
      candidate_edges: whitened.candidate_edges,
      significant_edges: whitened.significant_edges,
      whitening: whitened.whitening,
      verdict: 'Recovered the true edge',
    },
  },
};
const copy = () => JSON.parse(JSON.stringify(base));

const record = copy();
const result = replay(record);
assert.equal(result.reproduced, true, JSON.stringify(result.differences));
assert.equal(result.whitened.whitening.orders.length, 3);
assert.ok(result.whitened.significant_edges.some(e => e.source === 0 && e.target === 1 && e.lag === 2));

record.analysis.whitened.significant_edges[0].adjusted_p_value += 0.01;
assert.deepEqual(replay(record).differences, ['whitened']);

const reordered = copy();
reordered.analysis.whitened.whitening.orders[0] += 1;
assert.deepEqual(replay(reordered).differences, ['whitened']);

// A record from before the comparison existed still replays.
assert.throws(() => replay({...base, circular_sampler: 'unknown'}), /valid drr-browser-window/);
const legacy = copy();
delete legacy.analysis.whitened;
assert.equal(replay(legacy).reproduced, true);
assert.equal('whitened' in replay(legacy), false);

for (const bad of [{...whitenedOptions, method: 'transfer_entropy'},
  {...whitenedOptions, circularSampler: 'legacy_separated'}, {...whitenedOptions, seed: 4}, {...whitenedOptions, extra: 1}, null]) {
  const tampered = copy();
  tampered.analysis.whitened.rooting_options = bad;
  assert.throws(() => replay(tampered), /valid drr-browser-window/);
}
""",
        ],
        cwd=ROOT,
        check=True,
        timeout=60,
    )
