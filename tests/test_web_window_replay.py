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
const rooting = DRR.rooting(cols, options);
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
