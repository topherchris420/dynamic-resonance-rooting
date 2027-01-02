// Recompute one saved synthetic browser window with the same committed JS engine.
// Records that also carry the whitened-correlation comparison (analysis.whitened)
// have that analysis recomputed and compared as well; older records still replay.
const fs = require('node:fs');
const DRR = require('../assets/web-demo/drr-engine');

const WHITENED_KEYS = ['maxLag', 'nSurrogates', 'alpha', 'seed', 'method'];

function matches(observed, expected) {
  if (typeof observed === 'number') {
    return Number.isFinite(expected) &&
      Math.abs(observed - expected) <= 1e-9 * Math.max(1, Math.abs(observed), Math.abs(expected));
  }
  if (Array.isArray(observed)) {
    return Array.isArray(expected) && observed.length === expected.length &&
      observed.every((value, i) => matches(value, expected[i]));
  }
  if (observed !== null && typeof observed === 'object') {
    return expected !== null && typeof expected === 'object' &&
      Object.keys(observed).length === Object.keys(expected).length &&
      Object.entries(observed).every(([key, value]) =>
        Object.prototype.hasOwnProperty.call(expected, key) && matches(value, expected[key]));
  }
  return observed === expected;
}

// The whitened analysis must use the lagged analysis's options plus its method, nothing else.
function validWhitened(whitened, options) {
  const own = whitened?.rooting_options;
  return whitened !== null && typeof whitened === 'object' && !Array.isArray(whitened) &&
    own !== null && typeof own === 'object' && !Array.isArray(own) &&
    Object.keys(own).length === WHITENED_KEYS.length &&
    WHITENED_KEYS.every((key) => (key === 'method'
      ? own.method === 'whitened_correlation'
      : own[key] === options[key]));
}

function replay(record) {
  const options = record?.analysis?.rooting_options;
  if (record?.schema !== 'drr-browser-window-v1' || record.sampling_rate_hz !== 100 ||
    record.depth_window !== 256 || record.welch_segment !== 256 ||
    !Array.isArray(record.channels) || record.channels.length !== 3 ||
    record.channels.some((c, i) => c?.name !== `dim_${i}` || !Array.isArray(c.samples) ||
      c.samples.length !== 512 || c.samples.some((sample) => !Number.isFinite(sample))) ||
    !Number.isInteger(record.window_index) || record.window_index < 1 ||
    options?.maxLag !== 6 || options.nSurrogates !== 99 || options.alpha !== 0.05 ||
    options.seed !== record.window_index ||
    options.circularSampler !== undefined ||
    (record.circular_sampler !== undefined && record.circular_sampler !== 'uniform') ||
    (record.analysis.whitened !== undefined && !validWhitened(record.analysis.whitened, options))) {
    throw new Error('Not a valid drr-browser-window-v1 record.');
  }

  const columns = record.channels.map((channel) => channel.samples);
  // Untagged records used separated offsets. Never infer the design from results.
  const circularSampler = record.circular_sampler ?? 'legacy_separated';
  const rooting = DRR.rooting(columns, { ...options, circularSampler });
  const welch = DRR.welch(columns[0], record.sampling_rate_hz, record.welch_segment);
  const analysis = {
    candidate_edges: rooting.candidate_edges,
    significant_edges: rooting.significant_edges,
    depths: columns.map((col) => DRR.depth(col, record.depth_window, record.sampling_rate_hz, null)),
    welch_dim_0: { frequencies_hz: Array.from(welch.freqs), psd: Array.from(welch.psd) },
  };
  const expected = { ...record.analysis };
  const saved = record.analysis.whitened;
  if (saved !== undefined) {
    const whitened = DRR.rooting(columns, { ...saved.rooting_options, circularSampler });
    analysis.whitened = {
      candidate_edges: whitened.candidate_edges,
      significant_edges: whitened.significant_edges,
      whitening: whitened.whitening,
    };
    expected.whitened = {
      candidate_edges: saved.candidate_edges,
      significant_edges: saved.significant_edges,
      whitening: saved.whitening,
    };
  }
  const differences = Object.keys(analysis).filter((field) => !matches(analysis[field], expected[field]));
  return { window_index: record.window_index, reproduced: differences.length === 0, differences, ...analysis };
}

if (require.main === module) {
  try {
    if (process.argv.length !== 3) throw new Error('Usage: node scripts/replay_browser_window.cjs <saved-window.json>');
    const result = replay(JSON.parse(fs.readFileSync(process.argv[2], 'utf8')));
    console.log(JSON.stringify(result, null, 2));
    if (!result.reproduced) process.exitCode = 1;
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}

module.exports = { replay };
