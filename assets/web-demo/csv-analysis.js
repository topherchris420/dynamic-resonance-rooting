/* Local CSV adapter. No I/O other than caller-provided bytes and Web Crypto. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./drr-engine.js'));
  else root.DRRCSV = factory(root.DRR);
})(typeof self !== 'undefined' ? self : this, function (DRR) {
  'use strict';
  const VERSION = 'browser-csv-1.0.1';
  const ENGINE = 'f5dab225bcb10b189949d762de467c66adb3fd20';
  const LIMITS = Object.freeze({ bytes: 2 * 1024 * 1024, rows: 8192, columns: 32,
    channels: 8, field: 4096, window: 1024, lag: 128, surrogates: 999,
    work: 100000000, windows: 512, magnitude: 1e100, minRate: 1e-9, maxRate: 1e9 });
  const fail = (message) => { throw new Error(message); };
  const power2 = (n) => n > 0 && (n & (n - 1)) === 0;
  const finiteNumber = (s, label) => {
    if (typeof s !== 'string' || !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(s.trim()))
      fail(`${label}: expected a finite decimal number.`);
    const v = Number(s);
    if (!Number.isFinite(v)) fail(`${label}: expected a finite decimal number.`);
    return v;
  };
  const integer = (v, min, max, name) => {
    if (!Number.isSafeInteger(v) || v < min || v > max) fail(`${name} must be an integer from ${min} to ${max}.`);
    return v;
  };
  async function sha256(bytes) {
    if (!globalThis.crypto || !globalThis.crypto.subtle) fail('SHA-256 requires HTTPS or localhost.');
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
      b => b.toString(16).padStart(2, '0')).join('');
  }
  // Strict comma-separated grammar; quoted commas, doubled quotes and multiline fields.
  // Reject malformed records rather than silently dropping rows or guessing delimiters.
  function parseCSV(text) {
    if (typeof text !== 'string' || text.length > LIMITS.bytes) fail('CSV exceeds the size limit.');
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
    let row = [], field = '', state = 0, records = [], line = 1, recordLine = 1;
    const add = (c) => {
      field += c;
      if (field.length > LIMITS.field) fail(`Field too long near line ${line}.`);
    };
    const pushField = () => {
      row.push(field); field = ''; state = 0;
      if (row.length > LIMITS.columns) fail(`At most ${LIMITS.columns} columns are supported.`);
    };
    const pushRow = () => {
      pushField();
      if (records.length && row.length !== records[0].values.length)
        fail(`CSV record starting at line ${recordLine} has the wrong number of fields.`);
      records.push({ values: row, line: recordLine }); row = [];
      if (records.length > LIMITS.rows + 1) fail(`At most ${LIMITS.rows} data rows are supported; no rows were dropped.`);
    };
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (c === '\0') fail(`NUL character at line ${line}.`);
      if (state === 2) {
        if (c === '"') {
          if (text[i + 1] === '"') { add('"'); i++; }
          else state = 3;
        } else {
          add(c);
          if (c === '\n' || (c === '\r' && text[i + 1] !== '\n')) line++;
        }
      } else if (c === ',') pushField();
      else if (c === '\r' || c === '\n') {
        pushRow();
        if (c === '\r' && text[i + 1] === '\n') i++;
        line++; recordLine = line;
      } else if (c === '"' && state === 0) state = 2;
      else if (c === '"' || state === 3) fail(`Malformed CSV quoting at line ${line}.`);
      else { state = 1; add(c); }
    }
    if (state === 2) fail(`Unclosed quoted field at line ${recordLine}.`);
    if (row.length || field.length || state !== 0) pushRow();
    if (!records.length) fail('CSV is empty.');
    const header = records.shift().values;
    if (header.length < 2) fail('Select a comma-separated CSV with at least two columns.');
    if (header.some(h => !h.trim() || h.length > 256) || new Set(header).size !== header.length)
      fail('CSV headers must be unique, nonempty, and at most 256 characters.');
    if (records.length < 32) fail('At least 32 observations are required.');
    return { header, records };
  }
  async function loadBytes(bytes) {
    if (!(bytes instanceof ArrayBuffer) || bytes.byteLength > LIMITS.bytes) fail('CSV exceeds the 2 MiB size limit.');
    let text;
    try { text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); }
    catch (_) { fail('Input must be valid UTF-8 CSV.'); }
    const data = parseCSV(text);
    return { ...data, sha: await sha256(bytes) };
  }
  // Clock names that state seconds ("time_s", "Time (s)"), and names that leave the unit open.
  const SECONDS_CLOCK = /^(?:(?:t|times?|timestamps?|elapsed(?: time)?)(?:[ _.\-]*[([]|[ _.\-]+)(?:s|secs?|seconds?)[)\]]?|secs?|seconds?)$/i;
  const PLAIN_CLOCK = /^(?:t|times?|timestamps?|elapsed(?: time)?)$/i;
  const short = v => String(Number(v.toPrecision(6)));
  // Undo the rounding a clock picks up in text: 199.99999998 Hz is 200 Hz.
  function cleanRate(step) {
    const rate = 1 / step, rounded = Number(rate.toPrecision(6));
    return Math.abs(rounded - rate) <= 1e-6 * rate ? rounded : Number(rate.toPrecision(10));
  }
  function readClock({ name, stated, values, problem }, records) {
    if (!values) return { reason: `'${name}' looks like a clock, but it is ${problem}.` };
    const intervals = Array.from({ length: values.length - 1 }, (_, i) => values[i + 1] - values[i]);
    const sorted = [...intervals].sort((a, b) => a - b), middle = sorted.length >> 1;
    const typical = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
    const bad = intervals.findIndex(v => !(v > 0) || Math.abs(v - typical) > 1e-9 + 1e-4 * Math.abs(typical));
    if (bad >= 0) return { reason: `'${name}' is not evenly spaced (first at line ${records[bad].line} to ${records[bad + 1].line}). DRR needs regular sampling.` };
    const step = (values[values.length - 1] - values[0]) / intervals.length;
    if (!stated && step >= 1) return { reason: `'${name}' goes up by ${short(step)} each row, and its name does not say in which unit. ` +
      `If it counts milliseconds, the rate is ${short(1000 / step)} Hz; if it counts seconds, ${short(1 / step)} Hz.` };
    return { rate: cleanRate(step) };
  }
  // Read which columns are signals, and the rate when the file states it. The rules
  // are those of suggest_settings in src/drr_framework/csv_analysis.py, and the tests
  // hold the two together. Nothing in the file is changed.
  function suggest(data) {
    const { header, records } = data, columns = [], skipped = [], clocks = [];
    header.forEach((name, j) => {
      let problem = '', values = new Float64Array(records.length);
      for (let i = 0; i < records.length && !problem; i++) {
        const { values: cells, line } = records[i];
        try { values[i] = finiteNumber(cells[j], name); }
        catch (_) { problem = (cells[j].trim() ? 'not a finite number' : 'empty') + ` at line ${line}`; }
      }
      if (problem) values = null;
      const label = name.trim(), stated = SECONDS_CLOCK.test(label);
      let clock = stated || PLAIN_CLOCK.test(label);
      // A bare "t" is as likely to be a temperature unless it only ever goes up.
      if (label.toLowerCase() === 't' && (!values || values.some((v, i) => i && v < values[i - 1]))) clock = false;
      if (clock) {
        clocks.push({ name, stated, values, problem });
        skipped.push({ name, reason: problem || 'a clock, not a signal' });
      } else if (!values) skipped.push({ name, reason: problem });
      else if (values.every(v => v === values[0])) skipped.push({ name, reason: 'never changes' });
      else {
        const first = values[0], span = values[values.length - 1] - first;
        const straight = values.every((v, i) => Math.abs(v - (first + span * i / (values.length - 1))) <= 1e-5 * Math.abs(span));
        if (straight) skipped.push({ name, reason: 'changes in equal steps, like a counter' });
        else columns.push(name);
      }
    });
    let time_column = null, sampling_rate = null, rate_note = null;
    clocks.sort((a, b) => Number(b.stated) - Number(a.stated));
    for (const clock of clocks) {
      const { rate, reason } = readClock(clock, records);
      if (rate !== undefined) { time_column = clock.name; sampling_rate = rate; rate_note = null; break; }
      rate_note = rate_note || reason;
    }
    if (sampling_rate === null && rate_note === null) rate_note = 'No clock column in seconds was found.';
    return { columns: columns.slice(0, LIMITS.channels), left_out: columns.slice(LIMITS.channels),
      time_column, sampling_rate, skipped, rate_note };
  }
  // Fewer than 19 shifted copies cannot reach p = 0.05, so 19 is the floor.
  const MIN_COPIES = 19, USUAL_COPIES = 99;
  const perDraw = (samples, channels) => samples * (channels * channels + 6 * channels);
  function fitSurrogates(samples, channels, maxLag, timelineSamples = 0) {
    const draws = (LIMITS.work / (perDraw(1, channels) * maxLag) - timelineSamples) / samples;
    return Math.max(MIN_COPIES, Math.min(USUAL_COPIES, Math.floor(draws) - 1));
  }
  // The longest delay that can be searched with the test still on.
  function longestLag(samples, channels) {
    return Math.min(LIMITS.lag, samples - 3, Math.floor(samples / channels) - 1,
      Math.floor(LIMITS.work / ((MIN_COPIES + 1) * perDraw(samples, channels))));
  }
  function validate(data, p) {
    const columns = p.columns;
    if (!Array.isArray(columns) || columns.length < 2 || columns.length > LIMITS.channels ||
      new Set(columns).size !== columns.length || columns.some(c => !data.header.includes(c)))
      fail('Select 2 to 8 distinct signal columns.');
    if (p.time_column !== null && (!data.header.includes(p.time_column) || columns.includes(p.time_column)))
      fail('Time must be an existing column distinct from the signals.');
    const fs = p.sampling_rate;
    if (!Number.isFinite(fs) || fs < LIMITS.minRate || fs > LIMITS.maxRate)
      fail('Sampling rate must be between 1e-9 and 1e9 Hz.');
    if (typeof p.difference !== 'boolean') fail('Choose a preprocessing setting.');
    const n = data.records.length - Number(p.difference), k = columns.length;
    integer(p.window_size, 8, Math.min(LIMITS.window, n), 'Depth window');
    if (!power2(p.window_size)) fail('Depth window must be a power of two; input rows are not changed.');
    integer(p.max_lag, 1, Math.min(n - 3, LIMITS.lag), 'Maximum lag');
    integer(p.n_surrogates, 0, LIMITS.surrogates, 'Surrogate count');
    integer(p.random_state, 0, 0xffffffff, 'Seed');
    if (!Number.isFinite(p.alpha) || p.alpha <= 0 || p.alpha >= 1) fail('Alpha must be strictly between 0 and 1.');
    if (p.n_surrogates && n < k * (p.max_lag + 1)) fail('Circular-shift assignment is impossible; reduce lag or channels.');
    // The engine standardizes each channel and evaluates every directed pair at each lag.
    let samples = (p.n_surrogates + 1) * n;
    if (p.timeline_step !== undefined) {
      integer(p.timeline_step, 1, p.window_size, 'Timeline step');
      integer(p.max_lag, 1, p.window_size - 3, 'Maximum lag for this timeline');
      const count = 1 + Math.floor((n - p.window_size) / p.timeline_step);
      if (count > LIMITS.windows) fail(`Timeline exceeds ${LIMITS.windows} windows. Increase the step or window size.`);
      samples += count * p.window_size; // No surrogate draws in a window.
    }
    const work = samples * p.max_lag * (k * k + 6 * k);
    if (work > LIMITS.work) fail(`Work estimate ${work.toLocaleString('en-US')} exceeds ${LIMITS.work.toLocaleString('en-US')}; explicitly reduce channels, lag or surrogates. No settings were changed.`);
    return { n, k, work };
  }
  // Exact N-point DFT via Bluestein chirp convolution. Only power-of-two transforms
  // are delegated to the existing engine. Padding is internal, not a change to
  // the observed record or its frequency grid. No quadratic full-record fallback.
  function fftExact(re, im) {
    const n = re.length;
    if (n !== im.length || n < 1 || n > LIMITS.rows) fail('Invalid transform length.');
    if (power2(n)) { DRR.fft(re, im, false); return; }
    let m = 1;
    while (m < 2 * n - 1) m *= 2;
    const ar = new Float64Array(m), ai = new Float64Array(m);
    const br = new Float64Array(m), bi = new Float64Array(m);
    for (let j = 0; j < n; j++) {
      const angle = Math.PI * ((j * j) % (2 * n)) / n;
      const c = Math.cos(angle), s = Math.sin(angle);
      ar[j] = re[j] * c + im[j] * s;
      ai[j] = im[j] * c - re[j] * s;
      br[j] = c; bi[j] = s;
      if (j) { br[m - j] = c; bi[m - j] = s; }
    }
    DRR.fft(ar, ai, false); DRR.fft(br, bi, false);
    for (let j = 0; j < m; j++) {
      const x = ar[j] * br[j] - ai[j] * bi[j];
      ai[j] = ar[j] * bi[j] + ai[j] * br[j]; ar[j] = x;
    }
    DRR.fft(ar, ai, true);
    for (let j = 0; j < n; j++) {
      const angle = Math.PI * ((j * j) % (2 * n)) / n;
      const c = Math.cos(angle), s = Math.sin(angle);
      re[j] = ar[j] * c + ai[j] * s;
      im[j] = ai[j] * c - ar[j] * s;
    }
  }
  // Match Python FFT's centered, one-sided magnitudes and interior peak gate.
  // Tied peak ranking can differ from NumPy/SciPy; choose lower bin first explicitly.
  function spectrum(series, fs) {
    const n = series.length, mu = series.reduce((sum, v) => sum + v, 0) / n;
    const re = Float64Array.from(series, v => v - mu), im = new Float64Array(n);
    fftExact(re, im);
    const magnitudes = Array.from({ length: Math.floor(n / 2) + 1 }, (_, i) => Math.hypot(re[i], im[i]));
    const frequency_axis = magnitudes.map((_, i) => i * fs / n);
    const cutoff = Math.max(...magnitudes) * 0.1, peaks = [];
    for (let i = 1; i < magnitudes.length - 1; i++) {
      if (magnitudes[i] <= magnitudes[i - 1]) continue;
      let j = i;
      while (j + 1 < magnitudes.length && magnitudes[j + 1] === magnitudes[i]) j++;
      if (j < magnitudes.length - 1 && magnitudes[j] > magnitudes[j + 1] && magnitudes[i] >= cutoff)
        peaks.push(Math.floor((i + j) / 2));
      i = j;
    }
    peaks.sort((a, b) => magnitudes[b] - magnitudes[a] || a - b);
    return { method: 'fft', frequency_axis, spectrum: magnitudes,
      dominant_freq: peaks.map(i => frequency_axis[i]), peak_magnitude: peaks.map(i => magnitudes[i]) };
  }
  function readColumns(data, p) {
    const indexes = p.columns.map(c => data.header.indexOf(c));
    const timeIndex = data.header.indexOf(p.time_column);
    let channels = indexes.map(() => new Float64Array(data.records.length));
    let previous = null;
    data.records.forEach(({ values, line }, i) => {
      indexes.forEach((j, k) => {
        const v = finiteNumber(values[j], `Signal ${k + 1}, line ${line}`);
        if (Math.abs(v) > LIMITS.magnitude) fail(`Signal ${k + 1}, line ${line}: rescale values above 1e100.`);
        channels[k][i] = v;
      });
      if (timeIndex >= 0) {
        const t = finiteNumber(values[timeIndex], `Time, line ${line}`);
        const expected = 1 / p.sampling_rate;
        if (previous !== null && (!(t > previous) || Math.abs(t - previous - expected) > 1e-9 + 1e-4 * expected))
          fail(`Timestamps must increase uniformly and match the rate; first irregular step ends at line ${line}.`);
        previous = t;
      }
    });
    if (p.difference) channels = channels.map(a => Float64Array.from(a.subarray(1), (v, i) => v - a[i]));
    channels.forEach((a, i) => {
      if (a.every(v => v === a[0])) fail(`Signal ${i + 1} is constant after preprocessing.`);
      const sd = checkConditioning(a, i);
      if (!Number.isFinite(sd) || sd <= Number.EPSILON) fail(`Signal ${i + 1} has numerically negligible variation; rescale before analysis.`);
      // A large outlier can hide an ill-conditioned prefix, suffix or depth
      // window. Check the exact slices the unchanged engine will center.
      checkLagSlices(a, i, p.max_lag);
      if (p.n_surrogates) checkCircularConditioning(a, p.max_lag, i);
      checkConditioning(a.subarray(a.length - p.window_size), i);
      const segment = Math.min(p.window_size, Math.max(32, Math.floor(a.length / 4)));
      for (let start = 0; start + segment <= a.length; start += segment)
        checkConditioning(a.subarray(start, start + segment), i);
    });
    return channels;
  }
  function checkLagSlices(a, index, maxLag) {
    for (let lag = 1; lag <= maxLag; lag++) {
      checkConditioning(a.subarray(0, a.length - lag), index);
      checkConditioning(a.subarray(lag), index);
    }
  }
  function conditioningError(index) {
    fail(`Signal ${index + 1} has an offset too large relative to its variation. Center columns before analysis (subtract an appropriate reference in your source data); no values were changed.`);
  }
  function checkConditioning(a, index) {
    // Estimate variation after subtracting one observed reference. This is only
    // a validation calculation; no values passed to the engine are changed.
    const reference = a[0], n = a.length;
    let sum = 0, maxAbs = 0, constant = true;
    for (const v of a) { sum += v - reference; maxAbs = Math.max(maxAbs, Math.abs(v)); constant = constant && v === reference; }
    const meanOffset = sum / n;
    let sumSquares = 0;
    for (const v of a) sumSquares += ((v - reference) - meanOffset) ** 2;
    const sd = Math.sqrt(sumSquares / n);
    // gamma_n bounds accumulated rounding of the legacy naive mean. Requiring
    // its bound to be <= one part per million of stable SD conservatively
    // rejects offsets that could masquerade as correlated fluctuations.
    // Exact local plateaus are safe only when that mean remains within the
    // engine's absolute zero-variance tolerance.
    if (constant && Math.abs(a.reduce((s, v) => s + v, 0) / n - reference) <= Number.EPSILON) return sd;
    const gamma = n * Number.EPSILON / (1 - n * Number.EPSILON);
    if (gamma * maxAbs > 1e-6 * Math.max(sd, Number.EPSILON))
      conditioningError(index);
    return sd;
  }
  function checkCircularConditioning(a, maxLag, index) {
    // Circular surrogates can expose slices not present in the observed lag
    // pairs. Monotonic queues inspect every possible circular slice in O(N*L),
    // without unstable subtraction of large rolling sums of squares. For a
    // window of q values, SD >= (max-min)/sqrt(2*q). Using this lower bound is
    // deliberately conservative and covers every shift, not just this seed.
    const n = a.length;
    for (let lag = 1; lag <= maxLag; lag++) {
      const count = n - lag, gamma = count * Number.EPSILON / (1 - count * Number.EPSILON);
      const lows = [], highs = [], constants = new Map();
      let lowHead = 0, highHead = 0;
      for (let end = 0; end < n + count - 1; end++) {
        const value = a[end % n];
        while (lows.length > lowHead && a[lows[lows.length - 1] % n] >= value) lows.pop();
        while (highs.length > highHead && a[highs[highs.length - 1] % n] <= value) highs.pop();
        lows.push(end); highs.push(end);
        while (lows[lowHead] <= end - count) lowHead++;
        while (highs[highHead] <= end - count) highHead++;
        if (end < count - 1) continue;
        const lo = a[lows[lowHead] % n], hi = a[highs[highHead] % n];
        if (lo === hi) {
          if (!constants.has(lo)) {
            let sum = 0;
            for (let j = 0; j < count; j++) sum += lo;
            constants.set(lo, Math.abs(sum / count - lo) <= Number.EPSILON);
          }
          if (!constants.get(lo)) conditioningError(index);
        } else if (gamma * Math.max(Math.abs(lo), Math.abs(hi)) > 1e-6 * (hi - lo) / Math.sqrt(2 * count)) {
          conditioningError(index);
        }
      }
    }
  }
  // Match topology_dynamics.py for nonempty, nonnegative score matrices.
  function compareGraphs(row, previous, scores, shares) {
    let dot = 0, a = 0, b = 0;
    scores.forEach((x, i) => {
      const y = previous.scores[i];
      dot += x * y; a += x * x; b += y * y;
    });
    const unit = x => Math.max(0, Math.min(1, x));
    row.topology_drift = unit(1 - dot / Math.sqrt(a * b));
    const term = (x, mid) => x > 0 ? x * Math.log2(x / mid) : 0;
    row.root_migration = unit(shares.reduce((sum, x, i) => {
      const y = previous.shares[i], mid = (x + y) / 2;
      return sum + (term(x, mid) + term(y, mid)) / 2;
    }, 0));
  }

  function rootingTimeline(data, cols, p) {
    const size = p.window_size, k = cols.length, n = cols[0].length;
    const timeIndex = data.header.indexOf(p.time_column);
    const time = i => timeIndex < 0 ? i / p.sampling_rate : Number(data.records[i].values[timeIndex]);
    const windows = [];
    let previous = null;
    for (let start = 0; start + size <= n; start += p.timeline_step) {
      const block = cols.map(a => a.subarray(start, start + size));
      const first = start + Number(p.difference), last = first + size - 1;
      const row = { first_sample: first, last_sample: last,
        first_time_seconds: time(first), last_time_seconds: time(last),
        strongest_pair: null, root_share: null, topology_drift: null, root_migration: null };
      windows.push(row);
      const flat = p.columns.filter((_, i) => block[i].every(x => x === block[i][0]));
      if (flat.length) {
        row.status = 'constant_channel'; row.constant_channels = flat;
        previous = null;
        continue;
      }
      block.forEach((a, i) => {
        checkConditioning(a, i);
        checkLagSlices(a, i, p.max_lag);
      });
      // All directed pairs, including scores below the whole-record candidate gate.
      const { scores, lags } = DRR.laggedCorrelationScores(block, p.max_lag);
      const peak = Math.max(...scores);
      if (peak === 0) {
        row.status = 'no_score';
        previous = null;
        continue;
      }
      const shares = p.columns.map((_, i) =>
        scores.subarray(i * k, (i + 1) * k).reduce((sum, x) => sum + x, 0));
      const total = shares.reduce((sum, x) => sum + x, 0);
      shares.forEach((x, i) => { shares[i] = x / total; });
      row.root_share = Object.fromEntries(p.columns.map((name, i) => [name, shares[i]]));
      if (previous) compareGraphs(row, previous, scores, shares);
      previous = { scores, shares };
      if (scores.filter(x => peak - x <= 1e-12 * peak).length !== 1) {
        row.status = 'tied';
        continue;
      }
      const index = scores.indexOf(peak), lag = lags[index];
      row.status = 'scored';
      row.strongest_pair = { source: p.columns[Math.floor(index / k)], target: p.columns[index % k],
        score: peak, lag, lag_seconds: lag / p.sampling_rate };
    }
    return { inference_available: false, trailing_samples: (n - size) % p.timeline_step, windows };
  }

  // DRR searches delays of one sample or more. Two slow signals that move at the
  // same moment therefore still pass its test, with a leader picked by chance. Before
  // the page names a leader, the delayed match must beat both the match with no delay
  // and the best match in the other order, by more than it varies between eight equal
  // parts of the recording. This only decides the wording. No score is changed.
  const CLEAR_LEAD = 2.5, PARTS = 8;
  const standardize = a => {
    const mean = a.reduce((sum, v) => sum + v, 0) / a.length;
    const sd = Math.sqrt(a.reduce((sum, v) => sum + (v - mean) ** 2, 0) / a.length);
    return Float64Array.from(a, v => (v - mean) / sd);
  };
  function advantage(first, second, lag, other, reversed) {
    const n = first.length - Math.max(lag, other), claimed = new Float64Array(n), rival = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      claimed[i] = first[i] * second[i + lag];
      rival[i] = reversed ? second[i] * first[i + other] : first[i] * second[i + other];
    }
    const sign = a => a.reduce((sum, v) => sum + v, 0) < 0 ? -1 : 1;
    const up = sign(claimed), down = sign(rival), gains = [];
    for (let part = 0; part < PARTS; part++) {
      const start = Math.floor(part * n / PARTS), end = Math.floor((part + 1) * n / PARTS);
      let sum = 0;
      for (let i = start; i < end; i++) sum += up * claimed[i] - down * rival[i];
      gains.push(sum / (end - start));
    }
    const mean = gains.reduce((sum, v) => sum + v, 0) / PARTS;
    const sd = Math.sqrt(gains.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (PARTS - 1));
    return mean / (sd / Math.sqrt(PARTS));
  }
  function clearLead(first, second, lag, reverseLag) {
    if (first.length - Math.max(lag, reverseLag) < 2 * PARTS) return false;
    const a = standardize(first), b = standardize(second);
    return advantage(a, b, lag, 0, false) > CLEAR_LEAD && advantage(a, b, lag, reverseLag, true) > CLEAR_LEAD;
  }

  const plural = n => `${n} sample${n === 1 ? '' : 's'}`;
  function duration(seconds) {
    const units = [[86400, 'days'], [3600, 'hours'], [60, 'minutes'], [1, 's']];
    const [size, unit] = units.find(([u]) => seconds >= u * (1 - 1e-9)) || [0.001, 'ms'];
    const value = Number((seconds / size).toPrecision(4));
    return `${value} ${value === 1 && size >= 60 ? unit.slice(0, -1) : unit}`;
  }
  // Put a result in plain words. `clear` holds one flag per significant edge, and
  // `limit` is the longest delay these settings allow.
  function explain({ rooting, provenance }, clear, limit) {
    const { sampling_rate: rate, max_lag: searched, time_column, difference } = provenance.parameters;
    const names = rooting.matrix_columns, copies = rooting.n_surrogates;
    const span = lag => `${plural(lag)} (${duration(lag / rate)})`;
    const pairs = [];
    names.forEach((source, i) => names.forEach((target, j) => {
      if (i !== j) pairs.push({ source, target, weight: rooting.score_matrix[i][j],
        lag: rooting.effective_lag[i][j], adjusted_p_value: rooting.adjusted_p_values[i][j] });
    }));
    const closest = pairs.reduce((a, b) => b.weight > a.weight ? b : a);
    const matched = e => Math.round(e.adjusted_p_value * (copies + 1)) - 1;
    const edges = rooting.significant_edges.map((e, i) => ({ ...e, clear: clear[i] }))
      .sort((a, b) => Number(b.clear) - Number(a.clear) || b.weight - a.weight);
    const answer = { leader: null, title: '', notes: [], others: [], longer: null,
      cautions: ['Moving first does not prove that one signal causes the other. The test assumes the signals behave the same way from start to finish.'] };
    if (time_column === null) answer.cautions.push('No time column is selected, so DRR did not check that the samples are evenly spaced.');
    if (difference) answer.cautions.push('This compares changes from one sample to the next, not the original levels.');
    const lead = e => `${e.source} moves before ${e.target} by ${span(e.lag)}.`;
    const together = e => `${e.source} and ${e.target} match, but DRR cannot tell which moves first.`;
    let edgeOfRange = false;

    if (!rooting.inference_available) {
      answer.title = closest.weight > 0
        ? `Closest match: ${closest.source} before ${closest.target} by ${span(closest.lag)}.` : 'DRR found no match.';
      answer.notes.push('The test is off, so luck could explain this. To turn it on, open the expert settings and compare 99 shifted copies.');
    } else if (edges.length) {
      const [best, ...rest] = edges;
      if (best.clear) {
        answer.leader = best.source;
        answer.title = `${best.source} moves first. ${best.target} follows ${plural(best.lag)} later (${duration(best.lag / rate)}).`;
      } else {
        answer.title = together(best);
        answer.notes.push('The match is about as good with no delay, or in the other order. That happens when signals move at the same moment, change slowly or repeat a steady rhythm.');
      }
      const count = matched(best);
      answer.notes.push(`To see what luck looks like, DRR shifted the signals in time at random, ${copies} times. ${
        count <= 0 ? 'None of those copies' : `${count} of those copies`} had a match this strong.`);
      answer.others = rest.map(e => e.clear ? lead(e) : together(e));
      edgeOfRange = best.clear && best.lag === searched;
    } else {
      answer.title = 'DRR found no clear lead.';
      const checked = `It checked every pair at delays up to ${span(searched)}.`;
      if (rooting.minimum_attainable_p_value > rooting.alpha) {
        answer.notes.push(`With only ${copies} shifted copies, no match can pass at alpha ${rooting.alpha}. Use at least ${Math.ceil(1 / rooting.alpha - 1e-9) - 1}.`);
      } else if (closest.adjusted_p_value <= rooting.alpha) {
        answer.notes.push(`${checked} The closest match, ${closest.source} before ${closest.target}, passed the test but is too weak to report (${closest.weight.toFixed(2)} on a scale from 0 to 1).`);
      } else {
        const count = matched(closest);
        answer.notes.push(`${checked} The closest match was ${closest.source} before ${closest.target}, but ${count} of ${copies} randomly shifted copies matched as well, so luck could explain it.`);
      }
      answer.notes.push('This does not show that the signals are unrelated. DRR does not look for signals that move at the same moment.');
    }
    if (rooting.inference_available && (edgeOfRange || !edges.length)) {
      const next = Math.min(4 * searched, limit);
      const why = edgeOfRange ? 'That is the longest delay DRR checked, so the real one may be longer.' : 'A real delay may be longer than the range checked.';
      if (next > searched) answer.longer = { lag: next, note: `${why} Every extra search gives luck another chance, so confirm what it finds on a new recording.`,
        label: `Check delays up to ${span(next)}` };
      else answer.notes.push(why);
    }
    return answer;
  }

  function envelope(a) {
    const count = Math.min(a.length, 320), bins = [];
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < count; i++) {
      const start = Math.floor(i * a.length / count), end = Math.floor((i + 1) * a.length / count);
      let lo = Infinity, hi = -Infinity;
      for (let j = start; j < end; j++) { lo = Math.min(lo, a[j]); hi = Math.max(hi, a[j]); }
      min = Math.min(min, lo); max = Math.max(max, hi); bins.push([lo, hi]);
    }
    return { min, max, bins };
  }
  // JSON-only output; fail closed for unexpected non-finite results.
  function assertFinite(value) {
    if (typeof value === 'number' && !Number.isFinite(value)) fail('Analysis produced a non-finite result; rescale or revise settings.');
    if (value && typeof value === 'object') Object.values(value).forEach(assertFinite);
  }
  async function analyze(data, settings) {
    const { n, k, work } = validate(data, settings);
    const p = { columns: settings.columns.slice(), time_column: settings.time_column,
      sampling_rate: settings.sampling_rate, window_size: settings.window_size, max_lag: settings.max_lag,
      n_surrogates: settings.n_surrogates, random_state: settings.random_state, alpha: settings.alpha,
      difference: settings.difference, spectral_method: 'fft', rooting_method: 'lagged_correlation',
      surrogate_method: 'circular_shift', correction: 'max_statistic' };
    if (settings.timeline_step !== undefined) p.timeline_step = settings.timeline_step;
    const cols = readColumns(data, p);
    const channels = cols.map((a, i) => {
      const s = spectrum(a, p.sampling_rate);
      return { name: p.columns[i], dominant_frequency_hz: s.dominant_freq[0] ?? null,
        spectrum: s, depth: DRR.depth(a, p.window_size, p.sampling_rate, s.dominant_freq) };
    });
    const r = DRR.rooting(cols, { maxLag: p.max_lag, nSurrogates: p.n_surrogates, seed: p.random_state, alpha: p.alpha });
    const matrix = (arr, unavailable = false) => Array.from({ length: k }, (_, i) =>
      Array.from({ length: k }, (_, j) => unavailable && !p.n_surrogates && i !== j ? null : arr[i * k + j]));
    const edge = e => ({ source: p.columns[e.source], target: p.columns[e.target], weight: e.weight,
      lag: e.lag, lag_seconds: e.lag / p.sampling_rate,
      p_value: p.n_surrogates ? e.p_value : null, adjusted_p_value: p.n_surrogates ? e.adjusted_p_value : null });
    const warnings = [
      'Statistical lead-lag relationships do not establish causation; correlation scores are absolute, not signed.',
      'Resonance depth is descriptive, not a significance test or calibrated probability.',
      'Circular-shift null assumes stationarity; seams and nonstationarity can distort inference.',
      'Browser surrogate screening uses mulberry32 with replacement across configurations. Python uses NumPy default_rng and supports other nulls; p-values need not match. Neither is a TTS test.',
      'This browser adapter does not include Python fractional differencing, peak confidence, or experimental mathematical features. Numerical peak ties can differ.'
    ];
    if (p.time_column === null) warnings.push('Sampling regularity was not checked: no time column selected.');
    if (p.difference) warnings.push('Analysis and plots describe first differences; one initial row supplies history.');
    if (!p.n_surrogates) warnings.push('Inference disabled: candidate edges are exploratory.');
    else if (r.minimum_attainable_p_value > p.alpha) warnings.push('Too few surrogate draws to reach alpha.');
    const provenance = { input_sha256: data.sha, input_rows: data.records.length, analyzed_rows: n,
      versions: { adapter: VERSION, engine_git_blob: ENGINE, depth: DRR.DEPTH_METHOD_VERSION, rng: 'mulberry32' },
      parameters: p, work_estimate: work, sampling_regularity: p.time_column === null ? 'unchecked' : 'validated' };
    if (p.timeline_step !== undefined) provenance.versions.timeline = 'lagged-correlation-v1';
    const run_id = await sha256(new TextEncoder().encode(JSON.stringify(provenance)));
    const payload = { schema_version: 'browser-csv-1.0', run_id, provenance, warnings, channels,
      rooting: { method: r.method, matrix_columns: p.columns, score_matrix: matrix(r.scores), effective_lag: matrix(r.lags),
        p_values: matrix(r.p_values, true), adjusted_p_values: matrix(r.adjusted_p_values, true),
        edge_threshold: r.edge_threshold, candidate_edges: r.candidate_edges.map(edge), significant_edges: r.significant_edges.map(edge),
        alpha: p.alpha, n_surrogates: p.n_surrogates, inference_available: p.n_surrogates > 0,
        minimum_attainable_p_value: p.n_surrogates ? r.minimum_attainable_p_value : null,
        null_assumption: 'Stationarity; circular shift preserves within-channel dependence except at the seam.',
        surrogate_sampling: 'independent uniform admissible configurations; with replacement between draws', correction: 'max_statistic' } };
    if (p.timeline_step !== undefined) {
      warnings.push('Descriptive timeline only. No window-level significance tests. Overlapping windows reuse samples. The whole-record screen does not correct for searching across windows. Noise also has a maximum. Absolute scores can miss polarity reversals.');
      payload.timeline = rootingTimeline(data, cols, p);
    }
    assertFinite(payload);
    const clear = r.significant_edges.map(e =>
      clearLead(cols[e.source], cols[e.target], e.lag, r.lags[e.target * k + e.source]));
    return { payload, plots: cols.map(envelope), clear };
  }
  return { VERSION, ENGINE, LIMITS, finiteNumber, parseCSV, loadBytes, suggest, fitSurrogates, longestLag, clearLead, duration, explain, validate, fftExact, spectrum, analyze };
});
