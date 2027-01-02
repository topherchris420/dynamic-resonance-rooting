/*
 * The live DRR lab on index.html.
 *
 * The lab simulates a three-channel system with a known answer, streams it,
 * and every WINDOW new samples runs the real operators from drr-engine.js:
 * resonance depth for each channel and rooting with 99 circular-shift
 * surrogates, once with lagged correlation and once with whitened correlation
 * on the same samples and seed. The notes quote the calibration study and
 * DRR-WR-001 from the JSON block that scripts/sync_site_evidence.py copies out of
 * results/expected. The charts of those studies are on evidence.html.
 */
(() => {
  'use strict';

  const DRR = window.DRR;
  const FS = 100;
  const WINDOW = 512;
  const DEPTH_WINDOW = 256;
  const MAX_LAG = 6;
  const SURROGATES = 99;
  const ALPHA = 0.05;
  const SAMPLES_PER_SECOND = 360;
  const SOURCE_HZ = 7;
  const DISTRACTOR_HZ = 11;
  const TWO_PI = Math.PI * 2;
  const COLORS = { acid: '#c9ff45', paper: '#e8e9e4', neutral: '#7d877f', muted: '#8b938b', line: 'rgba(232,233,228,0.13)', surface: '#0b100e' };
  const LANES = [
    { name: 'dim_0', role: 'source · 7 Hz + broadband', color: COLORS.acid },
    { name: 'dim_1', role: 'response', color: COLORS.paper },
    { name: 'dim_2', role: 'distractor · 11 Hz', color: COLORS.neutral },
  ];

  const $ = (selector) => document.querySelector(selector);
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  // ------------------------------------------------------------- the system

  const DEFAULTS = { coupling: 0.5, lag: 2, rhythm: 1.0, noise: 0.3 };
  const PRESETS = {
    default: DEFAULTS,
    weak: { ...DEFAULTS, coupling: 0.15 },
    none: { ...DEFAULTS, coupling: 0 },
    rhythm: { ...DEFAULTS, rhythm: 3, noise: 0.05 },
    noisy: { ...DEFAULTS, noise: 1.2 },
    memory: { ...DEFAULTS, rhythm: 0 },
  };
  const params = { ...DEFAULTS };
  // Both statistics run on every window; this one draws the graph.
  const STATISTICS = { lagged: 'lagged correlation', whitened: 'whitened correlation' };
  let shown = 'lagged';

  class System {
    constructor(seed) {
      this.rng = DRR.createRng(seed);
      this.phase = this.rng.next() * TWO_PI;
      this.phase2 = this.rng.next() * TWO_PI;
      this.broadband = 0;
      this.own = 0;
      this.history = new Float64Array(8);
      this.t = 0;
    }

    step() {
      const n = this.rng.normal;
      const { coupling, lag, rhythm, noise } = params;
      this.phase += (TWO_PI * SOURCE_HZ) / FS + 0.04 * n();
      this.broadband = 0.8 * this.broadband + 0.6 * n();
      const x0 = rhythm * Math.sin(this.phase) + this.broadband + noise * n();
      const delayed = this.t >= lag ? this.history[(this.t - lag) % 8] : 0;
      this.history[this.t % 8] = x0;
      // Unit-variance AR(1) scaled to dim_0's spread, so coupling is a mixing weight.
      this.own = 0.5 * this.own + 0.866 * n();
      const scale = Math.sqrt((rhythm * rhythm) / 2 + 1 + noise * noise);
      const x1 = coupling * delayed + Math.sqrt(1 - coupling * coupling) * this.own * scale + noise * n();
      this.phase2 += (TWO_PI * DISTRACTOR_HZ) / FS + 0.04 * n();
      const x2 = 0.7 * Math.sin(this.phase2) + 0.6 * n();
      this.t += 1;
      return [x0, x1, x2];
    }
  }

  const buffers = LANES.map(() => new Float64Array(WINDOW));
  let head = 0;
  let system = new System(20260925);
  let sinceAnalysis = 0;
  let windowsAnalyzed = 0;
  const counts = () => ({ hit: 0, miss: 0, falseAlarm: 0 });
  const tally = { runs: 0, lagged: counts(), whitened: counts() };

  function push(values) {
    for (let c = 0; c < LANES.length; c += 1) buffers[c][head] = values[c];
    head = (head + 1) % WINDOW;
  }

  function chronological(c) {
    const out = new Float64Array(WINDOW);
    for (let i = 0; i < WINDOW; i += 1) out[i] = buffers[c][(head + i) % WINDOW];
    return out;
  }

  function freshWindow() {
    for (let i = 0; i < 64; i += 1) system.step();
    for (let i = 0; i < WINDOW; i += 1) push(system.step());
    sinceAnalysis = 0;
  }

  // --------------------------------------------------------------- analysis

  const fmt = (value, digits = 2) => (Number.isFinite(value) ? value.toFixed(digits) : '—');

  let latest = null;

  // Judge one statistic's edges against the planted truth, as the tally counts them.
  function assess(rooting, truth) {
    const significant = rooting.significant_edges;
    const isTruthPair = (e) => truth && e.source === 0 && e.target === 1;
    const exact = significant.some((e) => isTruthPair(e) && e.lag === truth.lag);
    const rightPair = significant.some(isTruthPair);
    const extras = significant.filter((e) => !isTruthPair(e));
    let state = 'good';
    let status = 'Recovered the true edge';
    if (!truth) {
      state = extras.length ? 'bad' : 'good';
      status = extras.length ? 'False alarm: there is no real link' : 'Correctly silent';
    } else if (exact && extras.length) {
      state = 'partial'; status = 'Recovered it, plus an extra edge';
    } else if (!exact && rightPair) {
      state = 'partial'; status = 'Right direction, wrong lag';
    } else if (!exact && extras.length) {
      state = 'bad'; status = 'Reported the wrong edge';
    } else if (!exact) {
      state = 'partial'; status = 'Missed in this window';
    }
    return { significant, exact, extras, state, status };
  }

  function showFinding(foundSelector, statusSelector, verdict) {
    const found = $(foundSelector);
    found.replaceChildren();
    if (!verdict.significant.length) found.textContent = `No edge passes α = ${ALPHA}`;
    verdict.significant.slice(0, 3).forEach((e) => {
      const line = document.createElement('span');
      line.className = 'edge-line';
      line.innerHTML = `dim_${e.source} → dim_${e.target} <small>lag ${e.lag} · adjusted p ${e.adjusted_p_value.toFixed(3)}</small>`;
      found.append(line);
    });
    const statusEl = $(statusSelector);
    statusEl.dataset.state = verdict.state;
    statusEl.lastElementChild.textContent = verdict.status;
  }

  function showTally(truth) {
    $('#tally-runs').textContent = tally.runs;
    for (const [key, prefix] of [['lagged', '#tally-'], ['whitened', '#tally-whitened-']]) {
      $(`${prefix}hit`).textContent = truth ? tally[key].hit : '—';
      $(`${prefix}miss`).textContent = truth ? tally[key].miss : '—';
      $(`${prefix}false`).textContent = tally[key].falseAlarm;
    }
  }

  // Draw the chosen statistic's result in the graph.
  function showStatistic() {
    document.querySelectorAll('.stat-toggle [data-statistic]').forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset.statistic === shown));
    });
    if (!latest) return;
    renderGraph(latest.results[shown]);
    $('#edge-graph').setAttribute('data-shown', shown);
    $('#edge-graph').setAttribute('aria-label', `Rooting graph of the three channels, ${STATISTICS[shown]}`);
  }

  function analyze() {
    const columns = LANES.map((_, c) => chronological(c));
    const started = performance.now();
    windowsAnalyzed += 1;
    const rootingOptions = { maxLag: MAX_LAG, nSurrogates: SURROGATES, alpha: ALPHA, seed: windowsAnalyzed };
    const whitenedOptions = { ...rootingOptions, method: 'whitened_correlation' };
    const results = {
      lagged: DRR.rooting(columns, rootingOptions),
      whitened: DRR.rooting(columns, whitenedOptions),
    };
    const depths = columns.map((column) => DRR.depth(column, DEPTH_WINDOW, FS, null));
    const spectrum = DRR.welch(columns[0], FS, 256);
    const elapsed = performance.now() - started;
    sinceAnalysis = 0;
    const truth = params.coupling > 0 ? { source: 0, target: 1, lag: params.lag } : null;
    const verdicts = { lagged: assess(results.lagged, truth), whitened: assess(results.whitened, truth) };

    tally.runs += 1;
    for (const key of Object.keys(verdicts)) {
      if (truth) tally[key][verdicts[key].exact ? 'hit' : 'miss'] += 1;
      if (verdicts[key].extras.length) tally[key].falseAlarm += 1;
    }

    latest = {
      results, verdicts, depths, spectrum, columns, rootingOptions, whitenedOptions, truth,
      parameters: { ...params }, verdict: verdicts.lagged.status, index: windowsAnalyzed,
    };
    $('#save-window').disabled = false;

    showFinding('#verdict-found', '#verdict-status', verdicts.lagged);
    showFinding('#verdict-found-whitened', '#verdict-status-whitened', verdicts.whitened);
    showTally(truth);

    $('#engine-status').textContent = `Engine live · ${elapsed.toFixed(0)} ms per window`;

    showStatistic();
    renderDepth(depths);
    drawSpectrum();
  }

  function saveWindow() {
    if (!latest || restartTimer) return;
    const snapshot = latest;
    const record = {
      schema: 'drr-browser-window-v1',
      circular_sampler: 'uniform',
      scope: 'One synthetic browser window. This is not a benchmark or evidence of causation.',
      window_index: snapshot.index,
      sampling_rate_hz: FS,
      depth_window: DEPTH_WINDOW,
      welch_segment: 256,
      parameters: snapshot.parameters,
      ground_truth: snapshot.truth,
      channels: LANES.map((lane, i) => ({ name: lane.name, samples: Array.from(snapshot.columns[i]) })),
      analysis: {
        rooting_options: snapshot.rootingOptions,
        candidate_edges: snapshot.results.lagged.candidate_edges,
        significant_edges: snapshot.results.lagged.significant_edges,
        depths: snapshot.depths,
        welch_dim_0: { frequencies_hz: Array.from(snapshot.spectrum.freqs), psd: Array.from(snapshot.spectrum.psd) },
        verdict: snapshot.verdict,
        // The same window and seed analyzed with whitened correlation, for comparison.
        whitened: {
          rooting_options: snapshot.whitenedOptions,
          candidate_edges: snapshot.results.whitened.candidate_edges,
          significant_edges: snapshot.results.whitened.significant_edges,
          whitening: snapshot.results.whitened.whitening,
          verdict: snapshot.verdicts.whitened.status,
        },
      },
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(record, null, 2) + '\n'], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `drr-window-${snapshot.index}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    $('#save-window-status').textContent = `Saved analyzed window ${snapshot.index}.`;
  }

  function updateTruthAndNote() {
    $('#verdict-truth').innerHTML = params.coupling > 0
      ? `dim_0 → dim_1 <small>lag ${params.lag}</small>`
      : 'No link <small>coupling 0</small>';
    let note = 'Recovered means the exact edge and lag passed the max-statistic test. dim_0\'s memory can make lagged correlation also report dim_1 → dim_0; whitened correlation filters that memory out. Lower the coupling to find where power runs out.';
    if (params.coupling === 0) {
      const size = evidence && evidence.calibration.size[0];
      const measured = size ? ` The earlier separated-shift calibration study measured ${(size.circular_shift * 100).toFixed(1)}% on white noise.` : '';
      note = `Every edge reported now is a false alarm, by either statistic. The test uses a nominal 5% threshold; the observed rate depends on the signal settings.${measured}`;
    } else if (params.coupling <= 0.2) {
      note = 'The link is weak, so some windows will miss it. Watch the Missed counts: this is where detection power runs out for both statistics.';
    } else if (params.noise >= 1) {
      note = 'Heavy measurement noise can obscure the planted link. Watch how often DRR misses it or reports another edge; the 5% threshold is not a measured false-alarm rate for this preset.';
    } else if (params.rhythm >= 2.2) {
      note = 'A strong pure rhythm repeats every 14 samples, so a delayed copy also looks like an advanced one: watch lagged correlation report dim_1 → dim_0 too. Whitening removes each target\'s own rhythm before testing.';
    } else if (params.rhythm === 0) {
      note = 'With no rhythm, dim_0 is broadband red noise. Its memory makes dim_1 appear to lead it under lagged correlation. Whitened correlation filters each target\'s own memory out first, so watch its false alarms stay near zero. Lead–lag is still not causation.';
    }
    const measured = presetMeasurement();
    $('#verdict-note').textContent = measured ? `${note} ${measured}` : note;
  }

  // What DRR-WR-001 tallied over many windows of the preset now on screen.
  function presetMeasurement() {
    const study = evidence && evidence.whitened;
    const preset = Object.keys(PRESETS).find((name) => Object.keys(controls).every((key) => PRESETS[name][key] === params[key]));
    const row = study && preset && study.lab.find((r) => r.id === preset);
    if (!row) return '';
    const head = `Historical separated shifts. Over ${study.lab_trials} windows of this preset in ${study.study_id}`;
    if (row.lagged.exact_count === undefined) {
      return `${head}, lagged correlation raised ${row.lagged.false_alarm_count} false alarms and whitened correlation ${row.whitened.false_alarm_count}.`;
    }
    return `${head}, lagged correlation recovered the link in ${row.lagged.exact_count} and raised ${row.lagged.false_alarm_count} false alarms; whitened correlation recovered it in ${row.whitened.exact_count} and raised ${row.whitened.false_alarm_count}.`;
  }

  // ----------------------------------------------------------------- graph

  const NODES = [
    { x: 58, y: 64, label: 'dim_0' },
    { x: 262, y: 64, label: 'dim_1' },
    { x: 160, y: 196, label: 'dim_2' },
  ];
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const el = (name, attrs, text) => {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  };

  function renderGraph(rooting) {
    const svg = $('#edge-graph');
    svg.replaceChildren();
    const defs = el('defs');
    for (const [id, color] of [['arrow-sig', COLORS.acid], ['arrow-cand', COLORS.neutral]]) {
      const marker = el('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' });
      marker.append(el('path', { d: 'M0 0 L10 5 L0 10 z', fill: color }));
      defs.append(marker);
    }
    svg.append(defs);

    const k = NODES.length;
    const significant = new Set(rooting.significant_edges.map((e) => e.source * k + e.target));
    const candidate = new Set(rooting.candidate_edges.map((e) => e.source * k + e.target));
    const labels = [];
    for (let s = 0; s < k; s += 1) {
      for (let d = 0; d < k; d += 1) {
        if (s === d) continue;
        const a = NODES[s];
        const b = NODES[d];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const length = Math.hypot(dx, dy);
        const ux = dx / length;
        const uy = dy / length;
        const bend = 16;
        const start = { x: a.x + ux * 28 - uy * 6, y: a.y + uy * 28 + ux * 6 };
        const end = { x: b.x - ux * 30 - uy * 6, y: b.y - uy * 30 + ux * 6 };
        const control = { x: (start.x + end.x) / 2 - uy * bend, y: (start.y + end.y) / 2 + ux * bend };
        const index = s * k + d;
        const isSig = significant.has(index);
        const isCand = candidate.has(index);
        const path = el('path', {
          d: `M${start.x} ${start.y} Q${control.x} ${control.y} ${end.x} ${end.y}`,
          fill: 'none',
          stroke: isSig ? COLORS.acid : COLORS.neutral,
          'stroke-width': isSig ? 2.5 : 1.25,
          'stroke-linecap': 'round',
          opacity: isSig ? 1 : isCand ? 0.6 : 0.18,
          'marker-end': isSig ? 'url(#arrow-sig)' : isCand ? 'url(#arrow-cand)' : '',
        });
        path.append(el('title', {}, `dim_${s} → dim_${d}: score ${rooting.scores[index].toFixed(3)}, lag ${rooting.lags[index]}, adjusted p ${Number.isFinite(rooting.adjusted_p_values[index]) ? rooting.adjusted_p_values[index].toFixed(3) : 'n/a'}`));
        svg.append(path);
        if (isSig) {
          labels.push(el('text', {
            x: control.x - uy * 6, y: control.y + ux * 6, 'text-anchor': 'middle', 'dominant-baseline': 'middle',
            fill: COLORS.paper, 'font-size': 11, 'font-family': 'DM Mono, monospace',
          }, `lag ${rooting.lags[index]} · p ${rooting.adjusted_p_values[index].toFixed(2)}`));
        }
      }
    }
    NODES.forEach((node, i) => {
      svg.append(el('circle', { cx: node.x, cy: node.y, r: 24, fill: '#111815', stroke: LANES[i].color, 'stroke-width': 1.5 }));
      svg.append(el('text', { x: node.x, y: node.y + 1, 'text-anchor': 'middle', 'dominant-baseline': 'middle', fill: COLORS.paper, 'font-size': 12, 'font-family': 'DM Mono, monospace' }, node.label));
    });
    labels.forEach((label) => {
      const halo = label.cloneNode(true);
      halo.setAttribute('stroke', COLORS.surface);
      halo.setAttribute('stroke-width', 5);
      halo.setAttribute('stroke-linejoin', 'round');
      svg.append(halo, label);
    });
  }

  // ----------------------------------------------------------------- depth

  const COMPONENTS = [
    ['spectral_concentration', 'Spectral concentration'],
    ['temporal_persistence', 'Temporal persistence'],
    ['phase_coherence', 'Phase coherence'],
    ['amplitude_stability', 'Amplitude stability'],
  ];

  function renderDepth(depths) {
    $('#depth-value').textContent = fmt(depths[0].resonance_depth);
    const list = $('#depth-meters');
    if (!list.children.length) {
      for (const [, label] of COMPONENTS) {
        const item = document.createElement('li');
        item.innerHTML = `<span>${label}</span><b>—</b><span class="meter"><i></i></span>`;
        list.append(item);
      }
    }
    COMPONENTS.forEach(([key], i) => {
      const value = depths[0].components[key];
      const item = list.children[i];
      item.querySelector('b').textContent = fmt(value);
      item.querySelector('.meter i').style.width = `${(value * 100).toFixed(1)}%`;
    });
    $('#depth-others').textContent = `dim_1 ${fmt(depths[1].resonance_depth)} · dim_2 ${fmt(depths[2].resonance_depth)} · target ${fmt(depths[0].target_frequency)} Hz`;
  }

  // --------------------------------------------------------------- canvases

  function fit(canvas) {
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const { width, height } = canvas.getBoundingClientRect();
    if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
    }
    const context = canvas.getContext('2d');
    context.setTransform(scale, 0, 0, scale, 0, 0);
    return { context, width, height };
  }

  const laneScale = [3, 3, 3];

  function drawTraces() {
    const { context, width, height } = fit($('#trace-canvas'));
    context.clearRect(0, 0, width, height);
    const laneHeight = height / LANES.length;
    const left = 12;
    const plotWidth = width - left - 12;
    LANES.forEach((lane, c) => {
      const top = c * laneHeight;
      const mid = top + laneHeight / 2 + 8;
      let peak = 0;
      for (let i = 0; i < WINDOW; i += 1) peak = Math.max(peak, Math.abs(buffers[c][i]));
      laneScale[c] = 0.9 * laneScale[c] + 0.1 * Math.max(peak, 1e-6);
      const gain = (laneHeight * 0.36) / laneScale[c];
      context.strokeStyle = COLORS.line;
      context.lineWidth = 1;
      context.beginPath();
      context.moveTo(left, mid);
      context.lineTo(left + plotWidth, mid);
      context.stroke();
      context.fillStyle = COLORS.muted;
      context.font = '11px "DM Mono", monospace';
      context.fillText(`${lane.name} · ${lane.role}`, left, top + 18);
      context.strokeStyle = lane.color;
      context.lineWidth = 1.5;
      context.lineJoin = 'round';
      context.beginPath();
      for (let i = 0; i < WINDOW; i += 1) {
        const x = left + (i / (WINDOW - 1)) * plotWidth;
        const y = mid - buffers[c][(head + i) % WINDOW] * gain;
        if (i === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      }
      context.stroke();
    });
  }

  function drawSpectrum() {
    if (!latest) return;
    const { context, width, height } = fit($('#spectrum-canvas'));
    context.clearRect(0, 0, width, height);
    const { freqs, psd } = latest.spectrum;
    const pad = { left: 50, right: 12, top: 12, bottom: 24 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    let max = 0;
    for (let i = 1; i < psd.length; i += 1) max = Math.max(max, psd[i]);
    const floor = -40;
    const db = (p) => Math.max(floor, 10 * Math.log10(Math.max(p, 1e-30) / max));
    const x = (f) => pad.left + (f / (FS / 2)) * plotW;
    const y = (d) => pad.top + (d / floor) * plotH;

    context.font = '10.5px "DM Mono", monospace';
    context.fillStyle = COLORS.muted;
    context.strokeStyle = COLORS.line;
    context.lineWidth = 1;
    for (const d of [0, -20, -40]) {
      context.beginPath(); context.moveTo(pad.left, y(d)); context.lineTo(width - pad.right, y(d)); context.stroke();
      context.textAlign = 'right'; context.fillText(`${d < 0 ? '−' : ''}${Math.abs(d)} dB`, pad.left - 6, y(d) + 3);
    }
    context.textAlign = 'center';
    for (const f of [0, 10, 20, 30, 40]) context.fillText(`${f}`, x(f), height - 6);
    context.textAlign = 'right';
    context.fillText('50 Hz', width - pad.right, height - 6);

    context.beginPath();
    context.moveTo(x(freqs[1]), y(floor));
    for (let i = 1; i < psd.length; i += 1) context.lineTo(x(freqs[i]), y(db(psd[i])));
    context.lineTo(x(freqs[psd.length - 1]), y(floor));
    context.closePath();
    context.fillStyle = 'rgba(201,255,69,0.1)';
    context.fill();
    context.beginPath();
    for (let i = 1; i < psd.length; i += 1) {
      if (i === 1) context.moveTo(x(freqs[i]), y(db(psd[i])));
      else context.lineTo(x(freqs[i]), y(db(psd[i])));
    }
    context.strokeStyle = COLORS.acid;
    context.lineWidth = 2;
    context.lineJoin = 'round';
    context.stroke();

    const target = latest.depths[0].target_frequency;
    if (target > 0) {
      context.strokeStyle = COLORS.paper;
      context.lineWidth = 1;
      context.beginPath(); context.moveTo(x(target), pad.top); context.lineTo(x(target), y(floor)); context.stroke();
      context.fillStyle = COLORS.paper;
      context.textAlign = target > 38 ? 'right' : 'left';
      context.fillText(`${target.toFixed(2)} Hz`, x(target) + (target > 38 ? -6 : 6), pad.top + 10);
      $('#spectrum-peak').textContent = `peak ${target.toFixed(2)} Hz · true ${SOURCE_HZ} Hz`;
    }
  }

  // --------------------------------------------------------------- streaming

  let running = !reducedMotion.matches;
  let frame = 0;
  let lastTime = 0;
  let carry = 0;
  let onScreen = true;

  function tick(time) {
    const dt = lastTime ? Math.min(0.1, (time - lastTime) / 1000) : 0;
    lastTime = time;
    // Don't advance or score a buffer under newly changed conditions until
    // it has been replaced with a complete window at those settings.
    if (restartTimer) {
      if (running) frame = requestAnimationFrame(tick);
      return;
    }
    carry += dt * SAMPLES_PER_SECOND;
    const steps = Math.floor(carry);
    carry -= steps;
    for (let i = 0; i < steps; i += 1) push(system.step());
    sinceAnalysis += steps;
    if (sinceAnalysis >= WINDOW) analyze();
    drawTraces();
    updateProgress();
    if (running) frame = requestAnimationFrame(tick);
  }

  function updateProgress() {
    const remaining = Math.max(0, WINDOW - sinceAnalysis);
    $('#next-analysis').textContent = running ? `next analysis in ${remaining} samples` : 'stream paused';
    $('#window-progress').style.width = `${((sinceAnalysis / WINDOW) * 100).toFixed(1)}%`;
  }

  function setRunning(next) {
    running = next;
    document.body.classList.toggle('paused', !running);
    const button = $('#motion-button');
    button.setAttribute('aria-pressed', String(!running));
    button.lastElementChild.textContent = running ? 'Pause stream' : 'Resume stream';
    cancelAnimationFrame(frame);
    lastTime = 0;
    if (running) { if (onScreen) frame = requestAnimationFrame(tick); } else { drawTraces(); updateProgress(); }
  }

  function restart() {
    clearTimeout(restartTimer);
    restartTimer = 0;
    tally.runs = 0; tally.lagged = counts(); tally.whitened = counts();
    freshWindow();
    analyze();
    drawTraces();
    updateProgress();
    updateTruthAndNote();
  }

  // ---------------------------------------------------------------- controls

  const controls = {
    coupling: (v) => v.toFixed(2),
    lag: (v) => `${v} sample${v === 1 ? '' : 's'}`,
    rhythm: (v) => v.toFixed(1),
    noise: (v) => v.toFixed(2),
  };
  let restartTimer = 0;

  // Keep the current setup in the address bar so it can be shared or bookmarked.
  function syncUrl() {
    const query = new URLSearchParams();
    for (const name of Object.keys(controls)) {
      if (params[name] !== DEFAULTS[name]) query.set(name, String(params[name]));
    }
    if (shown !== 'lagged') query.set('statistic', shown);
    const search = query.toString();
    const url = `${location.pathname}${search ? `?${search}` : ''}${location.hash}`;
    try { history.replaceState(null, '', url); } catch (error) { /* file:// or sandboxed */ }
  }

  function markPreset() {
    document.querySelectorAll('.preset').forEach((button) => {
      const preset = PRESETS[button.dataset.preset];
      const active = Object.keys(controls).every((name) => preset[name] === params[name]);
      button.setAttribute('aria-pressed', String(active));
    });
  }

  function paramsChanged() {
    updateTruthAndNote();
    markPreset();
    syncUrl();
    clearTimeout(restartTimer);
    $('#save-window').disabled = true;
    restartTimer = setTimeout(restart, 120);
  }

  function setControl(name, value) {
    const input = document.getElementById(name);
    input.value = String(value);
    // The browser clamps and snaps to the slider's range and step.
    params[name] = Number(input.value);
    document.getElementById(`${name}-out`).textContent = controls[name](params[name]);
  }

  function applyParams(next) {
    for (const name of Object.keys(controls)) setControl(name, next[name]);
    paramsChanged();
  }

  for (const name of Object.keys(controls)) {
    document.getElementById(name).addEventListener('input', (event) => {
      setControl(name, event.target.value);
      paramsChanged();
    });
  }
  document.querySelectorAll('.preset').forEach((button) => {
    button.addEventListener('click', () => applyParams(PRESETS[button.dataset.preset]));
  });
  $('#reset-lab').addEventListener('click', () => applyParams(DEFAULTS));
  $('#copy-link').addEventListener('click', async () => {
    syncUrl();
    const button = $('#copy-link');
    let message = 'Link copied';
    try {
      await navigator.clipboard.writeText(location.href);
    } catch (error) {
      message = 'Copy the address bar';
    }
    button.textContent = message;
    $('#save-window-status').textContent = message === 'Link copied' ? 'Link to these settings copied.' : 'Copy failed; the address bar holds a link to these settings.';
    setTimeout(() => { button.textContent = 'Copy link'; }, 1800);
  });

  // Settings shared through the URL, e.g. ?coupling=0.15#lab
  {
    const shared = new URLSearchParams(location.search);
    const requested = {};
    for (const name of Object.keys(controls)) {
      const value = Number(shared.get(name));
      if (shared.has(name) && Number.isFinite(value)) requested[name] = value;
    }
    if (Object.keys(requested).length) {
      for (const [name, value] of Object.entries(requested)) setControl(name, value);
      // restart() renders the verdict after the evidence data is initialized.
    }
    if (shared.get('statistic') === 'whitened') shown = 'whitened';
    markPreset();
    showStatistic();
  }
  document.querySelectorAll('.stat-toggle [data-statistic]').forEach((button) => {
    button.addEventListener('click', () => {
      shown = button.dataset.statistic;
      showStatistic();
      syncUrl();
    });
  });
  $('#new-window').addEventListener('click', () => {
    if (restartTimer) { restart(); return; }
    freshWindow(); analyze(); drawTraces(); updateProgress();
  });
  $('#save-window').addEventListener('click', saveWindow);
  $('#lab-controls').addEventListener('submit', (event) => event.preventDefault());
  $('#motion-button').addEventListener('click', () => setRunning(!running));
  reducedMotion.addEventListener('change', (event) => setRunning(!event.matches));
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) cancelAnimationFrame(frame);
    else if (running && onScreen) { lastTime = 0; frame = requestAnimationFrame(tick); }
  });
  window.addEventListener('resize', () => { drawTraces(); drawSpectrum(); });
  // Stream only while the lab is on screen.
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      onScreen = entry.isIntersecting;
      cancelAnimationFrame(frame);
      if (running && onScreen) { lastTime = 0; frame = requestAnimationFrame(tick); }
    }).observe($('#lab'));
  }

  // ---------------------------------------------------------------- evidence

  // The notes quote what the calibration studies measured for these settings.
  let evidence = null;
  try {
    evidence = JSON.parse($('#evidence-data').textContent);
  } catch (error) {
    evidence = null;
  }

  // -------------------------------------------------------------------- start

  // Following a link in the phone menu to a section of this page closes the menu.
  $('#site-nav').addEventListener('click', () => { $('#site-nav').hidePopover?.(); });

  restart();
  setRunning(running);
})();
