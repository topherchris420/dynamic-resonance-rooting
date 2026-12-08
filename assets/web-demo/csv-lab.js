'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const make = (tag, value) => { const el = document.createElement(tag); if (value !== undefined) el.textContent = value; return el; };
  const status = value => { $('status').textContent = value; };
  const config = $('configuration');
  let worker = null, timer = null, header = [], rows = 0, payload = null, busy = false, exportUrl = null;
  const stopTimer = () => { clearTimeout(timer); timer = null; };
  function clearResults() {
    payload = null; $('results').hidden = true; $('export').disabled = true;
    $('guide-results').hidden = true;
    for (const id of ['guide-observed', 'guide-control']) $(id).textContent = '';
    for (const id of ['warnings', 'waveforms', 'diagnostics', 'edges', 'run-summary', 'edge-summary']) $(id).replaceChildren();
    if (exportUrl) { URL.revokeObjectURL(exportUrl); exportUrl = null; }
  }
  function reset(message = 'Choose a CSV to begin.') {
    stopTimer(); if (worker) worker.terminate(); worker = null; header = []; rows = 0; busy = false;
    $('csv-file').value = '';
    $('load-example').textContent = 'Load example CSV';
    $('guide-prompt').hidden = true;
    $('run').removeAttribute('aria-describedby');
    $('csv-file').disabled = false; config.disabled = true;
    $('channels').replaceChildren(); $('time-column').replaceChildren(new Option('None (regularity unchecked)', ''));
    $('file-summary').textContent = 'No file loaded.'; $('budget').textContent = 'Work estimate appears once settings are complete.';
    $('sampling-rate').value = ''; $('window-size').value = '256'; $('max-lag').value = '4';
    $('surrogates').value = '0'; $('seed').value = '42'; $('alpha').value = '0.05'; $('difference').value = 'false';
    clearResults(); status(message);
  }
  function armTimeout() { stopTimer(); timer = setTimeout(() => reset('Local operation exceeded the 30-second limit. No result was retained; select the file again with smaller settings.'), 30000); }
  function number(id) {
    const input = $(id); if (input.value.trim() === '' || !Number.isFinite(input.valueAsNumber)) throw new Error('Enter a valid number for every numeric setting.');
    return input.valueAsNumber;
  }
  function settings() {
    const columns = Array.from($('channels').querySelectorAll('input:checked'), x => header[Number(x.value)]);
    return { columns, time_column: $('time-column').value === '' ? null : header[Number($('time-column').value)],
      sampling_rate: number('sampling-rate'), window_size: Number($('window-size').value), max_lag: number('max-lag'),
      n_surrogates: number('surrogates'), random_state: number('seed'), alpha: number('alpha'), difference: $('difference').value === 'true' };
  }
  function updateBudget() {
    const k = $('channels').querySelectorAll('input:checked').length, n = rows - Number($('difference').value === 'true');
    const lag = $('max-lag').valueAsNumber, sur = $('surrogates').valueAsNumber;
    const work = (sur + 1) * n * lag * (k * k + 6 * k);
    $('budget').textContent = k >= 2 && Number.isFinite(work) && work > 0 ? `Estimated rooting work: ${work.toLocaleString('en-US')} / 100,000,000 units. ${work > 100000000 ? 'Reduce settings before running.' : 'Actual runtime depends on your device.'}` : 'Select at least two signals and valid settings.';
  }
  function renderHeader(message, isExample) {
    header = message.header; rows = message.rows;
    const size = `${rows.toLocaleString('en-US')} rows · ${header.length} columns.`;
    $('file-summary').textContent = isExample ? `Synthetic example · ${size}` : `${size} Select signals explicitly.`;
    const opts = $('time-column');
    header.forEach((name, i) => {
      const label = make('label'); const box = make('input'); box.type = 'checkbox'; box.value = String(i);
      label.append(box, make('span', name)); $('channels').append(label); opts.add(new Option(name, String(i)));
      if (isExample) {
        box.disabled = name === 'time_seconds';
        box.checked = !box.disabled;
        if (box.disabled) opts.value = box.value;
      }
    });
    const defaultWindow = Math.min(256, 2 ** Math.floor(Math.log2(rows)));
    $('window-size').value = String(defaultWindow);
    config.disabled = false; $('csv-file').disabled = false; busy = false;
    if (isExample) {
      $('sampling-rate').value = '100';
      $('surrogates').value = '99';
      $('load-example').textContent = 'Reload example CSV';
      $('guide-prompt').hidden = false;
      $('run').setAttribute('aria-describedby', 'guide-prompt');
      status('Example ready. Run local analysis to measure the delay.');
      $('run').focus();
    } else {
      $('load-example').textContent = 'Replace with example CSV';
      status('File loaded locally. Select signals and enter the sampling rate.');
    }
    updateBudget();
  }
  function fmt(value) { return value === null || value === undefined ? 'n/a' : Number(value).toPrecision(5); }
  function tableRow(parent, cells) { const tr = make('tr'); cells.forEach(v => tr.append(make('td', String(v)))); parent.append(tr); }
  function showExampleResult(parameters, rooting) {
    const hasPair = parameters.columns.includes('drive') && parameters.columns.includes('echo');
    const edge = rooting.candidate_edges.find(e => e.source === 'drive' && e.target === 'echo');
    let observed = 'Select both drive and echo to measure the planted delay.';
    if (edge) {
      observed = `DRR found drive leading echo by ${edge.lag} ${edge.lag === 1 ? 'sample' : 'samples'} (${Number((edge.lag_seconds * 1000).toPrecision(5))} ms).`;
      if (rooting.inference_available) {
        const passed = edge.adjusted_p_value <= rooting.alpha;
        observed += ` This edge ${passed ? 'passed' : 'did not pass'} the exploratory screen (adjusted p = ${Number(edge.adjusted_p_value.toPrecision(5))}).`;
      }
    } else if (hasPair) {
      observed = 'The drive-to-echo edge did not reach the candidate threshold with these settings.';
    }
    $('guide-observed').textContent = observed;
    let control = '';
    if (!rooting.inference_available) {
      control = 'The surrogate screen is off. Candidate edges are descriptive.';
    } else if (parameters.columns.includes('control')) {
      const passed = rooting.significant_edges.some(e => e.source === 'control' || e.target === 'control');
      control = passed ? 'An edge involving control passed even though it was generated independently.'
        : 'No edge involving control passed the exploratory screen in this run.';
    }
    $('guide-control').textContent = control;
    $('guide-control').hidden = !control;
    $('guide-range').hidden = !hasPair || parameters.max_lag >= 3;
    $('short-lag').hidden = !hasPair || parameters.max_lag <= 1;
    $('guide-results').hidden = false;
  }
  function render(message, isExample) {
    clearResults(); payload = message.payload; const p = payload.provenance.parameters, r = payload.rooting;
    $('run-summary').textContent = `${payload.provenance.analyzed_rows} observations · ${p.columns.length} channels · ${p.sampling_rate} Hz · ${r.inference_available ? 'Exploratory browser surrogate screening' : 'Descriptive only, inference disabled'}`;
    payload.warnings.forEach(w => $('warnings').append(make('p', w)));
    payload.channels.forEach((c, i) => {
      const d = c.depth.components, plot = message.plots[i];
      tableRow($('diagnostics'), [c.name, fmt(c.dominant_frequency_hz), fmt(c.depth.resonance_depth), fmt(d.spectral_concentration), fmt(d.temporal_persistence), fmt(d.phase_coherence), fmt(d.amplitude_stability)]);
      const figure = make('figure'); const caption = make('figcaption', `${c.name} · range ${fmt(plot.min)} to ${fmt(plot.max)} · 0 to ${fmt((payload.provenance.analyzed_rows - 1) / p.sampling_rate)} s`);
      const canvas = make('canvas'); canvas.width = 960; canvas.height = 120; canvas.setAttribute('role','img'); canvas.setAttribute('aria-label', caption.textContent + ', min-max waveform envelope'); figure.append(caption, canvas); $('waveforms').append(figure);
      const ctx = canvas.getContext('2d'); if (!ctx) return;
      const w = canvas.width, h = canvas.height, range = plot.max - plot.min;
      const y = v => h - 8 - (v - plot.min) / range * (h - 16);
      ctx.strokeStyle = '#8be6d9'; ctx.lineWidth = 2; ctx.beginPath();
      plot.bins.forEach(([lo, hi], j) => { const x = 3 + (w - 6) * j / Math.max(1, plot.bins.length - 1); const a = y(hi), b = y(lo); ctx.moveTo(x, a); ctx.lineTo(x, Math.max(a + 1, b)); }); ctx.stroke();
      ctx.beginPath(); plot.bins.forEach(([lo, hi], j) => { const x = 3 + (w - 6) * j / Math.max(1, plot.bins.length - 1); const mid = y((lo + hi) / 2); if (j) ctx.lineTo(x, mid); else ctx.moveTo(x, mid); }); ctx.stroke();
    });
    $('edge-summary').textContent = !r.inference_available ? 'Inference disabled. Candidate edges are descriptive.' : `${r.significant_edges.length} candidate edge(s) passed the exploratory screen. Minimum attainable p = ${fmt(r.minimum_attainable_p_value)}. No passing edge does not establish absence of a relationship.`;
    r.candidate_edges.forEach(e => tableRow($('edges'), [e.source, e.target, fmt(e.weight), e.lag, fmt(e.lag_seconds), fmt(e.adjusted_p_value), !r.inference_available ? 'Not tested' : e.adjusted_p_value <= r.alpha ? 'Pass' : 'No pass']));
    $('results').hidden = false; $('export').disabled = false; status('Local analysis complete. Results are not saved unless you export them.');
    if (isExample) {
      payload.synthetic_example = {
        id: 'drive-echo-v1', source: 'drive', target: 'echo', planted_lag_samples: 3, independent_channel: 'control'
      };
      showExampleResult(p, r);
      $('results-title').focus();
    }
  }
  function loadSource(file) {
    const isExample = file === null;
    reset('Reading file locally…');
    if (file && file.size > 2 * 1024 * 1024) { reset('File exceeds 2 MiB; no data was read.'); return; }
    if (!window.isSecureContext || !window.Worker || !window.crypto?.subtle) { reset('Use HTTPS or localhost with Web Workers and Web Crypto.'); return; }
    try { worker = new Worker('csv-worker.js'); } catch (_) { reset('Could not start a local worker. Use HTTPS or localhost.'); return; }
    const current = worker; busy = true; $('csv-file').disabled = true; status('Reading file locally…'); armTimeout();
    current.onmessage = ({ data }) => {
      if (worker !== current) return;
      stopTimer(); busy = false; $('csv-file').disabled = false;
      if (data.type === 'loaded') { renderHeader(data, isExample); }
      else if (data.type === 'result') { config.disabled = false; render(data, isExample); }
      else if (data.type === 'error' && rows) { config.disabled = false; clearResults(); status(data.message); }
      else reset(data.message || 'Local worker failed.');
    };
    current.onerror = () => { if (worker === current) reset('Local worker failed. No result was retained.'); };
    current.onmessageerror = () => { if (worker === current) reset('Could not read the worker response.'); };
    current.postMessage(isExample ? { type: 'load-example' } : { type: 'load', file });
  }
  $('load-example').addEventListener('click', () => loadSource(null));
  $('csv-file').addEventListener('change', () => {
    const file = $('csv-file').files[0];
    if (file) loadSource(file);
  });
  config.addEventListener('input', () => {
    if (busy) return;
    const time = $('time-column').value;
    for (const box of $('channels').querySelectorAll('input')) { box.disabled = time !== '' && box.value === time; if (box.disabled) box.checked = false; }
    clearResults(); updateBudget(); status('Settings changed. Run analysis to update results.');
  });
  function runAnalysis() {
    if (!worker || busy || !rows) return;
    clearResults(); let p;
    try { p = settings(); } catch (error) { status(error.message); return; }
    busy = true; config.disabled = true; $('csv-file').disabled = true; status('Computing in a local worker…'); armTimeout(); worker.postMessage({ type: 'run', settings: p });
  }
  $('run').addEventListener('click', runAnalysis);
  $('short-lag').addEventListener('click', () => {
    $('max-lag').value = '1';
    updateBudget();
    runAnalysis();
  });
  $('reset').addEventListener('click', () => reset());
  $('export').addEventListener('click', () => {
    if (!payload) return;
    if (exportUrl) URL.revokeObjectURL(exportUrl);
    exportUrl = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2) + '\n'], { type: 'application/json' }));
    const url = exportUrl, a = make('a'); a.href = url; a.download = `drr-browser-${payload.run_id.slice(0, 12)}.json`; document.body.append(a); a.click(); a.remove();
    setTimeout(() => { URL.revokeObjectURL(url); if (exportUrl === url) exportUrl = null; }, 1000);
  });
  window.addEventListener('pagehide', () => reset());
  reset();
})();
