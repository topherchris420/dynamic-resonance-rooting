'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const make = (tag, value) => { const el = document.createElement(tag); if (value !== undefined) el.textContent = value; return el; };
  const status = (value, problem = false) => { $('status').textContent = value; $('status').classList.toggle('problem', problem); };
  const config = $('configuration');
  const slider = $('window-index'), chart = $('timeline-plot');
  let worker = null, timer = null, header = [], rows = 0, payload = null, busy = false, copiesEdited = false, exportUrl = null;
  const stopTimer = () => { clearTimeout(timer); timer = null; };
  function clearResults() {
    payload = null; $('results').hidden = true; $('export').disabled = true;
    $('timeline').hidden = true;
    chart.getContext('2d')?.clearRect(0, 0, chart.width, chart.height);
    for (const id of ['timeline-legend', 'window-detail', 'timeline-summary', 'reversal-note']) $(id).replaceChildren();
    slider.removeAttribute('aria-valuetext');
    slider.max = '1'; slider.value = '1';
    $('guide-results').hidden = true;
    for (const id of ['guide-observed', 'guide-control']) $(id).textContent = '';
    $('longer-lag').hidden = $('further-note').hidden = true;
    for (const id of ['results-title', 'answer', 'warnings', 'caveats', 'waveforms', 'diagnostics', 'edges', 'run-summary', 'edge-summary']) $(id).replaceChildren();
    if (exportUrl) { URL.revokeObjectURL(exportUrl); exportUrl = null; }
  }
  function reset(message = 'Choose a CSV to begin.', problem = false) {
    stopTimer(); if (worker) worker.terminate(); worker = null; header = []; rows = 0; busy = false;
    $('csv-file').value = '';
    $('load-example').textContent = 'Load example CSV';
    $('guide-prompt').hidden = true;
    $('run').removeAttribute('aria-describedby');
    $('csv-file').disabled = false; config.disabled = true; document.body.classList.remove('computing');
    $('read-note').textContent = $('rate-note').textContent = $('lag-note').textContent = '';
    $('expert').open = $('numbers').open = false; copiesEdited = false;
    $('channels').replaceChildren(); $('time-column').replaceChildren(new Option('None (regularity unchecked)', ''));
    $('file-summary').textContent = 'No file loaded.'; $('budget').textContent = 'Work estimate appears once settings are complete.';
    $('sampling-rate').value = ''; $('window-size').value = '256'; $('max-lag').value = '4';
    $('timeline-enabled').checked = false; $('timeline-step').disabled = true;
    $('timeline-step').max = '256'; $('timeline-step').value = '128';
    $('surrogates').value = '99'; $('seed').value = '42'; $('alpha').value = '0.05'; $('difference').value = 'false';
    clearResults(); status(message, problem);
  }
  function armTimeout() { stopTimer(); timer = setTimeout(() => reset('Local operation exceeded the 30-second limit. No result was retained; select the file again with smaller settings.', true), 30000); }
  function number(id) {
    const input = $(id); if (input.value.trim() === '' || !Number.isFinite(input.valueAsNumber)) {
      if (input.closest('#expert')) $('expert').open = true;
      input.focus();
      throw new Error(id === 'sampling-rate' ? 'Enter the sampling rate, in samples per second.' : 'Enter a valid number for every numeric setting.');
    }
    return input.valueAsNumber;
  }
  function settings() {
    const columns = Array.from($('channels').querySelectorAll('input:checked'), x => header[Number(x.value)]);
    return { columns, time_column: $('time-column').value === '' ? null : header[Number($('time-column').value)],
      ...($('timeline-enabled').checked ? { timeline_step: number('timeline-step') } : {}),
      sampling_rate: number('sampling-rate'), window_size: Number($('window-size').value), max_lag: number('max-lag'),
      n_surrogates: number('surrogates'), random_state: number('seed'), alpha: number('alpha'), difference: $('difference').value === 'true' };
  }
  // Until someone sets the number of copies, use as many as this recording allows.
  function fitCopies() {
    const { samples, signals, lag, timeline } = shape();
    if (!copiesEdited && signals >= 2 && Number.isInteger(lag) && lag > 0)
      $('surrogates').value = String(DRRCSV.fitSurrogates(samples, signals, lag, timeline));
  }
  function shape() {
    const samples = rows - Number($('difference').value === 'true');
    const size = Number($('window-size').value), step = $('timeline-step').valueAsNumber;
    const windows = $('timeline-enabled').checked && step >= 1 ? 1 + Math.floor((samples - size) / step) : 0;
    return { samples, signals: $('channels').querySelectorAll('input:checked').length,
      lag: $('max-lag').valueAsNumber, timeline: Math.max(0, windows) * size };
  }
  function longestDelay() {
    const { samples, signals } = shape();
    const longest = DRRCSV.longestLag(samples, Math.max(2, signals));
    return $('timeline-enabled').checked ? Math.min(longest, Number($('window-size').value) - 3) : longest;
  }
  function describeTiming() {
    const rate = $('sampling-rate').valueAsNumber, lag = $('max-lag').valueAsNumber;
    $('lag-note').textContent = rate > 0 && lag > 0
      ? `${lag} sample${lag === 1 ? '' : 's'} at this rate is ${DRRCSV.duration(lag / rate)}. This file allows up to ${longestDelay()}.` : '';
  }
  function updateBudget() {
    const k = $('channels').querySelectorAll('input:checked').length, n = rows - Number($('difference').value === 'true');
    const lag = $('max-lag').valueAsNumber, sur = $('surrogates').valueAsNumber;
    const size = Number($('window-size').value), step = $('timeline-step').valueAsNumber;
    $('timeline-step').disabled = !$('timeline-enabled').checked;
    $('timeline-step').max = String(size);
    let count = 0, prefix = '';
    if ($('timeline-enabled').checked) {
      if (!Number.isInteger(step) || step < 1 || step > size || size > n || lag > size - 3) {
        $('budget').textContent = `Choose a window that fits, an integer step from 1 to ${size} and a lag up to ${Math.min(128, size - 3)}.`;
        return;
      }
      count = 1 + Math.floor((n - size) / step);
      prefix = `${count} windows, ${(n - size) % step} trailing samples. `;
      if (count > 512) prefix += 'Above the 512-window limit. Increase the step. ';
    }
    const work = ((sur + 1) * n + count * size) * lag * (k * k + 6 * k);
    $('budget').textContent = k >= 2 && Number.isFinite(work) && work > 0 ? prefix + `Estimated rooting work: ${work.toLocaleString('en-US')} / 100,000,000 units. ${work > 100000000 ? 'Reduce settings before running.' : 'Actual runtime depends on your device.'}` : 'Select at least two signals and valid settings.';
  }
  function describeFile({ columns, left_out, skipped, time_column, sampling_rate }) {
    const quote = names => names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names.join('');
    const said = [];
    if (columns.length >= 2) said.push(`Found ${columns.length} signals.`);
    else said.push(`DRR needs two signals to compare, and found ${columns.length ? 'only ' + columns[0] : 'none'}.`);
    if (left_out.length) said.push(`Only ${columns.length} fit at once, so ${quote(left_out)} ${left_out.length === 1 ? 'is' : 'are'} not ticked.`);
    const rest = skipped.filter(s => s.name !== time_column);
    if (rest.length) said.push('Skipped ' + rest.map(s => `${s.name} (${s.reason})`).join(', ') + '.');
    $('read-note').textContent = said.join(' ');
    if (sampling_rate !== null) $('rate-note').textContent = `Read from ${time_column}.`;
  }
  function renderHeader(message, exampleType) {
    header = message.header; rows = message.rows;
    const found = message.suggested, reversal = exampleType === 'reversal';
    $('file-summary').textContent = `${exampleType ? 'Example recording: ' : ''}${rows.toLocaleString('en-US')} rows, ${header.length} columns`;
    header.forEach((name, i) => {
      const label = make('label'), box = make('input');
      box.type = 'checkbox'; box.value = String(i);
      box.disabled = name === found.time_column;
      box.checked = found.columns.includes(name);
      label.append(box, make('span', name)); $('channels').append(label);
      $('time-column').add(new Option(name, String(i), false, box.disabled));
    });
    if (found.sampling_rate !== null) $('sampling-rate').value = String(found.sampling_rate);
    describeFile(found);
    const defaultWindow = reversal ? 128 : Math.min(256, 2 ** Math.floor(Math.log2(rows)));
    $('window-size').value = String(defaultWindow);
    $('timeline-enabled').checked = $('expert').open = reversal;
    $('timeline-step').value = String(reversal ? 32 : defaultWindow / 2);
    config.disabled = false; $('csv-file').disabled = false; busy = false;
    if (reversal) {
      // This example is about the timeline, which has no test.
      $('surrogates').value = '0'; copiesEdited = true;
      status('Direction reversal ready. Run local analysis to inspect the timeline.');
    } else if (exampleType) {
      $('load-example').textContent = 'Reload example CSV';
      $('guide-prompt').hidden = false;
      $('run').setAttribute('aria-describedby', 'guide-prompt');
      status('Example ready. Run local analysis to measure the delay.');
    } else {
      $('load-example').textContent = 'Replace with example CSV';
      if (found.columns.length < 2) status('File loaded locally. Tick at least two signals to compare.', true);
      else if (found.sampling_rate === null) {
        $('rate-note').textContent = `${found.rate_note} Enter the rate here.`;
        status('File loaded locally. Enter the sampling rate, then run the analysis.');
      } else status('File loaded locally. Run the analysis when the settings look right.');
    }
    fitCopies(); describeTiming(); updateBudget();
    (found.sampling_rate === null ? $('sampling-rate') : $('run')).focus();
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
  function showTimeline(p) {
    const { windows, trailing_samples } = payload.timeline;
    $('timeline-summary').textContent = `${windows.length} complete windows of ${p.window_size} samples, one every ${p.timeline_step}. ${trailing_samples} trailing samples fall outside the timeline.`;
    const example = payload.synthetic_example;
    $('reversal-note').hidden = !example;
    if (example) {
      $('reversal-note').textContent = `Planted direction changes at sample ${example.switch_sample}. A leads B by 2 samples before the switch, then B leads A by 3. Windows across the boundary mix both patterns.` +
        (p.max_lag < 3 ? ' Your lag limit excludes at least one planted delay.' : '');
    }
    const legend = $('timeline-legend');
    p.columns.forEach((name, i) => {
      const label = make('span', name + ' leads');
      label.className = 'signal-' + i;
      legend.append(label);
    });
    if (windows.some(w => !w.strongest_pair)) legend.append(make('span', 'Dash = no unique pair'));
    $('timeline').hidden = false;
    slider.max = String(windows.length);
    slider.disabled = windows.length === 1;
    selectWindow(1);
  }

  function selectWindow(number) {
    if (!payload?.timeline) return;
    const { windows } = payload.timeline, { columns } = payload.provenance.parameters;
    slider.value = String(number);
    const selected = slider.valueAsNumber - 1;
    const row = windows[selected], pair = row.strongest_pair;
    $('previous-window').disabled = selected === 0;
    $('next-window').disabled = selected === windows.length - 1;
    const interval = `Window ${selected + 1} of ${windows.length}: samples ${row.first_sample}–${row.last_sample}, ${row.first_time_seconds}–${row.last_time_seconds} s`;
    const result = pair ? `${pair.source} leads ${pair.target} by ${pair.lag} ${pair.lag === 1 ? 'sample' : 'samples'} (${DRRCSV.duration(pair.lag_seconds)}), score ${fmt(pair.score)}`
      : row.status === 'constant_channel' ? 'Constant signal: ' + row.constant_channels.join(', ')
      : row.status === 'tied' ? 'Tied scores, direction withheld' : 'No score, direction unavailable';
    const shares = row.root_share ? columns.map(c => `${c} ${(100 * row.root_share[c]).toFixed(1)}%`).join(', ') : 'n/a';
    slider.setAttribute('aria-valuetext', interval + '. ' + result);
    $('window-detail').replaceChildren(make('span', interval), make('strong', result),
      make('span', 'Outgoing shares: ' + shares),
      make('span', `Topology drift ${fmt(row.topology_drift)}, root migration ${fmt(row.root_migration)}`));

    const ctx = chart.getContext('2d');
    if (!ctx) return;
    const colors = Array.from($('timeline-legend').children, el => getComputedStyle(el).color);
    const width = chart.width / windows.length, base = chart.height - 14;
    ctx.clearRect(0, 0, chart.width, chart.height);
    for (const level of [0, 0.5, 1]) {
      ctx.fillStyle = 'rgba(232,233,228,0.16)';
      ctx.fillRect(0, base - level * (base - 26), chart.width, 2);
    }
    windows.forEach(({ strongest_pair: best }, i) => {
      const gap = Math.min(10, width * 0.15), height = best ? (base - 26) * best.score : 5;
      ctx.fillStyle = best ? colors[columns.indexOf(best.source)] : '#929a92';
      ctx.globalAlpha = selected === i ? 1 : 0.72;
      ctx.fillRect(i * width + gap, base - height, width - 2 * gap, height);
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = '#fff';
    const x = (selected + 0.5) * width;
    ctx.fillRect(x - 2, 0, 4, chart.height);
    ctx.beginPath(); ctx.moveTo(x - 16, 0); ctx.lineTo(x + 16, 0); ctx.lineTo(x, 22); ctx.fill();
  }
  slider.addEventListener('input', () => selectWindow(slider.valueAsNumber));
  $('previous-window').addEventListener('click', () => selectWindow(slider.valueAsNumber - 1));
  $('next-window').addEventListener('click', () => selectWindow(slider.valueAsNumber + 1));
  chart.addEventListener('click', event => {
    const fraction = event.offsetX / chart.getBoundingClientRect().width;
    selectWindow(1 + Math.floor(fraction * Number(slider.max)));
  });

  function showAnswer(clear) {
    const answer = DRRCSV.explain(payload, clear, longestDelay());
    const title = $('results-title');
    if (answer.leader === null) title.textContent = answer.title;
    else {
      const leader = make('span', answer.leader);
      leader.className = 'leader';
      title.replaceChildren(leader, answer.title.slice(answer.leader.length));
    }
    $('answer').replaceChildren(...answer.notes.map(note => make('p', note)));
    $('warnings').replaceChildren(...answer.cautions.map(caution => make('p', caution)));
    if (answer.others.length) {
      const list = make('ul');
      answer.others.forEach(line => list.append(make('li', line)));
      $('answer').append(make('p', 'Also in this recording:'), list);
    }
    $('further-note').hidden = $('longer-lag').hidden = !answer.longer;
    if (answer.longer) {
      $('further-note').textContent = answer.longer.note;
      $('longer-lag').textContent = answer.longer.label;
      $('longer-lag').value = String(answer.longer.lag);
    }
    return answer.leader;
  }

  function render(message, exampleType) {
    clearResults(); payload = message.payload; const p = payload.provenance.parameters, r = payload.rooting;
    const leader = showAnswer(message.clear);
    $('run-summary').textContent = `${payload.provenance.analyzed_rows} observations, ${p.columns.length} channels, ${p.sampling_rate} Hz. ${r.inference_available ? 'Whole-record exploratory browser surrogate screening' : 'Descriptive only, inference disabled'}.`;
    payload.warnings.forEach(w => $('caveats').append(make('li', w)));
    payload.channels.forEach((c, i) => {
      const d = c.depth.components, plot = message.plots[i];
      tableRow($('diagnostics'), [c.name, fmt(c.dominant_frequency_hz), fmt(c.depth.resonance_depth), fmt(d.spectral_concentration), fmt(d.temporal_persistence), fmt(d.phase_coherence), fmt(d.amplitude_stability)]);
      const figure = make('figure'); const caption = make('figcaption', `${c.name}, from ${fmt(plot.min)} to ${fmt(plot.max)}, over ${DRRCSV.duration((payload.provenance.analyzed_rows - 1) / p.sampling_rate)}`);
      const canvas = make('canvas'); canvas.width = 960; canvas.height = 120; canvas.setAttribute('role','img'); canvas.setAttribute('aria-label', caption.textContent + ', min-max waveform envelope'); figure.append(caption, canvas); $('waveforms').append(figure);
      const ctx = canvas.getContext('2d'); if (!ctx) return;
      const w = canvas.width, h = canvas.height, range = plot.max - plot.min;
      const y = v => h - 8 - (v - plot.min) / range * (h - 16);
      ctx.strokeStyle = c.name === leader ? '#c9ff45' : '#b9bfb8'; ctx.lineWidth = 2; ctx.beginPath();
      plot.bins.forEach(([lo, hi], j) => { const x = 3 + (w - 6) * j / Math.max(1, plot.bins.length - 1); const a = y(hi), b = y(lo); ctx.moveTo(x, a); ctx.lineTo(x, Math.max(a + 1, b)); }); ctx.stroke();
      ctx.beginPath(); plot.bins.forEach(([lo, hi], j) => { const x = 3 + (w - 6) * j / Math.max(1, plot.bins.length - 1); const mid = y((lo + hi) / 2); if (j) ctx.lineTo(x, mid); else ctx.moveTo(x, mid); }); ctx.stroke();
    });
    $('edge-summary').textContent = !r.inference_available ? 'Inference disabled. Candidate edges are descriptive.' : `${r.significant_edges.length} candidate edge(s) passed the exploratory screen. Minimum attainable p = ${fmt(r.minimum_attainable_p_value)}. No passing edge does not establish absence of a relationship.`;
    r.candidate_edges.forEach(e => tableRow($('edges'), [e.source, e.target, fmt(e.weight), e.lag, fmt(e.lag_seconds), fmt(e.adjusted_p_value), !r.inference_available ? 'Not tested' : e.adjusted_p_value <= r.alpha ? 'Pass' : 'No pass']));
    $('results').hidden = false; $('export').disabled = false; status('Local analysis complete. Results are not saved unless you export them.');
    if (payload.timeline) showTimeline(p);
    if (exampleType === 'delay') {
      payload.synthetic_example = {
        id: 'drive-echo-v1', source: 'drive', target: 'echo', planted_lag_samples: 3, independent_channel: 'control'
      };
      showExampleResult(p, r);
    }
    $('results-title').focus();
  }
  function loadSource(file, exampleType = null) {
    reset('Reading file locally…');
    if (file && file.size > 2 * 1024 * 1024) { reset('File exceeds 2 MiB; no data was read.', true); return; }
    if (!window.isSecureContext || !window.Worker || !window.crypto?.subtle) { reset('Use HTTPS or localhost with Web Workers and Web Crypto.', true); return; }
    try { worker = new Worker('csv-worker.js'); } catch (_) { reset('Could not start a local worker. Use HTTPS or localhost.', true); return; }
    const current = worker; busy = true; $('csv-file').disabled = true; status('Reading file locally…'); armTimeout();
    current.onmessage = ({ data }) => {
      if (worker !== current) return;
      stopTimer(); busy = false; $('csv-file').disabled = false; document.body.classList.remove('computing');
      if (data.type === 'loaded') { renderHeader(data, exampleType); }
      else if (data.type === 'result') { config.disabled = false; render(data, exampleType); }
      else if (data.type === 'error' && rows) { config.disabled = false; clearResults(); status(data.message, true); $('run').focus(); }
      else reset(data.message || 'Local worker failed.', true);
    };
    current.onerror = () => { if (worker === current) reset('Local worker failed. No result was retained.', true); };
    current.onmessageerror = () => { if (worker === current) reset('Could not read the worker response.', true); };
    current.postMessage(exampleType ? { type: 'load-example', example: exampleType } : { type: 'load', file });
  }
  $('load-example').addEventListener('click', () => loadSource(null, 'delay'));
  $('load-reversal').addEventListener('click', () => loadSource(null, 'reversal'));
  $('window-size').addEventListener('input', () => {
    if (!$('timeline-enabled').checked) $('timeline-step').value = String(Number($('window-size').value) / 2);
  });
  $('csv-file').addEventListener('change', () => {
    const file = $('csv-file').files[0];
    if (file) loadSource(file);
  });
  // A file can be dropped anywhere, and a missed drop must not make the browser open it.
  const hasFiles = event => Array.from(event.dataTransfer?.types || []).includes('Files');
  const dragging = on => document.body.classList.toggle('dragging', on);
  document.addEventListener('dragover', event => { if (hasFiles(event)) { event.preventDefault(); dragging(!busy); } });
  document.addEventListener('dragleave', event => { if (!event.relatedTarget) dragging(false); });
  document.addEventListener('drop', event => {
    if (!hasFiles(event)) return;
    event.preventDefault(); dragging(false);
    if (busy) return;
    const { files } = event.dataTransfer;
    if (files.length === 1) loadSource(files[0]);
    else status('Drop one CSV file at a time.', true);
  });
  $('surrogates').addEventListener('input', () => { copiesEdited = true; });
  config.addEventListener('input', () => {
    if (busy) return;
    const time = $('time-column').value;
    for (const box of $('channels').querySelectorAll('input')) { box.disabled = time !== '' && box.value === time; if (box.disabled) box.checked = false; }
    clearResults(); fitCopies(); describeTiming(); updateBudget(); status('Settings changed. Run analysis to update results.');
  });
  function runAnalysis() {
    if (!worker || busy || !rows) return;
    clearResults(); let p;
    try { p = settings(); } catch (error) { status(error.message, true); return; }
    document.body.classList.add('computing');
    busy = true; config.disabled = true; $('csv-file').disabled = true; status('Computing in a local worker…'); armTimeout(); worker.postMessage({ type: 'run', settings: p });
  }
  $('run').addEventListener('click', runAnalysis);
  function searchUpTo(lag) {
    $('max-lag').value = String(lag);
    fitCopies(); describeTiming(); updateBudget();
    runAnalysis();
  }
  $('short-lag').addEventListener('click', () => searchUpTo(1));
  $('longer-lag').addEventListener('click', () => searchUpTo($('longer-lag').value));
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
