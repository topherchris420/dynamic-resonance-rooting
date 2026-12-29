/*
 * Calibration charts for evidence.html.
 *
 * Every number comes from the JSON block that scripts/sync_site_evidence.py
 * copies out of results/expected: the calibration study, the dependent-noise null
 * study that asks which surrogate assumptions survive long memory, and the paired
 * study DRR-WR-001 of whitened against lagged correlation.
 */
(() => {
  'use strict';

  const COLORS = { acid: '#c9ff45', paper: '#e8e9e4', neutral: '#7d877f', surface: '#0b100e' };
  const $ = (selector) => document.querySelector(selector);
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const el = (name, attrs, text) => {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  };

  let evidence = null;
  try {
    evidence = JSON.parse($('#evidence-data').textContent);
  } catch (error) {
    evidence = null;
  }

  const tooltip = $('#chart-tooltip');
  function showTip(target, event) {
    tooltip.innerHTML = target.dataset.tip;
    tooltip.hidden = false;
    const rect = target.getBoundingClientRect();
    const px = event && event.clientX ? event.clientX : rect.left + rect.width / 2;
    const py = event && event.clientY ? event.clientY : rect.top;
    const tw = tooltip.offsetWidth;
    const th = tooltip.offsetHeight;
    tooltip.style.left = `${Math.min(window.innerWidth - tw - 8, Math.max(8, px + 14))}px`;
    tooltip.style.top = `${Math.max(8, py - th - 12)}px`;
  }
  const hideTip = () => { tooltip.hidden = true; };
  function bindTips(svg) {
    svg.querySelectorAll('[data-tip]').forEach((node) => {
      node.setAttribute('tabindex', '0');
      node.addEventListener('pointerenter', (e) => showTip(node, e));
      node.addEventListener('pointermove', (e) => showTip(node, e));
      node.addEventListener('pointerleave', hideTip);
      node.addEventListener('focus', () => showTip(node));
      node.addEventListener('blur', hideTip);
    });
  }

  const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;

  // Charts draw in CSS pixels at the container's width, so text stays legible on phones.
  function chartWidth(svg) {
    svg.replaceChildren();
    svg.removeAttribute('viewBox');
    return Math.max(280, Math.round(svg.getBoundingClientRect().width));
  }

  // Column with a 4px rounded data end and a square baseline.
  function barPath(x, y, w, h) {
    const r = Math.min(4, w / 2, h);
    return `M${x} ${y + h}V${y + r}Q${x} ${y} ${x + r} ${y}H${x + w - r}Q${x + w} ${y} ${x + w} ${y + r}V${y + h}Z`;
  }

  function sizeChart(data) {
    const svg = $('#size-chart');
    const W = chartWidth(svg); const H = W < 600 ? 260 : 300;
    const m = { left: 44, right: 56, top: 18, bottom: 44 };
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const y = (v) => m.top + (1 - v) * (H - m.top - m.bottom);
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(el('line', { class: 'grid', x1: m.left, x2: W - m.right, y1: y(t), y2: y(t) }));
      svg.append(el('text', { x: m.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, pct(t, 0)));
    }
    const groups = data.size;
    const band = (W - m.left - m.right) / groups.length;
    const bar = Math.min(24, Math.floor(band / 3));
    groups.forEach((row, g) => {
      const cx = m.left + band * (g + 0.5);
      [['circular_shift', COLORS.acid, -1], ['permutation', COLORS.neutral, 1]].forEach(([key, color, side]) => {
        const value = row[key];
        const x = side < 0 ? cx - bar - 1 : cx + 1;
        const h = Math.max(1.5, y(0) - y(value));
        const label = key === 'circular_shift' ? 'Circular shift' : 'Permutation';
        const ci = row[`${key}_ci`];
        const tip = `<b>${label} · AR ${row.ar.toFixed(2)}</b>False-alarm rate ${pct(value)}<br>95% interval ${pct(ci[0])}–${pct(ci[1])}`;
        svg.append(el('path', { class: 'mark', d: barPath(x, y(0) - h, bar, h), fill: color }));
        svg.append(el('rect', { class: 'hit', x: x - 6, y: m.top, width: bar + 12, height: y(0) - m.top, 'data-tip': tip, 'aria-label': `${label}, AR ${row.ar}: ${pct(value)}` }));
        if (key === 'circular_shift') {
          svg.append(el('text', { class: 'value', x: x + bar, y: y(value) - 8, 'text-anchor': 'end' }, pct(value)));
        } else if (value === Math.max(...groups.map((r) => r.permutation))) {
          svg.append(el('text', { class: 'value', x: x + bar / 2, y: y(value) - 8, 'text-anchor': 'middle' }, pct(value)));
        }
      });
      svg.append(el('text', { x: cx, y: H - 18, 'text-anchor': 'middle' }, g === 0 && W >= 600 ? 'AR 0.00 · white' : `AR ${row.ar.toFixed(2)}`));
    });
    svg.append(el('text', { x: m.left + (W - m.left - m.right) / 2, y: H - 2, 'text-anchor': 'middle' }, 'autocorrelation of each series →'));
    svg.append(el('line', { class: 'ref', x1: m.left, x2: W - m.right, y1: y(data.alpha), y2: y(data.alpha) }));
    svg.append(el('text', { class: 'value', x: W - m.right + 8, y: y(data.alpha) + 4, 'text-anchor': 'start' }, `α ${pct(data.alpha, 0)}`));
    bindTips(svg);

    $('#size-caption').textContent = `${data.size_trials} simulated systems of three independent AR(1) series per bar, ${data.n_samples} samples, ${data.n_surrogates} surrogates. Any reported edge is a false alarm. Shuffling time points destroys each series' memory, so the permutation null fails as soon as the data are autocorrelated.`;
    const table = $('#size-table');
    table.innerHTML = '<tr><th>AR(1) coefficient</th><th>Circular shift</th><th>95% interval</th><th>Permutation</th><th>95% interval</th></tr>' +
      groups.map((r) => `<tr><td>${r.ar.toFixed(2)}</td><td>${pct(r.circular_shift)}</td><td>${pct(r.circular_shift_ci[0])}–${pct(r.circular_shift_ci[1])}</td><td>${pct(r.permutation)}</td><td>${pct(r.permutation_ci[0])}–${pct(r.permutation_ci[1])}</td></tr>`).join('');
  }

  function powerChart(data) {
    const svg = $('#power-chart');
    const W = chartWidth(svg); const H = 260;
    const m = { left: 44, right: 16, top: 16, bottom: 40 };
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const maxC = Math.max(...data.power.map((p) => p.coupling));
    const x = (c) => m.left + (c / maxC) * (W - m.left - m.right);
    const y = (v) => m.top + (1 - v) * (H - m.top - m.bottom);
    for (const t of [0, 0.5, 1]) {
      svg.append(el('line', { class: 'grid', x1: m.left, x2: W - m.right, y1: y(t), y2: y(t) }));
      svg.append(el('text', { x: m.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, pct(t, 0)));
    }
    let lastTick = -Infinity;
    data.power.forEach((p) => {
      if (x(p.coupling) - lastTick < 36) return;
      lastTick = x(p.coupling);
      svg.append(el('text', { x: x(p.coupling), y: H - 20, 'text-anchor': 'middle' }, p.coupling.toFixed(2)));
    });
    svg.append(el('text', { x: m.left + (W - m.left - m.right) / 2, y: H - 2, 'text-anchor': 'middle' }, 'coupling →'));
    const upper = data.power.map((p) => `${x(p.coupling)} ${y(p.ci[1])}`);
    const lower = data.power.map((p) => `${x(p.coupling)} ${y(p.ci[0])}`).reverse();
    svg.append(el('path', { d: `M${upper.join('L')}L${lower.join('L')}Z`, fill: 'rgba(201,255,69,0.1)' }));
    svg.append(el('path', { d: `M${data.power.map((p) => `${x(p.coupling)} ${y(p.rate)}`).join('L')}`, fill: 'none', stroke: COLORS.acid, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    data.power.forEach((p) => {
      svg.append(el('circle', { class: 'mark', cx: x(p.coupling), cy: y(p.rate), r: 4, fill: COLORS.acid, stroke: COLORS.surface, 'stroke-width': 2 }));
      svg.append(el('circle', { class: 'hit', cx: x(p.coupling), cy: y(p.rate), r: 14, 'data-tip': `<b>Coupling ${p.coupling.toFixed(2)}</b>Recovered ${pct(p.rate)} of ${data.power_trials} trials<br>95% interval ${pct(p.ci[0])}–${pct(p.ci[1])}`, 'aria-label': `Coupling ${p.coupling}: ${pct(p.rate)}` }));
    });
    const mid = data.power.find((p) => p.rate >= 0.5 && p.rate < 0.95) || data.power[Math.floor(data.power.length / 2)];
    svg.append(el('text', { class: 'value', x: x(mid.coupling) + 10, y: y(mid.rate) + 16 }, `${pct(mid.rate, 0)} at ${mid.coupling.toFixed(2)}`));
    bindTips(svg);

    $('#power-caption').textContent = `An AR(0.5) source drives the target at lag ${data.power_lag}; a third channel is a distractor. ${data.power_trials} trials per point; the band is a 95% Wilson interval. Recovered means the exact edge at the exact lag.`;
    $('#power-table').innerHTML = '<tr><th>Coupling</th><th>Recovered</th><th>95% interval</th></tr>' +
      data.power.map((p) => `<tr><td>${p.coupling.toFixed(2)}</td><td>${pct(p.rate)}</td><td>${pct(p.ci[0])}–${pct(p.ci[1])}</td></tr>`).join('');
  }

  function depthChart(data) {
    const svg = $('#depth-chart');
    const rows = [
      ['ar1_0.00', 'White noise', 'noise'],
      ['ar1_0.50', 'Red noise AR 0.5', 'noise'],
      ['ar1_0.90', 'Red noise AR 0.9', 'noise'],
      ['tone_amp_0.25', 'Tone at −15 dB', 'tone'],
      ['tone_amp_0.50', 'Tone at −9 dB', 'tone'],
      ['tone_amp_1.00', 'Tone at −3 dB', 'tone'],
    ].filter(([key]) => data.depth[key]);
    const W = chartWidth(svg); const rowH = 34;
    const m = { left: 128, right: 40, top: 12, bottom: 34 };
    const H = m.top + rows.length * rowH + m.bottom;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const x = (v) => m.left + v * (W - m.left - m.right);
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(el('line', { class: 'grid', x1: x(t), x2: x(t), y1: m.top, y2: H - m.bottom }));
      svg.append(el('text', { x: x(t), y: H - m.bottom + 16, 'text-anchor': 'middle' }, t.toFixed(2)));
    }
    svg.append(el('text', { x: x(0.5), y: H - 2, 'text-anchor': 'middle' }, 'resonance depth →'));
    rows.forEach(([key, label, kind], i) => {
      const d = data.depth[key];
      const cy = m.top + rowH * (i + 0.5);
      const color = kind === 'tone' ? COLORS.acid : COLORS.neutral;
      svg.append(el('text', { x: m.left - 12, y: cy + 4, 'text-anchor': 'end', class: 'value' }, label));
      svg.append(el('line', { x1: x(d.q05), x2: x(d.q95), y1: cy, y2: cy, stroke: color, 'stroke-width': 2, 'stroke-linecap': 'round' }));
      svg.append(el('circle', { class: 'mark', cx: x(d.median), cy, r: 5, fill: color, stroke: COLORS.surface, 'stroke-width': 2 }));
      svg.append(el('rect', { class: 'hit', x: x(d.q05) - 8, y: cy - rowH / 2, width: Math.max(16, x(d.q95) - x(d.q05) + 16), height: rowH, 'data-tip': `<b>${label}</b>Median ${d.median.toFixed(3)}<br>5–95%: ${d.q05.toFixed(3)}–${d.q95.toFixed(3)}`, 'aria-label': `${label}: median ${d.median.toFixed(2)}` }));
      if (key === 'ar1_0.90' || key === 'tone_amp_1.00') {
        svg.append(el('text', { class: 'value', x: x(d.q95) + 8, y: cy + 4 }, d.median.toFixed(2)));
      }
    });
    bindTips(svg);
    $('#depth-table').innerHTML = '<tr><th>Signal</th><th>5%</th><th>Median</th><th>95%</th></tr>' +
      rows.map(([key, label]) => { const d = data.depth[key]; return `<tr><td>${label}</td><td>${d.q05.toFixed(3)}</td><td>${d.median.toFixed(3)}</td><td>${d.q95.toFixed(3)}</td></tr>`; }).join('');
  }

  function memoryChart(data) {
    const svg = $('#memory-chart');
    if (!svg || !data) return;
    const W = chartWidth(svg); const H = W < 600 ? 290 : 320;
    const m = { left: 44, right: 56, top: 18, bottom: 58 };
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const y = (v) => m.top + (1 - v) * (H - m.top - m.bottom);
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(el('line', { class: 'grid', x1: m.left, x2: W - m.right, y1: y(t), y2: y(t) }));
      svg.append(el('text', { x: m.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, pct(t, 0)));
    }
    const series = [
      ['circular_shift', COLORS.acid, 'Circular shift'],
      ['phase_randomization', COLORS.paper, 'Phase randomization'],
      ['permutation', COLORS.neutral, 'Permutation'],
    ].filter(([key]) => data.methods.includes(key));
    const groups = data.size;
    const band = (W - m.left - m.right) / groups.length;
    const bar = Math.max(6, Math.min(20, Math.floor((band - 14) / series.length)));
    const shortLabel = (row) => {
      if (row.process === 'random_walk') return W < 600 ? 'walk' : 'random walk';
      if (row.process.startsWith('garch')) return 'GARCH';
      const h = row.process.split('_')[1];
      return h === '0.50' ? 'white' : (W < 600 ? h : `fGn H ${h}`);
    };
    groups.forEach((row, g) => {
      const cx = m.left + band * (g + 0.5);
      const start = cx - (series.length * bar + (series.length - 1) * 2) / 2;
      series.forEach(([key, color, label], s) => {
        const value = row[key];
        if (value === undefined) return;
        const x = start + s * (bar + 2);
        const h = Math.max(1.5, y(0) - y(value));
        const ci = row[`${key}_ci`];
        const tip = `<b>${label} · ${row.label}</b>False-alarm rate ${pct(value)}<br>95% interval ${pct(ci[0])}–${pct(ci[1])}`;
        svg.append(el('path', { class: 'mark', d: barPath(x, y(0) - h, bar, h), fill: color }));
        svg.append(el('rect', { class: 'hit', x: x - 2, y: m.top, width: bar + 4, height: y(0) - m.top, 'data-tip': tip, 'aria-label': `${label}, ${row.label}: ${pct(value)}` }));
        const inflated = ci[0] > data.alpha;
        // The random walk has two short bars side by side. Keep their labels apart, and
        // leave the second to the tooltip and table when the bars are narrow.
        const beside = !row.stationary && value <= 0.3;
        if (inflated && (value > 0.3 || !row.stationary) && !(beside && s > 0 && W < 600)) {
          const first = beside && s === 0;
          svg.append(el('text', { class: 'value', x: first ? x + bar - 3 : x + bar / 2, y: y(value) - 8, 'text-anchor': first ? 'end' : 'middle' }, pct(value, 0)));
        }
      });
      svg.append(el('text', { x: cx, y: H - 32, 'text-anchor': 'middle' }, shortLabel(row)));
      if (!row.stationary) {
        svg.append(el('text', { class: 'value', x: cx, y: H - 18, 'text-anchor': 'middle' }, 'not stationary'));
      }
    });
    svg.append(el('text', { x: m.left + (W - m.left - m.right) / 2, y: H - 2, 'text-anchor': 'middle' }, W < 600 ? 'Hurst exponent: longer memory →' : 'longer memory →'));
    svg.append(el('line', { class: 'ref', x1: m.left, x2: W - m.right, y1: y(data.alpha), y2: y(data.alpha) }));
    svg.append(el('text', { class: 'value', x: W - m.right + 8, y: y(data.alpha) + 4, 'text-anchor': 'start' }, `α ${pct(data.alpha, 0)}`));
    bindTips(svg);

    const supported = data.hypotheses.filter((h) => h.outcome === 'supported').length;
    $('#memory-caption').textContent = `${data.size_trials} simulated systems of three independent channels per bar, ${data.n_samples} samples, ${data.n_surrogates} surrogates. Fractional Gaussian noise with Hurst exponent H has memory whose sum never converges; GARCH is uncorrelated but its volatility clusters; the random walk is not stationary. Each null is named for the assumption it makes, and a bar whose interval clears the α line is that assumption failing. ${supported} of ${data.hypotheses.length} hypotheses fixed before the run were supported.`;
    const head = ['<th>Process</th>'].concat(series.map(([, , label]) => `<th>${label}</th><th>95% interval</th>`)).join('');
    $('#memory-table').innerHTML = `<tr>${head}</tr>` + groups.map((r) => `<tr><td>${r.label}</td>` + series.map(([key]) => `<td>${pct(r[key])}</td><td>${pct(r[`${key}_ci`][0])}–${pct(r[`${key}_ci`][1])}</td>`).join('') + '</tr>').join('');
  }

  const pText = (p) => (p < 0.001 ? '< 0.001' : `= ${p.toFixed(3)}`);
  const joinList = (items) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`);

  function whitenedChart(data) {
    const svg = $('#whitened-chart');
    if (!svg || !data) return;
    const W = chartWidth(svg);
    const stacked = W < 640;
    const gap = stacked ? 28 : 48;
    const panelW = stacked ? W : (W - gap) / 2;
    const panelH = stacked ? 230 : 260;
    const H = stacked ? panelH * 2 + gap : panelH;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const trials = data.n_trials;
    const couplings = data.power.map((r) => r.coupling);
    const minC = Math.min(...couplings);
    const maxC = Math.max(...couplings);
    const stats = [
      ['lagged', COLORS.neutral, 'rgba(125,135,127,0.22)'],
      ['whitened', COLORS.acid, 'rgba(201,255,69,0.13)'],
    ];
    // Both panels get harder from left to right: more memory, then a weaker link.
    const panels = [
      { rows: data.memory, title: `Coupling ${data.coupling.toFixed(2)}, memory grows`, axis: 'memory of every channel, AR(1) →', at: (r, i, n) => i / (n - 1), tick: (r) => r.ar.toFixed(2) },
      { rows: data.power, title: `Memory ${data.power_ar.toFixed(2)}, link weakens`, axis: 'weaker link, coupling →', at: (r) => (maxC - r.coupling) / (maxC - minC), tick: (r) => r.coupling.toFixed(2) },
    ];
    panels.forEach((panel, k) => {
      const ox = stacked ? 0 : k * (panelW + gap);
      const oy = stacked ? k * (panelH + gap) : 0;
      const m = { left: 44, right: 22, top: 30, bottom: 42 };
      const x = (r, i) => ox + m.left + panel.at(r, i, panel.rows.length) * (panelW - m.left - m.right);
      const y = (v) => oy + m.top + (1 - v) * (panelH - m.top - m.bottom);
      svg.append(el('text', { class: 'panel-title', x: ox + m.left, y: oy + 12 }, panel.title));
      for (const t of [0, 0.5, 1]) {
        svg.append(el('line', { class: 'grid', x1: ox + m.left, x2: ox + panelW - m.right, y1: y(t), y2: y(t) }));
        svg.append(el('text', { x: ox + m.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, pct(t, 0)));
      }
      const points = panel.rows.map((r, i) => ({ r, px: x(r, i) })).sort((a, b) => a.px - b.px);
      let lastTick = -Infinity;
      points.forEach(({ r, px }) => {
        if (px - lastTick < 34) return;
        lastTick = px;
        svg.append(el('text', { x: px, y: oy + panelH - 22, 'text-anchor': 'middle' }, panel.tick(r)));
      });
      svg.append(el('text', { x: ox + m.left + (panelW - m.left - m.right) / 2, y: oy + panelH - 4, 'text-anchor': 'middle' }, panel.axis));
      stats.forEach(([key, color, band]) => {
        const upper = points.map(({ r, px }) => `${px} ${y(r[key].exact_ci[1])}`);
        const lower = points.map(({ r, px }) => `${px} ${y(r[key].exact_ci[0])}`).reverse();
        svg.append(el('path', { d: `M${upper.join('L')}L${lower.join('L')}Z`, fill: band }));
        svg.append(el('path', { d: `M${points.map(({ r, px }) => `${px} ${y(r[key].exact)}`).join('L')}`, fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
        points.forEach(({ r, px }) => {
          svg.append(el('circle', { class: 'mark', cx: px, cy: y(r[key].exact), r: 4, fill: color, stroke: COLORS.surface, 'stroke-width': 2 }));
        });
      });
      // One target per condition: where both statistics agree their points coincide.
      points.forEach(({ r, px }) => {
        const line = (name, s) => `${name}: ${s.exact_count} of ${trials} (${pct(s.exact)}), 95% ${pct(s.exact_ci[0])}–${pct(s.exact_ci[1])}`;
        const tip = `<b>${r.label}${k === 0 ? `, coupling ${r.coupling.toFixed(2)}` : `, memory ${r.ar.toFixed(2)}`}</b>Recovered at the true lag<br>${line('Whitened', r.whitened)}<br>${line('Lagged', r.lagged)}<br>Reverse edge: whitened ${r.whitened.reverse_count}, lagged ${r.lagged.reverse_count}<br>Found by one only: whitened ${r.paired.b}, lagged ${r.paired.c}; p ${pText(r.paired.p_value)}`;
        svg.append(el('rect', { class: 'hit', x: px - 14, y: oy + m.top, width: 28, height: panelH - m.top - m.bottom, 'data-tip': tip, 'aria-label': `${r.label}: whitened correlation recovered ${r.whitened.exact_count} of ${trials}, lagged correlation ${r.lagged.exact_count} of ${trials}` }));
      });
      if (k === 0) {
        const last = points[points.length - 1];
        svg.append(el('text', { class: 'value', x: last.px, y: y(last.r.whitened.exact) - 10, 'text-anchor': 'end' }, pct(last.r.whitened.exact, 0)));
        svg.append(el('text', { class: 'value', x: last.px - 8, y: y(last.r.lagged.exact) + 18, 'text-anchor': 'end' }, pct(last.r.lagged.exact, 0)));
      }
    });
    bindTips(svg);

    const [first, second] = stacked ? ['Top', 'Bottom'] : ['Left', 'Right'];
    const most = (key) => Math.max(...data.memory.map((r) => r[key].reverse_count));
    const whitenedReverse = most('whitened');
    const walk = data.random_walk;
    $('#whitened-caption').textContent = `${trials} paired trials per point: both statistics test the same simulated windows with the same ${data.n_surrogates} circular-shift surrogates, and the bands are 95% Wilson intervals. All three channels share one AR(1) memory; channel 0 drives channel 1 at lag ${data.lag} and channel 2 is a distractor. ${first}: coupling ${data.coupling.toFixed(2)} as the memory grows. Lagged correlation reported the reverse edge dim_1 → dim_0 in up to ${most('lagged')} of ${trials} trials and whitened correlation in ${whitenedReverse === 0 ? 'none' : `up to ${whitenedReverse}`}. ${second}: memory ${data.power_ar.toFixed(2)} as the link weakens. On independent random walks, which break the stationarity the surrogates assume, lagged correlation raised a false alarm in ${walk.lagged.count} of ${data.size_trials} systems (${pct(walk.lagged.rate)}) and whitened correlation in ${walk.whitened.count} (${pct(walk.whitened.rate)}).`;

    const verdict = $('#whitened-verdict');
    const lead = document.createElement('b');
    lead.textContent = `${data.supported} of ${data.total} hypotheses fixed before the run were supported.`;
    const passes = (r) => r.b > r.c && r.adjusted_p_value < data.alpha;
    const rest = data.hypotheses.filter((h) => h.outcome !== 'supported').map((h) => {
      const rows = h.evidence || [];
      const held = rows.filter(passes).map((r) => r.label.toLowerCase());
      const missed = rows.filter((r) => !passes(r)).map((r) => `${r.label.toLowerCase()}, where whitened correlation alone found the edge in ${r.b} paired trials and lagged correlation alone in ${r.c} (Holm-adjusted p ${pText(r.adjusted_p_value)})`);
      const where = missed.length ? ` ${held.length ? `It held at ${joinList(held)} but not at` : 'It did not hold at'} ${missed.join('; ')}.` : '';
      return ` Not supported: ${h.id}. ${h.statement}${where}`;
    }).join('');
    verdict.replaceChildren(lead, document.createTextNode(rest));

    const count = (s, key) => `${s[`${key}_count`]} of ${trials}`;
    const interval = (s) => `${pct(s.exact_ci[0])}–${pct(s.exact_ci[1])}`;
    const body = (rows) => rows.map((r) => `<tr><td>${r.label}</td><td>${count(r.lagged, 'exact')}</td><td>${interval(r.lagged)}</td><td>${count(r.whitened, 'exact')}</td><td>${interval(r.whitened)}</td><td>${count(r.lagged, 'reverse')}</td><td>${count(r.whitened, 'reverse')}</td><td>${r.paired.p_value < 0.001 ? '< 0.001' : r.paired.p_value.toFixed(3)}</td></tr>`).join('');
    $('#whitened-table').innerHTML = '<tr><th>Condition</th><th>Lagged recovered</th><th>95% interval</th><th>Whitened recovered</th><th>95% interval</th><th>Lagged reverse edge</th><th>Whitened reverse edge</th><th>Paired p</th></tr>' +
      `<tr><th colspan="8">Coupling ${data.coupling.toFixed(2)}, memory grows</th></tr>${body(data.memory)}` +
      `<tr><th colspan="8">Memory ${data.power_ar.toFixed(2)}, link weakens</th></tr>${body(data.power)}`;
  }

  function renderEvidence() {
    if (!evidence) return;
    sizeChart(evidence.calibration);
    powerChart(evidence.calibration);
    depthChart(evidence.calibration);
    memoryChart(evidence.dependent_noise);
    whitenedChart(evidence.whitened);
  }
  renderEvidence();
  let chartTimer = 0;
  let chartWidthSeen = window.innerWidth;
  window.addEventListener('resize', () => {
    if (window.innerWidth === chartWidthSeen) return;
    chartWidthSeen = window.innerWidth;
    clearTimeout(chartTimer);
    chartTimer = setTimeout(renderEvidence, 150);
  });
})();
