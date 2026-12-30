/*
 * "Which one moves first?", the experiment that opens the home page.
 *
 * Each recording is generated from a seed, so its answer is known: A leads, B
 * leads, or the two are unrelated. The visitor answers first. Then the same
 * samples go through DRR.rooting with 99 circular-shift surrogates, and the page
 * reports what it found, right or wrong. tests/test_first_move.py measures how
 * often that is right over many seeds.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./drr-engine.js'));
  else factory(root.DRR).start(root.document);
})(typeof self !== 'undefined' ? self : this, (DRR) => {
  'use strict';

  const RATE = 100;
  const SAMPLES = 512;
  const COPIES = 99;
  const ALPHA = 0.05;
  const LAGS = { min: 5, max: 12, searched: 16 };
  const NOISE = 0.12;
  const NAMES = ['A', 'B'];
  const FIRST_SEED = 28;

  // Bursts at irregular times, so the order is visible and no rhythm can disguise it.
  function bursts(rng, length) {
    const out = new Float64Array(length);
    for (let start = Math.floor(rng.next() * 20); start < length; start += 14 + Math.floor(rng.next() * 34)) {
      const height = (rng.next() < 0.75 ? 1 : -0.8) * (0.6 + 0.8 * rng.next());
      for (let i = 0; i < 30 && start + i < length; i += 1) out[start + i] += height * (i / 3) * Math.exp(1 - i / 3);
    }
    return out;
  }

  function generate(seed) {
    const rng = DRR.createRng(seed);
    const kind = rng.next();
    const leader = kind < 0.4 ? 0 : kind < 0.8 ? 1 : null;
    const lag = LAGS.min + Math.floor(rng.next() * (LAGS.max - LAGS.min + 1));
    // Prehistory, so even the first delayed sample has a real source.
    const length = SAMPLES + LAGS.max;
    const source = bursts(rng, length);
    const own = leader === null ? bursts(rng, length) : null;
    const first = new Float64Array(SAMPLES);
    const second = new Float64Array(SAMPLES);
    for (let i = 0; i < SAMPLES; i += 1) {
      const now = i + LAGS.max;
      first[i] = source[now] + NOISE * rng.normal();
      second[i] = (own ? own[now] : 0.85 * source[now - lag]) + NOISE * rng.normal();
    }
    return {
      columns: leader === 1 ? [second, first] : [first, second],
      truth: leader === null ? null : { source: leader, target: 1 - leader, lag },
    };
  }

  function analyze(columns, seed) {
    const rooting = DRR.rooting(columns, { maxLag: LAGS.searched, nSurrogates: COPIES, alpha: ALPHA, seed });
    const edges = rooting.significant_edges;
    const p = Math.min(...Array.from(rooting.adjusted_p_values).filter(Number.isFinite));
    // p = (1 + copies that matched as well) / (1 + copies), so this recovers the count.
    return { edge: edges[0] || null, edges, matched: Math.round(p * (COPIES + 1)) - 1 };
  }

  const samples = (n) => `${n} sample${n === 1 ? '' : 's'}`;

  function describe({ edge, edges, matched }, truth, guess) {
    const same = Boolean(edge && truth && edges.length === 1 && edge.source === truth.source && edge.lag === truth.lag);
    const right = truth ? same : !edge;
    const answer = truth ? truth.source : null;
    const built = truth
      ? `We built this recording with ${NAMES[truth.source]} ahead by ${samples(truth.lag)}`
      : 'We made these two signals separately';
    const verdict = right ? 'so DRR is right.'
      : !edge ? 'so DRR missed it.'
        : truth ? 'so DRR is wrong this time.'
          : 'so this is a false alarm. The test lets through about 1 in 20.';
    return {
      right,
      guessRight: guess === answer,
      guess: guess === answer ? 'You were right.' : `You said ${guess === null ? 'neither' : `${NAMES[guess]} moves first`}.`,
      headline: edge
        ? `${NAMES[edge.source]} moves first. ${NAMES[edge.target]} follows ${Math.round((edge.lag * 1000) / RATE)} ms later.`
        : 'DRR found no lead between A and B.',
      confidence: `To see what luck looks like, DRR shifted the signals at random ${COPIES} times. ${
        matched <= 0 ? 'None' : matched} of those matched ${edge ? 'this well.' : 'as well, so this could be chance.'}`,
      truth: `${built}, ${verdict}`,
    };
  }

  function start(document) {
    const $ = (id) => document.getElementById(id);
    const canvas = $('first-move-canvas');
    if (!canvas) return;
    const still = window.matchMedia('(prefers-reduced-motion: reduce)');
    const color = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const colors = { lime: color('--acid'), paper: color('--paper'), muted: color('--muted'), ink: color('--ink') };
    const score = { rounds: 0, you: 0, drr: 0 };
    let seed = FIRST_SEED;
    let recording = generate(seed);
    let found = null;
    let sweep = 1;
    let slide = 0;
    let frame = 0;

    function animate(seconds, step) {
      cancelAnimationFrame(frame);
      if (still.matches) { step(1); draw(); return; }
      let began = 0;
      const tick = (now) => {
        began = began || now;
        const t = Math.min(1, (now - began) / (seconds * 1000));
        step(t);
        draw();
        if (t < 1) frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    }

    function draw() {
      const { width, height } = canvas.getBoundingClientRect();
      if (!width) return;
      const scale = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
        canvas.width = Math.round(width * scale);
        canvas.height = Math.round(height * scale);
      }
      const g = canvas.getContext('2d');
      g.setTransform(scale, 0, 0, scale, 0, 0);
      g.clearRect(0, 0, width, height);
      const left = width < 600 ? 34 : 58;
      const shown = Math.max(100, Math.min(220, Math.floor((width - left) / 6)));
      const step = (width - left) / (shown - 1);
      const x = (i) => left + i * step;
      const middle = [height * 0.29, height * 0.75];
      const gain = recording.columns.map((c) => (height * 0.2) / Math.max(...c.subarray(0, shown).map(Math.abs)));

      // Each vertical line is a tenth of a second, like the grid on an oscilloscope.
      g.fillStyle = 'rgba(232,233,228,0.075)';
      for (let i = 0; i < shown; i += RATE / 10) g.fillRect(x(i), 0, 1, height);

      const last = sweep * (shown - 1);
      const trace = (c, stroke, alpha, dx = 0, y = middle[c]) => {
        const column = recording.columns[c];
        g.globalAlpha = alpha;
        g.strokeStyle = stroke;
        g.lineWidth = 2.25;
        g.lineJoin = 'round';
        g.beginPath();
        // After the slide the follower's later samples come into view.
        const end = Math.min(SAMPLES - 1, Math.floor(last - dx / step));
        for (let i = 0; i <= end; i += 1) {
          const px = x(i) + dx;
          if (px < left - 0.5) continue;
          g.lineTo(px, y - column[i] * gain[c]);
        }
        g.stroke();
        if (sweep < 1) {
          g.fillStyle = stroke;
          g.beginPath();
          g.arc(x(end), y - column[end] * gain[c], 5, 0, 7);
          g.fill();
        }
        g.globalAlpha = 1;
      };

      const edge = found && found.edge;
      if (!edge) {
        trace(0, colors.paper, 1);
        trace(1, colors.paper, 1);
      } else {
        const { source, target, lag } = edge;
        const ease = 1 - (1 - slide) ** 3;
        trace(target, colors.paper, 1 - 0.68 * ease);
        trace(source, colors.lime, 1);
        trace(target, colors.paper, 0.9 * ease, -lag * step * ease, middle[target] + (middle[source] - middle[target]) * ease);
        if (slide === 1) measure(g, { x, y: middle, gain, shown, height, source, target, lag });
      }
      g.font = `600 ${width < 600 ? 22 : 30}px Syne, sans-serif`;
      g.textBaseline = 'middle';
      NAMES.forEach((name, c) => {
        g.fillStyle = edge && edge.source === c ? colors.lime : colors.paper;
        g.fillText(name, 2, middle[c]);
      });
    }

    // Mark one burst in the leader and its later echo in the follower.
    function measure(g, { x, y, gain, shown, height, source, target, lag }) {
      const column = recording.columns[source];
      let peak = 12;
      for (let i = 12; i < shown - lag - 14; i += 1) if (Math.abs(column[i]) > Math.abs(column[peak])) peak = i;
      const from = x(peak);
      const to = x(peak + lag);
      const base = y[target] + (target ? -1 : 1) * height * 0.215;
      g.strokeStyle = colors.lime;
      g.lineWidth = 1.5;
      g.setLineDash([3, 4]);
      g.beginPath();
      g.moveTo(from, y[source] - column[peak] * gain[source]);
      g.lineTo(from, base);
      g.moveTo(to, base);
      g.lineTo(to, y[target] - recording.columns[target][peak + lag] * gain[target]);
      g.stroke();
      g.setLineDash([]);
      g.lineWidth = 3;
      g.beginPath();
      g.moveTo(from, base);
      g.lineTo(to, base);
      g.stroke();
      const label = `${(lag * 1000) / RATE} ms`;
      g.font = '650 16px Manrope, sans-serif';
      g.textBaseline = 'middle';
      const wide = g.measureText(label).width;
      const at = to + wide + 15 > canvas.clientWidth ? from - wide - 11 : to + 11;
      g.fillStyle = colors.ink;
      g.fillRect(at - 4, base - 11, wide + 8, 22);
      g.fillStyle = colors.lime;
      g.fillText(label, at, base + 1);
    }

    function ask() {
      found = null;
      slide = 0;
      $('first-move-question').hidden = false;
      $('first-move-answer').hidden = true;
      canvas.setAttribute('aria-label', 'Two signals, A and B, drawn one above the other. Each shows a series of bumps at irregular times.');
      animate(4.2, (t) => { sweep = t; });
    }

    function answer(guess) {
      found = analyze(recording.columns, seed);
      const words = describe(found, recording.truth, guess);
      score.rounds += 1;
      score.you += Number(words.guessRight);
      score.drr += Number(words.right);
      $('first-move-headline').textContent = words.headline;
      $('first-move-guess').textContent = words.guess;
      $('first-move-confidence').textContent = words.confidence;
      $('first-move-truth').textContent = words.truth;
      $('first-move-score').textContent = score.rounds > 1
        ? `You: ${score.you} of ${score.rounds}. DRR: ${score.drr} of ${score.rounds}.` : '';
      $('first-move-question').hidden = true;
      $('first-move-answer').hidden = false;
      canvas.setAttribute('aria-label', `Signals A and B. ${words.headline}`);
      $('first-move-headline').focus({ preventScroll: true });
      sweep = 1;
      animate(1.1, (t) => { slide = t; });
    }

    document.querySelectorAll('[data-guess]').forEach((button) => {
      button.addEventListener('click', () => answer({ a: 0, b: 1 }[button.dataset.guess] ?? null));
    });
    $('first-move-replay').addEventListener('click', ask);
    $('first-move-next').addEventListener('click', () => {
      seed += 1;
      recording = generate(seed);
      ask();
      document.querySelector('[data-guess]').focus({ preventScroll: true });
    });
    $('first-move-replay').hidden = still.matches;
    window.addEventListener('resize', draw);
    if (document.fonts) document.fonts.ready.then(draw);
    ask();
  }

  return { RATE, SAMPLES, COPIES, ALPHA, LAGS, FIRST_SEED, generate, analyze, describe, start };
});
