'use strict';
importScripts('drr-engine.js', 'csv-analysis.js');
let data = null;
let reversal = null;

function reversalCsv() {
  reversal = { id: 'direction-reversal-v1', seed: 91, switch_sample: 512,
    first: { source: 'A', target: 'B', lag: 2 }, second: { source: 'B', target: 'A', lag: 3 } };
  const rng = DRR.createRng(reversal.seed);
  const noise = () => 2 * rng.next() - 1;
  const lines = ['time_seconds,A,B'];
  // Give each half its own prehistory. No wrapping or look-ahead at the switch.
  for (const half of [reversal.first, reversal.second]) {
    const drive = Array.from({ length: reversal.switch_sample + half.lag }, noise);
    for (let i = 0; i < reversal.switch_sample; i++) {
      const lead = drive[i + half.lag], echo = 0.8 * drive[i] + 0.35 * noise();
      const pair = half.source === 'A' ? [lead, echo] : [echo, lead];
      lines.push([(lines.length - 1) / 100, ...pair.map(x => x.toFixed(6))].join(','));
    }
  }
  return new Blob([lines.join('\n') + '\n'], { type: 'text/csv' });
}

function exampleCsv() {
  const rng = DRR.createRng(17);
  const noise = () => 2 * rng.next() - 1;
  const delay = 3;
  const rate = 100;
  const count = 400;
  // Include prehistory so even the first echo sample has a real source.
  const drive = Array.from({ length: count + delay }, (_, i) =>
    Math.sin(2 * Math.PI * 10 * (i - delay) / rate) + noise());
  const lines = ['time_seconds,drive,echo,control'];
  for (let i = 0; i < count; i++) {
    const echo = 0.8 * drive[i] + 0.15 * noise();
    lines.push([i / rate, drive[i + delay].toFixed(6), echo.toFixed(6), noise().toFixed(6)].join(','));
  }
  return new Blob([lines.join('\n') + '\n'], { type: 'text/csv' });
}

self.onmessage = async ({ data: message }) => {
  try {
    if (message.type === 'load' || message.type === 'load-example') {
      data = null;
      reversal = null;
      const file = message.type === 'load' ? message.file :
        message.example === 'reversal' ? reversalCsv() : exampleCsv();
      if (!(file instanceof Blob) || file.size > DRRCSV.LIMITS.bytes)
        throw new Error('Choose a UTF-8 CSV no larger than 2 MiB.');
      data = await DRRCSV.loadBytes(await file.arrayBuffer());
      self.postMessage({ type: 'loaded', header: data.header, rows: data.records.length, suggested: DRRCSV.suggest(data) });
    } else if (message.type === 'run' && data) {
      const result = await DRRCSV.analyze(data, message.settings);
      if (reversal) result.payload.synthetic_example = reversal;
      self.postMessage({ type: 'result', ...result });
    } else throw new Error('Load a CSV before running analysis.');
  } catch (error) {
    self.postMessage({ type: 'error', message: error instanceof Error ? error.message : 'Local analysis failed.' });
  }
};
