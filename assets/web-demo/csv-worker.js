'use strict';
importScripts('drr-engine.js', 'csv-analysis.js');
let data = null;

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
      const file = message.type === 'load-example' ? exampleCsv() : message.file;
      if (!(file instanceof Blob) || file.size > DRRCSV.LIMITS.bytes)
        throw new Error('Choose a UTF-8 CSV no larger than 2 MiB.');
      data = await DRRCSV.loadBytes(await file.arrayBuffer());
      self.postMessage({ type: 'loaded', header: data.header, rows: data.records.length });
    } else if (message.type === 'run' && data) {
      const result = await DRRCSV.analyze(data, message.settings);
      self.postMessage({ type: 'result', ...result });
    } else throw new Error('Load a CSV before running analysis.');
  } catch (error) {
    self.postMessage({ type: 'error', message: error instanceof Error ? error.message : 'Local analysis failed.' });
  }
};
