'use strict';
importScripts('drr-engine.js', 'csv-analysis.js');
let data = null;
self.onmessage = async ({ data: message }) => {
  try {
    if (message.type === 'load') {
      data = null;
      if (!(message.file instanceof Blob) || message.file.size > DRRCSV.LIMITS.bytes)
        throw new Error('Choose a UTF-8 CSV no larger than 2 MiB.');
      data = await DRRCSV.loadBytes(await message.file.arrayBuffer());
      self.postMessage({ type: 'loaded', header: data.header, rows: data.records.length });
    } else if (message.type === 'run' && data) {
      const result = await DRRCSV.analyze(data, message.settings);
      self.postMessage({ type: 'result', ...result });
    } else throw new Error('Load a CSV before running analysis.');
  } catch (error) {
    self.postMessage({ type: 'error', message: error instanceof Error ? error.message : 'Local analysis failed.' });
  }
};
