#!/usr/bin/env node
/*
 * Render assets/film/ad/index.html to an MP4, one deterministic frame at a time.
 *
 *   python -m http.server 8765 --bind 127.0.0.1   # from the repository root
 *   python scripts/make_ad_audio.py /tmp/drr-ad.wav
 *   node scripts/render_ad.cjs [output.mp4] [--audio /tmp/drr-ad.wav] [--frames 1.5,13,20]
 *
 * Needs Playwright with Chromium and ffmpeg on PATH. With --frames it writes
 * PNG stills at those times instead of a video, for quick review.
 */
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path');

const FPS = 30;
const URL = process.env.DRR_AD_URL || 'http://127.0.0.1:8765/assets/film/ad/index.html?render';

(async () => {
  const args = process.argv.slice(2);
  const framesAt = args.includes('--frames') ? args[args.indexOf('--frames') + 1].split(',').map(Number) : null;
  const audio = args.includes('--audio') ? args[args.indexOf('--audio') + 1] : null;
  const optionValues = new Set([framesAt && args[args.indexOf('--frames') + 1], audio].filter(Boolean));
  const output = args.find((a) => !a.startsWith('--') && !optionValues.has(a))
    || path.join(__dirname, '..', 'assets', 'film', 'drr-everything-resonates-60s.mp4');

  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto(URL, { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForFunction(() => [...document.images].every((img) => img.complete));
  const stage = await page.$('#stage');
  const duration = await page.evaluate(() => window.DURATION);

  if (framesAt) {
    for (const t of framesAt) {
      await page.evaluate((time) => window.renderFrame(time), t);
      await stage.screenshot({ path: `${output.replace(/\.mp4$/, '')}-${t}.png` });
    }
    await browser.close();
    return;
  }

  const ffmpeg = spawn('ffmpeg', [
    '-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-',
    ...(audio ? ['-i', audio, '-c:a', 'aac', '-b:a', '160k', '-shortest'] : []),
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '25', '-tune', 'animation', '-vf', 'hqdn3d=4:4:8:8', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', output,
  ], { stdio: ['pipe', 'inherit', 'inherit'] });
  const total = Math.round(duration * FPS);
  for (let i = 0; i < total; i++) {
    await page.evaluate((time) => window.renderFrame(time), i / FPS);
    const frame = await stage.screenshot({ type: 'jpeg', quality: 95 });
    if (!ffmpeg.stdin.write(frame)) await new Promise((r) => ffmpeg.stdin.once('drain', r));
    if (i % 150 === 0) process.stderr.write(`frame ${i}/${total}\n`);
  }
  ffmpeg.stdin.end();
  await new Promise((resolve, reject) => ffmpeg.on('close', (code) => (code ? reject(new Error(`ffmpeg ${code}`)) : resolve())));
  await browser.close();
  console.log(`wrote ${output}`);
})();
