"""Synthesize the soundtrack for assets/film/ad/index.html (60 s, 48 kHz stereo WAV).

Cues follow the film's timeline: heartbeat thumps in the cold open, a pulse
that builds through the signal storm, surrogate ticks, a riser into the title
impact at 28 s, typing clicks in the terminal scene, and a resolving outro.

    python scripts/make_ad_audio.py /tmp/drr-ad.wav
"""

from __future__ import annotations

import sys
import wave

import numpy as np

SR = 48_000
DUR = 60.0
BPM = 96
BEAT = 60 / BPM
rng = np.random.default_rng(7)
n = int(SR * DUR)
t = np.arange(n) / SR
L = np.zeros(n)
R = np.zeros(n)


def env(start, attack, hold, release):
    knots = [start, start + attack, start + attack + hold, start + attack + hold + release]
    return np.interp(t, knots, [0, 1, 1, 0], left=0, right=0)


def add(sig, start, gain=1.0, pan=0.0):
    i0 = int(start * SR)
    if i0 >= n:
        return
    sig = sig[: n - i0]
    L[i0 : i0 + len(sig)] += sig * gain * np.sqrt(0.5 * (1 - pan))
    R[i0 : i0 + len(sig)] += sig * gain * np.sqrt(0.5 * (1 + pan))


def kick(length=0.45, f0=110, f1=42):
    tt = np.arange(int(length * SR)) / SR
    freq = f1 + (f0 - f1) * np.exp(-tt * 28)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    return np.sin(phase) * np.exp(-tt * 7.5)


def noise_burst(length, decay, hp=True):
    x = rng.standard_normal(int(length * SR))
    if hp:
        x = np.diff(x, prepend=0)
    return x * np.exp(-np.arange(len(x)) / SR * decay)


def lowpass(x, cutoff):
    from scipy.signal import lfilter

    a = np.exp(-2 * np.pi * cutoff / SR)
    return lfilter([1 - a], [1, -a], x)


# --- pad: A minor progression, swelling through the film -----------------
chords = [
    (220.0, 261.63, 329.63),
    (174.61, 220.0, 261.63),
    (130.81, 196.0, 261.63),
    (196.0, 246.94, 293.66),
]
chord_len = 4 * BEAT * 2  # two bars per chord
pad = np.zeros(n)
for k in range(int(DUR / chord_len) + 1):
    start = k * chord_len
    freqs = chords[k % 4]
    e = env(start, 1.2, chord_len - 1.2, 1.6)
    for f in freqs:
        for det in (-0.6, 0.6):
            pad += np.sin(2 * np.pi * (f + det) * t + rng.uniform(0, 6)) * e * 0.06
            pad += np.sin(2 * np.pi * (f / 2 + det) * t) * e * 0.035
swell = np.interp(
    t,
    [0, 5, 11, 16, 22, 27.6, 28, 32, 45, 52, 56, 60],
    [0.15, 0.35, 0.55, 0.45, 0.6, 0.85, 1.0, 0.7, 0.75, 0.6, 0.8, 0.0],
)
pad *= swell
L += pad
R += np.roll(pad, int(0.011 * SR))

# --- cold open: heartbeat thumps synced to the ECG -----------------------
for b in np.arange(1.2, 5.0, 0.9):
    add(kick(0.35, 80, 38), b, 0.55)
    add(kick(0.3, 70, 36), b + 0.16, 0.35)

# --- main pulse 5–28 s and 32–52 s ---------------------------------------
beats = [b for b in np.arange(5.0, 27.9, BEAT)] + [b for b in np.arange(32.2, 52.0, BEAT)]
for b in beats:
    ramp = min(1.0, (b - 5) / 6) if b < 28 else 1.0
    if 11.2 < b < 16:  # the question: half-time, more space
        if int(round((b - 5) / BEAT)) % 2:
            continue
    add(kick(), b, 0.7 * ramp)
    if b > 16 or b > 32:
        add(noise_burst(0.06, 70), b + BEAT / 2, 0.05, pan=0.3)
    if b > 32.2:
        add(noise_burst(0.04, 90), b + BEAT / 4, 0.025, pan=-0.3)
        add(noise_burst(0.04, 90), b + 3 * BEAT / 4, 0.025, pan=0.3)

# --- signal storm shimmer ------------------------------------------------
shimmer = rng.standard_normal(n) * env(5.0, 1.5, 3.5, 1.5)
shimmer = np.diff(shimmer, prepend=0) * 0.03
L += shimmer
R += np.roll(shimmer, 300)

# --- spectrum: rising tone locking onto the peak -------------------------
seg = (t >= 17.0) & (t < 21.5)
f = np.where(seg, 300 + 580 * np.clip((t - 17.0) / 1.6, 0, 1), 0)
tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(17.0, 0.4, 3.4, 0.7) * 0.05
L += tone
R += tone

# --- surrogate ticks (99 of them, 23.3–26.1 s) ---------------------------
for j in range(99):
    when = 23.3 + j * (2.8 / 99)
    blip = np.sin(2 * np.pi * (1800 + 400 * rng.random()) * np.arange(int(0.012 * SR)) / SR)
    add(blip * np.exp(-np.arange(len(blip)) / SR * 300), when, 0.06, pan=rng.uniform(-0.6, 0.6))
# the real edge lands
add(kick(0.6, 160, 50), 26.3, 0.6)

# --- riser into the title impact ----------------------------------------
rise_len = 2.0
rn = rng.standard_normal(int(rise_len * SR))
rn = np.diff(rn, prepend=0) * np.linspace(0, 1, len(rn)) ** 2.2
add(rn * 0.22, 28.0 - rise_len, 1.0)
sweep_t = np.arange(int(rise_len * SR)) / SR
sweep = (
    np.sin(2 * np.pi * np.cumsum(200 + 1400 * (sweep_t / rise_len) ** 2) / SR)
    * (sweep_t / rise_len) ** 2
)
add(sweep * 0.08, 28.0 - rise_len)

# --- title impact --------------------------------------------------------
add(kick(1.6, 140, 32) * 1.0, 28.0, 1.0)
boom = lowpass(noise_burst(2.2, 2.2, hp=False), 900)
add(boom, 28.0, 0.9)
add(noise_burst(1.2, 4.0), 28.0, 0.16)

# --- lab click / terminal typing ----------------------------------------
add(noise_burst(0.03, 200), 35.6, 0.25)
cmd_len = 98
for c in range(cmd_len):
    when = 40.0 + c * (2.0 / cmd_len)
    add(noise_burst(0.02, 260), when, 0.06 + 0.03 * rng.random(), pan=rng.uniform(-0.2, 0.2))
for ln in range(12):
    add(noise_burst(0.015, 300), 42.4 + ln * (1.6 / 12), 0.05)

# --- evidence: two accents ----------------------------------------------
add(kick(0.5, 130, 48), 48.6, 0.45)
add(kick(0.5, 90, 40), 49.4, 0.35)

# --- outro: converge + final hit ----------------------------------------
add(kick(1.4, 120, 34), 54.2, 0.8)
add(lowpass(noise_burst(2.5, 1.6, hp=False), 700), 54.2, 0.5)
outro = np.zeros(n)
for f in (220.0, 329.63, 440.0, 523.25):
    outro += np.sin(2 * np.pi * f * t) * env(54.2, 0.05, 2.0, 3.6) * 0.05
L += outro
R += outro

# --- master: fade, soft clip, normalise ----------------------------------
fade = np.clip((DUR - t) / 1.2, 0, 1)
mix = np.stack([L, R], axis=1) * fade[:, None]
mix = np.tanh(mix * 1.4)
mix /= np.max(np.abs(mix)) * 1.05
pcm = (mix * 32767).astype("<i2")

out = sys.argv[1] if len(sys.argv) > 1 else "drr-ad.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(f"wrote {out}")
