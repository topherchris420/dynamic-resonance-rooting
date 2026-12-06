"""Synthesize the soundtrack for assets/film/ad/index.html (55 s, 48 kHz stereo WAV).

A soft piano score with foley cued to the film: pen scratch while the ink line
is drawn, a plink for each drop, a note when its ripple reaches lily pad A and
another when it reaches pad B (so you hear which one moves first), a muffled
dive below the surface, pencil ticks for the 99 chance roots, a warm chord when
the real root is inked, a marker swipe, a page turn and a resolving close.

    python scripts/make_ad_audio.py /tmp/drr-ad.wav
"""

from __future__ import annotations

import sys
import wave

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48_000
DUR = 55.0
rng = np.random.default_rng(3)
n = int(SR * DUR)
t = np.arange(n) / SR
L = np.zeros(n)
R = np.zeros(n)


def add(sig, start, gain=1.0, pan=0.0):
    i0 = int(start * SR)
    if i0 >= n or i0 < 0:
        return
    sig = sig[: n - i0]
    L[i0 : i0 + len(sig)] += sig * gain * np.sqrt(0.5 * (1 - pan))
    R[i0 : i0 + len(sig)] += sig * gain * np.sqrt(0.5 * (1 + pan))


def band(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], btype="band", fs=SR, output="sos"), x)


def low(x, f):
    return sosfilt(butter(2, f, btype="low", fs=SR, output="sos"), x)


def piano(freq, length=3.2, vel=1.0):
    tt = np.arange(int(length * SR)) / SR
    out = np.zeros_like(tt)
    for k in range(1, 8):
        f = freq * k * (1 + 0.0004 * k * k)
        out += np.sin(2 * np.pi * f * tt + k) * (1 / k**1.4) * np.exp(-tt * (0.9 + 0.55 * k))
    attack = np.clip(tt / 0.004, 0, 1)
    hammer = band(rng.standard_normal(len(tt)), 1500, 6000) * np.exp(-tt * 90) * 0.04
    return (out * attack + hammer) * vel * 0.32


def note(name):
    names = {
        "C": -9,
        "C#": -8,
        "D": -7,
        "D#": -6,
        "E": -5,
        "F": -4,
        "F#": -3,
        "G": -2,
        "G#": -1,
        "A": 0,
        "A#": 1,
        "B": 2,
    }
    pitch, octave = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((names[pitch] + 12 * (octave - 4)) / 12)


def chord(names, start, vel=0.6, spread=0.025, length=4.5):
    for i, nm in enumerate(names):
        add(piano(note(nm), length, vel), start + i * spread, 1.0, pan=(i - len(names) / 2) * 0.12)


def noise(length):
    return rng.standard_normal(int(length * SR))


# --- room tone and a warm pad bed ---------------------------------------
room = low(noise(DUR), 400) * 0.004
L += room
R += np.roll(room, 900)
pad_env = np.interp(
    t,
    [0, 3, 11, 22, 24, 31, 36, 46, 49, 53, 55],
    [0, 0.4, 0.55, 0.5, 0.35, 0.7, 0.55, 0.5, 0.75, 0.6, 0],
)
pad = np.zeros(n)
progression = [
    (0, ["D3", "A3", "F#4"]),
    (8, ["B2", "F#3", "D4"]),
    (16, ["G2", "D3", "B3"]),
    (24, ["A2", "E3", "C#4"]),
    (31, ["D3", "A3", "F#4"]),
    (38, ["G2", "D3", "B3"]),
    (44, ["A2", "E3", "C#4"]),
    (48.2, ["D3", "A3", "F#4"]),
]
for i, (start, names) in enumerate(progression):
    end = progression[i + 1][0] if i + 1 < len(progression) else DUR
    env = np.interp(t, [start, start + 1.5, end, end + 1.5], [0, 1, 1, 0], left=0, right=0)
    for nm in names:
        f = note(nm)
        pad += (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t + 1)) * env
pad = low(pad, 1200) * pad_env * 0.035
L += pad
R += np.roll(pad, int(0.013 * SR))

# --- act I: pen on paper + opening motif --------------------------------
scratch = band(noise(3.6), 2500, 7000) * (
    0.6 + 0.4 * np.abs(np.sin(np.arange(int(3.6 * SR)) / SR * 2 * np.pi * 3.1))
)
add(scratch * 0.05, 1.0, pan=-0.2)
for i, nm in enumerate(["D5", "A4", "F#4", "A4", "E5"]):
    add(piano(note(nm), 3.0, 0.55), 1.4 + i * 0.9, pan=0.15 * (i % 2 * 2 - 1))

# --- act II: the dive into the line --------------------------------------
swell = (
    low(noise(4.0), 900) * np.linspace(0, 1, int(4 * SR)) ** 2 * np.linspace(1, 0.2, int(4 * SR))
)
add(swell * 0.12, 7.0)
water_bed = band(noise(DUR), 200, 1400) * np.interp(
    t, [8, 11, 22, 23.5, 26], [0, 0.012, 0.012, 0.004, 0], left=0, right=0
)
L += water_bed
R += np.roll(water_bed, 1200)

# --- act III: drops, ripples reaching A then B ---------------------------
DROPS = [11.6, 13.3, 15.0, 16.7, 18.4, 20.1]
MELODY_A = ["D5", "F#5", "A5", "F#5", "E5", "D5"]
MELODY_B = ["A4", "D5", "E5", "D5", "C#5", "A4"]
for d, na, nb in zip(DROPS, MELODY_A, MELODY_B):
    tt = np.arange(int(0.12 * SR)) / SR
    plink = np.sin(2 * np.pi * np.cumsum(700 + 1600 * tt / 0.12) / SR) * np.exp(-tt * 40)
    add(plink * 0.18, d)
    add(piano(note(na), 2.6, 0.55), d + 120 / 380, pan=-0.35)  # ripple reaches pad A
    add(piano(note(nb), 2.6, 0.38), d + 780 / 380, pan=0.35)  # ...and pad B, later

# --- act IV: under the surface ------------------------------------------
dive = low(noise(2.8), 600) * np.hanning(int(2.8 * SR))
add(dive * 0.25, 22.0)
drone = low(np.sin(2 * np.pi * note("D2") * t) + 0.5 * np.sin(2 * np.pi * note("A2") * t), 300)
drone *= np.interp(t, [23, 25, 34, 36.5], [0, 1, 1, 0], left=0, right=0) * 0.05
L += drone
R += drone
for j in range(99):  # pencil sketching chance
    when = 27.0 + j * (3.8 / 99)
    tick = band(noise(0.03), 2000, 6000) * np.exp(-np.arange(int(0.03 * SR)) / SR * 160)
    add(tick * 0.06, when, pan=rng.uniform(-0.5, 0.5))
chord(["D3", "A3", "D4", "F#4", "A4"], 31.0, vel=0.6, spread=0.06, length=5.0)  # the real root
add(piano(note("D5"), 3.0, 0.5), 32.6)
swipe = band(noise(0.7), 800, 4000) * np.hanning(int(0.7 * SR))
add(swipe * 0.08, 32.6)

# --- act V: back to the desk --------------------------------------------
air = band(noise(4.5), 300, 3000) * np.hanning(int(4.5 * SR))
add(air * 0.05, 36.0)
for i, nm in enumerate(["F#4", "A4", "D5", "E5"]):
    add(piano(note(nm), 3.0, 0.42), 37.0 + i * 1.2, pan=0.2 * (i % 2 * 2 - 1))
add(swipe * 0.07, 41.0)
add(scratch[: int(2.8 * SR)] * 0.04, 42.6, pan=-0.3)
add(piano(note("B4"), 3.0, 0.4), 44.0)
rustle = (
    band(noise(1.6), 600, 5000)
    * np.hanning(int(1.6 * SR))
    * (0.6 + 0.4 * np.abs(np.sin(np.arange(int(1.6 * SR)) / SR * 40)))
)
add(rustle * 0.16, 45.8)

# --- act VI: title page --------------------------------------------------
chord(["D3", "A3", "D4", "F#4", "A4", "E5"], 48.2, vel=0.65, spread=0.05, length=6.0)
add(swipe * 0.06, 49.9)
add(scratch[: int(1.7 * SR)] * 0.04, 50.8)
add(piano(note("F#5"), 3.4, 0.5), 50.8)
add(piano(note("A5"), 3.4, 0.45), 51.6)
add(piano(note("D6"), 4.0, 0.4), 52.4)

# --- master: gentle reverb, fade, normalise ------------------------------
mix = np.stack([L, R], axis=1)
for delay, gain in (
    (0.031, 0.35),
    (0.047, 0.3),
    (0.073, 0.25),
    (0.11, 0.2),
    (0.17, 0.14),
    (0.23, 0.1),
):
    d = int(delay * SR)
    mix[d:, 0] += low(mix[:-d, 1], 3500) * gain * 0.5
    mix[d:, 1] += low(mix[:-d, 0], 3500) * gain * 0.5
fade = np.clip((DUR - t) / 1.5, 0, 1) * np.clip(t / 0.4, 0, 1)
mix *= fade[:, None]
mix = np.tanh(mix * 1.2)
mix /= np.max(np.abs(mix)) * 1.12
pcm = (mix * 32767).astype("<i2")

out = sys.argv[1] if len(sys.argv) > 1 else "drr-ad.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(f"wrote {out}")
