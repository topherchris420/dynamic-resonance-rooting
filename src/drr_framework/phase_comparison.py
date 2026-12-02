"""Reproducible synthetic comparison for the planted-phase challenge (research only)."""

import argparse
import gzip
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import signal

from .competing_hypotheses import _symbols, analyze_hypotheses
from .planted_phase_benchmark import ALPHA, BINS, FRACTIONS, MAX_LAG, PLANTED_LAG, SHIFT_RADIUS
from .planted_phase_benchmark import make_phase_challenge

LAGS = (-3, -2, -1, 1, 2, 3)
PHASE_NOISE = ("clean", "white", "red")
STRATA = tuple(("phase", n, noise) for n in (512, 1024) for noise in PHASE_NOISE) + (
    ("transition", 512, "clean"),
)
METHODS = ("drr_te", "xcorr", "welch_phase", "quartile_mi", "fourier_hsic", "transition_corr")
ROOT_SEED = 20261202
# Separate namespaces for thresholds, null audit and paired alternatives.
SPLITS = ("calibration", "null_audit", "alternative")


def substream(root, stratum, split, index, component):
    return np.random.SeedSequence([root, stratum, SPLITS.index(split), index, component])


def assigned_lag(root, stratum, split, index):
    """Random order within complete blocks of six, independent of the signals."""
    rng = np.random.default_rng(substream(root, stratum, split, index // len(LAGS), 0))
    return int(rng.permutation(LAGS)[index % len(LAGS)])


def measurement_noise(rng, n, kind):
    """Independent channels, each with unit ensemble variance."""
    if kind == "white":
        return rng.standard_normal((2, n))
    if kind == "red":
        # Stationary Gaussian process on a circle. Normalize the exact circular filter.
        k = np.arange(n)
        kernel = 0.8**k
        response = np.fft.rfft(kernel / np.linalg.norm(kernel))
        return np.fft.irfft(np.fft.rfft(rng.standard_normal((2, n))) * response, n=n)
    raise ValueError("unknown noise condition")


def phase_records(n, noise, data_seed, noise_seed, signed_lag, planted):
    """Keep the observed marginal spectra matched across the nested alternative arms."""
    x, control, variants, counts = make_phase_challenge(n, data_seed, FRACTIONS)
    control_fft = np.fft.rfft(control)
    if noise != "clean":
        nx, ny = measurement_noise(np.random.default_rng(noise_seed), n, noise)
        x = x + nx
        observed_control_fft = np.fft.rfft(control + ny)
    else:
        observed_control_fft = control_fft
    arms = zip(FRACTIONS, variants, counts) if planted else [(0.0, control, 0)]
    for fraction, y, count in arms:
        if noise != "clean":
            # Couple noise across arms by the same phase rotation as the clean target.
            # Conditional on the clean pair, this preserves the Gaussian noise law.
            rotation = np.exp(1j * (np.angle(np.fft.rfft(y)) - np.angle(control_fft)))
            y = np.fft.irfft(observed_control_fft * rotation, n=n)
        y = np.roll(y, abs(signed_lag) - PLANTED_LAG)
        mismatch = float(np.max(np.abs(np.abs(np.fft.rfft(y)) - np.abs(observed_control_fft))))
        pair = (x, y) if signed_lag > 0 else (y, x)
        yield fraction, count, mismatch, pair


def transition_records(n, rng, signed_lag, planted):
    """Separate binary positive control with a probabilistic target transition."""
    lag = abs(signed_lag)
    x = rng.choice([-1.0, 1.0], n)
    y = rng.choice([-1.0, 1.0], n)
    if planted:
        # Innovation flips the planted sign with probability 1/4.
        increments = x[:-lag] * rng.choice([-1.0, 1.0], n - lag, p=[0.25, 0.75])
        y[lag:] = y[lag - 1] * np.cumprod(increments)
    pair = (x, y) if signed_lag > 0 else (y, x)
    yield float(planted), None, None, pair


def abs_corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(abs(a @ b) / scale) if scale else 0.0


def mutual_information(a, b):
    """Plug-in four-state mutual information in bits, with ties kept together."""
    counts = np.bincount(4 * a + b, minlength=16).reshape(4, 4)
    i, j = np.nonzero(counts)
    observed = counts[i, j]
    expected = counts.sum(axis=1)[i] * counts.sum(axis=0)[j] / len(a)
    return float(np.sum(observed * np.log2(observed / expected)) / len(a))


def fourier_features(a):
    sd = np.std(a)
    z = (a - np.mean(a)) / sd if sd else np.zeros_like(a)
    angles = z[:, None] * np.array([0.5, 1.0, 2.0])
    return np.column_stack([np.sin(angles), np.cos(angles)]) / np.sqrt(3)


def welch_scores(x, y):
    """Broadband magnitude coherence and signed-delay complex coherency alignment."""
    options = dict(nperseg=64, noverlap=32, window="hann", detrend="constant")
    f, xy = signal.csd(x, y, **options)  # SciPy uses conjugate(X) * Y.
    _, xx = signal.welch(x, **options)
    _, yy = signal.welch(y, **options)
    denom = np.sqrt(xx * yy)
    c = np.divide(xy, denom, out=np.zeros_like(xy), where=denom > 0)[1:-1]
    rot = np.exp(2j * np.pi * np.outer(LAGS, f[1:-1]))
    return float(np.mean(np.abs(c) ** 2)), np.abs(np.mean((rot * c).real, axis=1))


def score_pair(x, y):
    """Accept observations only. Signed lags are positive when X leads Y."""
    native = analyze_hypotheses(x, y, max_lag=MAX_LAG, bins=BINS, shift_radius=SHIFT_RADIUS)
    native_by_lag = {
        r["lag"] * (1 if r["direction"] == "x_to_y" else -1): r for r in native["directional"]
    }
    msc, spectral = welch_scores(x, y)
    s = [_symbols(v, 4) for v in (x, y)]
    h = [fourier_features(v) for v in (x, y)]
    # Same number of aligned samples for all time-domain baseline candidates.
    t = np.arange(MAX_LAG, len(x))
    records = []
    for i, k in enumerate(LAGS):
        src, dst = (0, 1) if k > 0 else (1, 0)
        a, b = (x, y) if k > 0 else (y, x)
        u = t - abs(k)
        fa, fb = h[src][u], h[dst][t]
        cov = (fa - fa.mean(axis=0)).T @ (fb - fb.mean(axis=0)) / len(t)
        row = native_by_lag[k]
        records.append(
            dict(
                lag=k,
                drr_te=row["transfer_entropy_bits"],
                xcorr=abs_corr(a[u], b[t]),
                welch_phase=spectral[i],
                quartile_mi=mutual_information(s[src][u], s[dst][t]),
                fourier_hsic=float(np.sum(cov**2)),
                transition_corr=abs_corr(a[u], b[t] * b[t - 1]),
                native_p=row["p_shift"],
                native_holm=row["p_holm"],
                gain_bits=row["source_gain_bits"],
                welch_msc=msc,
            )
        )
    return records


def trial(job):
    root, stratum, split, index = job
    fixture, n, noise = STRATA[stratum]
    seed = substream(root, stratum, split, index, 1)
    k = assigned_lag(root, stratum, split, index)
    planted = split == "alternative"
    if fixture == "phase":
        arms = phase_records(n, noise, seed, substream(root, stratum, split, index, 2), k, planted)
    else:
        arms = transition_records(n, np.random.default_rng(seed), k, planted)
    output = []
    for strength, count, mismatch, pair in arms:
        scores = score_pair(*pair)
        for row in scores:
            row.update(
                fixture=fixture,
                n=n,
                noise=noise,
                split=split,
                trial=index,
                strength=strength,
                linked_bins=count,
                spectrum_error=mismatch,
                designated_lag=k,
            )
        output.extend(scores)
    return output


def run(output, calibration=399, null_audit=192, alternatives=96, root=ROOT_SEED, workers=1):
    """Write raw candidate scores in deterministic order independent of worker count."""
    if calibration < 19 or min(null_audit, alternatives, workers) < 1 or root < 0:
        raise ValueError(
            "use >=19 calibration draws, positive evaluation counts and nonnegative seed"
        )
    jobs = [
        (root, z, split, i)
        for z in range(len(STRATA))
        for split, size in zip(SPLITS, (calibration, null_audit, alternatives))
        for i in range(size)
    ]
    if workers == 1:
        rows = list(chain.from_iterable(map(trial, jobs)))
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(chain.from_iterable(pool.map(trial, jobs, chunksize=4)))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame.from_records(rows)
    # Fix gzip header timestamp and omit the filename for byte-for-byte replay.
    with (output / "scores.csv.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            compressed.write(frame.to_csv(index=False, lineterminator="\n").encode())
    settings = dict(
        schema=1,
        root_seed=root,
        calibration=calibration,
        null_audit=null_audit,
        alternatives=alternatives,
        strata=STRATA,
        lags=LAGS,
        alpha=ALPHA,
        nominal_phase_fractions=FRACTIONS,
        transition_flip_probability=0.25,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        synthetic_only=True,
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--root", type=int, default=ROOT_SEED)
    parser.add_argument("--calibration", type=int, default=399)
    parser.add_argument("--null-audit", type=int, default=192)
    parser.add_argument("--alternatives", type=int, default=96)
    run(**vars(parser.parse_args()))
