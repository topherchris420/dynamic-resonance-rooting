"""Cycle-local feature extraction and all-channel waveform duplicate audit."""

import sys
import zipfile

import numpy as np
from scipy.signal import resample_poly, welch
from scipy.spatial import cKDTree

from design import PHYSICAL, RATES, ROOT, VIRTUAL

sys.path.insert(0, str(ROOT / "src"))
from drr_framework import _spectral
from drr_framework.modules import DepthCalculator, RootingAnalyzer

FAST = ["PS1", "PS2", "EPS1", "FS1", "FS2"]
PAIRS = [("PS1", "PS2"), ("PS2", "FS1"), ("EPS1", "FS1"), ("FS1", "FS2")]
TOL = {name: {"EPS1": 0.5, "VS1": 0.001}.get(name, 0.01) for name in PHYSICAL}
FAMILIES = {
    "stat": ("stat",),
    "spectral": ("spectral",),
    "lag": ("lag",),
    "depth": ("depth",),
    "rooting": ("rooting",),
    "drr": ("depth", "rooting"),
    "combined": ("stat", "spectral", "lag"),
    "augmented": ("stat", "spectral", "lag", "depth", "rooting"),
}


def load_signals(path):
    data = {}
    with zipfile.ZipFile(path) as z:
        for name, rate in RATES.items():
            with z.open(name + ".txt") as f:
                a = np.loadtxt(f, delimiter="\t")
            if a.shape != (2205, rate * 60) or not np.isfinite(a).all():
                raise ValueError(f"Invalid sensor data: {name}")
            data[name] = a
    return data


def duplicate_pairs(data):
    # Mean differences cannot exceed the maximum pointwise deviation.
    # This necessary prefilter is followed by native-rate verification.
    sketches = [data[k].reshape(len(data[k]), 12, -1).mean(axis=2) / TOL[k] for k in PHYSICAL]
    pairs = cKDTree(np.column_stack(sketches)).query_pairs(
        1.0000001, p=np.inf, output_type="ndarray"
    )
    near, exact = [], []
    for a, b in pairs:
        if all(np.max(np.abs(data[k][a] - data[k][b])) <= TOL[k] + 1e-12 for k in PHYSICAL):
            near.append((int(a), int(b)))
            if all(np.array_equal(data[k][a], data[k][b]) for k in PHYSICAL):
                exact.append((int(a), int(b)))
    return {"candidate_count": len(pairs), "near_pairs": near, "exact_pairs": exact}


def corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    return np.divide(np.sum(a * b, axis=1), den, out=np.zeros_like(den), where=den > 1e-12)


def features(data):
    if not _spectral.SCIPY_AVAILABLE:
        raise RuntimeError("Registered DRR backend requires SciPy")
    columns = {}
    depths, roots = DepthCalculator(), RootingAnalyzer()
    aligned = {}
    for name, rate in RATES.items():
        a = data[name]
        for label, fn in [
            ("mean", np.mean),
            ("std", np.std),
            ("min", np.min),
            ("max", np.max),
            ("median", np.median),
        ]:
            columns["stat", name, label] = fn(a, axis=1)
        freq, power = welch(a, fs=rate, nperseg=min(256, a.shape[1]), axis=1)
        p = power[:, 1:]
        total = p.sum(axis=1)
        frac = np.divide(p, total[:, None], out=np.zeros_like(p), where=total[:, None] > 1e-14)
        columns["spectral", name, "peak_hz"] = np.where(
            total > 1e-14, freq[1:][p.argmax(axis=1)], 0
        )
        columns["spectral", name, "centroid_hz"] = frac @ freq[1:]
        columns["spectral", name, "entropy"] = -np.sum(
            frac * np.log(np.maximum(frac, 1e-300)), axis=1
        ) / np.log(p.shape[1])
        for i, idx in enumerate(np.array_split(np.arange(p.shape[1]), 4)):
            columns["spectral", name, f"band_fraction_{i+1}"] = frac[:, idx].sum(axis=1)
        for lag in sorted({1, max(1, round(0.5 * rate)), rate}):
            columns["lag", name, f"acf_{lag}"] = corr(a[:, :-lag], a[:, lag:])
        # Work at native rate for marginal features; use 10 Hz only for pair comparisons.
        if name in FAST:
            aligned[name] = (
                resample_poly(a, 1, rate // 10, axis=1, padtype="line") if rate > 10 else a
            )
        d = []
        for row in a:
            v = depths.calculate(row, len(row), sampling_rate=rate)
            d.append([v["resonance_depth"], *v["components"].values()])
        for k, col in zip(["composite", *v["components"]], np.asarray(d).T, strict=True):
            columns["depth", name, k] = col
    stack = np.stack([aligned[n] for n in FAST], axis=-1)
    rooted = [
        roots.analyze(row, max_lag=5, method="lagged_correlation", n_surrogates=0) for row in stack
    ]
    for left, right in PAIRS:
        a, b = aligned[left], aligned[right]
        lag_grid = np.arange(-5, 6)
        co = np.column_stack(
            [
                (
                    corr(a[:, -k:], b[:, :k])
                    if k < 0
                    else corr(a[:, :-k], b[:, k:]) if k > 0 else corr(a, b)
                )
                for k in lag_grid
            ]
        )
        peak = np.argmax(np.abs(co), axis=1)
        edge = f"{left}-{right}"
        columns["lag", edge, "zero"] = co[:, 5]
        columns["lag", edge, "signed_peak"] = co[np.arange(len(a)), peak]
        columns["lag", edge, "peak_lag"] = lag_grid[peak]
        for src, dst in [(left, right), (right, left)]:
            i, j = FAST.index(src), FAST.index(dst)
            for key in ["score_matrix", "effective_lag"]:
                columns["rooting", f"{src}-{dst}", key] = np.array([v[key][i, j] for v in rooted])
    keys = list(columns)
    matrix = np.column_stack(list(columns.values()))
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite feature matrix")
    return keys, matrix


def select(keys, arm, virtual):
    sel = [
        i
        for i, (family, channel, _) in enumerate(keys)
        if family in FAMILIES[arm] and (virtual or channel not in VIRTUAL)
    ]
    return np.array(sel)
