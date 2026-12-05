"""Conventional cycle-local signal descriptors; no DRR functions or labels."""

import numpy as np
from scipy.signal import welch

# Common absolute frequency bands where available, plus bands for fast sensors.
EDGES_HZ = (0.0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50)


def spectra(a, rate, long):
    nperseg = min(a.shape[-1], max(8, round(15 * rate))) if long else a.shape[-1]
    f, psd = welch(a, fs=rate, nperseg=nperseg, axis=-1, window="hann")
    f, psd = f[1:], psd[..., 1:]
    total = psd.sum(axis=-1)
    frac = np.divide(psd, total[..., None], out=np.zeros_like(psd), where=total[..., None] > 1e-14)
    peak = psd.argmax(axis=-1)
    cdf = frac.cumsum(axis=-1)
    yield "log_power", np.log1p(total * f[0])
    yield "peak_hz", np.where(total > 1e-14, f[peak], 0)
    yield "centroid_hz", frac @ f
    yield "median_power_hz", np.where(
        total > 1e-14, f[(cdf < 0.5).sum(axis=-1).clip(0, len(f) - 1)], 0
    )
    yield "peak_3bin_fraction", sum(
        np.take_along_axis(frac, (peak + offset).clip(0, len(f) - 1)[..., None], axis=-1)[..., 0]
        * ((peak + offset >= 0) & (peak + offset < len(f)))
        for offset in (-1, 0, 1)
    )
    if long:
        yield "entropy", -np.sum(frac * np.log(np.maximum(frac, 1e-300)), axis=-1) / np.log(len(f))
        for low, high in zip(EDGES_HZ, EDGES_HZ[1:]):
            mask = (f >= low) & ((f <= high) if high == rate / 2 else (f < high))
            if mask.any():
                yield f"fraction_{low:g}_{high:g}_hz", frac[..., mask].sum(axis=-1)


def extract(data, rates, physical):
    """Input is a mapping of physical sensor arrays, one complete cycle per row."""
    columns = {}
    for name in physical:
        a, rate = data[name], rates[name]
        for kind, vals in (
            ("welch15s", spectra(a, rate, True)),
            ("fft60s", spectra(a, rate, False)),
        ):
            for label, column in vals:
                columns["spectral_plus", name, f"{kind}_{label}"] = column
        quarters = a.reshape(len(a), 4, -1)
        for label, column in spectra(quarters, rate, False):
            for q in range(4):
                columns["spectral_plus", name, f"quarter{q + 1}_{label}"] = column[:, q]
        # The rig repeats a load cycle. Time-aligned summaries are a competing
        # explanation: at this acquisition alignment, transient waveform shape may suffice.
        bins = a.reshape(len(a), 12, -1)
        centered = bins - a.mean(axis=1)[:, None, None]
        for label, described in (("mean_offset", centered.mean(axis=2)), ("std", bins.std(axis=2))):
            for i in range(12):
                columns["cycle_shape", name, f"bin{i + 1:02d}_{label}"] = described[:, i]
    matrix = np.column_stack(list(columns.values()))
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite conventional feature")
    return list(columns), matrix
