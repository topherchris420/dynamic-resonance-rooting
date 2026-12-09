#!/usr/bin/env python3
"""Benchmark the circular-shift surrogate engine against the frozen path.

    python scripts/benchmark_circular_surrogates.py --output results/expected/circular_surrogates_benchmark.json

Two sections:

``transforms``
    Ways to build the circular cross-correlation table on the input the engine
    actually uses (each column centred), at prime, power-of-two and composite
    lengths, for several channel counts and difficult inputs. The table is
    circular: zero-padding to a fast length gives the linear correlation, which
    is folded back to length ``n`` here so that every method returns the same
    quantity. Errors are measured against a direct sum in extended precision,
    divided by ``||x|| * ||y||`` (the Cauchy-Schwarz bound on every entry).

``end_to_end``
    ``RootingAnalyzer.analyze`` with the fast path on and off on the same data
    and seed. Reports wall time, peak traced memory, whether every p-value and
    edge is identical, and how many surrogates the fast path rechecked exactly.

Timings depend on the machine; the identity checks do not. Run with
``OMP_NUM_THREADS=1`` (and the OpenBLAS and MKL equivalents) for steadier
timings. Nothing here measures predictive skill: a faster or more accurate
surrogate null says nothing about whether a lead-lag edge carries a trading
signal.
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import scipy
import scipy.fft

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from drr_framework.circular_surrogates import circular_cross_correlation  # noqa: E402
from drr_framework.rooting import RootingAnalyzer  # noqa: E402

LENGTHS = [127, 128, 1000, 1009, 4096, 4099]
QUICK_LENGTHS = [127, 128, 1009]
CHANNELS = [1, 3, 8]
REFERENCE_MAX_LENGTH = 4099


def _panel(kind: str, n: int, channels: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, channels))
    if kind == "noise":
        return noise
    if kind == "random walk":
        return np.cumsum(noise, axis=0)
    if kind == "constant":
        return np.full((n, channels), 3.0)
    if kind == "impulse":
        data = np.zeros((n, channels))
        data[n // 3, :] = 1.0
        return data
    if kind == "offset 1e8":
        return 1e8 + noise
    if kind == "scale 1e-9":
        return 1e-9 * noise
    if kind == "scale 1e50":
        return 1e50 * noise
    if kind == "mixed scales":
        return noise * np.logspace(-6, 6, channels)[None, :]
    raise ValueError(kind)


SIGNALS = [
    "noise",
    "random walk",
    "constant",
    "impulse",
    "offset 1e8",
    "scale 1e-9",
    "scale 1e50",
    "mixed scales",
]


def _numpy_length_n(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The first implementation: NumPy's FFT at length ``n`` for every ``n``."""
    n = x.shape[0]
    spectrum = np.conj(np.fft.rfft(x, axis=0))[:, :, None] * np.fft.rfft(y, axis=0)[:, None]
    return np.moveaxis(np.fft.irfft(spectrum, n=n, axis=0), 0, -1)


def _scipy_length_n(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    spectrum = np.conj(scipy.fft.rfft(x, axis=0))[:, :, None] * scipy.fft.rfft(y, axis=0)[:, None]
    return np.moveaxis(scipy.fft.irfft(spectrum, n=n, axis=0), 0, -1)


def _padded_then_folded(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear correlation at a fast padded length, folded back to circular lags."""
    n = x.shape[0]
    size = scipy.fft.next_fast_len(2 * n - 1, real=True)
    spectrum = (
        np.conj(scipy.fft.rfft(x, n=size, axis=0))[:, :, None]
        * scipy.fft.rfft(y, n=size, axis=0)[:, None]
    )
    linear = scipy.fft.irfft(spectrum, n=size, axis=0)
    # linear[k] holds lag k for 0 <= k < n and lag k - size for size - n < k < size.
    folded = linear[:n].copy()
    folded[1:] += linear[size - n + 1 :]
    return np.moveaxis(folded, 0, -1)


def _direct(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """O(n**2) sum per pair, in double precision, vectorised over lags."""
    n = x.shape[0]
    index = (np.arange(n)[:, None] + np.arange(n)[None, :]) % n  # [k, u] -> u + k
    out = np.empty((x.shape[1], y.shape[1], n))
    for a in range(x.shape[1]):
        for b in range(y.shape[1]):
            out[a, b] = y[index, b] @ x[:, a]
    return out


METHODS: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "shipped: length n if 5-smooth, else padded and folded": circular_cross_correlation,
    "numpy rfft, length n": _numpy_length_n,
    "scipy rfft, length n": _scipy_length_n,
    "scipy rfft, padded to next_fast_len(2n-1), folded": _padded_then_folded,
    "direct O(n^2)": _direct,
}


def _reference(x: np.ndarray, y: np.ndarray, pairs: int) -> np.ndarray:
    """Direct sum in extended precision for the first ``pairs`` sources and targets."""
    n = x.shape[0]
    xs = x[:, :pairs].astype(np.longdouble)
    ys = y[:, :pairs].astype(np.longdouble)
    out = np.empty((pairs, pairs, n), dtype=np.longdouble)
    chunk = max(1, 4_000_000 // n)
    for start in range(0, n, chunk):
        lags = np.arange(start, min(n, start + chunk))
        index = (np.arange(n)[None, :] + lags[:, None]) % n
        for b in range(pairs):
            shifted = ys[:, b][index]  # [lag, u]
            for a in range(pairs):
                out[a, b, lags] = np.sum(shifted * xs[:, a][None, :], axis=1)
    return out


def _time_call(func: Callable[[], object], repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        func()
        best = min(best, time.perf_counter() - started)
    return best


def _peak_bytes(func: Callable[[], object]) -> int:
    tracemalloc.start()
    try:
        func()
        return int(tracemalloc.get_traced_memory()[1])
    finally:
        tracemalloc.stop()


def run_transforms(lengths: List[int], repeats: int) -> List[dict]:
    rows = []
    for n in lengths:
        for channels in CHANNELS:
            for kind in SIGNALS:
                data = _panel(kind, n, channels, seed=n + channels)
                centred = data - data.mean(axis=0, keepdims=True)
                pairs = min(channels, 2)
                reference = None
                if n <= REFERENCE_MAX_LENGTH:
                    reference = _reference(centred, centred, pairs)
                    norms = np.sqrt(np.sum(centred[:, :pairs].astype(np.longdouble) ** 2, axis=0))
                    bound = norms[:, None, None] * norms[None, :, None]
                for name, method in METHODS.items():
                    if name.startswith("direct") and (n > 1009 or channels > 3):
                        continue
                    call = functools.partial(method, centred, centred)
                    table = call()
                    row = {
                        "n": n,
                        "channels": channels,
                        "signal": kind,
                        "method": name,
                        "seconds": _time_call(call, repeats),
                        "peak_mib": _peak_bytes(call) / 2**20,
                    }
                    if reference is not None:
                        error = np.abs(table[:pairs, :pairs].astype(np.longdouble) - reference)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            relative = np.where(bound > 0, error / bound, error)
                        row["max_abs_error"] = float(np.max(error))
                        row["max_error_over_norm_bound"] = float(np.max(relative))
                    rows.append(row)
    return rows


WORKLOADS = [
    # name, method, n, variables, max_lag, surrogates
    ("lagged, n=512 V=3 L=3 S=199", "lagged_correlation", 512, 3, 3, 199),
    ("lagged, n=1009 V=4 L=4 S=499", "lagged_correlation", 1009, 4, 4, 499),
    ("lagged, n=4096 V=5 L=4 S=199", "lagged_correlation", 4096, 5, 4, 199),
    ("lagged, n=4099 V=8 L=6 S=199", "lagged_correlation", 4099, 8, 6, 199),
    ("lagged, n=16384 V=4 L=8 S=99", "lagged_correlation", 16384, 4, 8, 99),
    ("whitened, n=1013 V=4 L=4 S=199", "whitened_correlation", 1013, 4, 4, 199),
    ("whitened, n=4096 V=5 L=4 S=199", "whitened_correlation", 4096, 5, 4, 199),
]
QUICK_WORKLOADS = WORKLOADS[:2] + WORKLOADS[5:6]


def _workload_data(n: int, variables: int, seed: int) -> np.ndarray:
    """AR(1) channels at memory 0.9 with variable 0 leading variable 1 by two steps."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, variables))
    data = np.zeros((n, variables))
    for t in range(1, n):
        data[t] = 0.9 * data[t - 1] + noise[t]
        if t >= 2:
            data[t, 1] += 0.3 * data[t - 2, 0]
    return data


def run_end_to_end(workloads: list, repeats: int) -> List[dict]:
    rows = []
    for name, method, n, variables, max_lag, surrogates in workloads:
        data = _workload_data(n, variables, seed=n)
        kwargs = dict(max_lag=max_lag, n_surrogates=surrogates, random_state=7, method=method)
        results = {}
        row: dict = {"workload": name}
        for label, flag in (("fast", True), ("frozen", False)):
            analyzer = RootingAnalyzer(fast_circular_surrogates=flag)
            call = functools.partial(analyzer.analyze, data, **kwargs)
            results[label] = call()
            row[f"{label}_seconds"] = _time_call(call, repeats)
            row[f"{label}_peak_mib"] = _peak_bytes(call) / 2**20
            if flag:
                row["engine"] = analyzer.surrogate_report["engine"]
                row["exact_rechecks"] = analyzer.surrogate_report["exact_rechecks"]
                row["max_tolerance"] = analyzer.surrogate_report.get("max_tolerance")
        fast, frozen = results["fast"], results["frozen"]
        row["identical"] = bool(
            all(
                np.array_equal(fast[key], frozen[key], equal_nan=True)
                for key in ("score_matrix", "effective_lag", "p_values", "adjusted_p_values")
            )
            and fast["candidate_edges"] == frozen["candidate_edges"]
            and fast["significant_edges"] == frozen["significant_edges"]
        )
        row["significant_edges"] = len(fast["significant_edges"])
        row["speedup"] = row["frozen_seconds"] / row["fast_seconds"]
        rows.append(row)
    return rows


def _markdown(transforms: List[dict], end_to_end: List[dict]) -> str:
    lines = ["## End to end", ""]
    lines.append(
        "| workload | frozen s | fast s | speedup | frozen MiB | fast MiB | rechecks "
        "| identical |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for row in end_to_end:
        lines.append(
            f"| {row['workload']} | {row['frozen_seconds']:.3f} | {row['fast_seconds']:.3f} "
            f"| {row['speedup']:.1f}x | {row['frozen_peak_mib']:.1f} | {row['fast_peak_mib']:.1f} "
            f"| {row['exact_rechecks']} | {row['identical']} |"
        )
    lines += ["", "## Circular table (worst case over signals)", ""]
    lines.append("| n | V | method | median ms | peak MiB | worst error / norm bound |")
    lines.append("|---:|---:|---|---:|---:|---:|")
    keys = sorted({(r["n"], r["channels"], r["method"]) for r in transforms})
    for n, channels, method in keys:
        group = [
            r for r in transforms if (r["n"], r["channels"], r["method"]) == (n, channels, method)
        ]
        errors = [r["max_error_over_norm_bound"] for r in group if "max_error_over_norm_bound" in r]
        worst = f"{max(errors):.1e}" if errors else "n/a"
        lines.append(
            f"| {n} | {channels} | {method} "
            f"| {1e3 * float(np.median([r['seconds'] for r in group])):.3f} "
            f"| {max(r['peak_mib'] for r in group):.2f} | {worst} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="Write the measurements as JSON here.")
    parser.add_argument("--quick", action="store_true", help="Fewer lengths and workloads.")
    parser.add_argument("--repeats", type=int, default=3, help="Keep the best of this many runs.")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    transforms = run_transforms(QUICK_LENGTHS if args.quick else LENGTHS, args.repeats)
    end_to_end = run_end_to_end(QUICK_WORKLOADS if args.quick else WORKLOADS, args.repeats)
    report = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "machine": platform.machine(),
        },
        "transforms": transforms,
        "end_to_end": end_to_end,
    }
    print(_markdown(transforms, end_to_end))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not all(row["identical"] for row in end_to_end):
        print("Fast and frozen results differ.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
