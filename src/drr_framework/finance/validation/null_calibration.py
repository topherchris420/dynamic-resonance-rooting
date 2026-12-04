"""How well do the Quant Lab's dependence-aware nulls hold their size?

The Quant Lab tests whether a signal ``x_t`` predicts a forward target ``y_t``
(realized volatility over the next ``h`` grid rows) with
:func:`~drr_framework.finance.validation.statistics.circular_shift_rank_ic_test`
(as it stood when the study ran; see :func:`study_rotation_drr`):
the signal is rotated circularly against the target by at least one forward
window, and the rank IC is compared with the rotated ICs. The correctness audit
measured 7.5% false alarms at a nominal 5% on persistent AR(1) pairs and asked
whether that excess is Monte Carlo noise or a systematic error.

This module answers with a seeded simulation study. Every trial draws one
signal and one return path, builds the forward target on the native grid,
samples both at the signal dates and runs every inference method on the same
pair, so methods are compared on common random numbers.

Methods
-------
``rotation_drr``
    The Quant Lab test exactly as implemented when the study ran:
    ``n_rotations`` offsets drawn with replacement from ``[m, n - m]``, however
    few are admissible. :func:`study_rotation_drr` freezes that version, so the
    committed artifacts replay after the library stopped drawing with
    replacement when ``K <= n_rotations`` (the H4 remedy).
``rotation_exhaustive``
    The same randomization distribution enumerated: every admissible offset
    once, through one FFT. No Monte Carlo error.
``rotation_full_group``
    Every nonzero offset, no exclusion band: the exact group randomization
    test for a circularly stationary signal.
``rotation_subgroup``
    Only offsets that are multiples of the band ``m``, after truncating the
    series to a multiple of ``m``. A subgroup keeps exactness for a circular
    signal and keeps every reference alignment ``m`` away from the observed one.
``tts``
    The non-wrapping truncated time shift of Yuan & Shou (2024), the test the
    competing-hypotheses engine uses. The target is held on a central window
    and the signal slides without wrapping. Its p-value ``B / (r + 1)`` is
    proven valid when the shifted series is stationary.
``stationary_bootstrap``
    Politis–Romano resampling of the signal alone, independently of the
    target, with a Politis–White block length times a tuned multiplier.
``block_t``
    Ibragimov–Müller: rank IC on ``q`` contiguous blocks, t-test with
    ``q - 1`` degrees of freedom.
``hac_newey_west`` / ``iid_pearson`` / ``shuffle``
    The existing reference p-values and the replaced i.i.d. date shuffle.

Two more run beside them without competing: ``tts_naive`` (dividing by
``2r + 1``, which the engine documents as anticonservative) and
``rotation_differenced`` (the exhaustive rotation applied to the first
difference of the signal, the remedy for an integrated signal).

Seeds
-----
Each trial's generator is derived from ``(root seed, phase, cell, trial)`` with
:class:`numpy.random.SeedSequence`. Phase 0 is development, phase 1 calibration
(tuning only) and phase 2 evaluation (every reported number). The phases share
no generator, results do not depend on the number of worker processes, and
adding a cell or a method never changes another's draws.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import zlib
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sp_signal
from scipy import stats

from ...calibration import wilson_interval
from ..metrics import _hac_slope_test

SCHEMA_VERSION = "drr-null-calibration-study-v1"

PHASES = {"development": 0, "calibration": 1, "evaluation": 2}

#: Thresholds at which rejection counts are stored. With 199 draws every
#: Monte Carlo p-value is a multiple of 0.005, so the grid resolves them all
#: up to 0.2 and calibration curves can be read off without the raw p-values.
THRESHOLDS: Tuple[float, ...] = tuple(round(0.005 * k, 3) for k in range(1, 41)) + (
    0.25,
    0.5,
    0.75,
    1.0,
)

#: Method roles. Only candidates can be recommended.
CANDIDATES = (
    "rotation_drr",
    "rotation_exhaustive",
    "rotation_full_group",
    "rotation_subgroup",
    "tts",
    "stationary_bootstrap",
    "block_t",
    "hac_newey_west",
)
REFERENCES = ("iid_pearson", "shuffle")
DIAGNOSTICS = ("tts_naive",)
REMEDIES = ("rotation_differenced",)
ALL_METHODS = CANDIDATES + REFERENCES + DIAGNOSTICS + REMEDIES

#: What each method needs to be valid, recorded next to its results.
METHOD_ASSUMPTIONS: Dict[str, str] = {
    "rotation_drr": "circularly stationary signal; offsets drawn with replacement",
    "rotation_exhaustive": "circularly stationary signal; every offset in [m, n - m] once",
    "rotation_full_group": "circularly stationary signal; every nonzero offset (no band)",
    "rotation_subgroup": "circularly stationary signal; offsets that are multiples of the band",
    "tts": "strictly stationary signal (proven valid, conservative by up to 2x)",
    "tts_naive": "exchangeable shifted windows (not implied by stationarity)",
    "stationary_bootstrap": "weakly dependent signal; block length long against its memory",
    "block_t": "approximately independent, normal block ICs",
    "hac_newey_west": "weak dependence; kernel lag covers the memory",
    "iid_pearson": "serial independence",
    "shuffle": "serial independence of the signal",
    "rotation_differenced": "stationary first difference of the signal",
}


# --------------------------------------------------------------------------- simulation


def _ar1_filter(shocks: np.ndarray, phi: float, first: float) -> np.ndarray:
    """``y[0] = first``, ``y[t] = phi y[t-1] + shocks[t]``, vectorized."""
    out = np.empty_like(shocks)
    out[0] = first
    if len(shocks) > 1:
        out[1:], _ = sp_signal.lfilter([1.0], [1.0, -phi], shocks[1:], zi=[phi * first])
    return out


def simulate_signal(
    kind: str, n: int, phi: float, rng: np.random.Generator, zero_start: bool = False
) -> np.ndarray:
    """A unit-innovation signal of length ``n``.

    ``ar1`` starts in its stationary distribution unless ``zero_start`` (the
    correctness audit's generator, whose early values are not yet stationary).
    ``circular_ar1`` has the AR(1) spectrum and is exactly invariant under
    rotation: white noise filtered circularly in the frequency domain.
    ``random_walk`` is integrated.
    """
    if kind == "random_walk":
        return np.cumsum(rng.standard_normal(n))
    if not -1.0 < phi < 1.0:
        raise ValueError("phi must lie in (-1, 1) for a stationary signal")
    if kind == "ar1":
        shocks = rng.standard_normal(n)
        first = 0.0 if zero_start else shocks[0] / math.sqrt(1.0 - phi**2)
        return _ar1_filter(shocks, phi, first)
    if kind == "circular_ar1":
        if zero_start:
            raise ValueError("a circular process has no start")
        omega = 2.0 * np.pi * np.fft.rfftfreq(n)
        transfer = 1.0 / (1.0 - phi * np.exp(-1j * omega))
        return np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * transfer, n)
    raise ValueError(f"unknown signal kind {kind!r}")


def signal_scale(kind: str, phi: float) -> float:
    """Stationary standard deviation of a unit-innovation signal."""
    if kind == "random_walk":
        raise ValueError("an integrated signal has no stationary scale")
    return 1.0 / math.sqrt(1.0 - phi**2)


def simulate_log_volatility(
    kind: str, n: int, rng: np.random.Generator, params: Mapping[str, Any]
) -> np.ndarray:
    """The regime part ``a_t`` of daily log volatility (zero mean where stationary)."""
    if kind == "constant":
        return np.zeros(n)
    if kind == "stochastic":
        phi, sd = float(params.get("phi", 0.98)), float(params.get("sd", 0.3))
        shocks = rng.standard_normal(n) * sd * math.sqrt(1.0 - phi**2)
        first = 0.0 if params.get("zero_start") else sd * rng.standard_normal()
        path = _ar1_filter(shocks, phi, first)
        if params.get("normalize_by_sample_sd"):
            path = sd * path / np.std(path)
        return path
    if kind == "integrated":
        step = float(params.get("step_sd", 0.3 * math.sqrt(1.0 - 0.98**2)))
        return np.cumsum(rng.standard_normal(n) * step)
    if kind == "switching":
        stay_low = float(params.get("stay_low", 0.99))
        stay_high = float(params.get("stay_high", 0.97))
        jump = math.log(float(params.get("high_ratio", 3.0)))
        p_high = (1.0 - stay_low) / (2.0 - stay_low - stay_high)
        uniforms = rng.random(n)
        state = np.empty(n, dtype=np.int8)
        state[0] = uniforms[0] < p_high
        for t in range(1, n):
            stay = stay_high if state[t - 1] else stay_low
            state[t] = state[t - 1] if uniforms[t] < stay else 1 - state[t - 1]
        return jump * (state - p_high)
    raise ValueError(f"unknown volatility regime {kind!r}")


def simulate_returns(
    regime: str,
    n: int,
    rng: np.random.Generator,
    params: Mapping[str, Any],
    drive: Optional[np.ndarray] = None,
    beta: float = 0.0,
    base_vol: float = 0.01,
) -> np.ndarray:
    """Daily returns whose log volatility is ``a_t + beta * drive[t - 1]``.

    ``drive`` is the standardized daily signal; under the null ``beta = 0`` and
    the returns are independent of the signal. The GARCH(1,1) regime scales its
    conditional standard deviation by ``exp(beta * drive[t - 1])``.
    """
    effect = np.zeros(n)
    if beta != 0.0:
        if drive is None or len(drive) != n:
            raise ValueError("a nonzero beta needs a daily drive of the same length")
        effect[1:] = beta * drive[:-1]
    shocks = rng.standard_normal(n)
    if regime != "garch":
        return base_vol * np.exp(simulate_log_volatility(regime, n, rng, params) + effect) * shocks
    a, b = float(params.get("alpha", 0.08)), float(params.get("beta", 0.90))
    burn = int(params.get("burn_in", 500))
    omega = base_vol**2 * (1.0 - a - b)
    warm = rng.standard_normal(burn)
    var = base_vol**2
    for z in warm:
        var = omega + (a * z * z + b) * var
    out = np.empty(n)
    scale = np.exp(effect)
    for t in range(n):
        out[t] = math.sqrt(var) * scale[t] * shocks[t]
        var = omega + a * out[t] * out[t] + b * var
    return out


def forward_volatility(returns: np.ndarray, horizon: int) -> np.ndarray:
    """Sample std (ddof 1) of rows ``t + 1 .. t + horizon`` at row ``t``; NaN where incomplete.

    The array twin of :func:`drr_framework.finance.labels.forward_window_std`.
    """
    r = np.asarray(returns, dtype=float)
    out = np.full(len(r), np.nan)
    if len(r) > horizon:
        windows = np.lib.stride_tricks.sliding_window_view(r[1:], horizon)
        out[: len(windows)] = windows.std(axis=1, ddof=1)
    return out


def overlap_lag(horizon: int, stride: int) -> int:
    """Signal steps over which consecutive forward windows overlap (at least 1).

    Equal to :func:`drr_framework.finance.labels.overlap_lag` on an evenly
    sampled grid. The Quant Lab rotates by at least ``overlap_lag + 1``.
    """
    return max(1, int(math.ceil(horizon / max(stride, 1))) - 1)


def draw_trial(cell: Mapping[str, Any], rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """One ``(signal, forward target)`` pair at the cell's ``n`` signal dates."""
    n, stride, horizon = int(cell["n"]), int(cell["stride"]), int(cell["horizon"])
    if horizon < 2:
        raise ValueError("a forward volatility needs a horizon of at least 2 rows")
    sig = cell["signal"]
    kind, phi = sig["kind"], float(sig.get("phi", 0.0))
    beta = float(cell.get("beta", 0.0))
    grid = (n - 1) * stride + horizon + 1
    if kind == "circular_ar1":
        if stride != 1 or beta != 0.0:
            raise ValueError("circular signals are a null diagnostic on the daily grid")
        daily = simulate_signal(kind, n, phi, rng)
        drive = None
    else:
        daily_phi = phi ** (1.0 / stride) if kind != "random_walk" and phi > 0 else phi
        daily = simulate_signal(kind, grid, daily_phi, rng, bool(sig.get("zero_start", False)))
        drive = None if beta == 0.0 else daily / signal_scale(kind, daily_phi)
    regime = cell["regime"]
    returns = simulate_returns(regime["kind"], grid, rng, regime.get("params", {}), drive, beta)
    target = forward_volatility(returns, horizon)[: (n - 1) * stride + 1 : stride]
    x = daily[:n] if kind == "circular_ar1" else daily[: (n - 1) * stride + 1 : stride]
    return x, target


# --------------------------------------------------------------------------- tests


def _zscore(values: np.ndarray, axis: int = -1) -> np.ndarray:
    centered = values - values.mean(axis=axis, keepdims=True)
    return centered / centered.std(axis=axis, keepdims=True)


def _ranks_z(values: np.ndarray, axis: int = -1) -> np.ndarray:
    return _zscore(stats.rankdata(values, axis=axis), axis=axis)


def circular_cross_correlation(zx: np.ndarray, zy: np.ndarray) -> np.ndarray:
    """``c[s] = mean(np.roll(zx, s) * zy)`` for every offset ``s``, by FFT."""
    n = len(zx)
    return np.fft.irfft(np.conj(np.fft.rfft(zx)) * np.fft.rfft(zy), n) / n


def rotation_exhaustive_pvalue(zx: np.ndarray, zy: np.ndarray, min_shift: int) -> float:
    """Two-sided rotation p-value over every offset in ``[min_shift, n - min_shift]``.

    ``(1 + #{|c_s| >= |c_0|}) / (K + 1)`` with ``K = n - 2 min_shift + 1``
    offsets; ties count against the observed alignment.
    """
    n = len(zx)
    if min_shift < 1 or n - 2 * min_shift < 0:
        raise ValueError("Series too short for the requested minimum rotation")
    c = np.abs(circular_cross_correlation(zx, zy))
    null = c[min_shift : n - min_shift + 1]
    return float((1 + np.count_nonzero(null >= c[0] - 1e-12)) / (len(null) + 1))


def rotation_subgroup_pvalue(zx: np.ndarray, zy: np.ndarray, spacing: int) -> float:
    """Rotation p-value over the subgroup of offsets that are multiples of ``spacing``.

    The series is truncated to ``n' = spacing * floor(n / spacing)`` so the
    offsets ``spacing, 2 spacing, ..., n' - spacing`` form a group with the
    identity. Randomization over a group is exact for a circularly stationary
    signal, and every offset stays at least ``spacing`` away from the observed
    alignment. The smallest attainable p-value is ``spacing / n'``.
    """
    groups = len(zx) // spacing
    if spacing < 1 or groups < 2:
        raise ValueError("Series too short for the requested rotation spacing")
    length = groups * spacing
    zx, zy = _zscore(zx[:length]), _zscore(zy[:length])
    c = np.abs(circular_cross_correlation(zx, zy))
    null = c[spacing::spacing]
    return float((1 + np.count_nonzero(null >= c[0] - 1e-12)) / groups)


def tts_pvalue(x: np.ndarray, y: np.ndarray, radius: int, conservative: bool = True) -> float:
    """Truncated time-shift p-value for the absolute rank IC (Yuan & Shou, 2024).

    The target is held on rows ``radius .. n - radius - 1``; the signal window
    of the same length slides over offsets ``-radius .. radius`` without
    wrapping, and each window is re-ranked so every alignment uses the same
    statistic. ``B`` counts alignments at least as extreme as the observed one,
    itself included. The valid p-value is ``min(1, B / (radius + 1))``;
    ``conservative=False`` divides by ``2 radius + 1`` instead.
    """
    n = len(x)
    length = n - 2 * radius
    if radius < 1 or length < 3:
        raise ValueError("radius leaves too short a central window")
    zy = _ranks_z(np.asarray(y[radius : n - radius], dtype=float))
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=float), length)
    profile = np.abs(_ranks_z(windows, axis=1) @ zy) / length
    count = int(np.count_nonzero(profile >= profile[radius] - 1e-12))
    return float(min(1.0, count / (radius + 1))) if conservative else count / (2 * radius + 1)


def politis_white_block_length(x: np.ndarray) -> float:
    """Expected block length for the stationary bootstrap of the mean.

    Politis & White (2004) with the Patton, Politis & White (2009) correction:
    a flat-top lag window whose bandwidth is twice the first lag after which
    ``K_N`` consecutive autocorrelations are insignificant, capped at
    ``min(3 sqrt(n), n / 3)``.
    """
    eps = np.asarray(x, dtype=float) - np.mean(x)
    n = len(eps)
    b_max = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
    kn = max(5, int(math.sqrt(math.log10(n))))
    m_max = min(int(math.ceil(math.sqrt(n))) + kn, n - 2)
    critical = 2.0 * math.sqrt(math.log10(n) / n)
    acv = np.array([eps[k:] @ eps[: n - k] / n for k in range(m_max + 1)])
    rho = np.abs(acv / acv[0])
    m_hat = None
    for m in range(0, m_max - kn + 1):
        if np.all(rho[m + 1 : m + kn + 1] < critical):
            m_hat = m
            break
    bandwidth = m_max if m_hat is None else min(2 * max(m_hat, 1), m_max)
    lags = np.arange(1, bandwidth + 1)
    ratio = lags / bandwidth
    window = np.where(ratio <= 0.5, 1.0, 2.0 * (1.0 - ratio))
    g = 2.0 * np.sum(window * lags * acv[1 : bandwidth + 1])
    long_run = acv[0] + 2.0 * np.sum(window * acv[1 : bandwidth + 1])
    if long_run <= 0 or g == 0:
        return 1.0
    length = (2.0 * g**2 / (2.0 * long_run**2)) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(length, 1.0), b_max))


def stationary_bootstrap_indices(
    n: int, mean_block: float, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """``draws`` Politis–Romano index paths: geometric blocks that wrap circularly."""
    starts = rng.integers(0, n, size=(draws, n))
    new = rng.random((draws, n)) < 1.0 / mean_block
    new[:, 0] = True
    position = np.arange(n)
    last = np.maximum.accumulate(np.where(new, position, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + (position - last)) % n


def stationary_bootstrap_pvalue(
    x_rank: np.ndarray,
    zy: np.ndarray,
    observed: float,
    mean_block: float,
    draws: int,
    rng: np.random.Generator,
) -> float:
    """Resample the signal alone; ``(1 + #{|IC*| >= |IC|}) / (draws + 1)``."""
    idx = stationary_bootstrap_indices(len(x_rank), mean_block, draws, rng)
    resampled = x_rank[idx]
    spread = np.ptp(resampled, axis=1) > 0
    null = np.zeros(draws)
    null[spread] = np.abs(_ranks_z(resampled[spread], axis=1) @ zy) / len(zy)
    return float((1 + np.count_nonzero(null >= abs(observed) - 1e-12)) / (draws + 1))


def block_t_pvalue(x: np.ndarray, y: np.ndarray, blocks: int) -> float:
    """Ibragimov–Müller t-test of the rank IC across ``blocks`` contiguous blocks."""
    ics = []
    for part in np.array_split(np.arange(len(x)), blocks):
        xb, yb = x[part], y[part]
        if np.ptp(xb) == 0 or np.ptp(yb) == 0:
            return float("nan")
        ics.append(float(np.mean(_ranks_z(xb) * _ranks_z(yb))))
    values = np.asarray(ics)
    spread = values.std(ddof=1)
    if spread == 0:
        return float("nan")
    t_stat = values.mean() / (spread / math.sqrt(blocks))
    return float(2.0 * stats.t.sf(abs(t_stat), blocks - 1))


def shuffle_pvalue(
    zx: np.ndarray, zy: np.ndarray, observed: float, draws: int, rng: np.random.Generator
) -> float:
    """The replaced i.i.d. date shuffle, with the +1 correction."""
    shuffled = rng.permuted(np.tile(zx, (draws, 1)), axis=1)
    null = np.abs(shuffled @ zy) / len(zy)
    return float((1 + np.count_nonzero(null >= abs(observed) - 1e-12)) / (draws + 1))


def study_rotation_drr(
    x: np.ndarray, y: np.ndarray, min_shift: int, n_rotations: int, rng: np.random.Generator
) -> Optional[float]:
    """The rotation p-value as the Quant Lab computed it when this study ran.

    A frozen copy of ``circular_shift_rank_ic_test`` before the H4 remedy:
    ``n_rotations`` offsets are always drawn with replacement, even when fewer
    are admissible. ``None`` when either input is constant. Kept so that the
    committed ``rotation_drr`` counts and replay prefixes stay reproducible.
    """
    x_rank = stats.rankdata(np.asarray(x, dtype=float))
    y_rank = stats.rankdata(np.asarray(y, dtype=float))
    n = len(x_rank)
    if len(y_rank) != n:
        raise ValueError("x and y must have the same length")
    if n - 2 * min_shift < 1 or min_shift < 1:
        raise ValueError("Series too short for the requested minimum rotation")
    if np.ptp(x_rank) == 0 or np.ptp(y_rank) == 0:
        return None
    zx = (x_rank - x_rank.mean()) / x_rank.std()
    zy = (y_rank - y_rank.mean()) / y_rank.std()
    ic = float(np.mean(zx * zy))
    shifts = rng.integers(min_shift, n - min_shift + 1, size=n_rotations)
    null = np.array([np.mean(np.roll(zx, int(shift)) * zy) for shift in shifts])
    return (1.0 + float(np.sum(np.abs(null) >= abs(ic)))) / (n_rotations + 1.0)


def _method_rng(seq: np.random.SeedSequence, label: str) -> np.random.Generator:
    key = zlib.crc32(label.encode("utf-8"))
    return np.random.default_rng(
        np.random.SeedSequence(seq.entropy, spawn_key=(*seq.spawn_key, key))
    )


def run_methods(
    x: np.ndarray,
    y: np.ndarray,
    min_shift: int,
    methods: Mapping[str, Mapping[str, Any]],
    seq: np.random.SeedSequence,
    draws: int,
) -> Dict[str, float]:
    """Every requested p-value for one pair; NaN where a method is undefined.

    ``methods`` maps a label to ``{"method": name, **params}`` so tuned variants
    of one method can run side by side. Each label draws from its own stream.
    """
    zx, zy = _ranks_z(x), _ranks_z(y)
    observed = float(np.mean(zx * zy))
    out: Dict[str, float] = {}
    for label, spec in methods.items():
        name = spec["method"]
        rng = _method_rng(seq, label)
        p = float("nan")
        if name == "rotation_drr":
            test = study_rotation_drr(x, y, min_shift, draws, rng)
            p = float("nan") if test is None else float(test)
        elif name == "rotation_exhaustive":
            p = rotation_exhaustive_pvalue(zx, zy, min_shift)
        elif name == "rotation_full_group":
            p = rotation_exhaustive_pvalue(zx, zy, 1)
        elif name == "rotation_subgroup":
            p = rotation_subgroup_pvalue(_ranks_z(x), _ranks_z(y), min_shift)
        elif name in ("tts", "tts_naive"):
            radius = int(math.floor(float(spec["radius_fraction"]) * len(x)))
            if radius >= 1 and len(x) - 2 * radius >= 3:
                p = tts_pvalue(x, y, radius, conservative=name == "tts")
        elif name == "stationary_bootstrap":
            x_rank = stats.rankdata(x)
            block = politis_white_block_length(zx) * float(spec["block_multiplier"])
            block = min(max(block, 1.0), len(x) / 2.0)
            p = stationary_bootstrap_pvalue(x_rank, zy, observed, block, draws, rng)
        elif name == "block_t":
            p = block_t_pvalue(x, y, int(spec["blocks"]))
        elif name == "hac_newey_west":
            import pandas as pd

            p = _hac_slope_test(pd.Series(x), pd.Series(y), min_shift - 1)[1]
        elif name == "iid_pearson":
            p = float(stats.pearsonr(x, y)[1])
        elif name == "shuffle":
            p = shuffle_pvalue(zx, zy, observed, draws, rng)
        elif name == "rotation_differenced":
            dx, dy = np.diff(x), y[1:]
            p = rotation_exhaustive_pvalue(_ranks_z(dx), _ranks_z(dy), min_shift)
        else:
            raise ValueError(f"unknown method {name!r}")
        out[label] = p
    return out


# --------------------------------------------------------------------------- runner


def trial_seed(root: int, phase: str, cell_id: str, trial: int) -> np.random.SeedSequence:
    """The generator seed of one trial; phases and cells never share one."""
    return np.random.SeedSequence(
        [int(root), PHASES[phase], zlib.crc32(cell_id.encode("utf-8")), int(trial)]
    )


def _empty_counts(labels: Sequence[str]) -> Dict[str, Any]:
    k = len(labels)
    return {
        "le": np.zeros((k, len(THRESHOLDS)), dtype=np.int64),
        "joint": np.zeros((k, k), dtype=np.int64),
        "undefined": np.zeros(k, dtype=np.int64),
        "trials": 0,
    }


def _run_chunk(job: Tuple[Mapping[str, Any], Mapping[str, Any], int, int, int, str, int]) -> Dict:
    cell, methods, start, stop, root, phase, alpha_index = job
    labels = list(methods)
    counts = _empty_counts(labels)
    thresholds = np.asarray(THRESHOLDS)
    min_shift = overlap_lag(int(cell["horizon"]), int(cell["stride"])) + 1
    for trial in range(start, stop):
        seq = trial_seed(root, phase, cell["id"], trial)
        data_rng = np.random.default_rng(seq)
        x, y = draw_trial(cell, data_rng)
        p = run_methods(x, y, min_shift, methods, seq, int(cell.get("draws", 199)))
        values = np.array([p[label] for label in labels])
        undefined = np.isnan(values)
        counts["undefined"] += undefined
        le = (values[:, None] <= thresholds[None, :] + 1e-12) & ~undefined[:, None]
        counts["le"] += le
        reject = le[:, alpha_index]
        counts["joint"] += np.outer(reject, reject)
        counts["trials"] += 1
    return counts


def run_cells(
    cells: Sequence[Mapping[str, Any]],
    methods_for: Callable[[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]],
    *,
    root: int,
    phase: str,
    alpha: float,
    workers: int = 1,
    chunk: int = 50,
) -> List[Dict[str, Any]]:
    """Rejection counts for every cell, identical for any number of workers."""
    if alpha not in THRESHOLDS:
        raise ValueError("alpha must be one of the stored thresholds")
    alpha_index = THRESHOLDS.index(alpha)
    jobs, owners = [], []
    for i, cell in enumerate(cells):
        methods = methods_for(cell)
        for start in range(0, int(cell["trials"]), chunk):
            stop = min(start + chunk, int(cell["trials"]))
            jobs.append((cell, methods, start, stop, root, phase, alpha_index))
            owners.append(i)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_run_chunk, jobs))
    else:
        parts = [_run_chunk(job) for job in jobs]
    merged: Dict[int, Dict[str, Any]] = {}
    for owner, part in zip(owners, parts):
        if owner not in merged:
            merged[owner] = part
        else:
            for key in ("le", "joint", "undefined"):
                merged[owner][key] = merged[owner][key] + part[key]
            merged[owner]["trials"] += part["trials"]
    rows = []
    for i, cell in enumerate(cells):
        labels = list(methods_for(cell))
        counts = merged[i]
        rows.append(
            {
                "cell": dict(cell),
                "min_shift": overlap_lag(int(cell["horizon"]), int(cell["stride"])) + 1,
                "methods": labels,
                "trials": int(counts["trials"]),
                "le_counts": {
                    label: [int(v) for v in counts["le"][j]] for j, label in enumerate(labels)
                },
                "joint_rejections": [[int(v) for v in row] for row in counts["joint"]],
                "undefined": {label: int(counts["undefined"][j]) for j, label in enumerate(labels)},
            }
        )
    return rows


def trial_pvalues(
    cell: Mapping[str, Any],
    methods: Mapping[str, Mapping[str, Any]],
    root: int,
    phase: str,
    trials: int,
) -> Dict[str, List[Optional[float]]]:
    """The p-values of the first ``trials`` trials of one cell (``None`` where undefined)."""
    min_shift = overlap_lag(int(cell["horizon"]), int(cell["stride"])) + 1
    out: Dict[str, List[Optional[float]]] = {label: [] for label in methods}
    for trial in range(trials):
        seq = trial_seed(root, phase, cell["id"], trial)
        x, y = draw_trial(cell, np.random.default_rng(seq))
        p = run_methods(x, y, min_shift, methods, seq, int(cell.get("draws", 199)))
        for label in methods:
            out[label].append(None if math.isnan(p[label]) else p[label])
    return out


#: Cells whose first trials are stored exactly, so a test can replay them.
REPLAY_PANELS = ("replica", "few_rotations", "integrated")
REPLAY_TRIALS = 8


# --------------------------------------------------------------------------- summaries


def rejection(row: Mapping[str, Any], label: str, threshold: float) -> Dict[str, Any]:
    """Rejections at ``p <= threshold`` with a Wilson 95% interval."""
    count = int(row["le_counts"][label][THRESHOLDS.index(threshold)])
    trials = int(row["trials"])
    low, high = wilson_interval(count, trials)
    return {"rate": count / trials, "count": count, "trials": trials, "ci95": [low, high]}


def bonferroni_wilson(count: int, trials: int, family: int, level: float = 0.05) -> List[float]:
    """Two-sided Wilson interval at simultaneous ``1 - level`` over ``family`` intervals."""
    z = float(stats.norm.isf(level / (2.0 * family)))
    low, high = wilson_interval(count, trials, z=z)
    return [low, high]


def paired_difference(row: Mapping[str, Any], a: str, b: str) -> Dict[str, Any]:
    """Rejection rate of ``a`` minus ``b`` on the same trials, Wald 95% interval.

    Both methods saw the same pairs, so the difference uses the discordant
    counts (McNemar), not two independent binomials.
    """
    labels = row["methods"]
    i, j = labels.index(a), labels.index(b)
    joint = row["joint_rejections"]
    n = int(row["trials"])
    only_a = joint[i][i] - joint[i][j]
    only_b = joint[j][j] - joint[i][j]
    diff = (only_a - only_b) / n
    var = ((only_a + only_b) / n - diff**2) / n
    half = 1.959963984540054 * math.sqrt(max(var, 0.0))
    return {
        "difference": diff,
        "only_first": int(only_a),
        "only_second": int(only_b),
        "trials": n,
        "ci95": [diff - half, diff + half],
    }


def pooled_paired_difference(parts: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Pool paired differences from several cells by summing their discordant counts."""
    parts = list(parts)
    only_a = sum(int(p["only_first"]) for p in parts)
    only_b = sum(int(p["only_second"]) for p in parts)
    n = sum(int(p["trials"]) for p in parts)
    diff = (only_a - only_b) / n
    var = ((only_a + only_b) / n - diff**2) / n
    half = 1.959963984540054 * math.sqrt(max(var, 0.0))
    return {
        "difference": diff,
        "only_first": only_a,
        "only_second": only_b,
        "trials": n,
        "ci95": [diff - half, diff + half],
    }


def config_sha256(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()


def environment() -> Dict[str, str]:
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def iter_labels(rows: Iterable[Mapping[str, Any]]) -> List[str]:
    seen: List[str] = []
    for row in rows:
        for label in row["methods"]:
            if label not in seen:
                seen.append(label)
    return seen


def newcombe_difference(c1: int, n1: int, c2: int, n2: int) -> List[float]:
    """Newcombe's hybrid score 95% interval for ``c1/n1 - c2/n2`` (independent samples)."""
    p1, p2 = c1 / n1, c2 / n2
    l1, u1 = wilson_interval(c1, n1)
    l2, u2 = wilson_interval(c2, n2)
    d = p1 - p2
    return [
        d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
        d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2),
    ]


# --------------------------------------------------------------------------- the design

REGIMES: Dict[str, Dict[str, Any]] = {
    "stochastic": {"kind": "stochastic", "params": {"phi": 0.98, "sd": 0.3}},
    "constant": {"kind": "constant", "params": {}},
    "switching": {
        "kind": "switching",
        "params": {"stay_low": 0.99, "stay_high": 0.97, "high_ratio": 3.0},
    },
    "garch": {"kind": "garch", "params": {"alpha": 0.08, "beta": 0.90, "burn_in": 500}},
    "integrated": {"kind": "integrated", "params": {"step_sd": 0.0597}},
    # The correctness audit's generators: zero-start AR(1) log volatility.
    "audit_d5": {
        "kind": "stochastic",
        "params": {"phi": 0.98, "sd": 0.3, "zero_start": True, "normalize_by_sample_sd": True},
    },
    "audit_d6": {"kind": "stochastic", "params": {"phi": 0.995, "sd": 1.00125, "zero_start": True}},
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 20261203,
    "alpha": 0.05,
    "draws": 199,
    "regimes": REGIMES,
    "base": {"phi": 0.97, "n": 500, "horizon": 20, "stride": 1, "regime": "stochastic"},
    "fixed_methods": [
        "rotation_drr",
        "rotation_exhaustive",
        "rotation_full_group",
        "rotation_subgroup",
        "hac_newey_west",
        "iid_pearson",
        "shuffle",
    ],
    "tuned_methods": {
        "tts": {"radius_fraction": [0.125, 0.25, 0.375]},
        "stationary_bootstrap": {"block_multiplier": [1.0, 2.0, 4.0, 8.0]},
        "block_t": {"blocks": [4, 6, 8, 12]},
    },
    #: Run with the tuned parameter of the method they follow.
    "followers": {"tts_naive": "tts"},
    "calibration": {
        "null_trials": 1000,
        "power_trials": 400,
        "power_beta": 0.4,
        "size_tolerance": 0.02,
        "configs": [
            {"phi": 0.5, "n": 125},
            {"phi": 0.5, "n": 500},
            {"phi": 0.97, "n": 125},
            {"phi": 0.97, "n": 500},
            {"phi": 0.99, "n": 125},
            {"phi": 0.99, "n": 500},
            {"phi": 0.97, "n": 500, "horizon": 60},
            {"phi": 0.97, "n": 240, "horizon": 60, "stride": 5},
        ],
    },
    "evaluation": {
        "null_trials": 2000,
        "replica_trials": 10000,
        "power_trials": 400,
        "betas": [0.1, 0.2, 0.4, 0.8],
        "persistence_by_size": {"phi": [0.0, 0.5, 0.9, 0.97, 0.99], "n": [125, 250, 500, 1000]},
        "horizon": [{"horizon": 5}, {"horizon": 60}],
        "weekly": [
            {"stride": 5, "horizon": 5, "n": 240},
            {"stride": 5, "horizon": 20, "n": 240},
            {"stride": 5, "horizon": 60, "n": 240},
        ],
        "regime": ["constant", "switching", "garch"],
        "few_rotations": {"phi": 0.5, "horizon": 60, "n": [130, 150, 200]},
        "replica": [
            {"id": "audit_d5", "phi": 0.97, "zero_start": True, "n": 380, "regime": "audit_d5"},
            {
                "id": "audit_d6",
                "phi": 0.97519,
                "zero_start": True,
                "n": 240,
                "stride": 5,
                "horizon": 60,
                "regime": "audit_d6",
            },
        ],
        "circular": {"phi": [0.5, 0.9, 0.97, 0.99], "n": [125, 500]},
        "integrated": [
            {"signal": "random_walk", "regime": "stochastic", "n": 250},
            {"signal": "random_walk", "regime": "stochastic", "n": 1000},
            {"signal": "random_walk", "regime": "integrated", "n": 250},
            {"signal": "random_walk", "regime": "integrated", "n": 1000},
            {"signal": "ar1", "regime": "integrated", "n": 250},
            {"signal": "ar1", "regime": "integrated", "n": 1000},
        ],
        "power": [
            {"phi": 0.0},
            {"phi": 0.5},
            {"phi": 0.9},
            {},
            {"phi": 0.99},
            {"n": 125},
            {"n": 250},
            {"n": 1000},
            {"horizon": 5},
            {"horizon": 60},
            {"stride": 5, "horizon": 20, "n": 240},
            {"stride": 5, "horizon": 60, "n": 240},
            {"regime": "constant"},
            {"regime": "switching"},
            {"regime": "garch"},
        ],
    },
    "hypotheses": [
        {
            "id": "H1",
            "statement": "The rotation test's excess false-alarm rate in the audit's D5 setting is "
            "systematic, not Monte Carlo noise.",
            "rule": "rotation_drr on the audit_d5 replica (10,000 trials): Wilson 95% lower bound > alpha.",
        },
        {
            "id": "H2",
            "statement": "Excluding offsets near zero (the band) makes the rotation test "
            "anticonservative even when rotation is exactly valid.",
            "rule": "Circular signals with phi >= 0.9 (six cells, pooled): the paired difference "
            "rotation_exhaustive - rotation_full_group has a 95% lower bound > 0.",
        },
        {
            "id": "H3",
            "statement": "The wrap-around seam of an ordinary stationary signal is a second source of "
            "over-rejection.",
            "rule": "rotation_full_group pooled over phi >= 0.9 and n in {125, 500}: linear minus circular "
            "rejection rate has a Newcombe 95% lower bound > 0.",
        },
        {
            "id": "H4",
            "statement": "Drawing offsets with replacement is anticonservative when few offsets are "
            "admissible.",
            "rule": "few_rotations cell with K = 11: rotation_drr Wilson lower bound > alpha and the paired "
            "difference rotation_drr - rotation_exhaustive has a 95% lower bound > 0.",
        },
        {
            "id": "H5",
            "statement": "An integrated signal breaks the rotation null; rotating its first difference "
            "restores the size.",
            "rule": "rotation_drr Wilson lower bound > alpha in all four random-walk cells, and no "
            "integrated cell's Bonferroni interval for rotation_differenced lies above alpha.",
        },
        {
            "id": "H6",
            "statement": "HAC and i.i.d. Pearson p-values over-reject with overlapping targets and a "
            "persistent signal.",
            "rule": "audit_d6 replica: Wilson lower bound > alpha for both hac_newey_west and iid_pearson.",
        },
        {
            "id": "H7",
            "statement": "The truncated time shift holds its size on every stationary signal.",
            "rule": "tts: no stationary null cell has a Bonferroni-adjusted Wilson interval above alpha.",
        },
        {
            "id": "H8",
            "statement": "The truncated time shift has little power when forward windows overlap.",
            "rule": "tts rejects in fewer than 25% of trials at beta = 0.4 in every power configuration "
            "whose overlap lag is at least 3.",
        },
    ],
    "recommendation_rule": [
        "R1 A candidate holds its size if no stationary null cell (every linear stationary signal "
        "panel) has a Bonferroni-adjusted Wilson 95% interval, family = number of those cells, lying "
        "entirely above alpha.",
        "R2 Among candidates that hold their size, recommend the one with the highest mean rejection "
        "rate over all power cells (equal weight per cell).",
        "R3 Candidates within 0.02 of the best mean power are tied; the tie goes to the smaller "
        "worst-case false-alarm rate.",
        "R4 If no candidate holds its size, recommend the one whose largest Bonferroni lower bound is "
        "smallest, and say that none holds its size.",
        "R5 Integrated and circular panels are reported, never used to select.",
    ],
}


def _make_cell(
    cfg: Mapping[str, Any],
    panel: str,
    trials: int,
    beta: float = 0.0,
    signal: str = "ar1",
    **overrides: Any,
) -> Dict[str, Any]:
    spec = dict(cfg["base"])
    spec.update(overrides)
    regime = spec["regime"]
    sig: Dict[str, Any] = {"kind": signal}
    if signal != "random_walk":
        sig["phi"] = float(spec["phi"])
    if spec.get("zero_start"):
        sig["zero_start"] = True
    name = spec.get("id") or (
        f"{signal}"
        + (f"(phi={sig['phi']})" if "phi" in sig else "")
        + f" n={spec['n']} h={spec['horizon']} stride={spec['stride']} {regime}"
    )
    return {
        "id": f"{panel}/{name}/beta={beta}",
        "panel": panel,
        "n": int(spec["n"]),
        "stride": int(spec["stride"]),
        "horizon": int(spec["horizon"]),
        "signal": sig,
        "regime_name": regime,
        "regime": cfg["regimes"][regime],
        "beta": float(beta),
        "trials": int(trials),
    }


def config_key(cell: Mapping[str, Any]) -> str:
    """Everything that defines a cell except its panel, effect size and trial count."""
    return json.dumps(
        {
            "n": cell["n"],
            "stride": cell["stride"],
            "horizon": cell["horizon"],
            "signal": cell["signal"],
            "regime": cell["regime_name"],
        },
        sort_keys=True,
    )


#: Panels whose cells decide the recommendation (linear stationary signals, null).
STATIONARY_PANELS = (
    "persistence_by_size",
    "horizon",
    "weekly",
    "regime",
    "few_rotations",
    "replica",
)


def calibration_cells(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    spec = cfg["calibration"]
    cells = []
    for overrides in spec["configs"]:
        cells.append(_make_cell(cfg, "calibration_null", spec["null_trials"], **overrides))
    for overrides in spec["configs"]:
        cells.append(
            _make_cell(
                cfg, "calibration_power", spec["power_trials"], spec["power_beta"], **overrides
            )
        )
    return cells


def evaluation_cells(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    spec = cfg["evaluation"]
    null_trials = int(spec["null_trials"])
    cells: List[Dict[str, Any]] = []
    grid = spec["persistence_by_size"]
    for phi in grid["phi"]:
        for n in grid["n"]:
            cells.append(_make_cell(cfg, "persistence_by_size", null_trials, phi=phi, n=n))
    for overrides in spec["horizon"]:
        cells.append(_make_cell(cfg, "horizon", null_trials, **overrides))
    for overrides in spec["weekly"]:
        cells.append(_make_cell(cfg, "weekly", null_trials, **overrides))
    for regime in spec["regime"]:
        cells.append(_make_cell(cfg, "regime", null_trials, regime=regime))
    few = spec["few_rotations"]
    for n in few["n"]:
        cells.append(
            _make_cell(
                cfg, "few_rotations", null_trials, phi=few["phi"], horizon=few["horizon"], n=n
            )
        )
    for overrides in spec["replica"]:
        cells.append(_make_cell(cfg, "replica", int(spec["replica_trials"]), **overrides))
    circ = spec["circular"]
    for phi in circ["phi"]:
        for n in circ["n"]:
            cells.append(
                _make_cell(cfg, "circular", null_trials, signal="circular_ar1", phi=phi, n=n)
            )
    for overrides in spec["integrated"]:
        overrides = dict(overrides)
        cells.append(
            _make_cell(cfg, "integrated", null_trials, signal=overrides.pop("signal"), **overrides)
        )
    for overrides in spec["power"]:
        for beta in spec["betas"]:
            cells.append(_make_cell(cfg, "power", int(spec["power_trials"]), beta, **overrides))
    ids = [cell["id"] for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate cell ids in the design")
    return cells


def _label(method: str, param: str, value: Any) -> str:
    return f"{method}@{param}={value}"


def calibration_methods(cfg: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    methods: Dict[str, Dict[str, Any]] = {}
    for method, grid in cfg["tuned_methods"].items():
        ((param, values),) = grid.items()
        for value in values:
            methods[_label(method, param, value)] = {"method": method, param: value}
    return methods


def evaluation_methods(
    cfg: Mapping[str, Any], tuning: Mapping[str, Any], cell: Mapping[str, Any]
) -> Dict[str, Dict[str, Any]]:
    methods: Dict[str, Dict[str, Any]] = {m: {"method": m} for m in cfg["fixed_methods"]}
    for method, choice in tuning.items():
        methods[method] = {"method": method, choice["param"]: choice["value"]}
    for follower, leader in cfg["followers"].items():
        choice = tuning[leader]
        methods[follower] = {"method": follower, choice["param"]: choice["value"]}
    if cell["panel"] == "integrated":
        methods["rotation_differenced"] = {"method": "rotation_differenced"}
    return methods


# --------------------------------------------------------------------------- tuning


def tune(rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply the preregistered tuning rule to calibration rows.

    For each value: the largest null rejection rate and the mean power at
    ``alpha``. Admissible values have largest null rate ``<= alpha + tolerance``;
    the admissible value with the highest mean power wins (ties: smaller size).
    With none admissible, the value with the smallest largest null rate wins.
    """
    alpha = float(cfg["alpha"])
    tolerance = float(cfg["calibration"]["size_tolerance"])
    nulls = [r for r in rows if r["cell"]["panel"] == "calibration_null"]
    powers = [r for r in rows if r["cell"]["panel"] == "calibration_power"]
    out: Dict[str, Any] = {}
    for method, grid in cfg["tuned_methods"].items():
        ((param, values),) = grid.items()
        table = []
        for value in values:
            label = _label(method, param, value)
            sizes = [rejection(r, label, alpha)["rate"] for r in nulls]
            power = [rejection(r, label, alpha)["rate"] for r in powers]
            table.append(
                {
                    "value": value,
                    "max_null_rate": max(sizes),
                    "mean_power": float(np.mean(power)),
                    "null_rates": sizes,
                    "power_rates": power,
                }
            )
        admissible = [t for t in table if t["max_null_rate"] <= alpha + tolerance + 1e-12]
        if admissible:
            best = max(admissible, key=lambda t: (t["mean_power"], -t["max_null_rate"]))
            rule = "highest mean power among admissible values"
        else:
            best = min(table, key=lambda t: (t["max_null_rate"], -t["mean_power"]))
            rule = "no admissible value; smallest largest null rate"
        out[method] = {"param": param, "value": best["value"], "rule": rule, "table": table}
    return out


# --------------------------------------------------------------------------- phases


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def run_calibration(config: Optional[Mapping[str, Any]] = None, workers: int = 1) -> Dict[str, Any]:
    """Phase 1: tune the methods that have a parameter, on calibration seeds only."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG if config is None else config))
    methods = calibration_methods(cfg)
    rows = run_cells(
        calibration_cells(cfg),
        lambda cell: methods,
        root=int(cfg["seed"]),
        phase="calibration",
        alpha=float(cfg["alpha"]),
        workers=workers,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "calibration",
        "config": cfg,
        "config_sha256": config_sha256(cfg),
        "environment": environment(),
        "thresholds": list(THRESHOLDS),
        "tuning": tune(rows, cfg),
        "rows": rows,
    }


def run_evaluation(calibration: Mapping[str, Any], workers: int = 1) -> Dict[str, Any]:
    """Phase 2: every reported number, with parameters frozen by ``calibration``."""
    if calibration.get("phase") != "calibration":
        raise ValueError("run_evaluation needs a calibration artifact")
    cfg = json.loads(json.dumps(calibration["config"]))
    if config_sha256(cfg) != calibration["config_sha256"]:
        raise ValueError("calibration artifact does not match its own configuration")
    tuning = {
        method: {"param": choice["param"], "value": choice["value"]}
        for method, choice in calibration["tuning"].items()
    }
    rows = run_cells(
        evaluation_cells(cfg),
        lambda cell: evaluation_methods(cfg, tuning, cell),
        root=int(cfg["seed"]),
        phase="evaluation",
        alpha=float(cfg["alpha"]),
        workers=workers,
    )
    replay = {}
    for panel in REPLAY_PANELS:
        cell = next(c for c in evaluation_cells(cfg) if c["panel"] == panel)
        methods = evaluation_methods(cfg, tuning, cell)
        replay[cell["id"]] = trial_pvalues(
            cell, methods, int(cfg["seed"]), "evaluation", REPLAY_TRIALS
        )
    artifact: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "phase": "evaluation",
        "replay_prefix": replay,
        "config": cfg,
        "config_sha256": config_sha256(cfg),
        "calibration_sha256": _digest(calibration),
        "environment": environment(),
        "thresholds": list(THRESHOLDS),
        "method_assumptions": METHOD_ASSUMPTIONS,
        "tuning": tuning,
        "rows": rows,
    }
    artifact["summary"] = summarize(artifact)
    artifact["hypotheses"] = evaluate_hypotheses(artifact)
    artifact["recommendation"] = recommend(artifact)
    artifact["checks"] = integrity_checks(artifact, calibration)
    return artifact


# --------------------------------------------------------------------------- analysis


def _rows(artifact: Mapping[str, Any], *panels: str) -> List[Mapping[str, Any]]:
    return [r for r in artifact["rows"] if r["cell"]["panel"] in panels]


def _cell(artifact: Mapping[str, Any], cell_id: str) -> Mapping[str, Any]:
    for row in artifact["rows"]:
        if row["cell"]["id"] == cell_id:
            return row
    raise KeyError(cell_id)


def size_adjusted_threshold(null_row: Mapping[str, Any], label: str, alpha: float) -> float:
    """Largest stored threshold at which ``label`` rejects at most ``alpha`` of the nulls."""
    trials = int(null_row["trials"])
    best = 0.0
    for threshold, count in zip(THRESHOLDS, null_row["le_counts"][label]):
        if count / trials <= alpha + 1e-12:
            best = threshold
    return best


def summarize(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    """Per candidate: worst-case size, Bonferroni bounds, mean raw and size-adjusted power."""
    cfg = artifact["config"]
    alpha = float(cfg["alpha"])
    stationary = _rows(artifact, *STATIONARY_PANELS)
    family = len(stationary)
    power_rows = _rows(artifact, "power")
    nulls_by_key: Dict[str, Mapping[str, Any]] = {}
    for row in stationary:
        if row["cell"]["panel"] != "replica":
            nulls_by_key.setdefault(config_key(row["cell"]), row)
    out: Dict[str, Any] = {"family_size": family, "methods": {}}
    for label in iter_labels(stationary):
        rates, lowers, failing = [], [], []
        for row in stationary:
            count = int(row["le_counts"][label][THRESHOLDS.index(alpha)])
            low, high = bonferroni_wilson(count, int(row["trials"]), family)
            rates.append(count / int(row["trials"]))
            lowers.append(low)
            if low > alpha:
                failing.append(row["cell"]["id"])
        raw, adjusted = [], []
        for row in power_rows:
            raw.append(rejection(row, label, alpha)["rate"])
            null = nulls_by_key[config_key(row["cell"])]
            threshold = size_adjusted_threshold(null, label, alpha)
            if threshold == 0.0:
                adjusted.append(0.0)
            else:
                adjusted.append(rejection(row, label, threshold)["rate"])
        out["methods"][label] = {
            "max_null_rate": max(rates),
            "mean_null_rate": float(np.mean(rates)),
            "max_bonferroni_lower": max(lowers),
            "cells_above_alpha": failing,
            "holds_size": not failing,
            "mean_power": float(np.mean(raw)),
            "mean_size_adjusted_power": float(np.mean(adjusted)),
        }
    return out


def _wilson_above(row: Mapping[str, Any], label: str, alpha: float) -> bool:
    return rejection(row, label, alpha)["ci95"][0] > alpha


def evaluate_hypotheses(artifact: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Recompute every preregistered outcome from the stored counts."""
    cfg = artifact["config"]
    alpha = float(cfg["alpha"])
    rules = {h["id"]: h for h in cfg["hypotheses"]}
    results: List[Dict[str, Any]] = []

    def record(hid: str, supported: bool, evidence: Any) -> None:
        h = rules[hid]
        results.append(
            {
                "id": hid,
                "statement": h["statement"],
                "rule": h["rule"],
                "outcome": "supported" if supported else "not supported",
                "evidence": evidence,
            }
        )

    replica = {r["cell"]["id"].split("/")[1]: r for r in _rows(artifact, "replica")}
    d5 = replica["audit_d5"]
    record("H1", _wilson_above(d5, "rotation_drr", alpha), rejection(d5, "rotation_drr", alpha))

    circular = [r for r in _rows(artifact, "circular") if r["cell"]["signal"]["phi"] >= 0.9]
    diffs = {
        r["cell"]["id"]: paired_difference(r, "rotation_exhaustive", "rotation_full_group")
        for r in circular
    }
    pooled = pooled_paired_difference(diffs.values())
    record("H2", pooled["ci95"][0] > 0, {"pooled": pooled, "cells": diffs})

    linear = {
        (r["cell"]["signal"]["phi"], r["cell"]["n"]): r
        for r in _rows(artifact, "persistence_by_size")
    }
    counts = [0, 0, 0, 0]
    for r in circular:
        match = linear[(r["cell"]["signal"]["phi"], r["cell"]["n"])]
        counts[0] += rejection(match, "rotation_full_group", alpha)["count"]
        counts[1] += int(match["trials"])
        counts[2] += rejection(r, "rotation_full_group", alpha)["count"]
        counts[3] += int(r["trials"])
    interval = newcombe_difference(*counts)
    record(
        "H3",
        interval[0] > 0,
        {
            "linear_rate": counts[0] / counts[1],
            "circular_rate": counts[2] / counts[3],
            "difference_ci95": interval,
        },
    )

    few = [
        r for r in _rows(artifact, "few_rotations") if r["cell"]["n"] - 2 * r["min_shift"] + 1 == 11
    ]
    row = few[0]
    diff = paired_difference(row, "rotation_drr", "rotation_exhaustive")
    record(
        "H4",
        _wilson_above(row, "rotation_drr", alpha) and diff["ci95"][0] > 0,
        {
            "rotation_drr": rejection(row, "rotation_drr", alpha),
            "rotation_exhaustive": rejection(row, "rotation_exhaustive", alpha),
            "paired_difference": diff,
        },
    )

    integrated = _rows(artifact, "integrated")
    walks = [r for r in integrated if r["cell"]["signal"]["kind"] == "random_walk"]
    differenced = {}
    for r in integrated:
        count = rejection(r, "rotation_differenced", alpha)["count"]
        differenced[r["cell"]["id"]] = {
            "rate": count / int(r["trials"]),
            "bonferroni_ci95": bonferroni_wilson(count, int(r["trials"]), len(integrated)),
        }
    record(
        "H5",
        all(_wilson_above(r, "rotation_drr", alpha) for r in walks)
        and all(v["bonferroni_ci95"][0] <= alpha for v in differenced.values()),
        {
            "rotation_drr": {r["cell"]["id"]: rejection(r, "rotation_drr", alpha) for r in walks},
            "rotation_differenced": differenced,
        },
    )

    d6 = replica["audit_d6"]
    record(
        "H6",
        _wilson_above(d6, "hac_newey_west", alpha) and _wilson_above(d6, "iid_pearson", alpha),
        {m: rejection(d6, m, alpha) for m in ("hac_newey_west", "iid_pearson", "rotation_drr")},
    )

    tts = artifact["summary"]["methods"]["tts"]
    record("H7", tts["holds_size"], {k: tts[k] for k in ("max_null_rate", "max_bonferroni_lower")})

    strong = [
        r
        for r in _rows(artifact, "power")
        if r["cell"]["beta"] == 0.4 and overlap_lag(r["cell"]["horizon"], r["cell"]["stride"]) >= 3
    ]
    tts_power = {r["cell"]["id"]: rejection(r, "tts", alpha)["rate"] for r in strong}
    record("H8", all(v < 0.25 for v in tts_power.values()), tts_power)
    return results


def recommend(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply rules R1–R5 to the evaluation summary."""
    methods = artifact["summary"]["methods"]
    candidates = [m for m in CANDIDATES if m in methods]
    valid = [m for m in candidates if methods[m]["holds_size"]]
    if valid:
        best_power = max(methods[m]["mean_power"] for m in valid)
        tied = [m for m in valid if methods[m]["mean_power"] >= best_power - 0.02 - 1e-12]
        choice = min(tied, key=lambda m: (methods[m]["max_null_rate"], candidates.index(m)))
        rule = "R2" if len(tied) == 1 else "R3"
    else:
        choice = min(candidates, key=lambda m: methods[m]["max_bonferroni_lower"])
        rule = "R4"
    return {
        "method": choice,
        "rule": rule,
        "holds_size": [m for m in candidates if methods[m]["holds_size"]],
        "fails_size": [m for m in candidates if not methods[m]["holds_size"]],
        "ranking_by_mean_power": sorted(
            candidates, key=lambda m: methods[m]["mean_power"], reverse=True
        ),
    }


def integrity_checks(
    artifact: Mapping[str, Any], calibration: Optional[Mapping[str, Any]] = None
) -> Dict[str, bool]:
    cfg = artifact["config"]
    alpha_index = THRESHOLDS.index(float(cfg["alpha"]))
    expected = {cell["id"]: cell["trials"] for cell in evaluation_cells(cfg)}
    rows = artifact["rows"]
    checks = {
        "every_cell_ran_its_trials": len(rows) == len(expected)
        and all(expected.get(r["cell"]["id"]) == r["trials"] for r in rows),
        "counts_increase_with_threshold": all(
            all(a <= b for a, b in zip(counts, counts[1:]))
            for r in rows
            for counts in r["le_counts"].values()
        ),
        "every_defined_p_value_is_at_most_one": all(
            r["le_counts"][m][-1] + r["undefined"][m] == r["trials"]
            for r in rows
            for m in r["methods"]
        ),
        "joint_diagonal_matches_rejections": all(
            r["joint_rejections"][i][i] == r["le_counts"][m][alpha_index]
            for r in rows
            for i, m in enumerate(r["methods"])
        ),
        "config_hash_matches": artifact["config_sha256"] == config_sha256(cfg),
        "phases_use_distinct_seeds": len(set(PHASES.values())) == len(PHASES),
    }
    if calibration is not None:
        checks["tuning_frozen_from_calibration"] = artifact["tuning"] == {
            m: {"param": c["param"], "value": c["value"]} for m, c in calibration["tuning"].items()
        }
        checks["calibration_hash_matches"] = artifact["calibration_sha256"] == _digest(calibration)
        checks["calibration_shares_the_config"] = (
            calibration["config_sha256"] == artifact["config_sha256"]
        )
    return checks


def dumps(value: Any, indent: int = 0) -> str:
    """JSON with scalar lists on one line, so a count table reads as a table."""
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [
            f"{pad}  {json.dumps(key)}: {dumps(value[key], indent + 1)}" for key in sorted(value)
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, (list, tuple)):
        if all(not isinstance(v, (dict, list, tuple)) for v in value):
            return json.dumps(list(value), allow_nan=False)
        items = [pad + "  " + dumps(v, indent + 1) for v in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value, allow_nan=False)


# --------------------------------------------------------------------------- report

PANEL_TITLES = {
    "persistence_by_size": "Persistence by sample size (h = 20, daily, stochastic volatility)",
    "horizon": "Forecast horizon (phi = 0.97, n = 500, daily)",
    "weekly": "Weekly sampling (n = 240)",
    "regime": "Volatility regime (phi = 0.97, n = 500, h = 20)",
    "few_rotations": "Few admissible offsets (phi = 0.5, h = 60, daily)",
    "replica": "Replicas of the audit's D5 and D6 settings",
    "circular": "Diagnostic: circularly stationary signals (rotation is exact)",
    "integrated": "Integrated processes (reported, never used to select)",
}


def describe_cell(cell: Mapping[str, Any]) -> str:
    sig = cell["signal"]
    if sig["kind"] == "random_walk":
        signal_text = "random-walk signal"
    else:
        signal_text = ("circular " if sig["kind"] == "circular_ar1" else "") + f"φ={sig['phi']}"
        if sig.get("zero_start"):
            signal_text += " (zero start)"
    return (
        f"{signal_text}, n={cell['n']}, h={cell['horizon']}, stride={cell['stride']}, "
        f"{cell['regime_name']}"
    )


def _pct(value: float) -> str:
    return f"{100 * value:.1f}"


def _method_order(labels: Sequence[str]) -> List[str]:
    return [m for m in ALL_METHODS if m in labels]


def render_report(artifact: Mapping[str, Any], calibration: Mapping[str, Any]) -> str:
    """The Markdown companion of an evaluation artifact."""
    cfg = artifact["config"]
    alpha = float(cfg["alpha"])
    summary = artifact["summary"]
    family = summary["family_size"]
    rec = artifact["recommendation"]
    d5 = next(r for r in _rows(artifact, "replica") if "audit_d5" in r["cell"]["id"])
    d5_rate = rejection(d5, "rotation_drr", alpha)
    lines = [
        "# Null calibration of the Quant Lab's dependence-aware tests",
        "",
        f"Generated by `scripts/run_null_calibration_study.py` from `{artifact['schema_version']}`.",
        f"Config SHA-256 `{artifact['config_sha256'][:16]}…`; tuning artifact SHA-256 "
        f"`{artifact['calibration_sha256'][:16]}…`; Python {artifact['environment']['python']}, "
        f"NumPy {artifact['environment']['numpy']}, SciPy {artifact['environment']['scipy']}.",
        "Synthetic data only. Rates are rejections at p ≤ α = "
        f"{alpha} with Wilson 95% intervals; † marks a cell whose Bonferroni-adjusted interval "
        f"(family of {family} stationary null cells) lies entirely above α.",
        "",
        "## Answer",
        "",
        f"- On the audit's D5 setting the rotation test as implemented rejected "
        f"**{_pct(d5_rate['rate'])}%** of {d5_rate['trials']:,} true nulls "
        f"(95% CI {_pct(d5_rate['ci95'][0])}–{_pct(d5_rate['ci95'][1])}%).",
        f"- Recommendation under the preregistered rule ({rec['rule']}): **`{rec['method']}`**.",
        f"- Candidates that hold their size: {', '.join(f'`{m}`' for m in rec['holds_size']) or 'none'}.",
        f"- Candidates that do not: {', '.join(f'`{m}`' for m in rec['fails_size']) or 'none'}.",
        "",
        "## Tuning on calibration seeds",
        "",
        "| Method | Parameter | Value | Largest null rate (%) | Mean power (%) | Chosen |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for method, choice in calibration["tuning"].items():
        for row in choice["table"]:
            lines.append(
                f"| `{method}` | {choice['param']} | {row['value']} | {_pct(row['max_null_rate'])} "
                f"| {_pct(row['mean_power'])} | {'yes' if row['value'] == choice['value'] else ''} |"
            )
    lines += [
        "",
        f"Rule: largest null rate ≤ α + {cfg['calibration']['size_tolerance']}, then highest mean "
        f"power at β = {cfg['calibration']['power_beta']} over "
        f"{len(cfg['calibration']['configs'])} configurations.",
        "",
        "## Preregistered hypotheses",
        "",
        "| ID | Statement | Rule | Outcome |",
        "| --- | --- | --- | --- |",
    ]
    for h in artifact["hypotheses"]:
        lines.append(f"| {h['id']} | {h['statement']} | {h['rule']} | **{h['outcome']}** |")
    lines += [
        "",
        "## Methods",
        "",
        "| Method | Role | Holds size | Worst null (%) | Mean null (%) | Cells † | "
        "Mean power (%) | Size-adjusted power (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    roles = {
        **{m: "candidate" for m in CANDIDATES},
        **{m: "reference" for m in REFERENCES},
        **{m: "diagnostic" for m in DIAGNOSTICS},
    }
    for label in _method_order(list(summary["methods"])):
        m = summary["methods"][label]
        lines.append(
            f"| `{label}` | {roles.get(label, '')} | {'yes' if m['holds_size'] else 'no'} | "
            f"{_pct(m['max_null_rate'])} | {_pct(m['mean_null_rate'])} | "
            f"{len(m['cells_above_alpha'])} | {_pct(m['mean_power'])} | "
            f"{_pct(m['mean_size_adjusted_power'])} |"
        )
    lines += [
        "",
        "Size-adjusted power uses, per method, the largest stored threshold at which it rejects "
        "at most α of the matching null cell; it is context, not a selection criterion.",
    ]
    for panel, title in PANEL_TITLES.items():
        rows = _rows(artifact, panel)
        labels = _method_order(iter_labels(rows))
        lines += ["", f"## False alarms: {title}", ""]
        lines.append("| Cell | K | " + " | ".join(f"`{m}`" for m in labels) + " |")
        lines.append("| --- | ---: | " + " | ".join("---:" for _ in labels) + " |")
        for row in rows:
            cells = []
            for label in labels:
                count = int(row["le_counts"][label][THRESHOLDS.index(alpha)])
                low, _ = bonferroni_wilson(count, int(row["trials"]), family)
                mark = "†" if low > alpha and panel in STATIONARY_PANELS else ""
                cells.append(f"{_pct(count / int(row['trials']))}{mark}")
            k = row["cell"]["n"] - 2 * row["min_shift"] + 1
            lines.append(f"| {describe_cell(row['cell'])} | {k} | " + " | ".join(cells) + " |")
    rows = _rows(artifact, "power")
    labels = _method_order(iter_labels(rows))
    lines += ["", "## Detection power", ""]
    lines.append("| Configuration | β | " + " | ".join(f"`{m}`" for m in labels) + " |")
    lines.append("| --- | ---: | " + " | ".join("---:" for _ in labels) + " |")
    for row in rows:
        rates = [_pct(rejection(row, label, alpha)["rate"]) for label in labels]
        lines.append(
            f"| {describe_cell(row['cell'])} | {row['cell']['beta']} | " + " | ".join(rates) + " |"
        )
    lines += ["", "## Integrity checks", ""]
    for name, holds in artifact["checks"].items():
        lines.append(f"- {'PASS' if holds else 'FAIL'} `{name}`")
    return "\n".join(lines) + "\n"
