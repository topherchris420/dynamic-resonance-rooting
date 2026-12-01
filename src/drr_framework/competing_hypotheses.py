"""Opt-in evidence comparison for two aligned, evenly sampled time series.

The directional, predictive, phase, and randomized evidence lanes have different
nulls and are deliberately not reduced to one causal score.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy import stats

from .phase_sync import holm_adjust, phase_locking_value, phase_shift_test


def _series(value: Any, name: str, minimum: int) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or result.size < minimum or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite 1-D series of length >= {minimum}")
    if np.max(np.abs(result)) > 1e150:
        raise ValueError(f"{name} is outside the numerical range; rescale before analysis")
    return result


def _symbols(values: np.ndarray, bins: int, fit_length: Optional[int] = None) -> np.ndarray:
    fit = values[:fit_length]
    if np.all(fit == fit[0]):
        return np.zeros(len(values), dtype=np.int64)
    # Never split ties. Low-cardinality inputs can use fewer than `bins` states.
    levels = np.unique(fit)
    if len(levels) <= bins:
        return np.searchsorted(levels[1:], values, side="right")
    cuts = np.unique(np.quantile(fit, np.arange(1, bins) / bins))
    cuts = cuts[(fit.min() < cuts) & (cuts < fit.max())]
    if not cuts.size:
        # Handles, for example, imbalanced binary signals with tied quantiles.
        cuts = np.array([fit.min() / 2 + fit.max() / 2])
    return np.searchsorted(cuts, values, side="right")


def _context(columns: Sequence[np.ndarray], bins: int) -> np.ndarray:
    encoded = np.zeros(len(columns[0]), dtype=np.int64)
    for col in columns:
        encoded = encoded * bins + col
    return encoded


def _counts(outcome: np.ndarray, context: np.ndarray, bins: int, states: int) -> np.ndarray:
    return np.bincount(context * bins + outcome, minlength=states * bins).reshape(-1, bins)


def _entropy(outcome: np.ndarray, context: np.ndarray, bins: int, states: int) -> float:
    counts = _counts(outcome, context, bins, states)
    row, col = np.nonzero(counts)
    hits = counts[row, col]
    return float(np.sum(hits * np.log2(counts.sum(axis=1)[row] / hits)) / outcome.size)


def _heldout(
    outcome: np.ndarray, predictors: Sequence[np.ndarray], bins: int, train: int, test: int
) -> np.ndarray:
    context = _context(predictors, bins)
    counts = _counts(outcome[:train], context[:train], bins, bins ** len(predictors))
    # Jeffreys smoothing avoids infinite loss on a previously unseen stratum.
    probabilities = (counts + 0.5) / (counts.sum(axis=1, keepdims=True) + bins * 0.5)
    return -np.log2(probabilities[context[test:], outcome[test:]])


def analyze_hypotheses(
    x: Any,
    y: Any,
    *,
    controls: Optional[Mapping[str, Any]] = None,
    control_lags: Sequence[int] = (1, 2),
    max_lag: int = 3,
    bins: int = 3,
    shift_radius: int = 199,
    alpha: float = 0.05,
    phases: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Compare time order, measured alternatives and optional prepared phases.

    Control variables are examined separately at prespecified offsets, never
    selected or combined automatically. Supply only defensible conditioning
    sets; adjusting for a collider can create an association. The chronological
    score comparison is descriptive, not a conditional randomization test.
    """
    x, y = _series(x, "x", 128), _series(y, "y", 128)
    if x.size != y.size:
        raise ValueError("x and y must have equal lengths")
    if type(max_lag) is not int or not 1 <= max_lag <= min(32, x.size // 8):
        raise ValueError("max_lag must be an integer in [1, min(32, n // 8)]")
    if type(bins) is not int or not 2 <= bins <= 6:
        raise ValueError("bins must be an integer in [2, 6]")
    if type(shift_radius) is not int or not 19 <= shift_radius <= 999 or not 0 < alpha < 1:
        raise ValueError("shift_radius must be an integer in [19, 999] and 0 < alpha < 1")
    controls = {} if controls is None else controls
    if len(controls) > 8:
        raise ValueError("at most eight named controls are supported")
    if controls and (
        not control_lags
        or any(type(lag) is not int or not 1 <= lag <= min(32, x.size // 8) for lag in control_lags)
        or len(set(control_lags)) != len(control_lags)
    ):
        raise ValueError("control_lags must contain distinct positive integer offsets")
    named = {}
    for name, value in controls.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("control names must be nonempty strings")
        z = _series(value, name, 128)
        if z.size != x.size:
            raise ValueError(f"{name} must have the same length as x and y")
        named[name] = z

    start = max([max_lag, *control_lags] if named else [max_lag])
    times = np.arange(start, x.size)
    split = 2 * len(times) // 3
    test = split + start  # no shared raw samples across the train/test boundary
    radius = min(shift_radius, (x.size - start) // 4)
    central = times[radius:-radius]
    shifts = range(-radius, radius + 1)
    # The TTS statistic is the same functional on each equal-length aligned
    # source slice. Avoid estimating source bins on the whole unshifted series.
    values = (x, y)
    quantized = [_symbols(v, bins) for v in values]
    prediction = [_symbols(v, bins, start + split) for v in (x, y)]
    control_symbols = {name: _symbols(v, bins) for name, v in named.items()}
    control_prediction = {name: _symbols(v, bins, start + split) for name, v in named.items()}
    raw = []
    for source, target, direction in ((0, 1, "x_to_y"), (1, 0, "y_to_x")):
        present, history = quantized[target][central], quantized[target][central - 1]
        baseline = _entropy(present, history, bins, bins)
        target_pred, past_pred = prediction[target][times], prediction[target][times - 1]
        base_loss = _heldout(target_pred, [past_pred], bins, split, test)
        testable = np.unique(target_pred[:split]).size > 1
        test_variation = np.unique(target_pred[test:]).size > 1
        profiles = np.empty((max_lag, len(shifts)))
        for offset in range(-radius - max_lag, radius):
            symbols = _symbols(values[source][central + offset], bins)
            value = baseline - _entropy(present, history * bins + symbols, bins, bins**2)
            for lag in range(max(1, -radius - offset), min(max_lag, radius - offset) + 1):
                profiles[lag - 1, radius + offset + lag] = value
        for lag in range(1, max_lag + 1):
            positions = times - lag
            src = _symbols(values[source][central - lag], bins)
            profile = profiles[lag - 1]
            source_pred = prediction[source][positions]
            source_loss = _heldout(target_pred, [past_pred, source_pred], bins, split, test)
            losses = {"target_history": base_loss, "source_history": source_loss}
            alternatives = []
            for name in named:
                for offset in control_lags:
                    covariate = control_symbols[name][central - offset]
                    conditioning = history * bins + covariate
                    conditioned = _entropy(present, conditioning, bins, bins**2) - _entropy(
                        present, conditioning * bins + src, bins, bins**3
                    )
                    cov_pred = control_prediction[name][times - offset]
                    adjusted = _heldout(target_pred, [past_pred, cov_pred], bins, split, test)
                    full = _heldout(
                        target_pred, [past_pred, cov_pred, source_pred], bins, split, test
                    )
                    label = f"{name} at t-{offset}"
                    losses[f"control: {label}"] = adjusted
                    losses[f"source + control: {label}"] = full
                    alternatives.append(
                        {
                            "control": name,
                            "control_lag": offset,
                            "conditional_te_bits": float(max(0.0, conditioned)),
                            "source_gain_given_control_bits": (
                                float(np.mean(adjusted - full)) if testable else None
                            ),
                            "control_gain_given_history_bits": (
                                float(np.mean(base_loss - adjusted)) if testable else None
                            ),
                            "conditioning_strata_observed": int(np.unique(conditioning).size),
                        }
                    )
            ranking: List[Dict[str, Any]] = []
            for model, loss in losses.items() if testable else ():
                delta = base_loss - loss
                ranking.append(
                    {
                        "model": model,
                        "loss_bits": float(np.mean(loss)),
                        "gain_vs_history_bits": float(np.mean(delta)),
                        "gain_by_test_block_bits": [
                            float(np.mean(block)) for block in np.array_split(delta, 4)
                        ],
                    }
                )
            raw.append(
                {
                    "direction": direction,
                    "lag": lag,
                    "transfer_entropy_bits": float(max(0.0, profile[radius])),
                    "surrogate_median_bits": float(max(0.0, np.median(np.delete(profile, radius)))),
                    "p_shift": min(
                        1.0, np.count_nonzero(profile >= profile[radius] - 1e-12) / (radius + 1)
                    ),
                    "source_gain_bits": (
                        float(np.mean(base_loss - source_loss)) if testable else None
                    ),
                    "prediction_status": (
                        "constant_training_outcome"
                        if not testable
                        else (
                            "constant_discretized_holdout_outcome"
                            if not test_variation
                            else "ranked"
                        )
                    ),
                    "controls": alternatives,
                    "predictive_models": sorted(ranking, key=lambda model: model["loss_bits"]),
                }
            )
    for row, adjusted_p in zip(raw, holm_adjust([row["p_shift"] for row in raw])):
        row["p_holm"] = float(adjusted_p)
        row["shift_rejected"] = bool(adjusted_p <= alpha)
    x_max, y_max = np.max(np.abs(x)), np.max(np.abs(y))
    x_normal = x / x_max if x_max else x
    y_normal = y / y_max if y_max else y
    result = {
        "settings": {
            "n": x.size,
            "max_lag": max_lag,
            "bins": bins,
            "shift_null": "marginal independence with strictly stationary shifted source",
            "shift_radius": radius,
            "shift_comparisons": 2 * radius,
            "shift_aligned_samples": len(central),
            "min_raw_p": 1 / (radius + 1),
            "holm_first_rejection_possible": 2 * max_lag / (radius + 1) <= alpha,
            "alpha": alpha,
            "holdout_samples": len(times) - test,
            "control_lags": list(control_lags) if named else [],
        },
        "association": {
            "pearson_r": (
                float(stats.pearsonr(x_normal, y_normal)[0])
                if np.ptp(x_normal) and np.ptp(y_normal)
                else None
            )
        },
        "directional": raw,
        "phase": None,
        "causal_status": "not_identified_from_observations",
    }
    if phases is not None:
        if len(phases) != 2:
            raise ValueError("phases must contain exactly two aligned radian arrays")
        px, py = (_series(v, "phase", 128) for v in phases)
        if len(px) != len(x) or len(py) != len(x):
            raise ValueError("prepared phases must align with the signal length")
        plv, preferred = phase_locking_value(px, py)
        usable = bool(np.ptp(np.unwrap(px)) > 0 and np.ptp(np.unwrap(py)) > 0)
        result["phase"] = {
            "plv_1_to_1": plv,
            "preferred_difference_rad": preferred,
            "shift_test": phase_shift_test(px, py, [(1, 1)]) if usable else None,
            "status": "descriptive" if usable else "constant_phase_input",
        }
    return result


def paired_perturbation(
    treated: Any,
    sham: Any,
    *,
    endpoint: int,
    randomized_within_pairs: bool = False,
    seed: int = 0,
    draws: int = 9999,
) -> Dict[str, Any]:
    """Estimate a treatment-assignment contrast on independent matched pairs.

    Arrays are trials by time, already baseline adjusted if the design calls
    for it. Only a documented independent 50/50 within-pair assignment permits
    the sign randomization test. Endpoint is one prespecified sample index.
    """
    a, b = np.asarray(treated, dtype=float), np.asarray(sham, dtype=float)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or not 4 <= a.shape[0]
        or type(endpoint) is not int
        or not 0 <= endpoint < a.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.max(np.abs(a)) > 1e150
        or np.max(np.abs(b)) > 1e150
    ):
        raise ValueError(
            "supply finite, safely scaled matched trials by time arrays and a valid endpoint"
        )
    if (
        type(randomized_within_pairs) is not bool
        or type(draws) is not int
        or not 99 <= draws <= 99999
    ):
        raise ValueError("declare assignment as a boolean and use 99 to 99999 draws")
    diff = a - b
    d = diff[:, endpoint]
    estimate = float(np.mean(d))
    half_width = float(stats.t.ppf(0.975, df=d.size - 1) * np.std(d, ddof=1) / np.sqrt(d.size))
    p_value = None
    method = None
    if randomized_within_pairs:
        # Compare sums for the sharp zero-effect null. Include ties.
        threshold = abs(d.sum()) - 1e-12 * np.abs(d).sum()
        if d.size <= 16:
            patterns = np.arange(2**d.size, dtype=np.uint32)[:, None]
            signs = 2.0 * ((patterns >> np.arange(d.size, dtype=np.uint32)) & 1) - 1
            p_value = float(np.mean(np.abs(signs @ d) >= threshold))
            method = "exact paired sign randomization"
        else:
            rng = np.random.default_rng(seed)
            hits = 0
            for i in range(0, draws, 256):
                random_signs = 2 * rng.integers(0, 2, size=(min(256, draws - i), d.size)) - 1
                hits += int(np.sum(np.abs(random_signs @ d) >= threshold))
            p_value = (1 + hits) / (1 + draws)
            method = "Monte Carlo paired sign randomization"
    return {
        "pairs": int(d.size),
        "endpoint": endpoint,
        "mean_effect": estimate,
        "approximate_paired_t_ci_95": [estimate - half_width, estimate + half_width],
        "mean_response": np.mean(diff, axis=0).tolist(),
        "p_sharp_null": p_value,
        "randomization_method": method,
        "scope": (
            "assignment effect under declared design"
            if randomized_within_pairs
            else "matched descriptive contrast"
        ),
    }
