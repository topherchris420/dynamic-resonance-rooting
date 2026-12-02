"""Synthetic, spectrum-matched challenge for the Competing Hypothesis Engine."""

import argparse
import json
from math import isfinite
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .calibration import binomial_rate
from .competing_hypotheses import analyze_hypotheses

FRACTIONS = (0.05, 0.25, 0.75)
PLANTED_LAG = 2
MAX_LAG = 3
BINS = 3
SHIFT_RADIUS = 199
ALPHA = 0.05


def make_phase_challenge(
    samples: int, seed: int, fractions: Sequence[float] = FRACTIONS
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...], Tuple[int, ...]]:
    """Return one source, an independent control, and phase-linked alternatives.

    The positive-frequency, non-Nyquist bins in each alternative form a nested
    random subset. Alternatives retain the independent control's magnitudes and
    replace only selected phases with delayed source phases. Labels are used for
    evaluation only. The temporal relationship is not a causal model.
    """
    if type(samples) is not int or samples < 512:
        raise ValueError("samples must be an integer >= 512 for the fixed Holm family")
    if not fractions or any(not isfinite(f) or not 0 < f <= 1 for f in fractions):
        raise ValueError("fractions must be nonempty and lie in (0, 1]")

    rng = np.random.default_rng(seed)
    x = rng.standard_normal(samples)
    control = rng.standard_normal(samples)
    x_fft, y_fft = np.fft.rfft(x), np.fft.rfft(control)
    # DC and (only for even samples) the Nyquist coefficient are real, so leave them.
    interior = np.arange(1, (samples + 1) // 2)
    order = rng.permutation(interior)
    planted = []
    counts = []
    for fraction in fractions:
        count = max(1, round(fraction * len(order)))
        selected = order[:count]
        phase = np.angle(x_fft[selected]) - 2 * np.pi * selected * PLANTED_LAG / samples
        alternative = y_fft.copy()
        alternative[selected] = np.abs(y_fft[selected]) * np.exp(1j * phase)
        planted.append(np.fft.irfft(alternative, n=samples))
        counts.append(count)
    return x, control, tuple(planted), tuple(counts)


def _decision(x: np.ndarray, y: np.ndarray) -> Tuple[bool, bool, bool, float]:
    report = analyze_hypotheses(
        x, y, max_lag=MAX_LAG, bins=BINS, shift_radius=SHIFT_RADIUS, alpha=ALPHA
    )
    rows = report["directional"]
    target = next(row for row in rows if row["direction"] == "x_to_y" and row["lag"] == PLANTED_LAG)
    gain = target["source_gain_bits"]
    # All benchmark series have nonconstant training targets with probability one.
    positive_gain = gain is not None and gain > 0
    return (
        any(row["shift_rejected"] for row in rows),
        target["shift_rejected"],
        bool(target["shift_rejected"] and positive_gain),
        float(gain) if gain is not None else 0.0,
    )


def run_benchmark(trials: int = 96, seed: int = 1608, samples: int = 512) -> Dict[str, Any]:
    """Evaluate only the existing estimator on a fixed synthetic design."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    decisions: Dict[float, List[Tuple[bool, bool, bool, float]]] = {
        fraction: [] for fraction in (0.0, *FRACTIONS)
    }
    bin_counts: Tuple[int, ...] = ()
    magnitude_error = 0.0
    for offset in range(trials):
        x, control, alternatives, bin_counts = make_phase_challenge(samples, seed + offset)
        control_amplitudes = np.abs(np.fft.rfft(control))
        decisions[0.0].append(_decision(x, control))
        for fraction, alternative in zip(FRACTIONS, alternatives):
            error = np.max(np.abs(np.abs(np.fft.rfft(alternative)) - control_amplitudes))
            magnitude_error = max(magnitude_error, float(error))
            decisions[fraction].append(_decision(x, alternative))

    rows = []
    for (fraction, observations), count in zip(decisions.items(), (0, *bin_counts)):
        any_rejection, exact_lag, both, heldout_gain = zip(*observations)
        row = {
            "fraction_requested": fraction,
            "phase_linked_bins": count,
            "any_holm_rejection": binomial_rate(sum(any_rejection), trials),
            "prespecified_direction_lag_rejection": binomial_rate(sum(exact_lag), trials),
            "prespecified_direction_lag_rejection_and_positive_heldout_gain": binomial_rate(
                sum(both), trials
            ),
            "median_heldout_gain_bits": float(np.median(heldout_gain)),
        }
        row["false_alarms" if fraction == 0 else "misses_at_combined_criterion"] = (
            sum(any_rejection) if fraction == 0 else trials - sum(both)
        )
        rows.append(row)
    return {
        "schema": 1,
        "synthetic_only": True,
        "seed_start": seed,
        "samples": samples,
        "trials_per_row": trials,
        "comparison": "two directions by three lags",
        "alpha": ALPHA,
        "planted_lag": PLANTED_LAG,
        "max_lag": MAX_LAG,
        "transfer_entropy_bins": BINS,
        "requested_shift_radius": SHIFT_RADIUS,
        "max_absolute_magnitude_mismatch": magnitude_error,
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1608)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(
        run_benchmark(args.trials, args.seed, args.samples), indent=2, allow_nan=False
    )
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
