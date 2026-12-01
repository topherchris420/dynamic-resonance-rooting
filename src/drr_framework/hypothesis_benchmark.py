"""Reproduce the Competing Hypothesis Engine's synthetic validation."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List

import numpy as np
import scipy
from scipy.signal import hilbert

from .calibration import binomial_rate
from .competing_hypotheses import analyze_hypotheses, paired_perturbation
from .hypothesis_fixtures import CASES, make_fixture, spring_impulse_trials


def fixture_evidence(fixture: Dict[str, Any], phase: bool = False) -> Dict[str, Any]:
    """Send observations only; truth fields are reserved for benchmark scoring."""
    x, y = fixture["x"], fixture["y"]
    phases = [np.unwrap(np.angle(hilbert(data))) for data in (x, y)] if phase else None
    return analyze_hypotheses(x, y, controls=fixture["controls"], phases=phases)


def run_benchmark(trials: int = 32, seed: int = 6200, n: int = 1024) -> Dict[str, Any]:
    """Read each metric against its named denominator; none are causal posteriors."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    rows = []
    design = [(case, n, 1.0) for case in CASES] + [
        ("independent", 512, 1.0),
        ("direct", 512, 0.35),
        ("nonlinear", 512, 0.35),
    ]
    for case, size, strength in design:
        any_rejection = supported = nominal_forward = absorbed = opposite = 0
        times = []
        pearson = []
        phase_lock = []
        for i in range(trials):
            data = make_fixture(case, n=size, seed=seed + i, strength=strength)
            mark = perf_counter()
            report = fixture_evidence(data, phase=case == "shared_frequency")
            times.append(perf_counter() - mark)
            pearson.append(abs(report["association"]["pearson_r"]))
            if report["phase"]:
                phase_lock.append(report["phase"]["plv_1_to_1"])
            direction = data["expected_direction"] or "x_to_y"
            lag = data["expected_lag"]
            primary = next(
                (
                    row
                    for row in report["directional"]
                    if row["direction"] == direction and row["lag"] == lag
                ),
                None,
            )
            any_rejection += any(row["shift_rejected"] for row in report["directional"])
            if data["expected_direction"] is not None:
                opposite += any(
                    row["direction"] != direction
                    and row["shift_rejected"]
                    and row["source_gain_bits"] > 0
                    for row in report["directional"]
                )
            if primary is not None:
                nominal_forward += primary["shift_rejected"]
                supported += primary["shift_rejected"] and primary["source_gain_bits"] > 0
                relevant_control = [
                    c for c in primary["controls"] if c["control_lag"] == data["control_lag"]
                ]
                if relevant_control:
                    c = relevant_control[0]
                    absorbed += (
                        primary["source_gain_bits"] > 0
                        and c["control_gain_given_history_bits"] > 0
                        and c["source_gain_given_control_bits"] <= 0
                    )
        rows.append(
            {
                "case": case,
                "samples": size,
                "strength": strength,
                "any_shift_rejection": binomial_rate(any_rejection, trials),
                "prespecified_direction_lag_rejection": (
                    binomial_rate(nominal_forward, trials) if lag is not None else None
                ),
                "prespecified_rejection_with_positive_holdout_gain": (
                    binomial_rate(supported, trials) if lag is not None else None
                ),
                "opposite_rejection_with_positive_holdout_gain": (
                    binomial_rate(opposite, trials) if data["expected_direction"] else None
                ),
                "descriptive_source_gain_absorbed_by_measured_control": (
                    binomial_rate(absorbed, trials) if data["control_lag"] is not None else None
                ),
                "median_abs_pearson_r": float(np.median(pearson)),
                "median_plv": float(np.median(phase_lock)) if phase_lock else None,
                "median_seconds": float(np.median(times)),
                "p95_seconds": float(np.quantile(times, 0.95)),
            }
        )
    spring = _spring_replicates(trials, seed)
    # A separate, fixed seed offset preserves the initial run, including the
    # conspicuous null result. The repeat uses at least eight times its size.
    spring_repeat = _spring_replicates(8 * trials, seed + 2800)
    return {
        "schema": 1,
        "synthetic_only": True,
        "trials_per_row": trials,
        "seed_start": seed,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "observational": rows,
        "spring_perturbation": spring,
        "spring_perturbation_repeat": {"seed_start": seed + 2800, "rows": spring_repeat},
    }


def _spring_replicates(trials: int, seed: int) -> List[Dict[str, Any]]:
    rows = []
    for k in (0.0, 0.6):
        hits = 0
        errors = []
        for i in range(trials):
            design = spring_impulse_trials(trials=12, seed=seed + i, coupling=k)
            result = paired_perturbation(
                design["treated"][:, None],
                design["control"][:, None],
                endpoint=0,
                randomized_within_pairs=True,
            )
            hits += result["p_sharp_null"] <= 0.05
            errors.append(abs(result["mean_effect"] - design["noiseless_mean_difference"]))
        rows.append(
            {
                "coupling": k,
                "time": design["sample_time"],
                "pairs": 12,
                "sharp_null_rejection": binomial_rate(hits, trials),
                "mean_absolute_effect_error": float(np.mean(errors)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seed", type=int, default=6200)
    parser.add_argument("--samples", type=int, default=1024)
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
