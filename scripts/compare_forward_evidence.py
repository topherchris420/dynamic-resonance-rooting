#!/usr/bin/env python3
"""Paired synthetic threshold-crossing and power audit; never reads a market return."""

from __future__ import annotations

import argparse
import json
from statistics import NormalDist

import numpy as np

from drr_framework.finance.eprocess import betting_eprocess
from drr_framework.finance.forward_evidence import bounded_evidence, moment_evidence

DAILY_SD = 0.2 / np.sqrt(365)
SHARPES = (0.0, 1.0, 1.5)
# Covers the largest shifted t(3) second moment in the design, fixed for all arms.
MOMENT = DAILY_SD**2 * (1 + max(SHARPES) ** 2 / 365)


def summarize(times, replicates):
    count = len(times)
    rate = count / replicates
    z = NormalDist().inv_cdf(0.975)
    scale = 1 + z**2 / replicates
    center = (rate + z**2 / (2 * replicates)) / scale
    half = z * np.sqrt(rate * (1 - rate) / replicates + z**2 / (4 * replicates**2)) / scale
    return {
        "crossings": count,
        "rate": rate,
        "wilson_95": [max(0.0, center - half), min(1.0, center + half)],
        "median_day_among_crossings": float(np.median(times)) if count else None,
    }


def compare(replicates=2000, horizon=1826, seed=20261210):
    if min(replicates, horizon) <= 0:
        raise ValueError("replicates and horizon must be positive")
    rng = np.random.default_rng(seed)
    rows = []
    for law in ("bounded_two_point", "student_t3", "rare_crash"):
        for sharpe in (SHARPES if law != "rare_crash" else (0.0,)):
            moment = 1 / 99 if law == "rare_crash" else MOMENT
            counts = {"moment": [], "double_moment": []}
            if law != "student_t3":
                counts["linear_loss_1"] = []
                if law == "bounded_two_point":
                    counts["linear_loss_025"] = []
                else:
                    counts["legacy_floored_diagnostic"] = []
            for _ in range(replicates):
                if law == "bounded_two_point":
                    bias = sharpe / np.sqrt(365 + sharpe**2)
                    x = np.where(rng.random(horizon) < (1 + bias) / 2, DAILY_SD, -DAILY_SD)
                elif law == "student_t3":
                    x = DAILY_SD * (rng.standard_t(3, horizon) / np.sqrt(3) + sharpe / np.sqrt(365))
                else:
                    x = np.where(rng.random(horizon) < 0.01, -1.0, 1 / 99)
                hits = {
                    "moment": moment_evidence(x, second_moment=moment).crossed_at,
                    "double_moment": moment_evidence(x, second_moment=2 * moment).crossed_at,
                }
                for max_loss, name in ((1.0, "linear_loss_1"), (0.25, "linear_loss_025")):
                    if name in counts:
                        hits[name] = bounded_evidence(
                            x, DAILY_SD, max_loss=max_loss, support_guaranteed=True
                        ).crossed_at
                if law == "rare_crash":
                    hits["legacy_floored_diagnostic"] = betting_eprocess(x, DAILY_SD).crossed_at
                for name, day in hits.items():
                    if day is not None:
                        counts[name].append(day)
            rows.append(
                {
                    "law": law,
                    "annual_sharpe": sharpe,
                    "second_moment_bound": moment,
                    "methods": {k: summarize(v, replicates) for k, v in counts.items()},
                }
            )
    return {
        "seed": seed,
        "replicates_per_row": replicates,
        "horizon_days": horizon,
        "alpha_per_method": 0.05,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--horizon", type=int, default=1826)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    print(json.dumps(compare(args.replicates, args.horizon, args.seed), indent=2, allow_nan=False))
