"""Score independently calibrated synthetic trials and quantify paired differences."""

import argparse
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from .calibration import binomial_rate
from .phase_comparison import ALPHA, LAGS, METHODS
from .phase_sync import holm_adjust

STRATUM = ["fixture", "n", "noise"]
CASE = STRATUM + ["strength"]
ENDPOINTS = ("known", "alarm", "blind_exact", "sole_exact", "legacy")


def critical(samples, alpha=ALPHA):
    """Strictly exceeding this order statistic gives add-one upper-tail p <= alpha."""
    ordered = np.sort(np.asarray(samples), axis=0)
    allowed = floor(alpha * (len(ordered) + 1))
    if allowed < 1:
        raise ValueError("insufficient calibration draws for alpha")
    return ordered[len(ordered) - allowed]


def winners(scores):
    top = np.argmax(scores, axis=1)
    tied = np.isclose(scores, np.max(scores, axis=1)[:, None], rtol=1e-12, atol=1e-15)
    return top, tied.sum(axis=1) == 1


def evaluate(frame):
    decisions, thresholds = [], []
    for stratum, group in frame.groupby(STRATUM, sort=False):
        cal = group[group.split == "calibration"].sort_values(["trial", "lag"])
        ev = group[group.split != "calibration"].sort_values(["split", "trial", "strength", "lag"])
        keys = ["split", "trial", "strength"]
        if ev.duplicated(keys + ["lag"]).any() or cal.duplicated(["trial", "lag"]).any():
            raise ValueError("duplicate candidate")
        if not all(
            np.array_equal(
                table.lag.to_numpy().reshape(-1, len(LAGS)),
                np.tile(LAGS, (len(table) // len(LAGS), 1)),
            )
            for table in (cal, ev)
        ):
            raise ValueError("incomplete lag grid")
        meta = ev.iloc[:: len(LAGS)][STRATUM + keys + ["designated_lag"]].reset_index(drop=True)
        target = np.searchsorted(LAGS, meta.designated_lag)
        planted = meta.split.to_numpy() == "alternative"
        i = np.arange(len(meta))

        def matrix(table, col):
            return table[col].to_numpy().reshape(-1, len(LAGS))

        for method in (*METHODS, "drr_native", "welch_msc"):
            out = meta.copy()
            out["method"] = method
            if method == "welch_msc":
                cutoff = critical(matrix(cal, method)[:, 0])
                thresholds.append((*stratum, method, "pair", 0, cutoff))
                out["alarm"] = matrix(ev, method)[:, 0] > cutoff
                decisions.append(out)
                continue
            if method == "drr_native":
                scores = matrix(ev, "drr_te")
                gains = matrix(ev, "gain_bits") > 0
                passing = matrix(ev, "native_holm") <= ALPHA
                known = (matrix(ev, "native_p") <= ALPHA) & gains
                out["legacy"] = (passing & gains)[i, target]
                out["designated_gain_bits"] = matrix(ev, "gain_bits")[i, target]
                eligible = passing & gains
            else:
                training = matrix(cal, method)
                cutoffs = critical(training)
                family_cutoff = critical(training.max(axis=1))
                thresholds.extend((*stratum, method, "known", k, c) for k, c in zip(LAGS, cutoffs))
                thresholds.append((*stratum, method, "max", 0, family_cutoff))
                scores = matrix(ev, method)
                known = scores > cutoffs
                passing = scores > family_cutoff
                eligible = passing
            best, unique = winners(scores)
            reported = unique & eligible[i, best]
            exact = reported & (best == target)
            out["known"] = known[i, target]
            out["alarm"] = passing.any(axis=1)
            out["reported_lag"] = np.where(reported, np.asarray(LAGS)[best], np.nan)
            out["blind_exact"] = np.where(planted, exact, np.nan)
            out["sole_exact"] = np.where(planted, exact & (passing.sum(axis=1) == 1), np.nan)
            decisions.append(out)
    cols = STRATUM + ["method", "rule", "lag", "threshold"]
    return pd.concat(decisions, ignore_index=True), pd.DataFrame(thresholds, columns=cols)


def rate_table(decisions):
    rates = []
    for key, group in decisions.groupby(CASE + ["method"], sort=False):
        for endpoint in ENDPOINTS:
            values = group[endpoint].dropna()
            if len(values):
                row = binomial_rate(int(values.sum()), len(values))
                rates.append(
                    (*key, endpoint, row["count"], row["trials"], row["rate"], *row["ci95"])
                )
    cols = CASE + ["method", "endpoint", "count", "trials", "rate", "lo", "hi"]
    return pd.DataFrame(rates, columns=cols)


def paired_interval(drr_only, baseline_only, n):
    """Conservative pointwise 95% interval for P(DRR only) - P(baseline only)."""

    def bounds(hits):
        a = 0.05 / 4  # two tails on each of two discordant proportions
        lo = beta.ppf(a, hits, n - hits + 1) if hits else 0.0
        hi = beta.ppf(1 - a, hits + 1, n - hits) if hits < n else 1.0
        return lo, hi

    win_lo, win_hi = bounds(drr_only)
    loss_lo, loss_hi = bounds(baseline_only)
    return win_lo - loss_hi, win_hi - loss_lo


def paired_table(decisions):
    comparisons = []
    plants = decisions[decisions.split == "alternative"]
    for key, group in plants.groupby(CASE, sort=False):
        for endpoint in ("known", "blind_exact"):
            both = group.pivot(index="trial", columns="method", values=endpoint)
            drr = both["drr_te"].astype(bool)
            for method in METHODS[1:]:
                other = both[method].astype(bool)
                drr_only, baseline_only = int((drr & ~other).sum()), int((~drr & other).sum())
                p = (
                    min(
                        1.0,
                        2 * binom.cdf(min(drr_only, baseline_only), drr_only + baseline_only, 0.5),
                    )
                    if drr_only + baseline_only
                    else 1.0
                )
                n = len(both)
                comparisons.append(
                    (
                        *key,
                        endpoint,
                        method,
                        n,
                        drr_only,
                        baseline_only,
                        (drr_only - baseline_only) / n,
                        *paired_interval(drr_only, baseline_only, n),
                        p,
                    )
                )
    cols = CASE + [
        "endpoint",
        "baseline",
        "trials",
        "drr_only",
        "baseline_only",
        "delta",
        "lo",
        "hi",
        "mcnemar_p",
    ]
    result = pd.DataFrame(comparisons, columns=cols)
    result["holm_p"] = holm_adjust(result.mcnemar_p)
    return result


def summarize(directory):
    directory = Path(directory)
    # Round-trip floats matter at the calibration boundary.
    raw = pd.read_csv(directory / "scores.csv.gz", float_precision="round_trip")
    decisions, thresholds = evaluate(raw)
    rates = rate_table(decisions)
    paired = paired_table(decisions)
    for name, table in [
        ("thresholds", thresholds),
        ("decisions", decisions),
        ("rates", rates),
        ("paired", paired),
    ]:
        table.to_csv(directory / (name + ".csv"), index=False)
    return rates, paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
