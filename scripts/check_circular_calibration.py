"""Fresh synthetic checks for the public sampler. Writes only to stdout."""

from itertools import product
from fractions import Fraction
from math import comb, sqrt

import numpy as np

from drr_framework import RootingAnalyzer

SEED = 20270102
TRIALS = 2000
DRAWS = 99


def squared_correlation(x, y):
    """Exact comparison for the nonconstant integer triples in the counterexample."""
    a, b = list(map(int, x[:-1])), list(map(int, y[1:]))

    def cross(u, v):
        return len(u) * sum(i * j for i, j in zip(u, v)) - sum(u) * sum(v)

    return Fraction(cross(a, b) ** 2, cross(a, a) * cross(b, b))


def orbit():
    """Enumerate all starting alignments and integrate out all 99 draws."""
    scores = {}
    for i, j in product(range(4), repeat=2):
        x, y = np.roll([0, 1, 3, 7], i), np.roll([0, 2, 5, 11], j)
        forward, reverse = squared_correlation(x, y), squared_correlation(y, x)
        # With two unequal scores and two diagonal zeros the stronger
        # direction strictly clears the mean + population SD gate.
        assert forward != reverse
        scores[i, j] = max(forward, reverse)
    old = sum(v > scores[i, (j + 2) % 4] for (i, j), v in scores.items())
    ranks = [sum(w >= v for w in scores.values()) for v in scores.values()]
    # (1 + count) / 100 <= .05 iff count <= 4.
    probability = (
        sum(
            Fraction(comb(99, k) * rank**k * (16 - rank) ** (99 - k), 16**99)
            for rank in ranks
            for k in range(5)
        )
        / 16
    )
    return old, sorted(ranks), probability


def wilson(hits, trials):
    z = 1.959963984540054
    p = hits / trials
    scale = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / scale
    width = z * sqrt((p * (1 - p) + z**2 / (4 * trials)) / trials) / scale
    return f"{hits}/{trials} = {p:.2%} [{center-width:.2%}, {center+width:.2%}]"


def main():
    old, ranks, probability = orbit()
    print(f"Four rows: legacy {old}/16, inclusive ranks {ranks}, MC size {float(probability):.10g}")
    for index, case in enumerate(("white", "circular MA", "walk", "planted")):
        # Independent panels per trial, paired across the two statistics.
        rng = np.random.default_rng([SEED, index])
        hits = dict(lagged_correlation=0, whitened_correlation=0)
        for _ in range(TRIALS):
            x = rng.standard_normal((256, 3))
            if case == "circular MA":
                x += 0.8 * np.roll(x, 1, axis=0)
            elif case == "walk":
                x = x.cumsum(axis=0)
            elif case == "planted":
                x[:, 1] += 0.8 * np.roll(x[:, 0], 2)
            seed = int(rng.integers(2**32))
            for method in hits:
                result = RootingAnalyzer().analyze(
                    x, max_lag=4, n_surrogates=DRAWS, random_state=seed, method=method, alpha=0.05
                )
                edges = result["significant_edges"]
                if case == "planted":
                    edges = [
                        e
                        for e in edges
                        if (e["source"], e["target"], e["lag"]) == ("dim_0", "dim_1", 2)
                    ]
                hits[method] += int(bool(edges))
        for method, count in hits.items():
            print(case, method, wilson(count, TRIALS), flush=True)


if __name__ == "__main__":
    main()
