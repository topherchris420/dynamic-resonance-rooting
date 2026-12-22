"""Write the lead-lag fixture that ``tests/lead_lag.rs`` checks the Rust node against.

The expected scores come from DRR's own batch scorer, so the two implementations
are compared without either one being asked to grade itself. Run from anywhere:

    python event-engine/tests/fixtures/make_lead_lag.py
"""

from pathlib import Path

import numpy as np

from drr_framework import RootingAnalyzer

HERE = Path(__file__).resolve().parent
WINDOW, MAX_LAG = 64, 5


def series():
    """Name each case and give its two channels, 200 samples long."""
    rng = np.random.default_rng(20261222)
    n = 200
    noise = rng.standard_normal((n + 3, 2))
    leader = noise[3:, 0]
    follower = 0.8 * noise[:-3, 0] + 0.6 * noise[3:, 1]
    # Moves of a few cents on a price of 50,000: raw sums of squares lose them.
    walk = np.cumsum(0.01 * np.column_stack((leader, follower)), axis=0)
    # Large moves, then exactly flat for longer than a window, then moves again.
    halted = np.column_stack((leader, follower)) * 1e3
    halted[70:150] = halted[70]
    # Large moves, then tiny ones: what is left of the big sums is rounding error.
    calmed = np.column_stack((leader, follower))
    calmed[:60] *= 1e6
    calmed[60:] *= 1e-3
    return {
        "planted_lag_3": np.column_stack((leader, follower)),
        "large_offset": 50_000.0 + walk,
        "halted": halted,
        "calmed": calmed,
    }


def expected(data):
    """Score every full window with the batch analyzer."""
    analyzer = RootingAnalyzer()
    for end in range(WINDOW, len(data) + 1):
        result = analyzer.analyze(data[end - WINDOW : end], max_lag=MAX_LAG, n_surrogates=0)
        scores, lags = result["score_matrix"], result["effective_lag"]
        yield end, scores[0, 1], lags[0, 1], scores[1, 0], lags[1, 0]


def render():
    """Return the two files' contents: the samples, and the scores to match."""
    samples, scores = ["case,x,y"], ["case,end,score_xy,lag_xy,score_yx,lag_yx"]
    for name, data in series().items():
        samples += [f"{name},{float(x)!r},{float(y)!r}" for x, y in data]
        scores += [
            f"{name},{end},{float(xy)!r},{lag_xy},{float(yx)!r},{lag_yx}"
            for end, xy, lag_xy, yx, lag_yx in expected(data)
        ]
    return "\n".join(samples) + "\n", "\n".join(scores) + "\n"


if __name__ == "__main__":
    for path, text in zip(("lead_lag_samples.csv", "lead_lag_scores.csv"), render()):
        (HERE / path).write_text(text, encoding="utf-8")
