"""Independently construct the matched experiment from individual daily windows."""

import numpy as np
import pandas as pd

from demo import evaluate
from quant_demo.synthetic import generate_synthetic_market_data


def test_matched_forecasts_use_the_same_eligible_dates_and_only_mature_training_labels():
    market = generate_synthetic_market_data(seed=13, start_date="2018-01-01", end_date="2018-06-29")
    split, forecasts, actual = evaluate(market.prices)
    returns = market.returns.to_numpy()
    dates = market.returns.index
    days = np.arange(19, len(returns) - 5)
    boundary = int(0.6 * len(days))
    train_days = days[days + 5 < days[boundary]]
    test_days = days[boundary:]
    pd.testing.assert_index_equal(split.train, dates[train_days])
    pd.testing.assert_index_equal(split.test, dates[test_days])
    pd.testing.assert_index_equal(forecasts.index, actual.index)
    pd.testing.assert_index_equal(actual.index, dates[test_days])
    assert split.last_train_label_end == dates[train_days[-1] + 5]
    assert split.purged == 5

    def vol(window):
        return window.std(axis=0, ddof=1).mean()

    design = np.array(
        [[1, vol(returns[t - 19 : t + 1]), vol(returns[t - 4 : t + 1])] for t in days]
    )
    labels = np.array([vol(returns[t + 1 : t + 6]) for t in days])
    np.testing.assert_allclose(actual, labels[boundary:], rtol=1e-12)
    for model, width in [("baseline", 2), ("augmented", 3)]:
        train = design[: len(train_days), :width]
        coefficients = np.linalg.pinv(train) @ labels[: len(train_days)]
        expected = design[boundary:, :width] @ coefficients
        np.testing.assert_allclose(forecasts[model], expected, rtol=1e-12)
