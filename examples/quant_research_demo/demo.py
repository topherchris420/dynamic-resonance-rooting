"""Run the synthetic accounting, lookahead and matched-forecast demonstrations."""

from fractions import Fraction

import numpy as np
import pandas as pd

from quant_demo.accounting import simulate_ledger
from quant_demo.labels import forward_realized_volatility, purged_chronological_split
from quant_demo.leakage import assert_future_invariance
from quant_demo.synthetic import calculate_returns, generate_synthetic_market_data


def accounting():
    """Compare floating-point bookings with an exact two-asset ledger in currency units."""
    rate = Fraction(1, 1000)
    initial_fee = rate / (1 + rate)
    invested = 1 - initial_fee
    holdings = (invested * Fraction(11, 20), invested / 2)
    pretrade_nav = sum(holdings)
    rebalance_fee = rate * abs(holdings[0] - holdings[1])
    target = (pretrade_nav - rebalance_fee) / 2
    if rebalance_fee != rate * sum(abs(target - holding) for holding in holdings):
        raise AssertionError("Self-financing commission differs from traded notional")

    ledger = simulate_ledger(
        [[0.1, 0.0], [0.0, 0.0], [0.0, 0.0]],
        [[0.5, 0.5], [np.nan, np.nan], [0.5, 0.5]],
        cost_bps=10.0,
    )
    np.testing.assert_allclose(
        ledger.costs * ledger.nav[:-1],
        [float(initial_fee), 0.0, float(rebalance_fee)],
        rtol=1e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        ledger.held_weights[1], [float(value / pretrade_nav) for value in holdings], rtol=1e-14
    )
    np.testing.assert_allclose(ledger.nav[-1], float(2 * target), rtol=1e-14)
    return initial_fee, rebalance_fee


def features(prices):
    """Trailing close-to-close volatility, observed at the decision close."""
    returns = calculate_returns(prices)
    return pd.DataFrame(
        {f"vol_{days}": returns.rolling(days).std().mean(axis=1) for days in (20, 5)}
    )


def check_leakage(prices):
    cutoff = prices.index[len(prices) // 2]
    assert_future_invariance(features, prices, cutoff)
    controls = [
        (lambda p: calculate_returns(p).rolling(5, center=True).mean(), "Lookahead leakage"),
        (lambda p: p * 0, "no power"),
    ]
    for pipeline, expected_error in controls:
        try:
            assert_future_invariance(pipeline, prices, cutoff)
        except AssertionError as error:
            if expected_error not in str(error):
                raise
        else:
            raise AssertionError(f"Expected control to fail with '{expected_error}'")


def evaluate(prices):
    """Fit both OLS models to the same eligible dates, then forecast the same target."""
    returns = calculate_returns(prices)
    horizon = 5
    target = forward_realized_volatility(returns, horizon).rename("target")
    frame = features(prices).join(target).dropna()
    split = purged_chronological_split(frame.index, returns.index, horizon, train_ratio=0.6)
    train = frame.loc[split.train]
    test = frame.loc[split.test]
    forecasts = pd.DataFrame(index=split.test)
    for model, columns in [("baseline", ["vol_20"]), ("augmented", ["vol_20", "vol_5"])]:
        train_x = np.column_stack([np.ones(len(train)), train[columns]])
        test_x = np.column_stack([np.ones(len(test)), test[columns]])
        coefficients = np.linalg.lstsq(train_x, train["target"], rcond=None)[0]
        forecasts[model] = test_x @ coefficients
    return split, forecasts, test["target"]


def main():
    market = generate_synthetic_market_data(seed=7, start_date="2016-01-01", end_date="2021-12-31")
    initial_fee, rebalance_fee = accounting()
    print(
        f"Exact rational ledger: PASS; initial fee = {initial_fee} rebalance fee = {rebalance_fee}"
    )
    check_leakage(market.prices)
    print("Leakage controls: PASS (causal, planted leak, blind control)")
    split, forecasts, target = evaluate(market.prices)
    mse = forecasts.sub(target, axis=0).pow(2).mean()
    print(
        f"Synthetic matched OLS MSE: baseline {mse['baseline']:.10g}; "
        f"augmented {mse['augmented']:.10g}; test rows {len(target)}"
    )
    print(
        f"Purged split: {len(split.train)} train, {split.purged} purged, {len(split.test)} test; "
        f"last train label ends {split.last_train_label_end.date()}, test starts {split.test[0].date()}"
    )


if __name__ == "__main__":
    main()
