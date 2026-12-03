"""Correctness contracts for the Quant Lab backtester and its signal statistics.

Every test here pins a defect found in the 2026-12 audit
(``docs/quant-lab-correctness-audit.md``). Each one failed against
the code it replaced. The tests check exact identities rather than plausible
ranges wherever an identity exists: an off-by-one in a label or a missing drift
term changes a number without making it look wrong.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from drr_framework.finance import (
    MarketData,
    QuantMacroConfig,
    WalkForwardBacktester,
    calculate_performance_metrics,
    calculate_returns,
    generate_synthetic_market_data,
    validate_drr_predictive_signal,
)
from drr_framework.finance.validation.statistics import run_negative_controls

PROPERTY = settings(
    max_examples=150,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)

PORTFOLIO = ["SPY", "TLT", "GLD", "HYG"]


@pytest.fixture(scope="module")
def market() -> MarketData:
    return generate_synthetic_market_data(
        symbols=["SPY", "TLT", "GLD", "HYG", "VIXY"],
        start_date="2018-01-01",
        end_date="2020-12-31",
        seed=11,
        portfolio_symbols=PORTFOLIO,
    )


def fast_config(**overrides) -> QuantMacroConfig:
    params = dict(
        lookback=126,
        depth_window=63,
        rooting_method="lagged_correlation",
        rooting_surrogates=10,
        transaction_cost_bps=10.0,
    )
    params.update(overrides)
    return QuantMacroConfig(**params)


# --------------------------------------------------------------------------
# Strategies and an independent reference implementation
# --------------------------------------------------------------------------


@st.composite
def ledger_inputs(draw, *, always_trade: bool = False, long_only_budget: bool = True):
    n_days = draw(st.integers(1, 30))
    n_assets = draw(st.integers(1, 5))
    returns = np.array(
        draw(
            st.lists(
                st.floats(-0.25, 0.25, allow_nan=False, allow_infinity=False),
                min_size=n_days * n_assets,
                max_size=n_days * n_assets,
            )
        )
    ).reshape(n_days, n_assets)
    targets = np.full((n_days, n_assets), np.nan)
    for day in range(n_days):
        if always_trade or day == 0 or draw(st.booleans()):
            raw = np.array(draw(st.lists(st.floats(0, 1), min_size=n_assets, max_size=n_assets)))
            budget = draw(st.floats(0, 1)) if long_only_budget else 1.0
            total = raw.sum()
            targets[day] = raw / total * budget if total > 0 else 0.0
    cost_bps = draw(st.floats(0, 200))
    return returns, targets, cost_bps


def dollar_reference(returns: np.ndarray, targets: np.ndarray, cost_bps: float) -> np.ndarray:
    """NAV path from dollar holdings, written independently of the weight ledger.

    Holdings are tracked in currency. A trade moves to ``target * V_post`` where
    the post-trade value pays for its own commission:
    ``V_post = V - c * sum|target * V_post - holdings|``.
    """
    c = cost_bps / 10_000.0
    holdings = np.zeros(returns.shape[1])
    cash = 1.0
    nav = [1.0]
    for day in range(len(returns)):
        value = holdings.sum() + cash
        if not np.isnan(targets[day]).all():
            post = value
            for _ in range(1_000):
                new_post = value - c * np.abs(targets[day] * post - holdings).sum()
                if abs(new_post - post) <= 1e-16 * max(1.0, abs(value)):
                    post = new_post
                    break
                post = new_post
            holdings = targets[day] * post
            cash = post - holdings.sum()
        holdings = holdings * (1.0 + returns[day])
        nav.append(holdings.sum() + cash)
    return np.asarray(nav)


# --------------------------------------------------------------------------
# D1. The accounting kernel
# --------------------------------------------------------------------------


@PROPERTY
@given(ledger_inputs())
def test_ledger_nav_matches_an_independent_dollar_ledger(case):
    from drr_framework.finance.accounting import simulate_ledger

    returns, targets, cost_bps = case
    ledger = simulate_ledger(returns, targets, cost_bps=cost_bps)
    np.testing.assert_allclose(
        ledger.nav, dollar_reference(returns, targets, cost_bps), rtol=1e-12, atol=1e-14
    )


@PROPERTY
@given(ledger_inputs(always_trade=True))
def test_ledger_reproduces_the_sealed_holdout_accounting_exactly(case):
    """Two implementations written apart must agree on daily-rebalanced paths."""
    from drr_framework.finance.accounting import simulate_ledger
    from drr_framework.finance.holdout.statistics import portfolio

    returns, targets, cost_bps = case
    expected = portfolio(returns, targets, cost_bps)
    ledger = simulate_ledger(returns, targets, cost_bps=cost_bps, liquidate_at_end=True)
    np.testing.assert_allclose(ledger.net_returns, expected["net"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(ledger.turnover, expected["turnover"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(ledger.costs, expected["cost"], rtol=0, atol=1e-13)


@PROPERTY
@given(ledger_inputs())
def test_buy_and_hold_has_a_closed_form_even_after_costs(case):
    """One trade, then drift: NAV_T = (1 - f) * (sum_i w_i prod_t (1 + r_it) + cash)."""
    from drr_framework.finance.accounting import simulate_ledger

    returns, targets, cost_bps = case
    weights = targets[0]
    hold = np.full_like(targets, np.nan)
    hold[0] = weights
    c = cost_bps / 10_000.0
    fee = c * weights.sum() / (1.0 + c * weights.sum())
    expected = (1.0 - fee) * (float(weights @ np.prod(1.0 + returns, axis=0)) + 1.0 - weights.sum())
    ledger = simulate_ledger(returns, hold, cost_bps=cost_bps)
    assert ledger.nav[-1] == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert np.all(ledger.turnover[1:] == 0.0)


@PROPERTY
@given(ledger_inputs())
def test_ledger_internal_identities(case):
    from drr_framework.finance.accounting import simulate_ledger

    returns, targets, cost_bps = case
    ledger = simulate_ledger(returns, targets, cost_bps=cost_bps)
    c = cost_bps / 10_000.0
    # Commission is the cost rate times what was traded, in day-start NAV units.
    np.testing.assert_allclose(ledger.costs, c * ledger.turnover, rtol=1e-12, atol=1e-15)
    # Net and gross are tied by the self-financing identity.
    np.testing.assert_allclose(
        1.0 + ledger.net_returns,
        (1.0 - ledger.costs) * (1.0 + ledger.gross_returns),
        rtol=1e-12,
        atol=1e-15,
    )
    # No trade, no turnover.
    holds = np.isnan(targets).all(axis=1)
    assert np.all(ledger.turnover[holds] == 0.0)
    np.testing.assert_allclose(ledger.nav[1:], np.cumprod(1.0 + ledger.net_returns), rtol=1e-12)
    # Costs can only hurt.
    free = simulate_ledger(returns, targets, cost_bps=0.0)
    assert ledger.nav[-1] <= free.nav[-1] * (1.0 + 1e-12)


def test_ledger_rejects_inputs_it_cannot_account_for():
    from drr_framework.finance.accounting import simulate_ledger

    returns = np.zeros((3, 2))
    with pytest.raises(ValueError, match="partially"):
        simulate_ledger(returns, np.array([[0.5, np.nan], [np.nan] * 2, [np.nan] * 2]), cost_bps=1)
    with pytest.raises(ValueError, match="shape"):
        simulate_ledger(returns, np.zeros((2, 2)), cost_bps=1)
    with pytest.raises(ValueError, match="-100%"):
        simulate_ledger(np.array([[-1.0, 0.0]]), np.array([[0.5, 0.5]]), cost_bps=1)


# --------------------------------------------------------------------------
# D2. The backtester pays for drift
# --------------------------------------------------------------------------


def test_equal_weight_monthly_rebalance_pays_to_undo_drift(market):
    """A fixed-mix strategy still trades: prices move the weights between rebalances.

    The replaced engine reported zero turnover here, because it compared each
    target with the previous *target* and applied constant weights every day,
    which is a free daily rebalance.
    """
    result = WalkForwardBacktester(fast_config()).run(market, policy_override="equal_weight")
    rebalances = result.turnover[result.turnover > 0]
    assert len(rebalances) == len(result.resonance_states)
    # Buying in from cash: the commission comes out of the capital being
    # invested, so the traded notional is 1 / (1 + c) of NAV, not 1.
    assert rebalances.iloc[0] == pytest.approx(1.0 / 1.001, rel=1e-12)
    assert (rebalances.iloc[1:] > 1e-4).all()  # every later rebalance undoes drift
    assert result.metrics["total_transaction_costs"] > 0
    # Between rebalances the held weights drift away from 1/N.
    assert not np.allclose(result.weights.iloc[5].to_numpy(), 0.25)


def test_backtest_pnl_is_the_ledger_of_its_own_targets(market):
    from drr_framework.finance.accounting import simulate_ledger

    result = WalkForwardBacktester(fast_config()).run(market)
    returns = market.returns[PORTFOLIO].loc[result.returns.index]
    ledger = simulate_ledger(returns.to_numpy(), result.target_weights.to_numpy(), cost_bps=10.0)
    np.testing.assert_array_equal(result.returns.to_numpy(), ledger.net_returns)
    np.testing.assert_array_equal(result.weights.to_numpy(), ledger.held_weights)


# --------------------------------------------------------------------------
# D3. No state leaks between runs; no future leaks into the past
# --------------------------------------------------------------------------


def test_repeated_runs_on_one_backtester_are_identical(market):
    """The regime threshold history must not survive from one run into the next.

    The replaced engine kept it on the instance, so a second run started with
    the first run's whole history, including dates after its own early
    decisions: a lookahead leak that changed decisions and the Sharpe ratio.
    """
    backtester = WalkForwardBacktester(fast_config())
    first = backtester.run(market)
    second = backtester.run(market)
    fresh = WalkForwardBacktester(fast_config()).run(market)
    pd.testing.assert_series_equal(first.regimes, second.regimes)
    pd.testing.assert_series_equal(first.returns, second.returns)
    pd.testing.assert_series_equal(first.returns, fresh.returns)


def _backtest_pipeline(prices: pd.DataFrame) -> dict:
    returns = calculate_returns(prices)
    data = MarketData(
        prices=prices,
        returns=returns,
        observation_symbols=list(prices.columns),
        portfolio_symbols=PORTFOLIO,
    )
    result = WalkForwardBacktester(fast_config()).run(data)
    return {
        "net_returns": result.returns,
        "held_weights": result.weights,
        "target_weights": result.target_weights,
        "regimes": result.regimes,
        "turnover": result.turnover,
        "states": result.resonance_states,
    }


def test_backtester_outputs_are_invariant_to_rewriting_the_future(market):
    from drr_framework.finance.validation import assert_future_invariance

    report = assert_future_invariance(
        _backtest_pipeline, market.prices, cutoff_date="2019-12-31", n_futures=2, seed=3
    )
    assert report["outputs_checked"] == 6
    assert report["sensitive_outputs"]  # the test had power: the future did matter later


def test_future_invariance_catches_a_planted_centered_window():
    from drr_framework.finance.validation import assert_future_invariance

    rng = np.random.default_rng(0)
    index = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 2)), axis=0)), index)

    def leaky(frame):  # a centered window reads two days ahead
        return frame.pct_change().rolling(5, center=True).mean()

    with pytest.raises(AssertionError, match="Lookahead"):
        assert_future_invariance(leaky, prices, cutoff_date="2020-06-30")


def test_future_invariance_refuses_a_vacuous_pass():
    from drr_framework.finance.validation import assert_future_invariance

    index = pd.bdate_range("2020-01-01", periods=100)
    prices = pd.DataFrame({"A": np.linspace(100, 120, 100)}, index=index)

    def blind(frame):  # never reads the data, so cannot leak and proves nothing
        return pd.Series(1.0, index=frame.index)

    with pytest.raises(AssertionError, match="no power"):
        assert_future_invariance(blind, prices, cutoff_date="2020-03-31")


# --------------------------------------------------------------------------
# D4. Forward labels are computed on the native grid, then sampled
# --------------------------------------------------------------------------


def test_forward_window_std_is_exactly_the_next_h_observations():
    from drr_framework.finance.labels import forward_window_std

    rng = np.random.default_rng(5)
    series = pd.Series(rng.normal(size=60), index=pd.bdate_range("2021-01-01", periods=60))
    horizon = 7
    label = forward_window_std(series, horizon)
    for t in (0, 13, 52):
        assert label.iloc[t] == pytest.approx(series.iloc[t + 1 : t + 1 + horizon].std(ddof=1))
    assert label.iloc[-horizon:].isna().all()
    assert label.iloc[:-horizon].notna().all()


def test_forward_max_drawdown_starts_from_the_decision_date_wealth():
    from drr_framework.finance.labels import forward_max_drawdown

    index = pd.bdate_range("2021-01-01", periods=6)
    returns = pd.Series([0.0, -0.10, 0.05, -0.05, 0.20, 0.0], index=index)
    label = forward_max_drawdown(returns, horizon=3)
    # Wealth after t=0 is 1.0; over the next three days: 0.90, 0.945, 0.89775.
    assert label.iloc[0] == pytest.approx(0.89775 - 1.0)
    # From t=1 (wealth 0.9): 0.945, 0.89775, 1.0773 -> trough 0.89775 after peak 0.945.
    assert label.iloc[1] == pytest.approx(0.89775 / 0.945 - 1.0)
    assert label.iloc[-3:].isna().all()


def test_a_signal_equal_to_forward_volatility_scores_as_perfect():
    """Monthly signals must be compared with daily forward volatility.

    The replaced code subsampled returns to the signal dates first, so a
    "20-day" forward volatility became the spread of 20 single-day returns
    spaced a month apart, measured 20 months ahead. An oracle scored -0.17.
    """
    from drr_framework.finance.labels import forward_realized_volatility

    rng = np.random.default_rng(0)
    index = pd.bdate_range("2015-01-01", periods=1500)
    vol = np.where((np.arange(1500) // 60) % 2 == 0, 0.005, 0.02)
    returns = pd.DataFrame({"A": rng.normal(0, vol)}, index=index)
    oracle = forward_realized_volatility(returns, 20).iloc[::21].dropna()
    states = pd.DataFrame(
        {"mean_depth": oracle, "network_density": oracle, "depth_dispersion": oracle}
    )
    result = validate_drr_predictive_signal(states, returns, horizons=(20,))
    record = result["horizon_20d"]["mean_depth"]
    assert record["fwd_vol_pearson_corr"] == pytest.approx(1.0, abs=1e-12)
    # 20-day windows sampled every 21 days do not overlap; one lag is the floor.
    assert record["hac_lag"] == 1
    assert record["fwd_vol_hac_pvalue"] < 1e-6


# --------------------------------------------------------------------------
# D5. Drawdown counts the starting capital
# --------------------------------------------------------------------------


def test_max_drawdown_counts_a_first_day_loss():
    returns = pd.Series(
        [-0.10, 0.02, 0.03, 0.04, 0.05], index=pd.bdate_range("2020-01-01", periods=5)
    )
    assert calculate_performance_metrics(returns)["max_drawdown"] == pytest.approx(-0.10)


def test_vectorized_validation_fallback_counts_a_first_day_loss():
    from drr_framework.finance.validation import VectorBTAdapter

    index = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"A": [100.0, 90.0, 91.8, 94.554, 98.336]}, index=index)
    weights = pd.DataFrame({"A": 1.0}, index=index)
    result = VectorBTAdapter(transaction_cost_bps=0.0)._pandas_vectorized_validation(
        prices, weights
    )
    assert result["max_drawdown"] == pytest.approx(-0.10)


# --------------------------------------------------------------------------
# D6. Negative controls respect serial dependence and never return p = 0
# --------------------------------------------------------------------------


def _ar1(rng, n, phi):
    shocks = rng.normal(size=n)
    out = np.zeros(n)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + shocks[t]
    return out


def test_negative_control_holds_its_size_on_independent_persistent_series():
    """An i.i.d. shuffle is the wrong null for a persistent signal.

    With an AR(1) signal (phi = 0.97) and an independent, persistent volatility
    process, the replaced date-shuffle control rejected 73.5% of true nulls at a
    nominal 5% level, and two thirds of its p-values were exactly zero.
    """
    trials, rejections = 120, 0
    floor = 1.0 / 100.0
    for trial in range(trials):
        rng = np.random.default_rng(10_000 + trial)
        n = 400
        index = pd.bdate_range("2010-01-01", periods=n)
        signal = pd.DataFrame({"mean_depth": _ar1(rng, n, 0.97)}, index=index)
        log_vol = _ar1(rng, n, 0.98)
        returns = rng.normal(size=n) * 0.01 * np.exp(0.3 * log_vol / np.std(log_vol))
        result = run_negative_controls(
            signal, pd.DataFrame({"A": returns}, index=index), horizon=20, n_shuffles=99, seed=trial
        )
        assert result["empirical_p_value"] >= floor
        rejections += result["empirical_p_value"] < 0.05
    rate = rejections / trials
    assert rate <= 0.12, rate


def test_rotation_pvalue_holds_its_size_where_iid_and_hac_do_not():
    """Weekly near-unit-root signal vs. an independent 60-day forward volatility.

    Overlapping targets and persistent regressors are the spurious-regression
    setting: i.i.d. Pearson p-values reject about 73% of these true nulls and
    Newey-West about 36%. Rotating the signal against the target keeps both
    series' memory and rejects close to the nominal 5%.
    """
    trials = 80
    iid = rotation = 0
    for trial in range(trials):
        rng = np.random.default_rng(7_000 + trial)
        n = 1260
        index = pd.bdate_range("2005-01-01", periods=n)
        log_vol = _ar1(rng, n, 0.995) * 0.1
        returns = pd.DataFrame({"A": rng.normal(size=n) * 0.01 * np.exp(log_vol)}, index=index)
        signal = pd.Series(_ar1(rng, n, 0.995) * 0.1, index=index).iloc[::5]
        record = validate_drr_predictive_signal(
            pd.DataFrame({"mean_depth": signal}),
            returns,
            horizons=(60,),
            n_rotations=99,
            seed=trial,
        )["horizon_60d"]["mean_depth"]
        iid += record["fwd_vol_pearson_pvalue"] < 0.05
        rotation += record["fwd_vol_rotation_pvalue"] < 0.05
    assert rotation / trials <= 0.12, rotation / trials
    assert iid / trials >= 0.40, iid / trials  # why the i.i.d. p-value is reference only


# --------------------------------------------------------------------------
# D7. Training labels never overlap the test period
# --------------------------------------------------------------------------


def test_purged_split_drops_every_training_label_that_reaches_the_test_period():
    from drr_framework.finance.labels import purged_chronological_split

    grid = pd.bdate_range("2020-01-01", periods=200)
    samples = grid[:-5]  # the last 5 rows have no complete 5-day label
    split = purged_chronological_split(samples, grid, horizon=5, train_ratio=0.6)
    first_test = split.test[0]
    label_ends = grid[grid.get_indexer(split.train) + 5]
    assert (label_ends < first_test).all()
    assert split.purged == 5
    assert len(split.train) + split.purged + len(split.test) == len(samples)


def test_qlib_matched_experiment_reports_a_purged_split():
    from drr_framework.finance.config import QuantResearchConfig
    from drr_framework.finance.qlib import QlibDRRMatchedExperiment

    data = generate_synthetic_market_data(
        symbols=["SPY", "TLT", "GLD", "HYG", "VIXY"],
        start_date="2019-01-01",
        end_date="2020-06-30",
        seed=4,
        portfolio_symbols=PORTFOLIO,
    )
    experiment = QlibDRRMatchedExperiment(
        config=QuantResearchConfig(depth_window=63, rooting_surrogates=5),
        forward_horizon=5,
    )
    result = experiment.run_matched_experiment(data, model_family="linear")
    split = result["split"]
    assert split["purged_rows"] == 5
    assert pd.Timestamp(split["last_train_label_end"]) < pd.Timestamp(split["first_test_date"])


# --------------------------------------------------------------------------
# D8. A robustness sweep reports its failures instead of dropping them
# --------------------------------------------------------------------------


def test_parameter_sweep_keeps_failed_cells(market):
    from drr_framework.finance.validation import VectorBTAdapter

    sweep = VectorBTAdapter(transaction_cost_bps=5.0).run_parameter_robustness_sweep(
        market, lookbacks=(126, 100_000), percentiles=(80.0,), depth_windows=(63,)
    )
    assert len(sweep) == 2
    assert set(sweep["status"]) == {"ok", "failed"}
    failed = sweep.loc[sweep["status"] == "failed"].iloc[0]
    assert failed["lookback"] == 100_000
    assert "insufficient" in failed["error"]
    assert math.isnan(failed["sharpe"])
