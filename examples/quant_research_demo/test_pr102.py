"""Portable regression cases from PR #102. Only module imports are redirected."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

PROPERTY = settings(
    max_examples=150,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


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


@PROPERTY
@given(ledger_inputs())
def test_ledger_nav_matches_an_independent_dollar_ledger(case):
    from quant_demo.accounting import simulate_ledger

    returns, targets, cost_bps = case
    ledger = simulate_ledger(returns, targets, cost_bps=cost_bps)
    np.testing.assert_allclose(
        ledger.nav, dollar_reference(returns, targets, cost_bps), rtol=1e-12, atol=1e-14
    )


@PROPERTY
@given(ledger_inputs(always_trade=True))
def test_ledger_reproduces_the_sealed_holdout_accounting_exactly(case):
    """Two implementations written apart must agree on daily-rebalanced paths."""
    from quant_demo.accounting import simulate_ledger
    from reference_portfolio import portfolio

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
    from quant_demo.accounting import simulate_ledger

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
    from quant_demo.accounting import simulate_ledger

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
    from quant_demo.accounting import simulate_ledger

    returns = np.zeros((3, 2))
    with pytest.raises(ValueError, match="partially"):
        simulate_ledger(returns, np.array([[0.5, np.nan], [np.nan] * 2, [np.nan] * 2]), cost_bps=1)
    with pytest.raises(ValueError, match="shape"):
        simulate_ledger(returns, np.zeros((2, 2)), cost_bps=1)
    with pytest.raises(ValueError, match="-100%"):
        simulate_ledger(np.array([[-1.0, 0.0]]), np.array([[0.5, 0.5]]), cost_bps=1)


def test_future_invariance_catches_a_planted_centered_window():
    from quant_demo.leakage import assert_future_invariance

    rng = np.random.default_rng(0)
    index = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 2)), axis=0)), index)

    def leaky(frame):  # a centered window reads two days ahead
        return frame.pct_change().rolling(5, center=True).mean()

    with pytest.raises(AssertionError, match="Lookahead"):
        assert_future_invariance(leaky, prices, cutoff_date="2020-06-30")


def test_future_invariance_refuses_a_vacuous_pass():
    from quant_demo.leakage import assert_future_invariance

    index = pd.bdate_range("2020-01-01", periods=100)
    prices = pd.DataFrame({"A": np.linspace(100, 120, 100)}, index=index)

    def blind(frame):  # never reads the data, so cannot leak and proves nothing
        return pd.Series(1.0, index=frame.index)

    with pytest.raises(AssertionError, match="no power"):
        assert_future_invariance(blind, prices, cutoff_date="2020-03-31")


def test_forward_window_std_is_exactly_the_next_h_observations():
    from quant_demo.labels import forward_window_std

    rng = np.random.default_rng(5)
    series = pd.Series(rng.normal(size=60), index=pd.bdate_range("2021-01-01", periods=60))
    horizon = 7
    label = forward_window_std(series, horizon)
    for t in (0, 13, 52):
        assert label.iloc[t] == pytest.approx(series.iloc[t + 1 : t + 1 + horizon].std(ddof=1))
    assert label.iloc[-horizon:].isna().all()
    assert label.iloc[:-horizon].notna().all()


def test_forward_max_drawdown_starts_from_the_decision_date_wealth():
    from quant_demo.labels import forward_max_drawdown

    index = pd.bdate_range("2021-01-01", periods=6)
    returns = pd.Series([0.0, -0.10, 0.05, -0.05, 0.20, 0.0], index=index)
    label = forward_max_drawdown(returns, horizon=3)
    # Wealth after t=0 is 1.0; over the next three days: 0.90, 0.945, 0.89775.
    assert label.iloc[0] == pytest.approx(0.89775 - 1.0)
    # From t=1 (wealth 0.9): 0.945, 0.89775, 1.0773 -> trough 0.89775 after peak 0.945.
    assert label.iloc[1] == pytest.approx(0.89775 / 0.945 - 1.0)
    assert label.iloc[-3:].isna().all()


def test_purged_split_drops_every_training_label_that_reaches_the_test_period():
    from quant_demo.labels import purged_chronological_split

    grid = pd.bdate_range("2020-01-01", periods=200)
    samples = grid[:-5]  # the last 5 rows have no complete 5-day label
    split = purged_chronological_split(samples, grid, horizon=5, train_ratio=0.6)
    first_test = split.test[0]
    label_ends = grid[grid.get_indexer(split.train) + 5]
    assert (label_ends < first_test).all()
    assert split.purged == 5
    assert len(split.train) + split.purged + len(split.test) == len(samples)
