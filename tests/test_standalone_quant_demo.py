"""Cross-check the independently runnable example against the repository generator."""

from pathlib import Path

import pandas as pd
import pytest

from drr_framework.finance.synthetic import generate_synthetic_market_data

DEMO = Path(__file__).resolve().parents[1] / "examples" / "quant_research_demo"


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"seed": 7, "start_date": "2016-01-01", "end_date": "2021-12-31"},
        {"seed": 0, "symbols": ["HYG", "SPY", "TLT"], "portfolio_symbols": ["SPY"]},
        {"seed": 19, "symbols": ["OTHER"], "start_date": "2020-01-01", "end_date": "2020-02-28"},
    ],
)
def test_generator_matches_every_price_return_and_symbol(settings, monkeypatch):
    monkeypatch.syspath_prepend(str(DEMO))
    from quant_demo.synthetic import generate_synthetic_market_data as standalone

    expected = generate_synthetic_market_data(**settings)
    actual = standalone(**settings)
    pd.testing.assert_frame_equal(actual.prices, expected.prices, check_exact=True)
    pd.testing.assert_frame_equal(actual.returns, expected.returns, check_exact=True)
    assert actual.observation_symbols == expected.observation_symbols
    assert actual.portfolio_symbols == expected.portfolio_symbols
