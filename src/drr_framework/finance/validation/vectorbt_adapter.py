"""
VectorBT Validation Adapter & Parameter Robustness Sweeps.
"""

import logging
from typing import Dict, Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..accounting import max_drawdown_from_returns, simulate_ledger

logger = logging.getLogger(__name__)

#: Sweep output column -> backtest metric. Failed cells carry NaN in each.
_SWEEP_METRICS = {
    "cagr": "cagr",
    "annual_volatility": "annualized_volatility",
    "sharpe": "sharpe_ratio",
    "max_drawdown": "max_drawdown",
    "cvar_95": "historical_cvar_95",
    "turnover": "average_turnover",
}


class VectorBTAdapter:
    """
    Independent validation adapter using VectorBT (if available) for high-speed backtesting and parameter sweeps.
    """

    def __init__(self, transaction_cost_bps: float = 5.0):
        self.transaction_cost_bps = transaction_cost_bps
        self.tc_factor = transaction_cost_bps / 10000.0

    def run_backtest_validation(
        self,
        prices: pd.DataFrame,
        weights: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Reconstruct backtest independently using VectorBT or vectorized Pandas fallback.

        Args:
            prices: Asset prices DataFrame indexed by timestamp
            weights: Asset weights to hold over each day, indexed by timestamp

        Returns:
            Dict containing total return, Sharpe ratio, max drawdown, and strategy returns series.
        """
        try:
            import vectorbt as vbt

            # Align prices and weights
            common_idx = prices.index.intersection(weights.index)
            p_sub = prices.loc[common_idx]
            w_sub = weights.loc[common_idx]

            pf = vbt.Portfolio.from_orders(
                close=p_sub,
                size=w_sub,
                size_type="targetpercent",
                fees=self.tc_factor,
                freq="1D",
            )
            vbt_returns = pf.returns()
            return {
                "total_return": float(pf.total_return().mean()),
                "sharpe_ratio": float(pf.sharpe_ratio().mean()),
                "max_drawdown": float(pf.max_drawdown().mean()),
                "vbt_returns": vbt_returns,
                "engine": "vectorbt",
            }

        except ImportError:
            logger.info(
                "vectorbt package not installed; running vectorized Pandas backtest validation fallback."
            )
            return self._pandas_vectorized_validation(prices, weights)

    def run_parameter_robustness_sweep(
        self,
        market_data: Any,
        lookbacks: Sequence[int] = (63, 126, 252, 504),
        percentiles: Sequence[float] = (70.0, 80.0, 90.0),
        depth_windows: Sequence[int] = (63, 126),
    ) -> pd.DataFrame:
        """
        Execute parameter robustness sweep over lookback windows, depth windows, and regime quantiles.
        """
        from ..backtest import WalkForwardBacktester, QuantMacroConfig

        records = []
        for lb in lookbacks:
            for dw in depth_windows:
                if dw > lb:
                    continue
                for pct in percentiles:
                    cfg = QuantMacroConfig(
                        lookback=lb,
                        depth_window=dw,
                        percentile=pct,
                        transaction_cost_bps=self.transaction_cost_bps,
                        rooting_surrogates=10,
                    )
                    tester = WalkForwardBacktester(config=cfg)
                    record: Dict[str, Any] = {
                        "lookback": lb,
                        "depth_window": dw,
                        "percentile": pct,
                    }
                    try:
                        m = tester.run(market_data).metrics
                    except Exception as exc:  # recorded below, never dropped
                        # A sweep that silently drops failing cells reports only
                        # the survivors, which overstates robustness.
                        logger.warning("Parameter sweep cell %s failed: %s", record, exc)
                        record.update({key: np.nan for key in _SWEEP_METRICS})
                        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    else:
                        record.update({key: m[source] for key, source in _SWEEP_METRICS.items()})
                        record.update(status="ok", error=None)
                    records.append(record)

        return pd.DataFrame(records)

    def _pandas_vectorized_validation(
        self,
        prices: pd.DataFrame,
        weights: pd.DataFrame,
    ) -> Dict[str, Any]:
        common_idx = prices.index.intersection(weights.index)
        p_sub = prices.loc[common_idx]
        w_sub = weights.loc[common_idx]

        returns = p_sub.pct_change(fill_method=None).dropna()
        w_sub = w_sub.reindex(returns.index).ffill().fillna(0.0)

        # Each row is held over its day. Holding it means trading back to it
        # after prices move, so the shared ledger charges for undoing drift.
        ledger = simulate_ledger(
            returns.to_numpy(), w_sub.to_numpy(), cost_bps=self.transaction_cost_bps
        )
        net_rets = pd.Series(ledger.net_returns, index=returns.index)

        cum_ret = float((1.0 + net_rets).prod() - 1.0)
        sharpe = (
            float((net_rets.mean() / net_rets.std()) * np.sqrt(252))
            if net_rets.std() > 1e-8
            else 0.0
        )
        max_dd = max_drawdown_from_returns(net_rets.to_numpy())

        return {
            "total_return": cum_ret,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "vbt_returns": net_rets,
            "engine": "pandas_fallback",
        }
