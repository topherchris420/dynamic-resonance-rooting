"""
DRR Market-State Adapter & Portfolio Regime Policy Module.

Interfaces rolling market-return windows with Dynamic Resonance Rooting (DRR),
aggregates structural metrics into MarketResonanceState, and re-exports the no-lookahead regime
policy, whose single implementation lives in :mod:`.portfolio.policy`.
"""

import logging
from typing import Dict, Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .types import MarketResonanceState
from .features.drr_features import DRRMarketFeatureGenerator
from .portfolio.policy import PortfolioRegimePolicy

logger = logging.getLogger(__name__)


def analyze_market_regime(
    returns_window: Union[pd.DataFrame, np.ndarray],
    sampling_rate: float = 1.0,
    embedding_dim: int = 3,
    tau: int = 1,
    spectral_method: str = "welch",
    rooting_method: str = "transfer_entropy",
    rooting_n_surrogates: int = 199,
    rooting_random_state: int = 42,
    rooting_alpha: float = 0.05,
    state_space: bool = False,
    timestamp: Optional[pd.Timestamp] = None,
) -> MarketResonanceState:
    """
    Adapter that takes a rolling window of market returns and executes DRR system analysis.
    """
    generator = DRRMarketFeatureGenerator(
        embedding_dim=embedding_dim,
        tau=tau,
        sampling_rate=sampling_rate,
        spectral_method=spectral_method,
        rooting_method=rooting_method,
        rooting_n_surrogates=rooting_n_surrogates,
        rooting_random_state=rooting_random_state,
        rooting_alpha=rooting_alpha,
        state_space=state_space,
    )
    return generator.transform(returns_window, as_of=timestamp)


__all__ = ["PortfolioRegimePolicy", "analyze_market_regime"]
