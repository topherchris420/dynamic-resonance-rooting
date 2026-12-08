"""Directed rooting: the lead-lag analyzer that the package exports.

:class:`drr_framework.modules.RootingAnalyzer` is frozen. Sealed studies record
the SHA-256 of ``modules.py`` and refuse to verify once it changes (for example
``experiments/financial_holdout/selection/selection.json`` and
``experiments/lead_lag_breakdown/calibration/lock.json``), so statistics added
after them extend that class here instead of editing it.

:class:`RootingAnalyzer` passes ``"lagged_correlation"`` and
``"transfer_entropy"`` to the frozen class unchanged. For
``"whitened_correlation"`` it runs the frozen pipeline (input checks, surrogate
p-values, edge rules and result keys) on scores computed from target-whitened
blocks, and adds a ``whitening`` entry to the result.
"""

from typing import Optional, Tuple

import numpy as np

from . import modules
from .whitening import WhitenedTargets, whiten_targets

#: Rooting statistics accepted by :meth:`RootingAnalyzer.analyze`.
ROOTING_METHODS = ("lagged_correlation", "transfer_entropy", "whitened_correlation")


class RootingAnalyzer(modules.RootingAnalyzer):
    """Analyze directed dependencies among system components."""

    def analyze(
        self,
        data: np.ndarray,
        max_lag: int = 1,
        n_surrogates: int = 0,
        random_state: Optional[int] = None,
        alpha: float = 0.05,
        method: str = "lagged_correlation",
        surrogate_method: str = "circular_shift",
        correction: str = "max_statistic",
        whitening_max_order: Optional[int] = None,
    ) -> dict:
        """Estimate directed lead-lag rooting scores among variables.

        ``method`` is one of :data:`ROOTING_METHODS`:

        * ``"lagged_correlation"`` (default) scores each directed pair by the
          largest absolute correlation between the source and the target's
          future over lags ``1..max_lag``.
        * ``"whitened_correlation"`` computes the same score after filtering
          both series with the target's whitening filter: a Burg
          autoregressive filter, order chosen by AIC up to
          ``whitening_max_order`` (default ``floor(10 * log10(n))``, at most
          ``(n - 1) // 4``). The filter turns the target into nearly white
          innovations while keeping any lagged relationship, so the target's
          own rhythm and memory neither hide a lead nor create a reverse one.
          The result adds a ``whitening`` entry with the selected orders and
          filter coefficients. ``results/expected/whitened_rooting_study.json``
          compares the two statistics.
        * ``"transfer_entropy"`` uses ``pyinform`` when it is available and
          otherwise falls back to lagged correlation, reporting the method
          actually used.

        ``whitening_max_order`` is used only by ``"whitened_correlation"``.
        Surrogate nulls, p-values and edge rules are those of
        :meth:`drr_framework.modules.RootingAnalyzer.analyze`.
        """
        if method not in ROOTING_METHODS:
            raise ValueError(
                "method must be one of 'lagged_correlation', 'transfer_entropy', "
                "or 'whitened_correlation'"
            )
        if method != "whitened_correlation":
            return super().analyze(
                data,
                max_lag=max_lag,
                n_surrogates=n_surrogates,
                random_state=random_state,
                alpha=alpha,
                method=method,
                surrogate_method=surrogate_method,
                correction=correction,
            )
        run = _WhitenedRun(whitening_max_order, n_surrogates, surrogate_method)
        result = run.analyze(
            data,
            max_lag=max_lag,
            n_surrogates=n_surrogates,
            random_state=random_state,
            alpha=alpha,
            method=method,
            surrogate_method=surrogate_method,
            correction=correction,
        )
        result["whitening"] = run.whitened.metadata()
        return result


def _check_rows(
    whitened: WhitenedTargets, max_lag: int, n_surrogates: int, surrogate_method: str
) -> None:
    """Fail clearly when the whitening filters leave too few rows."""
    n_variables = whitened.blocks.shape[0]
    needed = max_lag + 2
    if n_surrogates > 0 and surrogate_method == "circular_shift":
        needed = max(needed, n_variables * (max_lag + 1))
    if whitened.rows_used < needed:
        orders = ", ".join(str(order) for order in whitened.orders)
        raise ValueError(
            f"Whitening leaves {whitened.rows_used} rows (filter orders {orders}), but "
            f"this test needs at least {needed}; use fewer lags, a lower "
            "whitening_max_order, or a longer record."
        )


class _WhitenedRun(modules.RootingAnalyzer):
    """One whitened analysis through the frozen pipeline.

    The frozen :meth:`~drr_framework.modules.RootingAnalyzer.analyze` checks
    its inputs, calls :meth:`_score_matrix` and then
    :meth:`_surrogate_statistics`, and builds the edges and the result from
    what they return. This class replaces those two steps, so every check,
    p-value formula and result key stays the frozen one. The two steps share
    the whitened blocks, so each call gets a new instance.
    """

    def __init__(self, max_order: Optional[int], n_surrogates: int, surrogate_method: str):
        self.max_order = max_order
        self.n_surrogates = n_surrogates
        self.surrogate_method = surrogate_method
        self._whitened: Optional[WhitenedTargets] = None

    @property
    def whitened(self) -> WhitenedTargets:
        """The whitened blocks, computed by :meth:`_score_matrix`."""
        if self._whitened is None:
            raise RuntimeError("the whitened blocks are computed by _score_matrix")
        return self._whitened

    def _score_matrix(
        self, data: np.ndarray, max_lag: int, method: str
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Score every source against each target on that target's block."""
        whitened = whiten_targets(data, self.max_order)
        _check_rows(whitened, max_lag, self.n_surrogates, self.surrogate_method)
        self._whitened = whitened
        n_variables = whitened.blocks.shape[0]
        scores = np.zeros((n_variables, n_variables), dtype=float)
        effective_lag = np.zeros((n_variables, n_variables), dtype=int)
        for target in range(n_variables):
            block_scores, block_lags = self._lagged_correlation_scores(
                whitened.blocks[target], max_lag
            )
            scores[:, target] = block_scores[:, target]
            effective_lag[:, target] = block_lags[:, target]
        return scores, effective_lag, "whitened_correlation"

    def _surrogate_statistics(
        self,
        data: np.ndarray,
        observed: np.ndarray,
        max_lag: int,
        n_surrogates: int,
        random_state: Optional[int],
        method_used: str,
        surrogate_method: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Surrogate p-values for whitened scores.

        Each surrogate draws one transform per variable and applies it to that
        variable's column in every block, which matches transforming the raw
        series before a circular filter. Scores are computed in batches, and
        the p-value formulas are those of the frozen ``_surrogate_statistics``.
        """
        p_values = np.full_like(observed, np.nan, dtype=float)
        adjusted_p_values = np.full_like(observed, np.nan, dtype=float)
        np.fill_diagonal(p_values, 1.0)
        np.fill_diagonal(adjusted_p_values, 1.0)
        if n_surrogates == 0:
            return p_values, adjusted_p_values

        blocks = self.whitened.blocks
        rng = np.random.default_rng(random_state)
        n_variables, n_rows, _ = blocks.shape
        targets = np.arange(n_variables)
        exceedances = np.zeros_like(observed, dtype=float)
        max_exceedances = np.zeros_like(observed, dtype=float)
        off_diagonal = ~np.eye(n_variables, dtype=bool)
        batch = max(1, min(n_surrogates, 4_000_000 // max(1, blocks.size)))
        remaining = n_surrogates
        while remaining:
            size = min(batch, remaining)
            stack = np.stack(
                [self._surrogate(blocks, max_lag, rng, surrogate_method) for _ in range(size)]
            )
            full = self._stacked_lagged_correlation_scores(
                stack.reshape(size * n_variables, n_rows, n_variables), max_lag
            ).reshape(size, n_variables, n_variables, n_variables)
            # full[b, j, i, l] scores source i against target l on block j; each
            # target is scored on its own block, giving (surrogate, source, target).
            surrogate_scores = full[:, targets, :, targets].transpose(1, 2, 0)
            exceedances += np.sum(surrogate_scores >= observed, axis=0)
            family_max = np.max(surrogate_scores[:, off_diagonal], axis=1)
            max_exceedances += np.sum(family_max[:, None, None] >= observed, axis=0)
            remaining -= size

        p_values = (exceedances + 1.0) / (n_surrogates + 1.0)
        adjusted_p_values = (max_exceedances + 1.0) / (n_surrogates + 1.0)
        np.fill_diagonal(p_values, 1.0)
        np.fill_diagonal(adjusted_p_values, 1.0)
        return p_values, adjusted_p_values

    def _surrogate(
        self,
        blocks: np.ndarray,
        max_lag: int,
        rng: np.random.Generator,
        surrogate_method: str,
    ) -> np.ndarray:
        """One surrogate of every block, transforming each variable consistently."""
        n_variables, n_rows, _ = blocks.shape
        if surrogate_method == "phase_randomization":
            spectrum = np.fft.rfft(blocks, axis=1)
            rotation = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, (spectrum.shape[1], n_variables)))
            rotation[0] = 1.0
            if n_rows % 2 == 0:
                rotation[-1] = 1.0
            return np.fft.irfft(spectrum * rotation, n=n_rows, axis=1)
        surrogate = np.empty_like(blocks)
        if surrogate_method == "permutation":
            for index in range(n_variables):
                surrogate[:, :, index] = blocks[:, rng.permutation(n_rows), index]
            return surrogate
        offsets = self._circular_shift_offsets(n_rows, n_variables, max_lag + 1, rng)
        for index, shift in enumerate(offsets):
            surrogate[:, :, index] = np.roll(blocks[:, :, index], int(shift), axis=1)
        return surrogate


__all__ = ["ROOTING_METHODS", "RootingAnalyzer"]
