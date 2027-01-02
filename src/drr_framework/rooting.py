"""Directed rooting: the lead-lag analyzer that the package exports.

:class:`drr_framework.modules.RootingAnalyzer` is frozen. Sealed studies record
the SHA-256 of ``modules.py`` and refuse to verify once it changes (for example
``experiments/financial_holdout/selection/selection.json`` and
``experiments/lead_lag_breakdown/calibration/lock.json``), so statistics added
after them extend that class here instead of editing it.

:class:`RootingAnalyzer` uses the frozen statistics with independent uniform
circular shifts for new tests. For
``"whitened_correlation"`` it runs the frozen pipeline (input checks, surrogate
p-values, edge rules and result keys) on scores computed from target-whitened
blocks, and adds a ``whitening`` entry to the result.

Circular-shift surrogates of the lagged and whitened statistics are scored
through :mod:`drr_framework.circular_surrogates`: one circular
cross-correlation table per analysis instead of a full recomputation per
surrogate. Comparisons that the fast arithmetic cannot settle are recomputed
with the frozen code, so both engines compare the same draws.
``RootingAnalyzer(fast_circular_surrogates=False)`` uses the frozen arithmetic
throughout.

Constant columns score 0 at every level. The frozen class can score two of them 1.0.
"""

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from . import modules
from .circular_surrogates import (
    ambiguous_surrogates,
    circular_shift_scores,
    fast_path_supported,
)
from .whitening import WhitenedTargets, whiten_targets

#: Rooting statistics accepted by :meth:`RootingAnalyzer.analyze`.
ROOTING_METHODS = ("lagged_correlation", "transfer_entropy", "whitened_correlation")


#: Message of the frozen circular-shift feasibility check, repeated verbatim.
_CIRCULAR_SHIFT_IMPOSSIBLE = (
    "Circular-shift surrogate assignment is impossible; use more "
    "samples, fewer variables, or surrogate_method='permutation'."
)

#: Ambiguous surrogates are recomputed with the frozen arithmetic in groups of
#: at most this many matrix entries, matching the frozen batch budget.
_EXACT_BATCH_ENTRIES = 4_000_000


class RootingAnalyzer(modules.RootingAnalyzer):
    """Analyze directed dependencies among system components.

    ``circular_sampler="uniform"`` draws every column offset independently
    with replacement, including zero. Exact randomization validity requires
    invariance under these rotations. Use ``"legacy_separated"`` only to
    reproduce past runs. It can be severely anti-conservative.

    ``fast_circular_surrogates`` (default ``True``) scores circular-shift
    surrogates from one circular cross-correlation table; ``False`` keeps the
    frozen per-surrogate arithmetic. Both give the same p-values. After each
    analysis, :attr:`surrogate_report` names the engine used and how many
    surrogates were recomputed exactly.
    """

    def __init__(
        self, fast_circular_surrogates: bool = True, *, circular_sampler: str = "uniform"
    ) -> None:
        if circular_sampler not in ("uniform", "legacy_separated"):
            raise ValueError("circular_sampler must be 'uniform' or 'legacy_separated'")
        self.circular_sampler = circular_sampler
        self.fast_circular_surrogates = bool(fast_circular_surrogates)
        self.surrogate_report: Dict[str, Any] = {}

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
          ``(n - 1) // 4``). The filter aims to reduce the effect of the target's
          rhythm and memory on estimated leads.
          The result adds a ``whitening`` entry with the selected orders and
          filter coefficients. ``results/expected/whitened_rooting_study.json``
          compares the two statistics.
        * ``"transfer_entropy"`` uses ``pyinform`` when it is available and
          otherwise falls back to lagged correlation, reporting the method
          actually used.

        ``whitening_max_order`` is used only by ``"whitened_correlation"``.
        Circular shifts act on raw columns or, after whitening, on the
        retained columns jointly across target blocks. The latter needs
        symmetry of the filtered blocks. P-value and edge rules follow
        :meth:`drr_framework.modules.RootingAnalyzer.analyze`.
        """
        if method not in ROOTING_METHODS:
            raise ValueError(
                "method must be one of 'lagged_correlation', 'transfer_entropy', "
                "or 'whitened_correlation'"
            )
        self.surrogate_report = {}
        if method != "whitened_correlation":
            if (
                self.circular_sampler == "uniform"
                and surrogate_method == "circular_shift"
                and n_surrogates > 0
            ):
                # Use the same reduction layout as the stacked surrogate scorer,
                # including when a draw reproduces a Fortran-ordered input.
                data = np.ascontiguousarray(data)
                if data.ndim == 2 and data.shape[0] < max_lag + 2:
                    raise ValueError("max_lag must leave at least two overlapping samples")
            result = super().analyze(
                data,
                max_lag=max_lag,
                n_surrogates=n_surrogates,
                random_state=random_state,
                alpha=alpha,
                method=method,
                surrogate_method=surrogate_method,
                correction=correction,
            )
        else:
            run = _WhitenedRun(
                self.circular_sampler,
                whitening_max_order,
                n_surrogates,
                surrogate_method,
                fast_circular_surrogates=self.fast_circular_surrogates,
            )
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
            self.surrogate_report = run.surrogate_report
        if surrogate_method == "circular_shift" and n_surrogates:
            self.surrogate_report["circular_sampler"] = self.circular_sampler
            result["circular_sampler"] = self.circular_sampler
        return result

    def _generate_surrogate(
        self, data: np.ndarray, max_lag: int, rng: np.random.Generator, surrogate_method: str
    ) -> np.ndarray:
        if surrogate_method == "circular_shift" and self.circular_sampler == "uniform":
            offsets = _draw_offsets(
                self.circular_sampler, data.shape[0], data.shape[1], max_lag, 1, rng
            )
            return _rolled_columns(data, offsets[0])
        return super()._generate_surrogate(data, max_lag, rng, surrogate_method)

    def _lagged_correlation_scores(
        self, data: np.ndarray, max_lag: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The frozen scores, with flat columns moved to zero first."""
        return super()._lagged_correlation_scores(_flat_columns_at_zero(data, max_lag), max_lag)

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
        """Surrogate p-values, through the circular table where it applies.

        Only circular-shift surrogates of lagged correlation take the fast
        path. Both paths use the same offsets. Data outside
        :func:`~drr_framework.circular_surrogates.fast_path_supported` keeps
        the frozen arithmetic.
        """
        if method_used == "lagged_correlation":
            data = _flat_columns_at_zero(data, max_lag)
        fast = (
            self.fast_circular_surrogates
            and n_surrogates > 0
            and method_used == "lagged_correlation"
            and surrogate_method == "circular_shift"
        )
        if fast:
            n_samples, n_variables = data.shape
            if self.circular_sampler == "legacy_separated" and n_samples < n_variables * (
                max_lag + 1
            ):
                raise ValueError(_CIRCULAR_SHIFT_IMPOSSIBLE)
            fast = fast_path_supported(data[None])
        if not fast:
            self.surrogate_report = _frozen_report(n_surrogates)
            return super()._surrogate_statistics(
                data=data,
                observed=observed,
                max_lag=max_lag,
                n_surrogates=n_surrogates,
                random_state=random_state,
                method_used=method_used,
                surrogate_method=surrogate_method,
            )

        rng = np.random.default_rng(random_state)
        offsets = _draw_offsets(
            self.circular_sampler, n_samples, n_variables, max_lag, n_surrogates, rng
        )

        def exact(selected: np.ndarray) -> np.ndarray:
            stack = np.stack([_rolled_columns(data, row) for row in selected])
            return self._stacked_lagged_correlation_scores(stack, max_lag)

        p_values, adjusted, report = _fast_circular_statistics(
            data[None], observed, offsets, max_lag, exact, data.size
        )
        self.surrogate_report = report
        return p_values, adjusted


def _flat_columns_at_zero(data: np.ndarray, max_lag: int) -> np.ndarray:
    """Shift each column that is flat over a whole lag segment, so it is flat at 0.

    The frozen scorer calls a segment flat when its standard deviation is at
    most machine epsilon. A flat segment at 1000.1 misses that: its rounded mean
    leaves a deviation near 1e-12, and two such columns then score a perfect
    1.0. In a surrogate test that 1.0 is also every surrogate's maximum, so no
    real edge can be significant. At 0 the deviation is exactly 0.

    Correlation ignores a shift, and a column that is not flat over a segment is
    returned untouched, so every other score keeps its exact bits.
    """
    shortest_segment = max(2, data.shape[0] - max_lag)
    shifted = data
    for column in range(data.shape[1]):
        levels, counts = np.unique(data[:, column], return_counts=True)
        most_common = int(np.argmax(counts))
        if counts[most_common] >= shortest_segment:
            if shifted is data:
                shifted = data.copy()
            shifted[:, column] -= levels[most_common]
    return shifted


def _frozen_report(n_surrogates: int) -> Dict[str, Any]:
    return {"engine": "frozen", "n_surrogates": int(n_surrogates), "exact_rechecks": 0}


def _draw_offsets(
    sampler: str,
    n_rows: int,
    n_variables: int,
    max_lag: int,
    n_surrogates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample the full product of cyclic groups, or replay the old design."""
    if sampler == "uniform":
        # Each row is a fresh group element. Do not discard the identity,
        # repeated draws, equal offsets or shifts within the lag search.
        return rng.integers(n_rows, size=(n_surrogates, n_variables))
    return np.stack(
        [
            modules.RootingAnalyzer._circular_shift_offsets(n_rows, n_variables, max_lag + 1, rng)
            for _ in range(n_surrogates)
        ]
    )


def _rolled_columns(data: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """One circular-shift surrogate, built exactly as the frozen path builds it."""
    surrogate = data.copy()
    for index, shift in enumerate(offsets):
        surrogate[:, index] = np.roll(surrogate[:, index], int(shift))
    return surrogate


def _rolled_blocks(blocks: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """One circular-shift surrogate of every whitened block, as ``_surrogate`` builds it."""
    surrogate = np.empty_like(blocks)
    for index, shift in enumerate(offsets):
        surrogate[:, :, index] = np.roll(blocks[:, :, index], int(shift), axis=1)
    return surrogate


def _fast_circular_statistics(
    blocks: np.ndarray,
    observed: np.ndarray,
    offsets: np.ndarray,
    max_lag: int,
    exact: Callable[[np.ndarray], np.ndarray],
    entries_per_surrogate: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Frozen p-value formulas applied to table scores and exact rechecks.

    ``exact`` returns the frozen scores of the surrogates whose offsets it is
    given. It is called only for surrogates that
    :func:`~drr_framework.circular_surrogates.ambiguous_surrogates` flags, in
    groups no larger than the frozen batch.
    """
    n_surrogates = offsets.shape[0]
    fast = circular_shift_scores(blocks, offsets, max_lag)
    recheck = np.flatnonzero(ambiguous_surrogates(fast, observed))
    scores = fast.scores
    group = max(1, _EXACT_BATCH_ENTRIES // max(1, entries_per_surrogate))
    for start in range(0, recheck.size, group):
        selected = recheck[start : start + group]
        scores[selected] = exact(offsets[selected])

    off_diagonal = ~np.eye(observed.shape[0], dtype=bool)
    exceedances = np.sum(scores >= observed, axis=0).astype(float)
    family_max = np.max(scores[:, off_diagonal], axis=1)
    max_exceedances = np.sum(family_max[:, None, None] >= observed, axis=0).astype(float)
    p_values = (exceedances + 1.0) / (n_surrogates + 1.0)
    adjusted_p_values = (max_exceedances + 1.0) / (n_surrogates + 1.0)
    np.fill_diagonal(p_values, 1.0)
    np.fill_diagonal(adjusted_p_values, 1.0)
    report = {
        "engine": "circular_fft",
        "n_surrogates": int(n_surrogates),
        "exact_rechecks": int(recheck.size),
        "max_tolerance": float(np.max(fast.tolerance)) if n_surrogates else 0.0,
    }
    return p_values, adjusted_p_values, report


def _check_rows(whitened: WhitenedTargets, max_lag: int, legacy_spacing: bool) -> None:
    """Fail clearly when the whitening filters leave too few rows."""
    n_variables = whitened.blocks.shape[0]
    needed = max_lag + 2
    if legacy_spacing:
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

    def __init__(
        self,
        circular_sampler: str,
        max_order: Optional[int],
        n_surrogates: int,
        surrogate_method: str,
        fast_circular_surrogates: bool = True,
    ):
        self.circular_sampler = circular_sampler
        self.max_order = max_order
        self.n_surrogates = n_surrogates
        self.surrogate_method = surrogate_method
        self.fast_circular_surrogates = fast_circular_surrogates
        self.surrogate_report: Dict[str, Any] = _frozen_report(n_surrogates)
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
        _check_rows(
            whitened,
            max_lag,
            self.n_surrogates > 0
            and self.surrogate_method == "circular_shift"
            and self.circular_sampler == "legacy_separated",
        )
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
        variable's column in every retained block. Filters stay fixed. Scores are computed in batches, and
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
        if (
            self.fast_circular_surrogates
            and surrogate_method == "circular_shift"
            and fast_path_supported(blocks)
        ):
            offsets = _draw_offsets(
                self.circular_sampler, n_rows, n_variables, max_lag, n_surrogates, rng
            )

            def exact(selected: np.ndarray) -> np.ndarray:
                size = selected.shape[0]
                stack = np.stack([_rolled_blocks(blocks, row) for row in selected])
                full = self._stacked_lagged_correlation_scores(
                    stack.reshape(size * n_variables, n_rows, n_variables), max_lag
                ).reshape(size, n_variables, n_variables, n_variables)
                return full[:, targets, :, targets].transpose(1, 2, 0)

            p_values, adjusted_p_values, report = _fast_circular_statistics(
                blocks, observed, offsets, max_lag, exact, blocks.size
            )
            self.surrogate_report = report
            return p_values, adjusted_p_values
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
        if surrogate_method == "permutation":
            surrogate = np.empty_like(blocks)
            for index in range(n_variables):
                surrogate[:, :, index] = blocks[:, rng.permutation(n_rows), index]
            return surrogate
        offsets = _draw_offsets(self.circular_sampler, n_rows, n_variables, max_lag, 1, rng)
        return _rolled_blocks(blocks, offsets[0])


__all__ = ["ROOTING_METHODS", "RootingAnalyzer"]
