"""Circular-shift surrogate scores from one circular cross-correlation table.

The circular-shift null rolls every series by its own offset and recomputes
the lagged-correlation statistic of
:meth:`drr_framework.modules.RootingAnalyzer._lagged_correlation_scores`. The
frozen implementation recomputes every overlap sum from scratch, which costs
``O(max_lag * n * V**2)`` per surrogate. This module uses an exact identity
instead. Write ``r_i[t] = x_i[(t - a_i) mod n]`` for series ``i`` rolled by
``a_i`` (``numpy.roll``). For ``1 <= l <= n``,

``sum_{t=0}^{n-l-1} r_i[t] r_j[t+l] = C_ij[(l + a_i - a_j) mod n]
- sum_{m=0}^{l-1} r_i[n-l+m] r_j[m]``,

where ``C_ij[k] = sum_{u=0}^{n-1} x_i[u] x_j[(u + k) mod n]`` is the circular
cross-correlation of the unrolled series. The window sums and sums of squares
that give the segment means and variances follow from the same identity with
one factor replaced by ``1`` or by the series itself. One table ``C`` costs
``O(V**2 n log n)`` through the FFT, after which a surrogate costs
``O(V**2 max_lag**2)``. ``lean/DrrLean/CircularWindow.lean`` proves the
identity over the integers.

The identity is exact; floating-point evaluation is not. Each surrogate
therefore carries a tolerance and a degeneracy flag (:class:`CircularShiftScores`),
and :func:`ambiguous_surrogates` lists the surrogates for which a comparison
with an observed score could differ from the frozen arithmetic. The rooting
analyzers recompute those surrogates with the frozen code, so p-values and
edges are identical to the frozen path. ``docs/circular-surrogates.md`` states
the error model and the validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = np.finfo(float).eps

#: Each surrogate's tolerance is ``TOLERANCE_FACTOR * eps * (n * cond + kappa)``.
#: ``cond`` is the largest ratio of a segment's mean square to its variance and
#: ``kappa`` the largest ratio of a column's magnitude to its spread. Measured
#: discrepancies from the frozen arithmetic are at least 1e4 times smaller.
TOLERANCE_FACTOR = 128.0

#: A segment whose computed variance is below this fraction of its mean square
#: lost most of its digits to cancellation, so its surrogate is recomputed.
RELATIVE_VARIANCE_FLOOR = 1e-6

#: Segment standard deviations below this multiple of machine epsilon are close
#: to the frozen ``std <= eps`` constant-column rule, so the surrogate is
#: recomputed rather than guessing which side of the rule it falls on.
CONSTANT_RULE_MARGIN = 4.0

#: Tolerances above this value make the fast path pointless; such surrogates
#: are recomputed.
MAX_TOLERANCE = 1e-3

#: The fast path needs a ``V * V * n`` table. Above this many entries the
#: analyzers keep the frozen arithmetic.
MAX_TABLE_ENTRIES = 1 << 24

#: Columns must have a spread above ``MIN_RELATIVE_SPREAD`` times their
#: magnitude and above ``MIN_SPREAD``, and magnitudes below ``MAX_MAGNITUDE``,
#: for the fast path to run. Outside that range the frozen arithmetic is used
#: unchanged.
MIN_SPREAD = 1e3 * _EPS
MIN_RELATIVE_SPREAD = 1e-9
MAX_MAGNITUDE = 1e100

#: Surrogates are scored in chunks of at most this many ``(source, target, lag)``
#: entries to bound memory.
_CHUNK_ENTRIES = 1 << 21


def next_fast_length(target: int) -> int:
    """Smallest product of 2, 3 and 5 that is at least ``target``.

    This is ``scipy.fft.next_fast_len(target, real=True)``, written out so that
    the rooting analyzers keep working without SciPy.
    """
    target = int(target)
    if target <= 1:
        return 1
    best = 1 << (target - 1).bit_length()
    power_of_five = 1
    while power_of_five < best:
        odd = power_of_five
        while odd < best:
            quotient = -(-target // odd)
            best = min(best, odd * (1 << (quotient - 1).bit_length()))
            odd *= 3
        power_of_five *= 5
    return best


def circular_cross_correlation(sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Circular cross-correlation table of two column sets.

    ``sources`` has shape ``(n, A)`` and ``targets`` shape ``(n, B)``. The
    result ``C`` has shape ``(A, B, n)`` with

    ``C[a, b, k] = sum_{u=0}^{n-1} sources[u, a] * targets[(u + k) mod n, b]``.

    Positive ``k`` pairs a source value with a *later* target value, which is
    the lead direction of DRR's ``effective_lag``. It is the reverse of
    ``scipy.signal.correlate(source, target)``, whose peak for a target that
    lags by ``k`` sits at ``-k``. The sum is not normalized.

    Any ``n >= 1`` is accepted and the result is always the length-``n``
    circular correlation. When ``n`` is a fast FFT length (a product of 2, 3
    and 5) the transform has length ``n``. Otherwise the columns are
    zero-padded to the next fast length of at least ``2n - 1``, which gives
    the linear correlation without wrap-around, and its negative lags are
    folded back onto ``k = n - |lag|``. Both routes compute the same sums;
    ``scripts/benchmark_circular_surrogates.py`` compares their cost and error.
    """
    sources = np.asarray(sources, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if sources.ndim != 2 or targets.ndim != 2:
        raise ValueError("sources and targets must be two-dimensional (n, columns) arrays")
    if sources.shape[0] != targets.shape[0]:
        raise ValueError("sources and targets must have the same number of rows")
    n = sources.shape[0]
    if n < 1:
        raise ValueError("at least one row is required")
    size = next_fast_length(n)
    if size != n:
        size = next_fast_length(2 * n - 1)
    source_spectrum = np.conj(np.fft.rfft(sources, n=size, axis=0))
    target_spectrum = np.fft.rfft(targets, n=size, axis=0)
    product = source_spectrum[:, :, None] * target_spectrum[:, None, :]
    table = np.fft.irfft(product, n=size, axis=0)
    if size != n:
        # Lag k >= 0 sits at index k, lag k - n < 0 at index size + k - n.
        linear = table
        table = linear[:n].copy()
        table[1:] += linear[size - n + 1 :]
    return np.ascontiguousarray(np.moveaxis(table, 0, -1))


@dataclass(frozen=True)
class CircularShiftScores:
    """Fast lagged-correlation scores for a list of circular-shift surrogates.

    ``scores[s, i, j]`` estimates the frozen score of source ``i`` against
    target ``j`` in surrogate ``s``. ``tolerance[s]`` bounds, with a wide
    margin, the difference from the frozen arithmetic on every entry of that
    surrogate. ``degenerate[s]`` marks surrogates with a segment so close to
    constant that the frozen ``std <= eps`` rule or cancellation could change
    an entry by more than the tolerance; those must be recomputed.
    """

    scores: np.ndarray
    tolerance: np.ndarray
    degenerate: np.ndarray


def fast_path_supported(blocks: np.ndarray) -> bool:
    """Whether :func:`circular_shift_scores` may be used for these blocks.

    ``blocks`` has shape ``(P, n, V)``. The fast path needs finite data whose
    every column has a clear spread relative to its magnitude, magnitudes far
    from overflow, and a table that fits :data:`MAX_TABLE_ENTRIES`.
    """
    blocks = np.asarray(blocks, dtype=float)
    if blocks.ndim != 3:
        return False
    n_blocks, n_rows, n_variables = blocks.shape
    if n_variables < 2 or n_rows < 2:
        return False
    if n_variables * n_variables * n_rows > MAX_TABLE_ENTRIES:
        return False
    if not np.all(np.isfinite(blocks)):
        return False
    magnitude = np.max(np.abs(blocks), axis=1)
    spread = np.std(blocks, axis=1)
    return bool(
        np.all(magnitude < MAX_MAGNITUDE)
        and np.all(spread > MIN_SPREAD)
        and np.all(spread > MIN_RELATIVE_SPREAD * magnitude)
    )


def circular_shift_scores(
    blocks: np.ndarray,
    offsets: np.ndarray,
    max_lag: int,
) -> CircularShiftScores:
    """Score circular-shift surrogates with one circular cross-correlation table.

    ``blocks`` has shape ``(P, n, V)``. With ``P == 1`` every target uses the
    same block, which is the lagged-correlation statistic on ``blocks[0]``.
    With ``P == V``, target ``j`` uses block ``j``, which is the whitened
    statistic: column ``i`` of block ``j`` is source ``i`` filtered by target
    ``j``'s whitening filter. ``offsets`` has shape ``(S, V)``: surrogate ``s``
    rolls column ``i`` of every block by ``offsets[s, i]``, as ``numpy.roll``
    does. The score is the frozen one: the largest absolute Pearson correlation
    over lags ``1..max_lag`` between the source's first ``n - l`` and the
    target's last ``n - l`` values, zero when either segment has standard
    deviation at most machine epsilon, and zero on the diagonal.
    """
    blocks = np.asarray(blocks, dtype=float)
    offsets = np.asarray(offsets, dtype=np.int64)
    n_blocks, n_rows, n_variables = blocks.shape
    if n_blocks not in (1, n_variables):
        raise ValueError("blocks must hold one shared block or one block per target")
    if offsets.ndim != 2 or offsets.shape[1] != n_variables:
        raise ValueError("offsets must have shape (n_surrogates, n_variables)")
    if not 1 <= max_lag <= n_rows - 2:
        raise ValueError("max_lag must leave at least two overlapping samples")

    centered = blocks - blocks.mean(axis=1, keepdims=True)
    spread = np.std(blocks, axis=1)
    kappa = float(np.max(np.max(np.abs(blocks), axis=1) / spread))

    variables = np.arange(n_variables)
    block_of_target = np.zeros(n_variables, dtype=int) if n_blocks == 1 else variables
    # table[i, j, k] pairs source i with target j inside target j's block.
    table = np.empty((n_variables, n_variables, n_rows))
    for block in np.unique(block_of_target):
        targets = variables[block_of_target == block]
        table[:, targets, :] = circular_cross_correlation(
            centered[block], centered[block][:, targets]
        )
    totals = centered.sum(axis=1)
    squares = (centered * centered).sum(axis=1)

    n_surrogates = offsets.shape[0]
    scores = np.zeros((n_surrogates, n_variables, n_variables))
    tolerance = np.zeros(n_surrogates)
    degenerate = np.zeros(n_surrogates, dtype=bool)
    per_surrogate = max(1, n_variables * n_variables * max_lag)
    chunk = max(1, _CHUNK_ENTRIES // per_surrogate)
    for start in range(0, n_surrogates, chunk):
        stop = min(n_surrogates, start + chunk)
        part = _score_chunk(
            centered,
            totals,
            squares,
            table,
            block_of_target,
            offsets[start:stop],
            max_lag,
        )
        scores[start:stop], conditioning, degenerate[start:stop] = part
        tolerance[start:stop] = TOLERANCE_FACTOR * _EPS * (n_rows * conditioning + kappa)
    degenerate |= tolerance > MAX_TOLERANCE
    return CircularShiftScores(scores=scores, tolerance=tolerance, degenerate=degenerate)


def _score_chunk(
    centered: np.ndarray,
    totals: np.ndarray,
    squares: np.ndarray,
    table: np.ndarray,
    block_of_target: np.ndarray,
    offsets: np.ndarray,
    max_lag: int,
):
    """Scores, conditioning and degeneracy flags for one chunk of surrogates."""
    n_blocks, n_rows, n_variables = centered.shape
    n_surrogates = offsets.shape[0]
    variables = np.arange(n_variables)
    lags = np.arange(max_lag)
    # Values of every rolled column at the first and last max_lag positions:
    # rolled[t] = column[(t - offset) mod n].
    head_rows = (lags[None, None, :] - offsets[:, :, None]) % n_rows
    tail_rows = (n_rows - max_lag + lags[None, None, :] - offsets[:, :, None]) % n_rows
    head = centered[:, head_rows, variables[None, :, None]]  # (P, S, V, L)
    tail = centered[:, tail_rows, variables[None, :, None]]
    # Source i as seen by target j, and target j in its own block.
    source_tail = tail[block_of_target].transpose(1, 2, 0, 3)  # (S, i, j, L)
    target_head = head[block_of_target, :, variables].transpose(1, 0, 2)  # (S, j, L)
    source_total = totals[block_of_target].T[None, :, :]  # (1, i, j)
    source_square = squares[block_of_target].T[None, :, :]
    target_total = totals[block_of_target, variables][None, :]  # (1, j)
    target_square = squares[block_of_target, variables][None, :]

    shift = offsets[:, :, None] - offsets[:, None, :]  # a_i - a_j, (S, i, j)
    source_index = variables[None, :, None]
    target_index = variables[None, None, :]
    scores = np.zeros((n_surrogates, n_variables, n_variables))
    conditioning = np.ones(n_surrogates)
    degenerate = np.zeros(n_surrogates, dtype=bool)
    off_diagonal = ~np.eye(n_variables, dtype=bool)
    for lag in range(1, max_lag + 1):
        n_pairs = float(n_rows - lag)
        excluded_tail = source_tail[..., max_lag - lag :]
        excluded_head = target_head[..., :lag]
        source_sum = source_total - excluded_tail.sum(axis=-1)
        source_sq = source_square - (excluded_tail * excluded_tail).sum(axis=-1)
        target_sum = target_total - excluded_head.sum(axis=-1)
        target_sq = target_square - (excluded_head * excluded_head).sum(axis=-1)
        cross = table[source_index, target_index, (lag + shift) % n_rows] - np.einsum(
            "sijm,sjm->sij", excluded_tail, excluded_head
        )

        source_mean = source_sum / n_pairs
        target_mean = target_sum / n_pairs
        source_meansq = source_sq / n_pairs
        target_meansq = target_sq / n_pairs
        source_var = source_meansq - source_mean * source_mean
        target_var = target_meansq - target_mean * target_mean
        source_std = np.sqrt(np.maximum(source_var, 0.0))
        target_std = np.sqrt(np.maximum(target_var, 0.0))
        covariance = cross / n_pairs - source_mean * target_mean[:, None, :]
        denominator = (
            np.where(source_std > _EPS, source_std, 1.0)
            * np.where(target_std > _EPS, target_std, 1.0)[:, None, :]
        )
        correlation = np.abs(covariance) / denominator
        correlation *= source_std > _EPS
        correlation *= (target_std > _EPS)[:, None, :]
        correlation[:, variables, variables] = 0.0
        np.maximum(scores, correlation, out=scores)

        # Only segments that enter an off-diagonal score matter.
        source_used = np.where(off_diagonal[None], source_var, np.inf)
        source_meansq_used = np.where(off_diagonal[None], source_meansq, 0.0)
        flat_source = source_used.reshape(n_surrogates, -1)
        flat_meansq = source_meansq_used.reshape(n_surrogates, -1)
        degenerate |= _degenerate(flat_source, flat_meansq)
        degenerate |= _degenerate(target_var, target_meansq)
        conditioning = np.maximum(conditioning, _conditioning(flat_source, flat_meansq))
        conditioning = np.maximum(conditioning, _conditioning(target_var, target_meansq))
    return scores, conditioning, degenerate


def _degenerate(variance: np.ndarray, meansq: np.ndarray) -> np.ndarray:
    """Surrogates with a segment that cancellation or the constant rule could flip."""
    near_constant = variance <= (CONSTANT_RULE_MARGIN * _EPS) ** 2
    cancelled = variance <= RELATIVE_VARIANCE_FLOOR * meansq
    return np.any(near_constant | cancelled, axis=-1)


def _conditioning(variance: np.ndarray, meansq: np.ndarray) -> np.ndarray:
    """Largest ratio of a segment's mean square to its variance, per surrogate."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.isfinite(variance) & (variance > 0), meansq / variance, 1.0)
    return np.max(np.maximum(ratio, 1.0), axis=-1)


def ambiguous_surrogates(fast: CircularShiftScores, observed: np.ndarray) -> np.ndarray:
    """Surrogates whose comparisons with ``observed`` need the frozen arithmetic.

    The surrogate p-values count ``score >= observed`` per edge and
    ``max off-diagonal score >= observed`` per edge. A comparison is certain
    when the fast value and the observed score differ by more than the
    surrogate's tolerance. A surrogate is ambiguous if any off-diagonal
    comparison is uncertain or it is degenerate.
    """
    observed = np.asarray(observed, dtype=float)
    n_variables = observed.shape[0]
    off_diagonal = ~np.eye(n_variables, dtype=bool)
    scores = fast.scores[:, off_diagonal]
    targets = observed[off_diagonal]
    tolerance = fast.tolerance[:, None]
    near_edge = np.any(np.abs(scores - targets[None, :]) <= tolerance, axis=1)
    family_max = np.max(scores, axis=1)
    near_family = np.any(np.abs(family_max[:, None] - targets[None, :]) <= tolerance, axis=1)
    return np.asarray(fast.degenerate | near_edge | near_family, dtype=bool)


__all__ = [
    "CircularShiftScores",
    "ambiguous_surrogates",
    "circular_cross_correlation",
    "circular_shift_scores",
    "fast_path_supported",
    "next_fast_length",
]
