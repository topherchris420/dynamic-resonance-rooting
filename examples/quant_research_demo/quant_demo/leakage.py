"""Lookahead checks for research pipelines.

Two complementary checks:

* :func:`assert_future_invariance` (preferred) keeps the dates fixed and
  rewrites every value after a cutoff with several random futures. Anything
  the pipeline reports for dates on or before the cutoff must be bit-identical
  across those futures. Because the index never changes, a difference can only
  come from reading the future. The check also refuses to pass vacuously: at
  least one output dated after the cutoff must respond to the rewrite, which
  proves the pipeline actually read the data it was given.
* :func:`assert_no_lookahead_leakage` truncates the data at the cutoff and
  compares the two runs on the dates both cover.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PandasOutput = Union[pd.Series, pd.DataFrame]


def _as_outputs(value: Any) -> Dict[str, PandasOutput]:
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return {"output": value}
    if isinstance(value, Mapping):
        outputs = dict(value)
        for name, item in outputs.items():
            if not isinstance(item, (pd.Series, pd.DataFrame)):
                raise TypeError(f"Pipeline output '{name}' is not a pandas Series or DataFrame")
        return outputs
    raise TypeError("A pipeline must return a Series, a DataFrame, or a mapping of them")


def _first_difference(left: PandasOutput, right: PandasOutput, atol: float):
    """Return the first index label where two aligned objects differ, else ``None``."""
    if not left.index.equals(right.index):
        missing = left.index.symmetric_difference(right.index)
        return missing[0] if len(missing) else left.index[0]
    a = left.to_frame() if isinstance(left, pd.Series) else left
    b = right.to_frame() if isinstance(right, pd.Series) else right
    if list(a.columns) != list(b.columns):
        return a.index[0] if len(a.index) else "columns"
    differs = np.zeros(len(a), dtype=bool)
    for column in a.columns:
        x, y = a[column].to_numpy(), b[column].to_numpy()
        if np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            x, y = x.astype(float), y.astype(float)
            both_nan = np.isnan(x) & np.isnan(y)
            close = np.abs(x - y) <= atol
            differs |= ~(both_nan | close)
        else:
            same = pd.Series(x).eq(pd.Series(y)).to_numpy() | (pd.isna(x) & pd.isna(y))
            differs |= ~same
    return a.index[int(np.argmax(differs))] if differs.any() else None


def assert_future_invariance(
    run_pipeline_fn: Callable[[pd.DataFrame], Any],
    dataset: pd.DataFrame,
    cutoff_date: Union[str, pd.Timestamp],
    n_futures: int = 3,
    seed: int = 0,
    scale: float = 0.05,
    atol: float = 0.0,
) -> Dict[str, Any]:
    """Assert that outputs dated on or before ``cutoff_date`` ignore what comes after it.

    Every row of ``dataset`` after the cutoff is multiplied by an independent
    random walk ``exp(cumsum(N(0, scale)))``, which keeps positive inputs such as
    prices positive. The pipeline runs once on the original data and once per
    future.

    Args:
        run_pipeline_fn: Maps a dataset to a Series, a DataFrame, or a mapping
            of names to them, each indexed by date.
        dataset: Numeric data indexed by date.
        cutoff_date: Last date whose outputs must be invariant.
        n_futures: Number of independent rewritten futures to try.
        seed: Seed for the rewrites.
        scale: Daily log-scale of the multiplicative rewrite.
        atol: Absolute tolerance for numeric comparison; the default demands
            bit-identical results.

    Returns:
        A report with the cutoff, the number of outputs checked, and the names
        of outputs that changed after the cutoff (proof that the check had power).

    Raises:
        AssertionError: on lookahead, or when no output responds to the
            rewritten future at all.
    """
    cutoff = pd.Timestamp(cutoff_date)
    future = np.asarray(dataset.index > cutoff)
    if not future.any() or future.all():
        raise ValueError("cutoff_date must fall strictly inside the dataset")
    if n_futures < 1:
        raise ValueError("n_futures must be at least 1")

    baseline = _as_outputs(run_pipeline_fn(dataset))
    rng = np.random.default_rng(seed)
    sensitive: List[str] = []
    for trial in range(n_futures):
        rewritten = dataset.copy()
        noise = rng.normal(0.0, scale, size=(int(future.sum()), dataset.shape[1]))
        rewritten.loc[future] = dataset.loc[future].to_numpy() * np.exp(np.cumsum(noise, axis=0))
        outputs = _as_outputs(run_pipeline_fn(rewritten))
        if set(outputs) != set(baseline):
            raise AssertionError("Pipeline returned different outputs for a rewritten future")
        for name, expected in baseline.items():
            actual = outputs[name]
            past = expected.index <= cutoff
            where = _first_difference(expected.loc[past], actual.loc[actual.index <= cutoff], atol)
            if where is not None:
                raise AssertionError(
                    f"Lookahead leakage: output '{name}' at {where} (on or before {cutoff.date()}) "
                    f"changed when only data after the cutoff was rewritten (future {trial})."
                )
            later = _first_difference(expected.loc[~past], actual.loc[actual.index > cutoff], atol)
            if later is not None and name not in sensitive:
                sensitive.append(name)

    if not sensitive:
        raise AssertionError(
            "The future-invariance check has no power: no output dated after the cutoff "
            "responded to the rewritten data, so the pipeline may not read it at all."
        )
    logger.info("Future-invariance check passed for %d outputs.", len(baseline))
    return {
        "cutoff": str(cutoff.date()),
        "n_futures": n_futures,
        "outputs_checked": len(baseline),
        "sensitive_outputs": sensitive,
    }


def assert_no_lookahead_leakage(
    run_pipeline_fn: Callable[[pd.DataFrame], pd.Series],
    full_dataset: pd.DataFrame,
    cutoff_date: str = "2021-12-31",
    atol: float = 1e-12,
) -> None:
    """
    Assert lookahead invariant:
      Running the pipeline on full_dataset (e.g. through 2025) and truncated_dataset (through cutoff_date)
      must produce identical outputs for all dates <= cutoff_date.

    Both runs must also report the same set of dates on or before the cutoff; a
    date present in only one run is a failure, not something to skip.

    Args:
        run_pipeline_fn: Callable taking market DataFrame and returning a Series of signals/decisions.
        full_dataset: Full historical market dataset.
        cutoff_date: String YYYY-MM-DD cutoff date.
        atol: Absolute tolerance for numeric signals.

    Raises:
        AssertionError if signals dated <= cutoff_date differ.
    """
    cutoff_ts = pd.Timestamp(cutoff_date)
    truncated_dataset = full_dataset[full_dataset.index <= cutoff_ts].copy()

    full_signals = run_pipeline_fn(full_dataset)
    truncated_signals = run_pipeline_fn(truncated_dataset)

    full_signals_sub = full_signals[full_signals.index <= cutoff_ts]
    truncated_sub = truncated_signals[truncated_signals.index <= cutoff_ts]
    if full_signals_sub.empty:
        raise AssertionError("No overlapping signal dates between full and truncated runs.")

    where = _first_difference(full_signals_sub, truncated_sub, atol)
    if where is not None:
        raise AssertionError(f"Lookahead leakage detected! First mismatch at {where}.")

    logger.info("Anti-leakage invariant test PASSED. Zero lookahead leakage detected.")
