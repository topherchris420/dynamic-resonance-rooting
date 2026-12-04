# Quant Lab correctness audit

**December 2026** · Scope: `drr_framework.finance` outside the sealed studies
(`backtest`, `metrics`, `regimes`, `portfolio.policy`, `qlib`, `validation`)

## Summary

The walk-forward backtester and its signal statistics had nine defects. Each
one made results look better, cleaner or more significant than the data
supports: two kinds of lookahead, P&L that ignored price drift, a forward
target computed at the wrong frequency, a drawdown that ignored the starting
capital, and null models that ignored serial dependence. All nine are fixed.
Each has a regression test in
[`tests/test_quant_correctness.py`](../tests/test_quant_correctness.py) that
failed on the replaced code.

The sealed financial holdout and lead–lag breakdown studies were not affected.
They already used drifted weights, solved costs, purged splits and block
inference, and their source hashes are unchanged, so their committed results
still replay exactly. The new accounting kernel is checked against the
holdout's independent implementation.

## Measured effect of each defect

Unless stated otherwise, measurements use the synthetic five-asset market
(seed 7, 2016–2021), lagged-correlation rooting with 10 surrogates, monthly
rebalancing and 10 bps per unit of two-way turnover. These are synthetic data:
the numbers show the size of each bias, not a market finding.

| # | Defect | Before | After | Test |
|---|---|---|---|---|
| D1 | Constant weights every day: a free daily rebalance; turnover measured against the previous *target* | Equal-weight strategy: **zero** turnover and zero cost on all 66 rebalances | 0.999 buy-in, then 2.31% mean turnover per rebalance to undo drift; costs booked | `test_equal_weight_monthly_rebalance_pays_to_undo_drift` |
| D2 | Regime-threshold history kept on the backtester instance across `run()` calls | Second run changed 2 of 66 decisions; Sharpe −0.208 → **−0.172** from leaked history | Runs are identical | `test_repeated_runs_on_one_backtester_are_identical` |
| D3 | Forward volatility and drawdown computed *after* subsampling returns to signal dates | A signal **equal** to true 20-day forward volatility scored Pearson **−0.17** | 1.000 | `test_a_signal_equal_to_forward_volatility_scores_as_perfect` |
| D4 | Drawdown path started at `1 + r₁` instead of the initial capital | −10% first day reported as **0.0%** drawdown | −10.0% | `test_max_drawdown_counts_a_first_day_loss` (and the vectorized fallback) |
| D5 | Negative control used an i.i.d. date shuffle; p-value had no +1 correction | **73.5%** false positives at nominal 5% (200 independent AR(1) pairs); 133 of 200 p-values exactly 0 | 7.5%; minimum p = 0.01 | `test_negative_control_holds_its_size_on_independent_persistent_series` |
| D6 | Predictive p-values assumed independence across overlapping forward windows | i.i.d. Pearson rejected **76%** of true nulls (weekly near-unit-root signal, 60-day target, 100 trials) | Added rotation p-value: 6%. HAC p-value added for reference: 34% | `test_rotation_pvalue_holds_its_size_where_iid_and_hac_do_not` |
| D7 | Qlib matched experiment split train/test with no purge | Last *h* training labels were realized inside the test period | Purged; boundary recorded in the result | `test_qlib_matched_experiment_reports_a_purged_split` |
| D8 | Parameter sweep dropped failed cells silently (`logger.debug`) | Survivors only | Failed cells kept with `status` and `error` | `test_parameter_sweep_keeps_failed_cells` |
| D9 | Two copies of the regime policy (`regimes`, `portfolio.policy`) | Divergence risk in lookahead-sensitive logic | One implementation; old name is an alias | covered by D2 and existing tests |

On the DRR-conditioned strategy itself, D1 moved daily P&L by 0.66 bps on
average and by up to 12.5 bps on a single day, and the Sharpe ratio from
−0.2077 to −0.2085. The effect is small there because that strategy already
turns over about 45% of NAV per rebalance. It is largest for low-turnover
strategies, which is why the fixed-mix case is the test.

The exported report's "Average Rebalance Turnover" and the
`examples/quant_macro_lab.py` line "Avg turnover … per rebalance" both showed
the mean over *all days*, including the zero-trade days between rebalances.
Both now show the mean over rebalance days (`average_rebalance_turnover`).
`average_turnover` keeps its old per-day meaning.

## What replaced what

### One ledger books every trade

[`finance/accounting.py`](../src/drr_framework/finance/accounting.py) is the
single place where weights become P&L:

- Targets are scheduled per day; an all-`NaN` row means hold.
- Between trades, weights drift: `w' = w(1 + r) / (1 + w·r)`.
- A trade pays `f = c·Σ|(1 − f)w − d|` of day-start NAV. The commission comes
  out of the capital being traded, so `f` appears on both sides. It is solved
  as a fixed point, a contraction whenever `c·Σ|w| < 1`.
- The portfolio starts in cash, so building the first position costs money.

Two independent checks hold it in place, each run on 150 derandomized
[Hypothesis](https://hypothesis.readthedocs.io/) cases:

1. On every daily-rebalanced path it reproduces the sealed holdout's
   `portfolio()` to 1e-13. The two implementations were written separately.
2. On arbitrary schedules its NAV matches a currency-denominated reference
   ledger, written without weights, to 1e-12.

Two closed-form identities are also tested. Buy-and-hold after one costed
trade ends at exactly `(1 − f)(Σᵢ wᵢ Πₜ(1 + rᵢₜ) + cash)` with
`f = cΣw / (1 + cΣw)`. Every day satisfies `1 + net = (1 − cost)(1 + gross)`.
The backtester's reported returns are bit-identical to this ledger applied to
its own reported targets.

### Labels are built on the native grid, then sampled

[`finance/labels.py`](../src/drr_framework/finance/labels.py) defines every
forward target at row `t` over rows `t+1 … t+h` of the grid it was computed on:
`forward_window_std`, `forward_realized_volatility`, `forward_sum` and
`forward_max_drawdown`. The last one takes the wealth at the decision date as
the first peak. Tests pin each one against explicit index arithmetic.
`purged_chronological_split` drops every training row whose label is still
being realized when the test period begins. `overlap_lag` gives the number of
sample steps over which consecutive labels share returns.

### Nulls keep the dependence they do not test

Both the negative control and the predictive validation now use
`circular_shift_rank_ic_test`. It rotates the signal against the target by at
least one full forward window, which keeps the signal's autocorrelation and
breaks only its alignment with the target. The core rooting engine already
used this null; the repository's dependent-noise study measured it. The Quant
Lab was the one place still shuffling i.i.d.

### Lookahead is tested by rewriting the future

`assert_future_invariance` keeps every date and multiplies all data after a
cutoff by independent random walks. Every output dated on or before the cutoff
must stay bit-identical across the rewritten futures. Because the index never
changes, any difference can only come from reading the future. The check
refuses to pass vacuously: at least one output after the cutoff must respond,
or it raises "no power". The tests confirm that it catches a planted centered
rolling window and that the backtester passes on six outputs: net returns,
held weights, target weights, regimes, turnover and states.
`assert_no_lookahead_leakage`, the truncation check, now also fails when the
two runs report different dates instead of skipping them.

## House rules this audit adds

1. **P&L is booked in one place.** New strategies schedule targets and call
   `simulate_ledger`; they do not multiply weights by returns themselves.
2. **Forward labels are built on the native grid, then sampled.**
3. **A training label must be fully realized before the test period starts.**
4. **A stateful decision rule belongs to one pass through time.** Build it per
   run, or call `reset()`.
5. **A null keeps every dependence except the one under test,** and an
   empirical p-value carries the +1 correction.
6. **Tests check identities, not plausible ranges,** and a leakage test must
   show that it had the power to fail.
7. **A failed cell in a sweep is a result.** Record it.

## Residual limits

- The rotation null is not exact. At n = 400 with an AR(1) coefficient of
  0.97, it rejected 7.5% of true nulls at 5%, against 73.5% for the shuffle it
  replaced. The [null-calibration study](null-calibration-study.md) later
  showed that the excess is systematic: 9.0% (95% CI 8.5–9.6%) on 10,000
  replicas of that setting. It traced the excess to three causes: the
  exclusion band, the wrap seam, and drawing offsets with replacement when
  few are admissible. The non-wrapping truncated time shift held its size in
  every stationary cell but had little power with overlapping targets.
  The third cause is now fixed. When no more offsets are admissible than
  rotations requested, `circular_shift_rank_ic_test` uses each offset once
  instead of drawing with replacement, so its p-value can no longer fall
  below `1 / (K + 1)`. The band and the seam remain.
- The HAC p-value still over-rejects when signal and target are both nearly
  integrated (34% at 5% in the D6 setting; 38.3% on 10,000 replicas in the
  study). It is reported for reference only. `fwd_vol_rotation_pvalue` is far
  better calibrated (9.5% on the same replicas) but is not exact either.
- `src/drr_framework/modules.py` and `_spectral.py` were deliberately left
  alone. Three sealed studies pin their SHA-256 hashes, so any edit, even a
  harmless one, would invalidate those committed replays. A change to either
  file requires a disclosed new study.
