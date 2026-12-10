# Can a forward record establish net alpha?

**DRR-PERP-ALPHA-001** · December 2026 · Holdout result: **Not supported**

The project's flagship forward test, [DRR-ALPHA-VAL-001](../alpha_validation/), began timestamping monthly industry forecasts for 2027–2031. This study first asks whether that record *can* show statistically significant alpha after costs, and finds that it almost certainly cannot. It then registers a redesigned test in which significance is attainable, tests a preregistered candidate on an untouched holdout, and builds a daily forward monitor. A [subsequent validity audit](forward_validity.md) found that the book lacks the downside guarantee needed for an anytime-valid claim.

The selected candidate lost money on the holdout. Adding the DRR lead–lag score to funding carry **reduced** net returns, and the reduction was significant. No candidate in the study is a credible route to significant forward alpha.

[Protocol](protocol.json) · [Amendments](amendments.md) · [Selection](selection.json) · [Holdout result](../../results/expected/perp_alpha/holdout.json) · [E-process calibration](eprocess_calibration.json) · [Power audit](val001_power.json)

## 1. The existing forward record cannot reach significance

The rehearsal's own alpha intervals give the residual volatility of each portfolio. Scaling that volatility to 60 months gives the smallest six-factor alpha that a forward record could detect with 80% power at one-sided 5%:

| DRR-ALPHA-VAL-001 portfolio | Residual volatility / yr | 60-month alpha SE | Minimum detectable alpha / yr | Power if true alpha is 2% / yr |
| --- | ---: | ---: | ---: | ---: |
| Adaptive (primary) | 10.2% | 4.6% | **11.4%** | **11%** |
| Ridge | 10.2% | 4.5% | 11.3% | 11% |
| Momentum | 11.4% | 5.1% | 12.7% | 11% |
| Equal weight | 4.0% | 1.8% | 4.4% | 30% |

A forward record of any length *T* years reaches significance only if its net information ratio is near 2.49 / √*T*: **1.11 for five years**. That threshold depends on the information ratio, not on sampling frequency. Industry momentum, the strongest signal in the rehearsal, had a mean rank IC of 0.03. No refinement of a 30-industry long-only monthly rotation is likely to reach it. The earned improvement has to come from the design: more independent bets per year, information that is days old rather than four months old, and a test that may be read as evidence accumulates.

## 2. The redesigned test

| | DRR-ALPHA-VAL-001 | DRR-PERP-ALPHA-001 |
| --- | --- | --- |
| Instruments | 30 French industry portfolios (not directly tradable) | The 30 most liquid Binance USD-M perpetuals each day, delisted contracts included |
| Information lag | 4 months (data publication) | 2 days (daily public archives) |
| Rebalance | Monthly | Daily, with exponentially smoothed targets |
| Book | Long-only top 6 | Long–short, ex-ante beta-neutral, 20% target volatility, gross ≤ 3 |
| Costs | 10 / 30 bps on turnover | 8 / 15 bps per unit traded (5 bps taker fee + spread and slippage), plus funding charged from the archive |
| Forward test | Fixed 60-month comparison | Daily diagnostic crossing; significance requires a justified loss bound |

**Signals** (each ranked across the universe and mapped onto [−1, 1]):

- **carry**: minus the mean daily premium index over the last 7 days. The premium index drives funding, and the provider archives it daily ([A1](amendments.md)).
- **momentum**: 28-day return.
- **drr**: DRR-ALPHA-VAL-001's whitened lead–lag peer score at a 2-day lag. Each target's Burg filter is applied to the target and its peers before the three strongest lag-2 correlations are combined.

The 14 candidates are every nonempty subset of the three components, each with smoothing rate κ = 0.5 or 0.2. The registered rule picks the highest validation (2023) net Sharpe ratio.

**Timing.** A target for holding day *h* uses bars and premium index through *h* − 2, trades at the open of *h* and pays the funding settled while held. Funding archives appear only monthly, so funding never enters a signal ([A3](amendments.md)). [Tests](../../tests/test_perp_alpha.py) rewrite data after a cutoff and require every earlier target and return to stay bit-identical. They also check that issuing forward records day by day, including across a missed day, reproduces the historical target path exactly.

## 3. An e-process for the forward record

The proposed forward test asks whether each day's conditional mean net return is at most zero. Its linear betting factors require a lower bound on every possible daily net return. The registered book assumes a 25% loss limit but does not enforce it. The forward grader therefore reports threshold crossings as diagnostics. A loss beyond 25% also identifies the first breach and suppresses any earlier claim. The [validity correction, proofs and power comparison](forward_validity.md) describe two designs for future studies. Factor alpha has its own registered test.

The original simulations used five years of daily returns at 20% annual volatility and 2,000 replications. These are historical crossing frequencies for the original statistic. The Student and GARCH models allow losses beyond the assumed limit.

| Daily returns | Diagnostic crossings within 5 years |
| --- | ---: |
| Zero mean, Student *t*(3) tails | 0.35% |
| Zero mean, GARCH(1,1) volatility clustering | 0.45% |
| Net Sharpe 0.5 | 5.8% |
| Net Sharpe 1.0 | 31.8% |
| Net Sharpe 1.5 | 73.4% |
| Net Sharpe 2.0 | 94.4% |

The holdout's worst day was −3.4%. That observation supplies no prospective bound on the next loss.

## 4. What the holdout found

Development (2020-07 to 2022-12) was used for implementation checks. Validation (2023) selected **carry + drr, κ = 0.2**, at a net Sharpe ratio of 0.98, ahead of carry alone at 0.96. Both selections, before and after the archive-gap fix of [A6](amendments.md), chose it. The holdout, 1,065 days from 2024-01-01 to 2026-11-30, was then run once.

| Selected book on the holdout | Base (8 bps) | Stress (15 bps) |
| --- | ---: | ---: |
| Net return / yr | **−2.3%** | −6.1% |
| Net Sharpe ratio | **−0.21** | −0.54 |
| Annual volatility | 11.2% | |
| Funding earned / yr | +6.3% | |
| Trading costs / yr | 4.3% | |
| Maximum drawdown | −16.0% | |
| MKT/SIZE/MOM alpha / yr [95% CI] | **−4.3% [−16.4%, +7.8%]**, one-sided *p* = 0.76 | |
| BTC-market alpha / yr [95% CI] | −2.6% [−14.9%, +9.6%] | |
| Chronological halves, net / yr | −1.8%, −2.9% | |
| E-process at the end (peak) | 0.83 (1.06) | |

**Gate: NOT SUPPORTED.** All three registered gates failed: positive alpha with *p* ≤ 0.05, positive stress-cost growth, and both halves positive.

**DRR contribution (H2).** Against carry alone at the same κ, adding the DRR score changed mean daily net return by **−2.0 bps** (95% block-bootstrap interval −3.8 to −0.2 bps; one-sided *p* for improvement 0.985). That is roughly −7% a year. The interval excludes zero on the harmful side. DRR alone lost 9.8% to 16.9% a year, with alpha intervals entirely below zero. Its fast-changing ranks made trading costs about half of the κ = 0.2 loss and three-quarters of the κ = 0.5 loss. Its positions also lost 5–6% a year before costs and funding.

**All candidates** (descriptive, base cost; the selected row in bold):

| Candidate | Development Sharpe | Validation Sharpe | Holdout Sharpe | Holdout net return / yr | Holdout 3-factor alpha / yr [95% CI] |
| --- | ---: | ---: | ---: | ---: | --- |
| carry κ=0.5 | 1.10 | 0.96 | 0.44 | +7.2% | +3.3% [−14.9%, +21.6%] |
| carry κ=0.2 | 1.03 | 0.91 | 0.35 | +5.0% | +1.7% [−14.0%, +17.4%] |
| momentum κ=0.5 | 1.32 | 0.18 | −0.12 | −2.0% | −8.1% [−20.8%, +4.7%] |
| momentum κ=0.2 | 1.11 | 0.11 | 0.12 | +1.8% | −4.2% [−17.1%, +8.7%] |
| drr κ=0.5 | −0.36 | −0.61 | −1.58 | −16.9% | −16.7% [−29.0%, −4.3%] |
| drr κ=0.2 | −0.34 | −0.06 | −1.61 | −9.8% | −9.6% [−16.2%, −2.9%] |
| carry+momentum κ=0.5 | 1.87 | 0.56 | 0.54 | +9.3% | +2.4% [−14.1%, +18.9%] |
| carry+momentum κ=0.2 | 1.62 | 0.40 | 0.60 | +9.4% | +2.6% [−12.3%, +17.5%] |
| carry+drr κ=0.5 | 1.05 | 0.74 | −0.42 | −5.8% | −8.0% [−23.0%, +7.1%] |
| **carry+drr κ=0.2** | 0.99 | 0.98 | **−0.21** | −2.3% | −4.3% [−16.4%, +7.8%] |
| momentum+drr κ=0.5 | 1.15 | 0.12 | −0.92 | −12.4% | −16.9% [−30.6%, −3.1%] |
| momentum+drr κ=0.2 | 1.02 | 0.25 | −0.48 | −5.6% | −10.1% [−21.2%, +1.1%] |
| carry+momentum+drr κ=0.5 | 1.63 | 0.39 | 0.12 | +1.8% | −3.8% [−19.3%, +11.7%] |
| carry+momentum+drr κ=0.2 | 1.49 | 0.45 | 0.23 | +3.1% | −2.3% [−15.4%, +10.9%] |

Over 2024–2026 the equal-weight universe returned −17.6% a year net of funding. The less liquid half trailed the more liquid half by 30.7% a year, and the momentum factor earned +26.3% a year. Even three years of daily data leave alpha intervals about ±15% a year wide.

## 5. Should anyone run the forward record?

Not for the selected book. Resampling its holdout returns gives a 0.0% chance of crossing within 60 months. A *post hoc* check of the best holdout book, carry + momentum κ = 0.2 (Sharpe 0.60), gives 3.8% at its observed mean and 0.55% at half of it ([post-hoc planning](posthoc_planning.json)). Choosing it now would reuse the holdout, so only a new forward record could test it, and that record would very likely end inconclusive.

The issuer and grader remain available for forward recordkeeping. `scripts/issue_perp_alpha.py issue` seals one day's target from archives through *h* − 2 and timestamps the payload digest with an RFC 3161 authority. Each record continues the smoothing state from the previous one. `grade` scores stored weights without reconstruction and reports the diagnostic crossing and validity status. No scheduled workflow or ledger branch has been created.

## Replay

Python 3.12 or 3.13 with the pinned numerical stack. The fetch downloads about 63,000 checksum-verified archives into a new directory.

```bash
python -m pip install -e ".[econometrics]" -c experiments/financial_holdout/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/fetch_perp_alpha_data.py --output-dir ./results/perp-alpha-2026-11 --through 2026-11-30
python scripts/run_perp_alpha.py select --data-dir ./results/perp-alpha-2026-11 --output-dir ./results/perp-select
python scripts/run_perp_alpha.py evaluate --data-dir ./results/perp-alpha-2026-11 --output-dir ./results/perp-holdout
python scripts/run_perp_alpha.py power
python scripts/run_perp_alpha.py calibrate
```

The registered vintage has bars digest `66dbd3f3…`, funding digest `6a46fc35…` and premium digest `824d5128…`, recorded in [selection.json](selection.json) with digests of the lists of source archives and their checksums. The provider can add or repair archives, so a later fetch may differ. Compare digests before comparing results.

## Limits

- **Researcher knowledge.** The researcher's training data extend to mid-2026 and include general knowledge of 2024–2026 crypto markets and of the carry, momentum and lead–lag literature. No candidate was run on holdout data before the selection was locked. The holdout is cleaner than a reused one, but only a forward record is blind.
- **One amendment followed a result.** [A6](amendments.md) fixed archive gaps after a first selection had been computed. The selected candidate did not change.
- **Execution.** Costs are modeled, not measured. Fills at the daily open, capacity, liquidation mechanics, exchange counterparty risk and auto-deleveraging are not modeled. Binance USD-M futures are not available to residents of some jurisdictions, including the United States.
- **Data.** Universe position-days without a funding record (ICP, TLM, BNX and TON, plus decaying smoothing tails) are charged zero funding. Their total holdout weight was 0.024 NAV-days. The final holdout day omits the funding event at 00:00 UTC on 2026-12-01, which lies in an unpublished monthly archive.
- **Scope.** Rank IC, decay and regime diagnostics from DRR-ALPHA-VAL-001 were not repeated. The study tests one book design. The archive has no point-in-time record of exchange outages.
