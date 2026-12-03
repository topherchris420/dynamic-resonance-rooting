# Quant research post-mortem

**Christopher Woodyard, Vers3Dynamics** · December 2026

## What failed on the financial holdouts?

I tested whether adding DRR features improved delayed, daily BTCUSDT and ETHUSDT
return forecasts. The 2021–2022 selection period chose ridge regression with DRR.
On 1,096 dates in 2023–2025, its mean squared error was 0.00084385, compared with
0.00084450 for plain ridge, about a 0.08% improvement. The protocol required a
1% improvement against every baseline and evidence after Holm correction.
Positive simulated net returns could not clear those forecast gates.
[Registered design, purges and complete results](financial-holdout.md)

A separate experiment tested detection delay after a change in coupling.
On sign reversals the mean penalized delay was 207.79 observations for DRR
and 49.79 for signed correlation. The rooting fingerprint takes absolute
correlations, so a persistent reversal can leave its magnitude unchanged.
DRR detected abrupt disappearance and gradual weakening faster on average.
The overall claim failed, including the test of comparable false-alarm rates.
Only 2 of 531 eligible hourly market timestamps triggered DRR warnings,
below the registered minimum of 20 for estimating an association interval.
[Registered breakdown study and all comparisons](lead-lag-breakdown.md)

## Which transformation reduces spurious relationships between price-like paths?

The follow-up is an exploratory, paired simulation. I compared levels, a
64-term trailing fractional difference of order 0.5, and ordinary first
differences. All three used identical draws, 512 aligned endpoints, three
channels, lags 1–4, 99 circular shifts and a 5% family-wise threshold.
There were 400 paths per scenario. The two nulls have independent channels,
with Gaussian or GARCH(1,1) increments. The positive control adds a lag-2
relationship with coupling 0.3 to Gaussian increments before integrating them.

| Measure, count out of 400 (percent) | Raw levels | Fractional | First differences |
| --- | ---: | ---: | ---: |
| Any false edge, Gaussian walks | 105 (26.25%) | 55 (13.75%) | 23 (5.75%) |
| Any false edge, GARCH walks | 91 (22.75%) | 37 (9.25%) | 27 (6.75%) |
| Correct direction and lag, planted walks | 28 (7%) | 188 (47%) | 400 (100%) |
| Any other directed edge, planted walks | 109 (27.25%) | 71 (17.75%) | 2 (0.5%) |

The fractional filter attenuated the trend, but its finite weights retain
nonzero gain at zero frequency. The pointwise 95% Wilson intervals for its
null alarm rates were 10.72–17.47% and 6.79–12.49%, both above the nominal 5%.
For first differences the intervals were 3.86–8.48% and 4.68–9.64%.
In the positive control the planted relationship was in the increments, which
first differencing recovers by construction. A real market may have different
dynamics. [Counts, intervals, seeds and false-positive trial indices](../results/expected/walk_preprocessing.json)

**Research decision.** Keep first differences as the baseline for integrated
price-like paths. Allow fractional differencing as an explicit experimental
option. Freeze any order and width using development data before testing a new
market period. The registered holdouts answer their original questions, and
this follow-up measured synthetic detection performance only.

**Replay.** Use Python 3.12 with the [numerical pins](../experiments/financial_holdout/requirements.txt),
then run `python scripts/compare_walk_preprocessing.py > walk_preprocessing.json`.
The reference JSON records the interpreter and NumPy versions. Instructions for
using the filter on a CSV are in the [user guide](user-guide.md#analyze-a-csv).
