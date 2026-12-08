# Whitened correlation for directed rooting

**December 2026** · Study **DRR-WR-001** · Status: **preregistered, then run.**
The design, decision rules, seeds and trial counts were committed before the
confirmatory run. The configuration hash in the artifact (`ea3c6388e106…`) pins
them. Every number below comes from
[`results/expected/whitened_rooting_study.json`](../results/expected/whitened_rooting_study.json),
and the full tables are in
[`whitened_rooting_study.md`](../results/expected/whitened_rooting_study.md).
Lagged correlation stays the default everywhere.

## The problem

Rooting asks whether one signal's past lines up with another signal's present.
The default statistic, lagged correlation, takes the largest absolute
correlation between a source and the target's future over lags 1 to `max_lag`.
Circular-shift surrogates then decide whether that correlation is more than
chance.

Memory breaks this in two ways. First, smooth signals correlate with each
other's past by chance, so the surrogate threshold rises and real links are
missed. Second, a target driven by a smooth source inherits the source's
memory. The target's past then also lines up with the source's present, so the
reverse edge looks like a lead. The
[calibration study](../DRR_BENCHMARKS.md#memory-costs-power-and-adds-spurious-edges)
measured both effects. With AR(1) memory 0.9 on every channel, lagged
correlation recovered a planted coupling-0.3 edge at its true lag in 38.0% of
200 trials. It reported the reverse edge in 15.5%.

## The idea

Filter each target's own memory out before measuring lead–lag, with a filter
that keeps any real delayed link.

For each target, fit an autoregressive filter that turns the target into
nearly white innovations: the part of each new value that its own past cannot
predict. Apply that same filter to every candidate source, then run the usual
lagged-correlation search and surrogate test.

A common linear filter `φ` keeps a delayed relationship. If
`y(t) = c·x(t − L) + u(t)`, then `φy(t) = c·(φx)(t − L) + φu(t)`. Because `φ`
whitens the target, `φu` is nearly white, and chance correlations spread no
more than they would against white noise. When the reverse direction is
tested, the filtered target is the innovation sequence of a source that
nothing drives, and no other signal's past can predict it. So the reverse edge
that memory created disappears.

This is the generalized-least-squares, or Cochrane–Orcutt, transformation of
the regression of the target on the lagged source. Classical prewhitening for
transfer-function models (Box and Jenkins) applies the source's filter to both
series instead. The pilot tried filtering each series by its own model. That
discards the source's predictable variance, which the target also receives,
and it found 14 of 100 weak links against 25 for lagged correlation. The
exploratory [robustness benchmark](ROBUSTNESS_BENCHMARK.md)'s
`ar1_residual_correlation` baseline is the order-1, own-filter version.

## How it is computed

1. **Fit a filter per channel.** Demean each channel and fit autoregressive
   models of order 0 to `p_max` with Burg's method, which always gives a stable
   filter. Keep the order with the smallest AIC, `n·ln σ²_p + 2p`. Ties go to
   the lowest order, and a constant channel gets order 0. The default cap is
   `p_max = max(1, min(⌊10·log₁₀ n⌋, ⌊(n − 1)/4⌋))`: R's `ar()` default,
   bounded for short records. `whitening_max_order` changes it.
2. **Floor the variance.** Innovation variances are floored at 10⁻¹² of the
   channel's own variance. A deterministic channel, such as a pure sine, leaves
   only rounding error at every order above 2. Without the floor, AIC would
   choose among those orders by rounding error, which differs between machines
   and between Python and JavaScript.
3. **Filter by each target.** For each target `j`, filter every channel by
   `j`'s filter. Filtering is linear: it drops the first `P` rows, where `P` is
   the largest selected order, so every block has `m = n − P` rows and nothing
   wraps. A pilot variant that wrapped each series' end onto its start created
   a seam, and on random walks it raised false alarms to 34 of 200.
4. **Score.** Score source `i` against target `j` on block `j`, exactly as
   lagged correlation does: the largest absolute correlation over lags 1 to
   `max_lag`, with the arg-max as the lag.
5. **Test.** Each surrogate draws one transform per channel and applies it to
   that channel's column in every block. The transform is a circular shift on
   the `m` rows, a permutation, or a set of random Fourier phases. Raw and
   max-statistic adjusted p-values, candidate edges and significant edges then
   follow the existing code.
6. **Check the rows.** Whitening must leave at least `max_lag + 2` rows, and
   at least `n_variables·(max_lag + 1)` with circular-shift surrogates.
   Otherwise a `ValueError` names the remedy: fewer lags, a lower
   `whitening_max_order`, or a longer record.

The result is the usual rooting result with `method` set to
`"whitened_correlation"`. It has one more entry, `whitening`, which holds
`filter`, `estimator`, `order_selection`, `max_order`, `orders`, `coefficients`
and `rows_used`.

## Use it

In Python:

```python
from drr_framework import RootingAnalyzer

result = RootingAnalyzer().analyze(
    data,  # shape (n_samples, n_channels)
    max_lag=4,
    n_surrogates=99,
    random_state=0,
    method="whitened_correlation",
)
result["significant_edges"]
result["whitening"]["orders"]  # one autoregressive order per target channel
```

`DynamicResonanceRooting.analyze_system(..., rooting_method="whitened_correlation")`
passes the choice through and uses the default order cap.

Import `RootingAnalyzer` from `drr_framework`, as above.
`drr_framework.modules.RootingAnalyzer` is a frozen class that sealed studies
hash byte for byte: it predates this statistic and scores every method except
`"transfer_entropy"` as lagged correlation, reporting
`"method": "lagged_correlation"`.

From the command line, on the README's sample file:

```bash
drr-analyze data/raw/coupled_oscillator_sample.csv \
  --columns dim_0 dim_1 dim_2 --sampling-rate 200 \
  --time-column time_seconds --rooting-method whitened_correlation \
  --output-dir results/my-whitened-analysis
```

```text
Lead-lag statistic: whitened lagged correlation
Lead-lag edges passing the test at alpha = 0.05:
  dim_0 -> dim_1  lag 2 samples (0.01 s), adjusted p = 0.01
```

Lagged correlation finds the same edge on this file. The report names the
statistic and each target's autoregressive order. Here the orders are 28, 29
and 0: the two oscillating channels need long filters, and the noise channel
needs none. `analysis.json` records `rooting_method` with the other parameters.

In the browser engine,
[`assets/web-demo/drr-engine.js`](../assets/web-demo/drr-engine.js), call
`DRR.rooting(columns, { maxLag, nSurrogates, alpha, seed, method: 'whitened_correlation' })`.
`DRR.whiten(columns, maxOrder)` returns the filters alone. Parity tests hold
the orders, coefficients, scores, lags and candidate edges to the Python
values. Surrogates use the engine's own seeded generator, so its p-values
agree with Python's in distribution, not digit for digit. The
[live lab](https://dynamic-resonance-rooting.vercel.app/#lab) runs both
statistics on every window and tallies them side by side.

## The study

Each trial generates its data once and runs both statistics on it with the
same surrogate seed, so every comparison is paired. Shared settings: 512
samples, 99 circular-shift surrogates, α = 0.05, and max-statistic correction
over every ordered pair and lag.

A pilot on development seeds 7, 1000 and 20260925 chose the statistic and the
hypotheses. The confirmatory run uses root seed 20261208, which the pilot never
used.

| Section | Simulated data | Trials per row | Events |
| --- | --- | ---: | --- |
| Size | 3 independent channels: white noise, AR(1) 0.5, 0.9 and 0.97, fractional Gaussian noise (fGn) at H = 0.9 and 0.95, GARCH(1,1) noise, random walks; lags 1–4 | 400 | any significant edge |
| Memory | channel 0 drives channel 1 at lag 2 with coupling 0.3; channel 2 is a distractor; every channel has AR(1) memory 0, 0.5, 0.8, 0.9 or 0.95; lags 1–4 | 200 | the planted edge at its true lag, the reverse edge, the planted pair at any lag, any other edge |
| Power | as Memory with AR(1) 0.5 and coupling 0.1, 0.15, 0.2 or 0.3 | 200 | as Memory |
| Lab | a Python port of the landing page's generator, one row per preset; lags 1–6 | 200 | the planted edge at its true lag, and false alarms: any edge off the planted pair |

In the paired columns, b counts trials where only whitened correlation reports
the event, and c counts trials where only lagged correlation does. The exact
two-sided McNemar test asks whether those trials split evenly. A statistic is
*controlled* on a process when the Wilson 95% lower bound of its false-alarm
rate is at most 0.05, and *inflated* when that bound is above.

### False alarms on independent channels

| Process | False alarms, lagged | Verdict | False alarms, whitened | Verdict | b / c | McNemar p |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| White noise | 25/400 (0.043–0.091) | controlled | 20/400 (0.033–0.076) | controlled | 3 / 8 | 0.227 |
| AR(1) 0.50 | 25/400 (0.043–0.091) | controlled | 20/400 (0.033–0.076) | controlled | 15 / 20 | 0.500 |
| AR(1) 0.90 | 18/400 (0.029–0.070) | controlled | 16/400 (0.025–0.064) | controlled | 16 / 18 | 0.864 |
| AR(1) 0.97 | 29/400 (0.051–0.102) | inflated | 16/400 (0.025–0.064) | controlled | 16 / 29 | 0.072 |
| fGn H = 0.90 | 34/400 (0.061–0.116) | inflated | 17/400 (0.027–0.067) | controlled | 15 / 32 | 0.019 |
| fGn H = 0.95 | 27/400 (0.047–0.096) | controlled | 12/400 (0.017–0.052) | controlled | 10 / 25 | 0.017 |
| GARCH(1,1) α = 0.10, β = 0.85 | 26/400 (0.045–0.094) | controlled | 21/400 (0.035–0.079) | controlled | 6 / 11 | 0.332 |
| Random walk | 96/400 (0.201–0.284) | inflated | 27/400 (0.047–0.096) | controlled | 20 / 89 | 1.4e-11 |

Whitened correlation was controlled on every process, random walks included.
On random walks, lagged correlation raised a false alarm in 96 of 400 systems.

### A planted edge as memory grows

| Channel memory | Exact edge, lagged | Exact edge, whitened | b / c | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| AR(1) 0.00 | 200/200 (0.981–1.000) | 200/200 (0.981–1.000) | 0 / 0 | 1.000 |
| AR(1) 0.50 | 197/200 (0.957–0.995) | 200/200 (0.981–1.000) | 3 / 0 | 0.250 |
| AR(1) 0.80 | 127/200 (0.566–0.699) | 200/200 (0.981–1.000) | 73 / 0 | 2.1e-22 |
| AR(1) 0.90 | 76/200 (0.316–0.449) | 200/200 (0.981–1.000) | 124 / 0 | 9.4e-38 |
| AR(1) 0.95 | 39/200 (0.146–0.255) | 200/200 (0.981–1.000) | 161 / 0 | 6.8e-49 |

| Channel memory | Reverse edge, lagged | Reverse edge, whitened | b / c | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| AR(1) 0.00 | 0/200 (0.000–0.019) | 0/200 (0.000–0.019) | 0 / 0 | 1.000 |
| AR(1) 0.50 | 1/200 (0.001–0.028) | 0/200 (0.000–0.019) | 0 / 1 | 1.000 |
| AR(1) 0.80 | 20/200 (0.066–0.149) | 0/200 (0.000–0.019) | 0 / 20 | 1.9e-06 |
| AR(1) 0.90 | 24/200 (0.082–0.172) | 0/200 (0.000–0.019) | 0 / 24 | 1.2e-07 |
| AR(1) 0.95 | 24/200 (0.082–0.172) | 0/200 (0.000–0.019) | 0 / 24 | 1.2e-07 |

Whitened correlation recovered the planted edge at its true lag in all 1,000
trials and never reported the reverse edge. Lagged correlation's recovery fell
to 39 of 200 at memory 0.95, and it reported the reverse edge in up to 24 of
200.

### A planted edge as the link weakens

| Planted edge | Exact edge, lagged | Exact edge, whitened | b / c | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| Coupling 0.10 | 25/200 (0.086–0.178) | 34/200 (0.124–0.228) | 17 / 8 | 0.108 |
| Coupling 0.15 | 68/200 (0.278–0.408) | 114/200 (0.501–0.637) | 57 / 11 | 1.3e-08 |
| Coupling 0.20 | 146/200 (0.665–0.787) | 180/200 (0.851–0.934) | 37 / 3 | 1.9e-08 |
| Coupling 0.30 | 196/200 (0.950–0.992) | 200/200 (0.981–1.000) | 4 / 0 | 0.125 |

### The landing page's lab presets

| Preset | Exact edge, lagged | Exact edge, whitened | b / c | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| Default | 200/200 (0.981–1.000) | 200/200 (0.981–1.000) | 0 / 0 | 1.000 |
| Weak link | 43/200 (0.164–0.277) | 37/200 (0.137–0.245) | 12 / 18 | 0.362 |
| Pure rhythm | 191/200 (0.917–0.976) | 193/200 (0.930–0.983) | 7 / 5 | 0.774 |
| Noisy sensor | 200/200 (0.981–1.000) | 200/200 (0.981–1.000) | 0 / 0 | 1.000 |
| Long memory | 200/200 (0.981–1.000) | 200/200 (0.981–1.000) | 0 / 0 | 1.000 |

| Preset | False alarms, lagged | False alarms, whitened | b / c | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| Default | 17/200 (0.054–0.132) | 0/200 (0.000–0.019) | 0 / 17 | 1.5e-05 |
| Weak link | 6/200 (0.014–0.064) | 4/200 (0.008–0.050) | 4 / 6 | 0.754 |
| Cut the link | 15/200 (0.046–0.120) | 16/200 (0.050–0.126) | 12 / 11 | 1.000 |
| Pure rhythm | 34/200 (0.124–0.228) | 0/200 (0.000–0.019) | 0 / 34 | 1.2e-10 |
| Noisy sensor | 0/200 (0.000–0.019) | 0/200 (0.000–0.019) | 0 / 0 | 1.000 |
| Long memory | 47/200 (0.182–0.298) | 0/200 (0.000–0.019) | 0 / 47 | 1.4e-14 |

## Hypotheses

Each hypothesis and its rule were fixed in the configuration before the run.
Paired differences are Holm-adjusted across the rows that a hypothesis names.

| Id | Hypothesis | What happened | Outcome |
| --- | --- | --- | --- |
| H1 | Whitened correlation is controlled on every stationary null process | Wilson lower bounds 0.017–0.035 on all seven | **supported** |
| H2 | Whitened correlation is controlled on random walks; lagged correlation is not | 27/400 (lower bound 0.047) against 96/400 (lower bound 0.201) | **supported** |
| H3 | At memory 0.8, 0.9 and 0.95, whitened correlation recovers the planted edge in more paired trials | b = 73, 124 and 161 against c = 0; adjusted p ≤ 2.1e-22 | **supported** |
| H4 | At every memory level, whitened correlation's reverse-edge rate has a Wilson upper bound below 0.05 | 0/200 at every level, upper bound 0.019 | **supported** |
| H5 | With memory 0.5 and coupling 0.1, 0.15 and 0.2, whitened correlation recovers the planted edge in more paired trials | Held at 0.15 and 0.20 (adjusted p 3.8e-08 and 3.9e-08), not at 0.10: b = 17, c = 8, adjusted p = 0.108 | **not supported** |
| H6 | In the Default, Pure rhythm and Long memory presets, whitened correlation raises fewer false alarms | 0 against 17, 34 and 47 of 200; adjusted p ≤ 1.5e-05 | **supported** |
| H7 | In the Weak link preset, whitened correlation's recovery is not significantly lower | 37 against 43 of 200; b = 12, c = 18, p = 0.362 | **supported** |

6 of 7 hypotheses were supported.

## What failed, and what remains open

- **H5 failed at the weakest link.** At coupling 0.10, whitened correlation
  recovered 34 of 200 edges and lagged correlation 25. Only 25 trials
  disagreed, 17 to 8, and the Holm-adjusted p of 0.108 is above 0.05. The
  hypothesis named three couplings and needed all three. With memory of only
  0.5 there is little memory to remove, so the gain is small where power is
  lowest.
- **Random walks stay above 5%.** Whitened correlation raised 27 false alarms
  in 400 random-walk systems: 6.8%, Wilson interval 4.7–9.6%. That meets the
  preregistered rule, but it is no reason to skip differencing a trending
  series.
- **With the lab's link cut, both statistics run near 8%.** Lagged correlation
  reported an edge in 15 of 200 windows and whitened correlation in 16 (Wilson
  4.6–12.0% and 5.0–12.6%). That generator's source carries a 7 Hz rhythm and
  its distractor an 11 Hz tone. We have not found the cause of the excess.
- **Weak links in the lab.** In the Weak link preset, whitened correlation
  recovered 37 of 200 edges and lagged correlation 43. H7 asked only that the
  loss not be significant, and it was not, but it points the same way as the
  pilot (22 against 25 of 100). A likely reason, not tested: the target's filter
  damps the source's slow and rhythmic power more than the target's own noise,
  so the planted link loses part of its share.
- **Lagged correlation was inflated on two stationary processes in this run.**
  It raised 29 false alarms in 400 at AR(1) 0.97 (Wilson 5.1–10.2%) and 34 in
  400 at fGn H = 0.90 (6.1–11.6%). With the same settings and another seed, the
  calibration study measured 25 in 400 at AR(1) 0.97. The dependent-noise study
  measured 21 and 24 in 400 at H = 0.85 and 0.95. *Exploratory, not
  preregistered:* pooling the two AR(1) 0.97 rows gives 54 in 800, 6.8% (Wilson
  5.2–8.7%).

## When to use it

- Your channels have strong memory or rhythm, and lagged correlation reports an
  edge in both directions or misses a link you expect.
- You want a lead–lag test whose false-alarm rate depends less on each
  channel's own autocorrelation.

Keep lagged correlation, the default, when you compare with earlier DRR results
or committed artifacts. On channels close to white noise the two statistics
agree, as the first rows of the tables above show.

## What it does not show

- **No causation, no field data.** The study compares two statistics on
  simulated channels with a known truth. It is not evidence of causation or of
  performance on field data.
- **Linear memory only.** Whitening handles linear memory, including a unit
  root. It does not handle trends, breaks or volatility regimes. Difference or
  detrend such series first, as with lagged correlation.
- **Feedback.** When two signals drive each other, the other signal's past can
  predict a whitened target's innovations. That is a real lead–lag, and it is
  reported in both directions.
- **Linear dependence only.** Both statistics measure linear correlation, so
  nonlinear dependence can go unseen.
- **Long filters cost rows.** AIC can choose long filters on oscillating
  channels: orders 28 and 29 on the sample file above. On a short record, lower
  `whitening_max_order` if the row check fails.
- **The default is unchanged.** Changing it is the maintainers' decision.
  `lagged_correlation` stays the default in the Python API, `drr-analyze`, the
  CSV lab and every committed artifact, so those artifacts replay unchanged.

## Replay

```bash
python scripts/run_whitened_rooting_study.py --output-dir results/expected --workers 4
```

The artifact does not depend on `--workers`. For a quick look, write
`--trials-scale 0.05` into another directory.
`python -m pytest tests/test_whitened_rooting_study.py` recomputes every
outcome from the committed rows and reruns a prefix of the committed rows
exactly. The design document is
[`docs/superpowers/specs/2026-12-08-whitened-rooting-design.md`](superpowers/specs/2026-12-08-whitened-rooting-design.md).
