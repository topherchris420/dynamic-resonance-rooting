# Whitened Rooting Design

## Intent

The owner asked for open-ended improvement of the repository, with the calls left to the builder. The project's own evidence names its weakest operator: directed rooting. `results/expected/rooting_calibration_study.md` shows that when every channel has AR(1) memory 0.9, the lagged-correlation test recovers a planted coupling-0.3 edge in only 38% of trials and reports the reverse edge in 15.5%. The README reports 105/400 false alarms on independent random walks, and the live lab warns that memory "makes dim_1 appear to lead". This change repairs the operator at its source, measures the repair under a protocol fixed before the confirmatory run, and shows it in the live lab.

## Goals

- Add a rooting statistic that keeps the existing surrogate test and family-wise correction but is not fooled by each signal's own rhythm and memory.
- Make it available everywhere the current statistic is: Python API, `drr-analyze`, the browser engine with parity tests, and the live lab.
- Publish a reproducible paired study, with decision rules and hypotheses fixed before the confirmatory seeds run, in the repository's existing artifact style.
- Report the result in the README and on the landing page, including any hypothesis that fails.

## Non-goals and anti-goals

- Do not change any default. `lagged_correlation` remains the default method in Python, the CLI and the CSV lab, so every committed artifact, quick-start output and frozen study replays unchanged. Changing the default is the owner's decision.
- Do not touch the private CSV lab page, which open PR #116 is editing.
- Do not present the study as evidence of field performance or causation. It is a synthetic, paired comparison of two statistics.
- Failure would be a statistic that wins on the pilot's own generator but loses calibration elsewhere. The study therefore covers nulls the pilot did not tune on (fractional Gaussian noise, GARCH, AR 0.97) and records every outcome.

## Approaches considered

The pilot (scratchpad, development seeds 7, 1000 and 20260925; 100–200 trials per cell) compared four statistics. All used 99 circular-shift surrogates and max-statistic correction.

| Statistic | Lab default false alarms | Memory AR 0.9 exact recovery | Lab pure-rhythm exact | Random-walk FWER | Weak-link power |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lagged correlation (current) | 14/100 | 37/100 | 95/100 | 53/200 | 25/100 |
| Dual prewhitening (each series by its own filter) | 0/100 | not run | 67/100 | not run | 14/100 |
| Gaussian transfer entropy (partial correlation given target history) | 0/100 | 53/100 | 56/100 | 10/200 | 16/100 |
| **Target-whitened lagged correlation** | 1/100 | 100/100 | 96/100 | 5/200 | 22/100 |

- **Dual prewhitening** discards the source's predictable variance, which the target also receives, so power falls.
- **Gaussian transfer entropy** removes reverse edges but smears the lag when the source is strongly autocorrelated, because adjacent source lags stay correlated after conditioning.
- **Target-whitened lagged correlation** applies the target's whitening filter to the target and to every candidate source. If `y = c·x(t−L) + u`, filtering both with any common linear filter `φ` preserves the relationship: `φy = c·(φx)(t−L) + φu`. Choosing `φ` to whiten the target makes `φu` nearly white, which is the generalized-least-squares (Cochrane–Orcutt) transformation. The null spread shrinks to that of white noise, and when testing the reverse direction the target's whitened series is its innovation sequence, which no past value of an exogenous driver can predict. That one choice removes memory-driven reverse edges, restores power under memory, and keeps lag resolution.

**Selected:** target-whitened lagged correlation, method id `whitened_correlation`.

A pilot variant that filtered circularly wrapped each series' end onto its start. On random walks that seam created a large simultaneous jump in every filtered column and raised false alarms to 34/200. The selected design filters linearly and drops the warm-up rows, so the observed statistic contains no seam.

## Design

### Whitening

For each column, demean and fit autoregressive models of order 0 to `p_max` with Burg's method, which always yields a stable filter, and choose the order by AIC, `n·ln σ²_p + 2p`, taking the lowest order on ties. The default cap is `p_max = max(1, min(⌊10·log₁₀ n⌋, ⌊(n − 1)/4⌋))`, the convention of R's `ar()` bounded for short records. A constant column gets order 0.

For each target `j` with filter `a_j`, the whitened block is `W_j[t, :] = Σ_l a_j[l] · X[t − l, :]` for `t ≥ P`, where `P` is the largest selected order. Every block therefore has the same `m = n − P` rows, and the same surrogate transform can be applied to all blocks.

### Statistic and inference

`score[i, j]` is the existing maximum over lags 1..`max_lag` of absolute lagged correlation, computed on block `W_j` between source column `i` and target column `j`. `effective_lag` is the arg-max.

Each surrogate draws one transform per variable and applies it to that variable's column in every block. This is equivalent to transforming the raw series before a circular filter. `circular_shift` uses the existing uniform offset sampler on `m` rows, `permutation` uses one permutation per variable, and `phase_randomization` multiplies each variable's Fourier coefficients by one set of random unit phases, keeping the zero-frequency and Nyquist bins. Raw and max-statistic adjusted p-values, candidate edges and significant edges follow the existing code paths unchanged. Surrogates are scored in batches, like the current lagged-correlation path.

Validation mirrors the circular-shift requirement on `m`: whitening must leave at least `n_variables · (max_lag + 1)` rows, otherwise a clear `ValueError` names the remedy.

### Result contract

`method` is `"whitened_correlation"`. A new `whitening` entry records `{"filter": "target_autoregressive", "estimator": "burg", "order_selection": "aic", "max_order", "orders", "coefficients", "rows_used"}`. All existing keys keep their meaning. The new keyword `whitening_max_order: Optional[int] = None` is ignored by the other methods.

### Surfaces

- **Python:** `RootingAnalyzer.analyze(method="whitened_correlation")`. `DynamicResonanceRooting` already forwards `rooting_method`; its docstrings name the new value.
- **CLI:** `drr-analyze --rooting-method {lagged_correlation,whitened_correlation}`, default `lagged_correlation`. The choice is recorded in provenance and `parameters.rooting_method`, and the report names the statistic and the whitening orders.
- **Browser engine:** `DRR.whiten(columns, maxOrder)` and `DRR.rooting(columns, {method: 'whitened_correlation'})`, with parity tests against Python for orders, coefficients, scores, lags and candidates. Surrogate draws keep the seeded JavaScript generator, so p-values agree in distribution.
- **Live lab:** every window is analyzed by both statistics on the same samples. The verdict panel shows both findings against the ground truth, a two-row tally compares recovered, missed and false-alarm counts, and a selector chooses which statistic draws the edge graph. A new **Long memory** preset (rhythm 0, so `dim_0` is red noise) demonstrates the reverse-edge failure and its repair. Preset notes describe what to watch for with each statistic.

### Study DRR-WR-001

`drr_framework.whitened_rooting` with `scripts/run_whitened_rooting_study.py` writes `results/expected/whitened_rooting_study.{json,md}`. The root seed `20261208` differs from every pilot seed. Each trial generates data once and runs both statistics with the same surrogate seed, so the comparison is paired. Shared settings: 512 samples, 99 circular-shift surrogates, alpha 0.05, max-statistic correction.

| Section | Design | Endpoints |
| --- | --- | --- |
| Size | 3 independent channels, lags 1–4, 400 trials each: white, AR(1) 0.5/0.9/0.97, fGn H 0.9/0.95, GARCH(1,1) 0.1/0.85, random walk | Any significant edge |
| Memory | Coupling 0.3 at lag 2, lags 1–4, 200 trials each: AR(1) 0/0.5/0.8/0.9/0.95 on every channel | Exact edge, edge at any lag, reverse edge, any other edge |
| Power | AR(1) 0.5, lag 2, lags 1–4, 200 trials each: coupling 0.1/0.15/0.2/0.3 | As memory |
| Lab | Python port of the landing-page generator, lags 1–6, 200 windows each: default, weak, none, rhythm, noisy, long memory | Exact edge, edge at any lag, false alarm (any other edge) |

Hypotheses, each with its rule fixed in the configuration before the run:

1. **H1** Whitened correlation is controlled (Wilson interval lower bound ≤ 0.05) on every stationary size process.
2. **H2** Whitened correlation is controlled on the random walk; lagged correlation is not.
3. **H3** At memory 0.8, 0.9 and 0.95, whitened correlation recovers the exact edge in more paired trials (exact McNemar, Holm across the three, adjusted p < 0.05).
4. **H4** At every memory level, whitened correlation's reverse-edge Wilson upper bound is below 0.05.
5. **H5** At coupling 0.1, 0.15 and 0.2, whitened correlation recovers the exact edge in more paired trials (McNemar, Holm, adjusted p < 0.05).
6. **H6** In the default, rhythm and long-memory lab presets, whitened correlation raises fewer false alarms (McNemar, Holm, adjusted p < 0.05).
7. **H7** In the weak lab preset, whitened correlation's exact recovery is not significantly lower (two-sided McNemar p ≥ 0.05, or whitened higher).

The artifact records every row, the trial indices of each event per statistic for prefix replay, the hypotheses next to their outcomes, a configuration hash and versions. Tests recompute each outcome from the rows and replay a prefix of committed rows exactly. The report states that a pilot on development seeds chose the statistic and the hypotheses.

### Documentation and site

- `docs/whitened-rooting.md`: the idea in plain words, the algorithm, the study and its outcomes, when to use the statistic and what it does not show, and the replay command.
- README: a row in **What the evidence says**, the CLI flag in **Analyze your own data**, and the API reference.
- Landing page: an evidence card, synced from the artifact by `scripts/sync_site_evidence.py`, comparing exact recovery and reverse edges across memory levels for both statistics.

## Validation

- Unit tests: Burg against a Yule–Walker/least-squares reference on long AR(2) series; AIC chooses order 0 on white noise and a small order on AR(2); filter stability; constant columns; short-record cap; the whitened stack's shape and alignment.
- Rooting tests: recovers a planted edge under AR(0.9) memory where lagged correlation fails on a fixed seed; no reverse edge; deterministic for a fixed seed; all three surrogate methods run; `whitening` metadata; validation errors; existing methods byte-identical (the committed calibration replay tests already enforce this).
- CLI test with `--rooting-method whitened_correlation`; browser parity tests; lab tests in the existing browser test style; study tests.
- Final gate: full pytest, Ruff, Black, mypy, compileall, `node --check` for touched scripts, `sync_site_evidence.py --check`, and a visual check of the landing page at desktop and mobile widths.

## Risks

- **Weak couplings in the lab generator.** The pilot showed a small power loss (25 vs 22 exact) where the target's noise is AR(0.5) but the source is red noise plus a rhythm. H7 tests whether that loss is significant, and the lab tally shows it to visitors.
- **Nonstationarity beyond a unit root.** Whitening by an autoregressive fit handles a random walk but not trends, breaks or volatility regimes. Documentation keeps the existing advice on differencing and stationarity.
- **Order selection on short records.** AIC can overfit small samples. The cap and the row-count validation bound this, and the result reports the selected orders.
- **Feedback loops.** When signals drive each other, a whitened target's innovations can be predicted by the other signal's past, which is a true lead–lag and is reported as such.
