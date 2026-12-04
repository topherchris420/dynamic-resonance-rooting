# DRR-EXT-HYD-001 | Frozen private registration

**Question.** On previously unseen hydraulic operating configurations, does adding DRR features improve four-class valve-state classification by at least 0.02 absolute macro-F1 over combined conventional features? The scores concern complete 60-second cycles on the UCI rig. They do not measure time-to-failure, continuous valve delay or prospective detection.

## Authority and sequence

Christopher Woodyard approved the dataset, target, grouped split, seed, matched comparisons, leakage safeguards, controls and interpretation before implementation. The choices below fill in previously unspecified computational details. Protocol, code, package versions, archive and member digests, upstream source hashes and cycle-level split are frozen together before feature extraction, model fitting or score inspection. The split planner can read condition labels for stratification and coverage. The feature extractor receives no profile fields. Public studies on these data and their reported performance were known when designing this benchmark. No prior model or feature rankings were imported. The registration is private, recorded by a local Git commit and a digest communicated before execution. It does not carry a third-party registry timestamp.

Base: repository commit 11294d8f839320626e6d0663f84a219aec5f610e, the merge of [PR 106](https://github.com/topherchris420/dynamic-resonance-rooting/pull/106). The QBO [external evidence methodology](../../docs/external-evidence.md) provides the design precedent. Its outcomes and existing negative financial and lead–lag studies retain their original scope.

## Data, target and units

Use only the canonical UCI 447 ZIP, licensed CC BY 4.0. Retain every cycle, including transitions, subject to split-specific exclusions. Data credit: Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze, *Condition monitoring of hydraulic systems* (2015), UCI Machine Learning Repository, [DOI 10.24432/C5CW21](https://doi.org/10.24432/C5CW21). [License](https://creativecommons.org/licenses/by/4.0/). Derived materials here include split assignments, extracted descriptors, predictions and aggregate scores. No raw sensor files are redistributed. [Secondary dataset documentation](https://github.com/JonMuel/hydraulic-condition-monitoring/blob/main/data/README.md) and the [reported random-split inflation](https://github.com/JonMuel/hydraulic-condition-monitoring) motivate the leakage checks. The secondary results are not benchmark comparators.

Verify archive SHA-256, member inventory, every member SHA-256 and schema before analysis. The two separately retrieved publisher URLs and their checksums are in provenance.json. These are locally measured fingerprints. Require 2,205 finite rows in each of 17 matrices at its published native rate; require legal values in the five profile fields. Score the four severity ranks in order 100, 90, 80, 73. Fourteen physical channels enter the primary analysis. CE, CP and SE enter only the separately labeled virtual sensitivity.

## Split and integrity gates

Use seed 20261204. A configuration is (cooler, valve, pump, accumulator), ignoring stability, even when it recurs later. The contiguous runs of those settings are recorded independently. For each class select round(20% of configurations) without replacement. Of 1,024 seeded candidate subsets retain the first closest to 20% of its cycles; this balances classes by configuration and approximately by cycle count. Use no signal values or model predictions in assignment. Reserve every cycle of the selected configurations for the test. Remove from training any cycle immediately adjacent to any evaluation cycle. For development, make four stratified folds by shuffling the unique training configurations (equal units), then expand to cycles and reapply that embargo inside each fold. The frozen manifest enumerates every role, including excluded records. Require zero overlapping configurations or adjacent cycle pairs on every outer and inner fit. Require at least four distinct training configurations per class for four-fold selection and four test configurations per class for the uncertainty analysis; otherwise classify that comparison as inconclusive.

Audit all native physical-channel waveforms, across all cycles. A near duplicate must differ by at most 0.01 in each pressure (bar), flow (L/min) and temperature (°C) sample, 0.5 W in power and 0.001 mm/s in vibration. These are study-defined tolerances. Use 12 equal segment means per channel only as a necessary candidate filter; verify each candidate pointwise. Count exact duplicates separately. Any exact or near duplicate across a fit/evaluation boundary invalidates that comparison. Abort on a checksum, schema, nonfinite-feature, manifest or integrity mismatch. Fingerprints do not identify rig-wide drift or every kind of waveform similarity.

## Features and fitted learner

All transforms operate on a single cycle or independently on the rows of a matrix. The classifier sees no profile, label-derived group ID, order, stability flag, filename or split column. Use all registered features, no imputation, resampling of classes, feature selection, threshold fitting or data-fitted scaling. Constant descriptors may remain. The tree classifier uses training-fold class weights only.

| Arm | Registered predictors |
| --- | --- |
| Statistical | Native mean, population SD, minimum, maximum and median per channel. |
| Spectral | Native Welch density, 256-sample segments or shorter if needed. Exclude DC. Peak frequency, centroid, normalized entropy and four contiguous equal-bin band fractions. |
| Lag | Native autocorrelations at one sample, half a second (rounded to at least one sample), and one second, dropping repeated lags. Four cross-channel pairs below contribute zero-lag Pearson correlation, signed peak correlation and its signed lag, searching ±0.5 seconds in 0.1-second steps on the aligned signals. |
| Depth | Pinned DepthCalculator, full native-rate cycle, inferred target frequency, composite v2 and its four components. |
| Rooting | Pinned RootingAnalyzer, deterministic lagged correlation, positive lags 1–5 at 10 Hz, zero surrogates; both directions' score and effective lag for each registered pair. No inferential edge claim. |
| DRR only | Depth plus rooting. |
| Combined conventional | Statistical, spectral and lag together. This is the single primary comparator. |
| Combined plus DRR | All five families. This is the single primary candidate. |

Use PS1–PS2, PS2–FS1, EPS1–FS1 and FS1–FS2 for both cross-channel families. Downsample 100 Hz to 10 Hz separately within each cycle using scipy.signal.resample_poly, default Kaiser FIR and linear boundary extension. Leave native 10 Hz signals as measured. No interpolation of slow channels. Per-arm learner: 128 ExtraTrees, square-root feature sampling, class-balanced training weights, seed 20261204, one thread. Independently select minimum leaf size from [1, 4] by mean fixed-four-class macro-F1 over the same four development folds; ties go to 1. Refit on all eligible training cycles, then predict once. Equal tuning budgets need not yield the same selected leaf size. The registered learner and families bound the claim.

## Decision and uncertainty

One primary contrast: cycle-weighted macro-F1(augmented) minus macro-F1(combined). The four ranks receive equal weight in macro-F1. For the paired 95% percentile interval, sample whole held-out configurations with replacement within true rank, retaining class-specific configuration counts and every cycle in each draw; use identical draws for both arms, 9,999 replicates, seed 20261204, linear quantiles. This conditions on the selected split, fitted models, rig and rank strata. Replicates do not create additional independent configurations. Alpha 0.05; no multiple primary endpoints.

1. If integrity fails, invalidate the affected result. Insufficient support yields inconclusive.
2. Support requires delta ≥0.02 and a strictly positive interval lower bound.
3. An interval wholly below zero is evidence against an incremental benefit.
4. Otherwise, an upper bound strictly below 0.02 leaves the prespecified magnitude unsupported.
5. All remaining outcomes are inconclusive. Report the point estimate and interval regardless.

Report ordinal MAE in rank steps, quadratic weighted kappa, per-rank recall, confusion matrices and cycle predictions. Distinguish lack of evidence for the gain from lack of predictive signal.

## Prespecified secondary checks

- **Virtual channels.** Repeat the paired arms with CE/CP/SE added, using the same folds, learner and grid.
- **Chronology.** Use the final contiguous suffix beginning at the four-setting run boundary nearest to 80% of cycles. Drop all earlier occurrences of suffix configurations from training and apply the one-cycle embargo; select hyperparameters anew inside the remaining earlier data. This is retrospective sensitivity on the same dataset.
- **Group permutations.** On fixed primary predictions shuffle whole holdout configuration labels 999 times across groups, preserving the number of groups per class (cycle counts can vary). Report null median, central 95% range and the one-sided plus-one tail for each arm's macro-F1. This is a diagnostic for association, not a primary test of incremental value. Additionally refit both arms once on shuffled configuration labels, permuted independently in development and holdout with seed 20261206, scoring the permuted targets. Keep the original folds and budgets. This single negative-control refit is descriptive.
- **Reproducibility.** Replay from the raw ZIP in a separate process, fresh output directory and compare all five result artifacts byte-for-byte. Repeat execution verifies the one frozen scoring procedure; only the original run constitutes the registered evaluation. Preserve all arm results and control failures. Do not change frozen choices after seeing scores.
