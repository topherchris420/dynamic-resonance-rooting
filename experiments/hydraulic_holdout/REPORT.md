# DRR-EXT-HYD-001 hydraulic benchmark

**Private review | December 4, 2026 | Supported.** On 497 held-out cycles from 28 previously unseen operating configurations, adding DRR changed macro-F1 from 0.7974 to 0.8972. The absolute change was **+0.0999**, with a paired configuration-bootstrap 95% interval of **[+0.0309, +0.1835]**. The registered support rule required a gain of at least +0.0200 and a lower bound above zero. The combined conventional model misclassified 61 of 497 cycles; the augmented model misclassified 34.

## Primary holdout

All eight arms used the same development folds, two-candidate tuning budget, 128-tree learner and test cycles. MAE is the mean absolute error in valve severity ranks. Recall columns follow the published valve labels.

| Feature set | Features | Selected min. leaf | Macro-F1 | Rank MAE | Quadratic kappa | Recall 100 | Recall 90 | Recall 80 | Recall 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Statistical | 70 | 1 | 0.4152 | 0.4487 | 0.7767 | 0.8153 | 0.2143 | 0.1429 | 0.4714 |
| Spectral | 98 | 1 | 0.8552 | 0.0926 | 0.9643 | 0.9861 | 0.5143 | 0.9143 | 0.9714 |
| Lag | 44 | 1 | 0.8175 | 0.1147 | 0.9519 | 0.9895 | 0.5286 | 0.8000 | 0.9286 |
| Depth only | 70 | 1 | 0.9588 | 0.0262 | 0.9895 | 1.0000 | 0.9143 | 0.9857 | 0.9143 |
| Rooting only | 16 | 1 | 0.4897 | 0.8109 | 0.3725 | 0.5958 | 0.4143 | 0.4000 | 0.6857 |
| DRR only | 86 | 1 | 0.9712 | 0.0201 | 0.9921 | 1.0000 | 0.8571 | 1.0000 | 1.0000 |
| Combined conventional | 212 | 1 | 0.7974 | 0.1227 | 0.9519 | 0.9791 | 0.4571 | 0.8143 | 0.9429 |
| Combined conventional + DRR | 298 | 1 | 0.8972 | 0.0684 | 0.9730 | 1.0000 | 0.6000 | 0.9857 | 0.9286 |

The highest single conventional score was 0.8552 for spectral features. DRR-only scored 0.9712, depth-only 0.9588 and rooting-only 0.4897. These descriptive ablations point to the depth descriptors as the more informative DRR family for this task. Adding conventional features to the DRR-only model yielded a lower observed score. Only the comparison between the two combined arms carried the registered decision rule.

The augmented model recovered 42 of 70 small-lag cycles and 69 of 70 severe-lag cycles, compared with 32 and 57 for the combined conventional model. Near-failure recall slipped from 66/70 to 65/70. The held-out class counts were 287, 70, 70 and 70 cycles, with seven configurations in each rank. The primary analysis used 1,643 training cycles from 116 other configurations. The one-cycle temporal embargo excluded 65 cycles.

## Sensitivity and controls

| Prespecified comparison | Cycles / configurations | Combined F1 | Combined + DRR F1 | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| With three virtual channels | 497 / 28 | 0.8011 | 0.9288 | +0.1277 | [+0.0598, +0.2299] |
| Chronological suffix | 438 / 39 | 0.7365 | 0.9587 | +0.2221 | [+0.1319, +0.3242] |
| Group-shuffled labels, refit | 497 / 28 | 0.2816 | 0.2554 | -0.0262 | [-0.0659, +0.0297] |

The virtual sensitivity adds CE, CP and SE. The chronological test uses cycles 1,768–2,205, with recurring configurations removed from its earlier training data. The shuffled refit predicts independently permuted configuration labels in the two partitions. It provides a single negative control.

In 999 additional whole-configuration shuffles of the holdout labels, fixed predictions had median macro-F1 0.1941 for the conventional arm and 0.1913 for the augmented arm. The respective upper-tail permutation diagnostics for association were 0.0010 and 0.0010. Operating regimes may differ in ways that limit group exchangeability. These diagnostic probabilities do not test the registered incremental gain.

## Integrity and provenance

- Upstream DRR commit `11294d8f839320626e6d0663f84a219aec5f610e` is the merge of [PR 106](https://github.com/topherchris420/dynamic-resonance-rooting/pull/106). All 431 tracked upstream files matched their Git blobs. All proposed repository additions are under `experiments/hydraulic_holdout/`.
- Local freeze commit `0f6e75c62c8e4663cec7cb729ba2da1febb7f799` precedes scoring. Its SHA-256 manifest is `1a0d1c5d9f844e4a54ae8eb65c01165af9b37c57d1322265b16d102a9f1147d9`. This freeze was communicated before execution; it has no independent registry timestamp.
- UCI's current and legacy URLs returned the same 76,601,704 bytes. Archive SHA-256 is `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`. The archive inventory and SHA-256 values of all 20 members matched on both downloads. These locally computed pins establish replay identity; both sources have the same publisher.
- The archive contained 2,205 cycles, 17 sensor matrices, 194 contiguous runs and 144 distinct four-setting configurations. Both outer and all eight inner splits passed the configuration, temporal and duplicate checks. The complete physical waveform audit found zero exact or near duplicates under the frozen pointwise tolerances.
- Data credit: Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze (2015), *Condition monitoring of hydraulic systems*. UCI labels this dataset CC BY 4.0. The review package contains derived data and code. [Dataset and license](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) · [DOI](https://doi.org/10.24432/C5CW21). The separate [published case study](https://github.com/JonMuel/hydraulic-condition-monitoring) motivated grouping; it used a different split, features and classifier.

## Validation and deviations

Eight new safeguard tests passed before scoring. The benchmark replayed from a detached checkout of the frozen commit using the separately downloaded UCI ZIP. All five artifacts matched byte for byte, including the feature-matrix digest, tuning scores and predictions. An independent scorer checked all 6,840 prediction rows against their expected split, recomputed the reported point metrics with scikit-learn, and reproduced all paired confidence intervals using configuration multiplicities. The six prior registered-study/calibration test modules passed all 92 tests.

The full repository suite passed 811 tests and skipped the optional live TypeSafe test, which requires an API key. An initial collection attempt lacked NetworkX; a subsequent trial used an incompatible optional Contingency version and failed 16 tests. Installing the repository's reviewed Contingency 0.2.3 dependency resolved all 16. These changes were confined to the regression-test environment. The eight new safeguard tests, both complete paired replays and the independent scorer also passed. The second replay used a newly installed virtual environment with the six scientific packages in requirements.lock.

The approved outline left the classifier, grid, exact feature descriptors, numerical duplicate tolerance, bootstrap count and embargo width open. The private preregistration fixes those choices before holdout scoring. The four physical settings define the groups. Ignoring the stability flag for grouping keeps occurrences of the same physical configuration together. The result is a 22.5% cycle holdout and a 19.4% configuration holdout. No post-score adjustment was made to the method, eligibility, predictions or decision rule. The independent reader, result narrative and replay receipts were added after the freeze.

## Limits of the claim

One rig supplied every cycle. Only seven held-out configurations represent each valve rank, and a single optimal-state configuration contributes 221 of the 497 test cycles (44.5%). The loss and macro-F1 pool cycles within rank; the paired bootstrap resamples configurations within rank and retains all their cycles. Its interval conditions on the fixed split and fitted models. It does not capture refitting variation, between-rig variation or acquisition drift. The tree learner samples a square-root-sized subset of predictors at each split, so changing the input dimension also changes the absolute number of candidate predictors. The comparison measures the whole registered feature-and-learner combination.

The one-cycle embargo limits immediate temporal leakage. Longer-lived rig state can still connect different configurations. The features describe complete 60-second measurements. The valve labels are ordered condition settings, not measured latency in milliseconds. A lag or rooting feature cannot establish causal influence. The conclusion applies to this classifier, these DRR depth and rooting descriptors and this comparison.

## Review contents

The ZIP includes the frozen protocol and implementation, archive and member checksums, complete split assignments, per-fold tuning scores, all per-cycle predictions, every confusion matrix, control results, tests, replay checksums and a private two-commit Git bundle. The separate README gives executable replay commands. All earlier studies retain their published results.
