# DRR-EXT-HYD-002 | Stable acquisition cycles

Retrospective robustness analysis of [DRR-EXT-HYD-001](../hydraulic_holdout/REPORT.md). The stability caveat and original holdout scores were known when this analysis was designed. Both studies use the same UCI rig, configuration assignments and data collection.

## Findings

Adding DRR to the conventional model raised macro-F1 from **0.7945 to 0.9117** on 280 held-out stable cycles. The paired gain was **+0.1172** (95% configuration-cluster interval **+0.0431 to +0.2060**). Each of the 28 held-out configurations contributed 10 cycles, so the two weighting methods agree. The gain persisted after removing each test configuration in turn (+0.0910 to +0.1283). There were 1,118 training cycles across 116 configurations and 51 stable cycles excluded by the outer embargo.

| Physical-channel features | Macro-F1, both weights | Recall 100 | Recall 90 | Recall 80 | Recall 73 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Statistical | 0.3111 | 0.1286 | 0.2571 | 0.2286 | 0.6143 |
| Spectral | 0.8402 | 0.9429 | 0.6000 | 0.8857 | 0.9571 |
| Lag | 0.8251 | 0.9714 | 0.5857 | 0.8286 | 0.9286 |
| Combined conventional | 0.7945 | 0.8714 | 0.5286 | 0.8571 | 0.9429 |
| Conventional + DRR | 0.9117 | 0.9714 | 0.7286 | 0.9857 | 0.9714 |
| Depth only | 0.9713 | 1.0000 | 0.9286 | 1.0000 | 0.9571 |
| Rooting only | 0.5905 | 0.8000 | 0.4429 | 0.4143 | 0.7286 |
| Depth + rooting | 0.9710 | 1.0000 | 0.8857 | 1.0000 | 1.0000 |
| Conventional + depth | 0.9417 | 0.9857 | 0.8143 | 0.9857 | 0.9857 |
| Conventional + rooting | 0.7704 | 0.8571 | 0.4714 | 0.8286 | 0.9571 |
| Depth composite only | 0.9070 | 1.0000 | 0.8429 | 0.9286 | 0.8571 |
| Depth components only | 0.9533 | 1.0000 | 0.8714 | 1.0000 | 0.9429 |

Depth carried most of the observed improvement. Adding depth alone to the conventional model gained +0.1472 (95% interval +0.0587 to +0.2513). Adding rooting alone reduced its point estimate by 0.0241 (interval −0.0563 to +0.0022). Adding rooting to depth alone changed macro-F1 by −0.0003 (interval −0.0223 to +0.0250). Depth components alone outscored the composite alone. Adding the composite to those components gained +0.0180, with a lower interval endpoint of zero.

| Additional refits | Weight | Conventional | Conventional + DRR | Gain | Paired 95% interval |
| --- | --- | ---: | ---: | ---: | --- |
| Virtual channels included | Cycle | 0.8040 | 0.9225 | +0.1185 | +0.0450 to +0.2048 |
| Virtual channels included | Configuration | 0.8040 | 0.9225 | +0.1185 | +0.0450 to +0.2048 |
| Chronological suffix | Cycle | 0.7708 | 0.9755 | +0.2046 | +0.1265 to +0.3013 |
| Chronological suffix | Configuration | 0.7676 | 0.9747 | +0.2071 | +0.1284 to +0.3039 |
| Shuffled configuration labels | Cycle | 0.2360 | 0.2512 | +0.0152 | -0.0267 to +0.0506 |
| Shuffled configuration labels | Configuration | 0.2360 | 0.2512 | +0.0152 | -0.0267 to +0.0506 |

The chronological suffix contained 399 stable cycles from 39 configurations. The shuffled-label refit interval included zero. In 999 configuration-label permutations with fixed primary predictions, both arms exceeded all shuffled scores (upper-tail diagnostic 0.001 each). This tests label association under exchangeability, a different question from the paired incremental gain.

The stable-only result shows that the transient cycles are unnecessary for the observed advantage on this rig. It cannot quantify their contribution to the original score because both training and test composition changed. One rig, seven primary test configurations per valve setting, reused holdouts and possible longer-lived acquisition effects limit generalization. The intervals omit refitting and between-rig variation. Extra Trees samples a square-root number of predictors at each split, so feature ablations also change the learner's candidate pool. Independent validation would require fresh acquisition data.

## Verification

Two complete runs from the checksum-verified archive produced byte-identical features, predictions, tuning records, audits and results. A separate scorer checked all 5,278 prediction identities, both sets of scores and sensitivities, each bootstrap interval and each deletion estimate. The repository suite passed 815 tests with one skip. All eight reference safeguard tests and three new regression tests passed. [Runtime and replay hashes](validation.json).

## Design and replay

The input archive contains 2,205 cycles. The 756 potentially transient cycles all have valve setting 100. The 1,449 stable cycles cover all four settings in each of 36 cooler/pump/accumulator combinations. The full four-setting tuple defines a configuration. The model receives only the reference cycle-local signal descriptors. The stability flag selects rows.

Preparation checks the archive and all 20 members against the reference hashes, verifies the frozen split and regenerates it from the complete profile. It audits physical waveforms for duplicates and checks the full feature matrix against PR #108 before modeling. The runner intersects each saved role with the stable mask, including each of the four inner training and validation folds. Original cycle numbers govern the embargo. Membership, folds and embargoes are never recomputed on a compressed stable sequence.

Each arm gets a fresh 128-tree Extra Trees classifier, the same seed and two minimum-leaf candidates (1 and 4). Selection maximizes mean cycle-weighted validation macro-F1 across the four frozen folds. The primary comparison uses physical channels. The virtual-channel, chronological-suffix and shuffled-label refits follow the reference implementation.

Cycle weighting pools all test cycles. Configuration weighting gives each configuration one unit of total weight before calculating the four-class macro-F1 and recalls. Both estimands use the same predictions. The paired percentile intervals use 9,999 draws of whole configurations, stratified by valve label, with the same draws for every arm. Leave-one-configuration-out influence removes one test configuration at a time and rescores fixed predictions. Intervals are pointwise and conditional on this split and these fits. Depth comparisons are exploratory and have no multiplicity correction.

To reproduce from the repository root, use CPython 3.12.16 and the [reference scientific package versions](../hydraulic_holdout/requirements.lock). The archive and temporary feature cache stay outside the checkout.

```bash
python -m pip install -r experiments/hydraulic_holdout/requirements.lock
curl -fL 'https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip' -o /tmp/uci447.zip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=experiments/hydraulic_stable
python "$study/prepare.py" /tmp/uci447.zip /tmp/hyd002.npz
python "$study/benchmark.py" /tmp/hyd002.npz /tmp/hyd002-results
python "$study/check.py" /tmp/uci447.zip /tmp/hyd002-results
diff -qr "$study/expected" /tmp/hyd002-results
python -m unittest discover -s "$study" -v
python -m unittest discover -s experiments/hydraulic_holdout -v
```

Use a fresh results directory. [Predictions](expected/predictions.csv) contain original one-based cycle and configuration IDs for every arm. [Results](expected/results.json) include both confusion matrices, class sensitivities, intervals and every leave-one-out paired difference. [Tuning](expected/tuning.json) lists all fold scores and selected leaves. The [audit](expected/audit.json) reports exclusions and leakage checks.

Dataset credit: Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze, *Condition monitoring of hydraulic systems*, UCI Machine Learning Repository (CC BY 4.0). Derived predictions and summaries use the published archive. [Dataset DOI](https://doi.org/10.24432/C5CW21) · [Checksums and license](../hydraulic_holdout/provenance.json).
