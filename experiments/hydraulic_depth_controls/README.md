# Why did resonance depth score 0.9713 on the UCI hydraulic rig?

**Retrospective sensitivity analysis.** This follows [DRR-EXT-HYD-002 (#110)](../hydraulic_stable/README.md), not a new independent validation. Neither published study nor its frozen split was changed. Both holdouts are from the same rig and had been inspected before this study. The run uses the original 1,449 stable cycles, membership and exclusions; it does not create new test partitions.

## Design

The reference Extra Trees fits had 212 conventional, 298 augmented and 70 depth columns. Their square-root rule asked for 14, 17 and 8 nominal candidates per node. Relative to the column pool these are about 6.6%, 5.7% and 11.4%, respectively. Equal nominal budgets isolate the nominal setting but **do not** match the share of columns seen or the number of useful and redundant predictors. The paired 70-column comparisons address both nominal budget and pool size. As in [scikit-learn's Extra Trees documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html), a tree may examine more than the nominal maximum if it needs to find a valid split.

- **Features.** Use physical sensors only. Replay the three reference arms. Compare the full conventional, augmented and depth pools, conventional narrowed to 70, strengthened spectra at full size and narrowed to 70, and a 70-column cycle-shape comparator. Rank columns on the fit portion of *each* inner fold, and reselect on outer training before testing. The rank statistic is between-class sum of squares divided by total sum of squares (monotone with one-way ANOVA F for nonconstant columns). It is a selection heuristic, not a significance test. No labels, stability flags, configuration, dates, cycle order or other operating metadata enter the feature matrix.
- **Stronger spectral comparator.** Retain the original spectral columns and add higher-resolution native-rate Welch estimates using 15-second segments, 60-second Hann periodograms, and four independent 15-second quarter-cycle periodograms. Add total log power, peak/centroid/median frequencies, concentration near the dominant bin, long-Welch entropy and fractions in absolute bands within each sensor's sampling support. The quarter summaries retain within-cycle order. These descriptors use neither DRR scores nor cross-cycle data. See [SciPy's Welch definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).
- **Shape comparator.** Add within-cycle mean offsets and standard deviations in twelve consecutive five-second bins to the original conventional pool, then select 70. This is a check for a conventional cycle-aligned explanation, not a pure frequency baseline. It relies on comparable cycle alignment.
- **Models.** On the primary frozen split, try nominal Extra Trees budgets 8, 14 and 17 for every main pool, using the exact historical seed, 128 trees and minimum leaf sizes 1 and 4. Also fit class-balanced scaled logistic regression (C=0.1, 1) and scaled RBF SVM (C=1, 10; gamma=scale). Each learner has two choices; maximize the mean of the four frozen inner-fold macro-F1 values, ties going to the first option. Scaling is fit on training rows only. The chronological frozen suffix is a same-rig sensitivity at budget 8 and with RBF, not an independent cohort.
- **Depth diagnostics.** At budget 8, compare composite alone, components alone, leave-one-component-out (also remove the composite to keep the omitted information out), and pressure/flow/other sensor subsets and depth without pressure. The score is a deterministic within-cycle summary of spectral concentration, quarter-to-full-window frequency persistence, phase coherence relative to a dominant frequency, and envelope stability. A feature ablation shows predictive dependence of a fitted pipeline, not a physical effect; correlated descriptors can substitute and subset sizes differ.
- **Audit and metrics.** Check the full source archive and member hashes, the pinned reference files, original split hash and regenerated membership, native-waveform duplicates, raw cycle-index embargoes, and exact reference feature bytes. Reject configurations crossing either outer or inner boundaries and folds escaping outer training. Score all four valve labels (100, 90, 80, 73). Report pooled cycle and equal-configuration weighted macro-F1 and recall, and paired 9,999-draw configuration bootstrap intervals (same draws across arms, stratified by class). Intervals are descriptive, pointwise and conditional on fixed predictions, not corrections for selection or multiplicity. The primary split has 280 cycles and 28 configurations; the chronological split has 399 cycles and 39 configurations. The acquisition cohort, rig and feature choices still limit inference.

## Results
The three historical fits replayed at **0.7945, 0.9117 and 0.9713** for conventional, augmented and depth, respectively. In the primary split, every configuration contains ten cycles, so cycle and equal-configuration points coincide. The rows below report all primary fits; the full chronological results and both sets of weights are in the machine-readable output.
| Primary feature pool | Columns used | Trees: 8 | Trees: 14 | Trees: 17 | Logistic | RBF SVM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original conventional (all) | 212 | 0.7279 | 0.7945 | 0.7933 | 0.9365 | 0.8709 |
| Original conventional (70 selected) | 70 | 0.9528 | 0.9604 | 0.9676 | 0.9785 | 0.9602 |
| Conventional + DRR (all) | 298 | 0.8036 | 0.9167 | 0.9117 | 0.8958 | 0.8918 |
| Depth (all 70) | 70 | 0.9713 | 0.9822 | 0.9856 | 0.8998 | 0.8991 |
| Strengthened spectra (all) | 624 | 0.7968 | 0.8288 | 0.8441 | 0.9075 | 0.7641 |
| Strengthened spectra (70 selected) | 70 | 0.9892 | 0.9856 | 0.9856 | 0.9820 | 0.9820 |
| Cycle shape + conventional (70 selected) | 70 | 0.9856 | 0.9892 | 0.9892 | 0.9929 | 0.9380 |

### What explains the result?

**The square-root budget alone is not the explanation.** With equal nominal budgets, depth still beat the untouched 212-column conventional pool at 8, 14 and 17. But narrowing the conventional pool *with training-only selection* lifted its score from **0.7279 to 0.9528** at budget 8. That shrank the observed gap to depth from 0.2434 to 0.0185 at the same nominal budget. For the 70-column conventional control versus depth, the paired difference was **-0.0185 (95% interval -0.0755 to +0.0289)**. This contrast changes both the dimension and the signal content, so it does not isolate dimensionality alone.

**Strong matched spectra and cycle shape can match or beat depth on this holdout.** At the original depth budget of 8, the 70-column enriched spectral baseline scored **0.9892**, versus **0.9713** for depth. The paired difference was **+0.0179 (95% interval +0.0000 to +0.0429)**. The best observed cycle-shape logistic score was **0.9929**; its contrast to depth logistic was **+0.0930 (95% interval +0.0431 to +0.1536)**. Depth itself scored only **0.8998** with logistic and **0.8991** with RBF. The strong selected spectral pool did much better than the full one. This is consistent with a compact representation of waveform information suiting the forest; it is not evidence that DRR uniquely captured it. Do not choose a model for deployment by ranking these reused test scores.

### Depth diagnostics at budget 8

| Depth variant | Columns | Primary macro-F1 | Difference vs all depth (95% paired interval) |
| --- | ---: | ---: | --- |
| Depth component scores only | 56 | 0.9603 | -0.0110 (95% interval -0.0270 to +0.0036) |
| Depth composites only | 14 | 0.9393 | -0.0320 (95% interval -0.0669 to -0.0071) |
| Remove spectral concentration and composite | 42 | 0.9201 | -0.0512 (95% interval -0.0985 to -0.0143) |
| Remove persistence and composite | 42 | 0.9609 | -0.0104 (95% interval -0.0432 to +0.0075) |
| Remove phase coherence and composite | 42 | 0.9642 | -0.0071 (95% interval -0.0183 to +0.0039) |
| Remove amplitude stability and composite | 42 | 0.9783 | +0.0070 (95% interval -0.0073 to +0.0322) |
| Pressure-channel depth only | 30 | 0.9858 | +0.0145 (95% interval +0.0000 to +0.0302) |
| Flow-channel depth only | 10 | 0.7787 | -0.1926 (95% interval -0.2617 to -0.1276) |
| Other physical-channel depth only | 30 | 0.7900 | -0.1813 (95% interval -0.3026 to -0.0772) |
| Depth without pressure channels | 40 | 0.8511 | -0.1202 (95% interval -0.2021 to -0.0484) |

Read the component deletions against **components only**, not just all depth: in each deletion the composite is also excluded to keep the removed component out of the predictors. With fixed budget 8, pressure features retained most of the predictive signal, and deleting spectral concentration produced the lowest score among the four component deletions. Those are clues about the useful representation on this rig, not proof of a unique component or mechanism.

### Chronological suffix

| Feature pool | Trees: 8 | RBF SVM |
| --- | ---: | ---: |
| Original conventional (all) | 0.6670 | 0.7240 |
| Original conventional (70 selected) | 0.9550 | 0.8154 |
| Conventional + DRR (all) | 0.8704 | 0.8467 |
| Depth (all 70) | 0.9975 | 0.9235 |
| Strengthened spectra (all) | 0.8595 | 0.6601 |
| Strengthened spectra (70 selected) | 1.0000 | 0.9664 |
| Cycle shape + conventional (70 selected) | 1.0000 | 0.9974 |

Equal-configuration weighting on the chronological split gives **+0.0025 (95% interval +0.0000 to +0.0075)** for selected spectra minus depth. Chronological comparison is not a replication on a different rig or independent collection. Both split analyses use the same archive; contrast intervals are exploratory and not adjusted for testing across arms.

## Replay and inspect

Use the same CPython 3.12.16 and scientific package lock as #110. Keep the archive and cache outside the checkout. Jobs fit independent arms concurrently, not trees within a model. A fresh results directory is required.

```bash
python -m pip install -r experiments/hydraulic_holdout/requirements.lock
curl -fL 'https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip' -o /tmp/uci447.zip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=experiments/hydraulic_depth_controls
scratch=$(mktemp -d)
python "$study/study.py" /tmp/uci447.zip "$scratch/features.npz" "$scratch/out" --jobs 4
python "$study/check.py" /tmp/uci447.zip "$scratch/out"
mkdir "$scratch/reference"
cp "$study"/expected/*.json "$scratch/reference/"
gzip -cd "$study/expected/predictions.csv.gz" > "$scratch/reference/predictions.csv"
diff -qr "$scratch/reference" "$scratch/out"
python -m unittest discover -s "$study" -v
```

[Results](expected/results.json) contain all scores, class recalls, confusion matrices and contrasts. [Predictions (gzipped CSV)](expected/predictions.csv.gz) identify original cycles and configurations. [Tuning](expected/tuning.json) records every candidate including failed-to-win ones, fold scores and selectors; column indices are zero-based into `arm_columns` in the [audit](expected/audit.json). An absent index list (`null`) means the entire pool. No raw sensor data are redistributed. [Reference snapshot hashes](reference.json) pin the files as they appear in #110's merged snapshot; the original HYD-001 historical freeze remains unchanged.

[Prospective validation plan](PROSPECTIVE.md): separate same-rig repeatability from transfer to independent rigs, balance acquisition independently of valve class, and freeze analysis before viewing new labels.

Data: Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze, *Condition monitoring of hydraulic systems*, UCI Machine Learning Repository (CC BY 4.0). [DOI](https://doi.org/10.24432/C5CW21) · [Provenance, checksums and license](../hydraulic_holdout/provenance.json).
