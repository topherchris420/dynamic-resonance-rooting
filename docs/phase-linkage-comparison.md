# Comparing lag estimators on spectrum-matched signals

At 25% linkage with 512 clean samples, cross-correlation recovered the planted signed lag in 92 of 96 trials. The phase-sensitive Welch score recovered 93, binned mutual information 55, Fourier-feature HSIC 58, and DRR transfer entropy 8 under the common calibration. Native DRR recovered 2. The methods agreed at strong clean linkage and diverged when a separate binary fixture encoded the relationship in the target transition.

The [research notebook](../notebooks/Phase_Linkage_Comparison.ipynb) contains the method definitions, figures, false-alarm audit and paired comparisons. This study builds on [PR #98](https://github.com/topherchris420/dynamic-resonance-rooting/pull/98) at commit `504de55418c39fb3d4c5e23f56d63e04bf5d1d5b`. Replaying the original seed range reproduced its recorded JSON, including the 2/96 independent family alarms and the 0/96, 2/96 and 96/96 strict fixed-lag recoveries.

## Design

The primary grid crosses 5%, 25% and 75% phase linkage with 512 and 1,024 samples and three measurement conditions. The noise is either absent, white Gaussian, or Gaussian filtered by a circular first-order filter with coefficient 0.8. Each noisy condition has unit noise variance in each channel and 0 dB population signal-to-noise ratio. The two channels have independent measurement noise. The two lengths contain 255 and 511 eligible Fourier bins. The actual linked-bin counts are 13/64/191 and 26/128/383, respectively.

Each set of 96 alternatives balances the signed lag across ±1, ±2 and ±3 in randomized blocks. A positive sign means X leads Y. The estimator sees neither the label nor the mask. The challenge rotates the original target and swaps channels as required. Across linkage strengths within a seed, the measurement noise on the original target is rotated by the difference in clean target phases. Frequency-wise phase rotations preserve the circular Gaussian noise law. This permits an exact observed marginal-spectrum match even with measurement noise. Across the recorded grid the maximum absolute target FFT-magnitude difference from the corresponding noisy control was 1.14 × 10⁻¹³. The cross-spectrum carries information.

A separate 512-sample binary fixture uses a fair source sign and a target transition equal to the delayed source sign with probability 0.75. The null has two independent fair sign series. The starting target sign is random. An interaction-aware diagnostic correlates the source with the product of successive target signs. This method receives the correct functional form by design. The binary study is a positive control for target-history conditioning and belongs outside the phase-linkage grid.

## What counts as a success

| Endpoint | Rule |
|---|---|
| Known lag | Test the designated candidate using its own null cutoff. Under native DRR, require an unadjusted shift rejection and positive held-out gain. |
| Family alarm | Any of six scores crosses a maximum-over-lags cutoff. Native DRR uses its original six-test Holm family. Welch magnitude uses a single pair-level test. |
| Blind exact | The unique highest score returns the correct signed lag and crosses the family threshold. Native DRR also requires positive gain at the winning Holm-rejected candidate. |
| Sole exact | Blind exact, with exactly one candidate crossing the family threshold. |
| Legacy | PR #98’s criterion applied at the designated lag, requiring native Holm rejection and positive held-out gain. |

A tie in the top scores (relative tolerance 10⁻¹², absolute 10⁻¹⁵) yields no blind estimate. Equality to a common-null cutoff yields no rejection. Correctness is defined only for planted records. A designated lag on a null record is used only for its single-candidate false-alarm audit. Ordinary Welch magnitude coherence is reported solely for pair-level association. Its companion delay score uses complex cross-spectral phase.

For each of the seven strata, 399 independent null records determine the thresholds and a further 192 null records audit false alarms. Each common-calibrated method uses the same 5% rank rule and the same records, separately per method and stratum. The blind rule calibrates the within-record maximum over every candidate. The nominal control applies to a preselected method under the specified independent null, averaged over calibration and test draws. It does not adjust for choosing methods or noise models after seeing outcomes.

The raw DRR transfer entropy and native statistics are read directly from `analyze_hypotheses`. DRR retains the engine’s effective central window (255 or 623 observations for transfer entropy at N=512 or 1,024); the time-domain baselines use N−3 pairs. The extra simulated-null calibration is available because this is a synthetic experiment. Native DRR’s holdout is a chronological split within each record.

## Results

All cells below count **blind exact successes out of 96**.

| Condition | DRR native | DRR common null | Cross-correlation | Welch phase | Binned MI | Fourier HSIC | Transition correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean, N=512, 5% phase linkage | 0 | 0 | 1 | 1 | 3 | 2 | 1 |
| Clean, N=512, 25% phase linkage | 2 | 8 | 92 | 93 | 55 | 58 | 1 |
| Clean, N=512, 75% phase linkage | 96 | 96 | 96 | 96 | 96 | 96 | 10 |
| White noise, N=512, 25% phase linkage | 0 | 1 | 27 | 30 | 8 | 8 | 0 |
| Red noise, N=1,024, 25% phase linkage | 0 | 10 | 32 | 91 | 23 | 22 | 0 |
| Binary transition, N=512 | 96 | 96 | 0 | 1 | 0 | 0 | 96 |

At N=512, clean and 25% linkage, the *prespecified* counts were 27 for common-null DRR, 96 for cross-correlation and 95 for Welch phase. Native DRR's single-lag-plus-gain count was 9; its legacy Holm-plus-gain count was 2. Requiring the correct candidate to be the *sole* rejection gave 8, 86 and 86 for common-null DRR, cross-correlation and Welch phase. Plain Welch magnitude raised a pair-level alarm in 62/96.

For that same stratum the independent **family** false alarms were 5/192 native DRR, 6/192 common-null DRR, 6/192 cross-correlation, 9/192 Welch phase, 8/192 binned MI and 9/192 Fourier HSIC. Welch magnitude gave 8/192 **pair** alarms. The fuller table provides raw numerators, denominators and pointwise 95% Wilson intervals. For example, 6/192 corresponds to 3.1% (1.4–6.6%). The audit uses independent records and a threshold fixed from calibration.

In the moderate clean cell, 84 trials succeeded only for cross-correlation and zero only for common-null DRR. The difference (DRR minus cross-correlation) was −87.5 percentage points, with a conservative pointwise 95% interval of −94.0 to −73.5. Across the 18 phase-linkage cells, common-null DRR showed no multiplicity-adjusted advantage over cross-correlation in either endpoint. At 5% linkage blind recovery was scarce across methods. The nonlinear transition study gave 96 DRR-only versus 0 cross-correlation-only recoveries. The formula-aware transition correlation achieved the same 96/96 as DRR. This result supports testing target-history conditioning where the observation model warrants it.

The 190 paired comparisons use exact two-sided McNemar tests with a single Holm adjustment across five baselines, 19 alternative cells and two endpoints. Paired pointwise intervals bound the difference of the two discordant proportions using Clopper–Pearson limits and a union bound. The methods share evaluation records. Rates condition on the fitted calibration set and the specified mix of delays. These synthetic results concern a circular integer-delay generator and one binary transition rule. Neither identifies cause, and neither estimates field performance.

## AI-led computational replication

A standalone NumPy implementation written from the published methods repeated the clean 512-sample, 25% linkage comparison on fresh records. The implementer knew the published results. The scoring functions saw only the signals. No outside research group participated.

| Method | Blind exact recovery, fresh trials | Family alarms, fresh independent pairs |
| --- | ---: | ---: |
| Cross-correlation | 93/96 | 2/192 |
| Common-null transfer entropy | 16/96 | 16/192 |

All 16 transfer-entropy recoveries were also cross-correlation recoveries. The ranking repeated. The false-alarm counts describe one set of thresholds fitted to 399 separate calibration records. Calibration across repeated threshold fits remains open.

[Download the replication package](../experiments/phase_linkage_replication/DRR-AI-Replication.zip) for the protocol, standalone script, per-trial scores and replay instructions.

## Replay

From the patched project root, install the project and run:

```bash
python -m pip install -e '.[dev,notebooks]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m drr_framework.phase_comparison \
  --workers 4 --output results/phase_comparison
python -m drr_framework.phase_comparison_analysis results/phase_comparison
python -m pytest -q tests/test_phase_comparison.py tests/test_planted_phase_benchmark.py
jupyter notebook notebooks/Phase_Linkage_Comparison.ipynb
```

The notebook renders the five figures and combined PDF when run. The CLI defaults use root seed 20261202. Each NumPy SeedSequence uses the root, stratum ordinal, split ordinal, record index (block index for the balanced lag schedule), and component ordinal. Split order is calibration, null audit, alternative. The fixed stratum order and version information are recorded in `settings.json`. The benchmark tested Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. The figures used Matplotlib 3.10.8.

| Output | Contents |
|---|---|
| `scores.csv.gz` | All 35,766 candidate rows, scores, native p-values and gain, pair score, labels, split and trial index. The same pair score is repeated at each of six lags. Binary strength 1 denotes the planted transition arm. |
| `thresholds.csv` | Frozen individual, family and pair cutoffs. |
| `decisions.csv` | Trial outcomes, reported signed lag and native descriptive gain. Empty fields indicate an inapplicable endpoint or abstention. |
| `rates.csv` | Counts, denominators and Wilson intervals per method and endpoint. |
| `paired.csv` | Discordances, paired differences and intervals, raw and adjusted p-values. |
| `figures/` | Five individual PNG figures and a combined five-page PDF. |

Two full runs with six and seven workers produced identical compressed scores, SHA-256 `be8dff5121b9a2cd899e4955b670e07f66fd651e9fcb1b1bf39291f9e5318c64`. Cross-version replay can give last-bit floating-point differences.
