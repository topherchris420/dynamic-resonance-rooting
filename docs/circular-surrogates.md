# Circular-shift surrogates from one FFT table

**Status:** engineering change to the exported analyzer
`drr_framework.RootingAnalyzer` (`src/drr_framework/rooting.py`). It changes no
statistic, metric definition, null, p-value rule, registered criterion or
sealed result. With the same data and seed, p-values and edges are identical to
the frozen path, and `RootingAnalyzer(fast_circular_surrogates=False)` keeps
the frozen arithmetic bit for bit. Work started from commit
`ef750316f3d7823cc679ad374ef02e824abb9b20`.

Nothing here bears on financial alpha. A faster or more accurate surrogate null
says nothing about whether a lead-lag edge predicts returns. DRR-ALPHA-VAL-001
and DRR-PERP-ALPHA-001 stay as reported.

## What changed and why

Profiling the spectral, whitening, rooting and surrogate paths
(`ResonanceDetector`, `DepthCalculator`, `whiten_targets`, `RootingAnalyzer`)
put almost all the time in one place: rescoring each surrogate. With 99
circular-shift surrogates at n = 4096, V = 5 and max lag 4, lagged correlation
took 0.43 s and whitened correlation 2.0 s. At max lag 32 they took 3.0 s and
15 s. A periodogram at the same length took 0.24 ms, and Burg whitening took
4.6 ms. Per surrogate, `_stacked_lagged_correlation_scores` recomputes every
overlap mean, variance and covariance from scratch, at O(max_lag · n · V²) per
surrogate. Arbitrary-length FFTs were not the bottleneck. A prime length costs
up to about six times a power of two, but the spectral path calls the FFT once
per channel.

The new engine (`src/drr_framework/circular_surrogates.py`) uses an exact
identity instead. A circular-shift surrogate rolls series i by its offset
a_i, so that r_i[t] = x_i[(t − a_i) mod n]. For 1 ≤ l ≤ n,

```
sum_{t=0}^{n-l-1} r_i[t] r_j[t+l]
    = C_ij[(l + a_i - a_j) mod n] - sum_{m=0}^{l-1} r_i[n-l+m] r_j[m],
C_ij[k] = sum_{u=0}^{n-1} x_i[u] x_j[(u + k) mod n].
```

The lag-l overlap sum of the rolled series is one entry of the circular
cross-correlation of the *unrolled* series, minus the l products that wrap
around. Segment sums and sums of squares follow from the same identity, with
one factor set to 1 or to the series itself. A single table C costs
O(V² n log n). After that, each surrogate costs O(V² · max_lag²) and never
touches the n samples again. For whitened correlation the table is built per
target block.

The rooting analyzers use the engine only for `surrogate_method="circular_shift"`
with `n_surrogates > 0`, when the data pass `fast_path_supported`. They draw
offsets with the frozen generator in the frozen order, so the random state
after the call is unchanged. They then score every surrogate from the table
and recompute, with the frozen scorer, every surrogate for which a comparison
might come out differently (see *Floating-point error model* below). The
frozen p-value formulas are then applied to the result.
`analyzer.surrogate_report` names the engine used, the number of exact
rechecks and the largest tolerance.

### Who is affected

| Caller | Analyzer | Effect |
|---|---|---|
| `drr_framework.RootingAnalyzer`, the `DynamicResonanceRooting` pipeline, `drr-analyze` (`csv_analysis`) | `rooting.RootingAnalyzer` | fast path, identical results |
| DRR-WR-001 (`whitened_rooting`) | `rooting.RootingAnalyzer` | fast path, artifact byte-identical (below) |
| `finance/quote_signal.py` | `rooting.RootingAnalyzer` | `n_surrogates=0`: frozen path, unchanged |
| Sealed and calibration studies (`dependent_noise`, `calibration`, `robustness_benchmark`, `v3_reconstruction`, `validation`, `benchmarks_suite`, `resonance_math_benchmark`) | `modules.RootingAnalyzer` | untouched; no pinned file changed |
| Browser engine (`DRR.rooting`) | JavaScript | untouched |

A later fix makes one deliberate exception to "identical": channels that do not
move now score 0 in `rooting.RootingAnalyzer`, where the frozen class can score
two of them 1.0. `control_engine` now uses `rooting.RootingAnalyzer` for the same
reason.

`modules.py`, `_spectral.py`, `whitening.py` and every other file pinned by a
sealed study's SHA-256 are byte-identical. `rooting.py` is not pinned by any
study.

## Mathematical contracts

These statements hold in exact arithmetic under the stated assumptions. Where
floating point breaks one, the counterexample is a test in
`tests/test_circular_surrogates.py`.

1. **Lag sign.** `score[i, j]` at lag l pairs `x_i[t]` with `x_j[t + l]`, so a
   positive `effective_lag` means the source leads. The table follows the same
   convention: `C[a, b, k]` with k > 0 pairs a source value with a *later*
   target value. This is the reverse of `scipy.signal.correlate(x, y)`, whose
   peak for a target lagging by k sits at −k (tested).
2. **Normalization.** The table is an unnormalized sum over all n circular
   pairs. Scores use population moments (ddof 0) over the n − l overlapping
   samples. The rolled-window sums give exactly those, and no 1/n or 1/(n − l)
   factor enters the table.
3. **The identity.** It is exact for all real or integer series, all offsets
   and 1 ≤ l ≤ n. `lean/` proves it over the integers (see *Lean* below). Over
   the reals it follows from the same ring algebra, but that case is not
   formalized. Floating-point numbers are not a ring, so the identity is
   *not* exact in floating point. That is why the error model below exists.
4. **Affine invariance.** In exact arithmetic, the score is unchanged by
   x_i → α_i x_i + β_i with α_i ≠ 0. Sign flips are included, because the
   score is |r|. In floating point this holds to about 1e-15 (tested).
   **Counterexample:** the frozen constant-segment rule is absolute (std ≤
   2.2e-16), so multiplying the data by 1e-17 sets every score to 0 (tested;
   1e-16 does too).
5. **Time reversal.** Reversing time swaps source and target at the same lag:
   `score_rev[j, i] = score[i, j]` (tested to 1e-15).
6. **Bound.** By Cauchy–Schwarz, |r| ≤ 1 in exact arithmetic.
   **Counterexample:** a lag-1 copy of a series with a large offset scores
   between 1 and 1 + 1e-12 (tested). The fast path does not clip, because the
   frozen path does not.
7. **Degenerate inputs.** The fast path never decides a frozen
   constant-segment rule. It hands these cases back to the frozen scorer:
   * The whole analysis goes to the frozen path if a column is constant or
     non-finite, its spread is below 1e3·eps or 1e-9 times its magnitude, its
     magnitude is at least 1e100, V < 2, n < 2, or the table would exceed
     2²⁴ entries.
   * An individual surrogate is recomputed exactly if one of its segments has
     std ≤ 4·eps, or a variance below 1e-6 of its mean square. An impulse that
     a roll moves out of a segment produces exactly such a segment (tested
     with planted offsets).
8. **Ties.** p-values count `surrogate ≥ observed`, so an exact tie counts as
   an exceedance. Periodic data, where some rolls reproduce the data exactly,
   produce such ties. The fast path cannot resolve a comparison within its
   tolerance, so it rechecks these surrogates. The p-values are identical, and
   the test requires at least one recheck.
9. **Random numbers.** Offsets come from `_circular_shift_offsets`, drawn in
   the frozen order. The generator's state after `analyze` is identical to the
   frozen path's (tested), so a caller's later draws do not move.
10. **Circular, not linear.** Zero-padding changes a circular statistic. When
    n is not a product of 2, 3 and 5, the table pads to a fast length of at
    least 2n − 1, which gives the linear correlation without wrap-around. It
    then folds lag k − n onto k, which restores the circular sums exactly.
    The same caution applies to the spectral path: padding n = 1009 to 1024
    moves a 12.37 Hz tone's peak bin from 12.389 Hz to 12.402 Hz. The
    frequency grid changes, so padding there would change the quantity, not
    just its cost.

## Floating-point error model and certification

The fast score differs from the frozen one in three ways:

* **The FFT table.** Each entry has an error of order eps · log n · ‖x‖‖y‖.
  The worst measured error over the benchmark suite is 8.5e-16 of the
  Cauchy–Schwarz bound.
* **Window sums.** These are obtained by subtracting the wrapped part from a
  full-period total. Cancellation grows with `cond`, the largest ratio of a
  segment's mean square to its variance.
* **Centring.** The fast path centres each column once, by its full mean,
  while the frozen scorer centres each segment by its own mean. The cost grows
  with `kappa`, the largest ratio of a column's magnitude to its spread.

Each surrogate gets the tolerance
`δ = 128 · eps · (n · cond + kappa)`. This is a margin with a first-order
rationale, not a proven bound on floating-point error. The tests assert that
the measured difference from the frozen scorer stays below δ / 1000 on 13
inputs that stress it: prime and power-of-two lengths, six channels, offset
1e8, scales 1e-9 and 1e50, mixed scales, random walks, periodic data, small
integers, an impulse and a late step. An exact rational reference agrees to
1e-13.

**Certification.** When |fast − observed| > δ for every off-diagonal entry,
and |max fast − observed| > δ for the family maximum, every frozen comparison
has the same outcome as the fast one. Otherwise the surrogate is degenerate
or ambiguous (`ambiguous_surrogates`) and is recomputed with the frozen
`_stacked_lagged_correlation_scores`. The frozen scorer does not depend on
which surrogates share its batch (verified, 0 differences in 240, and tested),
so a recheck reproduces the frozen score bit for bit. The remaining risk is a
difference larger than δ, which the measurements put at least a thousand
times beyond what occurs. Anyone who needs the frozen arithmetic itself can
pass `fast_circular_surrogates=False`.

## Transform choice (measured, not derived)

`scripts/benchmark_circular_surrogates.py` builds the table on the input the
engine uses (centred columns). It compares five methods:

* NumPy's FFT at length n (the first implementation);
* SciPy's FFT at length n;
* SciPy's FFT zero-padded to `next_fast_len(2n − 1)` and folded;
* the shipped rule, which uses length n when n is 5-smooth and otherwise pads
  to the next 5-smooth length of at least 2n − 1 and folds. It uses NumPy's FFT
  and its own `next_fast_length` (tested equal to SciPy's `next_fast_len` for
  real transforms), so the package still imports and runs without SciPy;
* a direct O(n²) sum.

The lengths are 127, 128, 1000, 1009, 4096 and 4099, with V ∈ {1, 3, 8}. The
inputs are noise, a random walk, a constant, an impulse, offset 1e8, scales
1e-9 and 1e50, and mixed scales. Errors are measured against an
extended-precision direct sum. On this machine (Python 3.13.18, NumPy 2.5.3,
SciPy 1.18.1, x86-64, one thread):

| n | V | NumPy length n | padded and folded | shipped | worst error / ‖x‖‖y‖ (shipped) |
|---:|---:|---:|---:|---:|---:|
| 1009 (prime) | 1 | 0.17 ms | 0.051 ms | 0.056 ms | 5.8e-16 |
| 1009 (prime) | 8 | 1.7 ms | 1.1 ms | 1.3 ms | 6.2e-16 |
| 4096 | 8 | 3.3 ms | 8.8 ms | 4.3 ms | 4.5e-16 |
| 4099 (prime) | 1 | 1.2 ms | 0.20 ms | 0.29 ms | 8.5e-16 |
| 4099 (prime) | 8 | 10.9 ms | 8.1 ms | 9.1 ms | 7.5e-16 |

At 5-smooth lengths, length n is faster. At other lengths, padding and folding
is up to six times faster. All methods have the same accuracy to within a
factor of two. After the identity removed the per-surrogate work, the table
became up to a third of the fast path's time at a prime length with eight
channels, so the shipped rule takes the faster route for each length. Padding
costs memory: the shipped table peaks at 13.5 MiB against 4.0 MiB at n = 4099
with V = 8. The full measurements are in `results/expected/circular_surrogates_benchmark.json`.

## Validation and measured results

**End to end** (`analyze` with the fast path on and off, same data and seed,
best of three runs, peak memory from `tracemalloc`):

| workload | frozen | fast | speedup | frozen peak | fast peak | exact rechecks | identical |
|---|---:|---:|---:|---:|---:|---:|---|
| lagged, n=512 V=3 L=3 S=199 | 0.064 s | 0.006 s | 11× | 11.7 MiB | 0.5 MiB | 0 | yes |
| lagged, n=1009 V=4 L=4 S=499 | 0.505 s | 0.016 s | 32× | 77.0 MiB | 2.1 MiB | 0 | yes |
| lagged, n=4096 V=5 L=4 S=199 | 0.873 s | 0.012 s | 75× | 152.5 MiB | 3.8 MiB | 0 | yes |
| lagged, n=4099 V=8 L=6 S=199 | 1.841 s | 0.040 s | 46× | 151.5 MiB | 16.0 MiB | 0 | yes |
| lagged, n=16384 V=4 L=8 S=99 | 2.731 s | 0.038 s | 72× | 152.6 MiB | 10.0 MiB | 0 | yes |
| whitened, n=1013 V=4 L=4 S=199 | 0.830 s | 0.017 s | 50× | 122.9 MiB | 1.4 MiB | 0 | yes |
| whitened, n=4096 V=5 L=4 S=199 | 4.541 s | 0.031 s | 148× | 153.0 MiB | 3.8 MiB | 0 | yes |

"Identical" means that `score_matrix`, `effective_lag`, `p_values`,
`adjusted_p_values`, candidate edges and significant edges are all equal. The
hard inputs in the tests (periodic ties, an impulse, a late step, offset 1e8)
do trigger exact rechecks, and their p-values are identical too.

**DRR-WR-001 replay.** The full preregistered study was rerun with
`scripts/run_whitened_rooting_study.py --workers 3` and compared with the
committed `results/expected/whitened_rooting_study.{json,md}`. Both files are
byte-identical, so no hypothesis outcome or downstream decision changed. The
frozen engine took 37.9 s and the shipped fast engine 32.5 s (two earlier
builds took 33.0 s and 35.9 s), with 160 MB peak child memory in both cases. At n = 512, V = 3
and 99 surrogates, that study's time goes mostly to data generation and
whitening, so it gains little. The large gains are at longer records, more
channels, longer lag windows and more surrogates, as in the table above.

The focused tests cover the definition at 14 lengths, both FFT routes, closed
forms for constant and impulse inputs, the frozen arithmetic within tolerance,
whitened blocks, the rational reference, the ambiguity rule, unsupported data,
end-to-end identity on six configurations against both the frozen
`modules.RootingAnalyzer` and the switched-off path, hard inputs, random state,
the frozen error message, engine reports, batch invariance and the contracts
and counterexamples above. They pass on Python 3.13 with NumPy 2.5 and on
Python 3.8 with NumPy 1.24 and SciPy 1.10.

## Lean

`lean/` is a core-only Lean 4.33.1 package (no Mathlib):

* `DrrLean/CircularWindow.lean` models series as n-periodic `Nat → Int` and
  proves `window_eq_circular_sub_wrapped`, the identity for series shifted by
  any amount. It also proves `source_segment_sum` and `target_segment_sum`,
  the segment-sum cases.
* `DrrLean/Roll.lean` restates the identity in NumPy's coordinates as
  `window_identity_numpy_roll`. There, `roll x n a t = x[(t − a) mod n]` and
  the table index is `(l + a_i − a_j) mod n`, written with natural numbers.
* `FinalCheck.lean` (a default build target) contains three kinds of check:
  * `#guard_msgs in #print axioms` guards. The build fails unless each
    theorem depends on exactly `[propext, Quot.sound]`.
  * `window_identity_pinned`, the identity with `roll` and the table written
    out inline.
  * Concrete anchors checked by kernel evaluation (`decide`, not
    `native_decide`). On a five-sample record, they confirm that `roll`
    matches `numpy.roll` and `circ` matches `circular_cross_correlation`, and
    they check the identity's arithmetic. A wrong anchor value fails the
    build (checked).
* `check_sources.py` scans every Lean file of the package and `FinalCheck.lean`,
  ignoring comments and strings. It rejects `sorry`, `admit`, `axiom`,
  `native_decide`, `implemented_by`, `extern`, `unsafe`, `opaque`, `partial`,
  `skipKernelTC`, elaboration-time code (`elab`, `macro`, `syntax`,
  `run_cmd`, `initialize`, `#eval`) and `#exit`.
* `.github/workflows/lean-proofs.yml` runs when `lean/` changes. It downloads
  the pinned Lean release, checks its SHA-256, runs the scan and builds.

What the proofs cover: the exact integer identity and its NumPy index
convention. What they do not cover: real or floating-point arithmetic, the
correlation formula, the maximum over lags, the tolerance, the recheck rule,
p-values, and the Python indexing beyond the anchored example. Those are
tested numerically, and the tests are kept separate from the proofs.

## Source-to-change map

| Source (revision) | Result and assumptions | Verification status | Code operation | Relation to this change |
|---|---|---|---|---|
| openai/math `231fff3d84657fd4e36282e32c099d048bbe6b68`, family 379, preprint "The logarithmic exponent of finite Fourier transforms" (2026-11-24); `lean/docs/379.md` | A finite abelian Fourier transform of order N needs N(log N)^{1/2+o(1)} binary linear gates (Ω(N√log N) lower bound, O_ε(N(log N)^{1/2+ε}) upper bound). For J transforms, both bounds scale by J, even with gates shared. Exact arithmetic over a field containing a primitive root of unity of the group's exponent, with N invertible. The cost model counts two-input linear gates only: no rounding, memory or constants. | Formalized in Lean with Comparator statements (`lean/ComparatorChallenges/ExactFourier.lean`, single L232–245, batched L294–310). The polynomial-multiplication lower bound is not formalized. | `circular_cross_correlation`: V forward and V² inverse real FFTs | **Context, not an application.** In the gate model, no exact linear algorithm builds the table's V + V² transforms asymptotically below (V + V²)·Ω(n√log n), and batching cannot beat that per transform. It predicts nothing about float64 runtime, and its upper-bound circuits are not practical algorithms. The speedup comes from removing per-surrogate work through an exact identity, plus a measured choice of transform route. |
| openai/math (same revision), family 380, preprint "Strongly polynomial linear programming" (2026-11-24); `lean/docs/380.md` | A deterministic strongly polynomial algorithm for LP: the number of steps is polynomial in the numbers of variables and constraints for real data, and bit lengths are polynomial for rational data. The model is exact real or rational arithmetic. | Comparator statements in `lean/ComparatorChallenges/LinearProgramming.lean` (L146–170) | none in the spectral, whitening, rooting or surrogate paths | **Not applicable.** No LP is solved on these paths. Outside them, `finance/portfolio/riskfolio_adapter.py` minimizes a sample CVaR with SLSQP. Sample CVaR is a linear program (Rockafellar–Uryasev), so an exact LP solver such as HiGHS would be the conventional fix. That is ordinary engineering, since solvers already handle these sizes in practice, and it is out of scope here. |
| anthropics/fermats-last-theorem `6e837e75355538c7f80bab5b956861e86c4eacc2` | Practices: a default build target `FinalCheck.lean` with `#guard_msgs in #print axioms`; a pinned Lean 4.33.1 toolchain; Comparator against a Mathlib-only `Challenge.lean`; a second kernel (nanoda) on a lean4export; a forbidden-token scan; a pinned restatement (`flt_pinned`). | as described in that repository's README | `lean/` | **Adopted:** the axiom guards in a default target, the pinned toolchain (same release, verified by checksum in CI), a token scan (extended with `#exit`, `partial`, `skipKernelTC`) and a pinned restatement. **Not adopted:** Comparator and a second kernel. They are worth adding if the development grows. |
| homeowmorphism/riemann-hypothesis-original `dfb571ff830b527224f1af09b00c7cccfc3b7ab3` (preserved Alpöge submission) | Practices: `comparator.json` naming challenge and solution modules; an explicit permitted-axiom list (`propext`, `Quot.sound`, `Classical.choice`); external kernels (paranoid leanchecker, nanoda); a challenge file repeating definitions word for word; cache provenance. | as described in that repository's README | `lean/` | **Adopted:** an explicit axiom list, stricter here (no `Classical.choice`), and statements tied to their intended meaning through a pinned restatement and NumPy anchors. **Not adopted:** Comparator and external kernels. |
| This repository: sealed-study SHA-256 pins, `modules.RootingAnalyzer` frozen | Frozen source and registered workflows | existing pin tests | `rooting.py` only | **Preserved:** no pinned file changed, the sealed studies' analyzer is untouched, and previously inspected holdouts were not rerun as new evidence. |

## Limitations

* The tolerance is an empirical margin, not a proof. Certification is only as
  strong as the bound |fast − frozen| ≤ δ, which is measured with a factor of
  1000 to spare but not proven.
* The table needs V² · n doubles. Above 2²⁴ entries (for example V = 8 with
  n > 262,144) the analyzer keeps the frozen path.
* Only circular-shift surrogates are accelerated. Phase randomization and
  permutation regenerate the series, so the identity does not apply.
* Timings come from one shared x86-64 container. The identity checks do not
  depend on the machine; the speedups do.

## Reproduce

```bash
python -m pytest tests/test_circular_surrogates.py -q
```

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmark_circular_surrogates.py --output results/expected/circular_surrogates_benchmark.json
```

```bash
python scripts/run_whitened_rooting_study.py --output-dir /tmp/wr001 --workers 3
```

```bash
cmp /tmp/wr001/whitened_rooting_study.json results/expected/whitened_rooting_study.json
```

```bash
python lean/check_sources.py
```

```bash
cd lean && lake build
```
