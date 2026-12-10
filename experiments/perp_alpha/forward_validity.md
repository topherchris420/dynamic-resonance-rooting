# When a daily net-profit crossing can support a claim

The DRR-PERP-ALPHA-001 forward grader withholds significance. Its 25% maximum daily loss was a maintained assumption. The long/short perpetual-futures book caps target gross exposure and targets annual volatility. Neither rule limits realized daily losses after price gaps, funding and costs. The sealed selection, code hashes, holdout and negative gate decision remain available for replay.

## Why the guard applies before the first crash

Let the raw daily net return be −1 with probability 1/100 and +1/99 otherwise, independently each day. Its conditional mean is zero. At stake 4 the two linear factors are −3 and 103/99. Flooring the negative factor at zero produces expected wealth of **1.03 after one bet**, starting from 1. Even a monitor that checks for a negative factor on each observed day can falsely claim profit before seeing a crash. The pure 4× account crosses 20 after 76 consecutive small wins, an event with probability 0.99⁷⁶ ≈ 46.6%. A loss arriving later cannot repair a claim already made. This exact calculation concerns a single account. The simulation below evaluates the actual mixture.

For the current book, `grade` reports `UNVERIFIED_LOSS_BOUND` on graded days until a loss exceeds 25%. It then reports `LOSS_BOUND_VIOLATED`, with the first violating period and total number of breaches. In both states the formal crossing, final e-value and peak e-value are null. Diagnostic log wealth and its first crossing only cover the prefix before the first breach. A log wealth of minus infinity (total ruin) is encoded as null in JSON, with an eligible e-value of zero. Large finite log wealth remains available even when the e-value exceeds the floating-point range. If the ledger itself detects insolvency, grading stops with its dated wipeout error.

## Two designs for a new prospective study

Both methods target the **original conditional mean net return** after costs, with null E[Xₜ | past] ≤ 0 at every time. Rejecting this null is evidence about predictable net profit. The registered factor-alpha claim additionally requires its scheduled factor test. Choose the method, its assumptions, tuning and evidence threshold before the first return. Selecting whichever method crosses first requires a separate multiplicity adjustment or a precommitted e-process mixture.

**A guaranteed maximum loss.** Supply a positive B such that Xₜ ≥ −B almost surely given the past, including costs and all settlement outcomes. A payoff contract can supply such a bound. Historical worst days and volatility targets cannot establish one. The guarded linear mixture caps every fixed and predictable plug-in stake at 1/B. Each factor 1 + λₜXₜ is nonnegative and its conditional expectation is at most 1. Equality at the loss boundary can wipe out a component, which stays at zero. Mixture weights are set at time zero. At B = 0.25 the original fractions are retained. At B = 1 the largest stake is 1. The API defaults to diagnostics. Set `support_guaranteed=True` only with an ex-ante justification.

**Unbounded losses with a known conditional second moment.** Supply a positive bound V on E[Xₜ² | past] under the null and a fixed positive stake λ. With u = λXₜ and h(a) = 1 + a + a²/2, use g(u) = h(u) for u ≥ 0 and g(u) = 1/h(−u) for u < 0. Since h(u)h(−u) = 1 + u⁴/4, we have 0 < g(u) ≤ 1 + u + u²/2 for every real u. Thus each factor

$$
F_t = \frac{g(\lambda X_t)}{1 + \lambda^2 V / 2}
$$

has conditional expectation at most 1. This Catoni-style factor stays positive through arbitrarily large losses. A conditional bound on the **raw second moment** is a substantive assumption. An unconditional sample variance, target volatility or a value fitted to the graded path cannot supply it. A realized Xₜ² > V is possible under this assumption.

For both designs, multiplying the factors gives a nonnegative supermartingale starting at 1. The fixed mixture in the first design retains this property. Ville's inequality bounds the probability of *ever* crossing 20 by 5% under the stated null and assumptions. With unrestricted downside and only integrability, any positive linear stake can have a negative factor. Flooring, deleting losses or certifying support from the observed record does not solve that problem. The implementation is in [forward_evidence.py](../../src/drr_framework/finance/forward_evidence.py). Background on [betting inference](https://doi.org/10.1093/jrsssb/qkad117) and [Catoni-style confidence sequences](https://arxiv.org/abs/2202.01250).

## Power and sensitivity to the assumed bound

Each cell is the percentage of 2,000 independent synthetic records that crossed 20 at least once within 1,826 days. Methods in a row saw the same paths. Null rows estimate finite-horizon false crossings. Positive-Sharpe rows estimate power against that particular data-generating law. The dash marks an inapplicable bound.

| Daily law | Annual Sharpe | Linear, B = 0.25 | Linear, B = 1 | Moment, V | Moment, 2V |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bounded two-point | 0 | 0.50% | 0.00% | 0.95% | 0.10% |
| Bounded two-point | 1 | 32.35% | 0.00% | 47.75% | 17.65% |
| Bounded two-point | 1.5 | 73.55% | 0.00% | 85.10% | 56.55% |
| Student t(3) | 0 | — | — | 1.15% | 0.05% |
| Student t(3) | 1 | — | — | 45.45% | 17.35% |
| Student t(3) | 1.5 | — | — | 83.80% | 54.75% |
| Rare crash, user counterexample | 0 | — | 4.85% | 0.00% | 0.00% |

The historical floored mixture crossed on **870/2,000 (43.50%)** of the rare-crash paths. The B = 1 mixture crossed on **97/2,000 (4.85%, pointwise 95% Wilson interval 3.99–5.88%)**. A zero count in this design has an upper Wilson limit of 0.19%. The analytic argument supplies the anytime guarantee.

At bounded Sharpe 1, the B = 0.25 mixture crossed on 647 paths (95% interval 30.34–34.43%). The moment method crossed on 955 (45.57–49.94%) with V and 353 (16.04–19.38%) with 2V. The tight moment bound supplies information beyond the support bound, and the methods also differ in staking. These rates give no estimate of the actual book's power without a justified model for its returns.

The bounded law uses returns ±s, s = 0.20/√365, with positive probability (1 + S/√(365 + S²))/2 at annual Sharpe S. Student returns are s times a unit-variance t(3) plus daily drift sS/√365. Across both laws V = s²(1 + 1.5²/365) covers every simulated second moment. The rare-crash law uses its analytic V = 1/99. The moment stake is 4 throughout. No market observations enter the comparison.

Run from an installed checkout and compare the result with the [committed JSON](forward_validity_power.json), which includes crossing counts, pointwise 95% Wilson intervals and median crossing days among hits.

```bash
python scripts/compare_forward_evidence.py > /tmp/forward_validity_power.json
diff -u experiments/perp_alpha/forward_validity_power.json /tmp/forward_validity_power.json
python -m pytest -q tests/test_forward_evidence.py tests/test_perp_alpha.py
```
