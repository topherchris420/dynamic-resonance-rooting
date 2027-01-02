# Circular-shift calibration

January 2, 2027

The public Python analyzer and browser now draw independent uniform shifts
for **every** column, with replacement. Each offset can be any integer from
zero through the record length minus one. Equal offsets, nearby offsets,
repeated draws and the identity all count. The lag search affects scoring
only. A seed from the earlier design will generally give different p-values.

## Why the change matters

Rotate the columns `[0, 1, 3, 7]` and `[0, 2, 5, 11]` independently and
uniformly. All 16 starting alignments are equally likely under this null.
Use maximum absolute lag-one Pearson correlation across both directions,
99 surrogates, max-statistic correction and a 5% threshold.

The old spacing rule permits only the offset pair `(0, 2)`. It pairs each
alignment with one other alignment. The maxima in every pair differ.
The stronger directed score clears the candidate gate at each alignment.
The larger maximum in each pair therefore gets adjusted p = 0.01 and the
smaller gets p = 1. The result is **8 false alarms in 16 alignments**.

Using exact squared correlations, the inclusive upper ranks over all 16
rotations are `4, 4, 4, 4, 6, 6, 8, 8, 11, 11, 11, 13, 13, 14, 15, 16`.
An exhaustive test has minimum p = 4/16 and never rejects at 5%.
With 99 independent draws, a starting rank of r gives a binomial exceedance
count with parameters 99 and r/16. Rejection requires at most four
exceedances. Averaging those 16 binomial tails gives a false-alarm probability
of **5.650663029 × 10⁻⁹**. The four-way tie makes this example exceptionally
conservative. Both implementations rejected 0 of 16 with seed 20270102.
The Python regression checks both directed raw and adjusted p-values against
an independent integer calculation for every alignment.

## What the test guarantees

Under the global null, the joint distribution of the analyzed columns must
be invariant under independent cyclic rotations. Conditional on the orbit,
the observed alignment is uniform. Each fresh uniform group element maps
it to another uniform orbit member independently, even for periodic records
where multiple shifts give the same array. Hence the observed and simulated
family maxima are exchangeable. Counting ties with `>=` and including the
observation gives a conservative rank test with p = (1 + exceedances)/(B + 1).
An adjusted edge can pass only if the observed family maximum passes.
The candidate gate can only discard edges.

This bounds the chance of any reported edge under the complete null.
It gives no general strong control under partial alternatives. Selecting
uncorrected p-values removes the family guarantee. Stationarity alone does
not imply finite-record rotation symmetry. A seam can change the joint law.

Whitening fits once and trims the data. Each column gets the same shift in
all retained target blocks. The argument requires joint rotation symmetry
of those blocks. It does not follow automatically from symmetry before
fitting. Treat the whitened results below as empirical checks.

## Fresh synthetic checks

Run from the repository root with the package dependencies installed.

```sh
PYTHONPATH=src python scripts/check_circular_calibration.py
python -m pytest -q tests/test_circular_calibration.py tests/test_web_engine_parity.py
```

The script writes only to stdout. Each row uses 2,000 independent panels of
256 rows and three channels. Both statistics use the same panel and seed,
lags 1 through 4, 99 draws, max-statistic correction and alpha 0.05.
The seed is 20270102 with separate streams by scenario. The run used
Python 3.12.16 and NumPy 2.3.5. Brackets give pointwise 95% Wilson intervals.
The first three rows count panels with any significant edge. The last counts
recovery of the planted direction at exactly lag two.

| Data | Lagged correlation | Whitened correlation |
| --- | --- | --- |
| Independent standard Gaussian noise | 98/2000, 4.90% [4.04%, 5.94%] | 100/2000, 5.00% [4.13%, 6.04%] |
| Independent circular moving averages | 101/2000, 5.05% [4.17%, 6.10%] | 85/2000, 4.25% [3.45%, 5.23%] |
| Independent random walks | 513/2000, 25.65% [23.78%, 27.61%] | 122/2000, 6.10% [5.13%, 7.24%] |
| Planted lag-two link | 1907/2000, 95.35% [94.34%, 96.19%] | 1937/2000, 96.85% [95.99%, 97.53%] |

The moving average adds 0.8 times each channel's previous sample, wrapping
at the boundary. Walks cumulatively sum the innovations and violate the
null symmetry. Both walk intervals lie above 5%. For the planted link,
channel 1 adds 0.8 times channel 0 delayed by two samples with wraparound.
These checks cover specific synthetic distributions.

### Browser sensitivity to the number of draws

The separate 300-trial browser fixture uses a weaker planted signal and its
own seeded generator. Near alignments can compete with the observed peak.
At 49 draws only one exceedance is allowed at 5%. At 199 draws nine are
allowed. These figures describe the fixture, without changing the defaults.

| Sampler and draws | White-noise false alarms | Exact lag-two recoveries |
| --- | --- | --- |
| Historical separated, 49 | 10/300 | 293/300 |
| Uniform, 49 | 7/300 | 244/300 |
| Uniform, 199 | 10/300 | 295/300 |

## Replay

The Python result and `surrogate_report` identify `circular_sampler` when
circular inference runs. CSV provenance records it too.
`RootingAnalyzer(circular_sampler="legacy_separated")` reproduces the old
offset design for historical comparisons. DRR-WR-001 selects it explicitly.
The replay agreed with every stored value apart from the Python and NumPy
version labels. The original study used Python 3.13.18 and NumPy 2.5.3.
The frozen analyzer, registered records and stored outputs remain unchanged.

Saved browser windows now carry `circular_sampler: "uniform"`. The replay
tool uses the separated design for older untagged windows. Python and
JavaScript use different pseudorandom generators and need not produce the
same draws from the same seed.
