# Examples

## Quickstart Resonance Export

```bash
python examples/quickstart_resonance_export.py
```

Demonstrates how to load the checked-in sample dataset, detect resonance,
compute resonance-depth metrics, save a visualization, and export JSON/CSV
summary artifacts.

## Same samples, different rhythm

The [Studio listening study](https://bell-labs.vercel.app/#two-paths) plays the same notes in
two orders. The companion below uses the literal digits, not the audio, to show
why the choice of lag matters.

```bash
python examples/cyclic_lag_controls.py
```

| Loop | One-step cyclic correlation | Three-step cyclic correlation |
| --- | ---: | ---: |
| Repeating decimal digits of 1/7 | −23/75 | −1 |
| Repeated doubling modulo 9 | +11/25 | −1 |

For one known period, subtract the mean (4.5), multiply each value by the value
that many steps away with wraparound, sum the products, and divide by the sum of
squared centered values. The two loops have the same digits and opposite pairs:
1 with 8, 2 with 7, and 4 with 5. Three steps always send a digit to its
complement about 4.5, so the three-step result agrees even though the neighboring
values behave differently. Try rotating either loop: the result does not depend
on which digit is first.

The wrap is valid here because the sequences are defined as loops. Do not
silently wrap a measured time window in the same way. This is a descriptive
control, not a significance test, evidence of a physical resonance, or a change
to DRR’s estimators. The original visual comparison is described in
[Dylan Stephens’s essay](https://www.gurdjieff.justwizard.com/Enneagram.html);
the Enneagram construction appears in
[Ouspensky, Chapter XIV](https://gurdjieff.work/texts/isotm.pdf#page=296).

## Physics Lab

```bash
python examples/physics_lab.py
```

Uses a deterministic coupled oscillator and writes a physics-facing report under
`results/physics_lab/`.

## Policy Lab

```bash
python examples/policy_lab.py
```

Builds synthetic quarterly policy observables, applies a documented
transformation, and writes a caveated policy-facing report.

## Supervisory Analytics Lab

```bash
python examples/supervisory_policy_lab.py
```

Builds an institution panel, compares institution and peer-group diagnostics,
writes validation-readiness packets, and exports Tableau-ready CSVs.

## Sensing Systems Resonance Depth Example

```bash
python examples/sensing_systems_resonance_depth.py
```

Generates multi-channel micro-Doppler radar DSP analog time series, runs DRR system
analysis across all four diagnostic categories, plots multi-channel traces and
regime shift onset, and exports JSON/CSV summary artifacts under `results/sensing_systems/`.

## Reproduction Harness

```bash
python -m drr_framework.experiments --output-dir results/reproduction
```

Regenerates the compact JSON and CSV benchmark artifacts used by the README.
