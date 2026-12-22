# Report

## Result

Jane Street's article publishes enough to reconstruct how Flex Model decides what
to run for each event. An independent planner built from two published rules
(handlers are chosen by event kind; anything read is computed first) produces the
article's example plan exactly. The article does not publish enough to say how
fast Flex Model is, how it handles errors, or what its real interfaces look like.

Applying the same ideas to DRR exposed four faults in it, now fixed.

[ARCHITECTURE.md](ARCHITECTURE.md) has the specification and execution order.
[EVIDENCE.md](EVIDENCE.md) classifies each claim. [BENCHMARKS.md](BENCHMARKS.md)
has the measurements.

## What changed in DRR

| Fault | Before | Now |
| --- | --- | --- |
| **Two channels that do not move looked perfectly linked** at ordinary levels such as 1000.1 and 21.7, and hid every real link once surrogates were used | Score 1.0 both ways; a planted lead was missed | Score 0; the lead is found |
| Live frequencies assumed fixed sampling rates (100 Hz for resonances, 1 Hz for depth) | A 12.5 Hz tone sampled at 200 Hz was reported as 6.25 Hz and 0.0625 Hz | `sampling_rate` applies to both: 12.5 Hz |
| One NaN spoiled a live window silently | 255 of the next 512 results said depth 0, no anomaly | The bad sample is refused with an error, and the window is kept |
| The live path never computed lead–lag, and recording a sample could mean a full analysis | Several milliseconds per sample at an interval of 1 | `update` records in about 4 µs; `analyze` and `lead_lag` run on request |

The first fault was found because the Rust lead–lag node disagreed with the
Python scorer on a halted instrument. It came from rounding: the computed mean
of a constant series can be slightly off, which left a tiny non-zero spread. The
browser engine had the same fault and has the same fix.

`update` and `analyze` are the article's handler and eval split applied to
`RealTimeDRR`. Live results equal batch results on the same window, which is
tested.

**Still affected:** `drr_framework.modules.RootingAnalyzer`. Its file is pinned by
hash in sealed studies, so it was left alone, and those studies import that class
directly. The public `drr_framework.RootingAnalyzer`, the pipeline,
`drr-analyze`, `RealTimeDRR` and `control_engine` use the fixed one.

The fix makes DRR compute what it claims to compute. It is not evidence that
DRR's signals predict anything; the limits in
[DRR_LIMITATIONS.md](../DRR_LIMITATIONS.md) stand.

## What cannot be verified

**About Flex Model, from any public source.** Its code, data types,
configuration, error handling and tie-breaking; its absolute speed and hardware;
and whether the article's simplified samples resemble the real nodes. The full
list is U1 to U15 in the ledger. The article is Jane Street's own account, and
nothing here independently confirms it.

**About this investigation.**

- **The website holds no Flex Model code.** Its scripts and assets were
  inventoried and are ordinary blog code. Two outside files, for analytics and
  fonts, were blocked and not examined.
- **OxCaml was not examined.** The article's statements on `[@zero_alloc]`,
  `float#` and runtime metaprogramming are recorded as its claims only.
- **Incremental was read, not run.** The lost-trade example is reproduced with a
  small model of its rules.
- **REA was not preinstalled.** It was run temporarily, on the article's web page
  and on this engine's binary, because no Flex Model binary was found.
- **Clean-room is a statement of process.** The author of this code had read the
  article, including its short samples, and Incremental's source. No code was
  copied from either. It was not a two-team clean room.

**About the benchmarks.** They cover synthetic events on one shared cloud machine.
They do not show how this engine, or Flex Model, behaves on real market data or
trading hardware.

## Reproduce

From `event-engine/`:

```bash
cargo test
```

```bash
taskset -c 2 cargo bench
```

From the repository root, the DRR fixes:

```bash
python -m pytest tests/test_flat_channels.py tests/test_real_time_drr.py tests/test_web_engine_parity.py
```
