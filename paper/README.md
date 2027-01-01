# Paper And Supplement

This directory is reserved for paper drafts, supplements, reviewer appendices,
and historical research context.

Current contents:

- [Temporal diagnostics in industrial condition monitoring](related-work-temporal-diagnostics.md): targeted comparison with established methods, with source and validation caveats. This is a companion literature note, not a replacement manuscript or new evidence.
- `drr-v3/`: the DRR paper, *Calibrated Resonance and Lead–Lag Diagnostics for
  Complex Adaptive Systems*. `main.tex` and `main.pdf` hold the January 1, 2027 revision, based on the recovered December 23, 2026 author manuscript. Section II adds related work; Section X retains the registered holdouts and retrospective controls; `ssrn-5285993-sep2026.pdf` is the September 2026 version (SSRN
  5285993). `REVISION.md` lists what changed and what remains open.
- `legacy-prototype-fragment.md`: preserved root-level prototype fragment. It is
  historical context, not executable package code.

## Read the hydraulic result in context

| Evidence | Held-out macro-F1 | What it supports |
| --- | --- | --- |
| [Original registered comparison](../experiments/hydraulic_holdout/README.md) | 0.7974 conventional → 0.8972 conventional + DRR; paired gain 0.0999 (95% interval 0.0309 to 0.1835) | Incremental gain over that baseline on one rig. Registration was private, without a third-party timestamp. |
| [Retrospective depth controls](../experiments/hydraulic_depth_controls/README.md) | 0.9713 depth vs 0.9892 strengthened spectra; spectra minus depth 0.0179 (95% interval 0.0000 to 0.0429) | Same rig, previously inspected stable-only holdout; 70 columns and eight nominal split candidates per arm. The interval touches zero. This does not establish a unique advantage for DRR. |

The next test is [transfer to an independent rig](../experiments/hydraulic_depth_controls/PROSPECTIVE.md).
Use directly measured valve delay rather than commanded current as the target,
and freeze matched baselines, sensor mapping, and scoring before viewing
external test outcomes. A new run on the original rig would test repeatability,
not independent transfer. No matched independent data have been acquired for
this comparison.

Suggested future additions:

- Method appendix describing DRR assumptions and notation.
- Reproducibility appendix referencing `results/reproduction/`.
- Validation appendix describing synthetic benchmarks and known limitations.
- Figure sources for architecture and workflow diagrams.

Do not add invented benchmarks, fabricated citations, or claims not supported by
checked-in artifacts.
