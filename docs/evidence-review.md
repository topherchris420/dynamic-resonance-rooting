# Proof Room: evidence review in DRR

A small, independent educational companion for the work of reviewing claims.
In DRR, a correct deduction, a reproducible program, and a convincing
experiment answer different questions. None automatically establishes the
others. This guide carries the original Proof Room exercises into DRR
without changing its estimators, data, reports, decision rules or results.

## Label the claim before inspecting the number

| Label | What it can establish | What to inspect next |
| --- | --- | --- |
| Conjecture | A proposed relationship or hypothesis, not a result. | State the assumption, scope, proposed test and what would disconfirm it. |
| Mathematical proof | A conclusion derived from stated premises by valid inference. | Check the premises, definitions, every inference and whether the conclusion is the stated one. |
| Formal verification | A precisely encoded theorem checked by a specified proof assistant. | Inspect the theorem statement, assumptions, axioms, source and tool version. A successful check proves the encoded statement, not the modeling assumptions or code outside it. |
| Numerical evidence | A measured or computed result on specified data, settings and comparisons. | Record input identity, implementation revision, seeds, comparison, uncertainty, limitations and the decision rule. Passing a finite test is not a universal theorem. |

One claim may have several labels at different stages. Keep the original
claim and its supporting artifacts; do not promote a conjecture or empirical
observation to a formal theorem without an actual derivation.

## Four small investigations

Work through these before reviewing a DRR result. The mathematical examples
are generic logic, not new DRR theorems.

| Investigation | Exercise and conclusion | DRR review question |
| --- | --- | --- |
| Reorder a conjunction | From `P ∧ Q`, extract `Q` and `P`, then form `Q ∧ P`. This is valid. | Did every part of the registered support rule hold, or was a necessary condition omitted? |
| Apply an implication | From `P` and `P → Q`, infer `Q`. This is valid; substituting `Q` for the antecedent is not. | Was the decision rule actually satisfied under the assumptions and settings for which it was specified? |
| Challenge a converse | Let `P = false`, `Q = true`. The implication `P → Q` is true while `Q → P` is false. | Are we treating a directional association as proof of causation or reversing the justification for a claim? |
| Refute a universal claim | Every natural number from 0 to 10 satisfies `n ≤ 10`. The witness `n = 11` refutes the statement that every natural number satisfies it. | Are we generalizing from a finite benchmark to a different system, rig, or data regime? |

The accompanying [Lean source](evidence-review/Workshop.lean) contains the
four original theorems and prints their axioms. With Lean 4.19.0 available,
run from the DRR repository root:

```bash
lean docs/evidence-review/Workshop.lean
```

No Mathlib, remote model, data upload or scientific experiment is required.
The vendored source is byte-identical to Proof Room's original
`Workshop.lean` at commit `d8b995dfedcc0ff7801019dc9f6d3eb41751a679`
(Git blob `f5a6123a42a78133a0f205ef5953679469d83ab7`).
On January 2, 2027 (Eastern time), it compiled with Lean 4.19.0
(commit `6caaee842e94`); all four declarations reported no axioms.
This checks only the four exercise statements. It does not formally verify
DRR, a data pipeline, the correctness of a model, or any linked paper.

## Apply the distinction to existing DRR evidence

- **Reproduction harness:** the [reproducibility guide](reproducibility.md)
  uses a synthetic example with a known frequency and planted lag. Repeating
  that result checks an implementation on a defined fixture, not a general
  proof that every signal's direction can be recovered.
- **Hydraulic comparison:** the [registered study report](../experiments/hydraulic_holdout/REPORT.md)
  records the paired comparison and its limits, including the single rig.
  A supported empirical result does not prove a universal mechanism or
  independent performance on a fresh acquisition. Inspect the
  [feature and model controls](../experiments/hydraulic_depth_controls/README.md)
  before generalizing.
- **Negative evidence:** the [external evidence report](external-evidence.md)
  records the QBO holdout as `not_supported`. Keep the result and the
  prespecified decision rule intact; do not promote it on the strength of a
  different adapter, a successful replay or an unrelated formal theorem.
- **Assumptions:** the [limitations](../DRR_LIMITATIONS.md) distinguish the
  significance test and its assumptions from causal inference. An edge can
  be significant without establishing a physical causal mechanism.

## Make a review record

Copy this template into a review note. Use one record per claim, including
failures and unresolved assumptions. It is a human review aid, not a new
experiment protocol, automatic verifier or release approval.

```text
Claim and scope:
Evidence label(s):
Premises and assumptions:
Exact version / source / artifact:
How to check or reproduce:
Counterexamples and limitations:
What the evidence establishes:
What the evidence does not establish:
Decision rule and observed outcome (if empirical):
Open questions / review status:
```

See the [reproducibility guide](reproducibility.md) for DRR's own workflows.
This educational companion makes no changes to prior or frozen scientific
records. No external manuscript corpus or Proof Room service is required.
