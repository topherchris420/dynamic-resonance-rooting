/-! Original educational companion for Proof Room. No Mathlib dependency.
    Run with lean Workshop.lean. The browser does not execute this file. -/
theorem conjunction_swap (P Q : Prop) : P ∧ Q → Q ∧ P := by
  intro h
  exact And.intro h.right h.left

theorem apply_implication (P Q : Prop) : P → (P → Q) → Q := by
  intro hp hpq
  exact hpq hp

theorem converse_not_universal : ¬ (∀ P Q : Prop, (P → Q) → (Q → P)) := by
  intro h
  exact h False True (fun hf => False.elim hf) True.intro

theorem finite_sample_counterexample : ¬ (∀ n : Nat, n ≤ 10) := by
  intro h
  exact (by decide : ¬ (11 ≤ 10)) (h 11)

#print axioms conjunction_swap
#print axioms apply_implication
#print axioms converse_not_universal
#print axioms finite_sample_counterexample
