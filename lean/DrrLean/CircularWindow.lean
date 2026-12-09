/-!
# Window sums of circularly shifted series

`drr_framework.circular_surrogates` scores circular-shift surrogates without
recomputing their overlap sums. It relies on the identities proved here, over
the integers and in exact arithmetic. Floating-point error is a separate
question, handled in the Python code by a tolerance and an exact recheck.

A series of length `n` is modelled as an `n`-periodic function `x : Nat → Int`
(`x (t + n) = x t`). Rolling a column by `a` (`numpy.roll`) gives the series
`t ↦ x (t + b)` with `b ≡ -a (mod n)`, so every roll is a shift by some `b`.

* `rsum f a m` is `f a + f (a + 1) + ⋯ + f (a + m - 1)`.
* `rsum_rotate`: a full period of a periodic function sums to the same value
  from any starting point. With `f u = x u * y (u + k)` this says that the
  full-period overlap sum of two rolled series is the circular
  cross-correlation `C[k] = ∑_{u<n} x u * y (u + k)` of the unrolled ones.
* `window_eq_circular_sub_wrapped`: the lag-`l` overlap sum over the first
  `n - l` positions is `C[k]` minus the `l` products that wrap around the end.
  The Python code evaluates exactly this right-hand side.
* `source_segment_sum` and `target_segment_sum`: the sums over the source
  segment (first `n - l` positions) and the target segment (last `n - l`
  positions) of a rolled series are its total minus the excluded positions.
  Sums of squares are the case `x ↦ x * x` of the same statements.

The statements use only core Lean: no Mathlib, no `sorry`, no added axioms.
`FinalCheck.lean` pins the axioms each theorem depends on.
-/

namespace DrrLean

/-- `rsum f a m = f a + f (a + 1) + ⋯ + f (a + m - 1)`; the empty sum is `0`. -/
def rsum (f : Nat → Int) (a : Nat) : Nat → Int
  | 0 => 0
  | m + 1 => f a + rsum f (a + 1) m

@[simp] theorem rsum_zero (f : Nat → Int) (a : Nat) : rsum f a 0 = 0 := rfl

theorem rsum_succ (f : Nat → Int) (a m : Nat) :
    rsum f a (m + 1) = f a + rsum f (a + 1) m := rfl

/-- Peeling off the last term instead of the first. -/
theorem rsum_succ_right (f : Nat → Int) (a m : Nat) :
    rsum f a (m + 1) = rsum f a m + f (a + m) := by
  induction m generalizing a with
  | zero => simp [rsum]
  | succ m ih =>
    rw [rsum_succ, ih (a + 1), rsum_succ]
    have h : a + 1 + m = a + (m + 1) := by omega
    rw [h]
    omega

/-- A range of `p + q` terms splits into its first `p` and its last `q` terms. -/
theorem rsum_add (f : Nat → Int) (a p q : Nat) :
    rsum f a (p + q) = rsum f a p + rsum f (a + p) q := by
  induction p generalizing a with
  | zero => simp
  | succ p ih =>
    have h : p + 1 + q = (p + q) + 1 := by omega
    rw [h, rsum_succ, ih (a + 1), rsum_succ]
    have h' : a + 1 + p = a + (p + 1) := by omega
    rw [h']
    omega

/-- One step of rotation: for an `n`-periodic `f`, starting one place later
does not change a full-period sum. -/
theorem rsum_rotate_one (f : Nat → Int) (n a : Nat) (hf : ∀ t, f (t + n) = f t) :
    rsum f (a + 1) n = rsum f a n := by
  have left := rsum_succ f a n
  have right := rsum_succ_right f a n
  have wrap : f (a + n) = f a := hf a
  omega

/-- A full period of an `n`-periodic function sums to the same value from any
starting point. -/
theorem rsum_rotate (f : Nat → Int) (n a : Nat) (hf : ∀ t, f (t + n) = f t) :
    rsum f a n = rsum f 0 n := by
  induction a with
  | zero => rfl
  | succ a ih => rw [rsum_rotate_one f n a hf, ih]

/-- The product of two `n`-periodic series, one shifted by `k`, is `n`-periodic. -/
theorem periodic_product (x y : Nat → Int) (n k : Nat)
    (hx : ∀ t, x (t + n) = x t) (hy : ∀ t, y (t + n) = y t) :
    ∀ u, x (u + n) * y (u + n + k) = x u * y (u + k) := by
  intro u
  have h : u + n + k = (u + k) + n := by omega
  rw [hx u, h, hy (u + k)]

/-- The full-period overlap sum of two rolled series is a value of the circular
cross-correlation of the unrolled series. -/
theorem rolled_full_period (x y : Nat → Int) (n b k : Nat)
    (hx : ∀ t, x (t + n) = x t) (hy : ∀ t, y (t + n) = y t) :
    rsum (fun t => x (t + b) * y (t + b + k)) 0 n = rsum (fun u => x u * y (u + k)) 0 n := by
  have shift : ∀ m a, rsum (fun t => x (t + b) * y (t + b + k)) a m
      = rsum (fun u => x u * y (u + k)) (a + b) m := by
    intro m
    induction m with
    | zero => intro a; rfl
    | succ m ih =>
      intro a
      rw [rsum_succ, rsum_succ, ih (a + 1)]
      have h : a + 1 + b = a + b + 1 := by omega
      rw [h]
  rw [shift n 0, Nat.zero_add]
  exact rsum_rotate (fun u => x u * y (u + k)) n b (periodic_product x y n k hx hy)

/-- **The window identity.** Roll `x` and `y` so that the rolled target is the
rolled source's partner shifted by `k`. The overlap sum over the first `n - l`
positions equals the circular cross-correlation `∑_{u<n} x u * y (u + k)`
minus the `l` products at positions `n - l, …, n - 1`, the ones that wrap
around the end of the record. -/
theorem window_eq_circular_sub_wrapped (x y : Nat → Int) (n b k l : Nat)
    (hx : ∀ t, x (t + n) = x t) (hy : ∀ t, y (t + n) = y t) (hl : l ≤ n) :
    rsum (fun t => x (t + b) * y (t + b + k)) 0 (n - l)
      = rsum (fun u => x u * y (u + k)) 0 n
        - rsum (fun t => x (t + b) * y (t + b + k)) (n - l) l := by
  have split := rsum_add (fun t => x (t + b) * y (t + b + k)) 0 (n - l) l
  have whole : n - l + l = n := Nat.sub_add_cancel hl
  rw [whole, Nat.zero_add, rolled_full_period x y n b k hx hy] at split
  omega

/-- The source segment (first `n - l` positions) of a rolled series sums to the
series total minus its last `l` rolled values. -/
theorem source_segment_sum (x : Nat → Int) (n b l : Nat)
    (hx : ∀ t, x (t + n) = x t) (hl : l ≤ n) :
    rsum (fun t => x (t + b)) 0 (n - l)
      = rsum x 0 n - rsum (fun t => x (t + b)) (n - l) l := by
  have one : ∀ t, (fun _ : Nat => (1 : Int)) (t + n) = (fun _ : Nat => (1 : Int)) t :=
    fun _ => rfl
  have h := window_eq_circular_sub_wrapped x (fun _ => 1) n b 0 l hx one hl
  simp only [Int.mul_one] at h
  exact h

/-- The target segment (last `n - l` positions) of a rolled series sums to the
series total minus its first `l` rolled values. -/
theorem target_segment_sum (x : Nat → Int) (n b l : Nat)
    (hx : ∀ t, x (t + n) = x t) (hl : l ≤ n) :
    rsum (fun t => x (t + b)) l (n - l)
      = rsum x 0 n - rsum (fun t => x (t + b)) 0 l := by
  have split := rsum_add (fun t => x (t + b)) 0 l (n - l)
  have whole : l + (n - l) = n := by omega
  have full : rsum (fun t => x (t + b)) 0 n = rsum x 0 n := by
    have h := rolled_full_period x (fun _ => 1) n b 0 hx (fun _ => rfl)
    simp only [Int.mul_one] at h
    exact h
  rw [whole, Nat.zero_add, full] at split
  omega

end DrrLean
