import DrrLean.CircularWindow

/-!
# The window identity in `numpy.roll` coordinates

`CircularWindow` states the identity for series shifted by arbitrary amounts.
This file restates it in the coordinates the Python code uses, so that the
statement can be checked against `drr_framework.circular_surrogates` line by
line:

* `roll x n a t` is `numpy.roll(x, a)[t] = x[(t - a) mod n]` on a record of
  length `n`;
* `circ x y n k` is `C[k] = ∑_{u<n} x[u] * y[(u + k) mod n]`, the table that
  `circular_cross_correlation` returns;
* the table is read at `(l + a_i - a_j) mod n`, written here with natural
  numbers as `(l + a_i % n + (n - a_j % n)) % n`, which is the index
  `(lag + shift) % n_rows` with `shift = a_i - a_j` in `_score_chunk`.
-/

namespace DrrLean

/-- `numpy.roll(x, a)` on a record of length `n`: `roll x n a t = x[(t - a) mod n]`. -/
def roll (x : Nat → Int) (n a t : Nat) : Int := x ((t + n - a % n) % n)

/-- The circular cross-correlation `C[k] = ∑_{u<n} x u * y (u + k)`. -/
def circ (x y : Nat → Int) (n k : Nat) : Int := rsum (fun u => x u * y (u + k)) 0 n

theorem rsum_congr {f g : Nat → Int} (h : ∀ t, f t = g t) (a m : Nat) :
    rsum f a m = rsum g a m := by
  have e : f = g := funext h
  rw [e]

/-- An `n`-periodic series only depends on its index modulo `n`. -/
theorem periodic_mod (x : Nat → Int) (n : Nat) (hx : ∀ t, x (t + n) = x t) (m : Nat) :
    x (m % n) = x m := by
  have key : ∀ q r, x (r + n * q) = x r := by
    intro q
    induction q with
    | zero => intro r; simp
    | succ q ih =>
      intro r
      have e : r + n * (q + 1) = (r + n * q) + n := by rw [Nat.mul_succ]; omega
      rw [e, hx, ih]
  have h := Nat.mod_add_div m n
  calc x (m % n) = x (m % n + n * (m / n)) := (key _ _).symm
    _ = x m := by rw [h]

/-- For a periodic series, `numpy.roll` by `a` is a shift by `n - a % n`. -/
theorem roll_eq_shift (x : Nat → Int) (n a : Nat) (hx : ∀ t, x (t + n) = x t) (hn : 0 < n)
    (t : Nat) : roll x n a t = x (t + (n - a % n)) := by
  unfold roll
  rw [periodic_mod x n hx]
  have lt := Nat.mod_lt a hn
  have e : t + n - a % n = t + (n - a % n) := by omega
  rw [e]

/-- The table is `n`-periodic in its index, so reading it at `k % n` is reading it at `k`. -/
theorem circ_mod (x y : Nat → Int) (n k : Nat) (hy : ∀ t, y (t + n) = y t) :
    circ x y n (k % n) = circ x y n k := by
  unfold circ
  apply rsum_congr
  intro u
  have e : (u + k % n) % n = (u + k) % n := by
    rw [Nat.add_mod u (k % n), Nat.mod_mod, ← Nat.add_mod]
  rw [← periodic_mod y n hy (u + k % n), e, periodic_mod y n hy]

/-- **The window identity for `numpy.roll`.** Roll the source by `a_i` and the
target by `a_j`. The lag-`l` overlap sum over the first `n - l` positions is
the table value at `(l + a_i - a_j) mod n` minus the `l` products at positions
`n - l, …, n - 1`. -/
theorem window_identity_numpy_roll (x y : Nat → Int) (n ai aj l : Nat)
    (hx : ∀ t, x (t + n) = x t) (hy : ∀ t, y (t + n) = y t) (hn : 0 < n) (hl : l ≤ n) :
    rsum (fun t => roll x n ai t * roll y n aj (t + l)) 0 (n - l)
      = circ x y n ((l + ai % n + (n - aj % n)) % n)
        - rsum (fun t => roll x n ai t * roll y n aj (t + l)) (n - l) l := by
  have lti := Nat.mod_lt ai hn
  -- Both rolled factors are shifts; the target shift is the source shift plus k.
  have shape : ∀ t, roll x n ai t * roll y n aj (t + l)
      = x (t + (n - ai % n)) * y (t + (n - ai % n) + (l + ai % n + (n - aj % n))) := by
    intro t
    rw [roll_eq_shift x n ai hx hn, roll_eq_shift y n aj hy hn]
    have e : t + (n - ai % n) + (l + ai % n + (n - aj % n)) = (t + l + (n - aj % n)) + n := by
      omega
    rw [e, hy]
  rw [rsum_congr shape, rsum_congr shape, circ_mod x y n _ hy]
  exact window_eq_circular_sub_wrapped x y n (n - ai % n) _ l hx hy hl

end DrrLean
