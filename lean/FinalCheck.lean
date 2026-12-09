import DrrLean

/-!
The build fails unless each theorem the Python fast path relies on depends on
exactly the axioms recorded below. A `sorry`, an added `axiom` or
`native_decide` would change the message and break the build.
-/

/-- info: 'DrrLean.window_eq_circular_sub_wrapped' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms DrrLean.window_eq_circular_sub_wrapped

/-- info: 'DrrLean.source_segment_sum' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms DrrLean.source_segment_sum

/-- info: 'DrrLean.target_segment_sum' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms DrrLean.target_segment_sum

/-- info: 'DrrLean.rsum_rotate' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms DrrLean.rsum_rotate

/-- info: 'DrrLean.window_identity_numpy_roll' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms DrrLean.window_identity_numpy_roll

/-!
Concrete anchors. The definitions agree with the Python code on a small record,
by kernel evaluation (`decide`, not `native_decide`):

* `numpy.roll([3, -1, 4, 1, -5], 2) == [1, -5, 3, -1, 4]`;
* `circular_cross_correlation` of `[3, -1, 4, 1, -5]` against `[2, 7, -1, 8, 2]`
  is `[-7, 46, -36, 42, -9]`;
* rolled by 2 and 4, the lag-1 overlap sum is `-37`, the table value at
  `(1 + 2 - 4) mod 5 = 4` minus the wrapped product.
-/

namespace DrrLean.Anchor

def x (t : Nat) : Int := [3, -1, 4, 1, -5].getD (t % 5) 0
def y (t : Nat) : Int := [2, 7, -1, 8, 2].getD (t % 5) 0

example : (List.range 5).map (DrrLean.roll x 5 2) = [1, -5, 3, -1, 4] := by decide
example : (List.range 5).map (DrrLean.roll x 5 7) = [1, -5, 3, -1, 4] := by decide
example : (List.range 5).map (DrrLean.circ x y 5) = [-7, 46, -36, 42, -9] := by decide
example : (1 + 2 % 5 + (5 - 4 % 5)) % 5 = 4 := by decide
example : DrrLean.rsum (fun t => DrrLean.roll x 5 2 t * DrrLean.roll y 5 4 (t + 1)) 0 4 = -37 := by
  decide
example : DrrLean.circ x y 5 4 - DrrLean.rsum
    (fun t => DrrLean.roll x 5 2 t * DrrLean.roll y 5 4 (t + 1)) 4 1 = -37 := by
  decide

end DrrLean.Anchor

/-- The `numpy.roll` identity with `roll` and `circ` written out, so that the
statement can be read without their definitions. -/
theorem window_identity_pinned (x y : Nat → Int) (n ai aj l : Nat)
    (hx : ∀ t, x (t + n) = x t) (hy : ∀ t, y (t + n) = y t) (hn : 0 < n) (hl : l ≤ n) :
    DrrLean.rsum (fun t => x ((t + n - ai % n) % n) * y ((t + l + n - aj % n) % n)) 0 (n - l)
      = DrrLean.rsum (fun u => x u * y (u + (l + ai % n + (n - aj % n)) % n)) 0 n
        - DrrLean.rsum
            (fun t => x ((t + n - ai % n) % n) * y ((t + l + n - aj % n) % n)) (n - l) l :=
  DrrLean.window_identity_numpy_roll x y n ai aj l hx hy hn hl

/-- info: 'window_identity_pinned' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms window_identity_pinned
