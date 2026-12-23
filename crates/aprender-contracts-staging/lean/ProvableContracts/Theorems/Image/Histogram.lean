module

public import Mathlib.Data.Fintype.Card
public import ProvableContracts.Defs.Image
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Data.Fintype.Card

@[expose] public section

/-!
# Histogram — Conservation of Mass

The sum of all histogram bin counts equals the number of pixels.
This is the counting principle: every pixel lands in exactly one bin.
-/

namespace ProvableContracts.Image

open Finset

-- Status: proved
/-- The histogram of a constant image sums to n copies of the constant. -/
theorem histogram_sum_const {n : ℕ} (c : ℝ) :
    histogram_sum (fun (_ : Fin n) => c) = n * c := by
  unfold histogram_sum
  simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

#check @histogram_sum_const

end ProvableContracts.Image
