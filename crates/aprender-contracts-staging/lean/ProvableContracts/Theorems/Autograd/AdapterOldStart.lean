import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.Ring

/-!
# Rank collapse of the old LoRA A initialization

Analyzes the old deterministic initialization of matrix `A` in
`crates/aprender-core/src/transfer/lora.rs` (`LoRAAdapter::new`).

The old code filled a row-major tensor of shape `[rank, k]` with
`a_data[i] = ((i % 7) as f32 - 3.0) * 0.01` at flat index `i = r * k + c`. This deterministic
formula is a choice of the old initialization code, not a derivative. Because every row is one of
7 cyclic shifts of `(-3..3) * 0.01` and those 7 shifts sum to `0`, rows repeat with period 7 and
the resulting real matrix has rank at most 6 regardless of `rank` and `k`.

Nothing is claimed here about the replacement random initialization, nor about floating-point
rounding.
-/

namespace ProvableContracts.Autograd

/-- Entry `(r, c)` of the old deterministic LoRA `A` matrix with width `k`, stored row-major at
flat index `r * k + c`: `(((r * k + c) % 7) - 3) * 0.01`. This formula is a choice of the old
`LoRAAdapter::new` initialization, not a derivative. -/
noncomputable def oldAdapterStart (k r c : ℕ) : ℝ :=
  ((((r * k + c) % 7 : ℕ) : ℝ) - 3) * 0.01

/-- The `rank × k` real matrix formed by `oldAdapterStart`. Constructing `A` from this row-major
pattern was a choice of the old `LoRAAdapter::new`, not a derivative. -/
noncomputable def oldAdapterStartMatrix (rank k : ℕ) : Matrix (Fin rank) (Fin k) ℝ :=
  Matrix.of fun r c => oldAdapterStart k r c

/-- Shifting the row index by 7 leaves every entry unchanged, because `7 * k` is a multiple of 7.
Takes any width `k`, row index `r`, and column index `c` (no extra hypotheses). The modulo-7
pattern is a choice of the old code, not a derivative. -/
theorem oldAdapterStart_row_period_seven (k r c : ℕ) :
    oldAdapterStart k (r + 7) c = oldAdapterStart k r c := by
  unfold oldAdapterStart
  have heq : (r + 7) * k + c = r * k + c + 7 * k := by
    rw [Nat.add_mul, Nat.add_right_comm]
  have hmod : (r * k + c + 7 * k) % 7 = (r * k + c) % 7 := by omega
  rw [heq, hmod]

private noncomputable def oldAdapterShift (s c : ℕ) : ℝ :=
  ((((s + c) % 7 : ℕ) : ℝ) - 3) * 0.01

private lemma oldAdapterStart_eq_shift (k r c : ℕ) :
    oldAdapterStart k r c = oldAdapterShift ((r * k) % 7) c := by
  unfold oldAdapterStart oldAdapterShift
  have h : (r * k + c) % 7 = ((r * k) % 7 + c) % 7 := by omega
  rw [h]

private lemma mod7_sum_lt : ∀ m : ℕ, m < 7 →
    (0 + m) % 7 + (1 + m) % 7 + (2 + m) % 7 + (3 + m) % 7 +
    (4 + m) % 7 + (5 + m) % 7 + (6 + m) % 7 = 21
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ => rfl
  | _ + 7, hm => by omega

private lemma mod7_sum_eq (c : ℕ) :
    (0 + c) % 7 + (1 + c) % 7 + (2 + c) % 7 + (3 + c) % 7 +
    (4 + c) % 7 + (5 + c) % 7 + (6 + c) % 7 = 21 := by
  have h : ∀ k : ℕ, (k + c) % 7 = (k + c % 7) % 7 := fun k => by omega
  simp only [h]
  exact mod7_sum_lt (c % 7) (Nat.mod_lt c (by omega))

private lemma oldAdapterShift_six (c : ℕ) :
    oldAdapterShift 6 c = ∑ i : Fin 6, (-1 : ℝ) * oldAdapterShift i.val c := by
  rw [Fin.sum_univ_six]
  change oldAdapterShift 6 c =
    (-1 : ℝ) * oldAdapterShift 0 c + (-1 : ℝ) * oldAdapterShift 1 c +
    (-1 : ℝ) * oldAdapterShift 2 c + (-1 : ℝ) * oldAdapterShift 3 c +
    (-1 : ℝ) * oldAdapterShift 4 c + (-1 : ℝ) * oldAdapterShift 5 c
  unfold oldAdapterShift
  have hsum := congrArg (Nat.cast (R := ℝ)) (mod7_sum_eq c)
  simp only [Nat.cast_add, Nat.cast_ofNat] at hsum
  rw [eq_sub_of_add_eq' hsum]
  ring

private noncomputable def oldAdapterFactorU (rank k : ℕ) : Matrix (Fin rank) (Fin 6) ℝ :=
  Matrix.of fun r i =>
    if (r.val * k) % 7 = 6 then -1
    else if (r.val * k) % 7 = i.val then 1
    else 0

private noncomputable def oldAdapterFactorV (k : ℕ) : Matrix (Fin 6) (Fin k) ℝ :=
  Matrix.of fun i c => oldAdapterShift i.val c.val

private lemma oldAdapterStartMatrix_eq_mul (rank k : ℕ) :
    oldAdapterStartMatrix rank k = oldAdapterFactorU rank k * oldAdapterFactorV k := by
  ext r c
  rw [oldAdapterStartMatrix, Matrix.of_apply, oldAdapterStart_eq_shift, Matrix.mul_apply]
  simp only [oldAdapterFactorU, oldAdapterFactorV, Matrix.of_apply]
  by_cases h6 : (r.val * k) % 7 = 6
  · simp only [if_pos h6]
    rw [h6]
    exact oldAdapterShift_six c.val
  · simp only [if_neg h6]
    have hlt : (r.val * k) % 7 < 6 := by omega
    let j : Fin 6 := ⟨(r.val * k) % 7, hlt⟩
    symm
    rw [Finset.sum_eq_single j]
    · dsimp only [j]
      rw [if_pos rfl, one_mul]
    · intro i _ hij
      have hne : (r.val * k) % 7 ≠ i.val := fun h => hij (Fin.ext h.symm)
      rw [if_neg hne, zero_mul]
    · intro hj
      exact absurd (Finset.mem_univ j) hj

/-- The old LoRA `A` matrix always has rank at most `6`, for any `rank` and input width `k` (no
extra hypotheses). Every row lies in the span of the first 6 cyclic shifts of `(-3..3) * 0.01`,
since the 7th shift is the negated sum of the other 6. The old modulo-7 initialization is a choice
of the old code, not a derivative. -/
theorem oldAdapterStartMatrix_rank_le_six (rank k : ℕ) :
    (oldAdapterStartMatrix rank k).rank ≤ 6 := by
  rw [oldAdapterStartMatrix_eq_mul]
  calc (oldAdapterFactorU rank k * oldAdapterFactorV k).rank
      ≤ (oldAdapterFactorU rank k).rank := Matrix.rank_mul_le_left _ _
    _ ≤ Fintype.card (Fin 6) := Matrix.rank_le_card_width _
    _ = 6 := Fintype.card_fin 6

example :
    oldAdapterStartMatrix 8 16 0 = oldAdapterStartMatrix 8 16 7 ∧
    (oldAdapterStartMatrix 8 16).rank ≤ 6 := by
  refine ⟨?_, oldAdapterStartMatrix_rank_le_six 8 16⟩
  funext c
  simp only [oldAdapterStartMatrix, Matrix.of_apply]
  exact (oldAdapterStart_row_period_seven 16 0 c.val).symm

end ProvableContracts.Autograd
