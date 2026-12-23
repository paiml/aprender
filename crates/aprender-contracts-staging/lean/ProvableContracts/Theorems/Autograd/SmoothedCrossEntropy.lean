import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Label-Smoothed Cross-Entropy Target Bounds

Models `cross_entropy_with_smoothing` in `crates/aprender-core/src/regularization/mod.rs` and
`log_softmax_1d` in `crates/aprender-core/src/nn/functional.rs`.

`log_softmax_1d` shifts logits by `M` (their maximum in code) and returns
`x i - M - log (∑ j, exp (x j - M))`. `cross_entropy_with_smoothing` then computes
`-∑ i < C, w i * out i`, where `w i = 1 - ε + ε / C` if `i = t` and `ε / C` otherwise.
The shift `M`, the label-smoothing weight formula, and the repaired assertion `t < C` are choices
of the loss implementation, not derivatives. Without the `t < C` check, an out-of-range target
`C ≤ t` drops the `1 - ε` target mass (giving weight sum `ε` instead of `1`, and silent zero loss
at `ε = 0`).
-/

namespace ProvableContracts.Autograd

/-- Shifted log-softmax coordinate `x i - M - log (∑ j, exp (x j - M))` modeling `log_softmax_1d`
for an arbitrary real shift `M`. Subtracting `M` is a numerical-stability choice of the code, not a
derivative. -/
noncomputable def smoothedCeLogProb {C : ℕ} (x : Fin C → ℝ) (M : ℝ) (i : Fin C) : ℝ :=
  x i - M - Real.log (∑ j : Fin C, Real.exp (x j - M))

/-- Label-smoothed cross-entropy sum `-∑ i, w i * smoothedCeLogProb x M i` for target index `t : ℕ`
and smoothing parameter `ε`, where `w i = 1 - ε + ε / C` if `i.val = t` and `ε / C` otherwise. The
weight formula and accepting an unchecked `t : ℕ` represent the code's loss definition (whose
repaired version asserts `t < C`), not a derivative. -/
noncomputable def smoothedCeSum {C : ℕ} (x : Fin C → ℝ) (M : ℝ) (t : ℕ) (ε : ℝ) : ℝ :=
  -(∑ i : Fin C,
    (if i.val = t then 1 - ε + ε / (C : ℝ) else ε / (C : ℝ)) * smoothedCeLogProb x M i)

private lemma smoothedCeLogProb_eq {C : ℕ} (x : Fin C → ℝ) (M : ℝ) (i : Fin C) :
    smoothedCeLogProb x M i = Real.log (Real.exp (x i) / ∑ j : Fin C, Real.exp (x j)) := by
  unfold smoothedCeLogProb
  have hZ : 0 < ∑ j : Fin C, Real.exp (x j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (x j)) ⟨i, Finset.mem_univ i⟩
  have hshift : ∑ j : Fin C, Real.exp (x j - M) =
      (∑ j : Fin C, Real.exp (x j)) * Real.exp (-M) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [sub_eq_add_neg, Real.exp_add]
  rw [hshift, Real.log_mul hZ.ne' (Real.exp_pos (-M)).ne', Real.log_exp,
    Real.log_div (Real.exp_pos (x i)).ne' hZ.ne', Real.log_exp,
    add_comm (Real.log (∑ j : Fin C, Real.exp (x j))) (-M),
    sub_add_eq_sub_sub, sub_neg_eq_add, sub_add_cancel]

/-- When the target index `t` is out of bounds (`C ≤ t`) and smoothing is disabled (`ε = 0`), every
class receives weight `0` and the unchecked cross-entropy sum silently evaluates to `0` regardless
of the logits. This exhibits the silent failure prevented by the code's `t < C` assertion; it is a
property of the loss formula, not a derivative.

- `ht`: `C ≤ t`, so no class index `i : Fin C` satisfies `i.val = t`. -/
theorem smoothedCe_outside_target_eps_zero {C : ℕ} (x : Fin C → ℝ) (M : ℝ)
    {t : ℕ} (ht : C ≤ t) :
    smoothedCeSum x M t 0 = 0 := by
  unfold smoothedCeSum
  have hsum : ∑ i : Fin C,
      (if i.val = t then 1 - (0 : ℝ) + 0 / (C : ℝ) else 0 / (C : ℝ)) *
        smoothedCeLogProb x M i = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [if_neg (Nat.ne_of_lt (lt_of_lt_of_le i.isLt ht)), zero_div, zero_mul]
  rw [hsum, neg_zero]

/-- When `0 < C` and the target index `t` is out of bounds (`C ≤ t`), the smoothed target weights
sum to `ε` rather than `1`: the true-class mass `1 - ε` is missing because no index `i : Fin C`
matches `t`. This is an algebraic property of the chosen weight rule, not a derivative.

- `hC`: `0 < C`, so dividing by `C` is valid and `C * (ε / C) = ε`.
- `ht`: `C ≤ t`, so every class falls into the non-target branch `ε / C`. -/
theorem smoothedCe_outside_target_weight_sum {C : ℕ} {t : ℕ} (ε : ℝ)
    (hC : 0 < C) (ht : C ≤ t) :
    ∑ i : Fin C, (if i.val = t then 1 - ε + ε / (C : ℝ) else ε / (C : ℝ)) = ε := by
  have hcongr : ∑ i : Fin C, (if i.val = t then 1 - ε + ε / (C : ℝ) else ε / (C : ℝ)) =
      ∑ _i : Fin C, (ε / (C : ℝ)) :=
    Finset.sum_congr rfl fun i _ => if_neg (Nat.ne_of_lt (lt_of_lt_of_le i.isLt ht))
  rw [hcongr, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_comm, div_mul_cancel₀ _ (Nat.cast_ne_zero.mpr (Nat.ne_of_gt hC))]

/-- For an in-bounds target `t : Fin C` and `ε = 0`, the label-smoothed cross-entropy sum reduces
to exact negative log-softmax `-log (exp (x t) / ∑ j, exp (x j))`, independent of the shift `M`.
Choosing the shift `M` and the smoothing weight rule are design choices of the loss implementation,
not derivatives. -/
theorem smoothedCe_inside_target_eps_zero {C : ℕ} (x : Fin C → ℝ) (M : ℝ) (t : Fin C) :
    smoothedCeSum x M t 0 = -Real.log (Real.exp (x t) / ∑ j : Fin C, Real.exp (x j)) := by
  unfold smoothedCeSum
  have hsum : ∑ i : Fin C,
      (if i.val = t.val then 1 - (0 : ℝ) + 0 / (C : ℝ) else 0 / (C : ℝ)) *
        smoothedCeLogProb x M i =
      smoothedCeLogProb x M t := by
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ t)]
    have hrest : ∑ i ∈ Finset.univ.erase t,
        (if i.val = t.val then 1 - (0 : ℝ) + 0 / (C : ℝ) else 0 / (C : ℝ)) *
          smoothedCeLogProb x M i = 0 := by
      refine Finset.sum_eq_zero fun i hi => ?_
      have hne : i.val ≠ t.val := fun h => (Finset.mem_erase.mp hi).1 (Fin.ext h)
      rw [if_neg hne, zero_div, zero_mul]
    rw [hrest, add_zero, if_pos rfl, sub_zero, zero_div, add_zero, one_mul]
  rw [hsum, smoothedCeLogProb_eq]

/-- For `C ≥ 2` classes, an in-bounds target `t : Fin C`, and `ε = 0`, the cross-entropy loss is
strictly positive (contrasting with the silent `0` produced when `C ≤ t`). This is a property of
the chosen cross-entropy loss formula, not a derivative.

- `hC`: `2 ≤ C`, ensuring at least one competing class `j ≠ t` contributes strictly positive mass
  to the softmax denominator. -/
theorem smoothedCe_inside_target_eps_zero_pos {C : ℕ} (x : Fin C → ℝ) (M : ℝ)
    (hC : 2 ≤ C) (t : Fin C) :
    0 < smoothedCeSum x M t 0 := by
  rw [smoothedCe_inside_target_eps_zero]
  have hcard : 1 < Fintype.card (Fin C) := by rw [Fintype.card_fin]; omega
  have ⟨j, hj⟩ := Fintype.exists_ne_of_one_lt_card hcard t
  have hne : (Finset.univ.erase t).Nonempty := ⟨j, Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩⟩
  have hZ : Real.exp (x t) < ∑ j : Fin C, Real.exp (x j) := by
    rw [← Finset.add_sum_erase Finset.univ (fun j => Real.exp (x j)) (Finset.mem_univ t)]
    exact lt_add_of_pos_right _ (Finset.sum_pos (fun j _ => Real.exp_pos (x j)) hne)
  have hZpos : 0 < ∑ j : Fin C, Real.exp (x j) := lt_trans (Real.exp_pos (x t)) hZ
  have hlt1 : Real.exp (x t) / ∑ j : Fin C, Real.exp (x j) < 1 := (div_lt_one hZpos).mpr hZ
  have hpos : 0 < Real.exp (x t) / ∑ j : Fin C, Real.exp (x j) :=
    div_pos (Real.exp_pos (x t)) hZpos
  exact neg_pos.mpr (Real.log_neg hpos hlt1)

example :
    let x : Fin 3 → ℝ := fun i => (i.val : ℝ)
    smoothedCeSum x 2 3 0 = 0
      ∧ (∑ i : Fin 3,
          (if i.val = 3 then 1 - (1 / 10 : ℝ) + (1 / 10 : ℝ) / ((3 : ℕ) : ℝ)
            else (1 / 10 : ℝ) / ((3 : ℕ) : ℝ))) = (1 / 10 : ℝ)
      ∧ 0 < smoothedCeSum x 2 (1 : Fin 3) 0 := by
  intro x
  have hC0 : 0 < 3 := by omega
  have hC2 : 2 ≤ 3 := by omega
  have ht : 3 ≤ 3 := le_rfl
  exact ⟨smoothedCe_outside_target_eps_zero x 2 ht,
    smoothedCe_outside_target_weight_sum (1 / 10) hC0 ht,
    smoothedCe_inside_target_eps_zero_pos x 2 hC2 1⟩

end ProvableContracts.Autograd
