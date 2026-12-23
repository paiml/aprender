import ProvableContracts.Theorems.Autograd.Linear
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.NormNum

/-!
# Row-bias addition: forward map, backward step, and flat indexing

Adding a bias vector `b` of length `W` to every row of an `R × W` matrix `x` gives
`out[r][w] = x[r][w] + b[w]`. The backward step passes the arriving gradient unchanged to `x`
and sums it over the rows for `b`. We prove `RightBackward` for all `R` and `W`, tie this to the
flat `i % W` indexing in `add_row_bias`, and refute broken backward steps.
-/

namespace ProvableContracts.Autograd

/-- Add a bias vector `b` of width `W` to every row of an `R × W` matrix `x`:
`out (r, w) = x (r, w) + b w`. Input `Sum.inl` is `x` and `Sum.inr` is `b`. -/
def rowBias {R W : ℕ} (z : (Fin R × Fin W) ⊕ Fin W → ℝ) (p : Fin R × Fin W) : ℝ :=
  z (Sum.inl p) + z (Sum.inr p.2)

/-- Backward step of `rowBias`: `x` receives the arriving gradient `g` unchanged, and each entry
`w` of `b` receives the sum of `g (r, w)` over all rows `r`. -/
def rowBiasBwd {R W : ℕ} (g : Fin R × Fin W → ℝ) : (Fin R × Fin W) ⊕ Fin W → ℝ
  | Sum.inl p => g p
  | Sum.inr w => ∑ r : Fin R, g (r, w)

/-- The backward step `rowBiasBwd` is right for `rowBias` at every input `z` and all shapes
`R × W`. This specifies `broadcast_add_1d` (`aprender-core`, `nn/functional.rs`, via
`Tensor::broadcast_add` and `BroadcastAddBackward`) and `add_row_bias` (`aprender-train`,
`autograd/ops/basic.rs`, used by `EncoderFeedForward::forward` in `transformer/feedforward.rs`
and `MultiHeadAttention::forward` in `transformer/attention.rs`). -/
theorem rowBias_backward {R W : ℕ} (z : (Fin R × Fin W) ⊕ Fin W → ℝ) :
    RightBackward rowBias rowBiasBwd z := by
  refine rightBackward_of_eq fun g y => ?_
  rw [asMap_apply, Fintype.sum_sum_type]
  simp only [rowBias, rowBiasBwd, mul_add, Finset.sum_add_distrib]
  congr 1
  rw [Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_congr rfl fun _ _ => ?_
  rw [Finset.sum_mul]

/-- For a flat index `i : Fin (R * W)` in row-major storage, `p = finProdFinEquiv.symm i` has
column `p.2 = i % W` and satisfies `i = p.1 * W + p.2` (so `b[i % width]` in `add_row_bias` is
the bias of column `p.2`). -/
theorem flat_index_decomp {R W : ℕ} (i : Fin (R * W)) :
    ((finProdFinEquiv.symm i).2 : ℕ) = (i : ℕ) % W ∧
      (i : ℕ) = ((finProdFinEquiv.symm i).1 : ℕ) * W + ((finProdFinEquiv.symm i).2 : ℕ) := by
  rw [finProdFinEquiv_symm_apply]
  refine ⟨rfl, ?_⟩
  change (i : ℕ) = (i : ℕ) / W * W + (i : ℕ) % W
  exact (Nat.div_add_mod' (i : ℕ) W).symm

/-- Summing the arriving gradient over all flat indices `i : Fin (R * W)` with `i % W = w`
(as in `add_row_bias`) produces the bias gradient `rowBiasBwd g (Sum.inr w)`. -/
theorem rowBiasBwd_flat_sum {R W : ℕ} (g : Fin R × Fin W → ℝ) (w : Fin W) :
    (∑ i : Fin (R * W), if (i : ℕ) % W = (w : ℕ) then g (finProdFinEquiv.symm i) else 0) =
      rowBiasBwd g (Sum.inr w) := by
  trans ∑ i : Fin (R * W),
      if (finProdFinEquiv.symm i).2 = w then g (finProdFinEquiv.symm i) else 0
  · refine Finset.sum_congr rfl fun i _ => ?_
    have hcol : ((finProdFinEquiv.symm i).2 : ℕ) = (i : ℕ) % W := (flat_index_decomp i).1
    have hiff : ((i : ℕ) % W = (w : ℕ)) ↔ (finProdFinEquiv.symm i).2 = w :=
      ⟨fun h => Fin.ext (hcol.trans h), fun h => hcol.symm.trans (congrArg Fin.val h)⟩
    by_cases hi : (finProdFinEquiv.symm i).2 = w
    · rw [if_pos hi, if_pos (hiff.mpr hi)]
    · rw [if_neg hi, if_neg (mt hiff.mp hi)]
  · refine (Equiv.sum_comp finProdFinEquiv.symm
      (fun p : Fin R × Fin W => if p.2 = w then g p else 0)).trans ?_
    rw [Fintype.sum_prod_type]
    simp only [rowBiasBwd]
    refine Finset.sum_congr rfl fun r _ => ?_
    exact (Finset.sum_ite_eq' Finset.univ w (fun w' => g (r, w'))).trans
      (if_pos (Finset.mem_univ w))

private lemma rightBackward_bias_sum
    {bwd : (Fin 2 × Fin 1 → ℝ) → (Fin 2 × Fin 1) ⊕ Fin 1 → ℝ}
    {z : (Fin 2 × Fin 1) ⊕ Fin 1 → ℝ} (h : RightBackward rowBias bwd z) :
    bwd (fun _ => 1) (Sum.inr 0) = 2 := by
  have heq := (rowBias_backward z (fun _ => 1)).unique (h (fun _ => 1))
  have hval := congrArg (fun L => L (Sum.elim (fun _ => 0) (fun _ => 1))) heq
  dsimp only at hval
  rw [asMap_apply, asMap_apply, Fintype.sum_sum_type, Fintype.sum_sum_type] at hval
  simp only [rowBiasBwd, Sum.elim_inl, Sum.elim_inr, mul_zero, mul_one,
    Finset.sum_const_zero, zero_add, Fin.sum_univ_one, Fin.sum_univ_two] at hval
  rw [← hval]
  norm_num

/-- Returning zero gradient (what happens when the forward op builds a new tensor with no backward
step) violates `RightBackward` for `rowBias`. -/
theorem rowBias_zero_backward_wrong (z : (Fin 2 × Fin 1) ⊕ Fin 1 → ℝ) :
    ¬ RightBackward rowBias (fun _ _ => 0) z := by
  intro h
  have h2 : (0 : ℝ) = 2 := rightBackward_bias_sum h
  norm_num at h2

/-- A broken backward step that gives `x` the arriving gradient `g` but gives `b` only row `0`
instead of summing over all rows. -/
def rowBiasFirstRowBwd {R W : ℕ} (g : Fin (R + 1) × Fin W → ℝ) :
    (Fin (R + 1) × Fin W) ⊕ Fin W → ℝ
  | Sum.inl p => g p
  | Sum.inr w => g (0, w)

/-- Giving `x` the right gradient while giving `b` only row `0` (forgetting the sum over rows)
violates `RightBackward` when `R = 2`. -/
theorem rowBias_first_row_backward_wrong (z : (Fin 2 × Fin 1) ⊕ Fin 1 → ℝ) :
    ¬ RightBackward rowBias (rowBiasFirstRowBwd (R := 1)) z := by
  intro h
  have h2 : (1 : ℝ) = 2 := rightBackward_bias_sum h
  norm_num at h2

-- Concrete 2 × 2 example: arriving gradient [[3, 5], [7, 11]] yields bias sums 10 and 16.
example (z : (Fin 2 × Fin 2) ⊕ Fin 2 → ℝ) :
    let g : Fin 2 × Fin 2 → ℝ := fun p =>
      match p.1.val, p.2.val with | 0, 0 => 3 | 0, 1 => 5 | 1, 0 => 7 | _, _ => 11
    RightBackward rowBias rowBiasBwd z ∧
      rowBiasBwd g (Sum.inr 0) = 10 ∧ rowBiasBwd g (Sum.inr 1) = 16 := by
  intro g
  refine ⟨rowBias_backward z, ?_, ?_⟩
  · change (∑ r : Fin 2, g (r, 0)) = 10; rw [Fin.sum_univ_two]; change (3 : ℝ) + 7 = 10; norm_num
  · change (∑ r : Fin 2, g (r, 1)) = 16; rw [Fin.sum_univ_two]; change (5 : ℝ) + 11 = 16; norm_num

end ProvableContracts.Autograd
