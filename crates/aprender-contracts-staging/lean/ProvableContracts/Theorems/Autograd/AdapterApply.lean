import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Low-Rank Weight Adapter: Forward Apply and Backward Step
Models `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`):
`W + (B * A).mul_scalar(s)` (`s = alpha / rank`, `W : d x k`, `B : d x r`, `A : r x k`).
`apply` acts on weights, not layer inputs; training `W` is up to the caller.
All statements are over `ℝ`; f32 rounding and code-to-formula match are tested, not proved.
-/

namespace ProvableContracts.Autograd
open Matrix Finset

variable {d r k : ℕ} (s : ℝ) (W : Matrix (Fin d) (Fin k) ℝ)
  (B : Matrix (Fin d) (Fin r) ℝ) (A : Matrix (Fin r) (Fin k) ℝ) (G : Matrix (Fin d) (Fin k) ℝ)

/-- `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`): `W + s • (B * A)`. -/
noncomputable def adapterApply : Matrix (Fin d) (Fin k) ℝ := W + s • (B * A)
/-- Backward step of `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`) for
`(B, A)` and arriving gradient `G`: `(s • (G * Aᵀ), s • (Bᵀ * G))`. -/
noncomputable def adapterApplyBwd : Matrix (Fin d) (Fin r) ℝ × Matrix (Fin r) (Fin k) ℝ :=
  (s • (G * Aᵀ), s • (Bᵀ * G))

/-- Models `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`) on the sum type of
`(B, A)` entries: `adapterApplyBwd` satisfies `RightBackward` for all sizes, `s, W, B, A, G`. -/
theorem adapterApply_rightBackward : RightBackward
    (fun (y : (Fin d × Fin r) ⊕ (Fin r × Fin k) → ℝ) (ij : Fin d × Fin k) =>
      adapterApply s W (Matrix.of fun i p => y (Sum.inl (i, p)))
        (Matrix.of fun p j => y (Sum.inr (p, j))) ij.1 ij.2)
    (fun g => let ba := adapterApplyBwd s B A (Matrix.of fun i j => g (i, j))
      Sum.elim (fun p => ba.1 p.1 p.2) (fun p => ba.2 p.1 p.2))
    (Sum.elim (fun p => B p.1 p.2) (fun p => A p.1 p.2)) := by
  intro g
  set x := Sum.elim (fun p : Fin d × Fin r => B p.1 p.2) (fun p : Fin r × Fin k => A p.1 p.2)
  let pr := ContinuousLinearMap.proj (R := ℝ)
    (φ := fun _ : (Fin d × Fin r) ⊕ (Fin r × Fin k) => ℝ)
  have hsum := HasFDerivAt.fun_sum fun (ij : Fin d × Fin k) (_ : ij ∈ univ) =>
    ((hasFDerivAt_const (W ij.1 ij.2) x).add
      ((HasFDerivAt.fun_sum fun (p : Fin r) (_ : p ∈ univ) =>
        (pr (Sum.inl (ij.1, p))).hasFDerivAt.mul
          (pr (Sum.inr (p, ij.2))).hasFDerivAt).const_mul s)).const_mul (g ij)
  convert hsum using 1
  ext v
  simp only [asMap, ContinuousLinearMap.sum_apply, pr, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.add_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, zero_add]
  rw [Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [Sum.elim_inl, Sum.elim_inr, adapterApplyBwd, Matrix.smul_apply, Matrix.mul_apply,
    Matrix.transpose_apply, Matrix.of_apply, smul_eq_mul, x]
  simp_rw [mul_sum, sum_mul, mul_add, sum_add_distrib]; rw [add_comm]; congr 1
  · trans ∑ i, ∑ p, ∑ j, s * (B i p * g (i, j)) * v (Sum.inr (p, j))
    · symm; rw [sum_comm]; exact sum_congr rfl fun _ _ => sum_comm
    · refine sum_congr rfl fun _ _ => ?_; rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  · refine sum_congr rfl fun _ _ => ?_; rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`) at `new()` init: hypothesis
`hB` (`B = 0`; when `B ≠ 0`, `apply` adds `s • (B * A)` to `W`) gives `W` and `W.mulVec x`. -/
theorem adapterApply_zero_b (hB : B = 0) :
    adapterApply s W B A = W ∧ ∀ x : Fin k → ℝ, (adapterApply s W B A).mulVec x = W.mulVec x := by
  subst hB; have h : adapterApply s W 0 A = W := by simp [adapterApply]
  exact ⟨h, fun x => congrArg (·.mulVec x) h⟩
example : let I : Matrix (Fin 1) (Fin 1) ℝ := 1
    adapterApply 2 I 0 I = I ∧ ∀ x, (adapterApply 2 I 0 I).mulVec x = I.mulVec x :=
  adapterApply_zero_b 2 1 0 1 rfl
/-- `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`) backward on `B`: hypothesis
`hA` (`A = 0`; if `A ≠ 0` as in `new()`, `dL/dB = s • (G * Aᵀ)` can be nonzero) gives `0`. -/
theorem adapterApply_gradB_of_zero_a (hA : A = 0) : (adapterApplyBwd s B A G).1 = 0 := by
  subst hA; unfold adapterApplyBwd; rw [Matrix.transpose_zero, Matrix.mul_zero, smul_zero]
example : (adapterApplyBwd (2 : ℝ) (1 : Matrix (Fin 1) (Fin 1) ℝ) (0 : Matrix (Fin 1) (Fin 1) ℝ)
    1).1 = 0 := adapterApply_gradB_of_zero_a 2 1 0 1 rfl
/-- `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`) backward on `B`: hypotheses
`hs` (`s ≠ 0`), `hr` (`0 < r`), `hG` (`G ≠ 0`); if any fails `dL/dB = 0` for all `A`. Otherwise
some `A'` gives `dL/dB ≠ 0` (why `new()` initializes `A` nonzero). -/
theorem adapterApply_gradB_ne_zero (hs : s ≠ 0) (hr : 0 < r) (hG : G ≠ 0) :
    ∃ A' : Matrix (Fin r) (Fin k) ℝ, (adapterApplyBwd s B A' G).1 ≠ 0 := by
  obtain ⟨i₀, j₀, hGij⟩ : ∃ i j, G i j ≠ 0 := by
    by_contra h; exact hG (Matrix.ext fun i j => by by_contra hij; exact h ⟨i, j, hij⟩)
  refine ⟨Matrix.of fun _ j => if j = j₀ then 1 else 0, fun h0 => ?_⟩
  have he := congrFun (congrFun h0 i₀) ⟨0, hr⟩
  simp only [adapterApplyBwd, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply,
    Matrix.zero_apply, smul_eq_mul, Matrix.of_apply] at he
  rw [sum_eq_single j₀ (fun j _ hj => by rw [if_neg hj, mul_zero])
    (fun h => absurd (mem_univ j₀) h), if_pos rfl, mul_one] at he
  exact mul_ne_zero hs hGij he
example : ∃ A' : Matrix (Fin 1) (Fin 1) ℝ,
    (adapterApplyBwd (2 : ℝ) (0 : Matrix (Fin 1) (Fin 1) ℝ) A' 1).1 ≠ 0 :=
  adapterApply_gradB_ne_zero 2 0 (1 : Matrix (Fin 1) (Fin 1) ℝ) (by norm_num) Nat.one_pos
    fun h => by have h0 := congrFun (congrFun h 0) 0; simp at h0
/-- `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`) backward on `A`: hypothesis
`hB` (`B = 0` at `new()`; if `B ≠ 0`, `dL/dA = s • (Bᵀ * G)` can be nonzero) gives `dL/dA = 0`. -/
theorem adapterApply_gradA_of_zero_b (hB : B = 0) : (adapterApplyBwd s B A G).2 = 0 := by
  subst hB; unfold adapterApplyBwd; rw [Matrix.transpose_zero, Matrix.zero_mul, smul_zero]
example : (adapterApplyBwd (2 : ℝ) (0 : Matrix (Fin 1) (Fin 1) ℝ) (1 : Matrix (Fin 1) (Fin 1) ℝ)
    1).2 = 0 := adapterApply_gradA_of_zero_b 2 0 1 1 rfl
/-- Plain GD step (no optimiser state) on `LoRAAdapter::apply`
(`crates/aprender-core/src/transfer/lora.rs`). `hA, hB`: equal `A`-rows and `B`-cols (avoided by
`new()` random normal `A`); one step preserves both for all `lr, G`. -/
theorem adapterApply_equal_rows_step (lr : ℝ)
    (hA : ∀ p₁ p₂ : Fin r, ∀ j : Fin k, A p₁ j = A p₂ j)
    (hB : ∀ i : Fin d, ∀ p₁ p₂ : Fin r, B i p₁ = B i p₂) :
    let ba := adapterApplyBwd s B A G
    (∀ p₁ p₂ : Fin r, ∀ j : Fin k, (A - lr • ba.2) p₁ j = (A - lr • ba.2) p₂ j) ∧
    (∀ i : Fin d, ∀ p₁ p₂ : Fin r, (B - lr • ba.1) i p₁ = (B - lr • ba.1) i p₂) := by
  refine ⟨fun p₁ p₂ j => ?_, fun i p₁ p₂ => ?_⟩ <;>
    simp only [adapterApplyBwd, Matrix.sub_apply, Matrix.smul_apply, Matrix.mul_apply,
      Matrix.transpose_apply, smul_eq_mul]
  · rw [hA p₁ p₂ j, sum_congr rfl fun i _ => congrArg (· * G i j) (hB i p₁ p₂)]
  · rw [hB i p₁ p₂, sum_congr rfl fun j _ => congrArg (G i j * ·) (hA p₁ p₂ j)]
example : let A : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun _ _ => 1
    let ba := adapterApplyBwd (1 : ℝ) (0 : Matrix (Fin 2) (Fin 2) ℝ) A 1
    (∀ p₁ p₂ j, (A - (1 : ℝ) • ba.2) p₁ j = (A - (1 : ℝ) • ba.2) p₂ j) ∧
    (∀ i p₁ p₂, (0 - (1 : ℝ) • ba.1) i p₁ = (0 - (1 : ℝ) • ba.1) i p₂) :=
  adapterApply_equal_rows_step 1 0 (Matrix.of fun _ _ => 1) 1 1
    (fun _ _ _ => rfl) (fun _ _ _ => rfl)
/-- `A` in `LoRAAdapter::apply` (`crates/aprender-core/src/transfer/lora.rs`): hypothesis `hA`
(all rows of `A` equal; without it, `new()` random normal `A` can reach rank `min r k`). -/
theorem adapterApply_rank_le_one_of_equal_rows
    (hA : ∀ p₁ p₂ : Fin r, ∀ j : Fin k, A p₁ j = A p₂ j) : Matrix.rank A ≤ 1 := by
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (Matrix.rank_le_height A).trans (Nat.zero_le 1)
  · let u : Matrix (Fin r) (Fin 1) ℝ := Matrix.of fun _ _ => 1
    let v : Matrix (Fin 1) (Fin k) ℝ := Matrix.of fun _ j => A ⟨0, hr⟩ j
    have huv : A = u * v := Matrix.ext fun p j => by
      rw [Matrix.mul_apply, Fin.sum_univ_one]; simpa [u, v] using hA p ⟨0, hr⟩ j
    rw [huv]; exact (Matrix.rank_mul_le_left u v).trans (Matrix.rank_le_width u)
example : Matrix.rank (Matrix.of fun (_ : Fin 2) (_ : Fin 2) => (1 : ℝ)) ≤ 1 :=
  adapterApply_rank_le_one_of_equal_rows (Matrix.of fun _ _ => 1) (fun _ _ _ => rfl)

end ProvableContracts.Autograd
