import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.BigOperators.Field

/-! # Norm Family Backward Gradient Flow (`norm-backward-gradflow-v1`)
Genuine Mathlib `HasDerivAt` proofs for LayerNorm, RMSNorm, BatchNorm1d (train), GroupNorm, and gradcheck non-tautologicality. -/
namespace ProvableContracts.Theorems.Training.NormBackwardGradflow

noncomputable def vecMean {m : ℕ} (x : Fin m → ℝ) : ℝ := (∑ i : Fin m, x i) / (m : ℝ)
noncomputable def stdVar {m : ℕ} (x : Fin m → ℝ) : ℝ := (∑ i : Fin m, (x i - vecMean x) ^ 2) / (m : ℝ)
noncomputable def stdDev {m : ℕ} (ε : ℝ) (x : Fin m → ℝ) : ℝ := Real.sqrt (stdVar x + ε)
noncomputable def stdNorm {m : ℕ} (ε : ℝ) (x : Fin m → ℝ) (i : Fin m) : ℝ := (x i - vecMean x) / stdDev ε x
noncomputable def rmsVal {m : ℕ} (ε : ℝ) (x : Fin m → ℝ) : ℝ := Real.sqrt ((∑ i : Fin m, x i ^ 2) / (m : ℝ) + ε)
noncomputable def rmsNorm {m : ℕ} (ε : ℝ) (x : Fin m → ℝ) (i : Fin m) : ℝ := x i / rmsVal ε x
def affineNormLoss {m : ℕ} (g xHat γ β : Fin m → ℝ) : ℝ := ∑ i : Fin m, g i * (γ i * xHat i + β i)

lemma nbg_update_deriv {m : ℕ} (x : Fin m → ℝ) (k i : Fin m) :
    HasDerivAt (fun t => Function.update x k t i) (if i = k then (1 : ℝ) else 0) (x k) := by
  by_cases h : i = k <;> simp [Function.update, h, hasDerivAt_id', hasDerivAt_const]
lemma nbg_sum_centered {m : ℕ} (hm : 0 < m) (x : Fin m → ℝ) : ∑ i : Fin m, (x i - vecMean x) = 0 := by
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  simp [vecMean, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ]; field_simp [hm0]; ring
lemma nbg_stdVar_add_pos {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) (x : Fin m → ℝ) : 0 < stdVar x + ε := by
  have : 0 ≤ stdVar x := div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity); linarith
lemma nbg_affine_gamma_deriv {B m : ℕ} (g xHat : Fin B → Fin m → ℝ) (γ β : Fin m → ℝ) (k : Fin m) :
    HasDerivAt (fun t => ∑ b : Fin B, affineNormLoss (g b) (xHat b) (Function.update γ k t) β)
      (∑ b : Fin B, g b k * xHat b k) (γ k) :=
  HasDerivAt.fun_sum fun b _ => by
    simpa [affineNormLoss] using HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) =>
      (((nbg_update_deriv γ k i).mul_const (xHat b i)).add (hasDerivAt_const _ _)).const_mul (g b i)
lemma nbg_scalar_affine_deriv {m : ℕ} (g xHat : Fin m → ℝ) (γ β : ℝ) :
    HasDerivAt (fun t => ∑ i : Fin m, g i * (t * xHat i + β)) (∑ i : Fin m, g i * xHat i) γ ∧
    HasDerivAt (fun t => ∑ i : Fin m, g i * (γ * xHat i + t)) (∑ i : Fin m, g i) β :=
  ⟨by simpa using HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => (((hasDerivAt_id γ).mul_const (xHat i)).add_const β).const_mul (g i),
   by simpa using HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((hasDerivAt_const β (γ * xHat i)).add (hasDerivAt_id β)).const_mul (g i)⟩

lemma nbg_stdNorm_input_deriv {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) (g' x : Fin m → ℝ) (k : Fin m) :
    HasDerivAt (fun t => ∑ i : Fin m, g' i * stdNorm ε (Function.update x k t) i)
      ((1 / stdDev ε x) * (g' k - vecMean g' - stdNorm ε x k * vecMean (fun i => g' i * stdNorm ε x i))) (x k) := by
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hvpos := nbg_stdVar_add_pos hm hε x; have hσ0 : stdDev ε x ≠ 0 := (Real.sqrt_pos.mpr hvpos).ne'
  let u := Function.update x k
  have hμ : HasDerivAt (fun t => vecMean (u t)) (1 / (m : ℝ)) (x k) := by
    simpa [vecMean] using (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => nbg_update_deriv x k i).div_const (m : ℝ)
  have hv : HasDerivAt (fun t => stdVar (u t)) (2 * (x k - vecMean x) / (m : ℝ)) (x k) := by
    have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) =>
      (by simpa [u, Function.update_eq_self] using (((nbg_update_deriv x k i).sub hμ).pow 2) :
        HasDerivAt (fun t => (u t i - vecMean (u t)) ^ 2)
          ((2 : ℝ) * (x i - vecMean x) ^ (2 - 1) * ((if i = k then (1 : ℝ) else 0) - 1 / (m : ℝ))) (x k))
    have hrew : ∀ i : Fin m, (2 : ℝ) * (x i - vecMean x) ^ (2 - 1) * ((if i = k then (1 : ℝ) else 0) - 1 / (m : ℝ)) =
        (if i = k then 2 * (x i - vecMean x) else 0) - (2 / (m : ℝ)) * (x i - vecMean x) := fun i => by
      by_cases hik : i = k <;> simp [hik] <;> ring
    have hsimp : (∑ i : Fin m, (2 : ℝ) * (x i - vecMean x) ^ (2 - 1) * ((if i = k then (1 : ℝ) else 0) - 1 / (m : ℝ))) =
        2 * (x k - vecMean x) := by simp_rw [hrew]; simp [Finset.sum_sub_distrib, ← Finset.mul_sum, nbg_sum_centered hm x]
    rw [hsimp] at hsum; simpa [stdVar] using hsum.div_const (m : ℝ)
  have hσ : HasDerivAt (fun t => stdDev ε (u t)) (stdNorm ε x k / (m : ℝ)) (x k) := by
    have hval : (2 * (x k - vecMean x) / (m : ℝ)) / (2 * Real.sqrt (stdVar x + ε)) = stdNorm ε x k / (m : ℝ) := by
      simp only [stdNorm, stdDev]; field_simp [hm0, hσ0]
    simpa [stdDev, u, Function.update_eq_self, hval] using (hv.add_const ε).sqrt (by simpa [u, Function.update_eq_self] using hvpos.ne')
  convert HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => (by simpa [stdNorm, u, Function.update_eq_self] using
    (((nbg_update_deriv x k i).sub hμ).div hσ (by simpa [u, Function.update_eq_self] using hσ0)).const_mul (g' i) :
    HasDerivAt (fun t => g' i * stdNorm ε (u t) i) (g' i * ((((if i = k then (1 : ℝ) else 0) - 1 / (m : ℝ)) * stdDev ε x -
      (x i - vecMean x) * (stdNorm ε x k / (m : ℝ))) / stdDev ε x ^ 2)) (x k)) using 1
  have hsplit : ∀ i : Fin m, g' i * ((((if i = k then (1 : ℝ) else 0) - 1 / (m : ℝ)) * stdDev ε x -
      (x i - vecMean x) * (stdNorm ε x k / (m : ℝ))) / stdDev ε x ^ 2) =
      (1 / stdDev ε x) * ((if i = k then g' i else 0) - g' i / (m : ℝ) - stdNorm ε x k * (g' i * stdNorm ε x i / (m : ℝ))) :=
    fun i => by by_cases hik : i = k <;> simp [hik, stdNorm] <;> field_simp [hm0, hσ0]
  simp_rw [hsplit]; simp only [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, vecMean, ← Finset.sum_div]

lemma nbg_rmsNorm_input_deriv {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) (g' x : Fin m → ℝ) (k : Fin m) :
    HasDerivAt (fun t => ∑ i : Fin m, g' i * rmsNorm ε (Function.update x k t) i)
      ((1 / rmsVal ε x) * (g' k - rmsNorm ε x k * vecMean (fun i => g' i * rmsNorm ε x i))) (x k) := by
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hrpos : 0 < (∑ i : Fin m, x i ^ 2) / (m : ℝ) + ε := by
    have : 0 ≤ (∑ i : Fin m, x i ^ 2) / (m : ℝ) := div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity); linarith
  have hr0 : rmsVal ε x ≠ 0 := (Real.sqrt_pos.mpr hrpos).ne'; let u := Function.update x k
  have hsq : HasDerivAt (fun t => (∑ i : Fin m, u t i ^ 2) / (m : ℝ) + ε) (2 * x k / (m : ℝ)) (x k) := by
    have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => (by simpa [u, Function.update_eq_self] using
      ((nbg_update_deriv x k i).pow 2) : HasDerivAt (fun t => u t i ^ 2) ((2 : ℝ) * x i ^ (2 - 1) * (if i = k then (1 : ℝ) else 0)) (x k))
    have hsimp : (∑ i : Fin m, (2 : ℝ) * x i ^ (2 - 1) * (if i = k then (1 : ℝ) else 0)) = 2 * x k := by simp [mul_ite]
    rw [hsimp] at hsum; exact (hsum.div_const (m : ℝ)).add_const ε
  have hr : HasDerivAt (fun t => rmsVal ε (u t)) (rmsNorm ε x k / (m : ℝ)) (x k) := by
    have hval : (2 * x k / (m : ℝ)) / (2 * Real.sqrt ((∑ i : Fin m, x i ^ 2) / (m : ℝ) + ε)) = rmsNorm ε x k / (m : ℝ) := by
      simp only [rmsNorm, rmsVal]; field_simp [hm0, hr0]
    simpa [rmsVal, u, Function.update_eq_self, hval] using hsq.sqrt (by simpa [u, Function.update_eq_self] using hrpos.ne')
  convert HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => (by simpa [rmsNorm, u, Function.update_eq_self] using
    ((nbg_update_deriv x k i).div hr (by simpa [u, Function.update_eq_self] using hr0)).const_mul (g' i) :
    HasDerivAt (fun t => g' i * rmsNorm ε (u t) i) (g' i * (((if i = k then (1 : ℝ) else 0) * rmsVal ε x -
      x i * (rmsNorm ε x k / (m : ℝ))) / rmsVal ε x ^ 2)) (x k)) using 1
  have hsplit : ∀ i : Fin m, g' i * (((if i = k then (1 : ℝ) else 0) * rmsVal ε x -
      x i * (rmsNorm ε x k / (m : ℝ))) / rmsVal ε x ^ 2) =
      (1 / rmsVal ε x) * ((if i = k then g' i else 0) - rmsNorm ε x k * (g' i * rmsNorm ε x i / (m : ℝ))) :=
    fun i => by by_cases hik : i = k <;> simp [hik, rmsNorm] <;> field_simp [hm0, hr0]
  simp_rw [hsplit]; simp only [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, vecMean, ← Finset.sum_div]

/-- **NBG-INV-001 (LayerNorm backward)**: exact `HasDerivAt` for `dL/dγ`, `dL/dβ`, and `dL/dx`. -/
theorem nbg_layernorm_backward {B m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε)
    (gBatch xHatBatch : Fin B → Fin m → ℝ) (g x γ β : Fin m → ℝ) (k : Fin m) :
    HasDerivAt (fun t => ∑ b : Fin B, affineNormLoss (gBatch b) (xHatBatch b) (Function.update γ k t) β) (∑ b : Fin B, gBatch b k * xHatBatch b k) (γ k) ∧
    HasDerivAt (fun t => ∑ b : Fin B, affineNormLoss (gBatch b) (xHatBatch b) γ (Function.update β k t)) (∑ b : Fin B, gBatch b k) (β k) ∧
    HasDerivAt (fun t => affineNormLoss g (stdNorm ε (Function.update x k t)) γ β)
      ((1 / stdDev ε x) * (g k * γ k - vecMean (fun i => g i * γ i) - stdNorm ε x k * vecMean (fun i => g i * γ i * stdNorm ε x i))) (x k) := by
  refine ⟨nbg_affine_gamma_deriv gBatch xHatBatch γ β k, HasDerivAt.fun_sum fun b _ => by
    simpa [affineNormLoss] using HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((hasDerivAt_const _ _).add (nbg_update_deriv β k i)).const_mul (gBatch b i), ?_⟩
  have heq : (fun t => affineNormLoss g (stdNorm ε (Function.update x k t)) γ β) =
      fun t => (∑ i : Fin m, (g i * γ i) * stdNorm ε (Function.update x k t) i) + ∑ i : Fin m, g i * β i := by
    ext t; simp only [affineNormLoss, mul_add, Finset.sum_add_distrib]; exact congrArg (· + _) (Finset.sum_congr rfl fun i _ => by ring)
  rw [heq]; simpa using (nbg_stdNorm_input_deriv hm hε (fun i => g i * γ i) x k).add_const (∑ i : Fin m, g i * β i)
/-- **NBG-INV-002 (RMSNorm backward)**: exact `HasDerivAt` for `dL/dγ` and `dL/dx` (no mean subtraction). -/
theorem nbg_rmsnorm_backward {B m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε)
    (gBatch xHatBatch : Fin B → Fin m → ℝ) (g x γ : Fin m → ℝ) (k : Fin m) :
    HasDerivAt (fun t => ∑ b : Fin B, affineNormLoss (gBatch b) (xHatBatch b) (Function.update γ k t) 0) (∑ b : Fin B, gBatch b k * xHatBatch b k) (γ k) ∧
    HasDerivAt (fun t => affineNormLoss g (rmsNorm ε (Function.update x k t)) γ 0)
      ((1 / rmsVal ε x) * (g k * γ k - rmsNorm ε x k * vecMean (fun i => g i * γ i * rmsNorm ε x i))) (x k) := by
  refine ⟨nbg_affine_gamma_deriv gBatch xHatBatch γ 0 k, ?_⟩
  have heq : (fun t => affineNormLoss g (rmsNorm ε (Function.update x k t)) γ 0) = fun t => ∑ i : Fin m, (g i * γ i) * rmsNorm ε (Function.update x k t) i := by
    ext t; simp only [affineNormLoss, Pi.zero_apply, add_zero]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [heq]; exact nbg_rmsNorm_input_deriv hm hε (fun i => g i * γ i) x k
/-- **NBG-INV-003 (BatchNorm1d train backward)**: exact `HasDerivAt` for `dL/dγ_j`, `dL/dβ_j`, and `dL/dx_k`. -/
theorem nbg_batchnorm1d_backward {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) (g x : Fin m → ℝ) (γj βj : ℝ) (k : Fin m) :
    HasDerivAt (fun t => ∑ i : Fin m, g i * (t * stdNorm ε x i + βj)) (∑ i : Fin m, g i * stdNorm ε x i) γj ∧
    HasDerivAt (fun t => ∑ i : Fin m, g i * (γj * stdNorm ε x i + t)) (∑ i : Fin m, g i) βj ∧
    HasDerivAt (fun t => ∑ i : Fin m, g i * (γj * stdNorm ε (Function.update x k t) i + βj))
      ((γj / ((m : ℝ) * stdDev ε x)) * ((m : ℝ) * g k - (∑ i : Fin m, g i) - stdNorm ε x k * (∑ i : Fin m, g i * stdNorm ε x i))) (x k) := by
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'; have hσ0 : stdDev ε x ≠ 0 := (Real.sqrt_pos.mpr (nbg_stdVar_add_pos hm hε x)).ne'
  refine ⟨(nbg_scalar_affine_deriv g (stdNorm ε x) γj βj).1, (nbg_scalar_affine_deriv g (stdNorm ε x) γj βj).2, ?_⟩
  convert (nbg_layernorm_backward (B := 0) hm hε Fin.elim0 Fin.elim0 g x (fun _ => γj) (fun _ => βj) k).2.2 using 1
  simp only [vecMean, ← Finset.sum_mul, mul_right_comm _ γj]; field_simp [hm0, hσ0]
/-- **NBG-INV-004 (GroupNorm backward)**: exact `HasDerivAt` for per-channel `dL/dγ_c`, `dL/dβ_c`, and group `dL/dx`. -/
theorem nbg_groupnorm_backward {N S m C : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε)
    (gCh xHatCh : Fin N → Fin S → ℝ) (γc βc : ℝ) (chan : Fin m → Fin C) (gGrp xGrp : Fin m → ℝ) (γ β : Fin C → ℝ) (k : Fin m) :
    HasDerivAt (fun t => ∑ n : Fin N, ∑ s : Fin S, gCh n s * (t * xHatCh n s + βc)) (∑ n : Fin N, ∑ s : Fin S, gCh n s * xHatCh n s) γc ∧
    HasDerivAt (fun t => ∑ n : Fin N, ∑ s : Fin S, gCh n s * (γc * xHatCh n s + t)) (∑ n : Fin N, ∑ s : Fin S, gCh n s) βc ∧
    HasDerivAt (fun t => affineNormLoss gGrp (stdNorm ε (Function.update xGrp k t)) (γ ∘ chan) (β ∘ chan))
      ((1 / stdDev ε xGrp) * (gGrp k * γ (chan k) - vecMean (fun i => gGrp i * γ (chan i)) - stdNorm ε xGrp k * vecMean (fun i => gGrp i * γ (chan i) * stdNorm ε xGrp i))) (xGrp k) :=
  ⟨HasDerivAt.fun_sum fun n _ => (nbg_scalar_affine_deriv (gCh n) (xHatCh n) γc βc).1,
   HasDerivAt.fun_sum fun n _ => (nbg_scalar_affine_deriv (gCh n) (xHatCh n) γc βc).2,
   by simpa [Function.comp] using (nbg_layernorm_backward (B := 0) hm hε Fin.elim0 Fin.elim0 gGrp xGrp (γ ∘ chan) (β ∘ chan) k).2.2⟩
/-- **NBG-EQ-005 (Gradcheck non-tautological)**: mutation separation, BatchNorm constant-`g` vacuity, and nonzero witness. -/
theorem nbg_gradcheck_non_tautological {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (∀ d α : ℝ, d ≠ 0 → α ≠ 1 → |α * d - d| = |α - 1| * |d| ∧ 0 < |α * d - d|) ∧
    (∀ (c : ℝ) (x : Fin m → ℝ), ∑ i : Fin m, c * stdNorm ε x i = 0) ∧
    (∃ g x : Fin 2 → ℝ, ∑ i : Fin 2, g i * stdNorm ε x i ≠ 0) := by
  refine ⟨fun d α hd hα => ?_, fun c x => by simp only [stdNorm, ← Finset.mul_sum, ← Finset.sum_div, nbg_sum_centered hm x, zero_div, mul_zero], ⟨![1, 0], ![1, -1], ?_⟩⟩
  · have h : α * d - d = (α - 1) * d := by ring
    rw [h, abs_mul]; exact ⟨rfl, mul_pos (abs_pos.mpr (sub_ne_zero.mpr hα)) (abs_pos.mpr hd)⟩
  · have hσ0 : stdDev ε (![1, -1] : Fin 2 → ℝ) ≠ 0 := (Real.sqrt_pos.mpr (nbg_stdVar_add_pos (by decide : 0 < 2) hε ![1, -1])).ne'
    have hμ : vecMean (![1, -1] : Fin 2 → ℝ) = 0 := by norm_num [vecMean, Fin.sum_univ_two]
    simp [Fin.sum_univ_two, stdNorm, hμ, hσ0]
end ProvableContracts.Theorems.Training.NormBackwardGradflow
