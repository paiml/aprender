import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Data.Fintype.BigOperators
import ProvableContracts.Defs.Autograd

/-!
# RMSNorm Backward Correctness

Proves `RightBackward` for RMS normalization (`RmsNormBackward` in `aprender-core`):
- `rmsNormRows_rightBackward` and `rmsNormRows_rightBackward_pos`: affine `y = (x / rms) * gamma`
  jointly in `(x, gamma)` (no `beta`).
- `rmsNormNoWeight_rightBackward` and `rmsNormNoWeight_rightBackward_pos`: unweighted
  `y = x / rms` in `x` only (`gamma = 1`).
- `rmsNormRows_zeroBwd_not_rightBackward` and `rmsNormNoWeight_zeroBwd_not_rightBackward`:
  recording no backward step (`0`) is wrong.

`eps > 0` (or a nonzero row) is needed; with `eps = 0` and a zero row `r_inv` is
`1.0 / 0.0 = inf` and `0.0 * inf = NaN` in f32.
-/

namespace ProvableContracts.Autograd

open ContinuousLinearMap (pi proj)

section Row

variable {κ : Type*} [Fintype κ]

/-- Row mean square: `(∑ c, u c ^ 2) / card κ`. -/
noncomputable def rmsMeanSq (u : κ → ℝ) : ℝ := (∑ c, u c ^ 2) / (Fintype.card κ : ℝ)

/-- Row root-mean-square denominator: `√(rmsMeanSq u + eps)`. -/
noncomputable def rmsDenom (eps : ℝ) (u : κ → ℝ) : ℝ := Real.sqrt (rmsMeanSq u + eps)

/-- RMS-normalized coordinate: `u c / rmsDenom eps u`. -/
noncomputable def rmsHat (eps : ℝ) (u : κ → ℝ) (c : κ) : ℝ := u c / rmsDenom eps u

/-- Row mean square is always nonnegative. -/
lemma rmsMeanSq_nonneg (u : κ → ℝ) : 0 ≤ rmsMeanSq u :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- Fréchet derivative of `rmsMeanSq`. -/
private lemma hasFDerivAt_rmsMeanSq (u : κ → ℝ) :
    HasFDerivAt (rmsMeanSq (κ := κ)) ((2 / (Fintype.card κ : ℝ)) • asMap u) u := by
  have hsq (k : κ) : HasFDerivAt (fun x : κ → ℝ => x k ^ 2)
      (u k • proj (R := ℝ) k + u k • proj (R := ℝ) k) u := by
    simpa only [sq] using (hasFDerivAt_apply k u).mul (hasFDerivAt_apply k u)
  have hsum : HasFDerivAt (fun x : κ → ℝ => ∑ k, x k ^ 2) _ u :=
    HasFDerivAt.fun_sum fun k _ => hsq k
  have hfun : (fun x : κ → ℝ => (Fintype.card κ : ℝ)⁻¹ * ∑ k, x k ^ 2) = rmsMeanSq :=
    funext fun x => by simp [rmsMeanSq, div_eq_inv_mul]
  refine (hfun ▸ hsum.const_mul (Fintype.card κ : ℝ)⁻¹).congr_fderiv ?_
  ext v; simp [asMap, div_eq_mul_inv]
  rw [show ∑ k, (u k * v k + u k * v k) = 2 * ∑ k, u k * v k by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring]
  ring

/-- Fréchet derivative of `rmsDenom` when `0 < rmsMeanSq u + eps`. -/
private lemma hasFDerivAt_rmsDenom (eps : ℝ) (u : κ → ℝ) (h : 0 < rmsMeanSq u + eps) :
    HasFDerivAt (rmsDenom eps) ((Fintype.card κ : ℝ)⁻¹ • asMap (rmsHat eps u)) u := by
  refine (((hasFDerivAt_rmsMeanSq u).add_const eps).sqrt h.ne').congr_fderiv ?_
  ext v; simp [asMap, rmsHat, rmsDenom]
  rw [show ∑ k, u k / √(rmsMeanSq u + eps) * v k =
      (√(rmsMeanSq u + eps))⁻¹ * ∑ k, u k * v k by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring]
  ring

/-- Per-row Fréchet derivative of `u ↦ rmsHat eps u c`. -/
private lemma hasFDerivAt_rmsHat (eps : ℝ) (u : κ → ℝ) (c : κ)
    (h : 0 < rmsMeanSq u + eps) :
    HasFDerivAt (fun x => rmsHat eps x c)
      ((rmsDenom eps u)⁻¹ • (proj (R := ℝ) c -
        (rmsHat eps u c / (Fintype.card κ : ℝ)) • asMap (rmsHat eps u))) u := by
  haveI : Nonempty κ := ⟨c⟩
  have hr : rmsDenom eps u ≠ 0 := (Real.sqrt_pos.mpr h).ne'
  have hinv : HasFDerivAt (fun x : κ → ℝ => (rmsDenom eps x)⁻¹) _ u :=
    (hasDerivAt_inv hr).comp_hasFDerivAt u (hasFDerivAt_rmsDenom eps u h)
  have hfun : (fun x : κ → ℝ => x c * (rmsDenom eps x)⁻¹) = fun x => rmsHat eps x c :=
    funext fun x => by simp [rmsHat, div_eq_mul_inv]
  rw [← hfun]; refine ((proj (R := ℝ) c).hasFDerivAt.mul hinv).congr_fderiv ?_
  ext v; simp [asMap, rmsHat]; field_simp; ring

/-- Per-row Jacobian-transpose sum identity for RMSNorm's input gradient. -/
private lemma rms_row_grad_sum (gn z u : κ → ℝ) (r : ℝ) :
    ∑ c, gn c * r⁻¹ * (u c - z c / (Fintype.card κ : ℝ) * ∑ k, z k * u k) =
    ∑ c, r⁻¹ * (gn c - z c * ((∑ k, gn k * z k) / (Fintype.card κ : ℝ))) * u c := by
  set n : ℝ := (Fintype.card κ : ℝ)
  have hL (c : κ) : gn c * r⁻¹ * (u c - z c / n * ∑ k, z k * u k) =
      r⁻¹ * (gn c * u c) - (r⁻¹ * n⁻¹ * ∑ k, z k * u k) * (gn c * z c) := by ring
  have hR (c : κ) : r⁻¹ * (gn c - z c * ((∑ k, gn k * z k) / n)) * u c =
      r⁻¹ * (gn c * u c) - (r⁻¹ * n⁻¹ * ∑ k, gn k * z k) * (z c * u c) := by ring
  simp_rw [hL, hR, Finset.sum_sub_distrib, ← Finset.mul_sum]; ring

end Row

/-- Multi-row RMS normalization on `(x, gamma)` with shared `gamma : κ → ℝ` (no `beta`). -/
noncomputable def rmsNormRows {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ κ → ℝ) (p : ρ × κ) : ℝ :=
  rmsHat eps (fun c => w (.inl (p.1, c))) p.2 * w (.inr p.2)

/-- Backward step matching `RmsNormBackward` in `aprender-core/src/autograd/grad_fn.rs`.
`eps > 0` (or a nonzero row) is needed; with `eps = 0` and a zero row `r_inv` is
`1.0 / 0.0 = inf` and `0.0 * inf = NaN` in f32. -/
noncomputable def rmsNormRowsBwd {ρ κ : Type*} [Fintype ρ] [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ κ → ℝ) (g : ρ × κ → ℝ) : (ρ × κ) ⊕ κ → ℝ
  | .inl (r, c) =>
      let row := fun k => w (.inl (r, k))
      let z := rmsHat eps row
      let g' := fun k => g (r, k) * w (.inr k)
      (rmsDenom eps row)⁻¹ * (g' c - z c * ((∑ k, g' k * z k) / (Fintype.card κ : ℝ)))
  | .inr c => ∑ r, g (r, c) * rmsHat eps (fun k => w (.inl (r, k))) c

/-- `rmsNormRowsBwd` is the right backward step of `rmsNormRows` whenever `0 < rmsMeanSq + eps`
on every row (`Nonempty κ` excludes `norm_dim = 0`, where Rust panics on `x.len() / 0`).
`eps > 0` (or a nonzero row) is needed; with `eps = 0` and a zero row `r_inv` is
`1.0 / 0.0 = inf` and `0.0 * inf = NaN` in f32. -/
theorem rmsNormRows_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (w : (ρ × κ) ⊕ κ → ℝ)
    (h : ∀ r : ρ, 0 < rmsMeanSq (fun c => w (.inl (r, c))) + eps) :
    RightBackward (rmsNormRows eps) (rmsNormRowsBwd eps w) w := by
  intro g
  let rowCLM (r : ρ) : ((ρ × κ) ⊕ κ → ℝ) →L[ℝ] (κ → ℝ) := pi fun k => proj (.inl (r, k))
  let gamCLM (c : κ) : ((ρ × κ) ⊕ κ → ℝ) →L[ℝ] ℝ := proj (.inr c)
  have hrow (r : ρ) (y) : rowCLM r y = fun k => y (.inl (r, k)) := rfl
  have hy (p : ρ × κ) :=
    (((hasFDerivAt_rmsHat eps (fun k => w (.inl (p.1, k))) p.2 (h p.1)).comp w
      (rowCLM p.1).hasFDerivAt).mul (gamCLM p.2).hasFDerivAt).const_mul (g p)
  refine (HasFDerivAt.fun_sum fun p _ => hy p).congr_fderiv ?_
  ext v
  simp [asMap, rmsNormRowsBwd, Fintype.sum_sum_type, Fintype.sum_prod_type, hrow, gamCLM]
  simp_rw [Finset.sum_add_distrib]; rw [add_comm]
  refine congrArg₂ (· + ·) ?_ ?_
  · exact Finset.sum_congr rfl fun _ _ => by
      simp_rw [← mul_assoc]; exact rms_row_grad_sum _ _ _ _
  · rw [Finset.sum_comm]; simp_rw [Finset.sum_mul, ← mul_assoc]

/-- Corollary of `rmsNormRows_rightBackward` when `0 < eps` (since `rmsMeanSq ≥ 0`).
`eps > 0` is needed on zero rows; with `eps = 0` and a zero row `r_inv` is `1.0 / 0.0 = inf`
and `0.0 * inf = NaN` in f32. -/
theorem rmsNormRows_rightBackward_pos {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (heps : 0 < eps) (w : (ρ × κ) ⊕ κ → ℝ) :
    RightBackward (rmsNormRows eps) (rmsNormRowsBwd eps w) w :=
  rmsNormRows_rightBackward eps w fun _ => add_pos_of_nonneg_of_pos (rmsMeanSq_nonneg _) heps

-- Concrete instantiation of `rmsNormRows_rightBackward` on 2×2 inputs with eps = 1.
example :
    let w : (Fin 2 × Fin 2) ⊕ Fin 2 → ℝ := fun
      | .inl (r, c) => (r.val : ℝ) + (c.val : ℝ)
      | .inr _ => 1
    RightBackward (rmsNormRows (ρ := Fin 2) (κ := Fin 2) 1) (rmsNormRowsBwd 1 w) w :=
  rmsNormRows_rightBackward_pos 1 one_pos _

/-- Multi-row RMS normalization without affine weight (`gamma = 1`): `z = x / rms` per row. -/
noncomputable def rmsNormNoWeight {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (x : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  rmsHat eps (fun c => x (p.1, c)) p.2

/-- Backward step for unweighted RMSNorm (`gamma = 1`, `x` gradient only). -/
noncomputable def rmsNormNoWeightBwd {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (x : ρ × κ → ℝ) (g : ρ × κ → ℝ) (p : ρ × κ) : ℝ :=
  let row := fun k => x (p.1, k)
  let z := rmsHat eps row
  let gr := fun k => g (p.1, k)
  (rmsDenom eps row)⁻¹ * (gr p.2 - z p.2 * ((∑ k, gr k * z k) / (Fintype.card κ : ℝ)))

/-- `rmsNormNoWeightBwd` is the right backward step of `rmsNormNoWeight` whenever
`0 < rmsMeanSq + eps` on every row (`Nonempty κ` excludes `norm_dim = 0`, where
`RmsNormBackward` panics on `x.len() / 0`). -/
theorem rmsNormNoWeight_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (x : ρ × κ → ℝ)
    (h : ∀ r : ρ, 0 < rmsMeanSq (fun c => x (r, c)) + eps) :
    RightBackward (rmsNormNoWeight eps) (rmsNormNoWeightBwd eps x) x := by
  intro g
  let rowCLM (r : ρ) : (ρ × κ → ℝ) →L[ℝ] (κ → ℝ) := pi fun k => proj (r, k)
  have hrow (r : ρ) (y) : rowCLM r y = fun k => y (r, k) := rfl
  have hy (p : ρ × κ) :=
    ((hasFDerivAt_rmsHat eps (fun k => x (p.1, k)) p.2 (h p.1)).comp x
      (rowCLM p.1).hasFDerivAt).const_mul (g p)
  refine (HasFDerivAt.fun_sum fun p _ => hy p).congr_fderiv ?_
  ext v
  simp [asMap, rmsNormNoWeightBwd, Fintype.sum_prod_type, hrow]
  exact Finset.sum_congr rfl fun _ _ => by
    simp_rw [← mul_assoc]; exact rms_row_grad_sum _ _ _ _

/-- Corollary of `rmsNormNoWeight_rightBackward` when `0 < eps` (since `rmsMeanSq ≥ 0`). -/
theorem rmsNormNoWeight_rightBackward_pos {ρ κ : Type*} [Fintype ρ] [Fintype κ] [Nonempty κ]
    (eps : ℝ) (heps : 0 < eps) (x : ρ × κ → ℝ) :
    RightBackward (rmsNormNoWeight eps) (rmsNormNoWeightBwd eps x) x :=
  rmsNormNoWeight_rightBackward eps x fun _ => add_pos_of_nonneg_of_pos (rmsMeanSq_nonneg _) heps

-- Concrete instantiation of `rmsNormNoWeight_rightBackward` on 2×2 inputs with eps = 1.
example :
    let x : Fin 2 × Fin 2 → ℝ := fun (r, c) => (r.val : ℝ) + (c.val : ℝ)
    RightBackward (rmsNormNoWeight (ρ := Fin 2) (κ := Fin 2) 1)
      (rmsNormNoWeightBwd 1 x) x :=
  rmsNormNoWeight_rightBackward_pos 1 one_pos _

/-- Uniqueness of a right backward step at a point on every incoming gradient and coordinate. -/
private lemma rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ]
    {F : (ι → ℝ) → κ → ℝ} {bwd₁ bwd₂ : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h1 : RightBackward F bwd₁ x) (h2 : RightBackward F bwd₂ x) (g : κ → ℝ) (i : ι) :
    bwd₁ g i = bwd₂ g i := by
  classical
  have h := congr_arg (fun L : (ι → ℝ) →L[ℝ] ℝ => L (Pi.single i 1)) ((h1 g).unique (h2 g))
  simp only [asMap, ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul] at h
  simp_rw [Pi.single_apply] at h; simpa using h

/-- Recording no backward step (`0`) is wrong for weighted `RMSNorm`. -/
theorem rmsNormRows_zeroBwd_not_rightBackward :
    ¬ RightBackward (rmsNormRows (ρ := Fin 1) (κ := Fin 1) 1) (fun _ _ => 0)
      (Sum.elim 0 1 : (Fin 1 × Fin 1) ⊕ Fin 1 → ℝ) := by
  intro hzero
  have hgood := rmsNormRows_rightBackward_pos (ρ := Fin 1) (κ := Fin 1) 1 one_pos (Sum.elim 0 1)
  have heq := rightBackward_unique hgood hzero (fun _ => 1) (.inl (0, 0))
  simp [rmsNormRowsBwd, rmsDenom, rmsHat, rmsMeanSq] at heq

/-- Recording no backward step (`0`) is wrong for unweighted `RMSNorm` (`without_affine`). -/
theorem rmsNormNoWeight_zeroBwd_not_rightBackward :
    ¬ RightBackward (rmsNormNoWeight (ρ := Fin 1) (κ := Fin 1) 1) (fun _ _ => 0)
      (0 : Fin 1 × Fin 1 → ℝ) := by
  intro hzero
  have hgood := rmsNormNoWeight_rightBackward_pos (ρ := Fin 1) (κ := Fin 1) 1 one_pos 0
  have heq := rightBackward_unique hgood hzero (fun _ => 1) (0, 0)
  simp [rmsNormNoWeightBwd, rmsDenom, rmsHat, rmsMeanSq] at heq

end ProvableContracts.Autograd
