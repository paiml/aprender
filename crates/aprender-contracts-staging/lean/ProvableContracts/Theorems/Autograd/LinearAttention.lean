import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! Correctness of the four LinearAttention backward steps in `attention_helpers.rs`. -/

namespace ProvableContracts.Autograd
noncomputable section

/-- Evaluating `asMap g` at `v` yields the inner product `∑ j, g j * v j`. -/
private theorem asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by simp [asMap]
/-- Coordinate projection `y ↦ y j` has Fréchet derivative `ContinuousLinearMap.proj j`. -/
private theorem hasFDerivAt_coord {ι : Type*} [Fintype ι] (j : ι) (x : ι → ℝ) :
    HasFDerivAt (fun y : ι → ℝ => y j) (ContinuousLinearMap.proj j : (ι → ℝ) →L[ℝ] ℝ) x :=
  (ContinuousLinearMap.proj j : (ι → ℝ) →L[ℝ] ℝ).hasFDerivAt
/-- Replace a Fréchet derivative with an extensionally equal continuous linear map. -/
private theorem hasFDerivAt_of_eq {ι : Type*} [Fintype ι] {f : (ι → ℝ) → ℝ}
    {L₁ L₂ : (ι → ℝ) →L[ℝ] ℝ} {x : ι → ℝ} (h : HasFDerivAt f L₁ x)
    (heq : ∀ v, L₂ v = L₁ v) : HasFDerivAt f L₂ x := by
  rwa [show L₁ = L₂ from ContinuousLinearMap.ext fun v => (heq v).symm] at h
/-- Composing a real derivative `g` with coordinate `j` gives a Fréchet derivative. -/
private theorem hasFDerivAt_comp_coord {ι : Type*} [Fintype ι] {g : ℝ → ℝ} {g' : ℝ}
    (x : ι → ℝ) (j : ι) (hg : HasDerivAt g g' (x j)) :
    HasFDerivAt (fun y : ι → ℝ => g (y j))
      (g' • (ContinuousLinearMap.proj j : (ι → ℝ) →L[ℝ] ℝ)) x :=
  hasFDerivAt_of_eq
    (hg.hasFDerivAt.comp x (hasFDerivAt_coord j x) : HasFDerivAt (g ∘ fun y : ι → ℝ => y j) _ x)
    fun v => by simp; ring
/-- Two right backward steps of the same operation at the same point agree everywhere. -/
private theorem rightBackward_unique {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    {F : (ι → ℝ) → κ → ℝ} {b₁ b₂ : (κ → ℝ) → ι → ℝ} {x : ι → ℝ}
    (h₁ : RightBackward F b₁ x) (h₂ : RightBackward F b₂ x) (g : κ → ℝ) (i : ι) :
    b₁ g i = b₂ g i := by
  simpa [asMap_apply, Pi.single_apply] using
    congrArg (fun L => L (Pi.single i (1 : ℝ))) ((h₁ g).unique (h₂ g))

section Elu
open scoped Classical
/-- ELU feature map `φ(v) = v + 1` for `v > 0`, `exp v` otherwise (`elu_feature_map`). -/
def eluFeature (v : ℝ) : ℝ := if v > 0 then v + 1 else Real.exp v
/-- Derivative of `eluFeature`: `1` for `v > 0`, `exp v` otherwise (continuous at `0`). -/
def eluFeatureDeriv (v : ℝ) : ℝ := if v > 0 then 1 else Real.exp v
/-- `eluFeature` is differentiable at every `v : ℝ`, including `0` (both sides have slope `1`). -/
theorem hasDerivAt_eluFeature (v : ℝ) : HasDerivAt eluFeature (eluFeatureDeriv v) v := by
  rcases lt_trichotomy v 0 with hv | rfl | hv
  · rw [eluFeatureDeriv, if_neg (not_lt.mpr hv.le)]
    exact (Real.hasDerivAt_exp v).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Iio_mem_nhds hv) fun _ ht => if_neg (not_lt.mpr ht.le))
  · rw [eluFeatureDeriv, if_neg (lt_irrefl 0), Real.exp_zero]
    have h₁ : HasDerivWithinAt eluFeature (Real.exp 0) (Set.Iic 0) 0 :=
      (Real.hasDerivAt_exp 0).hasDerivWithinAt.congr
        (fun _ ht => if_neg (not_lt.mpr ht)) (by simp [eluFeature])
    have h₂ : HasDerivWithinAt eluFeature 1 (Set.Ici 0) 0 :=
      ((hasDerivAt_id (0 : ℝ)).add_const 1).hasDerivWithinAt.congr (fun _ ht => by
        rcases eq_or_lt_of_le (Set.mem_Ici.mp ht) with rfl | hpos
        · simp [eluFeature]
        · exact if_pos hpos) (by simp [eluFeature])
    rw [Real.exp_zero] at h₁; apply hasDerivWithinAt_univ.mp
    rw [show (Set.univ : Set ℝ) = Set.Iic 0 ∪ Set.Ici 0 from Set.Iic_union_Ici.symm]
    exact HasFDerivWithinAt.union h₁ h₂
  · rw [eluFeatureDeriv, if_pos hv]
    exact ((hasDerivAt_id v).add_const 1).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Ioi_mem_nhds hv) fun _ ht => if_pos ht)
/-- `EluFeatureMapBackward` is the right backward step for `eluFeature` at every `x`. -/
theorem eluFeatureMap_rightBackward {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    RightBackward (fun y i => eluFeature (y i))
      (fun g i => if x i > 0 then g i else g i * Real.exp (x i)) x := fun g =>
  hasFDerivAt_of_eq (HasFDerivAt.fun_sum fun i (_ : i ∈ (Finset.univ : Finset ι)) =>
    (hasFDerivAt_comp_coord x i (hasDerivAt_eluFeature (x i))).const_mul (g i)) fun v => by
    simp [asMap_apply, eluFeatureDeriv]
    exact Finset.sum_congr rfl fun i _ => by split_ifs <;> simp [mul_assoc]
end Elu

/-- Sum over the last axis `δ`, reducing `(ρ × δ → ℝ)` to `(ρ → ℝ)` (`sum_last_dim`). -/
def sumLastDim {ρ δ : Type*} [Fintype δ] (x : ρ × δ → ℝ) (r : ρ) : ℝ := ∑ d, x (r, d)
/-- Backward step for `sumLastDim`: broadcasts each row gradient `g r` across `δ`. -/
def sumLastDimBwd {ρ δ : Type*} (g : ρ → ℝ) (p : ρ × δ) : ℝ := g p.1
/-- `sumLastDimBwd` is the right backward step for `sumLastDim` at every `x`. -/
theorem sumLastDim_rightBackward {ρ δ : Type*} [Fintype ρ] [Fintype δ] (x : ρ × δ → ℝ) :
    RightBackward sumLastDim sumLastDimBwd x := fun g => by
  have hfun : (fun y : ρ × δ → ℝ => ∑ r, g r * sumLastDim y r) = asMap (sumLastDimBwd g) :=
    funext fun y => by
      simp only [asMap_apply, sumLastDim, sumLastDimBwd, Fintype.sum_prod_type, Finset.mul_sum]
  rw [hfun]; exact (asMap (sumLastDimBwd g)).hasFDerivAt

/-- Broadcast dot (`matmul_with_broadcast`) via `e : ρ × δ → π` (intended: `π = ρ × δ, e = id`). -/
def broadcastDot {ρ σ δ π : Type*} [Fintype δ] (e : ρ × δ → π)
    (z : (ρ × σ × δ) ⊕ π → ℝ) (rs : ρ × σ) : ℝ :=
  ∑ d, z (.inl (rs.1, rs.2, d)) * z (.inr (e (rs.1, d)))
/-- Backward step for `broadcastDot`: `g * k` for `q`, and `∑ (e=p), ∑ s, g * q` for `k`. -/
def broadcastDotBwd {ρ σ δ π : Type*} [Fintype ρ] [Fintype σ] [Fintype δ] [DecidableEq π]
    (e : ρ × δ → π) (z : (ρ × σ × δ) ⊕ π → ℝ) (g : ρ × σ → ℝ) : (ρ × σ × δ) ⊕ π → ℝ
  | .inl (r, s, d) => g (r, s) * z (.inr (e (r, d)))
  | .inr p =>
    ∑ rd ∈ Finset.univ.filter (fun rd => e rd = p), ∑ s, g (rd.1, s) * z (.inl (rd.1, s, rd.2))
/-- Joint backward step for `broadcastDot` (`q` and `k : π → ℝ`); intended `π = ρ × δ, e = id`. -/
theorem broadcastDot_rightBackward {ρ σ δ π : Type*}
    [Fintype ρ] [Fintype σ] [Fintype δ] [Fintype π] [DecidableEq π]
    (e : ρ × δ → π) (z : (ρ × σ × δ) ⊕ π → ℝ) :
    RightBackward (broadcastDot e) (broadcastDotBwd e z) z := fun g =>
  hasFDerivAt_of_eq (HasFDerivAt.fun_sum fun rs (_ : rs ∈ (Finset.univ : Finset (ρ × σ))) =>
    (HasFDerivAt.fun_sum fun d (_ : d ∈ (Finset.univ : Finset δ)) =>
      (hasFDerivAt_coord (.inl (rs.1, rs.2, d)) z).mul
        (hasFDerivAt_coord (.inr (e (rs.1, d))) z)).const_mul (g rs)) fun v => by
    simp [asMap_apply]
    have h₂ : ∑ p : π, broadcastDotBwd e z g (.inr p) * v (.inr p) =
        ∑ r, ∑ s, ∑ d, g (r, s) * (z (.inl (r, s, d)) * v (.inr (e (r, d)))) := by
      simp only [broadcastDotBwd, Finset.sum_mul, mul_assoc]; simp only [Finset.sum_filter]
      rw [Finset.sum_comm]; simp only [Finset.sum_ite_eq, Finset.mem_univ, if_true]
      rw [Fintype.sum_prod_type]; exact Finset.sum_congr rfl fun r _ => Finset.sum_comm
    rw [h₂]
    simp only [Fintype.sum_prod_type, broadcastDotBwd, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun s _ =>
      Finset.sum_congr rfl fun d _ => by ring

section DivideWithEps
open scoped Classical
/-- Row-wise division by `max (n r) eps` (`divide_with_eps`). -/
def divideWithEps {ρ δ : Type*} (eps : ℝ) (z : (ρ × δ) ⊕ ρ → ℝ) (p : ρ × δ) : ℝ :=
  z (.inl p) / max (z (.inr p.1)) eps
/-- Backward step for `divideWithEps` (`0` for `n r ≤ eps`; at kink `n r = eps`, a code choice). -/
def divideWithEpsBwd {ρ δ : Type*} [Fintype δ] (eps : ℝ) (z : (ρ × δ) ⊕ ρ → ℝ)
    (g : ρ × δ → ℝ) : (ρ × δ) ⊕ ρ → ℝ
  | .inl p => g p / max (z (.inr p.1)) eps
  | .inr r => if z (.inr r) > eps then
      -(∑ d, g (r, d) * z (.inl (r, d))) / max (z (.inr r)) eps ^ 2 else 0
/-- Derivative of `s ↦ max s eps` away from the kink `s = eps`. -/
private theorem hasDerivAt_max_const {t eps : ℝ} (ht : t ≠ eps) :
    HasDerivAt (fun s => max s eps) (if t > eps then 1 else 0) t := by
  rcases lt_or_gt_of_ne ht with hlt | hgt
  · rw [if_neg (not_lt.mpr hlt.le)]
    exact (hasDerivAt_const t eps).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Iio_mem_nhds hlt) fun _ hs => max_eq_right hs.le)
  · rw [if_pos hgt]
    exact (hasDerivAt_id t).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Ioi_mem_nhds hgt) fun _ hs => max_eq_left hs.le)
/-- `divideWithEpsBwd` is right when `0 < eps` (keeps `max (n r) eps > 0`; the code does not
    check it; `LinearAttention` uses `1e-6`) and `∀ r, z (.inr r) ≠ eps` (off the kink). -/
theorem divideWithEps_rightBackward {ρ δ : Type*} [Fintype ρ] [Fintype δ] {eps : ℝ}
    (heps : 0 < eps) (z : (ρ × δ) ⊕ ρ → ℝ) (h : ∀ r, z (.inr r) ≠ eps) :
    RightBackward (divideWithEps eps) (divideWithEpsBwd eps z) z := fun g => by
  have hne (r : ρ) : max (z (.inr r)) eps ≠ 0 := ne_of_gt (lt_of_lt_of_le heps (le_max_right _ _))
  rw [show (fun y : (ρ × δ) ⊕ ρ → ℝ => ∑ p, g p * divideWithEps eps y p) =
      fun y => ∑ p, g p * (y (.inl p) * (max (y (.inr p.1)) eps)⁻¹) from
    funext fun y => by simp only [divideWithEps, div_eq_mul_inv]]
  refine hasFDerivAt_of_eq (HasFDerivAt.fun_sum fun p (_ : p ∈ (Finset.univ : Finset (ρ × δ))) =>
    ((hasFDerivAt_coord (.inl p) z).mul (hasFDerivAt_comp_coord z (.inr p.1)
      ((hasDerivAt_inv (hne p.1)).comp (z (.inr p.1))
        (hasDerivAt_max_const (h p.1))))).const_mul (g p)) fun v => ?_
  simp [asMap_apply]
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [divideWithEpsBwd]
  by_cases hr : z (.inr r) > eps
  · simp only [if_pos hr, div_eq_mul_inv, neg_mul, Finset.sum_mul, ← Finset.sum_neg_distrib,
      ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun d _ => by simp; ring
  · simp only [if_neg hr, zero_mul, add_zero, div_eq_mul_inv]
    exact Finset.sum_congr rfl fun d _ => by simp [mul_assoc]
end DivideWithEps
example :
    let z : (Fin 2 × Unit) ⊕ Fin 2 → ℝ := fun | .inl _ => 1 | .inr i => if i = 0 then 1 else 0
    RightBackward (divideWithEps (1 / 2 : ℝ)) (divideWithEpsBwd (1 / 2 : ℝ) z) z :=
  divideWithEps_rightBackward (by norm_num) _ (Fin.cases (by dsimp only; rw [if_pos rfl]; norm_num)
    fun i => by dsimp only; rw [if_neg (Fin.succ_ne_zero i)]; norm_num)
/-- At the kink `n r = eps`, `divideWithEps` has no right backward step (left slope `0`, right
    slope `-1`), so the `0` in the code is a choice, not a derivative. -/
theorem divideWithEps_no_step_at_eps :
    ¬ ∃ bwd, RightBackward (divideWithEps (ρ := Unit) (δ := Unit) 1) bwd (fun _ => 1) := by
  rintro ⟨bwd, hbwd⟩
  let c₀ : (Unit × Unit) ⊕ Unit → ℝ := fun | .inl _ => 1 | .inr _ => 0
  let v₀ : (Unit × Unit) ⊕ Unit → ℝ := fun | .inl _ => 0 | .inr _ => 1
  have hγ : HasDerivAt (fun t : ℝ => c₀ + t • v₀) v₀ 1 := by
    simpa using ((hasDerivAt_id (1 : ℝ)).smul_const v₀).const_add c₀
  have hγ1 : c₀ + (1 : ℝ) • v₀ = fun _ => 1 := funext fun w => by cases w <;> simp [c₀, v₀]
  have hcomp : HasDerivAt (fun t : ℝ => (max t 1)⁻¹) (asMap (bwd (fun _ => 1)) v₀) 1 := by
    have h := hbwd (fun _ => 1); rw [← hγ1] at h
    exact (h.comp_hasDerivAt 1 hγ).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun _ => by simp [divideWithEps, c₀, v₀])
  have hleft : HasDerivWithinAt (fun t : ℝ => (max t 1)⁻¹) 0 (Set.Iic 1) 1 :=
    (hasDerivAt_const (1 : ℝ) (1 : ℝ)).hasDerivWithinAt.congr
      (fun _ ht => by rw [max_eq_right ht, inv_one]) (by simp)
  have hright : HasDerivWithinAt (fun t : ℝ => (max t 1)⁻¹) (-1) (Set.Ici 1) 1 :=
    (show HasDerivAt (fun t : ℝ => t⁻¹) (-1) 1 by
      simpa using hasDerivAt_inv (one_ne_zero (α := ℝ))).hasDerivWithinAt.congr
      (fun _ ht => by rw [max_eq_left ht]) (by simp)
  have h0 := (uniqueDiffWithinAt_Iic 1).eq_deriv _ hcomp.hasDerivWithinAt hleft
  have h1 := (uniqueDiffWithinAt_Ici 1).eq_deriv _ hcomp.hasDerivWithinAt hright
  rw [h0] at h1; norm_num at h1

/-- Omitting the backward step (`0`) is wrong for `eluFeature`: at `x = 1`, grad is `1`. -/
theorem eluFeatureMap_zero_step_wrong :
    ¬ RightBackward (fun (y : Unit → ℝ) i => eluFeature (y i)) (fun _ _ => 0) (fun _ => 1) := by
  intro h; have h0 := rightBackward_unique h (eluFeatureMap_rightBackward _) (fun _ => 1) ()
  rw [if_pos zero_lt_one] at h0; exact zero_ne_one h0
/-- Omitting the backward step (`0`) is wrong for `sumLastDim`: the gradient is `1`. -/
theorem sumLastDim_zero_step_wrong :
    ¬ RightBackward (sumLastDim (ρ := Unit) (δ := Unit)) (fun _ _ => 0) (fun _ => 0) := by
  intro h; simpa [sumLastDimBwd] using
    rightBackward_unique h (sumLastDim_rightBackward _) (fun _ => 1) ((), ())
/-- Omitting the backward step (`0`) is wrong for `broadcastDot`: at all-ones, grad is `1`. -/
theorem broadcastDot_zero_step_wrong :
    ¬ RightBackward (broadcastDot (ρ := Unit) (σ := Unit) (δ := Unit) (π := Unit × Unit) id)
      (fun _ _ => 0) (fun _ => 1) := by
  intro h; simpa [broadcastDotBwd] using
    rightBackward_unique h (broadcastDot_rightBackward id _) (fun _ => 1) (.inl ((), (), ()))
/-- Omitting the backward step (`0`) is wrong for `divideWithEps`: at `eps = 1`, `z = 2`. -/
theorem divideWithEps_zero_step_wrong :
    ¬ RightBackward (divideWithEps (ρ := Unit) (δ := Unit) 1) (fun _ _ => 0) (fun _ => 2) := by
  intro h; have h0 := rightBackward_unique h
    (divideWithEps_rightBackward (by norm_num) _ fun _ => by norm_num) (fun _ => 1) (.inl ((), ()))
  dsimp only [divideWithEpsBwd] at h0; norm_num at h0
end
end ProvableContracts.Autograd
