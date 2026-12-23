import ProvableContracts.Theorems.Autograd.LayerNorm

/-!
# BatchNorm1d Backward Correctness (Train and Eval Modes)

Proves `RightBackward` for `BatchNorm1d` in `aprender-core`:
- `batchNorm1dTrain_rightBackward` and `batchNorm1dTrain_rightBackward_pos`: training mode
  (`BatchNorm1dBackward` in `grad_fn.rs`), using biased batch variance per feature over `M`
  (`M = Fin N` for 2D `[N, C]` or `M = Fin N × Fin L` for 3D `[N, C, L]`), derived from
  `layerNormMapped_rightBackward` by reindexing with `Prod.swap` and `Prod.fst`.
- `batchNorm1dEval_rightBackward`: evaluation mode with frozen `runningMean` and `runningStdInv`,
  jointly in `(x, gamma, beta)` with no hypotheses.
- `batchNorm1dEvalVar_rightBackward`: evaluation mode with
  `runningStdInv f = (√(runningVar f + eps))⁻¹` when `0 < runningVar f + eps` per feature
  (matching `BatchNorm1d::forward` and `BatchNorm1d::backward_step`).
- `batchNorm1dTrain_zeroBwd_not_rightBackward` and `batchNorm1dEval_zeroBwd_not_rightBackward`:
  recording no backward step (`0`) is wrong in both modes.
-/

namespace ProvableContracts.Autograd

open ContinuousLinearMap (proj)

/-- Algebraic equivalence between LayerNorm's cell gradient (with row-constant `γ`) and
`BatchNorm1dBackward`'s `(γ * s⁻¹ / m) * (m * g - ∑ g - z * ∑ (g * z))` formula. -/
private lemma bn_row_grad_eq {M : Type*} [Fintype M] [Nonempty M]
    (g z : M → ℝ) (γ s : ℝ) (m : M) :
    (g m * γ - (∑ k, g k * γ) / (Fintype.card M : ℝ) -
      z m * (∑ k, g k * γ * z k) / (Fintype.card M : ℝ)) / s =
    (γ * s⁻¹ / (Fintype.card M : ℝ)) *
      ((Fintype.card M : ℝ) * g m - (∑ k, g k) - z m * (∑ k, g k * z k)) := by
  have h1 : ∑ k, g k * γ = γ * ∑ k, g k := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have h2 : ∑ k, g k * γ * z k = γ * ∑ k, g k * z k := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
  rw [h1, h2]; simp only [div_eq_mul_inv]
  have hc : (Fintype.card M : ℝ)⁻¹ * (Fintype.card M : ℝ) = 1 :=
    inv_mul_cancel₀ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)
  calc _ = γ * s⁻¹ * ((Fintype.card M : ℝ)⁻¹ * (Fintype.card M : ℝ)) * g m -
        γ * s⁻¹ * (Fintype.card M : ℝ)⁻¹ * ((∑ k, g k) + z m * ∑ k, g k * z k) := by
        rw [hc]; ring
    _ = _ := by ring

/-- `BatchNorm1d` in training mode on `(x, (gamma, beta))` with input `x : M × F → ℝ`,
per-feature `gamma, beta : F → ℝ`, and output indexed by `F × M` (feature, sample).
Covers both 2D (`M = Fin N`) and 3D (`M = Fin N × Fin L`) layouts. -/
noncomputable def batchNorm1dTrain {F M : Type*} [Fintype M] (eps : ℝ)
    (w : (M × F) ⊕ (F ⊕ F) → ℝ) (p : F × M) : ℝ :=
  lnNorm eps (fun m => w (.inl (m, p.1))) p.2 * w (.inr (.inl p.1)) + w (.inr (.inr p.1))

/-- Backward step matching `BatchNorm1dBackward` in `aprender-core/src/autograd/grad_fn.rs`.
`eps > 0` (or a non-constant feature slice) is needed; with `eps = 0` on a constant slice
`std_inv` is `1.0 / 0.0 = inf` and `0.0 * inf = NaN` in f32. -/
noncomputable def batchNorm1dTrainBwd {F M : Type*} [Fintype M] (eps : ℝ)
    (w : (M × F) ⊕ (F ⊕ F) → ℝ) (g : F × M → ℝ) : (M × F) ⊕ (F ⊕ F) → ℝ
  | .inl (m, f) =>
      let row := fun k => w (.inl (k, f))
      let z := lnNorm eps row
      let c : ℝ := Fintype.card M
      (w (.inr (.inl f)) * (lnStd eps row)⁻¹ / c) *
        (c * g (f, m) - (∑ k, g (f, k)) - z m * (∑ k, g (f, k) * z k))
  | .inr (.inl f) => ∑ m, g (f, m) * lnNorm eps (fun k => w (.inl (k, f))) m
  | .inr (.inr f) => ∑ m, g (f, m)

/-- `batchNorm1dTrainBwd` is the right backward step of `batchNorm1dTrain` whenever
`0 < lnVar + eps` on every feature slice (derived from `layerNormMapped_rightBackward` via
`Prod.swap` and `Prod.fst`; works for all finite `M`, including empty `M`). -/
theorem batchNorm1dTrain_rightBackward {F M : Type*} [Fintype F] [Fintype M]
    (eps : ℝ) (w : (M × F) ⊕ (F ⊕ F) → ℝ)
    (h : ∀ f : F, 0 < lnVar (fun m => w (.inl (m, f))) + eps) :
    RightBackward (batchNorm1dTrain eps) (batchNorm1dTrainBwd eps w) w := by
  classical
  have h0 := layerNormMapped_rightBackward eps
    (Prod.swap : F × M → M × F) (Prod.fst : F × M → F) w h
  have hbwd : layerNormMappedBwd eps Prod.swap Prod.fst w = batchNorm1dTrainBwd eps w := by
    funext g b; rcases b with ⟨m, f⟩ | f | f
    · haveI : Nonempty M := ⟨m⟩
      have hswap (p : F × M) : (Prod.swap p = (m, f)) ↔ p = (f, m) := by
        rcases p with ⟨f', m'⟩; simp [and_comm]
      simp only [layerNormMappedBwd, hswap, Finset.sum_ite_eq', Finset.mem_univ, if_true,
        layerNormCellsBwd, batchNorm1dTrainBwd, Sum.map_inl, Sum.map_inr, Prod.swap_prod_mk]
      exact bn_row_grad_eq (fun k => g (f, k)) (lnNorm eps fun k => w (.inl (k, f))) 
        (w (.inr (.inl f))) _ m
    · simp only [layerNormMappedBwd, batchNorm1dTrainBwd, Fintype.sum_prod_type, Prod.swap_prod_mk]
      rw [Finset.sum_comm]; simp
    · simp only [layerNormMappedBwd, batchNorm1dTrainBwd, Fintype.sum_prod_type]
      rw [Finset.sum_comm]; simp
  rwa [hbwd] at h0

/-- Corollary of `batchNorm1dTrain_rightBackward` when `0 < eps` (since `lnVar ≥ 0`). -/
theorem batchNorm1dTrain_rightBackward_pos {F M : Type*} [Fintype F] [Fintype M]
    (eps : ℝ) (heps : 0 < eps) (w : (M × F) ⊕ (F ⊕ F) → ℝ) :
    RightBackward (batchNorm1dTrain eps) (batchNorm1dTrainBwd eps w) w :=
  batchNorm1dTrain_rightBackward eps w fun _ => add_pos_of_nonneg_of_pos (lnVar_nonneg _) heps

-- Concrete instantiation of `batchNorm1dTrain_rightBackward` on 3D [N=2, C=2, L=2] with eps = 1.
example :
    let w : ((Fin 2 × Fin 2) × Fin 2) ⊕ (Fin 2 ⊕ Fin 2) → ℝ := fun
      | .inl ((n, l), f) => (n.val : ℝ) + (l.val : ℝ) + (f.val : ℝ)
      | .inr (.inl _) => 1 | .inr (.inr _) => 0
    RightBackward (batchNorm1dTrain (F := Fin 2) (M := Fin 2 × Fin 2) 1)
      (batchNorm1dTrainBwd 1 w) w :=
  batchNorm1dTrain_rightBackward_pos 1 one_pos _

/-- `BatchNorm1d` in evaluation mode with frozen `runningMean` and `runningStdInv`:
`y (f, m) = (x (m, f) - runningMean f) * runningStdInv f * gamma f + beta f`. -/
noncomputable def batchNorm1dEval {F M : Type*} (runningMean runningStdInv : F → ℝ)
    (w : (M × F) ⊕ (F ⊕ F) → ℝ) (p : F × M) : ℝ :=
  (w (.inl (p.2, p.1)) - runningMean p.1) * runningStdInv p.1 * w (.inr (.inl p.1)) +
    w (.inr (.inr p.1))

/-- Backward step for `BatchNorm1d` in evaluation mode, jointly in `(x, gamma, beta)` with
`runningMean` and `runningStdInv` treated as constants. -/
noncomputable def batchNorm1dEvalBwd {F M : Type*} [Fintype M]
    (runningMean runningStdInv : F → ℝ)
    (w : (M × F) ⊕ (F ⊕ F) → ℝ) (g : F × M → ℝ) : (M × F) ⊕ (F ⊕ F) → ℝ
  | .inl (m, f) => g (f, m) * w (.inr (.inl f)) * runningStdInv f
  | .inr (.inl f) => ∑ m, g (f, m) * (w (.inl (m, f)) - runningMean f) * runningStdInv f
  | .inr (.inr f) => ∑ m, g (f, m)

/-- `batchNorm1dEvalBwd` is the right backward step of `batchNorm1dEval` unconditionally
(no hypotheses on `runningMean`, `runningStdInv`, or `w`). -/
theorem batchNorm1dEval_rightBackward {F M : Type*} [Fintype F] [Fintype M]
    (runningMean runningStdInv : F → ℝ) (w : (M × F) ⊕ (F ⊕ F) → ℝ) :
    RightBackward (batchNorm1dEval runningMean runningStdInv)
      (batchNorm1dEvalBwd runningMean runningStdInv w) w := by
  intro g
  let xCLM (p : F × M) : ((M × F) ⊕ (F ⊕ F) → ℝ) →L[ℝ] ℝ := proj (.inl (p.2, p.1))
  let gamCLM (f : F) : ((M × F) ⊕ (F ⊕ F) → ℝ) →L[ℝ] ℝ := proj (.inr (.inl f))
  let betCLM (f : F) : ((M × F) ⊕ (F ⊕ F) → ℝ) →L[ℝ] ℝ := proj (.inr (.inr f))
  have hy (p : F × M) :=
    (((((xCLM p).hasFDerivAt.sub_const (runningMean p.1)).mul
      (hasFDerivAt_const (runningStdInv p.1) w)).mul (gamCLM p.1).hasFDerivAt).add
      (betCLM p.1).hasFDerivAt).const_mul (g p)
  refine (HasFDerivAt.fun_sum fun p _ => hy p).congr_fderiv ?_
  ext v
  simp [asMap, batchNorm1dEvalBwd, Fintype.sum_sum_type, Fintype.sum_prod_type,
    xCLM, gamCLM, betCLM]
  simp_rw [Finset.sum_add_distrib]; rw [add_assoc, add_left_comm]
  refine congrArg₂ (· + ·) ?_ (congrArg₂ (· + ·) ?_ ?_)
  · rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  · exact Finset.sum_congr rfl fun _ _ => by
      rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring
  · exact Finset.sum_congr rfl fun _ _ => by rw [Finset.sum_mul]

/-- `BatchNorm1d` in evaluation mode with frozen `runningMean`, `runningVar`, and `eps`,
using `std_inv f = (√(runningVar f + eps))⁻¹` as in `BatchNorm1d::forward`. -/
noncomputable def batchNorm1dEvalVar {F M : Type*} (runningMean runningVar : F → ℝ)
    (eps : ℝ) (w : (M × F) ⊕ (F ⊕ F) → ℝ) (p : F × M) : ℝ :=
  batchNorm1dEval runningMean (fun f => (Real.sqrt (runningVar f + eps))⁻¹) w p

/-- Backward step matching `BatchNorm1dEvalBackward` with
`std_inv f = (√(runningVar f + eps))⁻¹`. Requires `0 < runningVar f + eps` per feature;
otherwise f32 computes `std_inv = 1.0 / 0.0 = inf` (or `NaN` for negative arguments). -/
noncomputable def batchNorm1dEvalVarBwd {F M : Type*} [Fintype M]
    (runningMean runningVar : F → ℝ) (eps : ℝ)
    (w : (M × F) ⊕ (F ⊕ F) → ℝ) (g : F × M → ℝ) : (M × F) ⊕ (F ⊕ F) → ℝ :=
  batchNorm1dEvalBwd runningMean (fun f => (Real.sqrt (runningVar f + eps))⁻¹) w g

/-- `batchNorm1dEvalVarBwd` is the right backward step of `batchNorm1dEvalVar` whenever
`0 < runningVar f + eps` on every feature (so `√(runningVar f + eps) > 0`). -/
theorem batchNorm1dEvalVar_rightBackward {F M : Type*} [Fintype F] [Fintype M]
    (runningMean runningVar : F → ℝ) (eps : ℝ) (w : (M × F) ⊕ (F ⊕ F) → ℝ)
    (h : ∀ f : F, 0 < runningVar f + eps) :
    (∀ f, 0 < Real.sqrt (runningVar f + eps)) ∧
    RightBackward (batchNorm1dEvalVar runningMean runningVar eps)
      (batchNorm1dEvalVarBwd runningMean runningVar eps w) w :=
  ⟨fun f => Real.sqrt_pos.mpr (h f),
   batchNorm1dEval_rightBackward runningMean
     (fun f => (Real.sqrt (runningVar f + eps))⁻¹) w⟩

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

/-- Recording no backward step (`0`) is wrong for `BatchNorm1d` in training mode. -/
theorem batchNorm1dTrain_zeroBwd_not_rightBackward :
    ¬ RightBackward (batchNorm1dTrain (F := Fin 1) (M := Fin 1) 1) (fun _ _ => 0)
      (0 : (Fin 1 × Fin 1) ⊕ (Fin 1 ⊕ Fin 1) → ℝ) := by
  intro hzero
  have hgood := batchNorm1dTrain_rightBackward_pos (F := Fin 1) (M := Fin 1) 1 one_pos 0
  have heq := rightBackward_unique hgood hzero (fun _ => 1) (.inr (.inr 0))
  simp [batchNorm1dTrainBwd] at heq

/-- Recording no backward step (`0`) is wrong for `BatchNorm1d` in evaluation mode. -/
theorem batchNorm1dEval_zeroBwd_not_rightBackward :
    ¬ RightBackward (batchNorm1dEval (F := Fin 1) (M := Fin 1) 0 1) (fun _ _ => 0)
      (0 : (Fin 1 × Fin 1) ⊕ (Fin 1 ⊕ Fin 1) → ℝ) := by
  intro hzero
  have hgood := batchNorm1dEval_rightBackward (F := Fin 1) (M := Fin 1) 0 1 0
  have heq := rightBackward_unique hgood hzero (fun _ => 1) (.inr (.inr 0))
  simp [batchNorm1dEvalBwd] at heq

end ProvableContracts.Autograd
