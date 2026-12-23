import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

/-!
# Indexed Bilinear Sum and Layout Permutation Backward Steps

Proves `RightBackward` over `ℝ` (the Rust implementation runs over `f32`) for:
1. `indexSum`: indexed bilinear contraction with optional zero-padded input taps and optional bias.
2. `layoutPermute`: tensor layout permutation (`nn/conv/permute.rs`, `PermuteBackward`), plus
   `layoutPermute_no_step_wrong` showing that gradient `0` is wrong on any nonempty output shape.
-/

namespace ProvableContracts.Autograd

/-- Evaluating `asMap g` on a tangent vector `v` gives the dot product `∑ j, g j * v j`. -/
private theorem asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by
  simp [asMap]

/-- Coordinate evaluation `y ↦ y i` has the continuous projection `proj i` as derivative. -/
private theorem hasFDerivAt_eval {ι : Type*} [Fintype ι] (z : ι → ℝ) (i : ι) :
    HasFDerivAt (fun y : ι → ℝ => y i) (ContinuousLinearMap.proj i : (ι → ℝ) →L[ℝ] ℝ) z :=
  (ContinuousLinearMap.proj i : (ι → ℝ) →L[ℝ] ℝ).hasFDerivAt

/-- Collapsing an equality indicator sum evaluates `f` at the selected index. -/
private theorem sum_ite_eq_mul {α : Type*} [Fintype α] [DecidableEq α]
    (a : α) (c : ℝ) (f : α → ℝ) :
    (∑ b : α, (if a = b then c else 0) * f b) = c * f a := by
  calc (∑ b : α, (if a = b then c else 0) * f b)
      = ∑ b : α, if a = b then c * f b else 0 :=
        Finset.sum_congr rfl fun b _ => by by_cases h : a = b <;> simp [h]
    _ = c * f a := by simp

/-- Collapsing an `Option`-guarded indicator sum recovers `Option.elim`. -/
private theorem sum_ite_some_mul {α : Type*} [Fintype α] [DecidableEq α]
    (x : Option α) (c : ℝ) (f : α → ℝ) :
    (∑ a : α, (if x = some a then c else 0) * f a) = x.elim 0 (fun a => c * f a) := by
  cases x with
  | none => simp
  | some a => simpa only [Option.some.injEq] using sum_ite_eq_mul a c f

/-- Indexed bilinear contraction with optional input taps (`xi o t = none` reads zero padding) and
optional bias (`bi o = none` omits bias), with inputs/weights/biases packed in `ξ ⊕ (ω ⊕ β)`. -/
def indexSum {κ τ ξ ω β : Type*} [Fintype τ]
    (wi : κ → τ → ω) (xi : κ → τ → Option ξ) (bi : κ → Option β)
    (z : ξ ⊕ (ω ⊕ β) → ℝ) (o : κ) : ℝ :=
  (∑ t, (xi o t).elim 0 (fun i => z (.inr (.inl (wi o t))) * z (.inl i)))
    + (bi o).elim 0 (fun b => z (.inr (.inr b)))

/-- Reverse-mode backward step for `indexSum`, accumulating upstream gradient `g` into the input
(`ξ`), weight (`ω`), and bias (`β`) slots of `ξ ⊕ (ω ⊕ β)`. -/
def indexSumBwd {κ τ ξ ω β : Type*} [Fintype κ] [Fintype τ]
    [DecidableEq ξ] [DecidableEq ω] [DecidableEq β]
    (wi : κ → τ → ω) (xi : κ → τ → Option ξ) (bi : κ → Option β)
    (z : ξ ⊕ (ω ⊕ β) → ℝ) (g : κ → ℝ) : ξ ⊕ (ω ⊕ β) → ℝ
  | .inl i =>
      ∑ o, ∑ t, if xi o t = some i then g o * z (.inr (.inl (wi o t))) else 0
  | .inr (.inl k) =>
      ∑ o, ∑ t, if wi o t = k then (xi o t).elim 0 (fun i => g o * z (.inl i)) else 0
  | .inr (.inr b) =>
      ∑ o, if bi o = some b then g o else 0

/-- `indexSumBwd` is the exact reverse-mode backward step of `indexSum` at every point `z`. -/
theorem indexSum_rightBackward {κ τ ξ ω β : Type*}
    [Fintype κ] [Fintype τ] [Fintype ξ] [Fintype ω] [Fintype β]
    [DecidableEq ξ] [DecidableEq ω] [DecidableEq β]
    (wi : κ → τ → ω) (xi : κ → τ → Option ξ) (bi : κ → Option β)
    (z : ξ ⊕ (ω ⊕ β) → ℝ) :
    RightBackward (indexSum wi xi bi) (indexSumBwd wi xi bi z) z := by
  intro g
  let dTap (o : κ) (t : τ) : (ξ ⊕ (ω ⊕ β) → ℝ) →L[ℝ] ℝ :=
    (xi o t).elim 0 fun i =>
      z (.inr (.inl (wi o t))) • ContinuousLinearMap.proj (R := ℝ) (.inl i) +
      z (.inl i) • ContinuousLinearMap.proj (R := ℝ) (.inr (.inl (wi o t)))
  let dBias (o : κ) : (ξ ⊕ (ω ⊕ β) → ℝ) →L[ℝ] ℝ :=
    (bi o).elim 0 fun b => ContinuousLinearMap.proj (R := ℝ) (.inr (.inr b))
  have hdTap (o : κ) (t : τ) :
      HasFDerivAt (fun y => (xi o t).elim 0 (fun i => y (.inr (.inl (wi o t))) * y (.inl i)))
        (dTap o t) z := by
    dsimp only [dTap]
    cases xi o t with
    | none => exact hasFDerivAt_const 0 z
    | some i =>
      exact (hasFDerivAt_eval z (.inr (.inl (wi o t)))).mul (hasFDerivAt_eval z (.inl i))
  have hdBias (o : κ) :
      HasFDerivAt (fun y => (bi o).elim 0 (fun b => y (.inr (.inr b)))) (dBias o) z := by
    dsimp only [dBias]
    cases bi o with
    | none => exact hasFDerivAt_const 0 z
    | some b => exact hasFDerivAt_eval z (.inr (.inr b))
  have hL : HasFDerivAt (fun y => ∑ o : κ, g o * indexSum wi xi bi y o)
      (∑ o : κ, g o • ((∑ t : τ, dTap o t) + dBias o)) z :=
    HasFDerivAt.fun_sum fun o _ =>
      ((HasFDerivAt.fun_sum fun t _ => hdTap o t).add (hdBias o)).const_mul (g o)
  have hdTap_apply (o : κ) (t : τ) (v : ξ ⊕ (ω ⊕ β) → ℝ) :
      dTap o t v = (xi o t).elim 0 fun i =>
        z (.inr (.inl (wi o t))) * v (.inl i) + z (.inl i) * v (.inr (.inl (wi o t))) := by
    dsimp only [dTap]; cases xi o t <;> simp
  have hdBias_apply (o : κ) (v : ξ ⊕ (ω ⊕ β) → ℝ) :
      dBias o v = (bi o).elim 0 fun b => v (.inr (.inr b)) := by
    dsimp only [dBias]; cases bi o <;> simp
  have hEq : (∑ o : κ, g o • ((∑ t : τ, dTap o t) + dBias o)) =
      asMap (indexSumBwd wi xi bi z g) := by
    ext v
    have hLval : (∑ o : κ, g o • ((∑ t : τ, dTap o t) + dBias o)) v =
        ∑ o : κ, (g o * (∑ t : τ, dTap o t v) + g o * dBias o v) := by simp
    have hIn : (∑ i : ξ, indexSumBwd wi xi bi z g (.inl i) * v (.inl i)) =
        ∑ o : κ, ∑ t : τ,
          (xi o t).elim 0 fun i => g o * z (.inr (.inl (wi o t))) * v (.inl i) := by
      simp_rw [indexSumBwd, Finset.sum_mul]; rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun o _ => ?_
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun t _ => sum_ite_some_mul (xi o t) _ _
    have hWt : (∑ k : ω, indexSumBwd wi xi bi z g (.inr (.inl k)) * v (.inr (.inl k))) =
        ∑ o : κ, ∑ t : τ,
          (xi o t).elim 0 fun i => g o * z (.inl i) * v (.inr (.inl (wi o t))) := by
      simp_rw [indexSumBwd, Finset.sum_mul]; rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun o _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [sum_ite_eq_mul (wi o t)]; cases xi o t <;> simp
    have hBi : (∑ b : β, indexSumBwd wi xi bi z g (.inr (.inr b)) * v (.inr (.inr b))) =
        ∑ o : κ, (bi o).elim 0 fun b => g o * v (.inr (.inr b)) := by
      simp_rw [indexSumBwd, Finset.sum_mul]; rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun o _ => sum_ite_some_mul (bi o) _ _
    rw [hLval, asMap_apply, Fintype.sum_sum_type, Fintype.sum_sum_type, hIn, hWt, hBi,
      ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun o _ => ?_
    simp_rw [hdTap_apply, hdBias_apply]
    rw [Finset.mul_sum, ← add_assoc, ← Finset.sum_add_distrib]
    congr 1
    · refine Finset.sum_congr rfl fun t _ => ?_
      cases xi o t with
      | none => simp
      | some i => simp only [Option.elim_some]; ring
    · cases bi o <;> simp
  rw [← hEq]; exact hL

/-- Layout permutation (`nn/conv/permute.rs`): output place `o` reads input element `σ o`. -/
def layoutPermute {κ ι : Type*} (σ : κ ≃ ι) (y : ι → ℝ) : κ → ℝ :=
  fun o => y (σ o)

/-- Backward step for `layoutPermute` (`PermuteBackward`): input `i` receives `g (σ.symm i)`. -/
def layoutPermuteBwd {κ ι : Type*} (σ : κ ≃ ι) (g : κ → ℝ) : ι → ℝ :=
  fun i => g (σ.symm i)

/-- `layoutPermuteBwd` is the exact reverse-mode backward step of `layoutPermute`. -/
theorem layoutPermute_rightBackward {κ ι : Type*} [Fintype κ] [Fintype ι]
    (σ : κ ≃ ι) (x : ι → ℝ) :
    RightBackward (layoutPermute σ) (layoutPermuteBwd σ) x := fun g => by
  have hfun : (fun y : ι → ℝ => ∑ o : κ, g o * layoutPermute σ y o) =
      asMap (layoutPermuteBwd σ g) := funext fun y => by
    rw [asMap_apply]
    exact Fintype.sum_equiv σ _ _ fun o => by simp [layoutPermute, layoutPermuteBwd]
  rw [hfun]
  exact (asMap (layoutPermuteBwd σ g)).hasFDerivAt

/-- Before the repair `permute` recorded no backward step (gradient `0`), which fails
`RightBackward` whenever the output index type `κ` is nonempty. -/
theorem layoutPermute_no_step_wrong {κ ι : Type*} [Fintype κ] [Fintype ι] [Nonempty κ]
    (σ : κ ≃ ι) (x : ι → ℝ) :
    ¬ RightBackward (layoutPermute σ) (fun _ _ => 0) x := by
  intro h
  obtain ⟨o₀⟩ := ‹Nonempty κ›
  haveI : Nonempty ι := ⟨σ o₀⟩
  have hEq := (layoutPermute_rightBackward σ x (fun _ => 1)).unique (h (fun _ => 1))
  have hval : (Fintype.card ι : ℝ) = 0 := by
    have h1 := congrArg (fun f => f (fun _ => 1)) hEq
    dsimp only at h1
    rw [asMap_apply, asMap_apply] at h1
    simp [layoutPermuteBwd] at h1
  exact ne_of_gt (Nat.cast_pos.mpr Fintype.card_pos) hval

end ProvableContracts.Autograd
