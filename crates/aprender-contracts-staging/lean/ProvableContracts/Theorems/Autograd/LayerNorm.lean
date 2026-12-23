import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Data.Fintype.BigOperators
import ProvableContracts.Defs.Autograd

/-!
# LayerNorm Backward Correctness

Proves `RightBackward` for layer normalization (`LayerNormBackward` in `autograd/ops/normalize.rs`):
- `layerNormCells_rightBackward`: independent scale and shift per cell `(r, c)`.
- `rightBackward_reindex`: general pullback/pushforward reindexing of `RightBackward`.
- `layerNormMapped_rightBackward`: input read via `d : ρ × κ → ξ`, scale/shift via `e : ρ × κ → π`.
- `layerNormRows_rightBackward` and `layerNormRows_rightBackward_pos`: shared `gamma, beta : κ → ℝ`.
- `layerNormRows_longer_rightBackward`: longer parameter/input buffers (`e : κ → π`).
- `layerNormRowsOldBwd_not_rightBackward`: counterexample falsifying the old modulo-width `beta`.

`eps > 0` (or a non-constant row) is needed; the Rust code does not check `eps`, so with `eps = 0`
and a constant row `std` is `0` and the f32 code computes `0 / 0 = NaN`.
-/

namespace ProvableContracts.Autograd

open ContinuousLinearMap (pi proj)

section Row

variable {κ : Type*} [Fintype κ]

/-- Row mean: `(∑ c, u c) / card κ`. -/
noncomputable def lnMean (u : κ → ℝ) : ℝ := (∑ c, u c) / (Fintype.card κ : ℝ)

/-- Row variance: `(∑ c, (u c - lnMean u) ^ 2) / card κ`. -/
noncomputable def lnVar (u : κ → ℝ) : ℝ := (∑ c, (u c - lnMean u) ^ 2) / (Fintype.card κ : ℝ)

/-- Row standard deviation: `√(lnVar u + eps)`. -/
noncomputable def lnStd (eps : ℝ) (u : κ → ℝ) : ℝ := Real.sqrt (lnVar u + eps)

/-- Normalized coordinate: `(u c - lnMean u) / lnStd eps u`. -/
noncomputable def lnNorm (eps : ℝ) (u : κ → ℝ) (c : κ) : ℝ := (u c - lnMean u) / lnStd eps u

/-- Row variance is always nonnegative. -/
lemma lnVar_nonneg (u : κ → ℝ) : 0 ≤ lnVar u :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- Centered coordinates sum to zero on any nonempty index type. -/
private lemma sum_sub_lnMean [Nonempty κ] (u : κ → ℝ) : ∑ k, (u k - lnMean u) = 0 := by
  have hn : (Fintype.card κ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, lnMean,
    mul_div_cancel₀ _ hn, sub_self]

/-- Fréchet derivative of `lnMean`. -/
private lemma hasFDerivAt_lnMean (u : κ → ℝ) :
    HasFDerivAt (lnMean (κ := κ)) ((Fintype.card κ : ℝ)⁻¹ • ∑ k, proj (R := ℝ) k) u := by
  have hsum : HasFDerivAt (fun x : κ → ℝ => ∑ k, x k) (∑ k, proj (R := ℝ) k) u :=
    HasFDerivAt.fun_sum fun k _ => hasFDerivAt_apply k u
  have hfun : (fun x : κ → ℝ => (Fintype.card κ : ℝ)⁻¹ * ∑ k, x k) = lnMean :=
    funext fun x => by simp [lnMean, div_eq_inv_mul]
  exact hfun ▸ hsum.const_mul (Fintype.card κ : ℝ)⁻¹

/-- Fréchet derivative of `lnVar` on a nonempty index type. -/
private lemma hasFDerivAt_lnVar [Nonempty κ] (u : κ → ℝ) :
    HasFDerivAt (lnVar (κ := κ))
      ((2 / (Fintype.card κ : ℝ)) • asMap (fun k => u k - lnMean u)) u := by
  let d (k : κ) : (κ → ℝ) →L[ℝ] ℝ := proj k - (Fintype.card κ : ℝ)⁻¹ • ∑ j, proj j
  have hsq (k : κ) : HasFDerivAt (fun x : κ → ℝ => (x k - lnMean x) ^ 2)
      ((u k - lnMean u) • d k + (u k - lnMean u) • d k) u := by
    have hd := (proj (R := ℝ) k).hasFDerivAt.sub (hasFDerivAt_lnMean u)
    simpa only [sq] using hd.mul hd
  have hsum : HasFDerivAt (fun x : κ → ℝ => ∑ k, (x k - lnMean x) ^ 2) _ u :=
    HasFDerivAt.fun_sum fun k _ => hsq k
  have hfun : (fun x : κ → ℝ => (Fintype.card κ : ℝ)⁻¹ * ∑ k, (x k - lnMean x) ^ 2) = lnVar :=
    funext fun x => by simp [lnVar, div_eq_inv_mul]
  refine (hfun ▸ hsum.const_mul (Fintype.card κ : ℝ)⁻¹).congr_fderiv ?_
  ext v; simp [asMap, d]; set n : ℝ := (Fintype.card κ : ℝ)
  have hrew (k : κ) : (u k - lnMean u) * (v k - n⁻¹ * ∑ j, v j) +
      (u k - lnMean u) * (v k - n⁻¹ * ∑ j, v j) =
      2 * ((u k - lnMean u) * v k) - 2 * (n⁻¹ * ∑ j, v j) * (u k - lnMean u) := by ring
  simp_rw [hrew, Finset.sum_sub_distrib, ← Finset.mul_sum, sum_sub_lnMean u]; ring

/-- Fréchet derivative of `lnStd` when `0 < lnVar u + eps`. -/
private lemma hasFDerivAt_lnStd [Nonempty κ] (eps : ℝ) (u : κ → ℝ) (h : 0 < lnVar u + eps) :
    HasFDerivAt (lnStd eps) ((Fintype.card κ : ℝ)⁻¹ • asMap (lnNorm eps u)) u := by
  refine (((hasFDerivAt_lnVar u).add_const eps).sqrt h.ne').congr_fderiv ?_
  ext v; simp [asMap, lnNorm, lnStd]
  rw [show ∑ k, (u k - lnMean u) / √(lnVar u + eps) * v k =
      (√(lnVar u + eps))⁻¹ * ∑ k, (u k - lnMean u) * v k by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring]
  ring

/-- Per-row Fréchet derivative of `u ↦ lnNorm eps u c`. -/
private lemma hasFDerivAt_lnNorm (eps : ℝ) (u : κ → ℝ) (c : κ) (h : 0 < lnVar u + eps) :
    HasFDerivAt (fun x => lnNorm eps x c)
      ((lnStd eps u)⁻¹ • (proj (R := ℝ) c - (Fintype.card κ : ℝ)⁻¹ • ∑ k, proj (R := ℝ) k -
        (lnNorm eps u c / (Fintype.card κ : ℝ)) • asMap (lnNorm eps u))) u := by
  haveI : Nonempty κ := ⟨c⟩
  have hstd : lnStd eps u ≠ 0 := (Real.sqrt_pos.mpr h).ne'
  have hnum : HasFDerivAt (fun x : κ → ℝ => x c - lnMean x) _ u :=
    (proj (R := ℝ) c).hasFDerivAt.sub (hasFDerivAt_lnMean u)
  have hinv : HasFDerivAt (fun x : κ → ℝ => (lnStd eps x)⁻¹) _ u :=
    (hasDerivAt_inv hstd).comp_hasFDerivAt u (hasFDerivAt_lnStd eps u h)
  have hfun : (fun x : κ → ℝ => (x c - lnMean x) * (lnStd eps x)⁻¹) =
      fun x => lnNorm eps x c := funext fun x => by simp [lnNorm, div_eq_mul_inv]
  rw [← hfun]; refine (hnum.mul hinv).congr_fderiv ?_
  ext v; simp [asMap, lnNorm]; field_simp; ring

/-- Per-row Jacobian-transpose sum identity for LayerNorm's input gradient. -/
private lemma row_grad_sum (gn z u : κ → ℝ) (s : ℝ) :
    ∑ c, gn c * s⁻¹ * (u c - (Fintype.card κ : ℝ)⁻¹ * ∑ k, u k -
        z c / (Fintype.card κ : ℝ) * ∑ k, z k * u k) =
    ∑ c, (gn c - (∑ k, gn k) / (Fintype.card κ : ℝ) -
        z c * (∑ k, gn k * z k) / (Fintype.card κ : ℝ)) / s * u c := by
  set n : ℝ := (Fintype.card κ : ℝ)
  have hL (c : κ) : gn c * s⁻¹ * (u c - n⁻¹ * ∑ k, u k - z c / n * ∑ k, z k * u k) =
      s⁻¹ * (gn c * u c) - (s⁻¹ * n⁻¹ * ∑ k, u k) * gn c -
        (s⁻¹ * n⁻¹ * ∑ k, z k * u k) * (gn c * z c) := by ring
  have hR (c : κ) : (gn c - (∑ k, gn k) / n - z c * (∑ k, gn k * z k) / n) / s * u c =
      s⁻¹ * (gn c * u c) - (s⁻¹ * n⁻¹ * ∑ k, gn k) * u c -
        (s⁻¹ * n⁻¹ * ∑ k, gn k * z k) * (z c * u c) := by ring
  simp_rw [hL, hR, Finset.sum_sub_distrib, ← Finset.mul_sum]; ring

end Row

/-- Multi-row layer normalization with independent scale and shift per cell `(r, c)`. -/
noncomputable def layerNormCells {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ) (p : ρ × κ) : ℝ :=
  lnNorm eps (fun c => w (.inl (p.1, c))) p.2 * w (.inr (.inl p)) + w (.inr (.inr p))

/-- Backward step for `layerNormCells`. `eps > 0` (or a non-constant row) is needed; the Rust
code does not check `eps`, so with `eps = 0` and a constant row `std` is `0` and the f32 code
computes `0 / 0 = NaN`. -/
noncomputable def layerNormCellsBwd {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ) (g : ρ × κ → ℝ) :
    (ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ
  | .inl (r, c) =>
      let row := fun k => w (.inl (r, k)); let z := lnNorm eps row
      let gn := fun k => g (r, k) * w (.inr (.inl (r, k)))
      (gn c - (∑ k, gn k) / Fintype.card κ - z c * (∑ k, gn k * z k) / Fintype.card κ) /
        lnStd eps row
  | .inr (.inl p) => g p * lnNorm eps (fun k => w (.inl (p.1, k))) p.2
  | .inr (.inr p) => g p

/-- Base theorem: `layerNormCellsBwd` is the right backward step of `layerNormCells` whenever
`0 < lnVar + eps` on every row. `eps > 0` (or a non-constant row) is needed; the code does not
check `eps`, and with `eps = 0` on a constant row `std` is `0` so f32 computes `0 / 0 = NaN`. -/
theorem layerNormCells_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ]
    (eps : ℝ) (w : (ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ)
    (h : ∀ r : ρ, 0 < lnVar (fun c => w (.inl (r, c))) + eps) :
    RightBackward (layerNormCells eps) (layerNormCellsBwd eps w) w := by
  intro g
  let rowCLM (r : ρ) : ((ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ) →L[ℝ] (κ → ℝ) :=
    pi fun k => proj (.inl (r, k))
  let gamCLM (p : ρ × κ) : ((ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ) →L[ℝ] ℝ := proj (.inr (.inl p))
  let betCLM (p : ρ × κ) : ((ρ × κ) ⊕ ((ρ × κ) ⊕ (ρ × κ)) → ℝ) →L[ℝ] ℝ := proj (.inr (.inr p))
  have hrow (r : ρ) (y) : rowCLM r y = fun k => y (.inl (r, k)) := rfl
  have hy (p : ρ × κ) :=
    ((((hasFDerivAt_lnNorm eps (fun k => w (.inl (p.1, k))) p.2 (h p.1)).comp w
      (rowCLM p.1).hasFDerivAt).mul (gamCLM p).hasFDerivAt).add
      (betCLM p).hasFDerivAt).const_mul (g p)
  refine (HasFDerivAt.fun_sum fun p _ => hy p).congr_fderiv ?_
  ext v
  simp [asMap, layerNormCellsBwd, Fintype.sum_sum_type, Fintype.sum_prod_type, hrow, gamCLM,
    betCLM]
  simp_rw [Finset.sum_add_distrib]; rw [add_assoc, add_left_comm]
  refine congrArg₂ (· + ·) ?_ (congrArg₂ (· + ·) ?_ ?_)
  · exact Finset.sum_congr rfl fun _ _ => by simp_rw [← mul_assoc]; exact row_grad_sum _ _ _ _
  · simp_rw [← mul_assoc]
  · rfl

/-- General reindexing lemma: pulling an operation's input back along `e : α → β` pushes its right
backward step forward by summing over fibers (zero outside the range of `e`). -/
theorem rightBackward_reindex {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ] [DecidableEq β]
    {F : (α → ℝ) → γ → ℝ} {bwd : (γ → ℝ) → α → ℝ} {w : β → ℝ} (e : α → β)
    (h : RightBackward F bwd (fun a => w (e a))) :
    RightBackward (fun y => F (fun a => y (e a)))
      (fun g b => ∑ a, if e a = b then bwd g a else 0) w := by
  intro g
  let pull : (β → ℝ) →L[ℝ] (α → ℝ) := pi fun a => proj (e a)
  refine ((h g).comp w pull.hasFDerivAt).congr_fderiv ?_
  ext v; simp [asMap, pull]; simp_rw [Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm]; simp

/-- Layer normalization reading input via `d : ρ × κ → ξ` and scale/shift via `e : ρ × κ → π`. -/
noncomputable def layerNormMapped {ρ κ ξ π : Type*} [Fintype κ] (eps : ℝ)
    (d : ρ × κ → ξ) (e : ρ × κ → π) (w : ξ ⊕ (π ⊕ π) → ℝ) : ρ × κ → ℝ :=
  layerNormCells eps fun a => w (Sum.map d (Sum.map e e) a)

/-- Backward step for `layerNormMapped`; entries outside `d` and `e`'s ranges get `0`. -/
noncomputable def layerNormMappedBwd {ρ κ ξ π : Type*} [Fintype ρ] [Fintype κ]
    [DecidableEq ξ] [DecidableEq π] (eps : ℝ) (d : ρ × κ → ξ) (e : ρ × κ → π)
    (w : ξ ⊕ (π ⊕ π) → ℝ) (g : ρ × κ → ℝ) : ξ ⊕ (π ⊕ π) → ℝ
  | .inl i => ∑ p : ρ × κ, if d p = i then
      layerNormCellsBwd eps (fun a => w (Sum.map d (Sum.map e e) a)) g (.inl p) else 0
  | .inr (.inl j) => ∑ p : ρ × κ, if e p = j then
      g p * lnNorm eps (fun k => w (.inl (d (p.1, k)))) p.2 else 0
  | .inr (.inr j) => ∑ p : ρ × κ, if e p = j then g p else 0

/-- `layerNormMappedBwd` is the right backward step of `layerNormMapped`, derived from
`layerNormCells_rightBackward` via `rightBackward_reindex` along `Sum.map d (Sum.map e e)`. -/
theorem layerNormMapped_rightBackward {ρ κ ξ π : Type*}
    [Fintype ρ] [Fintype κ] [Fintype ξ] [Fintype π] [DecidableEq ξ] [DecidableEq π]
    (eps : ℝ) (d : ρ × κ → ξ) (e : ρ × κ → π) (w : ξ ⊕ (π ⊕ π) → ℝ)
    (h : ∀ r : ρ, 0 < lnVar (fun c => w (.inl (d (r, c)))) + eps) :
    RightBackward (layerNormMapped eps d e) (layerNormMappedBwd eps d e w) w := by
  have h0 := rightBackward_reindex (Sum.map d (Sum.map e e))
    (layerNormCells_rightBackward eps (fun a => w (Sum.map d (Sum.map e e) a)) h)
  have hbwd : (fun g b => ∑ a, if Sum.map d (Sum.map e e) a = b then
      layerNormCellsBwd eps (fun a => w (Sum.map d (Sum.map e e) a)) g a else 0) =
      layerNormMappedBwd eps d e w := by
    funext g b; rcases b with i | j | j
    · simp [layerNormMappedBwd, Fintype.sum_sum_type]
    · simp [layerNormMappedBwd, Fintype.sum_sum_type, layerNormCellsBwd]
    · simp [layerNormMappedBwd, Fintype.sum_sum_type, layerNormCellsBwd]
  rwa [hbwd] at h0

/-- Multi-row layer normalization on `(x, (gamma, beta))` with shared `gamma, beta : κ → ℝ`. -/
noncomputable def layerNormRows {ρ κ : Type*} [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ) (p : ρ × κ) : ℝ :=
  lnNorm eps (fun c => w (.inl (p.1, c))) p.2 * w (.inr (.inl p.2)) + w (.inr (.inr p.2))

/-- Backward step for `layerNormRows` matching `LayerNormBackward` in `autograd/ops/normalize.rs`.
`eps > 0` (or a non-constant row) is needed; the code does not check `eps`, and with `eps = 0` on
a constant row `std` is `0` so the f32 code computes `0 / 0 = NaN`. -/
noncomputable def layerNormRowsBwd {ρ κ : Type*} [Fintype ρ] [Fintype κ] (eps : ℝ)
    (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ) (g : ρ × κ → ℝ) : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ
  | .inl (r, c) =>
      let row := fun k => w (.inl (r, k)); let z := lnNorm eps row
      let gn := fun k => g (r, k) * w (.inr (.inl k))
      (gn c - (∑ k, gn k) / Fintype.card κ - z c * (∑ k, gn k * z k) / Fintype.card κ) /
        lnStd eps row
  | .inr (.inl c) => ∑ r, g (r, c) * lnNorm eps (fun k => w (.inl (r, k))) c
  | .inr (.inr c) => ∑ r, g (r, c)

/-- `layerNormRowsBwd` is the right backward step of `layerNormRows` (`d = id`, `e = Prod.snd`).
`eps > 0` (or a non-constant row) is needed; the code does not check `eps`, and with `eps = 0` on
a constant row `std` is `0` so the f32 code computes `0 / 0 = NaN`. -/
theorem layerNormRows_rightBackward {ρ κ : Type*} [Fintype ρ] [Fintype κ]
    (eps : ℝ) (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ)
    (h : ∀ r : ρ, 0 < lnVar (fun c => w (.inl (r, c))) + eps) :
    RightBackward (layerNormRows eps) (layerNormRowsBwd eps w) w := by
  classical
  have h0 := layerNormMapped_rightBackward eps id Prod.snd w h
  have hbwd : layerNormMappedBwd eps id Prod.snd w = layerNormRowsBwd eps w := by
    funext g b; rcases b with ⟨r, c⟩ | c | c
    · simp [layerNormMappedBwd, layerNormCellsBwd, layerNormRowsBwd]
    · simp [layerNormMappedBwd, layerNormRowsBwd, Fintype.sum_prod_type]
    · simp [layerNormMappedBwd, layerNormRowsBwd, Fintype.sum_prod_type]
  rwa [hbwd] at h0

/-- Corollary of `layerNormRows_rightBackward` when `0 < eps` (since `lnVar ≥ 0`).
`eps > 0` is needed on constant rows; the code does not check `eps`, and with `eps = 0` on a
constant row `std` is `0` so the f32 code computes `0 / 0 = NaN`. -/
theorem layerNormRows_rightBackward_pos {ρ κ : Type*} [Fintype ρ] [Fintype κ]
    (eps : ℝ) (heps : 0 < eps) (w : (ρ × κ) ⊕ (κ ⊕ κ) → ℝ) :
    RightBackward (layerNormRows eps) (layerNormRowsBwd eps w) w :=
  layerNormRows_rightBackward eps w fun _ => add_pos_of_nonneg_of_pos (lnVar_nonneg _) heps

-- Concrete instantiation of `layerNormRows_rightBackward` on 2×2 inputs with eps = 1.
example :
    let w : (Fin 2 × Fin 2) ⊕ (Fin 2 ⊕ Fin 2) → ℝ := fun
      | .inl (r, c) => (r.val : ℝ) + (c.val : ℝ)
      | .inr (.inl _) => 1 | .inr (.inr _) => 0
    RightBackward (layerNormRows (ρ := Fin 2) (κ := Fin 2) 1) (layerNormRowsBwd 1 w) w :=
  layerNormRows_rightBackward 1 _ fun _ => add_pos_of_nonneg_of_pos (lnVar_nonneg _) one_pos

/-- Multi-row layer normalization reading input rows through `d` and scale/shift through `e`. -/
noncomputable def layerNormRowsLonger {ρ κ ξ π : Type*} [Fintype κ] (eps : ℝ)
    (d : ρ × κ → ξ) (e : κ → π) (w : ξ ⊕ (π ⊕ π) → ℝ) : ρ × κ → ℝ :=
  layerNormRows eps fun a => w (Sum.map d (Sum.map e e) a)

/-- Backward step for `layerNormRowsLonger`; entries outside `d` and `e`'s ranges get `0`. -/
noncomputable def layerNormRowsLongerBwd {ρ κ ξ π : Type*} [Fintype ρ] [Fintype κ]
    [DecidableEq ξ] [DecidableEq π] (eps : ℝ) (d : ρ × κ → ξ) (e : κ → π)
    (w : ξ ⊕ (π ⊕ π) → ℝ) (g : ρ × κ → ℝ) : ξ ⊕ (π ⊕ π) → ℝ
  | .inl i => ∑ p : ρ × κ, if d p = i then
      layerNormRowsBwd eps (fun a => w (Sum.map d (Sum.map e e) a)) g (.inl p) else 0
  | .inr (.inl j) => ∑ c : κ, if e c = j then
      ∑ r, g (r, c) * lnNorm eps (fun k => w (.inl (d (r, k)))) c else 0
  | .inr (.inr j) => ∑ c : κ, if e c = j then ∑ r, g (r, c) else 0

/-- `layerNormRowsLongerBwd` is the right backward step of `layerNormRowsLonger`, derived from
`layerNormRows_rightBackward` via `rightBackward_reindex` along `Sum.map d (Sum.map e e)`. -/
theorem layerNormRows_longer_rightBackward {ρ κ ξ π : Type*}
    [Fintype ρ] [Fintype κ] [Fintype ξ] [Fintype π] [DecidableEq ξ] [DecidableEq π]
    (eps : ℝ) (d : ρ × κ → ξ) (e : κ → π) (w : ξ ⊕ (π ⊕ π) → ℝ)
    (h : ∀ r : ρ, 0 < lnVar (fun c => w (.inl (d (r, c)))) + eps) :
    RightBackward (layerNormRowsLonger eps d e) (layerNormRowsLongerBwd eps d e w) w := by
  have h0 := rightBackward_reindex (Sum.map d (Sum.map e e))
    (layerNormRows_rightBackward eps (fun a => w (Sum.map d (Sum.map e e) a)) h)
  have hbwd : (fun g b => ∑ a, if Sum.map d (Sum.map e e) a = b then
      layerNormRowsBwd eps (fun a => w (Sum.map d (Sum.map e e) a)) g a else 0) =
      layerNormRowsLongerBwd eps d e w := by
    funext g b; rcases b with i | j | j
    · simp [layerNormRowsLongerBwd, Fintype.sum_sum_type]
    · simp [layerNormRowsLongerBwd, Fintype.sum_sum_type, layerNormRowsBwd]
    · simp [layerNormRowsLongerBwd, Fintype.sum_sum_type, layerNormRowsBwd]
  rwa [hbwd] at h0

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

/-- Buggy old backward on 2×2 input with width-3 parameters: replaces the `beta` gradient with a
sum over flat positions `r * 2 + c` modulo `3` (parameter length) instead of `2` (row length). -/
noncomputable def layerNormRowsOldBwd (eps : ℝ)
    (w : (Fin 2 × Fin 2) ⊕ (Fin 3 ⊕ Fin 3) → ℝ) (g : Fin 2 × Fin 2 → ℝ) :
    (Fin 2 × Fin 2) ⊕ (Fin 3 ⊕ Fin 3) → ℝ
  | .inr (.inr p) => ∑ q : Fin 2 × Fin 2, if (q.1.val * 2 + q.2.val) % 3 = p.val then g q else 0
  | a => layerNormRowsLongerBwd eps id (Fin.castLE (Nat.le_succ 2)) w g a

/-- The old modulo-parameter-width `beta` gradient is wrong on 2×2 zeros with `eps = 1` and
width-3 parameters. -/
theorem layerNormRowsOldBwd_not_rightBackward :
    ¬ RightBackward (layerNormRowsLonger 1 id (Fin.castLE (Nat.le_succ 2)))
      (layerNormRowsOldBwd 1 0) (0 : (Fin 2 × Fin 2) ⊕ (Fin 3 ⊕ Fin 3) → ℝ) := by
  intro hold
  have hnew := layerNormRows_longer_rightBackward (ρ := Fin 2) (κ := Fin 2)
    (ξ := Fin 2 × Fin 2) (π := Fin 3) 1 id (Fin.castLE (Nat.le_succ 2)) 0 fun _ =>
      add_pos_of_nonneg_of_pos (lnVar_nonneg _) one_pos
  have heq := rightBackward_unique hnew hold (fun _ => 1) (.inr (.inr 2))
  simp only [layerNormRowsLongerBwd, layerNormRowsOldBwd, Fintype.sum_prod_type,
    Fin.sum_univ_two, Fin.ext_iff, Fin.val_castLE] at heq
  simp at heq

end ProvableContracts.Autograd
