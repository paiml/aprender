import ProvableContracts.Theorems.Autograd.TrainLossesSoftmax

/-! # Counted Causal LM Loss and Zero-at-Zero L1 Gradient
Proves over ℝ the loss repairs for `lm-batches`:
1. `CausalLMLoss::forward` (`crates/aprender-train/src/train/loss/causal_lm.rs`): counted loss over
   `Option (Fin V)` targets (skipping `none` in both sum and mean), exact Fréchet derivative for
   the unclamped loss (`counted_lm_backward`) and for the code's `1e-10`-clamped loss above `1e-10`
   (`counted_lm_clamped_backward`), `RightBackward`, invariance under appended filler positions,
   disagreement with the old `causalLmValue` on concrete logits, and equality with old
   `causalLmValue`/`causalLmGrad` when all positions are counted.
2. `L1Loss::forward` (`crates/aprender-train/src/train/loss/mse/l1_loss.rs`): zero-at-zero sign
   gradient, its subgradient and differentiability properties, and gradient-step behavior at a
   perfect fit compared to the old `l1Grad`.
-/

namespace ProvableContracts.Autograd

open scoped Topology
open ContinuousLinearMap (proj sum_apply smul_apply comp_apply zero_apply)
open CrossEntropy (softmax onehotVec cross_entropy)

section CountedCausalLM

/-- Number of counted (`some`) positions in a target sequence
    (`crates/aprender-train/src/train/loss/causal_lm.rs`, `CausalLMLoss::forward`). -/
def countedCount {S V : ℕ} (tgt : Fin S → Option (Fin V)) : ℕ :=
  ∑ pos : Fin S, match tgt pos with | some _ => 1 | none => 0

/-- Unclamped counted causal LM loss: mean of `-log softmax(logits pos)(k)` over counted (`some k`)
    positions (whereas `CausalLMLoss::forward` in
    `crates/aprender-train/src/train/loss/causal_lm.rs` clamps probabilities at `1e-10`; see
    `countedLmClampedValue`). A `none` target models a negative or NaN target (skipped in both sum
    and denominator); a target `≥ V` is refused by the code. With no counted position
    (`countedCount tgt = 0`), the Rust code returns `NaN` and no gradient while Lean's `0 / 0`
    is `0`. -/
noncomputable def countedLmValue {S V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ) : ℝ :=
  (∑ pos : Fin S, match tgt pos with
    | some k => -Real.log (softmax (row z pos) k)
    | none => 0) / countedCount tgt

/-- Clamped counted causal LM loss as computed by `CausalLMLoss::forward`
    (`crates/aprender-train/src/train/loss/causal_lm.rs`): clamps each counted probability at
    `1e-10` before `log` and divides by `countedCount tgt`. A `none` target models a negative or
    NaN target (skipped in both sum and denominator); a target `≥ V` is refused by the code; with
    no counted position Rust returns `NaN` and no gradient while Lean's `0 / 0` is `0`. -/
noncomputable def countedLmClampedValue {S V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ) : ℝ :=
  (∑ pos : Fin S, match tgt pos with
    | some k => -Real.log (max (softmax (row z pos) k) (1e-10 : ℝ))
    | none => 0) / countedCount tgt

/-- Counted causal LM gradient: `(softmax - onehot) / N` at counted positions and `0` at `none`
    positions (`crates/aprender-train/src/train/loss/causal_lm.rs`, `CausalLMLoss::forward`).
    With no counted position Rust produces no gradient while Lean's `0 / 0` is `0`. -/
noncomputable def countedLmGrad {S V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ) (p : Fin S × Fin V) : ℝ :=
  match tgt p.1 with
  | some k => (softmax (row z p.1) p.2 - onehotVec k p.2) / countedCount tgt
  | none => 0

private lemma countedLm_sum_Lpos {S V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ) :
    ∑ pos : Fin S,
      (match tgt pos with
      | some k => (countedCount tgt : ℝ)⁻¹ •
          ((asMap (fun i => softmax (row z pos) i - onehotVec k i)).comp
            (ContinuousLinearMap.pi fun i => proj (pos, i)))
      | none => 0) = asMap (countedLmGrad tgt z) := by
  ext v
  rw [sum_apply, asMap_apply, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun pos _ => ?_
  cases h : tgt pos with
  | none =>
    simp only [countedLmGrad, h, zero_apply, zero_mul, Finset.sum_const_zero]
  | some k =>
    simp only [countedLmGrad, h, smul_apply, comp_apply, smul_eq_mul, asMap_apply,
      Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show (ContinuousLinearMap.pi fun j => proj (pos, j)) v i = v (pos, i) from rfl,
      div_eq_inv_mul]
    ring

/-- Exact Fréchet derivative of the unclamped counted loss `countedLmValue` for all `S`, `V`, and
    targets (the gradient of `CausalLMLoss::forward`,
    `crates/aprender-train/src/train/loss/causal_lm.rs`; the code itself clamps probabilities at
    `1e-10`, see `counted_lm_clamped_backward`). A target `≥ V` is refused by the code; with no
    counted position Rust gives `NaN` and no gradient while Lean's `0 / 0` is `0`. -/
theorem counted_lm_backward {S V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ) :
    HasFDerivAt (countedLmValue tgt) (asMap (countedLmGrad tgt z)) z := by
  let N : ℝ := countedCount tgt
  let rCLM (pos : Fin S) : (Fin S × Fin V → ℝ) →L[ℝ] RVec V :=
    ContinuousLinearMap.pi fun i => proj (pos, i)
  let term (pos : Fin S) (w : Fin S × Fin V → ℝ) : ℝ :=
    (match tgt pos with
      | some k => -Real.log (softmax (row w pos) k)
      | none => 0) / N
  let Lpos (pos : Fin S) : (Fin S × Fin V → ℝ) →L[ℝ] ℝ :=
    match tgt pos with
    | some k => N⁻¹ • ((asMap (fun i => softmax (row z pos) i - onehotVec k i)).comp (rCLM pos))
    | none => 0
  have hterm (pos : Fin S) : HasFDerivAt (term pos) (Lpos pos) z := by
    cases h : tgt pos with
    | none =>
      have h0 : term pos = fun _ => 0 :=
        funext fun _ => by simp only [term, h, zero_div]
      simp only [h0, Lpos, h]
      exact hasFDerivAt_const 0 z
    | some k =>
      have hfeq : term pos = fun w => N⁻¹ * cross_entropy (onehotVec k) (row w pos) :=
        funext fun w => by
          simp only [term, h]
          rw [← exp_neg_ce_onehot k (row w pos), Real.log_exp, neg_neg, div_eq_inv_mul]
      have hc := (hasDerivAt_const_mul N⁻¹).comp_hasFDerivAt z
        (HasFDerivAt.comp z (ce_backward (onehotVec k) (row z pos) (sum_onehotVec k))
          (rCLM pos).hasFDerivAt)
      rw [hfeq]
      simp only [Lpos, h]
      exact hc
  rw [show countedLmValue tgt = fun w => ∑ pos, term pos w from
    funext fun _ => Finset.sum_div _ _ _, ← countedLm_sum_Lpos tgt z]
  exact HasFDerivAt.fun_sum fun pos _ => hterm pos

example : HasFDerivAt
    (countedLmValue (fun pos : Fin 2 => if pos = 0 then some (0 : Fin 2) else none))
    (asMap (countedLmGrad (fun pos : Fin 2 => if pos = 0 then some (0 : Fin 2) else none)
      (fun _ => 0))) (fun _ => 0) :=
  counted_lm_backward (fun pos : Fin 2 => if pos = 0 then some (0 : Fin 2) else none)
    (fun _ => 0)

/-- `CausalLMLoss::forward` (`crates/aprender-train/src/train/loss/causal_lm.rs`) computes
    `countedLmClampedValue`, and `countedLmGrad` is its exact Fréchet derivative when every
    counted target probability exceeds `1e-10`. Hypothesis `hprob` keeps every counted term above
    the clamp; below `1e-10` the clamped term is locally constant (as in `causal_lm_clamp_wrong`)
    so `countedLmGrad` is inexact. With no counted position Rust gives `NaN` and no gradient while
    Lean's `0 / 0` is `0`. -/
theorem counted_lm_clamped_backward {S V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ)
    (hprob : ∀ pos k, tgt pos = some k → (1e-10 : ℝ) < softmax (row z pos) k) :
    HasFDerivAt (countedLmClampedValue tgt) (asMap (countedLmGrad tgt z)) z := by
  let N : ℝ := countedCount tgt
  let rCLM (pos : Fin S) : (Fin S × Fin V → ℝ) →L[ℝ] RVec V :=
    ContinuousLinearMap.pi fun i => proj (pos, i)
  let term (pos : Fin S) (w : Fin S × Fin V → ℝ) : ℝ :=
    (match tgt pos with
      | some k => -Real.log (max (softmax (row w pos) k) (1e-10 : ℝ))
      | none => 0) / N
  let Lpos (pos : Fin S) : (Fin S × Fin V → ℝ) →L[ℝ] ℝ :=
    match tgt pos with
    | some k => N⁻¹ • ((asMap (fun i => softmax (row z pos) i - onehotVec k i)).comp (rCLM pos))
    | none => 0
  have hterm (pos : Fin S) : HasFDerivAt (term pos) (Lpos pos) z := by
    cases h : tgt pos with
    | none =>
      have h0 : term pos = fun _ => 0 :=
        funext fun _ => by simp only [term, h, zero_div]
      simp only [h0, Lpos, h]
      exact hasFDerivAt_const 0 z
    | some k =>
      have hev : term pos =ᶠ[𝓝 z] fun w => N⁻¹ * cross_entropy (onehotVec k) (row w pos) :=
        Filter.Eventually.mono
          ((isOpen_lt continuous_const (continuous_row_softmax pos k)).mem_nhds (hprob pos k h))
          fun w hw => by
            simp only [term, h]
            rw [max_eq_left (le_of_lt hw), ← exp_neg_ce_onehot k (row w pos), Real.log_exp,
              neg_neg, div_eq_inv_mul]
      have hc := (hasDerivAt_const_mul N⁻¹).comp_hasFDerivAt z
        (HasFDerivAt.comp z (ce_backward (onehotVec k) (row z pos) (sum_onehotVec k))
          (rCLM pos).hasFDerivAt)
      simpa only [Lpos, h] using hc.congr_of_eventuallyEq hev
  rw [show countedLmClampedValue tgt = fun w => ∑ pos, term pos w from
    funext fun _ => Finset.sum_div _ _ _, ← countedLm_sum_Lpos tgt z]
  exact HasFDerivAt.fun_sum fun pos _ => hterm pos

example : HasFDerivAt
    (countedLmClampedValue (fun pos : Fin 2 => if pos = 0 then some (0 : Fin 2) else none))
    (asMap (countedLmGrad (fun pos : Fin 2 => if pos = 0 then some (0 : Fin 2) else none)
      (fun _ => 0))) (fun _ => 0) :=
  counted_lm_clamped_backward _ (fun _ => 0) fun pos k h => by
    have h0 : pos = 0 := by
      by_contra hne
      simp [hne] at h
    subst h0
    rw [if_pos rfl] at h
    cases h
    rw [show softmax (row (fun _ : Fin 2 × Fin 2 => (0 : ℝ)) 0) 0 = 1 / 2 from softmax_zero_two]
    norm_num

/-- Repaired `CausalLMLoss::forward` (`crates/aprender-train/src/train/loss/causal_lm.rs`)
    satisfies `RightBackward` for the unclamped one-element loss `countedLmValue` when scaled by
    upstream `s ()` (with no counted position Rust gives `NaN` and no gradient while Lean's `0 / 0`
    is `0`). -/
theorem counted_lm_rightBackward {S V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ) :
    RightBackward (fun w (_ : Unit) => countedLmValue tgt w)
      (fun s p => s () * countedLmGrad tgt z p) z :=
  rightBackward_of_grad (counted_lm_backward tgt z)

/-- When every position has a valid in-vocab target (`some (tgt pos)`), repaired
    `CausalLMLoss::forward` (`crates/aprender-train/src/train/loss/causal_lm.rs`:
    `countedLmClampedValue` and `countedLmGrad`) equals the old `causalLmValue` and `causalLmGrad`
    over ℝ (f32 bit-for-bit equality is tested, not proved here). -/
theorem counted_lm_all_counted_eq_old {S V : ℕ} (tgt : Fin S → Fin V)
    (z : Fin S × Fin V → ℝ) :
    countedLmClampedValue (fun pos => some (tgt pos)) z =
        causalLmValue (fun pos => (tgt pos).val) z ∧
      countedLmGrad (fun pos => some (tgt pos)) z =
        causalLmGrad (fun pos => (tgt pos).val) z := by
  have hcnt : countedCount (fun pos => some (tgt pos)) = S := by
    simp [countedCount]
  refine ⟨?_, ?_⟩
  · unfold countedLmClampedValue causalLmValue
    rw [hcnt]
    congr 1
    refine Finset.sum_congr rfl fun pos _ => ?_
    simp only [dif_pos (tgt pos).isLt]
  · funext p
    unfold countedLmGrad causalLmGrad onehotVec
    dsimp only
    rw [hcnt, if_pos (tgt p.1).isLt]
    simp only [Fin.ext_iff]

/-- Append `K` uncounted (`none`) filler positions after `S` target positions
    (`crates/aprender-train/src/train/loss/causal_lm.rs`, `CausalLMLoss::forward`). -/
def appendFillerTargets {S V : ℕ} (K : ℕ) (tgt : Fin S → Option (Fin V)) (pos : Fin (S + K)) :
    Option (Fin V) :=
  if h : pos.val < S then tgt ⟨pos.val, h⟩ else none

/-- Append `K` rows of arbitrary filler logits `f` after `z`
    (`crates/aprender-train/src/train/loss/causal_lm.rs`, `CausalLMLoss::forward`). -/
def appendFillerLogits {S K V : ℕ} (z : Fin S × Fin V → ℝ) (f : Fin K × Fin V → ℝ)
    (p : Fin (S + K) × Fin V) : ℝ :=
  if h : p.1.val < S then z (⟨p.1.val, h⟩, p.2)
  else f (⟨p.1.val - S, by have := p.1.isLt; omega⟩, p.2)

/-- Appending `K` uncounted (`none`) positions does not change `countedCount`
    (`crates/aprender-train/src/train/loss/causal_lm.rs`, `CausalLMLoss::forward`). -/
theorem countedCount_appendFiller {S K V : ℕ} (tgt : Fin S → Option (Fin V)) :
    countedCount (appendFillerTargets K tgt) = countedCount tgt := by
  unfold countedCount
  rw [Fin.sum_univ_add]
  have htL : ∀ pos : Fin S, appendFillerTargets K tgt (Fin.castAdd K pos) = tgt pos :=
    fun pos => dif_pos pos.isLt
  have htR : ∀ pos : Fin K, appendFillerTargets K tgt (Fin.natAdd S pos) = none :=
    fun pos => dif_neg (Nat.not_lt.mpr (Nat.le_add_right S pos.val))
  simp only [htL, htR, Finset.sum_const_zero, add_zero]

/-- Appending `K` uncounted filler positions with arbitrary logits `f` leaves `countedLmValue`
    and every old `countedLmGrad` entry unchanged, and gives gradient `0` at every new position
    (`crates/aprender-train/src/train/loss/causal_lm.rs`, `CausalLMLoss::forward`). -/
theorem counted_lm_append_filler {S K V : ℕ} (tgt : Fin S → Option (Fin V))
    (z : Fin S × Fin V → ℝ) (f : Fin K × Fin V → ℝ) :
    countedLmValue (appendFillerTargets K tgt) (appendFillerLogits z f) =
        countedLmValue tgt z ∧
      (∀ (pos : Fin S) (i : Fin V),
        countedLmGrad (appendFillerTargets K tgt) (appendFillerLogits z f)
          (Fin.castAdd K pos, i) = countedLmGrad tgt z (pos, i)) ∧
      (∀ (pos : Fin K) (i : Fin V),
        countedLmGrad (appendFillerTargets K tgt) (appendFillerLogits z f)
          (Fin.natAdd S pos, i) = 0) := by
  have htL : ∀ pos : Fin S, appendFillerTargets K tgt (Fin.castAdd K pos) = tgt pos :=
    fun pos => dif_pos pos.isLt
  have htR : ∀ pos : Fin K, appendFillerTargets K tgt (Fin.natAdd S pos) = none :=
    fun pos => dif_neg (Nat.not_lt.mpr (Nat.le_add_right S pos.val))
  have hrL : ∀ pos : Fin S, row (appendFillerLogits z f) (Fin.castAdd K pos) = row z pos :=
    fun pos => funext fun _ => dif_pos pos.isLt
  have hcnt : countedCount (appendFillerTargets K tgt) = countedCount tgt :=
    countedCount_appendFiller tgt
  refine ⟨?_, ?_, ?_⟩
  · unfold countedLmValue
    rw [hcnt, Fin.sum_univ_add]
    simp only [htL, htR, hrL, Finset.sum_const_zero, add_zero]
  · intro pos _
    unfold countedLmGrad
    dsimp only
    rw [hcnt, htL pos, hrL pos]
  · intro pos _
    unfold countedLmGrad
    dsimp only
    rw [htR pos]

/-- Old `CausalLMLoss::forward` (`crates/aprender-train/src/train/loss/causal_lm.rs`,
    `causalLmValue`) counts pad filler and gives a different loss than `countedLmValue`: with
    `V = 2`, counted logits `(0, 0)` (target `0`) and filler logits `(log 3, 0)` (old target `0`),
    the new value is `log 2`, the old value is `(log 2 + log (4 / 3)) / 2`, and they differ. -/
theorem old_causal_lm_filler_differs :
    countedLmValue (fun pos : Fin 2 => if pos = 0 then some (0 : Fin 2) else none)
        (fun p : Fin 2 × Fin 2 => if p.1 = 1 ∧ p.2 = 0 then Real.log 3 else 0) = Real.log 2 ∧
      causalLmValue (fun _ : Fin 2 => (0 : ℕ))
        (fun p : Fin 2 × Fin 2 => if p.1 = 1 ∧ p.2 = 0 then Real.log 3 else 0) =
        (Real.log 2 + Real.log (4 / 3)) / 2 ∧
      countedLmValue (fun pos : Fin 2 => if pos = 0 then some (0 : Fin 2) else none)
        (fun p : Fin 2 × Fin 2 => if p.1 = 1 ∧ p.2 = 0 then Real.log 3 else 0) ≠
        causalLmValue (fun _ : Fin 2 => (0 : ℕ))
          (fun p : Fin 2 × Fin 2 => if p.1 = 1 ∧ p.2 = 0 then Real.log 3 else 0) := by
  let z : Fin 2 × Fin 2 → ℝ := fun p => if p.1 = 1 ∧ p.2 = 0 then Real.log 3 else 0
  let newTgt : Fin 2 → Option (Fin 2) := fun pos => if pos = 0 then some 0 else none
  let oldTgt : Fin 2 → ℕ := fun _ => 0
  change countedLmValue newTgt z = Real.log 2 ∧
    causalLmValue oldTgt z = (Real.log 2 + Real.log (4 / 3)) / 2 ∧
    countedLmValue newTgt z ≠ causalLmValue oldTgt z
  have hsm0 : softmax (row z 0) 0 = 1 / 2 := by
    have hr : row z 0 = 0 := funext fun _ => by
      dsimp only [row, z]
      exact if_neg (fun h => (by decide : (0 : Fin 2) ≠ 1) h.1)
    rw [hr]
    exact softmax_zero_two
  have hsm1 : softmax (row z 1) 0 = 3 / 4 := by
    unfold softmax row
    rw [Fin.sum_univ_two]
    dsimp only [z]
    rw [if_pos ⟨rfl, rfl⟩, if_neg (fun h => (by decide : (1 : Fin 2) ≠ 0) h.2),
      Real.exp_log (by norm_num : (0 : ℝ) < 3), Real.exp_zero]
    norm_num
  have hlog2 : -Real.log (1 / 2 : ℝ) = Real.log 2 := by
    rw [one_div, Real.log_inv, neg_neg]
  have hlog43 : -Real.log (3 / 4 : ℝ) = Real.log (4 / 3) := by
    rw [show (3 / 4 : ℝ) = (4 / 3 : ℝ)⁻¹ by norm_num, Real.log_inv, neg_neg]
  have hnew : countedLmValue newTgt z = Real.log 2 := by
    have hcnt : countedCount newTgt = 1 := by
      unfold countedCount
      rw [Fin.sum_univ_two]
      dsimp only [newTgt]
      rw [if_pos rfl, if_neg (by decide : (1 : Fin 2) ≠ 0)]
      rfl
    unfold countedLmValue
    rw [hcnt, Fin.sum_univ_two]
    dsimp only [newTgt]
    rw [if_pos rfl, if_neg (by decide : (1 : Fin 2) ≠ 0)]
    dsimp only
    rw [hsm0, hlog2]
    simp only [add_zero, Nat.cast_one, div_one]
  have hold : causalLmValue oldTgt z = (Real.log 2 + Real.log (4 / 3)) / 2 := by
    unfold causalLmValue
    rw [Fin.sum_univ_two]
    dsimp only [oldTgt]
    rw [dif_pos (by norm_num : (0 : ℕ) < 2), dif_pos (by norm_num : (0 : ℕ) < 2),
      Fin.zero_eta, hsm0, hsm1,
      max_eq_left (by norm_num : (1e-10 : ℝ) ≤ 1 / 2),
      max_eq_left (by norm_num : (1e-10 : ℝ) ≤ 3 / 4), hlog2, hlog43, Nat.cast_ofNat]
  refine ⟨hnew, hold, ?_⟩
  rw [hnew, hold]
  intro heq
  have hlt : Real.log (4 / 3) < Real.log 2 := Real.log_lt_log (by norm_num) (by norm_num)
  linarith

end CountedCausalLM

section L1

variable {ι : Type*} [Fintype ι]

/-- Zero-at-zero sign: `-1` if `d < 0`, `1` if `0 < d`, `0` if `d = 0`
    (`crates/aprender-train/src/train/loss/mse/l1_loss.rs`, `L1Loss::forward`;
    in Rust both `+0.0` and `-0.0` differences give `0`). -/
noncomputable def signZero (d : ℝ) : ℝ :=
  if d < 0 then -1 else if 0 < d then 1 else 0

/-- Repaired L1 gradient `signZero (y i - t i) / n`
    (`crates/aprender-train/src/train/loss/mse/l1_loss.rs`, `L1Loss::forward`;
    length `0` gives `NaN` in Rust, `0` in Lean). -/
noncomputable def l1GradZero (t y : ι → ℝ) (i : ι) : ℝ :=
  signZero (y i - t i) / Fintype.card ι

/-- At a zero difference `y i = t i`, repaired `L1Loss::forward`
    (`crates/aprender-train/src/train/loss/mse/l1_loss.rs`) has gradient `0` (in Rust for both
    `+0.0` and `-0.0`). Hypothesis `h : y i = t i` says the difference is `0`; without it the
    code returns `+1 / n` (if `y i > t i`) or `-1 / n` (if `y i < t i`). -/
theorem l1GradZero_at_zero (t y : ι → ℝ) {i : ι} (h : y i = t i) :
    l1GradZero t y i = 0 := by
  simp [l1GradZero, signZero, h]

example : l1GradZero (fun _ : Fin 2 => (3 : ℝ)) (fun _ => 3) 0 = 0 :=
  l1GradZero_at_zero (fun _ : Fin 2 => (3 : ℝ)) (fun _ => 3) rfl

/-- Repaired `L1Loss::forward` (`crates/aprender-train/src/train/loss/mse/l1_loss.rs`) lies in
    the subgradient of `l1Value` everywhere (length `0` gives `NaN` in Rust, `0` in Lean). -/
theorem l1GradZero_subgradient (t y y' : ι → ℝ) :
    l1Value t y + ∑ i, l1GradZero t y i * (y' i - y i) ≤ l1Value t y' := by
  have hlhs : l1Value t y + ∑ i, l1GradZero t y i * (y' i - y i) =
      (∑ i, (|y i - t i| + signZero (y i - t i) * (y' i - y i))) / Fintype.card ι := by
    simp only [l1Value, l1GradZero, div_mul_eq_mul_div, ← Finset.sum_div, ← add_div,
      ← Finset.sum_add_distrib]
  rw [hlhs, l1Value]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  unfold signZero
  split_ifs with hlt hgt
  · rw [abs_of_neg hlt]
    linarith [neg_le_abs (y' i - t i)]
  · rw [abs_of_pos hgt]
    linarith [le_abs_self (y' i - t i)]
  · have h0 : y i - t i = 0 := le_antisymm (not_lt.mp hgt) (not_lt.mp hlt)
    rw [h0, abs_zero, zero_mul, add_zero]
    exact abs_nonneg _

/-- Repaired `L1Loss::forward` (`crates/aprender-train/src/train/loss/mse/l1_loss.rs`) gives the
    exact Fréchet derivative of `l1Value` when no difference is `0`. Hypothesis `h` avoids the
    kink of `|·|`; without it `l1Value` is not differentiable (`l1_not_differentiable`) and the
    code returns the valid subgradient `l1GradZero` (length `0` gives `NaN` in Rust, `0` in
    Lean). -/
theorem l1GradZero_backward (t y : ι → ℝ) (h : ∀ i, y i ≠ t i) :
    HasFDerivAt (l1Value t) (asMap (l1GradZero t y)) y := by
  have heq : l1GradZero t y = l1Grad t y := by
    funext i
    unfold l1GradZero l1Grad signZero signum
    by_cases hlt : y i - t i < 0
    · rw [if_pos hlt, if_pos hlt]
    · have hgt : 0 < y i - t i := lt_of_le_of_ne (not_lt.mp hlt) (sub_ne_zero.mpr (h i)).symm
      rw [if_neg hlt, if_neg hlt, if_pos hgt]
  rw [heq]
  exact l1_backward t y h

example : HasFDerivAt (l1Value (fun _ : Fin 2 => (0 : ℝ)))
    (asMap (l1GradZero (fun _ : Fin 2 => (0 : ℝ)) (fun _ => 2))) (fun _ => 2) :=
  l1GradZero_backward (fun _ : Fin 2 => (0 : ℝ)) (fun _ => 2) (fun _ => by norm_num)

/-- At a perfect fit `y = t`, a gradient step with repaired `L1Loss::forward` (`l1GradZero`,
    `crates/aprender-train/src/train/loss/mse/l1_loss.rs`) leaves `t` unchanged for any step size
    `η` (length `0` gives `NaN` in Rust, `0` in Lean). -/
theorem l1GradZero_perfect_fit_step (η : ℝ) (t : ι → ℝ) :
    (fun i => t i - η * l1GradZero t t i) = t := by
  funext i
  rw [l1GradZero_at_zero t t rfl, mul_zero, sub_zero]

/-- At a perfect fit `y = t`, old `L1Loss::forward` (`l1Grad`,
    `crates/aprender-train/src/train/loss/mse/l1_loss.rs`, modeling `+0.0` differences) has nonzero
    gradient `1 / n`, so a gradient step of size `η > 0` moves `t` to `t - η / n ≠ t` (strictly
    downward at every coordinate). Hypothesis `hne : Nonempty ι` means `n ≥ 1` (without it
    `predictions` is empty, Rust gives `NaN`, and in Lean `1 / 0 = 0`); `hη : 0 < η` means
    positive learning rate (at `η = 0` no step occurs; for `η < 0` the step moves upward). -/
theorem l1Grad_perfect_fit_step (hne : Nonempty ι) {η : ℝ} (hη : 0 < η) (t : ι → ℝ) :
    (∀ i, l1Grad t t i = 1 / Fintype.card ι ∧ l1Grad t t i ≠ 0) ∧
      (fun i => t i - η * l1Grad t t i) = (fun i => t i - η / Fintype.card ι) ∧
      (∀ i, t i - η * l1Grad t t i < t i) ∧
      (fun i => t i - η * l1Grad t t i) ≠ t := by
  have hn : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr (Fintype.card_pos_iff.mpr hne)
  have hg : ∀ i : ι, l1Grad t t i = 1 / Fintype.card ι :=
    fun _ => l1_at_zero t t rfl
  have hstep : (fun i => t i - η * l1Grad t t i) = fun i => t i - η / Fintype.card ι := by
    funext i
    rw [hg i, mul_one_div]
  have hlt : ∀ i : ι, t i - η * l1Grad t t i < t i := by
    intro i
    rw [hg i, mul_one_div]
    linarith [div_pos hη hn]
  refine ⟨fun i => ⟨hg i, by rw [hg i]; exact (div_pos one_pos hn).ne'⟩, hstep, hlt, ?_⟩
  intro heq
  obtain ⟨i₀⟩ := hne
  exact (hlt i₀).ne (congrFun heq i₀)

example :
    (∀ i : Fin 2, l1Grad (fun _ => (3 : ℝ)) (fun _ => 3) i = 1 / 2 ∧
      l1Grad (fun _ => (3 : ℝ)) (fun _ => 3) i ≠ 0) ∧
    (fun i : Fin 2 => (3 : ℝ) - 1 * l1Grad (fun _ => 3) (fun _ => 3) i) =
      (fun _ => 3 - 1 / 2) ∧
    (∀ i : Fin 2, (3 : ℝ) - 1 * l1Grad (fun _ => 3) (fun _ => 3) i < 3) ∧
    (fun i : Fin 2 => (3 : ℝ) - 1 * l1Grad (fun _ => 3) (fun _ => 3) i) ≠ (fun _ => 3) := by
  simpa only [Fintype.card_fin, Nat.cast_ofNat] using
    l1Grad_perfect_fit_step (ι := Fin 2) ⟨0⟩ (by norm_num : (0 : ℝ) < 1) (fun _ => 3)

end L1

end ProvableContracts.Autograd
