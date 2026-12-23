import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Data.Real.Sqrt
import Mathlib.Logic.Function.Iterate

/-!
# Table-Mode Zero-Gradient Obstruction
`train_tabular_from_spec` (`crates/aprender-train/src/config/train/loader/helpers.rs`) ran
`trainer.train_epoch(batches, Clone::clone)`, so `Trainer::train_step` (`train/trainer/step.rs`)
ignored weights. Over `ℝ`, constant predictions give derivative `asMap 0`, and plain SGD
(`optim/sgd.rs`, `momentum = 0`) and Adam (`optim/adam.rs`) from zero state leave `w` fixed.
Honest scope: `SGD::step`, `Adam::step`, `AdamW::step` (`optim/adamw.rs`) skip `grad = None`;
with present `Some(0)`, `AdamW::step` with `weight_decay > 0` WOULD move nonzero weights.
-/

namespace ProvableContracts.Autograd

private lemma asMap_apply {ι : Type*} [Fintype ι] (g v : ι → ℝ) :
    asMap g v = ∑ j, g j * v j := by
  simp [asMap]
private lemma asMap_zero {ι : Type*} [Fintype ι] : asMap (0 : ι → ℝ) = 0 := by
  ext v; simp [asMap_apply]
private lemma asMap_eq_zero {ι : Type*} [Fintype ι] {g : ι → ℝ} (h : asMap g = 0) : g = 0 := by
  classical
  funext i
  let e : ι → ℝ := fun j => if j = i then 1 else 0
  have hi : asMap g e = 0 := by rw [h]; simp
  simp [asMap_apply, e, mul_ite, Finset.sum_ite_eq'] at hi
  exact hi

/-- Constant `pred` (`helpers.rs`, `train_tabular_from_spec`) has zero `RightBackward`. -/
theorem const_pred_rightBackward {ι κ : Type*} [Fintype ι] [Fintype κ]
    (pred : (ι → ℝ) → κ → ℝ) (x : κ → ℝ) (hconst : ∀ u, pred u = x) (w : ι → ℝ) :
    RightBackward pred (fun _ => 0) w := by
  intro g; dsimp only
  have h : (fun y => ∑ i, g i * pred y i) = fun _ => ∑ i, g i * x i :=
    funext fun y => by rw [hconst y]
  rw [h, asMap_zero]; exact hasFDerivAt_const (∑ i, g i * x i) w
/-- Any loss `L` on constant `pred` has derivative `asMap 0` (`step.rs`, `Trainer::train_step`). -/
theorem const_pred_loss_hasFDerivAt_zero {ι : Type*} [Fintype ι] {P : Type*}
    (L : P → ℝ) (pred : (ι → ℝ) → P) (c : P) (hconst : ∀ u, pred u = c) (w : ι → ℝ) :
    HasFDerivAt (fun u => L (pred u)) (asMap 0) w := by
  have hfun : (fun u => L (pred u)) = fun _ => L c := by funext u; rw [hconst u]
  rw [hfun, asMap_zero]; exact hasFDerivAt_const (L c) w
/-- Any gradient `g` of `w ↦ L (pred w)` for constant `pred` is `0` (`Trainer::train_step`). -/
theorem const_pred_grad_eq_zero {ι : Type*} [Fintype ι] {P : Type*}
    (L : P → ℝ) (pred : (ι → ℝ) → P) (c : P) (hconst : ∀ u, pred u = c)
    (w g : ι → ℝ) (hg : HasFDerivAt (fun u => L (pred u)) (asMap g) w) : g = 0 := by
  have heq := hg.unique (const_pred_loss_hasFDerivAt_zero L pred c hconst w)
  rw [asMap_zero] at heq; exact asMap_eq_zero heq

/-- Plain SGD (`optim/sgd.rs`, `SGD::step`, `momentum = 0`, scalar and `simd_axpy`). -/
def sgdStep {ι : Type*} (lr : ℝ) (g w : ι → ℝ) : ι → ℝ := fun i => w i - lr * g i
/-- `SGD::step` (`optim/sgd.rs`, `momentum = 0`) leaves `w` unchanged when `g = 0`. -/
theorem sgdStep_zero_grad {ι : Type*} (lr : ℝ) (w : ι → ℝ) : sgdStep lr 0 w = w := by
  funext i; simp [sgdStep]
/-- Any `n` plain `SGD::step` (`optim/sgd.rs`, `momentum = 0`) steps with `g = 0` fix `w`. -/
theorem sgdStep_zero_grad_iterate {ι : Type*} (lr : ℝ) (n : ℕ) (w : ι → ℝ) :
    (sgdStep lr 0)^[n] w = w := by
  induction n with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply, sgdStep_zero_grad, ih]

/-- Per-parameter state of `Adam` (`crates/aprender-train/src/optim/adam.rs`). -/
@[ext] structure AdamState (ι : Type*) where
  w : ι → ℝ
  m : ι → ℝ
  v : ι → ℝ
  t : ℕ
/-- `Adam::step` (`optim/adam.rs`, `simd_adam_update` in `optim/simd/adam.rs`) for present `g`.
Unlike `AdamW::step` (`optim/adamw.rs`), there is no decoupled weight-decay factor. -/
noncomputable def adamStep {ι : Type*} (lr b1 b2 eps : ℝ) (g : ι → ℝ) (s : AdamState ι) :
    AdamState ι :=
  let lr_t := lr * (Real.sqrt (1 - b2 ^ (s.t + 1)) / (1 - b1 ^ (s.t + 1)))
  let m' : ι → ℝ := fun i => b1 * s.m i + (1 - b1) * g i
  let v' : ι → ℝ := fun i => b2 * s.v i + (1 - b2) * (g i * g i)
  ⟨fun i => s.w i - lr_t * m' i / (Real.sqrt (v' i) + eps), m', v', s.t + 1⟩
/-- With `β₁, β₂ ∈ [0, 1)` and `eps > 0`, `Adam::step` (`optim/adam.rs`) has positive denoms. -/
theorem adamStep_denoms_pos (b1 b2 eps : ℝ) (t : ℕ) (h1 : 0 ≤ b1) (h1' : b1 < 1)
    (h2 : 0 ≤ b2) (h2' : b2 < 1) (he : 0 < eps) :
    0 < 1 - b1 ^ (t + 1) ∧ 0 < 1 - b2 ^ (t + 1) ∧ 0 < Real.sqrt 0 + eps :=
  ⟨sub_pos.mpr (pow_lt_one₀ h1 h1' (by omega)),
   sub_pos.mpr (pow_lt_one₀ h2 h2' (by omega)), by rw [Real.sqrt_zero, zero_add]; exact he⟩
/-- `Adam::step` (`optim/adam.rs`) from `m = 0, v = 0` at `g = 0` fixes `w, m, v`, bumps `t`. -/
theorem adamStep_zero_grad {ι : Type*} (lr b1 b2 eps : ℝ) (w : ι → ℝ) (t : ℕ) :
    adamStep lr b1 b2 eps 0 ⟨w, 0, 0, t⟩ = ⟨w, 0, 0, t + 1⟩ := by
  refine AdamState.ext ?_ ?_ ?_ rfl <;> (funext i; simp [adamStep])
/-- Any `n` `Adam::step` (`optim/adam.rs`) steps from zero moments with `g = 0` fix `w, m, v`. -/
theorem adamStep_zero_grad_iterate {ι : Type*} (lr b1 b2 eps : ℝ) (n : ℕ) (w : ι → ℝ) (t : ℕ) :
    (adamStep lr b1 b2 eps 0)^[n] ⟨w, 0, 0, t⟩ = ⟨w, 0, 0, t + n⟩ := by
  induction n generalizing t with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply, adamStep_zero_grad, ih,
      show t + 1 + k = t + (k + 1) by omega]

/-- End-to-end obstruction (`helpers.rs::train_tabular_from_spec`, `step.rs::Trainer::train_step`):
constant `pred` gives `g = 0` and `n` plain `SGD::step` or `Adam::step` steps fix `w`. -/
theorem table_mode_no_training {ι : Type*} [Fintype ι] {P : Type*}
    (L : P → ℝ) (pred : (ι → ℝ) → P) (c : P) (hconst : ∀ u, pred u = c)
    (w g : ι → ℝ) (hg : HasFDerivAt (fun u => L (pred u)) (asMap g) w)
    (lr b1 b2 eps : ℝ) (n : ℕ) :
    g = 0 ∧ (sgdStep lr g)^[n] w = w ∧
      (adamStep lr b1 b2 eps g)^[n] ⟨w, 0, 0, 0⟩ = ⟨w, 0, 0, n⟩ := by
  have hgz := const_pred_grad_eq_zero L pred c hconst w g hg
  subst hgz
  exact ⟨rfl, sgdStep_zero_grad_iterate lr n w, by rw [adamStep_zero_grad_iterate, Nat.zero_add]⟩

/-- Positive control: `pred w = w` with `w i ≠ t` has nonzero grad and `SGD::step` moves `w`. -/
theorem identity_pred_moves_weights {ι : Type*} [Fintype ι] [DecidableEq ι]
    (i : ι) (t lr : ℝ) (w : ι → ℝ) (hne : w i ≠ t) (hlr : 0 < lr) :
    ∃ g : ι → ℝ, HasFDerivAt (fun u : ι → ℝ => (u i - t) * (u i - t)) (asMap g) w ∧
      g ≠ 0 ∧ sgdStep lr g w ≠ w := by
  let g : ι → ℝ := fun j => if j = i then 2 * (w i - t) else 0
  let p : (ι → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj i
  have h0 : HasFDerivAt (fun u : ι → ℝ => p u) p w := p.hasFDerivAt
  rw [show (fun u : ι → ℝ => p u) = fun u => u i from funext fun u => by simp [p]] at h0
  have hp : HasFDerivAt (fun u : ι → ℝ => u i - t) p w := by simp [h0]
  have hderiv : HasFDerivAt (fun u : ι → ℝ => (u i - t) * (u i - t)) (asMap g) w := by
    convert hp.mul hp using 1
    ext v; simp [asMap_apply, g, p, ite_mul, Finset.sum_ite_eq']; ring
  have hg : g ≠ 0 := fun h => hne (by
    have hi : g i = 0 := congr_fun h i
    rw [show g i = 2 * (w i - t) from if_pos rfl] at hi
    linarith)
  refine ⟨g, hderiv, hg, fun h => hg (funext fun j => ?_)⟩
  have hj : w j - lr * g j = w j := congr_fun h j
  exact (mul_eq_zero.mp (by linarith : lr * g j = 0)).resolve_left (ne_of_gt hlr)

/-- Non-vacuity: concrete reals satisfy all hypotheses and freeze `w` over 10 steps. -/
example :
    let w : Fin 1 → ℝ := fun _ => 3
    let pred : (Fin 1 → ℝ) → Fin 1 → ℝ := fun _ _ => 1
    RightBackward pred (fun _ => 0) w ∧
    (0 < 1 - (0.9 : ℝ) ^ 1 ∧ 0 < 1 - (0.999 : ℝ) ^ 1 ∧ 0 < Real.sqrt 0 + (0.001 : ℝ)) ∧
    (sgdStep (0.1 : ℝ) 0)^[10] w = w ∧
    (adamStep (0.1 : ℝ) 0.9 0.999 0.001 0)^[10] ⟨w, 0, 0, 0⟩ = ⟨w, 0, 0, 10⟩ := by
  intro w pred
  let L : (Fin 1 → ℝ) → ℝ := fun p => (p 0 - 5) * (p 0 - 5)
  have hc : ∀ u : Fin 1 → ℝ, pred u = fun _ => 1 := fun _ => rfl
  have h := table_mode_no_training L pred _ hc w 0
    (const_pred_loss_hasFDerivAt_zero L pred _ hc w) 0.1 0.9 0.999 0.001 10
  exact ⟨const_pred_rightBackward pred _ hc w, adamStep_denoms_pos 0.9 0.999 0.001 0
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num), h.2.1, h.2.2⟩

end ProvableContracts.Autograd
