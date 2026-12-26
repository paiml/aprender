import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# The losses of the classification fine-tuning, and the step that refuses a bad batch

Models `cross_entropy_loss`, `weighted_cross_entropy` and `bce_with_logits_loss`
(`crates/aprender-train/src/finetune/classification.rs`) over the real numbers: how large a loss can get for
finite logits. The bounds say which logits have a loss that fits into `f32`; rounding is not covered.

`guardedStep` models `train_batch`: each sample gives a loss and a gradient, or `none` if one of them is not
finite.
-/

namespace ProvableContracts.Training.ClassificationLosses

open Finset Real

variable {K : ℕ}

/-- `cross_entropy_loss` for the class `t`: `log(∑ exp x_j) - x_t`, with the largest logit taken out -/
noncomputable def xent (x : Fin K → ℝ) (t : Fin K) : ℝ := log (∑ j, exp (x j - x t))

/-- The probability of class `t`, as `weighted_cross_entropy` computes it: `m` is the largest logit. -/
noncomputable def prob (m : ℝ) (x : Fin K → ℝ) (t : Fin K) : ℝ := exp (x t - m) / ∑ j, exp (x j - m)

/-- `weighted_cross_entropy`, with the floor `δ` (1e-10 in the code) under the probability -/
noncomputable def flooredXent (δ w m : ℝ) (x : Fin K → ℝ) (t : Fin K) : ℝ :=
  -w * log (if prob m x t < δ then δ else prob m x t)

/-- One term of `bce_with_logits_loss` -/
noncomputable def bceTerm (x y : ℝ) : ℝ := max x 0 - x * y + log (1 + exp (-|x|))

/-- `bce_with_logits_loss` -/
noncomputable def bceMean (x y : Fin K → ℝ) : ℝ := (∑ i, bceTerm (x i) (y i)) / K

/-- Whatever is taken out as `m`, the probability gives the same loss. -/
theorem xent_eq_neg_log_prob (m : ℝ) (x : Fin K → ℝ) (t : Fin K) : -log (prob m x t) = xent x t := by
  have hs : ∑ j, exp (x j - m) = exp (x t - m) * ∑ j, exp (x j - x t) := by
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by rw [← exp_add]; ring_nf
  have hp : 0 < ∑ j, exp (x j - x t) := sum_pos (fun j _ => exp_pos _) ⟨t, mem_univ t⟩
  rw [prob, xent, hs, ← div_div, div_self (exp_pos _).ne', one_div, log_inv, neg_neg]

theorem xent_nonneg (x : Fin K → ℝ) (t : Fin K) : 0 ≤ xent x t := by
  refine log_nonneg ?_
  have h := single_le_sum (f := fun j => exp (x j - x t)) (fun j _ => (exp_pos _).le) (mem_univ t)
  simpa using h

-- Status: proved
/-- **The cross-entropy is as large as the logits are apart, and no larger**: it is not negative, and with a
largest logit `m` it lies between `m - x_t` and `m - x_t + log K`. So it fits into `f32` when that gap does,
and it cannot fit when the gap does not. -/
theorem cross_entropy_between_gap_and_gap_plus_log {x : Fin K → ℝ} {t s : Fin K} (hs : ∀ j, x j ≤ x s) :
    0 ≤ xent x t ∧ x s - x t ≤ xent x t ∧ xent x t ≤ x s - x t + log K := by
  have hK : (0 : ℝ) < K := by exact_mod_cast t.pos
  have hp : 0 < ∑ j, exp (x j - x t) := sum_pos (fun j _ => exp_pos _) ⟨t, mem_univ t⟩
  refine ⟨xent_nonneg x t, ?_, ?_⟩
  · rw [xent, le_log_iff_exp_le hp]
    exact single_le_sum (f := fun j => exp (x j - x t)) (fun j _ => (exp_pos _).le) (mem_univ s)
  · have h : ∑ j, exp (x j - x t) ≤ K * exp (x s - x t) := by
      have := sum_le_card_nsmul univ (fun j => exp (x j - x t)) (exp (x s - x t)) fun j _ =>
        exp_le_exp.2 (by linarith [hs j])
      simpa using this
    calc xent x t ≤ log (K * exp (x s - x t)) := log_le_log hp h
      _ = x s - x t + log K := by rw [log_mul hK.ne' (exp_pos _).ne', log_exp]; ring

-- Status: proved
/-- **With the floor, the loss of a sample is bounded for all logits**: it lies in `[0, w log(1/δ)]`, and
where the probability is not below the floor it is `w` times the cross-entropy. -/
theorem floored_cross_entropy_bounded {δ w : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hw : 0 ≤ w) (m : ℝ)
    (x : Fin K → ℝ) (t : Fin K) :
    0 ≤ flooredXent δ w m x t ∧ flooredXent δ w m x t ≤ w * log (1 / δ) ∧
      (δ ≤ prob m x t → flooredXent δ w m x t = w * xent x t) := by
  have hlog : log (1 / δ) = -log δ := by rw [one_div, log_inv]
  have hδ0 : log δ ≤ 0 := log_nonpos hδ.le hδ1
  have hx := xent_nonneg x t
  have hp := xent_eq_neg_log_prob m x t
  refine ⟨?_, ?_, fun h => ?_⟩
  · unfold flooredXent
    split_ifs
    · linarith [mul_nonneg hw (neg_nonneg.2 hδ0)]
    · linarith [mul_nonneg hw (hp ▸ hx : 0 ≤ -log (prob m x t))]
  · rw [hlog]
    unfold flooredXent
    split_ifs with h
    · linarith
    · have := mul_le_mul_of_nonneg_left (neg_le_neg (log_le_log hδ (not_lt.1 h))) hw
      linarith
  · rw [flooredXent, if_neg (not_lt.2 h), ← hp]; ring

theorem bceTerm_mem {x y : ℝ} (hy : 0 ≤ y) (hy1 : y ≤ 1) :
    0 ≤ bceTerm x y ∧ bceTerm x y ≤ |x| + log 2 := by
  have hl0 : 0 ≤ log (1 + exp (-|x|)) := log_nonneg (by linarith [exp_pos (-|x|)])
  have hl2 : log (1 + exp (-|x|)) ≤ log 2 := by
    refine log_le_log (by positivity) ?_
    linarith [exp_le_one_iff.2 (neg_nonpos.2 (abs_nonneg x))]
  have hr : 0 ≤ max x 0 - x * y ∧ max x 0 - x * y ≤ |x| := by
    rcases le_total 0 x with h | h
    · rw [max_eq_left h, abs_of_nonneg h]
      constructor <;> nlinarith
    · rw [max_eq_right h, abs_of_nonpos h]
      constructor <;> nlinarith
  exact ⟨add_nonneg hr.1 hl0, add_le_add hr.2 hl2⟩

-- Status: proved
/-- **The BCE loss is at most `log 2` above the largest logit**, for targets in `[0, 1]`: if no logit is
larger than `M` in size, the mean lies in `[0, M + log 2]`. -/
theorem bce_mean_bounded {x y : Fin K → ℝ} {M : ℝ} (hM : 0 ≤ M) (hx : ∀ i, |x i| ≤ M)
    (hy : ∀ i, 0 ≤ y i ∧ y i ≤ 1) : 0 ≤ bceMean x y ∧ bceMean x y ≤ M + log 2 := by
  have h2 : 0 ≤ log 2 := log_nonneg one_le_two
  refine ⟨div_nonneg (sum_nonneg fun i _ => (bceTerm_mem (hy i).1 (hy i).2).1) (Nat.cast_nonneg _), ?_⟩
  refine div_le_of_le_mul₀ (Nat.cast_nonneg _) (by positivity) ?_
  have := sum_le_card_nsmul univ (fun i => bceTerm (x i) (y i)) (M + log 2) fun i _ =>
    (bceTerm_mem (hy i).1 (hy i).2).2.trans (by linarith [hx i])
  rwa [card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm] at this

/-! ## The step -/

variable {W G S : Type*} [AddCommMonoid G]

/-- The gradient of a batch: the sum over the samples, or `none` as soon as one sample has none. -/
def batchGrad (g : W → S → Option G) (w : W) : List S → Option G
  | [] => some 0
  | s :: rest => (g w s).bind fun a => (batchGrad g w rest).map fun b => a + b

/-- `train_batch`: the optimizer `opt` runs only on a gradient that is there. -/
def guardedStep (opt : W → G → W) (g : W → S → Option G) (w : W) (batch : List S) : W :=
  (batchGrad g w batch).elim w (opt w)

theorem batchGrad_eq_none (g : W → S → Option G) (w : W) (batch : List S) :
    batchGrad g w batch = none ↔ ∃ s ∈ batch, g w s = none := by
  induction batch with
  | nil => simp [batchGrad]
  | cons s rest ih =>
    simp only [batchGrad, List.mem_cons, exists_eq_or_imp, ← ih]
    cases g w s <;> simp

-- Status: proved
/-- **One bad sample leaves the state as it was**, wherever it stands in the batch, and training goes on
with the next batch as if the bad one had not been there. A batch without a bad sample takes the step with
the sum of its gradients. -/
theorem bad_batch_is_skipped (opt : W → G → W) (g : W → S → Option G) (w : W) (batch : List S) :
    ((∃ s ∈ batch, g w s = none) → guardedStep opt g w batch = w ∧
        ∀ next, guardedStep opt g (guardedStep opt g w batch) next = guardedStep opt g w next) ∧
      ∀ f : S → G, (∀ s ∈ batch, g w s = some (f s)) →
        guardedStep opt g w batch = opt w (batch.map f).sum := by
  refine ⟨fun h => ?_, fun f hf => ?_⟩
  · have hw : guardedStep opt g w batch = w := by
      rw [guardedStep, (batchGrad_eq_none g w batch).2 h]; rfl
    exact ⟨hw, fun next => by rw [hw]⟩
  · have hb : batchGrad g w batch = some (batch.map f).sum := by
      induction batch with
      | nil => rfl
      | cons s rest ih =>
        rw [batchGrad, hf s (by simp), ih fun s hs => hf s (List.mem_cons_of_mem _ hs)]
        simp
    rw [guardedStep, hb]; rfl

-- Status: proved
/-- The leaderboard of the tuner: the losses in order, with `⊤` for a trial that failed or diverged. The
trials with a finite loss come first, the lowest one at the top; no failed trial stands before one of them. -/
theorem failed_trials_sort_last {board : List (WithTop ℝ)} (h : board.Pairwise (· ≤ ·)) :
    ∃ (finite : List ℝ) (failed : ℕ), finite.Pairwise (· ≤ ·) ∧
      board = finite.map (fun x : ℝ => (x : WithTop ℝ)) ++ List.replicate failed ⊤ := by
  induction board with
  | nil => exact ⟨[], 0, List.Pairwise.nil, rfl⟩
  | cons a rest ih =>
    obtain ⟨ha, hr⟩ := List.pairwise_cons.1 h
    obtain ⟨finite, failed, hf, rfl⟩ := ih hr
    induction a using WithTop.recTopCoe with
    | top =>
      have hnil : finite = [] := by
        cases finite with
        | nil => rfl
        | cons x xs => simpa using ha x (by simp)
      subst hnil
      exact ⟨[], failed + 1, List.Pairwise.nil, by simp [List.replicate_succ]⟩
    | coe x =>
      refine ⟨x :: finite, failed, List.pairwise_cons.2 ⟨fun y hy => ?_, hf⟩, by simp⟩
      exact WithTop.coe_le_coe.1 (ha y (by simp [hy]))

end ProvableContracts.Training.ClassificationLosses
