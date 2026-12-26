import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The running statistics of `BatchNorm1d`

Models the two buffers in `BatchNorm1d::forward` (`crates/aprender-core/src/nn/normalization/mod.rs`) for
one feature: `x` holds its `n` values in the batch, over samples and positions. `m` is the momentum. The
buffers start at mean 0 and variance 1.

All over the reals: the rounding of `f32` is not covered.
-/

namespace ProvableContracts.BatchNorm.RunningBuffers

open Finset

variable {n : ℕ}

/-- The buffers of one feature. -/
structure Buffers where
  mean : ℝ
  var : ℝ

/-- `BatchNorm1d::new` -/
def start : Buffers := ⟨0, 1⟩

noncomputable def batchMeanOf (x : Fin n → ℝ) : ℝ := (∑ i, x i) / n

/-- `var_sum` -/
noncomputable def squareSum (x : Fin n → ℝ) : ℝ := ∑ i, (x i - batchMeanOf x) ^ 2

/-- The variance with divisor `n - 1` -/
noncomputable def unbiasedVar (x : Fin n → ℝ) : ℝ := squareSum x / ((n : ℝ) - 1)

/-- The buffers after one forward pass in training mode. -/
noncomputable def trainStep (m : ℝ) (b : Buffers) (x : Fin n → ℝ) : Buffers :=
  { mean := (1 - m) * b.mean + m * batchMeanOf x
    var := if 1 < n then (1 - m) * b.var + m * unbiasedVar x else b.var }

/-- A batch of any size. -/
abbrev Batch := (n : ℕ) × (Fin n → ℝ)

/-- What a layer does with a feature: train on a batch, or evaluate it. -/
inductive Pass
  | train (x : Batch)
  | eval (x : Batch)

/-- The buffers after one forward pass in either mode. -/
noncomputable def passStep (m : ℝ) (b : Buffers) : Pass → Buffers
  | .train x => trainStep m b x.2
  | .eval _ => b

/-- One output value in eval mode. -/
noncomputable def evalOut (γ β ε : ℝ) (b : Buffers) (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  (x i - b.mean) * (1 / √(b.var + ε)) * γ + β

theorem unbiasedVar_nonneg (x : Fin n → ℝ) (hn : 1 < n) : 0 ≤ unbiasedVar x := by
  have : (1 : ℝ) < n := by exact_mod_cast hn
  exact div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (by linarith)

/-- The mean and the variance after `K` passes over one batch. -/
theorem after_passes (m : ℝ) (x : Fin n → ℝ) (K : ℕ) :
    ((fun b => trainStep m b x)^[K] start).mean = batchMeanOf x * (1 - (1 - m) ^ K) ∧
      (1 < n → ((fun b => trainStep m b x)^[K] start).var =
        1 + (unbiasedVar x - 1) * (1 - (1 - m) ^ K)) := by
  induction K with
  | zero => simp [start]
  | succ K ih =>
    rw [Function.iterate_succ_apply']
    generalize (fun b => trainStep m b x)^[K] start = b at ih ⊢
    refine ⟨?_, fun hn => ?_⟩
    · simp only [trainStep, ih.1]
      ring
    · simp only [trainStep, if_pos hn, ih.2 hn]
      ring

theorem reach_pos {m : ℝ} (h0 : 0 < m) (h1 : m < 1) {K : ℕ} (hK : 1 ≤ K) :
    0 < 1 - (1 - m) ^ K ∧ 1 - (1 - m) ^ K < 1 := by
  have h2 := pow_pos (sub_pos.2 h1) K
  have h3 := pow_lt_one₀ (sub_nonneg.2 h1.le) (by linarith) (by omega : K ≠ 0)
  constructor <;> linarith

-- Status: proved
/-- **The running mean goes towards the mean of the batch.** After `K ≥ 1` training passes over a batch
with mean `μ` it is `μ (1 - (1 - m) ^ K)`, and for `μ ≠ 0` it lies strictly between 0 and `μ`. -/
theorem running_mean_closed_form {m : ℝ} (h0 : 0 < m) (h1 : m < 1) (x : Fin n → ℝ) {K : ℕ}
    (hK : 1 ≤ K) (hμ : batchMeanOf x ≠ 0) :
    ((fun b => trainStep m b x)^[K] start).mean = batchMeanOf x * (1 - (1 - m) ^ K) ∧
      ((0 < batchMeanOf x ∧ 0 < ((fun b => trainStep m b x)^[K] start).mean ∧
          ((fun b => trainStep m b x)^[K] start).mean < batchMeanOf x) ∨
        (batchMeanOf x < 0 ∧ batchMeanOf x < ((fun b => trainStep m b x)^[K] start).mean ∧
          ((fun b => trainStep m b x)^[K] start).mean < 0)) := by
  have h := (after_passes m x K).1
  obtain ⟨hr0, hr1⟩ := reach_pos h0 h1 hK
  refine ⟨h, ?_⟩
  rw [h]
  rcases lt_or_gt_of_ne hμ with hneg | hpos
  · exact Or.inr ⟨hneg, by nlinarith, mul_neg_of_neg_of_pos hneg hr0⟩
  · exact Or.inl ⟨hpos, mul_pos hpos hr0, by nlinarith⟩

-- Status: proved
/-- **The running variance goes towards the unbiased variance `v` of the batch.** After `K ≥ 1` training
passes over a batch of more than one value it is `1 + (v - 1) (1 - (1 - m) ^ K)`. So it has left its first
value 1 exactly if `v ≠ 1`. -/
theorem running_var_closed_form {m : ℝ} (h0 : 0 < m) (h1 : m < 1) (x : Fin n → ℝ) (hn : 1 < n) {K : ℕ}
    (hK : 1 ≤ K) :
    ((fun b => trainStep m b x)^[K] start).var = 1 + (unbiasedVar x - 1) * (1 - (1 - m) ^ K) ∧
      (((fun b => trainStep m b x)^[K] start).var ≠ 1 ↔ unbiasedVar x ≠ 1) := by
  have h := (after_passes m x K).2 hn
  refine ⟨h, ?_⟩
  rw [h, ne_eq, ne_eq, not_iff_not, add_eq_left, mul_eq_zero, sub_eq_zero,
    or_iff_left (reach_pos h0 h1 hK).1.ne']

/-- Why `v ≠ 1` is needed: the batch `-1, 0, 1` varies, its unbiased variance is 1, and the running
variance never moves. -/
theorem unit_variance_batch_keeps_start (m : ℝ) (K : ℕ) :
    ((fun b => trainStep m b ![-1, 0, 1])^[K] start).var = 1 := by
  rw [(after_passes m ![-1, 0, 1] K).2 (by norm_num)]
  have : unbiasedVar ![(-1 : ℝ), 0, 1] = 1 := by
    simp [unbiasedVar, squareSum, batchMeanOf, Fin.sum_univ_succ]
    norm_num
  rw [this]
  ring

-- Status: proved
/-- **The running variance is never negative**, after any sequence of training and eval passes over
batches of any size, for a momentum in `[0, 1]`. -/
theorem running_var_never_negative {m : ℝ} (h0 : 0 ≤ m) (h1 : m ≤ 1) (passes : List Pass) :
    0 ≤ (passes.foldl (passStep m) start).var := by
  have h : ∀ (b : Buffers), 0 ≤ b.var → 0 ≤ (passes.foldl (passStep m) b).var := by
    induction passes with
    | nil => exact fun b hb => hb
    | cons p ps ih =>
      intro b hb
      refine ih _ ?_
      cases p with
      | eval _ => exact hb
      | train x =>
        simp only [passStep, trainStep]
        split_ifs with hn
        · exact add_nonneg (mul_nonneg (sub_nonneg.2 h1) hb) (mul_nonneg h0 (unbiasedVar_nonneg _ hn))
        · exact hb
  exact h start zero_le_one

-- Status: proved
/-- **Eval mode uses the buffers and leaves them.** Any number of eval passes keeps the buffers, so later
passes give what they would have given without them. The output at a value depends on the buffers and on
that value alone: any two batches that share it, of any size, give the same output there. -/
theorem eval_uses_and_keeps_buffers (m γ β ε : ℝ) (b : Buffers) :
    (∀ (evals : List Batch) (later : List Pass),
        (evals.map Pass.eval ++ later).foldl (passStep m) b = later.foldl (passStep m) b) ∧
      ∀ (n k : ℕ) (x : Fin n → ℝ) (z : Fin k → ℝ) (i : Fin n) (j : Fin k), x i = z j →
        evalOut γ β ε b x i = evalOut γ β ε b z j ∧
          evalOut γ β ε b x i = (x i - b.mean) / √(b.var + ε) * γ + β := by
  refine ⟨fun evals later => ?_, fun n k x z i j h => ⟨by simp only [evalOut, h], ?_⟩⟩
  · induction evals with
    | nil => rfl
    | cons e es ih => exact ih
  · simp only [evalOut, mul_one_div]

end ProvableContracts.BatchNorm.RunningBuffers
