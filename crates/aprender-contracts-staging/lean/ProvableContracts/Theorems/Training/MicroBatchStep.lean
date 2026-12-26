import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# One optimizer step from several micro-batches

Models `accumulate_gradients`, `apply_accumulated_gradients` and `clip_grad_norm_refs`, and `train_batch_parallel`
of `DataParallelCoordinator` (`crates/aprender-train/src/`), over a normed space: the trainable parameters as one
vector, `g s` the gradient of the sample `s`. Rounding is not covered.
-/

namespace ProvableContracts.Training.MicroBatchStep

section Gradients

variable {S G : Type*} [NormedAddCommGroup G]

private theorem sum_flatten_map (g : S → G) (micro : List (List S)) :
    (micro.map fun b => (b.map g).sum).sum = (micro.flatten.map g).sum := by
  induction micro with
  | nil => simp
  | cons b rest ih => simp [ih]

variable [NormedSpace ℝ G]

/-- What `train_batch` hands to clipping: the sum over the batch, divided by its size -/
noncomputable def meanGrad (g : S → G) (batch : List S) : G := (batch.length : ℝ)⁻¹ • (batch.map g).sum

/-- What `apply_accumulated_gradients` makes of the micro-batches: one sum, divided by the number of samples -/
noncomputable def accumulated (g : S → G) (micro : List (List S)) : G :=
  ((micro.map List.length).sum : ℝ)⁻¹ • (micro.map fun b => (b.map g).sum).sum

/-- `clip_grad_norm_refs` -/
noncomputable def clip (c : ℝ) (v : G) : G := if c < ‖v‖ then (c / ‖v‖) • v else v

-- Status: proved
/-- However a batch is cut into micro-batches, the accumulated gradient is that of the whole batch. For `K`
micro-batches of the same size it is the average of their mean gradients. -/
theorem accumulated_is_the_whole_batch (g : S → G) (micro : List (List S)) :
    accumulated g micro = meanGrad g micro.flatten ∧
      ∀ m : ℕ, (∀ b ∈ micro, b.length = m) →
        (micro.length : ℝ)⁻¹ • (micro.map (meanGrad g)).sum = accumulated g micro := by
  refine ⟨by rw [accumulated, meanGrad, sum_flatten_map, List.length_flatten], fun m hm => ?_⟩
  have hl : (micro.map List.length).sum = micro.length * m := by
    rw [List.map_congr_left hm]; simp
  have hs : (micro.map (meanGrad g)).sum = (m : ℝ)⁻¹ • (micro.map fun b => (b.map g).sum).sum := by
    rw [List.smul_sum, List.map_map]
    exact congrArg List.sum (List.map_congr_left fun b hb => by simp [meanGrad, hm b hb])
  rw [hs, accumulated, hl, smul_smul, Nat.cast_mul, mul_inv]

-- Status: proved
/-- The division by the number of samples keeps the gradient no longer than the longest one of a sample. -/
theorem accumulated_norm_le {g : S → G} {micro : List (List S)} {M : ℝ} (hM : 0 ≤ M)
    (hg : ∀ b ∈ micro, ∀ s ∈ b, ‖g s‖ ≤ M) : ‖accumulated g micro‖ ≤ M := by
  rw [(accumulated_is_the_whole_batch g micro).1]
  have hf : ∀ s ∈ micro.flatten, ‖g s‖ ≤ M := fun s hs => by
    obtain ⟨b, hb, hsb⟩ := List.mem_flatten.1 hs
    exact hg b hb s hsb
  generalize micro.flatten = batch at hf
  have hsum : ‖(batch.map g).sum‖ ≤ batch.length * M := by
    induction batch with
    | nil => simp
    | cons s rest ih =>
      have h1 := hf s (by simp)
      have h2 := ih fun x hx => hf x (by simp [hx])
      have h3 := norm_add_le (g s) (rest.map g).sum
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
      linarith
  rw [meanGrad, norm_smul, Real.norm_of_nonneg (by positivity)]
  rcases Nat.eq_zero_or_pos batch.length with h0 | h0
  · simpa [h0] using hM
  · have : (0 : ℝ) < batch.length := by exact_mod_cast h0
    rw [inv_mul_le_iff₀ this]
    exact hsum

-- Status: proved
/-- Clipping gives a gradient of norm `min ‖v‖ c`, so of at most `c`. -/
theorem clip_norm_eq_min {c : ℝ} (hc : 0 ≤ c) (v : G) : ‖clip c v‖ = min ‖v‖ c := by
  unfold clip
  split_ifs with h
  · have hv : 0 < ‖v‖ := hc.trans_lt h
    rw [norm_smul, Real.norm_of_nonneg (by positivity), div_mul_cancel₀ _ hv.ne', min_eq_right h.le]
  · rw [min_eq_left (not_lt.1 h)]

-- Status: proved
/-- Clipping keeps the direction. -/
theorem clip_keeps_direction {c : ℝ} (hc : 0 < c) (v : G) :
    ‖clip c v‖⁻¹ • clip c v = ‖v‖⁻¹ • v := by
  rw [clip_norm_eq_min hc.le]
  unfold clip
  split_ifs with h
  · have hv : 0 < ‖v‖ := hc.trans h
    rw [min_eq_right h.le, smul_smul]
    congr 1
    field_simp
  · rw [min_eq_left (not_lt.1 h)]

-- Status: proved
/-- The mean loss of a batch lies in the range of the losses of its samples. -/
theorem batch_mean_loss_mem {loss : S → ℝ} {batch : List S} {M : ℝ} (hM : 0 ≤ M)
    (h : ∀ s ∈ batch, 0 ≤ loss s ∧ loss s ≤ M) :
    0 ≤ (batch.map loss).sum / batch.length ∧ (batch.map loss).sum / batch.length ≤ M := by
  have hsum : 0 ≤ (batch.map loss).sum ∧ (batch.map loss).sum ≤ M * batch.length := by
    induction batch with
    | nil => simp
    | cons s rest ih =>
      have h1 := h s (by simp)
      have h2 := ih fun x hx => h x (by simp [hx])
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
      constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  exact ⟨div_nonneg hsum.1 (Nat.cast_nonneg _), div_le_of_le_mul₀ (Nat.cast_nonneg _) hM hsum.2⟩

end Gradients

section Replicas

variable {W G : Type*}

/-- One replica: its weights `r.1`, and the gradient `r.2` of its shard, `none` if that is not finite -/
abbrev Replica (W G : Type*) := W × Option G

open Classical in
/-- `train_batch_parallel`: no replica steps if the gradient of one shard is missing. Else each one steps, and
then all take the weights of the first. -/
noncomputable def parallelStep (opt : W → G → W) (replicas : List (Replica W G)) : List W :=
  if ∃ r ∈ replicas, r.2 = none then replicas.map Prod.fst
  else
    let stepped := replicas.map fun r => r.2.elim r.1 (opt r.1)
    stepped.map fun w => stepped.headD w

-- Status: proved
/-- One bad shard, at any place, leaves all replicas as they were; without one, all end with the step of the
first replica. -/
theorem replicas_step_together (opt : W → G → W) (first : Replica W G) (rest : List (Replica W G)) :
    ((∃ r ∈ first :: rest, r.2 = none) →
        parallelStep opt (first :: rest) = (first :: rest).map Prod.fst) ∧
      ∀ g, first.2 = some g → (∀ r ∈ rest, r.2 ≠ none) →
        ∀ w ∈ parallelStep opt (first :: rest), w = opt first.1 g := by
  refine ⟨fun h => if_pos h, fun g hg hr w hw => ?_⟩
  have hn : ¬∃ r ∈ first :: rest, r.2 = none := by
    rintro ⟨r, hr', h0⟩
    rcases List.mem_cons.1 hr' with rfl | hm
    · simp [hg] at h0
    · exact hr r hm h0
  rw [parallelStep, if_neg hn] at hw
  obtain ⟨_, _, rfl⟩ := List.mem_map.1 hw
  simp [hg]

end Replicas

end ProvableContracts.Training.MicroBatchStep
