import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# SGD with momentum while the learning rate changes

One weight of `SGD` in `aprender-train`. The buffer holds the gradients without the learning rate,
so a new rate counts from the next step on. `step` is the loop for short tensors, `stepSimd` the two
`axpy` calls for long ones. The numbers are real numbers: rounding is left out, and the Rust tests
compare the two.
-/

namespace ProvableContracts.Training.SgdMomentum

/-- The weight and its buffer; there is none before the first step -/
structure State where
  θ : ℝ
  b : Option ℝ

/-- `momentum_step_small`: the first step takes the gradient as it is -/
noncomputable def step (μ lr g : ℝ) (s : State) : State :=
  let b := match s.b with
    | none => g
    | some v => v * μ + g
  ⟨s.θ - b * lr, some b⟩

/-- `momentum_step_simd`: the buffer begins at 0, then `b *= μ`, `b += 1 * g`, `θ += -lr * b` -/
noncomputable def stepSimd (μ lr g : ℝ) (s : State) : State :=
  let b := s.b.getD 0 * μ + 1 * g
  ⟨s.θ + -lr * b, some b⟩

/-- The states of a run, with a rate and a gradient for each step -/
noncomputable def run (f : ℝ → ℝ → ℝ → State → State) (μ : ℝ) (lr g : ℕ → ℝ) (θ : ℝ) : ℕ → State
  | 0 => ⟨θ, none⟩
  | n + 1 => f μ (lr n) (g n) (run f μ lr g θ n)

/-- The buffer after step `n` -/
noncomputable def buffer (μ : ℝ) (g : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range (n + 1), μ ^ (n - j) * g j

theorem buffer_succ (μ : ℝ) (g : ℕ → ℝ) (n : ℕ) :
    buffer μ g (n + 1) = buffer μ g n * μ + g (n + 1) := by
  unfold buffer
  rw [Finset.sum_range_succ, Finset.sum_mul]
  congr 1
  · refine Finset.sum_congr rfl fun j hj => ?_
    have : n + 1 - j = (n - j) + 1 := by have := Finset.mem_range.1 hj; omega
    rw [this, pow_succ]; ring
  · simp

/-- Both paths make the same step from every state, the first one included. -/
theorem simd_step_eq_step (μ lr g : ℝ) (s : State) : stepSimd μ lr g s = step μ lr g s := by
  rcases s with ⟨θ, _ | v⟩ <;> simp [stepSimd, step] <;> ring

/-- So they agree over a whole run, whatever the rates. -/
theorem simd_run_eq_run (μ : ℝ) (lr g : ℕ → ℝ) (θ : ℝ) (n : ℕ) :
    run stepSimd μ lr g θ n = run step μ lr g θ n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [run, ih, simd_step_eq_step]

/-- The closed form of PyTorch: each step takes its own rate times the sum of the gradients so far,
an older one weighted by a higher power of the momentum. With gradient 1, momentum 0.9 and the rates
0.1 and 0.01 the weight ends at -0.119. -/
theorem each_step_takes_its_own_rate (μ : ℝ) (lr g : ℕ → ℝ) (θ : ℝ) :
    (∀ n, (run step μ lr g θ (n + 1)).b = some (buffer μ g n)) ∧
    (∀ n, (run step μ lr g θ n).θ = θ - ∑ i ∈ Finset.range n, lr i * buffer μ g i) ∧
    (run step 0.9 (fun i => if i = 0 then 0.1 else 0.01) (fun _ => 1) 0 2).θ = -0.119 := by
  have hb : ∀ n, (run step μ lr g θ (n + 1)).b = some (buffer μ g n) := by
    intro n
    induction n with
    | zero => simp [run, step, buffer]
    | succ n ih => rw [run, step, ih, buffer_succ]
  refine ⟨hb, fun n => ?_, ?_⟩
  · induction n with
    | zero => simp [run]
    | succ n ih =>
      have h : (run step μ lr g θ (n + 1)).θ =
          (run step μ lr g θ n).θ - buffer μ g n * lr n := by
        have := hb n
        simp only [run, step, Option.some.injEq] at this ⊢
        rw [this]
      rw [h, ih, Finset.sum_range_succ]; ring
  · norm_num [run, step]

/-- The old rule: the rate goes into the buffer, which then moves the weight -/
noncomputable def stepBaked (μ lr g : ℝ) (s : State) : State :=
  let b := s.b.getD 0 * μ - lr * g
  ⟨s.θ + b, some b⟩

/-- While the rate does not change both rules give the same weights, -0.29 in the example. After a
change they part: -0.2 with the old rule where the new one gives -0.119. -/
theorem constant_rate_is_unchanged (μ lr : ℝ) (g : ℕ → ℝ) (θ : ℝ) :
    (∀ n, (run step μ (fun _ => lr) g θ n).θ = (run stepBaked μ (fun _ => lr) g θ n).θ) ∧
    (run step 0.9 (fun _ => 0.1) (fun _ => 1) 0 2).θ = -0.29 ∧
    (run stepBaked 0.9 (fun i => if i = 0 then 0.1 else 0.01) (fun _ => 1) 0 2).θ = -0.2 := by
  refine ⟨fun n => ?_, by norm_num [run, step], by norm_num [run, stepBaked]⟩
  have h : ∀ n, (run step μ (fun _ => lr) g θ n).θ = (run stepBaked μ (fun _ => lr) g θ n).θ ∧
      (run stepBaked μ (fun _ => lr) g θ n).b.getD 0 =
        -lr * (run step μ (fun _ => lr) g θ n).b.getD 0 := by
    intro n
    induction n with
    | zero => simp [run]
    | succ n ih =>
      simp only [run]
      generalize run step μ (fun _ => lr) g θ n = s at ih ⊢
      generalize run stepBaked μ (fun _ => lr) g θ n = q at ih ⊢
      obtain ⟨h1, h2⟩ := ih
      rcases s with ⟨a, _ | v⟩ <;>
        simp only [step, stepBaked, Option.getD_none, Option.getD_some] at h1 h2 ⊢ <;>
        rw [h2, ← h1] <;> constructor <;> ring
  exact (h n).1

end ProvableContracts.Training.SgdMomentum
