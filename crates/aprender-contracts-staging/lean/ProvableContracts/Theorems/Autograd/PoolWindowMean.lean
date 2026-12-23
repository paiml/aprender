import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Lattice
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Pooling Needs a Window With at Least One Value

Models one output value of `AvgPool2d`, `GlobalAvgPool2d`, `MaxPool1d` and `MaxPool2d`
(`crates/aprender-core/src/nn/conv/`). `check_window` there refuses a kernel of 0, and
`GlobalAvgPool2d` refuses an empty height or width: a window then has `n ≥ 1` values
(`n` is the kernel height times its width).

All statements are about real numbers. In `f32` the mean over nothing is `0 / 0 = NaN` and the
maximum over nothing stays `-inf`; `ℝ` has neither, so the empty case is shown here by the
property that fails. That the Rust code follows these formulas is tested, not proved.
-/

namespace ProvableContracts.Autograd

/-- One output value of `AvgPool2d` and `GlobalAvgPool2d`: the sum of the window over its size. -/
noncomputable def poolMean {n : ℕ} (x : Fin n → ℝ) : ℝ := (∑ i, x i) / n

/-- The mean of a window lies between any bounds of its values.
- `hn : 0 < n`: `check_window` refuses kernel 0; without it `poolMean_empty_wrong`. -/
theorem poolMean_mem_Icc {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (lo hi : ℝ)
    (hx : ∀ i, x i ∈ Set.Icc lo hi) : poolMean x ∈ Set.Icc lo hi := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hlo : (n : ℝ) * lo ≤ ∑ i, x i := by
    simpa using Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => (hx i).1
  have hhi : ∑ i, x i ≤ (n : ℝ) * hi := by
    simpa using Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => (hx i).2
  exact ⟨(le_div_iff₀ hn').mpr (by linarith [mul_comm (n : ℝ) lo]),
    (div_le_iff₀ hn').mpr (by linarith [mul_comm (n : ℝ) hi])⟩
example : poolMean (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 3) ∈ Set.Icc (1 : ℝ) 3 :=
  poolMean_mem_Icc (by norm_num) _ 1 3 fun i => by fin_cases i <;> simp

/-- The bounds of `poolMean_mem_Icc` fail for an empty window: every value of nothing lies in
`[1, 2]`, the mean does not. This is why kernel 0 and an empty height or width are refused. -/
theorem poolMean_empty_wrong :
    ∃ x : Fin 0 → ℝ, (∀ i, x i ∈ Set.Icc (1 : ℝ) 2) ∧ poolMean x ∉ Set.Icc (1 : ℝ) 2 :=
  ⟨Fin.elim0, fun i => i.elim0, by simp [poolMean]⟩

/-- `MaxPool1d` and `MaxPool2d` return a value of the window: one entry is at least as large as
all others exactly when the window is not empty. -/
theorem poolMax_attained_iff {n : ℕ} :
    0 < n ↔ ∀ x : Fin n → ℝ, ∃ i, ∀ j, x j ≤ x i := by
  constructor
  · intro hn x
    haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
    exact Finite.exists_max x
  · intro h
    obtain ⟨i, _⟩ := h fun _ => 0
    exact i.pos
example : ∃ i : Fin 2, ∀ j, (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 3) j ≤
    (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 3) i :=
  poolMax_attained_iff.mp (by norm_num) _

end ProvableContracts.Autograd
