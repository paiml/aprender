import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Percentile Calibration Index Bounds

Models the index calculation in `Calibrator::compute_percentile_bounds` and the input bounds
checked by `Calibrator::percentile`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`):
`idx = ((p / 100.0) * n as f32).min((n - 1) as f32) as usize`.

All statements below are about mathematical real numbers `ℝ` and natural numbers `ℕ`, not
IEEE 754 `f32` arithmetic.
-/

namespace ProvableContracts.Autograd

private lemma cast_nat_sub_one {n : ℕ} (hn : 1 ≤ n) : ((n - 1 : ℕ) : ℝ) = (n : ℝ) - 1 := by
  have h1 : n - 1 + 1 = n := by omega
  have h2 : ((n - 1 + 1 : ℕ) : ℝ) = (n : ℝ) := congrArg (Nat.cast : ℕ → ℝ) h1
  rw [Nat.cast_add, Nat.cast_one] at h2
  linarith

/-- Clamped percentile sample index `⌊min (l / 100 * n) (n - 1)⌋₊` in `ℝ`/`ℕ` (not `f32`),
modeling `((p / 100.0) * n as f32).min((n - 1) as f32) as usize` in
`Calibrator::compute_percentile_bounds`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`). -/
noncomputable def pctIndex (l : ℝ) (n : ℕ) : ℕ :=
  ⌊min (l / 100 * n) (n - 1 : ℝ)⌋₊

/-- Both clamped percentile indices stay `< n` and preserve `l ≤ u` (in `ℝ`/`ℕ`, not `f32`),
modeling `Calibrator::percentile` and `Calibrator::compute_percentile_bounds`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`).
- `hn : 1 ≤ n`: at least one sample; when `n = 0`, `compute_percentile_bounds` returns early
  with the running min/max fallback instead of indexing `sorted`.
- `hlu : l ≤ u`: ordered percentiles; `Calibrator::percentile` asserts
  `0 <= lower <= upper <= 100` and panics if violated.
- `0 ≤ l` and `u ≤ 100` are omitted because the proof does not need them (`Nat.floor` is
  monotone everywhere, clamping negatives to `0`, and `min _ (n - 1)` caps values above
  `n - 1`). -/
theorem pctIndex_bounds (n : ℕ) (l u : ℝ) (hn : 1 ≤ n) (hlu : l ≤ u) :
    pctIndex l n < n ∧ pctIndex u n < n ∧ pctIndex l n ≤ pctIndex u n := by
  have hlt : ∀ p : ℝ, pctIndex p n < n := fun p => by
    unfold pctIndex
    have hle : min (p / 100 * n) (n - 1 : ℝ) ≤ ((n - 1 : ℕ) : ℝ) := by
      rw [cast_nat_sub_one hn]
      exact min_le_right _ _
    have hfl : ⌊min (p / 100 * n) (n - 1 : ℝ)⌋₊ ≤ n - 1 := by
      calc ⌊min (p / 100 * n) (n - 1 : ℝ)⌋₊
          ≤ ⌊((n - 1 : ℕ) : ℝ)⌋₊ := Nat.floor_mono hle
        _ = n - 1 := Nat.floor_natCast (n - 1)
    omega
  refine ⟨hlt l, hlt u, ?_⟩
  unfold pctIndex
  apply Nat.floor_mono
  have hmul : l / 100 * (n : ℝ) ≤ u / 100 * (n : ℝ) :=
    mul_le_mul_of_nonneg_right (by linarith : l / 100 ≤ u / 100) (Nat.cast_nonneg n)
  exact le_min (le_trans (min_le_left _ _) hmul) (min_le_right _ _)

example : pctIndex 1 10 < 10 ∧ pctIndex 99 10 < 10 ∧ pctIndex 1 10 ≤ pctIndex 99 10 :=
  pctIndex_bounds 10 1 99 (by norm_num) (by norm_num)

/-- At the endpoints `0%` and `100%`, `pctIndex` hits the first (`0`) and last (`n - 1`)
element (in `ℝ`/`ℕ`, not `f32`), modeling `Calibrator::compute_percentile_bounds`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`).
- `hn : 1 ≤ n`: at least one sample; when `n = 0`, `compute_percentile_bounds` returns early
  with the running min/max fallback and never indexes `sorted`. -/
theorem pctIndex_ends (n : ℕ) (hn : 1 ≤ n) :
    pctIndex 0 n = 0 ∧ pctIndex 100 n = n - 1 := by
  have hn1 : (1 : ℝ) ≤ (n : ℝ) := by
    have h := (Nat.cast_le (α := ℝ)).mpr hn
    rw [Nat.cast_one] at h
    exact h
  constructor
  · unfold pctIndex
    have hle : (0 : ℝ) ≤ (n : ℝ) - 1 := by linarith
    rw [zero_div, zero_mul, min_eq_left hle, Nat.floor_zero]
  · unfold pctIndex
    have hle : (n : ℝ) - 1 ≤ (n : ℝ) := by linarith
    rw [div_self (by norm_num : (100 : ℝ) ≠ 0), one_mul, min_eq_right hle,
      ← cast_nat_sub_one hn, Nat.floor_natCast]

example : pctIndex 0 10 = 0 ∧ pctIndex 100 10 = 9 :=
  pctIndex_ends 10 (by norm_num)

/-- Without the `.min((n - 1) as f32)` cap on `lower_idx` in the old
`Calibrator::compute_percentile_bounds`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`), `lower = 100` evaluates to `n`
(in `ℝ`/`ℕ`, not `f32`), which is not below `n` and panics when indexing `sorted[lower_idx]`.
No hypothesis on `n` is needed. -/
theorem pctIndex_oldLower_past_end (n : ℕ) :
    ⌊(100 : ℝ) / 100 * n⌋₊ = n ∧ ¬ ⌊(100 : ℝ) / 100 * n⌋₊ < n := by
  have h : ⌊(100 : ℝ) / 100 * n⌋₊ = n := by
    rw [div_self (by norm_num : (100 : ℝ) ≠ 0), one_mul, Nat.floor_natCast]
  exact ⟨h, by omega⟩

end ProvableContracts.Autograd
