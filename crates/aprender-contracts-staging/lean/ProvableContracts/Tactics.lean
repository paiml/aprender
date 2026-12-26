import ProvableContracts.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# ProvableContracts — Shared Proof Prelude

Reusable, kernel-checked lemmas for recurring contract obligations
(clamping, ratios, finite-vector sums, ceiling division, and convex
combinations). Zero `sorry`, standard kernel axioms only.
-/

open Finset

namespace ProvableContracts.Tactics

/-- Clamping `x` into `[lo, hi]` with `lo ≤ hi` never exceeds `hi`. -/
theorem clamp_le {x lo hi : ℝ} : min hi (max lo x) ≤ hi :=
  min_le_left hi (max lo x)

/-- Clamping `x` into `[lo, hi]` with `lo ≤ hi` is at least `lo`. -/
theorem clamp_ge {x lo hi : ℝ} (h : lo ≤ hi) : lo ≤ min hi (max lo x) :=
  le_min h (le_max_left lo x)

/-- Clamping `x` into `[lo, hi]` with `lo ≤ hi` stays inside `[lo, hi]`. -/
theorem clamp_mem {x lo hi : ℝ} (h : lo ≤ hi) :
    lo ≤ min hi (max lo x) ∧ min hi (max lo x) ≤ hi :=
  ⟨clamp_ge h, clamp_le⟩

/-- Ratio of a non-negative numerator and positive denominator is non-negative. -/
theorem div_nonneg_of_nonneg_pos {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b :=
  div_nonneg ha (le_of_lt hb)

/-- If `a ≤ b` and `0 < b`, then `a / b ≤ 1`. -/
theorem ratio_le_one {a b : ℝ} (hab : a ≤ b) (hb : 0 < b) : a / b ≤ 1 :=
  (div_le_one hb).2 hab

/-- Multiplying a non-negative value by a factor in `[0, 1]` does not increase it. -/
theorem mul_le_self_of_nonneg_le_one {x r : ℝ} (hx : 0 ≤ x) (hr : r ≤ 1) : x * r ≤ x :=
  mul_le_of_le_one_right hx hr

/-- Convex combination of values bounded by `[lo, hi]` stays in `[lo, hi]`. -/
theorem weighted_avg_bounds {a b w lo hi : ℝ}
    (hw0 : 0 ≤ w) (hw1 : w ≤ 1)
    (ha : lo ≤ a ∧ a ≤ hi) (hb : lo ≤ b ∧ b ≤ hi) :
    lo ≤ w * a + (1 - w) * b ∧ w * a + (1 - w) * b ≤ hi := by
  have h1 : 0 ≤ 1 - w := by linarith
  constructor <;> nlinarith [ha.1, ha.2, hb.1, hb.2]

/-- Sum of a pointwise non-negative `RVec` is non-negative. -/
theorem rvec_sum_nonneg {n : ℕ} (v : RVec n) (hv : ∀ i, 0 ≤ v i) : 0 ≤ RVec.sum v := by
  unfold RVec.sum
  exact Finset.sum_nonneg (fun i _ => hv i)

/-- Pointwise inequality lifts to `RVec.sum`. -/
theorem rvec_sum_le_sum {n : ℕ} (u v : RVec n) (h : ∀ i, u i ≤ v i) :
    RVec.sum u ≤ RVec.sum v := by
  unfold RVec.sum
  exact Finset.sum_le_sum (fun i _ => h i)

/-- Sum of a constant `RVec` equals `n * c`. -/
theorem rvec_sum_const {n : ℕ} (c : ℝ) : RVec.sum (fun _ : Fin n => c) = (n : ℝ) * c := by
  unfold RVec.sum
  simp [Finset.sum_const, nsmul_eq_mul]

/-- Ceiling division `((a + b - 1) / b) * b ≥ a` for positive `b`. -/
theorem nat_ceil_div_mul_ge {a b : ℕ} (hb : 0 < b) : a ≤ ((a + b - 1) / b) * b := by
  have hdiv := Nat.div_add_mod (a + b - 1) b
  have hmod := Nat.mod_lt (a + b - 1) hb
  have hmul : b * ((a + b - 1) / b) = ((a + b - 1) / b) * b := Nat.mul_comm b _
  omega

/-- Ceiling division is monotone in the numerator. -/
theorem nat_ceil_div_mono {a₁ a₂ b : ℕ} (h : a₁ ≤ a₂) :
    (a₁ + b - 1) / b ≤ (a₂ + b - 1) / b :=
  Nat.div_le_div_right (by omega)

/-- Natural subtraction followed by addition recovers `a` when `b ≤ a`. -/
theorem nat_sub_add_cancel_of_ge {a b : ℕ} (h : b ≤ a) : a - b + b = a :=
  Nat.sub_add_cancel h

end ProvableContracts.Tactics
