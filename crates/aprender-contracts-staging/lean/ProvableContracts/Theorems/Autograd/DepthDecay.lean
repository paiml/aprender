import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Stochastic Depth Linear Decay Schedule

Models `StochasticDepth::linear_decay(depth, total_depth, max_drop)` in
`crates/aprender-core/src/regularization/mod.rs`:
`assert!(total_depth >= 1); assert!(depth <= total_depth);`
`assert!((0.0..=1.0).contains(&max_drop));`
`1.0 - (depth as f32 / total_depth as f32) * max_drop`.

All statements are about real numbers (`ℝ`); `f32` rounding and that the Rust code follows the
formula are checked by tests, not proved here.
-/

namespace ProvableContracts.Autograd

/-- Real-number model of `StochasticDepth::linear_decay`: survival probability
`1 - (d / T) * m` at layer `d` out of `T` with maximum drop probability `m`. -/
noncomputable def depthSurvival (d T : ℕ) (m : ℝ) : ℝ :=
  1 - (d : ℝ) / (T : ℝ) * m

/-- Models the `[1 - m, 1]` range bound of `StochasticDepth::linear_decay` in
`crates/aprender-core/src/regularization/mod.rs`. `hT`: `total_depth >= 1` (code panics on `0`);
`hd`: `depth <= total_depth` (code panics if `depth > total_depth`; otherwise values can drop
below `1 - m`); `hm0`: `0 <= max_drop` (code panics on negative `max_drop`; otherwise values can
exceed `1`). `m ≤ 1` is not needed here and enters in `depthSurvival_unit`. -/
theorem depthSurvival_mem (d T : ℕ) (m : ℝ)
    (hT : 1 ≤ T) (hd : d ≤ T) (hm0 : 0 ≤ m) :
    1 - m ≤ depthSurvival d T m ∧ depthSurvival d T m ≤ 1 := by
  have hTpos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr (by omega)
  have hratio_le : (d : ℝ) / (T : ℝ) ≤ 1 := by
    rw [div_le_iff₀ hTpos, one_mul]
    exact Nat.cast_le.mpr hd
  have hratio_nonneg : 0 ≤ (d : ℝ) / (T : ℝ) := div_nonneg (Nat.cast_nonneg d) hTpos.le
  have hprod_le : (d : ℝ) / (T : ℝ) * m ≤ m :=
    calc (d : ℝ) / (T : ℝ) * m ≤ 1 * m := mul_le_mul_of_nonneg_right hratio_le hm0
      _ = m := one_mul m
  have hprod_nonneg : 0 ≤ (d : ℝ) / (T : ℝ) * m := mul_nonneg hratio_nonneg hm0
  unfold depthSurvival
  exact ⟨by linarith, by linarith⟩

example : 1 - (1 / 2 : ℝ) ≤ depthSurvival 2 4 (1 / 2) ∧ depthSurvival 2 4 (1 / 2) ≤ 1 :=
  depthSurvival_mem 2 4 (1 / 2) (by omega) (by omega) (by norm_num)

/-- Models the `[0, 1]` probability bound of `StochasticDepth::linear_decay` in
`crates/aprender-core/src/regularization/mod.rs`. `hT`, `hd`, `hm0`, `hm1` match the three
runtime assertions (`total_depth >= 1`, `depth <= total_depth`, `0.0 <= max_drop <= 1.0`); the
code panics when any of them fails. -/
theorem depthSurvival_unit (d T : ℕ) (m : ℝ)
    (hT : 1 ≤ T) (hd : d ≤ T) (hm0 : 0 ≤ m) (hm1 : m ≤ 1) :
    0 ≤ depthSurvival d T m ∧ depthSurvival d T m ≤ 1 := by
  have ⟨hlo, hhi⟩ := depthSurvival_mem d T m hT hd hm0
  exact ⟨by linarith, hhi⟩

example : 0 ≤ depthSurvival 2 4 (1 / 2) ∧ depthSurvival 2 4 (1 / 2) ≤ 1 :=
  depthSurvival_unit 2 4 (1 / 2) (by omega) (by omega) (by norm_num) (by norm_num)

/-- Models monotonicity in layer depth of `StochasticDepth::linear_decay` in
`crates/aprender-core/src/regularization/mod.rs`: deeper layers have lower survival probability.
`hm`: `0 <= max_drop` (code panics if negative; otherwise survival would increase with depth);
`hdd'`: `d ≤ d'`. Neither `1 ≤ T` nor `d' ≤ T` nor `m ≤ 1` is needed in `ℝ` (in Rust the code
still asserts `total_depth >= 1`, `depth <= total_depth`, and `max_drop ∈ [0, 1]`). -/
theorem depthSurvival_antitone (d d' T : ℕ) (m : ℝ) (hm : 0 ≤ m) (hdd' : d ≤ d') :
    depthSurvival d' T m ≤ depthSurvival d T m := by
  have hdiv : (d : ℝ) / (T : ℝ) ≤ (d' : ℝ) / (T : ℝ) := by
    rw [div_eq_mul_inv, div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hdd') (inv_nonneg.mpr (Nat.cast_nonneg T))
  have hmul : (d : ℝ) / (T : ℝ) * m ≤ (d' : ℝ) / (T : ℝ) * m :=
    mul_le_mul_of_nonneg_right hdiv hm
  unfold depthSurvival
  linarith

example : depthSurvival 3 4 (1 / 2) ≤ depthSurvival 1 4 (1 / 2) :=
  depthSurvival_antitone 1 3 4 (1 / 2) (by norm_num) (by omega)

/-- Models the shallowest layer (`depth = 0`) of `StochasticDepth::linear_decay` in
`crates/aprender-core/src/regularization/mod.rs`: survival probability is `1`. In Rust,
`total_depth = 0` or `max_drop ∉ [0, 1]` still panics at the assertions (and `0.0 / 0.0` would be
`NaN`, not `1.0`). -/
theorem depthSurvival_zero_depth (T : ℕ) (m : ℝ) : depthSurvival 0 T m = 1 := by
  unfold depthSurvival
  simp

/-- Models the deepest layer (`depth = total_depth`) of `StochasticDepth::linear_decay` in
`crates/aprender-core/src/regularization/mod.rs`: survival probability reaches `1 - max_drop`.
`hT`: `total_depth >= 1`; if `T = 0`, the Rust code panics (and without the assert `0/0 = NaN`). -/
theorem depthSurvival_last (T : ℕ) (m : ℝ) (hT : 1 ≤ T) : depthSurvival T T m = 1 - m := by
  unfold depthSurvival
  have hT0 : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rw [div_self hT0, one_mul]

example : depthSurvival 4 4 (1 / 2) = 1 - 1 / 2 :=
  depthSurvival_last 4 (1 / 2) (by omega)

/-!
## Note on `T = 0`

In Lean's `ℝ`, division by zero is defined by `x / 0 = 0`, so `depthSurvival d 0 m` evaluates to
`1` for every `d` and `m`. The Rust `f32` formula does NOT do that: without
`assert!(total_depth >= 1)`, `depth = 0` produces `0.0 / 0.0 = NaN`, and `depth > 0` produces
`depth as f32 / 0.0 = +inf`. Accordingly, no theorem is claimed for `T = 0`.
-/

/-- Necessity of `assert!(depth <= total_depth)` in `StochasticDepth::linear_decay`
(`crates/aprender-core/src/regularization/mod.rs`): concrete witness `d = 3 > T = 1 ≥ 1` with
`m = 1 / 2 ∈ [0, 1]` giving a negative survival probability (`-1 / 2 < 0`). -/
theorem depthSurvival_needs_depth_le : depthSurvival 3 1 (1 / 2) < 0 := by
  unfold depthSurvival
  norm_num

/-- Necessity of `max_drop <= 1.0` in `assert!((0.0..=1.0).contains(&max_drop))` in
`StochasticDepth::linear_decay` (`crates/aprender-core/src/regularization/mod.rs`): at `d = T`
(so `d ≤ T`) with `hT : 1 ≤ T` and `hm : 1 < m`, survival probability is strictly negative. -/
theorem depthSurvival_needs_max_drop_le_one (T : ℕ) (m : ℝ) (hT : 1 ≤ T) (hm : 1 < m) :
    depthSurvival T T m < 0 := by
  rw [depthSurvival_last T m hT]
  linarith

example : depthSurvival 4 4 (3 / 2) < 0 :=
  depthSurvival_needs_max_drop_le_one 4 (3 / 2) (by omega) (by norm_num)

/-- Necessity of `0.0 <= max_drop` in `assert!((0.0..=1.0).contains(&max_drop))` in
`StochasticDepth::linear_decay` (`crates/aprender-core/src/regularization/mod.rs`): at `d = T`
(so `d ≤ T`) with `hT : 1 ≤ T` and `hm : m < 0`, survival probability strictly exceeds `1`. -/
theorem depthSurvival_needs_max_drop_nonneg (T : ℕ) (m : ℝ) (hT : 1 ≤ T) (hm : m < 0) :
    1 < depthSurvival T T m := by
  rw [depthSurvival_last T m hT]
  linarith

example : 1 < depthSurvival 4 4 (-1 / 2) :=
  depthSurvival_needs_max_drop_nonneg 4 (-1 / 2) (by omega) (by norm_num)

end ProvableContracts.Autograd
