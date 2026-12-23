import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Exponential Moving-Average Calibration Step

Models the moving-average update `old * (1 - m) + batch * m` in `Calibrator::moving_average`
and `Calibrator::observe_moving_average`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`, asserting `0 <= momentum <= 1`),
and the equivalent `(1 - c) * avg + c * batch` update (`c = 0.01`) in `QuantObserver::observe`
(`ObserverMethod::MovingAverage`, `crates/aprender-core/src/nn/quantization.rs`).

All statements below are about mathematical real numbers `ℝ`, not IEEE 754 `f32` arithmetic.
-/

namespace ProvableContracts.Autograd

/-- One moving-average blend step `old * (1 - m) + batch * m` over `ℝ` (not `f32`), modeling
`Calibrator::observe_moving_average`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`) and `QuantObserver::observe`
(`crates/aprender-core/src/nn/quantization.rs`). -/
noncomputable def blendStep (m old batch : ℝ) : ℝ :=
  old * (1 - m) + batch * m

/-- For `m ∈ [0, 1]`, the moving-average step stays in `[min old batch, max old batch]` (in
`ℝ`, not `f32`), modeling `Calibrator::observe_moving_average`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`) and `QuantObserver::observe`
(`crates/aprender-core/src/nn/quantization.rs`).
- `hm0 : 0 ≤ m`, `hm1 : m ≤ 1`: valid momentum; `Calibrator::moving_average` asserts
  `0 <= momentum <= 1` and panics outside, while `QuantObserver::new` fixes `c = 0.01`.
  Outside `[0, 1]`, the update extrapolates past `[min old batch, max old batch]`. -/
theorem blendStep_between (m old batch : ℝ) (hm0 : 0 ≤ m) (hm1 : m ≤ 1) :
    min old batch ≤ blendStep m old batch ∧ blendStep m old batch ≤ max old batch := by
  unfold blendStep
  have h1m : 0 ≤ 1 - m := by linarith
  have hlo : min old batch * (1 - m) + min old batch * m ≤ old * (1 - m) + batch * m :=
    add_le_add (mul_le_mul_of_nonneg_right (min_le_left old batch) h1m)
      (mul_le_mul_of_nonneg_right (min_le_right old batch) hm0)
  have hhi : old * (1 - m) + batch * m ≤ max old batch * (1 - m) + max old batch * m :=
    add_le_add (mul_le_mul_of_nonneg_right (le_max_left old batch) h1m)
      (mul_le_mul_of_nonneg_right (le_max_right old batch) hm0)
  have hmin : min old batch * (1 - m) + min old batch * m = min old batch := by ring
  have hmax : max old batch * (1 - m) + max old batch * m = max old batch := by ring
  rw [hmin] at hlo
  rw [hmax] at hhi
  exact ⟨hlo, hhi⟩

example : min (1 : ℝ) 5 ≤ blendStep (1 / 100) 1 5 ∧ blendStep (1 / 100) 1 5 ≤ max 1 5 :=
  blendStep_between (1 / 100) 1 5 (by norm_num) (by norm_num)

/-- Updating `running_min` and `running_max` with the same `m ∈ [0, 1]` preserves `min ≤ max`
(in `ℝ`, not `f32`), modeling `Calibrator::observe_moving_average`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`) and `QuantObserver::observe`
(`crates/aprender-core/src/nn/quantization.rs`).
- `hm0 : 0 ≤ m`, `hm1 : m ≤ 1`: valid momentum (`Calibrator::moving_average` panics outside
  `[0, 1]`; without the assert, `m < 0` or `m > 1` can invert `running_min ≤ running_max`).
- `hlh : lo ≤ hi`, `hblh : blo ≤ bhi`: ordered running and batch bounds (maintained because
  `observe` returns early on empty data). -/
theorem blendStep_ordered (m lo hi blo bhi : ℝ) (hm0 : 0 ≤ m) (hm1 : m ≤ 1)
    (hlh : lo ≤ hi) (hblh : blo ≤ bhi) :
    blendStep m lo blo ≤ blendStep m hi bhi := by
  unfold blendStep
  have h1m : 0 ≤ 1 - m := by linarith
  exact add_le_add (mul_le_mul_of_nonneg_right hlh h1m) (mul_le_mul_of_nonneg_right hblh hm0)

example : blendStep (1 / 100) (-2) (-1) ≤ blendStep (1 / 100) 3 4 :=
  blendStep_ordered (1 / 100) (-2) 3 (-1) 4
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- At `m = 0` the step keeps `old`; at `m = 1` it takes `batch` (in `ℝ`, not `f32`),
modeling `Calibrator::observe_moving_average`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`) and `QuantObserver::observe`
(`crates/aprender-core/src/nn/quantization.rs`). No hypotheses are required. -/
theorem blendStep_ends (old batch : ℝ) :
    blendStep 0 old batch = old ∧ blendStep 1 old batch = batch := by
  unfold blendStep
  exact ⟨by ring, by ring⟩

/-- Outside `[0, 1]`, `blendStep` extrapolates past `[old, batch]` whenever `old < batch` (in
`ℝ`, not `f32`), justifying the `0 <= momentum <= 1` assertion in `Calibrator::moving_average`
(`crates/aprender-train/src/quant/calibration/calibrator.rs`, which panics otherwise).
- `hlt : old < batch`: strictly ordered inputs; when `old = batch`, `blendStep m old old = old`
  for all `m`, and when `batch < old`, the overshoot directions reverse. -/
theorem blendStep_outside (m old batch : ℝ) (hlt : old < batch) :
    (m < 0 → blendStep m old batch < old) ∧ (1 < m → batch < blendStep m old batch) := by
  constructor
  · intro hm
    have hpos : 0 < (-m) * (batch - old) := mul_pos (by linarith) (by linarith)
    have hrew : old - blendStep m old batch = (-m) * (batch - old) := by unfold blendStep; ring
    linarith
  · intro hm
    have hpos : 0 < (m - 1) * (batch - old) := mul_pos (by linarith) (by linarith)
    have hrew : blendStep m old batch - batch = (m - 1) * (batch - old) := by
      unfold blendStep; ring
    linarith

example : ((-1 : ℝ) < 0 → blendStep (-1) 1 5 < 1) ∧ (1 < (-1 : ℝ) → 5 < blendStep (-1) 1 5) :=
  blendStep_outside (-1) 1 5 (by norm_num)

end ProvableContracts.Autograd
