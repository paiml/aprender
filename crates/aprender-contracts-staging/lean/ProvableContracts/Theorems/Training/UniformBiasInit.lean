import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The first bias of a `Linear` layer

Models the bias of `Linear::with_seed` (`crates/aprender-core/src/nn/linear.rs`), made by `uniform`
(`nn/init.rs`) from `rng.random_range(-bound..bound)` with `bound = 1 / sqrt(in_features)`. For `f32` the
`rand` crate takes 23 random bits `d`, a number below `2^23`, and returns `d / 2^23 * (high - low) + low`.
So a bias of `out_features` entries is a function of that many draws.

Over the reals: the rounding of `f32` is not covered.
-/

namespace ProvableContracts.Training.UniformBiasInit

/-- The number of values one draw can have. -/
def grid : ℕ := 2 ^ 23

/-- `UniformFloat::sample_single` -/
noncomputable def sampleRange (low high : ℝ) (d : Fin grid) : ℝ :=
  (d.val : ℝ) / grid * (high - low) + low

/-- `1 / (in_features as f32).sqrt()` -/
noncomputable def bound (inFeatures : ℕ) : ℝ := 1 / √inFeatures

/-- The bias: one draw per output. -/
noncomputable def biasOf {out : ℕ} (inFeatures : ℕ) (d : Fin out → Fin grid) (i : Fin out) : ℝ :=
  sampleRange (-bound inFeatures) (bound inFeatures) (d i)

theorem bound_pos {f : ℕ} (hf : 0 < f) : 0 < bound f := by
  have : (0 : ℝ) < f := by exact_mod_cast hf
  unfold bound
  positivity

theorem grid_pos : (0 : ℝ) < grid := by norm_num [grid]

theorem biasOf_eq {out : ℕ} (f : ℕ) (d : Fin out → Fin grid) (i : Fin out) :
    biasOf f d i = bound f * (2 * ((d i).val : ℝ) / grid - 1) := by
  unfold biasOf sampleRange
  ring

-- Status: proved
/-- **Every entry lies within `1 / sqrt(in_features)`** in size, whatever is drawn. -/
theorem bias_within_bound {f out : ℕ} (hf : 0 < f) (d : Fin out → Fin grid) (i : Fin out) :
    -bound f ≤ biasOf f d i ∧ biasOf f d i ≤ bound f := by
  have hb := bound_pos hf
  have h0 : (0 : ℝ) ≤ 2 * ((d i).val : ℝ) / grid := by positivity
  have h2 : 2 * ((d i).val : ℝ) / grid ≤ 2 := by
    rw [div_le_iff₀ grid_pos]
    have : ((d i).val : ℝ) ≤ grid := by exact_mod_cast (d i).isLt.le
    linarith
  rw [biasOf_eq]
  constructor <;> nlinarith

/-- An entry is 0 exactly for the middle draw. -/
theorem bias_zero_iff {f out : ℕ} (hf : 0 < f) (d : Fin out → Fin grid) (i : Fin out) :
    biasOf f d i = 0 ↔ (d i).val = 2 ^ 22 := by
  rw [biasOf_eq, mul_eq_zero, or_iff_right (bound_pos hf).ne', sub_eq_zero, div_eq_one_iff_eq grid_pos.ne']
  have : (grid : ℝ) = 2 * ((2 ^ 22 : ℕ) : ℝ) := by norm_num [grid]
  rw [this, mul_right_inj' two_ne_zero]
  exact Nat.cast_inj

-- Status: proved
/-- **The bias is drawn, not set to zero.** An entry is 0 exactly if its draw is the middle one of
`2^23`, so of the `(2^23)^out` possible draws exactly one gives a bias of zeros. -/
theorem zero_bias_is_one_draw {f : ℕ} (hf : 0 < f) (out : ℕ) :
    (∀ (d : Fin out → Fin grid) (i : Fin out), biasOf f d i = 0 ↔ (d i).val = 2 ^ 22) ∧
      (∃! d : Fin out → Fin grid, ∀ i, biasOf f d i = 0) ∧
      Fintype.card (Fin out → Fin grid) = (2 ^ 23) ^ out := by
  refine ⟨bias_zero_iff hf, ⟨fun _ => ⟨2 ^ 22, by norm_num [grid]⟩, fun i => ?_, fun d hd => ?_⟩, ?_⟩
  · exact (bias_zero_iff hf _ i).2 rfl
  · funext i
    exact Fin.ext ((bias_zero_iff hf d i).1 (hd i))
  · rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, grid]

end ProvableContracts.Training.UniformBiasInit
