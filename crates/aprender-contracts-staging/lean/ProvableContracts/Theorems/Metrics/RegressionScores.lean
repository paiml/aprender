import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# `r_squared`, `mse`, `mae` and `rmse`

Models the four functions of `crates/aprender-core/src/metrics/mod.rs` on `n` targets `y` and predictions
`p`, with the early return of `r_squared` for targets that do not vary.

`r_squared` adds up in `f64`. Until December 2026 it did so in `f32`, where the sums of finite inputs could
be infinite and the result not a number. `r_squared_sums_bounded` is why that cannot happen now: with
values up to `M = 2^128` both sums are at most `n * 2^258`, and `f64` ends near `2^1024`.

All over the reals: the rounding of floats is not covered.
-/

namespace ProvableContracts.Metrics.RegressionScores

open Finset

variable {n : ℕ}

noncomputable def meanOf (y : Fin n → ℝ) : ℝ := (∑ i, y i) / n

/-- `ss_res` -/
def ssRes (p y : Fin n → ℝ) : ℝ := ∑ i, (y i - p i) ^ 2

/-- `ss_tot` -/
noncomputable def ssTot (y : Fin n → ℝ) : ℝ := ∑ i, (y i - meanOf y) ^ 2

/-- `r_squared` -/
noncomputable def rSquaredOf (p y : Fin n → ℝ) : ℝ := if ssTot y = 0 then 0 else 1 - ssRes p y / ssTot y

/-- `mse` -/
noncomputable def mseOf (p y : Fin n → ℝ) : ℝ := (∑ i, (y i - p i) ^ 2) / n

/-- `mae` -/
noncomputable def maeOf (p y : Fin n → ℝ) : ℝ := (∑ i, |y i - p i|) / n

/-- `rmse` -/
noncomputable def rmseOf (p y : Fin n → ℝ) : ℝ := √(mseOf p y)

theorem ssRes_nonneg (p y : Fin n → ℝ) : 0 ≤ ssRes p y := sum_nonneg fun _ _ => sq_nonneg _

theorem ssTot_nonneg (y : Fin n → ℝ) : 0 ≤ ssTot y := sum_nonneg fun _ _ => sq_nonneg _

/-- The targets vary exactly if `ss_tot` is not zero. -/
theorem ssTot_eq_zero_iff (y : Fin n → ℝ) : ssTot y = 0 ↔ ∀ i, y i = meanOf y := by
  unfold ssTot
  rw [sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _]
  simp [sub_eq_zero]

-- Status: proved
/-- **R² is at most 1**, for all targets and predictions. -/
theorem r_squared_at_most_one (p y : Fin n → ℝ) : rSquaredOf p y ≤ 1 := by
  unfold rSquaredOf
  split_ifs
  · exact zero_le_one
  · exact sub_le_self 1 (div_nonneg (ssRes_nonneg p y) (ssTot_nonneg y))

-- Status: proved
/-- **The sums of `r_squared` stay small**: for values up to `M` in size, both are at most `4 n M²`, and
the mean is at most `M` in size. -/
theorem r_squared_sums_bounded (p y : Fin n → ℝ) {M : ℝ} (hy : ∀ i, |y i| ≤ M) (hp : ∀ i, |p i| ≤ M) :
    |meanOf y| ≤ max M 0 ∧ ssRes p y ≤ n * (4 * M ^ 2) ∧ ssTot y ≤ n * (4 * M ^ 2) := by
  have hsq : ∀ a b : ℝ, |a| ≤ M → |b| ≤ M → (a - b) ^ 2 ≤ 4 * M ^ 2 := fun a b ha hb => by
    have h := (abs_sub a b).trans (add_le_add ha hb)
    have h' := pow_le_pow_left₀ (abs_nonneg (a - b)) h 2
    rw [sq_abs] at h'
    linarith [h', (by ring : (M + M) ^ 2 = 4 * M ^ 2)]
  have hmean : |meanOf y| ≤ max M 0 := by
    unfold meanOf
    rw [abs_div, Nat.abs_cast]
    refine div_le_of_le_mul₀ (Nat.cast_nonneg _) (le_max_right _ _) ?_
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun i _ => (hy i).trans (le_max_left M 0)).trans ?_)
    simp [mul_comm]
  have hsum : ∀ f : Fin n → ℝ, (∀ i, f i ≤ 4 * M ^ 2) → ∑ i, f i ≤ n * (4 * M ^ 2) := fun f hf => by
    refine (sum_le_sum fun i _ => hf i).trans ?_
    simp
  refine ⟨hmean, hsum _ fun i => hsq _ _ (hy i) (hp i), hsum _ fun i => hsq _ _ (hy i) ?_⟩
  exact hmean.trans (max_le le_rfl ((abs_nonneg _).trans (hy i)))

-- Status: proved
/-- **The mean squared error is not negative.** -/
theorem mse_not_negative (p y : Fin n → ℝ) : 0 ≤ mseOf p y :=
  div_nonneg (ssRes_nonneg p y) (Nat.cast_nonneg _)

-- Status: proved
/-- **The mean absolute error is not negative.** -/
theorem mae_not_negative (p y : Fin n → ℝ) : 0 ≤ maeOf p y :=
  div_nonneg (sum_nonneg fun _ _ => abs_nonneg _) (Nat.cast_nonneg _)

-- Status: proved
/-- **The root mean squared error is not negative.** -/
theorem rmse_not_negative (p y : Fin n → ℝ) : 0 ≤ rmseOf p y := Real.sqrt_nonneg _

-- Status: proved
/-- **The mean squared error is symmetric** in targets and predictions. -/
theorem mse_swap (p y : Fin n → ℝ) : mseOf p y = mseOf y p := by
  unfold mseOf
  rw [sum_congr rfl fun i _ => by rw [← neg_sub, neg_sq]]

-- Status: proved
/-- **The mean absolute error is at most the root mean squared error.** -/
theorem mae_at_most_rmse (p y : Fin n → ℝ) : maeOf p y ≤ rmseOf p y := by
  refine Real.le_sqrt_of_sq_le ?_
  have h := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin n))) (f := fun i => |y i - p i|)
  simp only [sq_abs, card_univ, Fintype.card_fin] at h
  unfold maeOf mseOf
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    rw [div_pow, div_le_div_iff₀ (by positivity) hn']
    calc _ ≤ (n * ∑ i, (y i - p i) ^ 2) * n := mul_le_mul_of_nonneg_right h hn'.le
      _ = _ := by ring

-- Status: proved
/-- **A perfect prediction** has R² = 1 if the targets vary, and errors of 0 in any case. -/
theorem perfect_prediction_scores (y : Fin n → ℝ) :
    ((∃ i j, y i ≠ y j) → rSquaredOf y y = 1) ∧ mseOf y y = 0 ∧ maeOf y y = 0 ∧ rmseOf y y = 0 := by
  have hm : mseOf y y = 0 := by simp [mseOf]
  refine ⟨?_, hm, by simp [maeOf], by rw [rmseOf, hm, Real.sqrt_zero]⟩
  rintro ⟨i, j, hij⟩
  have h : ssTot y ≠ 0 := fun h => by
    rw [ssTot_eq_zero_iff] at h
    exact hij ((h i).trans (h j).symm)
  simp [rSquaredOf, h, ssRes]

end ProvableContracts.Metrics.RegressionScores
