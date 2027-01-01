import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Regression Metrics — Analytic Correctness (`contracts/metrics-regression-v1.yaml`)

Real-valued, complete, zero-placeholder proofs over an arbitrary finite index set `s : Finset ι`
for all 7 proof obligations (`MR-BND-001`..`MR-BND-007`) and 4 equations (`r_squared`,
`mse`, `mae`, `rmse`) of `contracts/metrics-regression-v1.yaml`:

* `MR-BND-001` (`mr_r_squared_le_one`): `R² ≤ 1` when `SS_tot > 0`
* `MR-BND-002` (`mr_mse_nonneg`): `MSE ≥ 0`
* `MR-INV-003` (`mr_mae_le_rmse`): `MAE ≤ RMSE` via Cauchy–Schwarz (`sq_sum_le_card_mul_sum_sq`)
* `MR-EQ-004` (`mr_perfect_prediction_identity`): `ŷ = y ∧ SS_tot > 0 → R² = 1 ∧ MSE = 0 ∧ MAE = 0 ∧ RMSE = 0`
* `MR-INV-005` (`mr_mse_symm`): `MSE`, `MAE`, and `RMSE` are symmetric in `(y, ŷ)`
* `MR-BND-006` (`mr_mae_nonneg`): `MAE ≥ 0`
* `MR-BND-007` (`mr_rmse_nonneg`): `RMSE ≥ 0`
-/

namespace ProvableContracts.Metrics.Regression

open Finset

/-- Sample mean `ȳ = (1 / |s|) ∑_{i ∈ s} yᵢ` (evaluates to `0` if `s = ∅`). -/
noncomputable def mean {ι : Type*} (s : Finset ι) (y : ι → ℝ) : ℝ :=
  (∑ i ∈ s, y i) / (s.card : ℝ)

/-- Residual sum of squares `SS_res = ∑_{i ∈ s} (yᵢ - ŷᵢ)²`. -/
noncomputable def ssRes {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) : ℝ :=
  ∑ i ∈ s, (y i - yh i) ^ 2

/-- Total sum of squares `SS_tot = ∑_{i ∈ s} (yᵢ - ȳ)²`. -/
noncomputable def ssTot {ι : Type*} (s : Finset ι) (y : ι → ℝ) : ℝ :=
  ∑ i ∈ s, (y i - mean s y) ^ 2

/-- Mean squared error `MSE = SS_res / |s|`. -/
noncomputable def mse {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) : ℝ :=
  ssRes s y yh / (s.card : ℝ)

/-- Mean absolute error `MAE = (∑_{i ∈ s} |yᵢ - ŷᵢ|) / |s|`. -/
noncomputable def mae {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) : ℝ :=
  (∑ i ∈ s, |y i - yh i|) / (s.card : ℝ)

/-- Root mean squared error `RMSE = √MSE`. -/
noncomputable def rmse {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) : ℝ :=
  Real.sqrt (mse s y yh)

/-- Coefficient of determination `R² = 1 - SS_res / SS_tot`. -/
noncomputable def rSquared {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) : ℝ :=
  1 - ssRes s y yh / ssTot s y

/-! ## MR-BND-001 — R² upper bound (`R² ≤ 1`) -/

/-- For any target `y` with positive total sum of squares `SS_tot > 0`, `R² ≤ 1`. -/
theorem mr_r_squared_le_one {ι : Type*} (s : Finset ι) (y yh : ι → ℝ)
    (h_tot : 0 < ssTot s y) :
    rSquared s y yh ≤ 1 := by
  unfold rSquared ssRes
  have hres : 0 ≤ ∑ i ∈ s, (y i - yh i) ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg _
  have hquot : 0 ≤ (∑ i ∈ s, (y i - yh i) ^ 2) / ssTot s y :=
    div_nonneg hres (le_of_lt h_tot)
  exact sub_le_self 1 hquot

/-- Predicting the sample mean everywhere yields `R² = 0` when `SS_tot > 0`. -/
theorem mr_r_squared_zero_at_mean {ι : Type*} (s : Finset ι) (y yh : ι → ℝ)
    (h_mean : ∀ i ∈ s, yh i = mean s y) (h_tot : 0 < ssTot s y) :
    rSquared s y yh = 0 := by
  unfold rSquared ssRes ssTot at *
  have heq : (∑ i ∈ s, (y i - yh i) ^ 2) = ∑ i ∈ s, (y i - mean s y) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i hi
    rw [h_mean i hi]
  rw [heq, div_self (ne_of_gt h_tot), sub_self]

/-! ## MR-BND-002 — MSE non-negativity (`MSE ≥ 0`) -/

/-- Mean squared error is always non-negative. -/
theorem mr_mse_nonneg {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) :
    0 ≤ mse s y yh := by
  unfold mse ssRes
  exact div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg _)

/-! ## MR-INV-003 — MAE ≤ RMSE (Cauchy–Schwarz / Jensen's inequality) -/

/-- For any non-empty sample `s`, `MAE(y, ŷ) ≤ RMSE(y, ŷ)`. -/
theorem mr_mae_le_rmse {ι : Type*} (s : Finset ι) (y yh : ι → ℝ)
    (hs : s.Nonempty) :
    mae s y yh ≤ rmse s y yh := by
  unfold mae rmse mse ssRes
  have hpos : 0 < (s.card : ℝ) := Nat.cast_pos.mpr hs.card_pos
  set n : ℝ := (s.card : ℝ) with hn
  have hcs : (∑ i ∈ s, |y i - yh i|) ^ 2 ≤ (s.card : ℝ) * ∑ i ∈ s, |y i - yh i| ^ 2 :=
    sq_sum_le_card_mul_sum_sq
  have hsq : (∑ i ∈ s, |y i - yh i| ^ 2) = ∑ i ∈ s, (y i - yh i) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    exact sq_abs (y i - yh i)
  have hcs' : (∑ i ∈ s, |y i - yh i|) ^ 2 ≤ n * ∑ i ∈ s, (y i - yh i) ^ 2 := by
    rw [← hn] at hcs
    rw [hsq] at hcs
    exact hcs
  apply Real.le_sqrt_of_sq_le
  rw [div_pow, div_le_div_iff₀ (by positivity) hpos]
  nlinarith [hcs', hpos]

/-! ## MR-EQ-004 — Perfect prediction identity -/

/-- When `ŷᵢ = yᵢ` for all `i ∈ s` and `SS_tot > 0`, `R² = 1` and `MSE = MAE = RMSE = 0`. -/
theorem mr_perfect_prediction_identity {ι : Type*} (s : Finset ι) (y yh : ι → ℝ)
    (h_eq : ∀ i ∈ s, yh i = y i) (_h_tot : 0 < ssTot s y) :
    rSquared s y yh = 1 ∧ mse s y yh = 0 ∧ mae s y yh = 0 ∧ rmse s y yh = 0 := by
  have hres : ssRes s y yh = 0 := by
    unfold ssRes
    apply Finset.sum_eq_zero
    intro i hi
    rw [h_eq i hi, sub_self, sq]
    ring
  have habs : (∑ i ∈ s, |y i - yh i|) = 0 := by
    apply Finset.sum_eq_zero
    intro i hi
    rw [h_eq i hi, sub_self, abs_zero]
  have hmse : mse s y yh = 0 := by
    unfold mse
    rw [hres, zero_div]
  have hmae : mae s y yh = 0 := by
    unfold mae
    rw [habs, zero_div]
  have hrmse : rmse s y yh = 0 := by
    unfold rmse
    rw [hmse, Real.sqrt_zero]
  have hr2 : rSquared s y yh = 1 := by
    unfold rSquared
    rw [hres, zero_div, sub_zero]
  exact ⟨hr2, hmse, hmae, hrmse⟩

/-! ## MR-INV-005 — MSE, MAE, and RMSE symmetry -/

/-- Swapping `y` and `ŷ` leaves `MSE`, `MAE`, and `RMSE` unchanged. -/
theorem mr_mse_symm {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) :
    mse s y yh = mse s yh y ∧ mae s y yh = mae s yh y ∧ rmse s y yh = rmse s yh y := by
  have hres : ssRes s y yh = ssRes s yh y := by
    unfold ssRes
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hmse : mse s y yh = mse s yh y := by
    unfold mse
    rw [hres]
  have hmae : mae s y yh = mae s yh y := by
    unfold mae
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    exact abs_sub_comm (y i) (yh i)
  have hrmse : rmse s y yh = rmse s yh y := by
    unfold rmse
    rw [hmse]
  exact ⟨hmse, hmae, hrmse⟩

/-! ## MR-BND-006 — MAE non-negativity (`MAE ≥ 0`) -/

/-- Mean absolute error is always non-negative. -/
theorem mr_mae_nonneg {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) :
    0 ≤ mae s y yh := by
  unfold mae
  exact div_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _) (Nat.cast_nonneg _)

/-! ## MR-BND-007 — RMSE non-negativity (`RMSE ≥ 0`) -/

/-- Root mean squared error is always non-negative. -/
theorem mr_rmse_nonneg {ι : Type*} (s : Finset ι) (y yh : ι → ℝ) :
    0 ≤ rmse s y yh := by
  unfold rmse
  exact Real.sqrt_nonneg _

end ProvableContracts.Metrics.Regression
