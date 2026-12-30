import ProvableContracts.Defs.RMSNorm
import ProvableContracts.Theorems.RMSNorm.DenominatorPositive
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# QK normalization: RMSNorm of every attention head

`apply_per_head_rms_norm` (`crates/aprender-serve/src/gguf/ops.rs`) walks over the heads of a query
or key buffer and overwrites head `h`, the values `h * D, …, h * D + D - 1`, with
`x_j * (1 / √(mean(x²) + ε)) * w_j`. All heads share the weights `w`.

With `m = mean(x²)` the output of unit weight has mean square `m / (m + ε)`. It is not exactly 1, and
for an input much smaller than `√ε` it is close to 0. So the obligations "unit RMS" and
"idempotent" need `m` to be large against `ε`; the theorems say how large.

Everything is over the reals. Float rounding is not covered.
-/

namespace ProvableContracts.RMSNorm.QkHeadNorm

open Finset ProvableContracts ProvableContracts.RMSNorm

/-- Unit weights. -/
def unit (n : ℕ) : RVec (n + 1) := fun _ => 1

/-- The mean square after normalization with unit weight is `m / (m + ε)`. -/
theorem mean_sq_normed {n : ℕ} (x : RVec (n + 1)) {ε : ℝ} (hε : 0 < ε) :
    mean_sq (rmsnorm x (unit n) ε) = mean_sq x / (mean_sq x + ε) := by
  have hpos : 0 < mean_sq x + ε := by linarith [mean_sq_nonneg x]
  have h : ∀ i, rmsnorm x (unit n) ε i ^ 2 = x i ^ 2 / (mean_sq x + ε) := fun i => by
    simp only [rmsnorm, unit, rms, mul_one, div_pow, Real.sq_sqrt hpos.le]
  conv_lhs => unfold mean_sq
  simp only [h, ← Finset.sum_div]
  rw [div_right_comm]
  rfl

-- Status: proved
/-- **Unit RMS.** If the mean square of the head is at least `5 ε`, the root mean square of the
output with unit weight is within 0.1 of 1, and never above 1. -/
theorem normed_rms_near_one {n : ℕ} (x : RVec (n + 1)) {ε : ℝ} (hε : 0 < ε)
    (hx : 5 * ε ≤ mean_sq x) :
    |rms (rmsnorm x (unit n) ε) 0 - 1| ≤ 1 / 10 ∧ rms (rmsnorm x (unit n) ε) 0 ≤ 1 := by
  have hpos : 0 < mean_sq x + ε := by linarith
  have hr1 : mean_sq x / (mean_sq x + ε) ≤ 1 := by rw [div_le_one hpos]; linarith
  have hr0 : (9 / 10 : ℝ) ^ 2 ≤ mean_sq x / (mean_sq x + ε) := by
    rw [le_div_iff₀ hpos]; linarith
  have hle : rms (rmsnorm x (unit n) ε) 0 ≤ 1 := by
    rw [rms, add_zero, mean_sq_normed x hε]; exact Real.sqrt_le_one.mpr hr1
  have hge : 9 / 10 ≤ rms (rmsnorm x (unit n) ε) 0 := by
    rw [rms, add_zero, mean_sq_normed x hε]; exact Real.le_sqrt_of_sq_le hr0
  exact ⟨abs_le.mpr ⟨by linarith, by linarith⟩, hle⟩

/-- One value of the head against the denominator: `|x_i| / √(m + ε) ≤ √d`. -/
theorem ratio_le_sqrt_dim {n : ℕ} (x : RVec (n + 1)) {ε : ℝ} (hε : 0 < ε) (i : Fin (n + 1)) :
    |x i / rms x ε| ≤ Real.sqrt (n + 1 : ℝ) := by
  have hpos : 0 < mean_sq x + ε := by linarith [mean_sq_nonneg x]
  have hn : (0 : ℝ) < n + 1 := by positivity
  apply Real.abs_le_sqrt
  rw [div_pow, rms, Real.sq_sqrt hpos.le, div_le_iff₀ hpos]
  have h1 : x i ^ 2 ≤ ∑ j, x j ^ 2 :=
    Finset.single_le_sum (f := fun j => x j ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ i)
  have h2 : (n + 1 : ℝ) * mean_sq x = ∑ j, x j ^ 2 := by unfold mean_sq; field_simp
  nlinarith [mul_pos hn hε]

-- Status: proved
/-- **Bounded amplitude.** For `0 < ε ≤ 1` every output value is at most `|w_i| √(d / ε)`. The bound
`|w_i| √d` holds for every `ε > 0`. -/
theorem normed_amplitude_le {n : ℕ} (x w : RVec (n + 1)) {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1)
    (i : Fin (n + 1)) :
    |rmsnorm x w ε i| ≤ |w i| * Real.sqrt ((n + 1 : ℝ) / ε) ∧
    |rmsnorm x w ε i| ≤ |w i| * Real.sqrt (n + 1 : ℝ) := by
  have h : |rmsnorm x w ε i| ≤ |w i| * Real.sqrt (n + 1 : ℝ) := by
    rw [rmsnorm, abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_left (ratio_le_sqrt_dim x hε i) (abs_nonneg _)
  refine ⟨h.trans (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt ?_) (abs_nonneg _)), h⟩
  rw [le_div_iff₀ hε]
  exact mul_le_of_le_one_right (by positivity) hε1

-- Status: proved
/-- **Idempotent with unit weight.** For a tolerance `τ ≤ 1` with `ε ≤ τ` and `ε ≤ τ m`, a second
normalization changes no value by more than the factor `τ`, and so by at most `τ √d`. -/
theorem second_norm_close {n : ℕ} (x : RVec (n + 1)) {ε τ : ℝ} (hε : 0 < ε) (hτ1 : τ ≤ 1)
    (hετ : ε ≤ τ) (hx : ε ≤ τ * mean_sq x) (i : Fin (n + 1)) :
    |rmsnorm (rmsnorm x (unit n) ε) (unit n) ε i - rmsnorm x (unit n) ε i| ≤
      τ * |rmsnorm x (unit n) ε i| ∧
    |rmsnorm (rmsnorm x (unit n) ε) (unit n) ε i - rmsnorm x (unit n) ε i| ≤
      τ * Real.sqrt (n + 1 : ℝ) := by
  have hτ : 0 < τ := lt_of_lt_of_le hε hετ
  have hm := mean_sq_nonneg x
  have hpos : 0 < mean_sq x + ε := by linarith
  set y := rmsnorm x (unit n) ε with hy
  set s := mean_sq y + ε with hs
  have hsm : mean_sq y = mean_sq x / (mean_sq x + ε) := mean_sq_normed x hε
  have hy1 : mean_sq y ≤ 1 := by rw [hsm, div_le_one hpos]; linarith
  have hspos : 0 < s := by have := mean_sq_nonneg y; linarith
  have hylow : 1 ≤ (1 + τ) * mean_sq y := by
    rw [hsm, ← mul_div_assoc, le_div_iff₀ hpos]; linarith
  have hR : 0 < Real.sqrt s := Real.sqrt_pos.mpr hspos
  have hRsq : Real.sqrt s ^ 2 = s := Real.sq_sqrt hspos.le
  have hup : 1 ≤ (1 + τ) * Real.sqrt s := by
    have : 1 ^ 2 ≤ ((1 + τ) * Real.sqrt s) ^ 2 := by
      rw [mul_pow, hRsq]
      nlinarith [mul_pos hτ hε]
    exact (pow_le_pow_iff_left₀ zero_le_one (by positivity) two_ne_zero).mp this
  have hlo : (1 - τ) * Real.sqrt s ≤ 1 := by
    have : ((1 - τ) * Real.sqrt s) ^ 2 ≤ 1 ^ 2 := by
      rw [mul_pow, hRsq]
      have h1 : s ≤ 1 + τ := by linarith
      have h2 : (1 - τ) ^ 2 * s ≤ (1 - τ) ^ 2 * (1 + τ) :=
        mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
      nlinarith [mul_nonneg hτ.le hτ.le, mul_nonneg (mul_nonneg hτ.le hτ.le) (sub_nonneg.mpr hτ1),
        mul_nonneg hτ.le (sub_nonneg.mpr hτ1)]
    exact (pow_le_pow_iff_left₀ (mul_nonneg (sub_nonneg.mpr hτ1) hR.le) zero_le_one two_ne_zero).mp this
  have hfac : |1 / Real.sqrt s - 1| ≤ τ := by
    rw [abs_le]
    constructor
    · have : 1 - τ ≤ 1 / Real.sqrt s := by rw [le_div_iff₀ hR]; exact hlo
      linarith
    · have : 1 / Real.sqrt s ≤ 1 + τ := by rw [div_le_iff₀ hR]; exact hup
      linarith
  have hz : rmsnorm y (unit n) ε i - y i = (1 / Real.sqrt s - 1) * y i := by
    simp only [rmsnorm, unit, rms, ← hs]; ring
  have hrel : |rmsnorm y (unit n) ε i - y i| ≤ τ * |y i| := by
    rw [hz, abs_mul]; exact mul_le_mul_of_nonneg_right hfac (abs_nonneg _)
  refine ⟨hrel, hrel.trans (mul_le_mul_of_nonneg_left ?_ hτ.le)⟩
  have := ratio_le_sqrt_dim x hε i
  simpa [hy, rmsnorm, unit] using this

-- Status: proved
/-- **Zero input.** The denominator is positive, so there is no division by zero, and every output
value is 0, for all weights. -/
theorem zero_head_stays_zero {n : ℕ} (w : RVec (n + 1)) {ε : ℝ} (hε : 0 < ε) :
    0 < rms (fun _ : Fin (n + 1) => (0 : ℝ)) ε ∧
    ∀ i, rmsnorm (fun _ => 0) w ε i = 0 :=
  ⟨rms_pos _ ε hε, fun i => by simp [rmsnorm]⟩

/-! ## The loop over the heads -/

/-- One pass of the loop body: head `h` is read from the buffer and overwritten in place. -/
noncomputable def normHeadInPlace (D : ℕ) (w : ℕ → ℝ) (ε : ℝ) (buf : ℕ → ℝ) (h : ℕ) : ℕ → ℝ :=
  let invRms := 1 / Real.sqrt ((∑ l ∈ Finset.range D, buf (h * D + l) ^ 2) / D + ε)
  fun p => if h * D ≤ p ∧ p < h * D + D then buf p * invRms * w (p - h * D) else buf p

/-- `apply_per_head_rms_norm`: the body for `h = 0, …, H - 1`, each on the result of the last. -/
noncomputable def perHeadLoop (H D : ℕ) (w : ℕ → ℝ) (ε : ℝ) (buf : ℕ → ℝ) : ℕ → ℝ :=
  (List.range H).foldl (normHeadInPlace D w ε) buf

theorem perHeadLoop_succ (H D : ℕ) (w : ℕ → ℝ) (ε : ℝ) (buf : ℕ → ℝ) :
    perHeadLoop (H + 1) D w ε buf = normHeadInPlace D w ε (perHeadLoop H D w ε buf) H := by
  simp [perHeadLoop, List.range_succ]

/-- The loop has not touched what lies behind the heads it has done. -/
theorem perHeadLoop_behind (H D : ℕ) (w : ℕ → ℝ) (ε : ℝ) (buf : ℕ → ℝ) (p : ℕ) (hp : H * D ≤ p) :
    perHeadLoop H D w ε buf p = buf p := by
  induction H with
  | zero => simp [perHeadLoop]
  | succ H ih =>
    have h1 : (H + 1) * D = H * D + D := by ring
    rw [perHeadLoop_succ, normHeadInPlace]
    simp only
    rw [if_neg (by omega), ih (by omega)]

/-- The loop body on head `h` is RMSNorm of that head. -/
theorem normHeadInPlace_eq_rmsnorm {n : ℕ} (w : ℕ → ℝ) (ε : ℝ) (buf : ℕ → ℝ) (h : ℕ)
    (j : Fin (n + 1)) :
    normHeadInPlace (n + 1) w ε buf h (h * (n + 1) + j) =
      rmsnorm (fun l : Fin (n + 1) => buf (h * (n + 1) + l)) (fun l => w l) ε j := by
  have hj := j.isLt
  simp only [normHeadInPlace]
  rw [if_pos (by omega), Nat.add_sub_cancel_left,
    Finset.sum_range (fun l => buf (h * (n + 1) + l) ^ 2)]
  simp only [rmsnorm, rms, mean_sq]
  push_cast
  ring

-- Status: proved
/-- **Per-head independence.** After the in-place loop over `H` heads of width `n + 1`, head `h`
holds RMSNorm of head `h` of the *input*, whatever the other heads hold, and nothing behind the
last head has changed. -/
theorem heads_normed_separately {n : ℕ} (H : ℕ) (w : ℕ → ℝ) (ε : ℝ) (buf : ℕ → ℝ) :
    (∀ h < H, ∀ j : Fin (n + 1), perHeadLoop H (n + 1) w ε buf (h * (n + 1) + j) =
      rmsnorm (fun l : Fin (n + 1) => buf (h * (n + 1) + l)) (fun l => w l) ε j) ∧
    ∀ p, H * (n + 1) ≤ p → perHeadLoop H (n + 1) w ε buf p = buf p := by
  refine ⟨?_, fun p hp => perHeadLoop_behind H (n + 1) w ε buf p hp⟩
  induction H with
  | zero => intro h hh; omega
  | succ H ih =>
    intro h hh j
    rw [perHeadLoop_succ]
    rcases Nat.lt_succ_iff_lt_or_eq.mp hh with hlt | rfl
    · have hj := j.isLt
      have hmul : (h + 1) * (n + 1) ≤ H * (n + 1) := Nat.mul_le_mul_right _ hlt
      have hexp : (h + 1) * (n + 1) = h * (n + 1) + (n + 1) := by ring
      rw [← ih h hlt j, normHeadInPlace]
      simp only
      rw [if_neg (by omega)]
    · rw [normHeadInPlace_eq_rmsnorm]
      congr 1
      funext l
      exact perHeadLoop_behind h (n + 1) w ε buf _ (by omega)

end ProvableContracts.RMSNorm.QkHeadNorm
