import Mathlib.Algebra.Order.Round
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Zero-Anchored Asymmetric Quantization Range
Models `asymmetric_params` (`crates/aprender-train/src/quant/range.rs`): anchor `[lo, hi]` at `0`,
take any `s > 0` covering `max hi 0 - min lo 0`, and round `zp = R (qmin - min lo 0 / s)`.
-/

namespace ProvableContracts.Autograd

private lemma round_ge_of_gt {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {a : ℤ} {v : ℝ} (h : (a : ℝ) - 1 / 2 < v) : a ≤ R v := by
  have h1 : ((a - 1 : ℤ) : ℝ) < (R v : ℝ) := by
    rw [Int.cast_sub, Int.cast_one]; linarith [(abs_le.mp (hR v)).1]
  have h2 : a - 1 < R v := Int.cast_lt.mp h1
  omega
private lemma round_le_of_lt {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {b : ℤ} {v : ℝ} (h : v < (b : ℝ) + 1 / 2) : R v ≤ b := by
  have h1 : (R v : ℝ) < ((b + 1 : ℤ) : ℝ) := by
    rw [Int.cast_add, Int.cast_one]; linarith [(abs_le.mp (hR v)).2]
  have h2 : R v < b + 1 := Int.cast_lt.mp h1
  omega
private lemma round_int {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) (m : ℤ) : R (m : ℝ) = m :=
  le_antisymm (round_le_of_lt hR (by linarith)) (round_ge_of_gt hR (by linarith))
private lemma round_half_step (v : ℝ) : |(round v : ℝ) - v| ≤ 1 / 2 := by
  rw [abs_sub_comm]; exact abs_sub_round v
private lemma ex_range : max (3 : ℝ) 0 - min (-1 : ℝ) 0 ≤ (4 / 255) * ((255 : ℤ) - (0 : ℤ)) := by
  rw [max_eq_left (by norm_num), min_eq_left (by norm_num)]; norm_num
private lemma clamp_round_err {R : ℝ → ℤ} (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    {qmin qmax : ℤ} {u : ℝ} (hqq : qmin ≤ qmax)
    (hu1 : (qmin : ℝ) - 1 / 2 ≤ u) (hu2 : u ≤ (qmax : ℝ) + 1 / 2) :
    |((min (max (R u) qmin) qmax : ℤ) : ℝ) - u| ≤ 1 / 2 := by
  have hru := abs_le.mp (hR u)
  by_cases hlo : R u < qmin
  · have h : ((R u + 1 : ℤ) : ℝ) ≤ qmin := Int.cast_le.mpr (by omega)
    rw [Int.cast_add, Int.cast_one] at h
    rw [max_eq_right hlo.le, min_eq_left hqq, abs_le]; exact ⟨by linarith, by linarith⟩
  · by_cases hhi : qmax < R u
    · have h : ((qmax + 1 : ℤ) : ℝ) ≤ R u := Int.cast_le.mpr (by omega)
      rw [Int.cast_add, Int.cast_one] at h
      rw [max_eq_left (by omega), min_eq_right hhi.le, abs_le]; exact ⟨by linarith, by linarith⟩
    · rw [max_eq_left (by omega), min_eq_left (by omega)]; exact hR u

/-- The rounded zero point lies in `[qmin, qmax]` whenever `s` covers the anchored range. -/
theorem asymRange_zeroPoint_mem (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) (lo hi s : ℝ)
    (qmin qmax : ℤ) (hs : 0 < s) (hrange : max hi 0 - min lo 0 ≤ s * (qmax - qmin)) :
    let zp := R ((qmin : ℝ) - min lo 0 / s)
    qmin ≤ zp ∧ zp ≤ qmax := by
  intro zp
  have hmin := min_le_right lo 0; have hmax := le_max_right hi 0
  have hdiv_le : min lo 0 / s ≤ 0 := (div_le_iff₀ hs).mpr (by linarith)
  have hdiv_hi : (-min lo 0) / s ≤ (qmax : ℝ) - qmin := by rw [div_le_iff₀ hs, mul_comm]; linarith
  have hneg : (-min lo 0) / s = -(min lo 0 / s) := by ring
  exact ⟨round_ge_of_gt hR (by linarith), round_le_of_lt hR (by linarith)⟩
example : let zp := round (((0 : ℤ) : ℝ) - min (-1 : ℝ) 0 / (4 / 255)); (0 : ℤ) ≤ zp ∧ zp ≤ 255 :=
  asymRange_zeroPoint_mem round round_half_step (-1) 3 (4 / 255) 0 255 (by norm_num) ex_range

/-- Zero quantizes and dequantizes to `0` exactly. -/
theorem asymRange_zero_exact (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) (lo hi s : ℝ)
    (qmin qmax : ℤ) (hs : 0 < s) (hrange : max hi 0 - min lo 0 ≤ s * (qmax - qmin)) :
    let zp := R ((qmin : ℝ) - min lo 0 / s)
    (((min (max (R (0 / s + zp)) qmin) qmax : ℤ) : ℝ) - zp) * s = 0 := by
  intro zp
  have ⟨h1, h2⟩ := asymRange_zeroPoint_mem R hR lo hi s qmin qmax hs hrange
  rw [zero_div, zero_add, round_int hR zp, max_eq_left h1, min_eq_left h2, sub_self, zero_mul]
example : let zp := round (((0 : ℤ) : ℝ) - min (-1 : ℝ) 0 / (4 / 255))
    (((min (max (round ((0 : ℝ) / (4 / 255) + zp)) 0) 255 : ℤ) : ℝ) - zp) * (4 / 255) = 0 :=
  asymRange_zero_exact round round_half_step (-1) 3 (4 / 255) 0 255 (by norm_num) ex_range

/-- Any `x ∈ [lo, hi]` roundtrips through asymmetric quantization within `s / 2`. -/
theorem asymRange_roundtrip_halfStep (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2)
    (lo hi s x : ℝ) (qmin qmax : ℤ) (hs : 0 < s)
    (hrange : max hi 0 - min lo 0 ≤ s * (qmax - qmin)) (hx : lo ≤ x) (hx' : x ≤ hi) :
    let zp := R ((qmin : ℝ) - min lo 0 / s)
    |(((min (max (R (x / s + zp)) qmin) qmax : ℤ) : ℝ) - zp) * s - x| ≤ s / 2 := by
  intro zp
  have ⟨h1, h2⟩ := asymRange_zeroPoint_mem R hR lo hi s qmin qmax hs hrange
  have hzp : -(1 / 2) ≤ (zp : ℝ) - ((qmin : ℝ) - min lo 0 / s) ∧
      (zp : ℝ) - ((qmin : ℝ) - min lo 0 / s) ≤ 1 / 2 := abs_le.mp (hR _)
  have hmin := le_trans (min_le_left lo 0) hx; have hmax := le_trans hx' (le_max_left hi 0)
  have hdiv_lo : 0 ≤ (x - min lo 0) / s := (le_div_iff₀ hs).mpr (by linarith)
  have hdiv_hi : (x - min lo 0) / s ≤ (qmax : ℝ) - qmin := by
    rw [div_le_iff₀ hs, mul_comm]; linarith
  have hsplit : x / s - min lo 0 / s = (x - min lo 0) / s := by ring
  have herr := clamp_round_err hR (u := x / s + zp) (le_trans h1 h2) (by linarith) (by linarith)
  have hdiff : ∀ q : ℤ, ((q : ℝ) - zp) * s - x = ((q : ℝ) - (x / s + zp)) * s := fun q => by
    rw [sub_mul, sub_mul, add_mul, div_mul_cancel₀ x hs.ne']; ring
  rw [hdiff, abs_mul, abs_of_pos hs]; linarith [mul_le_mul_of_nonneg_right herr hs.le]
example : let zp := round (((0 : ℤ) : ℝ) - min (-1 : ℝ) 0 / (4 / 255))
    |(((min (max (round ((1 : ℝ) / (4 / 255) + zp)) 0) 255 : ℤ) : ℝ) - zp) * (4 / 255) - 1| ≤
      (4 / 255) / 2 :=
  asymRange_roundtrip_halfStep round round_half_step (-1) 3 (4 / 255) 1 0 255 (by norm_num)
    ex_range (by norm_num) (by norm_num)

/-- On `[-1, 1]`, `s = 2/255`, `round` gives `zp = 128`, clamps `1` to `255`, attaining `s/2`. -/
theorem asymRange_halfStep_attained :
    let zp := round ((0 : ℝ) - (-1) / (2 / 255))
    zp = 128 ∧ round ((1 : ℝ) / (2 / 255) + zp) = 256 ∧
      |(((min (max (round ((1 : ℝ) / (2 / 255) + zp)) 0) 255 : ℤ) : ℝ) - zp) * (2 / 255) - 1| =
        (2 / 255) / 2 := by
  intro zp
  have hzp : zp = 128 := by
    dsimp only [zp]; rw [round_eq,
      show (0 : ℝ) - (-1) / (2 / 255) + 1 / 2 = ((128 : ℤ) : ℝ) by norm_num, Int.floor_intCast]
  have hr : round ((1 : ℝ) / (2 / 255) + zp) = 256 := by
    rw [hzp, round_eq,
      show (1 : ℝ) / (2 / 255) + ((128 : ℤ) : ℝ) + 1 / 2 = ((256 : ℤ) : ℝ) by norm_num,
      Int.floor_intCast]
  refine ⟨hzp, hr, ?_⟩
  rw [hr, hzp, show min (max (256 : ℤ) 0) 255 = 255 by decide, abs_of_neg (by norm_num)]; norm_num

/-- On `[-1, 3]`, `s = 4/255`, any half-step `R` gives `zp = 64` and maps `3` to `764/255`. -/
theorem asymRange_end_value_example (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) :
    let s : ℝ := 4 / 255; let zp := R ((0 : ℝ) - min (-1 : ℝ) 0 / s)
    zp = 64 ∧ R (3 / s + zp) = 255 ∧
      (((min (max (R (3 / s + zp)) 0) 255 : ℤ) : ℝ) - zp) * s = 764 / 255 := by
  intro s zp
  have hzp : zp = 64 := le_antisymm
    (round_le_of_lt hR (by rw [min_eq_left (by norm_num)]; norm_num [s]))
    (round_ge_of_gt hR (by rw [min_eq_left (by norm_num)]; norm_num [s]))
  have hr : R (3 / s + zp) = 255 := le_antisymm
    (round_le_of_lt hR (by rw [hzp]; norm_num [s])) (round_ge_of_gt hR (by rw [hzp]; norm_num [s]))
  refine ⟨hzp, hr, ?_⟩
  rw [hr, hzp, show min (max (255 : ℤ) 0) 255 = 255 by decide]; norm_num [s]
example : let s : ℝ := 4 / 255; let zp := round ((0 : ℝ) - min (-1 : ℝ) 0 / s)
    zp = 64 ∧ round (3 / s + zp) = 255 ∧
      (((min (max (round (3 / s + zp)) 0) 255 : ℤ) : ℝ) - zp) * s = 764 / 255 :=
  asymRange_end_value_example round round_half_step

/-- Without anchoring at `0`, `[10, 11]` clamps `zp` to `0` and loses over `8` on `x = 10`. -/
theorem asymRange_old_rule_wrong (R : ℝ → ℤ) (hR : ∀ v, |(R v : ℝ) - v| ≤ 1 / 2) :
    let s : ℝ := 1 / 255; let zp : ℤ := min (max (R ((0 : ℝ) - 10 / s)) 0) 255
    let q : ℤ := min (max (R (10 / s + zp)) 0) 255
    8 < |((q : ℝ) - zp) * s - 10| := by
  intro s zp q
  have hzp : zp = 0 := by
    dsimp only [zp]
    rw [show (0 : ℝ) - 10 / s = ((-2550 : ℤ) : ℝ) by norm_num [s], round_int hR]; decide
  have hq : q = 255 := by
    dsimp only [q]
    rw [hzp, show 10 / s + ((0 : ℤ) : ℝ) = ((2550 : ℤ) : ℝ) by norm_num [s], round_int hR]; decide
  rw [hq, hzp, abs_of_neg (by norm_num [s])]; norm_num [s]
example : let s : ℝ := 1 / 255; let zp : ℤ := min (max (round ((0 : ℝ) - 10 / s)) 0) 255
    let q : ℤ := min (max (round (10 / s + zp)) 0) 255
    8 < |((q : ℝ) - zp) * s - 10| :=
  asymRange_old_rule_wrong round round_half_step

end ProvableContracts.Autograd
