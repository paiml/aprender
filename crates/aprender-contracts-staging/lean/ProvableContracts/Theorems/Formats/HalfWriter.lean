import Mathlib.Data.Real.Basic
import Mathlib.Data.Nat.Bitwise
import Mathlib.Tactic

/-!
# Half precision: what `f32_to_f16` writes

Contract: `model-file-writers-v1`. Rust: `f32_to_f16` in
`crates/aprender-core/src/format/converter/convert_report.rs`, the encoder of `apr quantize -s fp16`
and of the SafeTensors F16 output. The APR writer and the K-quant header call the `half` crate; that
both give the same bits is tested, not proved.

The model takes the exponent field `e` and the mantissa field `m` of the f32 number. The sign bit is
copied by the code and left out here. All steps are exact: whole numbers and the code's bit masks,
the values as real numbers.
-/

namespace ProvableContracts.Formats

/-- The code's test for rounding up when `k + 1` bits are dropped, `round_bit = 2 ^ k`: the highest
dropped bit is set, and the last kept bit or a lower dropped bit is set too. -/
def roundsUp (m k : ℕ) : Bool := (m &&& 2 ^ k) != 0 && (m &&& (3 * 2 ^ k - 1)) != 0

/-- `m >> (k + 1)`, plus one if the code rounds up. -/
def dropBits (m k : ℕ) : ℕ := (m >>> (k + 1)) + if roundsUp m k then 1 else 0

/-- `f32_to_f16` without the sign bit: exponent field `e`, mantissa field `m` of the f32 number. -/
def half (e m : ℕ) : ℕ :=
  if e = 255 then (if m = 0 then 0x7C00 else 0x7E00 ||| (m >>> 13))
  else if 143 ≤ e then 0x7C00
  else if e ≤ 112 then (if e < 102 then 0 else dropBits (2 ^ 23 ||| m) (125 - e))
  else ((e - 112) <<< 10 ||| m >>> 13) + if roundsUp m 12 then 1 else 0

/-- The number that the f32 fields `e < 255`, `m` stand for. -/
noncomputable def val32 (e m : ℕ) : ℝ :=
  if e = 0 then m * (2 : ℝ) ^ (-149 : ℤ) else (2 ^ 23 + m) * (2 : ℝ) ^ ((e : ℤ) - 150)

/-- The number that the f16 bits `b < 0x7C00` stand for. -/
noncomputable def val16 (b : ℕ) : ℝ :=
  if b / 1024 = 0 then (b % 1024 : ℕ) * (2 : ℝ) ^ (-24 : ℤ)
  else (1024 + (b % 1024 : ℕ)) * (2 : ℝ) ^ (((b / 1024 : ℕ) : ℤ) - 25)

/-- The two masks of the code are "round to nearest, a tie to the even neighbour". -/
theorem roundsUp_iff (m k : ℕ) : roundsUp m k = true ↔
    2 ^ k < m % 2 ^ (k + 1) ∨ (m % 2 ^ (k + 1) = 2 ^ k ∧ m / 2 ^ (k + 1) % 2 = 1) := by
  have hp : 0 < 2 ^ k := by positivity
  have hmask : 3 * 2 ^ k - 1 = 2 ^ (k + 1) ||| (2 ^ k - 1) := by
    have h := Nat.two_pow_add_eq_or_of_lt (i := k + 1) (b := 2 ^ k - 1) (by rw [pow_succ]; omega) 1
    rw [mul_one] at h
    rw [← h, pow_succ]; omega
  have hmod : m % 2 ^ (k + 1) = m % 2 ^ k + 2 ^ k * (m / 2 ^ k % 2) := by
    rw [pow_succ, Nat.mod_mul]
  have hlt := Nat.mod_lt m hp
  have h1 : (m &&& 2 ^ k) ≠ 0 ↔ m / 2 ^ k % 2 = 1 := by
    rw [Nat.and_two_pow, Nat.testBit_eq_decide_div_mod_eq]
    by_cases h : m / 2 ^ k % 2 = 1 <;> simp [h]
  have h2 : (m &&& (3 * 2 ^ k - 1)) ≠ 0 ↔ m / 2 ^ (k + 1) % 2 = 1 ∨ m % 2 ^ k ≠ 0 := by
    rw [hmask, Nat.and_or_distrib_left, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow,
      Nat.testBit_eq_decide_div_mod_eq]
    by_cases h : m / 2 ^ (k + 1) % 2 = 1
    · have := Nat.left_le_or (n := 2 ^ (k + 1)) (m := m % 2 ^ k)
      simp only [h, decide_true, Bool.toNat_true, one_mul, true_or, iff_true]; omega
    · simp [h]
  unfold roundsUp
  rw [Bool.and_eq_true, bne_iff_ne, bne_iff_ne, h1, h2, hmod]
  have key0 : ∀ a p b : ℕ, a < p →
      ((0 = 1 ∧ (b = 1 ∨ a ≠ 0)) ↔ p < a + p * 0 ∨ (a + p * 0 = p ∧ b = 1)) := by
    intro a p b h; omega
  have key1 : ∀ a p b : ℕ, a < p →
      ((1 = 1 ∧ (b = 1 ∨ a ≠ 0)) ↔ p < a + p * 1 ∨ (a + p * 1 = p ∧ b = 1)) := by
    intro a p b h; omega
  rcases Nat.mod_two_eq_zero_or_one (m / 2 ^ k) with h | h <;> rw [h]
  · exact key0 _ _ _ hlt
  · exact key1 _ _ _ hlt

/-- Dropping bits as the code does moves the number by at most half of what the last kept bit is
worth. -/
theorem dropBits_error (m k : ℕ) : |(dropBits m k : ℝ) * 2 ^ (k + 1) - m| ≤ 2 ^ k := by
  have hdiv := Nat.div_add_mod m (2 ^ (k + 1))
  have hlt := Nat.mod_lt m (show 0 < 2 ^ (k + 1) by positivity)
  have hcast : (m : ℝ) = 2 ^ (k + 1) * (m / 2 ^ (k + 1) : ℕ) + (m % 2 ^ (k + 1) : ℕ) := by
    exact_mod_cast hdiv.symm
  have hlt' : ((m % 2 ^ (k + 1) : ℕ) : ℝ) < 2 * 2 ^ k := by
    rw [pow_succ] at hlt ⊢; exact_mod_cast (by omega : m % (2 ^ k * 2) < 2 * 2 ^ k)
  have hpos : (0 : ℝ) ≤ (m % 2 ^ (k + 1) : ℕ) := Nat.cast_nonneg _
  unfold dropBits
  rw [Nat.shiftRight_eq_div_pow, abs_le]
  by_cases h : roundsUp m k = true
  · have hr : 2 ^ k ≤ m % 2 ^ (k + 1) := by
      rcases (roundsUp_iff m k).1 h with h | h <;> omega
    have hr' : (2 : ℝ) ^ k ≤ (m % 2 ^ (k + 1) : ℕ) := by exact_mod_cast hr
    rw [if_pos h, hcast]; push_cast at *
    constructor <;> nlinarith [pow_succ (2 : ℝ) k]
  · have hr : m % 2 ^ (k + 1) ≤ 2 ^ k := by
      by_contra hc; exact h ((roundsUp_iff m k).2 (Or.inl (by omega)))
    have hr' : ((m % 2 ^ (k + 1) : ℕ) : ℝ) ≤ 2 ^ k := by exact_mod_cast hr
    rw [if_neg h, hcast]; push_cast at *
    constructor <;> nlinarith [pow_succ (2 : ℝ) k]

/-- A tie goes to the even neighbour. -/
theorem dropBits_tie_even (m k : ℕ) (h : m % 2 ^ (k + 1) = 2 ^ k) : dropBits m k % 2 = 0 := by
  unfold dropBits
  rw [Nat.shiftRight_eq_div_pow]
  by_cases hu : roundsUp m k = true
  · rcases (roundsUp_iff m k).1 hu with h' | h'
    · omega
    · rw [if_pos hu]; omega
  · have : ¬ (m / 2 ^ (k + 1) % 2 = 1) := fun hc => hu ((roundsUp_iff m k).2 (Or.inr ⟨h, hc⟩))
    rw [if_neg hu]; omega

/-- A mantissa of `1024` is a carry into the exponent, and stands for the right number. -/
theorem val16_normal {E M : ℕ} (hE : 1 ≤ E) (hM : M ≤ 1024) :
    val16 (E * 1024 + M) = (1024 + M) * (2 : ℝ) ^ ((E : ℤ) - 25) := by
  unfold val16
  rcases Nat.lt_or_eq_of_le hM with h | rfl
  · rw [show (E * 1024 + M) / 1024 = E by omega, show (E * 1024 + M) % 1024 = M by omega,
      if_neg (by omega)]
  · rw [show (E * 1024 + 1024) / 1024 = E + 1 by omega,
      show (E * 1024 + 1024) % 1024 = 0 by omega, if_neg (by omega),
      show (((E + 1 : ℕ) : ℤ) - 25) = ((E : ℤ) - 25) + 1 by push_cast; ring,
      zpow_add_one₀ (by norm_num)]
    push_cast; ring

/-- Below the smallest normal number the bits count steps of `2 ^ -24`. -/
theorem val16_subnormal {R : ℕ} (hR : R ≤ 1024) : val16 R = R * (2 : ℝ) ^ (-24 : ℤ) := by
  rcases Nat.lt_or_eq_of_le hR with h | rfl
  · unfold val16
    rw [if_pos (by omega), show R % 1024 = R by omega]
  · have := val16_normal (E := 1) (M := 0) le_rfl (by norm_num)
    norm_num at this ⊢; exact this

theorem dropBits_le {m k n : ℕ} (hm : m < n * 2 ^ (k + 1)) : dropBits m k ≤ n := by
  unfold dropBits
  rw [Nat.shiftRight_eq_div_pow]
  have := (Nat.div_lt_iff_lt_mul (show 0 < 2 ^ (k + 1) by positivity)).2 hm
  split <;> omega

/-- The normal branch of the code, bits put together. -/
theorem half_normal {e m : ℕ} (h1 : 113 ≤ e) (h2 : e < 143) (hm : m < 2 ^ 23) :
    half e m = (e - 112) * 1024 + dropBits m 12 := by
  have hq : m >>> 13 < 2 ^ 10 := by rw [Nat.shiftRight_eq_div_pow]; omega
  unfold half dropBits
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega),
    ← Nat.shiftLeft_add_eq_or_of_lt hq, Nat.shiftLeft_eq, add_assoc]

/-- **Half a step.** Every f32 number below `65520` is written as a finite f16 number, and that one
is at most half a step of the f16 grid away. A step is `2 ^ (e - 137)` for a normal number and
`2 ^ -24` below `2 ^ -14`. -/
theorem half_error {e m : ℕ} (he : e < 255) (hm : m < 2 ^ 23) (hv : val32 e m < 65520) :
    half e m < 0x7C00 ∧
      |val16 (half e m) - val32 e m| ≤ (2 : ℝ) ^ (((max e 113 : ℕ) : ℤ) - 138) := by
  have hz : ∀ a b : ℤ, (2 : ℝ) ^ a * 2 ^ b = 2 ^ (a + b) := fun a b =>
    (zpow_add₀ (by norm_num) a b).symm
  rcases Nat.lt_or_ge e 113 with h1 | h1
  · -- below the smallest normal number
    rw [show max e 113 = 113 by omega]
    rcases Nat.lt_or_ge e 102 with h2 | h2
    · have h0 : half e m = 0 := by
        unfold half; rw [if_neg (by omega), if_neg (by omega), if_pos (by omega), if_pos h2]
      have hs : (0 : ℝ) ≤ val32 e m := by unfold val32; split <;> positivity
      have hb : val32 e m ≤ (2 : ℝ) ^ (-25 : ℤ) := by
        have hm' : (m : ℝ) ≤ 8388608 := by exact_mod_cast hm.le
        unfold val32
        split
        · calc (m : ℝ) * 2 ^ (-149 : ℤ) ≤ 2 ^ (23 : ℤ) * 2 ^ (-149 : ℤ) := by
                rw [show (2 : ℝ) ^ (23 : ℤ) = 8388608 by norm_num]
                exact mul_le_mul_of_nonneg_right hm' (by positivity)
            _ ≤ 2 ^ (-25 : ℤ) := by rw [hz]; exact zpow_le_zpow_right₀ (by norm_num) (by norm_num)
        · calc (2 ^ 23 + (m : ℝ)) * 2 ^ ((e : ℤ) - 150)
              ≤ 2 ^ (24 : ℤ) * 2 ^ ((e : ℤ) - 150) := by
                gcongr; norm_num; linarith
            _ ≤ 2 ^ (-25 : ℤ) := by
              rw [hz]; exact zpow_le_zpow_right₀ (by norm_num) (by omega)
      rw [h0, val16_subnormal (by norm_num)]
      refine ⟨by norm_num, ?_⟩
      rw [Nat.cast_zero, zero_mul, zero_sub, abs_neg, abs_of_nonneg hs]
      exact hb
    · obtain ⟨k, hk⟩ : ∃ k, 125 - e = k := ⟨_, rfl⟩
      have h0 : half e m = dropBits (2 ^ 23 + m) k := by
        unfold half
        rw [if_neg (by omega), if_neg (by omega), if_pos (by omega), if_neg (by omega), hk]
        have := Nat.two_pow_add_eq_or_of_lt (i := 23) hm 1
        rw [mul_one] at this; rw [this]
      have hR : dropBits (2 ^ 23 + m) k ≤ 1024 := by
        apply dropBits_le
        have : 2 ^ 13 ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) (by omega)
        rw [pow_succ]; omega
      have herr := dropBits_error (2 ^ 23 + m) k
      rw [h0, val16_subnormal hR]
      refine ⟨by omega, ?_⟩
      unfold val32
      rw [if_neg (by omega)]
      have hs : (2 : ℝ) ^ (-24 : ℤ) = 2 ^ (k + 1) * 2 ^ ((e : ℤ) - 150) := by
        rw [← zpow_natCast, hz]; congr 1; push_cast; omega
      have hb : (2 : ℝ) ^ (((113 : ℕ) : ℤ) - 138) = 2 ^ k * 2 ^ ((e : ℤ) - 150) := by
        rw [← zpow_natCast, hz]; congr 1; push_cast; omega
      rw [hs, hb, ← mul_assoc, ← sub_mul, abs_mul,
        abs_of_pos (by positivity : (0 : ℝ) < 2 ^ ((e : ℤ) - 150))]
      rw [Nat.cast_add, Nat.cast_pow, Nat.cast_ofNat] at herr
      exact mul_le_mul_of_nonneg_right herr (by positivity)
  · have h2 : e < 143 := by
      by_contra hc
      have : (2 : ℝ) ^ (23 : ℤ) * 2 ^ (-7 : ℤ) ≤ val32 e m := by
        unfold val32; rw [if_neg (by omega)]
        have : (2 : ℝ) ^ (-7 : ℤ) ≤ 2 ^ ((e : ℤ) - 150) :=
          zpow_le_zpow_right₀ (by norm_num) (by omega)
        have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg m
        gcongr; norm_num
      norm_num at this; have h3 : (65520 : ℝ) < 65536 := by norm_num
      exact absurd (h3.trans_le this) hv.not_gt
    have hM : dropBits m 12 ≤ 1024 := dropBits_le (by omega)
    have herr := dropBits_error m 12
    rw [half_normal h1 h2 hm, val16_normal (by omega) hM, show max e 113 = e by omega]
    have hval : val32 e m = (2 ^ 23 + m) * (2 : ℝ) ^ ((e : ℤ) - 150) := by
      unfold val32; rw [if_neg (by omega)]
    have hs : (2 : ℝ) ^ (((e - 112 : ℕ) : ℤ) - 25) = 2 ^ 13 * 2 ^ ((e : ℤ) - 150) := by
      rw [← zpow_natCast, hz]; congr 1; push_cast [Nat.cast_sub (show 112 ≤ e by omega)]; ring
    have hb : (2 : ℝ) ^ ((e : ℤ) - 138) = 2 ^ 12 * 2 ^ ((e : ℤ) - 150) := by
      rw [← zpow_natCast, hz]; congr 1; push_cast; ring
    have hp : (0 : ℝ) < 2 ^ ((e : ℤ) - 150) := by positivity
    constructor
    · by_contra hc
      have he142 : e = 142 := by omega
      have hM' : dropBits m 12 = 1024 := by omega
      subst he142
      rw [hM'] at herr
      rw [hval] at hv
      norm_num [abs_le] at herr hv
      linarith [herr.2]
    · rw [hval, hs, hb,
        show (1024 + (dropBits m 12 : ℝ)) * (2 ^ 13 * 2 ^ ((e : ℤ) - 150))
          - (2 ^ 23 + m) * 2 ^ ((e : ℤ) - 150)
          = (dropBits m 12 * 2 ^ (12 + 1) - m) * 2 ^ ((e : ℤ) - 150) by ring,
        abs_mul, abs_of_pos hp]
      gcongr

/-- From `65520` on the code writes infinity: such a number is lost, whatever it was. -/
theorem half_overflow {e m : ℕ} (he : e < 255) (hm : m < 2 ^ 23) (hv : 65520 ≤ val32 e m) :
    half e m = 0x7C00 := by
  rcases Nat.lt_or_ge e 143 with h | h
  · have he0 : e ≠ 0 := by
      rintro rfl
      have hm' : (m : ℝ) ≤ 8388608 := by exact_mod_cast hm.le
      unfold val32 at hv; norm_num at hv; linarith
    have hm' : (m : ℝ) + 1 ≤ 8388608 := by exact_mod_cast hm
    have h142 : e = 142 := by
      by_contra hc
      have : (2 : ℝ) ^ ((e : ℤ) - 150) ≤ 2 ^ (-9 : ℤ) :=
        zpow_le_zpow_right₀ (by norm_num) (by omega)
      have h2 : val32 e m ≤ 2 ^ 24 * 2 ^ (-9 : ℤ) := by
        unfold val32; rw [if_neg he0]; gcongr; norm_num; linarith
      norm_num at h2; have h3 : (32768 : ℝ) < 65520 := by norm_num
      exact absurd (hv.trans h2) h3.not_ge
    subst h142
    have hm2 : 2 ^ 23 - 2 ^ 12 ≤ m := by
      unfold val32 at hv; norm_num at hv
      have : (8384512 : ℝ) ≤ m := by linarith
      exact_mod_cast this
    rw [half_normal (by norm_num) (by norm_num) hm]
    have hu : roundsUp m 12 = true := (roundsUp_iff m 12).2 (by omega)
    unfold dropBits; rw [if_pos hu, Nat.shiftRight_eq_div_pow]; omega
  · unfold half; rw [if_neg (by omega), if_pos h]

/-- In one number: at most one part in `2048`, or `2 ^ -25` for the numbers below `2 ^ -14`. This is
what the block formats lose on the scales they keep as f16. -/
theorem half_error_rel {e m : ℕ} (he : e < 255) (hm : m < 2 ^ 23) (hv : val32 e m < 65520) :
    |val16 (half e m) - val32 e m| ≤ max (val32 e m / 2048) ((2 : ℝ) ^ (-25 : ℤ)) := by
  refine (half_error he hm hv).2.trans ?_
  rcases Nat.lt_or_ge e 113 with h | h
  · rw [show max e 113 = 113 by omega]; exact le_max_of_le_right (by norm_num)
  · refine le_max_of_le_left ?_
    rw [show max e 113 = e by omega]
    unfold val32; rw [if_neg (by omega)]
    have h1 : (2 : ℝ) ^ ((e : ℤ) - 138) = 2 ^ 12 * 2 ^ ((e : ℤ) - 150) := by
      rw [← zpow_natCast, ← zpow_add₀ (by norm_num)]; congr 1; push_cast; ring
    have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    have hp : (0 : ℝ) < 2 ^ ((e : ℤ) - 150) := by positivity
    rw [h1]; nlinarith [mul_nonneg hm0 hp.le]

/-- A number that is a normal f16 number already (`E` its exponent field, `M` its mantissa) is
written as it is, so an fp16 file converted again to fp16 stays the same. -/
theorem half_exact {E M : ℕ} (h1 : 1 ≤ E) (h2 : E ≤ 30) (hM : M < 1024) :
    half (E + 112) (M * 2 ^ 13) = E * 1024 + M := by
  rw [half_normal (by omega) (by omega) (by omega)]
  have hu : ¬ roundsUp (M * 2 ^ 13) 12 = true := fun h => by
    rcases (roundsUp_iff _ _).1 h with h | h <;> omega
  unfold dropBits; rw [if_neg hu, Nat.shiftRight_eq_div_pow]; omega

/-- With numbers: `1.0` stays; `1 + 2 ^ -11` is a tie and goes down to the even neighbour, half a
step away; `1 + 3 * 2 ^ -11` goes up; `65519.996` is the last number that stays finite and `65520`
is written as infinity; `2 ^ -24` is the smallest number kept, `2 ^ -25` is written as zero. -/
theorem half_examples : half 127 0 = 0x3C00 ∧ half 127 0x1000 = 0x3C00 ∧
    half 127 0x3000 = 0x3C02 ∧ half 142 0x7FEFFF = 0x7BFF ∧ half 142 0x7FF000 = 0x7C00 ∧
    half 103 0 = 1 ∧ half 102 0 = 0 := by decide

/-- `half_error` speaks about `0.1` (fields `123`, `0x4CCCCD`): all its conditions hold. -/
example : half 123 0x4CCCCD < 0x7C00 ∧
    |val16 (half 123 0x4CCCCD) - val32 123 0x4CCCCD| ≤ (2 : ℝ) ^ (-15 : ℤ) := by
  have h := half_error (e := 123) (m := 0x4CCCCD) (by norm_num) (by norm_num)
    (by norm_num [val32])
  norm_num at h ⊢; exact h

end ProvableContracts.Formats
