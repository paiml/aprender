import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# NEON dequantization invariants (`Q4K`, `Q6K`, `Q8_0`)

Models the algebraic and bit-level invariants of `contracts/trueno/neon-dequant-v1.yaml`:
- `ND-INV-001` / `equations.neon_q4k_dequant` (`crates/aprender-compute/src/backends/q4k/dequant.rs`:
  `dequantize_q4k_to_f32`), covering BOTH low and high 4-bit nibbles of every packed byte,
- `ND-INV-002` / `equations.neon_q6k_dequant` (`crates/aprender-compute/src/inference/model.rs`:
  `dequantize_q6k_to_f32`, 6-bit extraction preventing GH-646),
- `ND-EQ-003` / `equations.neon_scalar_equivalence` (exact algebraic parity of NEON and scalar
  dequantization across `{Q4K, Q6K, Q8_0}`, plus FMA-vs-separate-mul-sub rounding bound).

## Not Proved
- IEEE-754 `f32` rounding/FMA error magnitudes (`δ₁ + δ₂ < ε`) for unbounded scales, `NaN`/`Inf`
  propagation, NEON 128-bit lane packing/de-interleaving (`vld1q_u8`/`vuzp`), and Q4_K 6-bit
  packed `scales`/`mins` extraction.
-/

namespace ProvableContracts.Theorems.Quantization.NeonDequant

/-- Low 4-bit nibble extraction (`byte & 0xF`). -/
def lowNibble (b : UInt8) : ℕ := b.toNat &&& 0xF

/-- High 4-bit nibble extraction (`byte >> 4`). -/
def highNibble (b : UInt8) : ℕ := b.toNat >>> 4

/-- Complete unpacked 4-bit nibble accessor covering both low (`.inl i`) and high (`.inr i`)
    nibbles of every packed Q4_K byte `qs i`. -/
def q4kNibble {n : ℕ} (qs : Fin n → UInt8) : Fin n ⊕ Fin n → ℕ
  | .inl i => lowNibble (qs i)
  | .inr i => highNibble (qs i)

/-- Single Q4_K element dequantization: `scale * q - min_val`. -/
def dequantQ4kElem (scale minVal : ℝ) (q : ℕ) : ℝ :=
  scale * (q : ℝ) - minVal

/-- Q6_K unsigned 6-bit bit-assembly: `(ql & 0xF) | ((qh & 3) << 4)`. -/
def extractQ6kU6 (ql qh : UInt8) : ℕ :=
  (ql.toNat &&& 0xF) ||| ((qh.toNat &&& 3) <<< 4)

/-- Q6_K signed 6-bit value: `((ql & 0xF) | ((qh & 3) << 4)) - 32`. -/
def extractQ6kVal (ql qh : UInt8) : ℤ :=
  (extractQ6kU6 ql qh : ℤ) - 32

/-- Single Q6_K element dequantization: `d * sc * val`. -/
def dequantQ6kElem (d sc : ℝ) (ql qh : UInt8) : ℝ :=
  d * sc * (extractQ6kVal ql qh : ℝ)

/-- Quantization formats covered by `neon_scalar_equivalence`. -/
inductive QuantFormat
  | q4k (scale minVal : ℝ) (q : ℕ)
  | q6k (d sc : ℝ) (ql qh : UInt8)
  | q8_0 (d : ℝ) (q : ℤ)

/-- Scalar dequantization path across `{Q4K, Q6K, Q8_0}`. -/
def dequantScalar : QuantFormat → ℝ
  | .q4k scale minVal q => scale * (q : ℝ) - minVal
  | .q6k d sc ql qh => (d * sc) * (extractQ6kVal ql qh : ℝ)
  | .q8_0 d q => d * (q : ℝ)

/-- NEON dequantization path (using FMA `scale * q + (-minVal)` for Q4K). -/
def dequantNeon : QuantFormat → ℝ
  | .q4k scale minVal q => scale * (q : ℝ) + (-minVal)
  | .q6k d sc ql qh => d * (sc * (extractQ6kVal ql qh : ℝ))
  | .q8_0 d q => d * (q : ℝ)

private lemma lowNibble_le_15 (b : UInt8) : lowNibble b ≤ 15 := by
  unfold lowNibble
  have h : b.toNat &&& 15 < 16 := Nat.and_lt_two_pow b.toNat (n := 4) (by decide)
  omega

private lemma highNibble_le_15 (b : UInt8) : highNibble b ≤ 15 := by
  unfold highNibble
  have h : b.toNat < 256 := b.toNat_lt
  rw [Nat.shiftRight_eq_div_pow]
  omega

private lemma q4kNibble_le_15 {n : ℕ} (qs : Fin n → UInt8) (k : Fin n ⊕ Fin n) :
    q4kNibble qs k ≤ 15 := by
  cases k with
  | inl i => exact lowNibble_le_15 (qs i)
  | inr i => exact highNibble_le_15 (qs i)

private lemma or_shift4_eq_add : ∀ a : Fin 16, ∀ b : Fin 4,
    (a.val ||| (b.val <<< 4)) = a.val + 16 * b.val := by
  decide

private lemma extractQ6kU6_eq_add (ql qh : UInt8) :
    extractQ6kU6 ql qh = (ql.toNat &&& 0xF) + 16 * (qh.toNat &&& 3) ∧
    extractQ6kU6 ql qh < 64 := by
  unfold extractQ6kU6
  have hl : ql.toNat &&& 15 < 16 := Nat.and_lt_two_pow ql.toNat (n := 4) (by decide)
  have hh : qh.toNat &&& 3 < 4 := Nat.and_lt_two_pow qh.toNat (n := 2) (by decide)
  have heq : (ql.toNat &&& 0xF) ||| ((qh.toNat &&& 3) <<< 4) =
      (ql.toNat &&& 0xF) + 16 * (qh.toNat &&& 3) :=
    or_shift4_eq_add ⟨ql.toNat &&& 15, hl⟩ ⟨qh.toNat &&& 3, hh⟩
  exact ⟨heq, by rw [heq]; omega⟩

/-- `ND-INV-001` & `equations.neon_q4k_dequant`:
Every unpacked nibble (both low and high) stays in `[0, 15]`, and for `scale ≠ 0`, a block with
either (a) `minVal = 0` and a non-zero low or high nibble, or (b) any two distinct nibbles across
all `2 * n` unpacked positions under arbitrary `minVal`, produces at least one non-zero output. -/
theorem neon_q4k_dequant {n : ℕ} (scale minVal : ℝ) (hs : scale ≠ 0) (qs : Fin n → UInt8) :
    (∀ k : Fin n ⊕ Fin n, q4kNibble qs k ≤ 15) ∧
    (minVal = 0 → (∃ k : Fin n ⊕ Fin n, q4kNibble qs k ≠ 0) →
      ∃ k : Fin n ⊕ Fin n, dequantQ4kElem scale minVal (q4kNibble qs k) ≠ 0) ∧
    ((∃ k₁ k₂ : Fin n ⊕ Fin n, q4kNibble qs k₁ ≠ q4kNibble qs k₂) →
      ∃ k : Fin n ⊕ Fin n, dequantQ4kElem scale minVal (q4kNibble qs k) ≠ 0) := by
  refine ⟨fun k => q4kNibble_le_15 qs k, ?_, ?_⟩
  · rintro rfl ⟨k, hk⟩
    refine ⟨k, ?_⟩
    unfold dequantQ4kElem
    simp only [sub_zero, ne_eq, mul_eq_zero, Nat.cast_eq_zero]
    exact not_or.mpr ⟨hs, hk⟩
  · rintro ⟨k₁, k₂, hne⟩
    by_cases h1 : dequantQ4kElem scale minVal (q4kNibble qs k₁) = 0
    · refine ⟨k₂, ?_⟩
      intro h2
      unfold dequantQ4kElem at h1 h2
      have hmul : scale * (q4kNibble qs k₁ : ℝ) = scale * (q4kNibble qs k₂ : ℝ) := by linarith
      have hcast : (q4kNibble qs k₁ : ℝ) = (q4kNibble qs k₂ : ℝ) := mul_left_cancel₀ hs hmul
      exact hne (Nat.cast_injective hcast)
    · exact ⟨k₁, h1⟩

/-- `ND-INV-002` & `equations.neon_q6k_dequant`:
Q6_K 6-bit assembly `((ql & 0xF) | ((qh & 3) << 4))` has disjoint bitfields (`low4 + 16 * high2`),
fits in `[0, 63]` (no signed 8-bit wrap), shifts to `val ∈ [-32, 31]`, and produces a non-zero
output whenever `d ≠ 0`, `sc ≠ 0`, and the 6-bit code is not `32`. -/
theorem neon_q6k_dequant (ql qh : UInt8) (d sc : ℝ) :
    extractQ6kU6 ql qh = (ql.toNat &&& 0xF) + 16 * (qh.toNat &&& 3) ∧
    -32 ≤ extractQ6kVal ql qh ∧ extractQ6kVal ql qh ≤ 31 ∧
    (d ≠ 0 → sc ≠ 0 → extractQ6kU6 ql qh ≠ 32 → dequantQ6kElem d sc ql qh ≠ 0) := by
  obtain ⟨heq, hlt⟩ := extractQ6kU6_eq_add ql qh
  refine ⟨heq, ?_, ?_, ?_⟩
  · unfold extractQ6kVal; omega
  · unfold extractQ6kVal; omega
  · intro hd hsc hne
    unfold dequantQ6kElem extractQ6kVal
    have hv : (((extractQ6kU6 ql qh : ℤ) - 32 : ℤ) : ℝ) ≠ 0 :=
      Int.cast_ne_zero.mpr (by omega)
    exact mul_ne_zero (mul_ne_zero hd hsc) hv

/-- `ND-EQ-003` & `equations.neon_scalar_equivalence`:
Across all three formats `{Q4K, Q6K, Q8_0}`, NEON and scalar dequantization are algebraically
identical over `ℝ` (`|neon - scalar| = 0 < ε` for any `ε > 0`), and any bounded FMA/scalar
rounding perturbations `|neonFp - exact| ≤ δ₁`, `|scalarFp - exact| ≤ δ₂` with `δ₁ + δ₂ < ε`
satisfy `|neonFp - scalarFp| < ε`. -/
theorem neon_scalar_equivalence (fmt : QuantFormat) {ε : ℝ} (hε : 0 < ε) :
    dequantNeon fmt = dequantScalar fmt ∧
    |dequantNeon fmt - dequantScalar fmt| < ε ∧
    (∀ neonFp scalarFp δ₁ δ₂ : ℝ,
      |neonFp - dequantNeon fmt| ≤ δ₁ →
      |scalarFp - dequantScalar fmt| ≤ δ₂ →
      δ₁ + δ₂ < ε →
      |neonFp - scalarFp| < ε) := by
  have heq : dequantNeon fmt = dequantScalar fmt := by
    cases fmt <;> simp [dequantNeon, dequantScalar, sub_eq_add_neg, mul_assoc]
  refine ⟨heq, by rw [heq, sub_self, abs_zero]; exact hε, ?_⟩
  intro neonFp scalarFp δ₁ δ₂ h1 h2 hsum
  rw [heq] at h1
  have htri : |neonFp - scalarFp| ≤
      |neonFp - dequantScalar fmt| + |dequantScalar fmt - scalarFp| :=
    abs_sub_le neonFp (dequantScalar fmt) scalarFp
  rw [abs_sub_comm (dequantScalar fmt) scalarFp] at htri
  linarith

end ProvableContracts.Theorems.Quantization.NeonDequant
