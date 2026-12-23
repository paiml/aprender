import Mathlib.Tactic.NormNum

/-!
# Stored Quantized Byte Range

Models the clamped integer values before the `as i8` cast in `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`), which asserts `bits` in `2..=8`
(symmetric) or `1..=8` (asymmetric).

All statements below are about mathematical integers `ℤ` and naturals `ℕ`, not IEEE 754 `f32`
arithmetic; the rounded value is modeled as an arbitrary integer `r`.
-/

namespace ProvableContracts.Autograd

private lemma pow2_pos : ∀ k : ℕ, (1 : ℤ) ≤ (2 : ℤ) ^ k
  | 0 => by norm_num
  | k + 1 => by
    have ih := pow2_pos k
    rw [pow_succ' 2 k]
    omega

private lemma pow2_le : ∀ a b : ℕ, a ≤ b → (2 : ℤ) ^ a ≤ (2 : ℤ) ^ b
  | a, 0, h => by
    have ha : a = 0 := by omega
    subst ha
    exact le_rfl
  | a, b + 1, h => by
    by_cases hab : a = b + 1
    · subst hab
      exact le_rfl
    · have ih := pow2_le a b (by omega)
      have hpos := pow2_pos b
      rw [pow_succ' 2 b]
      omega

private lemma clamp_mem (lo hi r : ℤ) (h : lo ≤ hi) :
    lo ≤ max lo (min hi r) ∧ max lo (min hi r) ≤ hi :=
  ⟨le_max_left lo (min hi r), max_le h (min_le_left hi r)⟩

/-- Symmetric quantized integer clamped to `[-2^(bits - 1), 2^(bits - 1) - 1]` before the
`i8` cast in `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`). Exact `ℤ`/`ℕ`, not `f32`. -/
def storedSym (bits : ℕ) (r : ℤ) : ℤ :=
  let qmax : ℤ := (2 : ℤ) ^ (bits - 1) - 1
  let qmin : ℤ := -qmax - 1
  max qmin (min qmax r)

/-- Asymmetric quantized integer clamped to `[0, 2^bits - 1]` and shifted by `-128` before the
`i8` cast in `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`). Exact `ℤ`/`ℕ`, not `f32`. -/
def storedAsym (bits : ℕ) (r : ℤ) : ℤ :=
  let qmax : ℤ := (2 : ℤ) ^ bits - 1
  max 0 (min qmax r) - 128

/-- Symmetric quantized values fit in `i8` (`[-128, 127]`) for `bits ≤ 8` (exact `ℤ`/`ℕ`, not
`f32`), modeling `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`).
- `h8 : bits ≤ 8`: upper bit-width bound; `quantize_with_params` asserts `bits` in `2..=8` and
  panics outside it (without the assert, `bits > 8` exceeds `127` and saturates on `as i8`).
- `2 ≤ bits` is omitted because the integer proof does not need it (with `ℕ` subtraction,
  `bits ≤ 1` yields `[-1, 0] ⊆ [-128, 127]`; in Rust `bits = 0` underflows `bits - 1` and
  `bits = 1` gives `qmax_signed = 0`). -/
theorem storedSym_mem (bits : ℕ) (r : ℤ) (h8 : bits ≤ 8) :
    -128 ≤ storedSym bits r ∧ storedSym bits r ≤ 127 := by
  have h1 : (1 : ℤ) ≤ (2 : ℤ) ^ (bits - 1) := pow2_pos (bits - 1)
  have h2 : (2 : ℤ) ^ (bits - 1) ≤ (2 : ℤ) ^ 7 := pow2_le (bits - 1) 7 (by omega)
  have h128 : (2 : ℤ) ^ 7 = 128 := by norm_num
  have ⟨hlo, hhi⟩ : -((2 : ℤ) ^ (bits - 1) - 1) - 1 ≤ storedSym bits r ∧
      storedSym bits r ≤ (2 : ℤ) ^ (bits - 1) - 1 :=
    clamp_mem (-((2 : ℤ) ^ (bits - 1) - 1) - 1) ((2 : ℤ) ^ (bits - 1) - 1) r (by omega)
  have hdef : storedSym bits r = max (-((2 : ℤ) ^ (bits - 1) - 1) - 1)
      (min ((2 : ℤ) ^ (bits - 1) - 1) r) := rfl
  exact ⟨by omega, by omega⟩

example : -128 ≤ storedSym 8 200 ∧ storedSym 8 200 ≤ 127 :=
  storedSym_mem 8 200 (by norm_num)

/-- Asymmetric shifted values fit in `i8` (`[-128, 127]`) for `bits ≤ 8` (exact `ℤ`/`ℕ`, not
`f32`), modeling `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`).
- `h8 : bits ≤ 8`: upper bit-width bound; `quantize_with_params` asserts `bits` in `1..=8` and
  panics outside it (without the assert, `bits > 8` exceeds `127` and wraps on `as i8`).
- `1 ≤ bits` is omitted because the integer proof does not need it (`bits = 0` clamps `q` to
  `0` and yields `-128 ∈ [-128, 127]`). -/
theorem storedAsym_mem (bits : ℕ) (r : ℤ) (h8 : bits ≤ 8) :
    -128 ≤ storedAsym bits r ∧ storedAsym bits r ≤ 127 := by
  have h1 : (1 : ℤ) ≤ (2 : ℤ) ^ bits := pow2_pos bits
  have h2 : (2 : ℤ) ^ bits ≤ (2 : ℤ) ^ 8 := pow2_le bits 8 h8
  have h256 : (2 : ℤ) ^ 8 = 256 := by norm_num
  have ⟨hlo, hhi⟩ : 0 ≤ max 0 (min ((2 : ℤ) ^ bits - 1) r) ∧
      max 0 (min ((2 : ℤ) ^ bits - 1) r) ≤ (2 : ℤ) ^ bits - 1 :=
    clamp_mem 0 ((2 : ℤ) ^ bits - 1) r (by omega)
  have hdef : storedAsym bits r = max 0 (min ((2 : ℤ) ^ bits - 1) r) - 128 := rfl
  exact ⟨by omega, by omega⟩

example : -128 ≤ storedAsym 8 300 ∧ storedAsym 8 300 ≤ 127 :=
  storedAsym_mem 8 300 (by norm_num)

/-- At `bits = 9`, symmetric quantization in `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`) leaves `i8` above `127` (exact
`ℤ`, not `f32`), which is why `quantize_with_params` rejects `bits > 8`. -/
theorem storedSym_wide_leaves : ∃ r : ℤ, 127 < storedSym 9 r := by
  refine ⟨128, ?_⟩
  change 127 < max (-((2 : ℤ) ^ 8 - 1) - 1) (min ((2 : ℤ) ^ 8 - 1) 128)
  rw [show (2 : ℤ) ^ 8 - 1 = 255 by norm_num]
  decide

/-- At `bits = 9`, asymmetric shifted quantization in `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`) leaves `i8` above `127` (exact
`ℤ`, not `f32`), so `(q as i32 - 128) as i8` wraps unless `bits ≤ 8` is enforced. -/
theorem storedAsym_wide_leaves : ∃ r : ℤ, 127 < storedAsym 9 r := by
  refine ⟨256, ?_⟩
  change 127 < max 0 (min ((2 : ℤ) ^ 9 - 1) 256) - 128
  rw [show (2 : ℤ) ^ 9 - 1 = 511 by norm_num]
  decide

end ProvableContracts.Autograd
