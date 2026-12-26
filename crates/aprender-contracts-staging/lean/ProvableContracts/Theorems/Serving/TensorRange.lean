import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# The byte range of a GGUF tensor

Models `tensor_range` and the offset sum of `GGUFModel::get_tensor_f32` in
`crates/aprender-serve/src/gguf/metadata.rs`. `W` is `usize::MAX + 1`. All sizes and offsets come from
the file, so any of them may be wrong. A Rust `usize` is a natural number below `W`; `checked_mul`
and `checked_add` give `none` where the true result is not below `W`.
-/

namespace ProvableContracts.Serving.TensorRange

/-- `usize::checked_mul` -/
def checkedMul (W a b : ℕ) : Option ℕ := if a * b < W then some (a * b) else none

/-- `usize::checked_add` -/
def checkedAdd (W a b : ℕ) : Option ℕ := if a + b < W then some (a + b) else none

/-- `usize::div_ceil` -/
def divCeil (a b : ℕ) : ℕ := if a % b = 0 then a / b else a / b + 1

/-- `tensor_range`, the range as its start and end. -/
def tensorRange (W offset size blockValues blockBytes fileLen : ℕ) : Option (ℕ × ℕ) := do
  let bytes ← checkedMul W (divCeil size blockValues) blockBytes
  let last ← checkedAdd W bytes offset
  if last ≤ fileLen then some (offset, last) else none

/-- `get_tensor_f32`: the offset in the data section is added to its start first. -/
def namedRange (W start offset size blockValues blockBytes fileLen : ℕ) : Option (ℕ × ℕ) := do
  tensorRange W (← checkedAdd W start offset) size blockValues blockBytes fileLen

/-- The range before December 2026, in a release build: the product wraps, the sum is checked. -/
def wrappedRange (W offset size blockValues blockBytes fileLen : ℕ) : Option (ℕ × ℕ) := do
  let last ← checkedAdd W offset (divCeil size blockValues * blockBytes % W)
  if last ≤ fileLen then some (offset, last) else none

-- Status: proved
/-- **A range is given exactly if the true bytes lie in the file.** No size and no offset that a file
can claim makes the arithmetic wrap into a wrong range. The bytes are counted without a bound. -/
theorem range_iff_true_bytes_in_file (W offset size blockValues blockBytes fileLen : ℕ)
    (hf : fileLen < W) (r : ℕ × ℕ) :
    tensorRange W offset size blockValues blockBytes fileLen = some r ↔
      r = (offset, offset + divCeil size blockValues * blockBytes) ∧
        offset + divCeil size blockValues * blockBytes ≤ fileLen := by
  unfold tensorRange checkedMul checkedAdd
  generalize divCeil size blockValues * blockBytes = n
  rw [Nat.add_comm offset n]
  by_cases h3 : n + offset ≤ fileLen
  · have h1 : n < W := by omega
    have h2 : n + offset < W := by omega
    simp [h1, h2, h3, eq_comm]
  · by_cases h1 : n < W <;> by_cases h2 : n + offset < W <;> simp [h1, h2, h3]

-- Status: proved
/-- **The same with the start of the data section.** -/
theorem named_range_iff_true_bytes_in_file
    (W start offset size blockValues blockBytes fileLen : ℕ) (hf : fileLen < W) (r : ℕ × ℕ) :
    namedRange W start offset size blockValues blockBytes fileLen = some r ↔
      r = (start + offset, start + offset + divCeil size blockValues * blockBytes) ∧
        start + offset + divCeil size blockValues * blockBytes ≤ fileLen := by
  unfold namedRange checkedAdd
  by_cases h : start + offset < W
  · simpa [h] using range_iff_true_bytes_in_file W (start + offset) size blockValues blockBytes
      fileLen hf r
  · simp [h]; omega

-- Status: proved
/-- **The range holds all values.** The blocks of the range hold at least `size` values, and one
block fewer would not. -/
theorem range_holds_all_values (size : ℕ) {blockValues : ℕ} (hb : 0 < blockValues) :
    size ≤ divCeil size blockValues * blockValues ∧
      divCeil size blockValues * blockValues < size + blockValues := by
  have h := Nat.div_add_mod size blockValues
  have hlt := Nat.mod_lt size hb
  unfold divCeil
  split
  · constructor <;> nlinarith
  · constructor <;> nlinarith [Nat.pos_of_ne_zero (by assumption)]

-- Status: proved
/-- **The old code accepted a tensor that is not there.** `2^62` values of 4 bytes in a file of 64
bytes: the product wraps to zero, so the old code gave the empty range. The new code gives none. -/
theorem wrapped_product_accepts_missing_bytes :
    wrappedRange (2 ^ 64) 0 (2 ^ 62) 1 4 64 = some (0, 0) ∧
      tensorRange (2 ^ 64) 0 (2 ^ 62) 1 4 64 = none := by
  constructor <;> decide +kernel

end ProvableContracts.Serving.TensorRange
