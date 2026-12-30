import Mathlib.Data.Nat.ModEq
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Matrices in the K-quant formats: rows padded to whole super-blocks

A K-quant block holds `S = 256` values. `quantize_q4_k_matrix` and its `Q5_K` and `Q6_K` siblings
(`crates/aprender-quant/src/quantize.rs`) give every row of an `R × C` matrix its own
`⌈C / S⌉` blocks and fill the last one with zeros. `dequantize_k_matrix`
(`crates/aprender-core/src/format/gguf/dequant.rs`) decodes row by row and drops the padding.

The broken variant wrote and read the matrix as one run of `R * C` values. The two agree exactly
when `S` divides `C`; `padded_eq_run_iff` says so, and names the first row that goes wrong: row 1.
-/

namespace ProvableContracts.Quantization.PaddedRows

variable {α : Type*}

/-- Blocks of one row: `cols.div_ceil(256)`. -/
def rowBlocks (S C : ℕ) : ℕ := (C + S - 1) / S

/-- Where value `(r, c)` lies among the values of all blocks, with padded rows. -/
def paddedPos (S C r c : ℕ) : ℕ := r * (rowBlocks S C * S) + c

/-- Where it lies when the matrix is one run. -/
def runPos (C r c : ℕ) : ℕ := r * C + c

/-- The values the writer hands to the block quantizer: the row, then zeros. -/
def write (S C : ℕ) (zero : α) (x : ℕ → ℕ → α) (p : ℕ) : α :=
  if p % (rowBlocks S C * S) < C then x (p / (rowBlocks S C * S)) (p % (rowBlocks S C * S))
  else zero

/-- A padded row is long enough for its values. -/
theorem le_rowWidth {S : ℕ} (hS : 0 < S) (C : ℕ) : C ≤ rowBlocks S C * S := by
  have h := Nat.div_add_mod (C + S - 1) S
  have hm := Nat.mod_lt (C + S - 1) hS
  have hc : rowBlocks S C * S = S * ((C + S - 1) / S) := Nat.mul_comm _ _
  omega

/-- The padding is shorter than one block. -/
theorem rowWidth_lt {S : ℕ} (hS : 0 < S) (C : ℕ) : rowBlocks S C * S < C + S := by
  have h := Nat.div_mul_le_self (C + S - 1) S
  unfold rowBlocks
  omega

-- Status: proved
/-- **Reading row by row returns the matrix.** For every column `c < C`, the value at the padded
position of `(r, c)` is `x r c`, whatever the padding is filled with. -/
theorem padded_roundtrip {S C : ℕ} (hS : 0 < S) (zero : α) (x : ℕ → ℕ → α) (r c : ℕ) (hc : c < C) :
    write S C zero x (paddedPos S C r c) = x r c := by
  have hw := lt_of_lt_of_le hc (le_rowWidth hS C)
  have hpos : 0 < rowBlocks S C * S := by omega
  have hm : (r * (rowBlocks S C * S) + c) % (rowBlocks S C * S) = c := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hw]
  have hd : (r * (rowBlocks S C * S) + c) / (rowBlocks S C * S) = r := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hw, Nat.add_zero]
  simp only [write, paddedPos, hm, hd, if_pos hc]

-- Status: proved
/-- **A block belongs to one row.** Value `(r, c)` lies in block `r * B + c / S` with
`c / S < B`, so the blocks of row `r` are `r * B, …, r * B + B - 1`. This is why a reader may take
`B` blocks at a time, and why rows can be quantized in parallel. -/
theorem block_of_value {S C : ℕ} (hS : 0 < S) (r c : ℕ) (hc : c < C) :
    paddedPos S C r c / S = r * rowBlocks S C + c / S ∧ c / S < rowBlocks S C := by
  refine ⟨?_, ?_⟩
  · have : r * (rowBlocks S C * S) + c = S * (r * rowBlocks S C) + c := by ring
    rw [paddedPos, this, Nat.mul_add_div hS]
  · exact (Nat.div_lt_iff_lt_mul hS).mpr (lt_of_lt_of_le hc (le_rowWidth hS C))

/-- Row width with and without padding are equal exactly for whole blocks. -/
theorem rowWidth_eq_iff {S : ℕ} (hS : 0 < S) (C : ℕ) : rowBlocks S C * S = C ↔ S ∣ C := by
  constructor
  · exact fun h => ⟨rowBlocks S C, by rw [Nat.mul_comm]; exact h.symm⟩
  · rintro ⟨q, rfl⟩
    have h1 := le_rowWidth hS (S * q)
    have h2 := rowWidth_lt hS (S * q)
    have h3 : S * q + S = (q + 1) * S := by ring
    have h4 : rowBlocks S (S * q) < q + 1 := Nat.lt_of_mul_lt_mul_right (h3 ▸ h2)
    have h5 : q * S ≤ rowBlocks S (S * q) * S := by rw [Nat.mul_comm q S]; exact h1
    have h6 : q ≤ rowBlocks S (S * q) := Nat.le_of_mul_le_mul_right h5 hS
    have h7 : rowBlocks S (S * q) = q := by omega
    rw [h7, Nat.mul_comm]

-- Status: proved
/-- **When one run is wrong.** In every row after the first, the padded position and the position
in one run agree exactly if the row width is a multiple of the block size. For any other width a
reader that takes the blocks as one run finds the values of row 1 onwards in the wrong place. -/
theorem padded_eq_run_iff {S : ℕ} (hS : 0 < S) (C : ℕ) {r : ℕ} (hr : 0 < r) (c : ℕ) :
    paddedPos S C r c = runPos C r c ↔ S ∣ C := by
  rw [← rowWidth_eq_iff hS C]
  unfold paddedPos runPos
  constructor
  · intro h
    exact Nat.eq_of_mul_eq_mul_left hr (by omega)
  · intro h
    rw [h]

-- Status: proved
/-- **The size tells the layout.** One run never needs more blocks than padded rows do, so data
smaller than the padded size cannot have padded rows. -/
theorem run_blocks_le_padded {S : ℕ} (hS : 0 < S) (R C : ℕ) :
    rowBlocks S (R * C) ≤ R * rowBlocks S C := by
  have h1 : R * C ≤ R * rowBlocks S C * S := by
    calc R * C ≤ R * (rowBlocks S C * S) := Nat.mul_le_mul_left R (le_rowWidth hS C)
      _ = R * rowBlocks S C * S := by ring
  have h2 := rowWidth_lt hS (R * C)
  have h3 : rowBlocks S (R * C) * S < (R * rowBlocks S C + 1) * S := by
    have : (R * rowBlocks S C + 1) * S = R * rowBlocks S C * S + S := by ring
    omega
  exact Nat.lt_succ_iff.mp (Nat.lt_of_mul_lt_mul_right h3)

/-- The matrix of the Rust test, 5 rows of 300 values: 10 blocks with padded rows, 6 as one run,
and value `(1, 0)` at 512 instead of 300. -/
theorem five_by_three_hundred :
    5 * rowBlocks 256 300 = 10 ∧ rowBlocks 256 (5 * 300) = 6 ∧
      paddedPos 256 300 1 0 = 512 ∧ runPos 300 1 0 = 300 := by
  decide

end ProvableContracts.Quantization.PaddedRows
