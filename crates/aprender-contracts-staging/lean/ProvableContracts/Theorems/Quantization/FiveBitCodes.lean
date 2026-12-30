import Mathlib.Data.Nat.Bitwise
import Mathlib.Data.BitVec
import Mathlib.Tactic

/-!
# Five-bit codes of a `Q5_0` or `Q5_1` block

A block stores 32 codes below 32. The low four bits of each are a nibble. The fifth bits lie
together in one 32-bit word, bit `k` for code `k`, written as four bytes, lowest first.

The decoder reads bit `k % 8` of byte `k / 8`, for one code at a time or for all 32 at once in a
vector. Both use the facts proved here: that bit is the fifth bit of code `k`, nibble and bit
together give the code back, and `code - 16` fits a signed byte.
-/

namespace ProvableContracts.Quantization.FiveBitCodes

/-- Byte `i` of a word that is written lowest byte first. -/
def byteOf (word i : ℕ) : ℕ := word / 2 ^ (8 * i) % 2 ^ 8

/-- The fifth bit of code `k` as the decoder reads it: bit `k % 8` of byte `k / 8`. -/
def fifth (word k : ℕ) : Bool := (byteOf word (k / 8)).testBit (k % 8)

/-- A code from its nibble and its fifth bit. -/
def code (nibble : ℕ) (bit : Bool) : ℕ := nibble + if bit then 16 else 0

/-- The word that a writer stores: bit `k` is the fifth bit of code `k`, for `n` codes. -/
def word (codes : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => word codes n + if (codes n).testBit 4 then 2 ^ n else 0

/-- Bit `k % 8` of byte `k / 8` is bit `k` of the word. -/
theorem fifth_eq_testBit (w k : ℕ) : fifth w k = w.testBit k := by
  have hk : k % 8 < 8 := Nat.mod_lt _ (by norm_num)
  rw [fifth, byteOf, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow]
  simp only [hk, decide_true, Bool.true_and]
  congr 1
  omega

theorem word_lt (codes : ℕ → ℕ) (n : ℕ) : word codes n < 2 ^ n := by
  induction n with
  | zero => simp [word]
  | succ n ih => rw [word, pow_succ]; split <;> omega

/-- Bit `k` of the stored word is the fifth bit of code `k`. -/
theorem word_testBit (codes : ℕ → ℕ) (n k : ℕ) (h : k < n) :
    (word codes n).testBit k = (codes k).testBit 4 := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [word]
    rcases Nat.lt_succ_iff_lt_or_eq.mp h with hk | rfl
    · split
      · rw [Nat.add_comm, Nat.testBit_two_pow_add_gt hk, ih hk]
      · rw [Nat.add_zero, ih hk]
    · split
      · next hc =>
        rw [Nat.add_comm, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow (word_lt codes k), hc]
        rfl
      · next hc =>
        rw [Nat.add_zero, Nat.testBit_lt_two_pow (word_lt codes k)]
        simpa using hc

/-- A code below 32 comes back from its nibble and its fifth bit. -/
theorem code_nibble_fifth (c : ℕ) (h : c < 32) : code (c % 16) (c.testBit 4) = c := by
  interval_cases c <;> decide

/-- **Every code comes back**: what is read for code `k` of a block is what was stored. -/
theorem decode_encode (codes : ℕ → ℕ) (k : ℕ) (hk : k < 32) (hc : codes k < 32) :
    code (codes k % 16) (fifth (word codes 32) k) = codes k := by
  rw [fifth_eq_testBit, word_testBit codes 32 k hk, code_nibble_fifth _ hc]

/-- `code - 16` in signed bytes is `code - 16`: the subtraction never wraps. -/
theorem signed_byte (c : Fin 32) :
    (BitVec.ofNat 8 c.val - BitVec.ofNat 8 16).toInt = (c.val : ℤ) - 16 := by
  revert c
  decide

/-- Setting the fifth bit with `or` is the same as adding 16, since a nibble is below 16. -/
theorem or_eq_add (nibble : Fin 16) : nibble.val ||| 16 = nibble.val + 16 := by
  revert nibble
  decide

end ProvableContracts.Quantization.FiveBitCodes
