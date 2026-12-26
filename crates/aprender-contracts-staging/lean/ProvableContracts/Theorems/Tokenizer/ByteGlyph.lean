import Mathlib.Data.List.Basic

/-!
# The byte map of a byte-level vocabulary, read back

GPT-2, Qwen and the other byte-level vocabularies spell a token as one glyph per byte
(`bytes_to_unicode`). The bytes `!`..`~`, `¡`..`¬` and `®`..`ÿ` stand for themselves. The other
68 bytes get U+0100, U+0101, ... in byte order.

`byteOf` is `gpt2_unicode_to_byte` of `crates/aprender-serve/src/gguf/utils.rs`, with its five
ranges. The theorems say that it undoes the map for every byte and for every text, and that the
rule banco used before (subtract 0x100, write every other glyph as UTF-8) undoes it exactly for
the bytes below 0x7F.
-/

namespace ProvableContracts.Theorems.Tokenizer.ByteGlyph

/-- The bytes that stand for themselves. -/
def selfSpelled (b : ℕ) : Bool :=
  (0x21 ≤ b && b ≤ 0x7E) || (0xA1 ≤ b && b ≤ 0xAC) || (0xAE ≤ b && b ≤ 0xFF)

/-- `bytes_to_unicode`: the code point a byte is spelled with. A byte that does not stand for
    itself gets 0x100 plus the number of such bytes below it. -/
def glyph (b : ℕ) : ℕ :=
  if selfSpelled b then b
  else 0x100 + ((List.range b).filter (fun c => !selfSpelled c)).length

/-- `gpt2_unicode_to_byte`: the byte a code point stands for. -/
def byteOf (cp : ℕ) : Option ℕ :=
  if 0x100 ≤ cp ∧ cp ≤ 0x143 then
    let offset := cp - 0x100
    some (if offset ≤ 32 then offset
      else if offset = 33 then 0x7F
      else if offset ≤ 66 then 0x80 + (offset - 34)
      else 0xAD)
  else if cp ≤ 0xFF then some cp
  else none

/-- Every byte comes back from its glyph. -/
theorem byteOf_glyph : ∀ b < 256, byteOf (glyph b) = some b := by
  decide +kernel

/-- Two bytes never share a glyph. -/
theorem glyph_injective {a b : ℕ} (ha : a < 256) (hb : b < 256) (h : glyph a = glyph b) :
    a = b := by
  have h₁ := byteOf_glyph a ha
  rw [h, byteOf_glyph b hb] at h₁
  exact (Option.some.inj h₁).symm

/-- Every byte text comes back from its glyphs, so its UTF-8 characters do too. -/
theorem decode_encode (bytes : List ℕ) (h : ∀ b ∈ bytes, b < 256) :
    (bytes.map glyph).filterMap byteOf = bytes := by
  induction bytes with
  | nil => rfl
  | cons b rest ih =>
    rw [List.map_cons, List.filterMap_cons, byteOf_glyph b (h b List.mem_cons_self)]
    exact congrArg (b :: ·) (ih fun c hc => h c (List.mem_cons_of_mem b hc))

/-- What banco did: U+01XX gave the byte XX, any other glyph its own UTF-8 bytes (one or two,
    since no glyph lies above U+0143). -/
def bancoBefore (cp : ℕ) : List ℕ :=
  if 0x100 ≤ cp ∧ cp ≤ 0x1FF then [cp - 0x100]
  else if cp < 0x80 then [cp]
  else [0xC0 + cp / 64, 0x80 + cp % 64]

/-- That rule was right for ASCII below 0x7F and wrong for each of the other 129 bytes. -/
theorem bancoBefore_right_iff : ∀ b < 256, (bancoBefore (glyph b) = [b] ↔ b < 0x7F) := by
  decide +kernel

end ProvableContracts.Theorems.Tokenizer.ByteGlyph
