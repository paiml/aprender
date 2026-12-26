import Mathlib.Data.Rat.Defs
import Mathlib.Data.Nat.Notation

/-!
# Decoding `Q3_K` super-blocks
Contract: `contracts/q3k-dequant-v1.yaml`.

Code: `dequantize_q3_k`, `q3_k_scales` and `q3_k_super_block` in
`crates/aprender-serve/src/quantize/dequant_q4k.rs`, `dequantize_blocks` in
`crates/aprender-serve/src/quantize/dequant.rs`, and `GGUFModel::get_tensor_f32`, `dequantize_at`
and `dequant_kernel` in `crates/aprender-serve/src/gguf/metadata.rs`.

A byte is a natural number. The last step, from the bits of `d`, the scale and the 3-bit value to a
float, is a parameter `finish`, so what does not depend on numbers holds for floats too. For the
hand-computed values it is the exact product, over the rationals.
-/

namespace ProvableContracts.Quantization.Q3kSuperBlock

/-- The errors that matter here. -/
inductive DecodeError
  | invalidShape
  | tensorNotFound
  | outOfFile
  | unsupportedType (qtype : ℕ)
  deriving DecidableEq

/-- `u32::from_le_bytes` of the bytes from `i` on. -/
def word (b : ℕ → ℕ) (i : ℕ) : ℕ :=
  b i + 2 ^ 8 * b (i + 1) + 2 ^ 16 * b (i + 2) + 2 ^ 24 * b (i + 3)

/-- The four words that `q3_k_scales` leaves in `aux`. -/
def scaleWords (b : ℕ → ℕ) : List ℕ :=
  let m1 := 0x03030303
  let m2 := 0x0f0f0f0f
  let a0 := word b 96
  let a1 := word b 100
  let tmp := word b 104
  [(a0 &&& m2) ||| ((tmp &&& m1) <<< 4), (a1 &&& m2) ||| (((tmp >>> 2) &&& m1) <<< 4),
    ((a0 >>> 4) &&& m2) ||| (((tmp >>> 4) &&& m1) <<< 4),
    ((a1 >>> 4) &&& m2) ||| (((tmp >>> 6) &&& m1) <<< 4)]

/-- `scales[g]`: byte `g % 4` of word `g / 4`. -/
def scale (b : ℕ → ℕ) (g : ℕ) : ℕ := (scaleWords b).getD (g / 4) 0 >>> (8 * (g % 4)) % 256

/-- `low - high` for value `i` of group `g`: two bits of `qs`, and one bit of `hmask`. -/
def quant (b : ℕ → ℕ) (g i : ℕ) : ℤ :=
  let blk := g / 2
  let lane := g % 2
  let low := (b (32 + 16 * (blk / 4 * 2 + lane) + i) >>> (blk % 4 * 2)) &&& 3
  let high : ℤ := if b (16 * lane + i) &&& 2 ^ blk = 0 then 4 else 0
  low - high

/-- `q3_k_super_block`: 16 groups of 16 values. -/
def superBlock {α : Type} (finish : ℕ → ℤ → ℤ → α) (b : ℕ → ℕ) : List α :=
  (List.range 16).flatMap fun g => (List.range 16).map fun i =>
    finish (b 108 + 2 ^ 8 * b 109) (scale b g - 32) (quant b g i)

/-- `dequantize_blocks`: every whole block of 110 bytes, in order. -/
def decodeBlocks {α : Type} (finish : ℕ → ℤ → ℤ → α) (data : List ℕ) : List α :=
  (List.range (data.length / 110)).flatMap fun s =>
    superBlock finish fun i => data.getD (110 * s + i) 0

/-- `dequantize_q3_k`. -/
def dequantizeQ3K {α : Type} (finish : ℕ → ℤ → ℤ → α) (data : List ℕ) :
    Except DecodeError (List α) :=
  if data.length % 110 ≠ 0 then .error .invalidShape else .ok (decodeBlocks finish data)

/-! ## `get_tensor_f32` -/

/-- An entry of `tensors`; `size` is the product of its dimensions. -/
structure TensorInfo where
  name : String
  qtype : ℕ
  offset : ℕ
  size : ℕ

/-- `dequant_kernel`: values per block, bytes per block, decoder. `other` are the arms of the other
types, or nothing for a type without an arm. -/
def dequantKernel {α : Type} (finish : ℕ → ℤ → ℤ → α)
    (other : ℕ → Option (ℕ × ℕ × (List ℕ → Except DecodeError (List α)))) (qtype : ℕ) :
    Except DecodeError (ℕ × ℕ × (List ℕ → Except DecodeError (List α))) :=
  if qtype = 11 then .ok (256, 110, dequantizeQ3K finish)
  else match other qtype with
    | some k => .ok k
    | none => .error (.unsupportedType qtype)

/-- `dequantize_at`: find the decoder, cut out whole blocks, decode, keep `size` values. -/
def dequantizeAt {α : Type} (finish : ℕ → ℤ → ℤ → α)
    (other : ℕ → Option (ℕ × ℕ × (List ℕ → Except DecodeError (List α))))
    (qtype : ℕ) (file : List ℕ) (offset size : ℕ) : Except DecodeError (List α) := do
  let k ← dequantKernel finish other qtype
  let bytes := (size + k.1 - 1) / k.1 * k.2.1
  if offset + bytes ≤ file.length then
    let values ← k.2.2 ((file.drop offset).take bytes)
    return values.take size
  else throw .outOfFile

/-- `get_tensor_f32`. -/
def getTensor {α : Type} (finish : ℕ → ℤ → ℤ → α)
    (other : ℕ → Option (ℕ × ℕ × (List ℕ → Except DecodeError (List α))))
    (tensors : List TensorInfo) (start : ℕ) (file : List ℕ) (name : String) :
    Except DecodeError (List α) :=
  match tensors.find? fun t => t.name == name with
  | some t => dequantizeAt finish other t.qtype file (start + t.offset) t.size
  | none => .error .tensorNotFound

/-! ## The promises -/

/-- QD-INV-001. A length that is not a multiple of 110 is refused, and only such a length. For any
float step. -/
theorem partial_block_is_refused {α : Type} (finish : ℕ → ℤ → ℤ → α) (data : List ℕ) :
    (data.length % 110 ≠ 0 → dequantizeQ3K finish data = .error .invalidShape) ∧
    (data.length % 110 = 0 → dequantizeQ3K finish data = .ok (decodeBlocks finish data)) :=
  ⟨fun h => if_pos h, fun h => if_neg (not_not.mpr h)⟩

theorem superBlock_length {α : Type} (finish : ℕ → ℤ → ℤ → α) (b : ℕ → ℕ) :
    (superBlock finish b).length = 256 := by
  simp [superBlock, List.length_flatMap, List.map_const']

/-- QD-INV-002. For any float step. -/
theorem whole_blocks_give_256_each {α : Type} (finish : ℕ → ℤ → ℤ → α) (data : List ℕ)
    (h : data.length % 110 = 0) :
    ∃ out, dequantizeQ3K finish data = .ok out ∧ out.length = data.length / 110 * 256 := by
  refine ⟨_, (partial_block_is_refused finish data).2 h, ?_⟩
  simp [decodeBlocks, List.length_flatMap, superBlock_length, List.map_const']

/-- The value of the bits of a finite half-precision number. -/
def halfValue (bits : ℕ) : ℚ :=
  let sign : ℚ := if bits / 2 ^ 15 % 2 = 0 then 1 else -1
  let e := bits / 2 ^ 10 % 32
  let m : ℚ := (bits % 2 ^ 10 : ℕ)
  if e = 0 then sign * m / 2 ^ 24 else sign * (2 ^ 10 + m) * 2 ^ e / 2 ^ 25

/-- `d * (scale - 32) * q`, without rounding. -/
def exactProduct (bits : ℕ) (s q : ℤ) : ℚ := halfValue bits * s * q

/-- The canonical block: `hmask` all set but byte 2, `qs[0] = 1`, the two scale bytes that give
scale 33, and `d = 2.0`, which is 0x4000. -/
def canonicalBlock : List ℕ :=
  [255, 255, 0] ++ List.replicate 29 255 ++ [1] ++ List.replicate 63 0 ++
    [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0] ++ [0x00, 0x40]

/-- QD-INV-003. The block is one block with `d = 2` and a first scale of 33, and its first three
values are 2, 0 and -8. -/
theorem canonical_block_values :
    canonicalBlock.length = 110 ∧ halfValue 0x4000 = 2 ∧
    scale (fun i => canonicalBlock.getD i 0) 0 = 33 ∧
    ∃ out, dequantizeQ3K exactProduct canonicalBlock = .ok out ∧
      out[0]? = some (2 : ℚ) ∧ out[1]? = some (0 : ℚ) ∧ out[2]? = some (-8 : ℚ) := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, decodeBlocks exactProduct
    canonicalBlock, (partial_block_is_refused _ _).2 (by decide +kernel), ?_⟩
  decide +kernel

/-- QD-CLS-004. For a tensor of type 11, whatever the arms of the other types are: no input gives
the error of an unsupported type, and if the file holds the bytes of the tensor, the result is what
`dequantize_q3_k` gives for these bytes, cut to the size of the tensor. -/
theorem type_11_reaches_the_decoder {α : Type} (finish : ℕ → ℤ → ℤ → α)
    (other : ℕ → Option (ℕ × ℕ × (List ℕ → Except DecodeError (List α))))
    (tensors : List TensorInfo) (start : ℕ) (file : List ℕ) (name : String) (t : TensorInfo)
    (ht : tensors.find? (fun t => t.name == name) = some t) (hq : t.qtype = 11) :
    let bytes := (t.size + 255) / 256 * 110
    let data := (file.drop (start + t.offset)).take bytes
    (∀ q, getTensor finish other tensors start file name ≠ .error (.unsupportedType q)) ∧
    (start + t.offset + bytes ≤ file.length →
      dequantizeQ3K finish data = .ok (decodeBlocks finish data) ∧
      getTensor finish other tensors start file name =
        .ok ((decodeBlocks finish data).take t.size) ∧
      ((decodeBlocks finish data).take t.size).length = t.size) := by
  intro bytes data
  have e : getTensor finish other tensors start file name =
      if start + t.offset + bytes ≤ file.length then
        (dequantizeQ3K finish data).map (List.take t.size) else .error .outOfFile := by
    simp only [getTensor, ht, hq, dequantizeAt, dequantKernel, if_true]
    show (if start + t.offset + bytes ≤ file.length then _ else _) = _
    split
    · show (dequantizeQ3K finish data >>= fun v => pure (v.take t.size)) = _
      cases dequantizeQ3K finish data <;> rfl
    · rfl
  have hfit : start + t.offset + bytes ≤ file.length → data.length = bytes := by
    intro h
    simp only [data, List.length_take, List.length_drop]
    omega
  have hok : start + t.offset + bytes ≤ file.length →
      dequantizeQ3K finish data = .ok (decodeBlocks finish data) := by
    intro h
    exact (partial_block_is_refused finish data).2 (by
      rw [hfit h]; exact Nat.mul_mod_left _ _)
  refine ⟨fun q => ?_, fun h => ⟨hok h, ?_, ?_⟩⟩
  · rw [e]
    split
    · rename_i h
      rw [hok h]
      intro hc
      cases hc
    · intro hc
      cases hc
  · rw [e, if_pos h, hok h]
    rfl
  · have hl : (decodeBlocks finish data).length = data.length / 110 * 256 := by
      simp [decodeBlocks, List.length_flatMap, superBlock_length, List.map_const']
    rw [List.length_take, hl, hfit h]
    simp only [bytes]
    omega

end ProvableContracts.Quantization.Q3kSuperBlock
