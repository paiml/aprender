/-!
# `from_lora_double_quant` quantizes the base weight once, with the result of quantizing twice

Models `entrenar::lora::qlora::QLoRALayer::from_lora_double_quant` and `from_lora`, with
`entrenar::quant::double_quant::{quantize_4bit_double, double_quantize_scales}`. The old code
copied the weight with `to_vec`, ran `quantize_4bit` on the copy, then ran `quantize_4bit_double`
on it, which starts with a second `quantize_4bit`. The new code borrows the weight with `as_slice`,
quantizes it once, and hands a clone of the 4-bit form to the scale pass.

`quant` (`quantize_4bit`) is an arbitrary function and `α` any type with any operations: no
algebraic law is assumed, so the equality holds for `f32` as it is rounded.

A strided or reversed weight has no slice to borrow, and the new code then copies it as the old
code did, so the equality holds for every layout.

Not covered: the arithmetic inside `quantize_4bit` and the source text of the scale loop, which did
not change (the loop moved to its own function, so both sides share `scalePass` here).
-/

namespace ProvableContracts.Refinement.DoubleQuantScales

variable {α β R : Type _}

/-- A one-dimensional `ndarray` array: element `i` is at `start + i * stride` in memory. -/
structure View (α : Type _) where
  mem : Int → α
  start : Int
  stride : Int
  len : Nat

/-- `to_vec`: follows the stride. -/
def View.toVec (v : View α) : List α :=
  (List.range v.len).map fun i : Nat => v.mem (v.start + i * v.stride)

/-- `as_slice`: `None` unless the layout is standard, else `len` consecutive elements. -/
def View.asSlice (v : View α) : Option (List α) :=
  if v.stride = 1 ∨ v.len ≤ 1 then some ((List.range v.len).map fun i : Nat => v.mem (v.start + i))
  else none

/-- `Quantized4Bit`; `β` is a byte. -/
structure Quantized (α β : Type _) where
  scales : List α
  data : List β
  len : Nat

/-- `DoubleQuantized4Bit` -/
structure DoubleQuantized (α β : Type _) where
  quantizedScales : List β
  superScales : List α
  data : List β
  len : Nat
  numBlocks : Nat

/-- What the scale pass computes on one block: `superScale` is `max(..).unwrap_or(1e-8).max(1e-8)`
and `toByte s m` is `(s / m * 255).round().clamp(0, 255) as u8`. -/
structure ScaleOps (α β : Type _) where
  superScale : List α → α
  toByte : α → α → β

/-- `for sb in sb..sb + k`: push the super-scale of block `sb`, then a byte per scale. -/
def scalePass (o : ScaleOps α β) (scales : List α) : Nat → Nat → List β × List α → List β × List α
  | 0, _, out => out
  | k + 1, sb, out =>
    let first := sb * 256
    let last := min (first + 256) scales.length
    let block := (scales.drop first).take (last - first)
    let m := o.superScale block
    scalePass o scales k (sb + 1)
      (block.foldl (fun q s => q ++ [o.toByte s m]) out.1, out.2 ++ [m])

/-- The parts of `LoRALayer` that matter: the base weight, and all other fields as `rest`. -/
structure Lora (α R : Type _) where
  baseWeight : View α
  rest : R

/-- `QLoRALayer` -/
structure Qlora (α β R : Type _) where
  single : Quantized α β
  double : Option (DoubleQuantized α β)
  rest : R

/-! ## Old code -/

/-- `quantize_4bit_double` before the change: quantizes the values, then their scales. -/
def oldQuantizeDouble (quant : List α → Quantized α β) (o : ScaleOps α β) (values : List α) :
    DoubleQuantized α β :=
  let q := quant values
  let n := q.scales.length
  let out := scalePass o q.scales ((n + 255) / 256) 0 ([], [])
  { quantizedScales := out.1, superScales := out.2, data := q.data, len := q.len, numBlocks := n }

/-- `from_lora_double_quant` before the change: quantizes a copy of the weight, twice. -/
def oldFromLoraDouble (quant : List α → Quantized α β) (o : ScaleOps α β) (l : Lora α R) :
    Qlora α β R :=
  let copy := l.baseWeight.toVec
  { single := quant copy, double := some (oldQuantizeDouble quant o copy), rest := l.rest }

/-- `from_lora` before the change. -/
def oldFromLora (quant : List α → Quantized α β) (l : Lora α R) : Qlora α β R :=
  { single := quant l.baseWeight.toVec, double := none, rest := l.rest }

/-! ## New code -/

/-- `double_quantize_scales`: takes the 4-bit form, never the weights. -/
def doubleQuantizeScales (o : ScaleOps α β) (q : Quantized α β) : DoubleQuantized α β :=
  let n := q.scales.length
  let out := scalePass o q.scales ((n + 255) / 256) 0 ([], [])
  { quantizedScales := out.1, superScales := out.2, data := q.data, len := q.len, numBlocks := n }

/-- `quantize_4bit_double` after the change. -/
def newQuantizeDouble (quant : List α → Quantized α β) (o : ScaleOps α β) (values : List α) :
    DoubleQuantized α β :=
  doubleQuantizeScales o (quant values)

/-- `quantize_base`: borrows the weight, or copies it when it has no slice. -/
def quantizeBase (quant : List α → Quantized α β) (l : Lora α R) : Quantized α β :=
  match l.baseWeight.asSlice with
  | some values => quant values
  | none => quant l.baseWeight.toVec

/-- `from_lora_double_quant` after the change: one `quant`, reused. -/
def newFromLoraDouble (quant : List α → Quantized α β) (o : ScaleOps α β) (l : Lora α R) :
    Qlora α β R :=
  let q := quantizeBase quant l
  { single := q, double := some (doubleQuantizeScales o q), rest := l.rest }

/-- `from_lora` after the change. -/
def newFromLora (quant : List α → Quantized α β) (l : Lora α R) : Qlora α β R :=
  { single := quantizeBase quant l, double := none, rest := l.rest }

/-! ## Proofs -/

-- Status: proved
/-- For a contiguous array the borrow succeeds and sees the values that the copy held. -/
theorem asSlice_eq_toVec (v : View α) (h : v.stride = 1 ∨ v.len ≤ 1) :
    v.asSlice = some v.toVec := by
  simp only [View.asSlice, h, if_true, View.toVec, Option.some.injEq]
  apply List.map_congr_left
  intro i hi
  have hi : i < v.len := List.mem_range.mp hi
  rcases h with h | h
  · simp [h]
  · have : i = 0 := by omega
    simp [this]

/-- `quantize_4bit_double` was split in two; joining the halves gives it back (by definition). -/
private theorem newQuantizeDouble_eq_old (quant : List α → Quantized α β) (o : ScaleOps α β)
    (values : List α) : newQuantizeDouble quant o values = oldQuantizeDouble quant o values := rfl

-- Status: proved
/-- Borrowing or copying, `quantize_base` quantizes the values that `to_vec` gives. -/
theorem borrow_or_copy_eq_copy (quant : List α → Quantized α β) (l : Lora α R) :
    quantizeBase quant l = quant l.baseWeight.toVec := by
  unfold quantizeBase
  by_cases h : l.baseWeight.stride = 1 ∨ l.baseWeight.len ≤ 1
  · rw [asSlice_eq_toVec _ h]
  · simp only [View.asSlice, h, if_false]

-- Status: proved
/-- Quantizing once and reusing the result builds the layer that quantizing twice built. -/
theorem fromLoraDouble_eq_old (quant : List α → Quantized α β) (o : ScaleOps α β)
    (l : Lora α R) : newFromLoraDouble quant o l = oldFromLoraDouble quant o l := by
  simp only [newFromLoraDouble, borrow_or_copy_eq_copy, oldFromLoraDouble, ← newQuantizeDouble_eq_old,
    newQuantizeDouble]

-- Status: proved
/-- The same for the constructor without double quantization. -/
theorem fromLora_eq_old (quant : List α → Quantized α β) (l : Lora α R) :
    newFromLora quant l = oldFromLora quant l := by
  simp only [newFromLora, borrow_or_copy_eq_copy, oldFromLora]

#check @asSlice_eq_toVec
#check @borrow_or_copy_eq_copy
#check @fromLoraDouble_eq_old
#check @fromLora_eq_old

end ProvableContracts.Refinement.DoubleQuantScales
