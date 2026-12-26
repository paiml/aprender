import Mathlib.Data.Nat.Notation

/-!
# The ggml tensor types: ids, names and sizes
Contract: `contracts/ggml-type-v1.yaml`.

Code: `TRAITS`, `REMOVED_IDS`, `ALL` and `GgmlType` (`from_id`, `try_from_id`, `as_str`,
`from_str_lossy`, `block_size`, `block_bytes`) in `crates/aprender-quant/src/ggml_type.rs`.

`GgmlType` is `repr(u32)` and each variant has its id as its value, so a type is modelled by its
id. That the table here and in Rust is the one of upstream ggml is not proved: a test compares the
Rust table with a file extracted from upstream.
-/

namespace ProvableContracts.Quantization.GgmlTypeIds

/-- `TRAITS` without the columns that are not needed here: name, `blck_size`, `type_size`. -/
def traits : List (String × ℕ × ℕ) :=
  [("F32", 1, 4), ("F16", 1, 2), ("Q4_0", 32, 18), ("Q4_1", 32, 20), ("Q4_2", 0, 0), ("Q4_3", 0, 0),
   ("Q5_0", 32, 22), ("Q5_1", 32, 24), ("Q8_0", 32, 34), ("Q8_1", 32, 36), ("Q2_K", 256, 84),
   ("Q3_K", 256, 110), ("Q4_K", 256, 144), ("Q5_K", 256, 176), ("Q6_K", 256, 210),
   ("Q8_K", 256, 292), ("IQ2_XXS", 256, 66), ("IQ2_XS", 256, 74), ("IQ3_XXS", 256, 98),
   ("IQ1_S", 256, 50), ("IQ4_NL", 32, 18), ("IQ3_S", 256, 110), ("IQ2_S", 256, 82),
   ("IQ4_XS", 256, 136), ("I8", 1, 1), ("I16", 1, 2), ("I32", 1, 4), ("I64", 1, 8), ("F64", 1, 8),
   ("IQ1_M", 256, 56), ("BF16", 1, 2), ("Q4_0_4_4", 0, 0), ("Q4_0_4_8", 0, 0), ("Q4_0_8_8", 0, 0),
   ("TQ1_0", 256, 54), ("TQ2_0", 256, 66), ("IQ4_NL_4_4", 0, 0), ("IQ4_NL_4_8", 0, 0),
   ("IQ4_NL_8_8", 0, 0), ("MXFP4", 32, 17), ("NVFP4", 64, 36), ("Q1_0", 128, 18), ("Q2_0", 64, 18)]

/-- The ids that `from_id_inner` maps to a type, in the order of `ALL`. -/
def liveIds : List ℕ :=
  [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
   28, 29, 30, 34, 35, 39, 40, 41, 42]

/-- `REMOVED_IDS`. -/
def removedIds : List ℕ := [4, 5, 31, 32, 33, 36, 37, 38]

/-- `GgmlType::from_id`. -/
def fromId (id : ℕ) : Option ℕ := if id ∈ liveIds then some id else none

/-- `GgmlTypeError`. -/
inductive TypeError
  | removed (id : ℕ) (name : String)
  | unknown (id : ℕ)
  deriving DecidableEq

/-- Column `name` of a row. -/
def nameOf (id : ℕ) : String := (traits.getD id ("", 0, 0)).1

/-- `GgmlType::try_from_id`. -/
def tryFromId (id : ℕ) : Except TypeError ℕ :=
  match fromId id with
  | some t => .ok t
  | none => if id < 43 then .error (.removed id (nameOf id)) else .error (.unknown id)

/-- `GgmlType::block_size`. -/
def blockSize (t : ℕ) : ℕ := (traits.getD t ("", 0, 0)).2.1

/-- `GgmlType::block_bytes`. -/
def blockBytes (t : ℕ) : ℕ := (traits.getD t ("", 0, 0)).2.2

/-- `to_ascii_lowercase`. -/
def lower (s : String) : String := String.ofList (s.toList.map Char.toLower)

/-- `GgmlType::from_str_lossy`: the first type whose name is `s`, or is `s` up to case while `s`
has no capital letter. -/
def fromStrLossy (s : String) : Option ℕ :=
  liveIds.find? fun t =>
    s == nameOf t || (lower s == lower (nameOf t) && s.toList.all fun c => !c.isUpper)

/-- GGMLT-INV-003. The removed ids are exactly those below 43 that are no type. Each is reported
as removed, with its name; an id from 43 on is reported as unknown. A live id gives its type. -/
theorem removed_id_is_told_from_unknown :
    (∀ r ∈ removedIds, fromId r = none ∧ tryFromId r = .error (.removed r (nameOf r))) ∧
    (∀ u, 43 ≤ u → fromId u = none ∧ tryFromId u = .error (.unknown u)) ∧
    (∀ i < 43, (i ∈ removedIds ↔ fromId i = none) ∧ (i ∈ removedIds ↔ i ∉ liveIds)) ∧
    (∀ i ∈ liveIds, tryFromId i = .ok i) := by
  refine ⟨?_, ?_, by decide, ?_⟩
  · intro r hr
    have h : fromId r = none ∧ r < 43 := (by decide : ∀ r ∈ removedIds, fromId r = none ∧ r < 43) r hr
    exact ⟨h.1, by simp only [tryFromId, h.1, if_pos h.2]⟩
  · intro u hu
    have h : fromId u = none := by
      refine if_neg fun hm => ?_
      have := (by decide : ∀ i ∈ liveIds, i < 43) u hm
      omega
    exact ⟨h, by simp only [tryFromId, h, if_neg (Nat.not_lt.mpr hu)]⟩
  · intro i hi
    simp only [tryFromId, fromId, if_pos hi]

/-- `SERVE_16`: the ids and names of the enum that aprender-serve had. -/
def serve16 : List (ℕ × String) :=
  [(0, "F32"), (1, "F16"), (2, "Q4_0"), (3, "Q4_1"), (6, "Q5_0"), (7, "Q5_1"), (8, "Q8_0"),
    (9, "Q8_1"), (10, "Q2_K"), (11, "Q3_K"), (12, "Q4_K"), (13, "Q5_K"), (14, "Q6_K"),
    (16, "IQ2_XXS"), (17, "IQ2_XS"), (30, "BF16")]

/-- `COMPUTE_15`: the ids, block sizes and block bytes of the enum that aprender-compute had. -/
def compute15 : List (ℕ × ℕ × ℕ) :=
  [(0, 1, 4), (1, 1, 2), (2, 32, 18), (3, 32, 20), (6, 32, 22), (7, 32, 24), (8, 32, 34),
    (9, 32, 36), (10, 256, 84), (11, 256, 110), (12, 256, 144), (13, 256, 176), (14, 256, 210),
    (15, 256, 292), (30, 1, 2)]

/-- GGMLT-EQ-004. -/
theorem old_names_and_sizes_unchanged :
    (∀ p ∈ serve16, ∃ t, fromId p.1 = some t ∧ nameOf t = p.2 ∧
      fromStrLossy p.2 = some t ∧ fromStrLossy (lower p.2) = some t) ∧
    (∀ p ∈ compute15, ∃ t, fromId p.1 = some t ∧ blockSize t = p.2.1 ∧ blockBytes t = p.2.2) := by
  have h : (∀ p ∈ serve16, fromId p.1 = some p.1 ∧ nameOf p.1 = p.2 ∧
      fromStrLossy p.2 = some p.1 ∧ fromStrLossy (lower p.2) = some p.1) ∧
      (∀ p ∈ compute15, fromId p.1 = some p.1 ∧ blockSize p.1 = p.2.1 ∧
        blockBytes p.1 = p.2.2) := by decide +kernel
  exact ⟨fun p hp => ⟨p.1, h.1 p hp⟩, fun p hp => ⟨p.1, h.2 p hp⟩⟩

end ProvableContracts.Quantization.GgmlTypeIds
