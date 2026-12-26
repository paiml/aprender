/-!
# GGUF K-Quant Element and Super-Block Size Invariants
Contract: `contracts/gguf-kquant-element-size-v1.yaml` (`GKES-INV-001`, `GKES-INV-002`, `GKES-EQ-003`).
Models the 8-type `{Q4_0, Q8_0, Q2_K..Q8_K}` subset of `ggml_dtype_element_size`
(`crates/aprender-core/src/format/safetensors.rs`, included into `format::tensors`) plus
unassigned/removed GGML type IDs (`{4,5,31..33,36..38} ∪ [43, ∞)`), scaled by `256` so every
dyadic ratio `block_bytes / 256` is represented exactly in `Nat`. Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Quantization.GgufKQuantSize
inductive GgufQuant where
  | q4_0 | q8_0 | q2K | q3K | q4K | q5K | q6K | q8K
  deriving DecidableEq, Repr
def qkK : Nat := 256
def qk0 : Nat := 32
def blockElems : GgufQuant → Nat
  | .q4_0 | .q8_0 => qk0
  | .q2K | .q3K | .q4K | .q5K | .q6K | .q8K => qkK
/-- Exact `ggml-common.h` struct byte sizes from field-by-field sums. -/
def blockBytes : GgufQuant → Nat
  | .q4_0 => 2 + qk0 / 2
  | .q8_0 => 2 + qk0
  | .q2K  => 2 * 2 + qkK / 16 + qkK / 4
  | .q3K  => 2 + qkK / 4 + qkK / 8 + 12
  | .q4K  => 2 * 2 + 12 + qkK / 2
  | .q5K  => 2 * 2 + 12 + qkK / 8 + qkK / 2
  | .q6K  => qkK / 2 + qkK / 4 + qkK / 16 + 2
  | .q8K  => 4 + qkK + (qkK / 16) * 2
/-- Lookup restricted to the 8 modeled GGML codes `{2:Q4_0, 8:Q8_0, 10..15:Q2_K..Q8_K}`. -/
def kquantOrLegacyOfCode : Nat → Option GgufQuant
  | 2  => some .q4_0
  | 8  => some .q8_0
  | 10 => some .q2K
  | 11 => some .q3K
  | 12 => some .q4K
  | 13 => some .q5K
  | 14 => some .q6K
  | 15 => some .q8K
  | _  => none
/-- Exact unassigned/removed IDs of `trueno_quant::GgmlType::from_id` (35 live IDs excluded). -/
def isUnknownGgmlCode (c : Nat) : Prop :=
  c = 4 ∨ c = 5 ∨ c = 31 ∨ c = 32 ∨ c = 33 ∨ c = 36 ∨ c = 37 ∨ c = 38 ∨ 43 ≤ c
/-- Exact bytes-per-element scaled by `256` on the 8 modeled codes (`4.0` = `1024` fallback). -/
def ggmlElementSizeScaled (code : Nat) : Nat :=
  match kquantOrLegacyOfCode code with
  | none => 4 * qkK
  | some q => blockBytes q * (qkK / blockElems q)
/-- Floor byte size `floor(num_elements * (block_bytes / 256))` on modeled codes. -/
def reportedBytes (code numElems : Nat) : Nat :=
  (numElems * ggmlElementSizeScaled code) / qkK
def ceilBlocks (n b : Nat) : Nat := (n + b - 1) / b
def tensorBytes (q : GgufQuant) (n : Nat) : Nat :=
  ceilBlocks n (blockElems q) * blockBytes q
/-- `GKES-INV-001`: Exact super-block byte counts, K-quant code ratios `block_bytes/256`,
    strict K-quant ordering, sub-F32 compression, and `4.0` fallback on genuinely unknown IDs. -/
theorem kquant_block_bytes_exact :
    ggmlElementSizeScaled 10 = 84 ∧ ggmlElementSizeScaled 11 = 110 ∧
    ggmlElementSizeScaled 12 = 144 ∧ ggmlElementSizeScaled 13 = 176 ∧
    ggmlElementSizeScaled 14 = 210 ∧ ggmlElementSizeScaled 15 = 292 ∧
    blockBytes .q4_0 = 18 ∧ blockBytes .q8_0 = 34 ∧
    ggmlElementSizeScaled 10 < ggmlElementSizeScaled 11 ∧
    ggmlElementSizeScaled 11 < ggmlElementSizeScaled 12 ∧
    ggmlElementSizeScaled 12 < ggmlElementSizeScaled 13 ∧
    ggmlElementSizeScaled 13 < ggmlElementSizeScaled 14 ∧
    ggmlElementSizeScaled 14 < ggmlElementSizeScaled 15 ∧
    ggmlElementSizeScaled 15 < 4 * qkK ∧
    (∀ q : GgufQuant, blockBytes q < 4 * blockElems q) ∧
    (∀ c : Nat, isUnknownGgmlCode c → kquantOrLegacyOfCode c = none ∧ ggmlElementSizeScaled c = 4 * qkK) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, ?_, ?_⟩
  · intro q; cases q <;> decide
  · intro c hc
    have hnone : kquantOrLegacyOfCode c = none := by
      rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | hge
      all_goals try rfl
      unfold kquantOrLegacyOfCode
      split <;> first | rfl | omega
    exact ⟨hnone, by simp [ggmlElementSizeScaled, hnone]⟩
/-- `GKES-INV-002`: `Q4_K = 144/256 = 9/16` (`0.5625`) and `Q5_K = 176/256 = 11/16` (`0.6875`). -/
theorem q4k_q5k_exact_dyadic :
    blockElems .q4K = 256 ∧ ggmlElementSizeScaled 12 * 16 = 9 * qkK ∧
    blockElems .q5K = 256 ∧ ggmlElementSizeScaled 13 * 16 = 11 * qkK := by
  decide
/-- `GKES-EQ-003`: Exact reported tensor byte size for `k` full super-blocks on any modeled or
    unknown GGML code, concrete 256-elem `Q2_K = 84` and `Q8_K = 292`, plus ceiling coverage & mono. -/
theorem tensor_bytes_exact_multiple (code : Nat) (q : GgufQuant) (k n m : Nat) :
    ((kquantOrLegacyOfCode code = some q ∨ isUnknownGgmlCode code) →
      reportedBytes code (k * qkK) = k * ggmlElementSizeScaled code) ∧
    reportedBytes 10 256 = 84 ∧ reportedBytes 15 256 = 292 ∧
    tensorBytes q (k * blockElems q) = k * blockBytes q ∧
    n ≤ ceilBlocks n (blockElems q) * blockElems q ∧
    (n ≤ m → tensorBytes q n ≤ tensorBytes q m) := by
  have hb : 0 < blockElems q := by cases q <;> decide
  have hrep : reportedBytes code (k * qkK) = k * ggmlElementSizeScaled code := by
    unfold reportedBytes qkK
    have hassoc : k * 256 * ggmlElementSizeScaled code = (k * ggmlElementSizeScaled code) * 256 := by
      rw [Nat.mul_right_comm]
    rw [hassoc, Nat.mul_div_cancel _ (by decide)]
  have hceil : ceilBlocks (k * blockElems q) (blockElems q) = k := by
    unfold ceilBlocks
    have h1 : k * blockElems q + blockElems q - 1 = (blockElems q - 1) + k * blockElems q := by omega
    rw [h1, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt (by omega), Nat.zero_add]
  have hcov : n ≤ ceilBlocks n (blockElems q) * blockElems q := by
    unfold ceilBlocks
    have hdiv := Nat.div_add_mod (n + blockElems q - 1) (blockElems q)
    have hmod := Nat.mod_lt (n + blockElems q - 1) hb
    have hmul : blockElems q * ((n + blockElems q - 1) / blockElems q) =
        (n + blockElems q - 1) / blockElems q * blockElems q := Nat.mul_comm _ _
    omega
  refine ⟨fun _ => hrep, by decide, by decide, by simp [tensorBytes, hceil], hcov, ?_⟩
  intro hnm; unfold tensorBytes ceilBlocks
  exact Nat.mul_le_mul_right _ (Nat.div_le_div_right (by omega))
end ProvableContracts.Theorems.Quantization.GgufKQuantSize
