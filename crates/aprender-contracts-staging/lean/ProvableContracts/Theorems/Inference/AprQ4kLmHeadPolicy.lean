/-!
# APR Q4K GPU LM-Head Fail-Closed Policy (#9862 / #9885)
Contract: `contracts/apr-load-fail-closed-config-v1.yaml` (`ALFCC-INV-003`,
`crates/aprender-serve/src/gpu/adapters/apr_q4k_lmhead.rs` and `apr_q4k.rs`).
Proves exact branch outputs for all 6 branches of `validate_apr_q4k_lm_head` (including
that quantized `lm_head` never falls back to tied embeddings), `upload_f32_tensor` skip,
and 4-way `forward_apr_q4k_lm_head` dispatch guard. Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Inference.AprQ4kLmHeadPolicy
inductive LmHeadPolicy where
  | quantizedLmHead
  | tiedEmbeddings
  deriving DecidableEq, Repr
inductive LmHeadPresence where
  | absent
  | empty (tieWordEmbeddings : Option Bool)
  | present (isQuantized : Bool) (matchesEmbedding : Bool)
  deriving DecidableEq, Repr
def validateAprQ4kLmHead : LmHeadPresence → Option LmHeadPolicy
  | .absent => some .tiedEmbeddings
  | .empty (some false) => none
  | .empty _ => some .tiedEmbeddings
  | .present true _ => some .quantizedLmHead
  | .present false true => some .tiedEmbeddings
  | .present false false => none
def shouldSkipF32Upload (policy : LmHeadPolicy) (isLmHeadName floatsEmpty : Bool) : Bool :=
  floatsEmpty || (policy == .tiedEmbeddings && isLmHeadName)
def hasNonQuantizedLmHead (f32Lm f16Lm f32Out f16Out : Bool) : Bool :=
  f32Lm || f16Lm || f32Out || f16Out
inductive ForwardLmHeadAction where
  | quantizedLmHeadGemv | refusedUntiedNonQuantized | quantizedEmbeddingGemv | cpuF32EmbeddingMatmul
  deriving DecidableEq, Repr
def dispatchForwardLmHead (qLm f32Lm f16Lm f32Out f16Out qEmb : Bool) : ForwardLmHeadAction :=
  if qLm then .quantizedLmHeadGemv
  else if hasNonQuantizedLmHead f32Lm f16Lm f32Out f16Out then .refusedUntiedNonQuantized
  else if qEmb then .quantizedEmbeddingGemv
  else .cpuF32EmbeddingMatmul
theorem validate_lmhead_exact_dispatch (p : LmHeadPresence) :
    (validateAprQ4kLmHead p = some .quantizedLmHead ↔ ∃ m, p = .present true m) ∧
    (validateAprQ4kLmHead p = some .tiedEmbeddings ↔
      p = .absent ∨ p = .empty none ∨ p = .empty (some true) ∨ p = .present false true) ∧
    (validateAprQ4kLmHead p = none ↔ p = .present false false ∨ p = .empty (some false)) := by
  cases p with
  | absent => simp [validateAprQ4kLmHead]
  | empty t => cases t with | none => simp [validateAprQ4kLmHead] | some b => cases b <;> simp [validateAprQ4kLmHead]
  | present q m => cases q <;> cases m <;> simp [validateAprQ4kLmHead]
theorem tied_skips_f32_lmhead_upload (floatsEmpty : Bool) :
    shouldSkipF32Upload .tiedEmbeddings true floatsEmpty = true := by
  cases floatsEmpty <;> rfl
theorem forward_uses_embedding_iff_no_lmhead (qLm f32Lm f16Lm f32Out f16Out qEmb : Bool) :
    (dispatchForwardLmHead qLm f32Lm f16Lm f32Out f16Out qEmb = .quantizedEmbeddingGemv ∨
      dispatchForwardLmHead qLm f32Lm f16Lm f32Out f16Out qEmb = .cpuF32EmbeddingMatmul) ↔
    qLm = false ∧ f32Lm = false ∧ f16Lm = false ∧ f32Out = false ∧ f16Out = false := by
  cases qLm <;> cases f32Lm <;> cases f16Lm <;> cases f32Out <;> cases f16Out <;> cases qEmb <;>
    simp [dispatchForwardLmHead, hasNonQuantizedLmHead]
/-- Combined soundness property for `ALFCC-INV-003` pinning exact 6-branch validation, upload skip, and 4-way forward guard. -/
theorem apr_q4k_lmhead_policy_sound (p : LmHeadPresence) (floatsEmpty qLm f32Lm f16Lm f32Out f16Out qEmb : Bool) :
    (validateAprQ4kLmHead p = some .quantizedLmHead ↔ ∃ m, p = .present true m) ∧
    (validateAprQ4kLmHead p = none ↔ p = .present false false ∨ p = .empty (some false)) ∧
    shouldSkipF32Upload .tiedEmbeddings true floatsEmpty = true ∧
    (hasNonQuantizedLmHead f32Lm f16Lm f32Out f16Out = true →
      dispatchForwardLmHead false f32Lm f16Lm f32Out f16Out qEmb = .refusedUntiedNonQuantized) ∧
    ((dispatchForwardLmHead qLm f32Lm f16Lm f32Out f16Out qEmb = .quantizedEmbeddingGemv ∨
        dispatchForwardLmHead qLm f32Lm f16Lm f32Out f16Out qEmb = .cpuF32EmbeddingMatmul) ↔
      qLm = false ∧ f32Lm = false ∧ f16Lm = false ∧ f32Out = false ∧ f16Out = false) :=
  ⟨(validate_lmhead_exact_dispatch p).1, (validate_lmhead_exact_dispatch p).2.2,
   tied_skips_f32_lmhead_upload floatsEmpty,
   fun h => by simp [dispatchForwardLmHead, h],
   forward_uses_embedding_iff_no_lmhead qLm f32Lm f16Lm f32Out f16Out qEmb⟩
end ProvableContracts.Theorems.Inference.AprQ4kLmHeadPolicy
