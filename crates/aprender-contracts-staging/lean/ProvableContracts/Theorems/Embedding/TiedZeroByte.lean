/-!
# Zero-Byte Tied Output Layer Resolution
Pure Lean 4 specification and proofs backing `contracts/tied-embeddings-v1.yaml`
`TE-INV-006` (`resolve_tied_embed_name` in `dequant_ext.rs`).
-/

namespace ProvableContracts.Embedding

/-- Output-layer tensor names eligible for 0-byte tied-embedding resolution. -/
def tiedOutputNames : List String := ["lm_head.weight", "output.weight"]

/-- Canonical embedding tensor names searched in priority order (`TIED_EMBED_CANDIDATES`). -/
def tiedEmbedCandidates : List String :=
  [ "model.embed_tokens.weight", "embed_tokens.weight", "token_embd.weight"
  , "tok_embeddings.weight", "transformer.wte.weight", "wte.weight"
  , "embeddings.word_embeddings.weight" ]

structure AprTensorMeta where
  name : String
  shape : List Nat
  payloadBytes : Nat
  deriving DecidableEq

structure AprContainerMeta where
  tiedEmbeddings : Bool
  vocabSize : Option Nat
  hiddenSize : Option Nat
  tensors : List AprTensorMeta

def isTiedOutputName (name : String) : Bool :=
  name == "lm_head.weight" || name == "output.weight"

def hasNonEmptyTensorWithShape (tensors : List AprTensorMeta) (cand : String)
    (shape : List Nat) : Bool :=
  tensors.any fun e => e.name == cand && decide (e.payloadBytes > 0) && e.shape == shape

/-- Pure functional model of `resolve_tied_embed_name` in `dequant_ext.rs`. -/
def resolveTiedEmbedName (m : AprContainerMeta) (name : String)
    (shape : List Nat) : Option String :=
  if !m.tiedEmbeddings || !isTiedOutputName name then none
  else match shape with
    | [v, h] =>
      let vocabOk := match m.vocabSize with | some mv => mv == v | none => true
      let hiddenOk := match m.hiddenSize with | some mh => mh == h | none => true
      if !vocabOk || !hiddenOk then none
      else tiedEmbedCandidates.find? fun cand =>
        hasNonEmptyTensorWithShape m.tensors cand [v, h]
    | _ => none

/-- A 0-byte tied output layer with matching 2-D `[v, h]` shape and a non-empty
    `"model.embed_tokens.weight"` resolves to `"model.embed_tokens.weight"`. -/
theorem zero_byte_tied_output_reads_embedding
    (m : AprContainerMeta) (name : String) (v h : Nat)
    (htied : m.tiedEmbeddings = true) (hout : isTiedOutputName name = true)
    (hvocab : match m.vocabSize with | some mv => mv = v | none => True)
    (hhidden : match m.hiddenSize with | some mh => mh = h | none => True)
    (hembed : hasNonEmptyTensorWithShape m.tensors "model.embed_tokens.weight" [v, h] = true) :
    resolveTiedEmbedName m name [v, h] = some "model.embed_tokens.weight" := by
  unfold resolveTiedEmbedName
  simp only [htied, hout, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
  have hv : (match m.vocabSize with | some mv => mv == v | none => true) = true := by
    cases hmv : m.vocabSize with
    | none => rfl
    | some mv => rw [hmv] at hvocab; simp [hvocab]
  have hh : (match m.hiddenSize with | some mh => mh == h | none => true) = true := by
    cases hmh : m.hiddenSize with
    | none => rfl
    | some mh => rw [hmh] at hhidden; simp [hhidden]
  simp only [hv, hh, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
  simp [tiedEmbedCandidates, List.find?, hembed]

/-- A 0-byte layer in an untied container (`tiedEmbeddings = false`) is refused. -/
theorem zero_byte_untied_refused (m : AprContainerMeta) (name : String) (shape : List Nat)
    (huntied : m.tiedEmbeddings = false) :
    resolveTiedEmbedName m name shape = none := by
  simp [resolveTiedEmbedName, huntied]

/-- A 0-byte tensor whose name is neither `"lm_head.weight"` nor `"output.weight"` is refused. -/
theorem zero_byte_non_output_refused (m : AprContainerMeta) (name : String) (shape : List Nat)
    (hnot : isTiedOutputName name = false) :
    resolveTiedEmbedName m name shape = none := by
  simp [resolveTiedEmbedName, hnot]

/-- A 0-byte output layer with a non-2D shape is refused. -/
theorem zero_byte_non_2d_refused (m : AprContainerMeta) (name : String) (shape : List Nat)
    (hnot2 : shape.length ≠ 2) :
    resolveTiedEmbedName m name shape = none := by
  cases shape with
  | nil => simp [resolveTiedEmbedName]
  | cons a t => cases t with
    | nil => simp [resolveTiedEmbedName]
    | cons b t2 => cases t2 with
      | nil => exact absurd rfl hnot2
      | cons c t3 => simp [resolveTiedEmbedName]

/-- A 0-byte output layer whose row count disagrees with `vocab_size` is refused. -/
theorem zero_byte_vocab_mismatch_refused (m : AprContainerMeta) (name : String) (mv v h : Nat)
    (hv : m.vocabSize = some mv) (hne : mv ≠ v) :
    resolveTiedEmbedName m name [v, h] = none := by
  unfold resolveTiedEmbedName
  by_cases h1 : (!m.tiedEmbeddings || !isTiedOutputName name) = true
  · simp [h1]
  · simp only [h1, ↓reduceIte, hv]; simp [beq_false_of_ne hne]

/-- A 0-byte output layer whose column count disagrees with `hidden_size` is refused. -/
theorem zero_byte_hidden_mismatch_refused (m : AprContainerMeta) (name : String) (mh v h : Nat)
    (hh : m.hiddenSize = some mh) (hne : mh ≠ h) :
    resolveTiedEmbedName m name [v, h] = none := by
  unfold resolveTiedEmbedName
  by_cases h1 : (!m.tiedEmbeddings || !isTiedOutputName name) = true
  · simp [h1]
  · simp only [h1, ↓reduceIte, hh]; simp [beq_false_of_ne hne]

/-- If every tensor in the container has 0 payload bytes, resolution is refused. -/
theorem zero_byte_empty_embed_refused (m : AprContainerMeta) (name : String) (v h : Nat)
    (hempty : ∀ e ∈ m.tensors, e.payloadBytes = 0) :
    resolveTiedEmbedName m name [v, h] = none := by
  have hnone : ∀ cand, hasNonEmptyTensorWithShape m.tensors cand [v, h] = false := by
    intro cand; unfold hasNonEmptyTensorWithShape; rw [List.any_eq_false]
    intro e he; simp [hempty e he]
  unfold resolveTiedEmbedName
  by_cases h1 : (!m.tiedEmbeddings || !isTiedOutputName name) = true
  · simp [h1]
  · simp only [h1, ↓reduceIte]
    by_cases h2 : (!(match m.vocabSize with | some mv => mv == v | none => true) ||
                   !(match m.hiddenSize with | some mh => mh == h | none => true)) = true
    · simp [h2]
    · simp only [h2, ↓reduceIte]; simp [tiedEmbedCandidates, List.find?, hnone]

end ProvableContracts.Embedding
