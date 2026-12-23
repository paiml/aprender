import Mathlib.Data.Rat.Defs
import Mathlib.Tactic

/-!
# What a source says about its model stays

Contract: `model-file-writers-v1`. Rust, `crates/aprender-core/src/format/converter`:
`write_apr_from_source` and `apr_convert` (`mod.rs`), `companion_config` and `refuse_to_replace`
(`gguf_export_config.rs`), `metadata_from_config`
(`inferred_q4k_config.rs`), `inferred_apr_metadata` (`f16_convert.rs`), `infer_head_counts`
(`tokenizer_loader.rs`). The facts are those that decide what comes out of a model; the other fields
of the metadata go the same way.
-/

namespace ProvableContracts.Formats

/-- What a model file or its `config.json` states; `none` where it says nothing. -/
structure Facts where
  arch : Option String
  hfClass : Option String
  layers : Option ℕ
  heads : Option ℕ
  kvHeads : Option ℕ
  context : Option ℕ
  ropeTheta : Option ℚ
  deriving DecidableEq

/-- The metadata of an APR file: the facts, the tokenizer, and what describes the file itself. -/
structure AprMeta extends Facts where
  tokenizer : Option (List String)
  quantType : Option String
  totalSize : ℕ
  paramCount : ℕ

/-- One conversion: the tokenizer that lies beside the source, whether `q4k` was asked for, and the
number of parameters counted. -/
structure Step where
  beside : Option (List String)
  q4k : Bool
  params : ℕ

/-- `write_apr_from_source`: the metadata of the new APR file. -/
def fromApr (m : AprMeta) (s : Step) : AprMeta :=
  { m with
    tokenizer := if m.tokenizer.isSome then m.tokenizer else s.beside
    quantType := if s.q4k then some "q4_k" else none
    totalSize := 0
    paramCount := s.params }

/-- **From APR to APR nothing is lost**, however often a model is converted: after any row of
conversions the file states the facts of the first source, and its tokenizer if it had one. -/
theorem apr_chain_keeps (m : AprMeta) (steps : List Step) :
    (steps.foldl fromApr m).toFacts = m.toFacts ∧
      ∀ t, m.tokenizer = some t → (steps.foldl fromApr m).tokenizer = some t := by
  induction steps generalizing m with
  | nil => exact ⟨rfl, fun _ h => h⟩
  | cons s l ih =>
    obtain ⟨h1, h2⟩ := ih (fromApr m s)
    exact ⟨h1, fun t ht => h2 t (by simp [fromApr, ht])⟩

/-- `GgufReader::valid_architecture`: not empty, printable ASCII without blanks. -/
def validArch (a : String) : Bool := !a.isEmpty && a.toList.all fun c => '!' ≤ c && c ≤ '~'

/-- `metadata_from_config`, for GGUF keys and for `config.json`; `none` is the refusal. -/
def fromConfig (c : Facts) : Option Facts :=
  match c.arch with
  | some a => if validArch a then some { c with arch := some a } else none
  | none => none

/-- **From a stated config: carried over, or refused.** It is refused exactly when the architecture
is missing or no name; then nothing is written. -/
theorem config_carries_or_refuses (c : Facts) : (∀ out, fromConfig c = some out → out = c) ∧
    (fromConfig c = none ↔ ∀ a, c.arch = some a → validArch a = false) := by
  obtain ⟨arch, _, _, _, _, _, _⟩ := c
  unfold fromConfig
  cases arch with
  | none => simp
  | some a => by_cases h : validArch a = true <;> simp [h]

/-! ## The `config.json` beside an export (`gguf_export_config.rs`, repaired) -/

/-- `size` in `declare_model_fields`: a zero in the source states nothing. -/
def counted (v : Option ℕ) : Option ℕ := v.filter (0 < ·)

/-- `companion_config` for an APR or GGUF source that states `m`; `family` is the table of model
names in `normalize_arch_for_gguf`. -/
def companion (family : Option String → Option String) (m : Facts) : Facts :=
  { m with
    arch := family m.arch
    layers := counted m.layers
    heads := counted m.heads
    kvHeads := counted m.kvHeads
    context := counted m.context }

/-- **An export states what its source states, and invents nothing**: a count stands in the
`config.json` exactly when the source gives that count, and it is not zero. -/
theorem companion_invents_nothing (family : Option String → Option String) (m : Facts) :
    (companion family m).hfClass = m.hfClass ∧ (companion family m).ropeTheta = m.ropeTheta ∧
      ∀ field ∈ [Facts.layers, Facts.heads, Facts.kvHeads, Facts.context], ∀ n,
        field (companion family m) = some n ↔ field m = some n ∧ 0 < n := by
  refine ⟨rfl, rfl, fun field hf n => ?_⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
  rcases hf with rfl | rfl | rfl | rfl <;>
    simp [companion, counted, Option.filter_eq_some_iff]

/-- `refuse_to_replace` and the write after it: what stands in `config.json` then, and whether the
export was refused. `there` is the file before. -/
def writeBeside {α : Type*} [DecidableEq α] (there : Option α) (new : α) : Option α × Bool :=
  if there.isSome ∧ there ≠ some new then (there, true) else (some new, false)

/-- **A `config.json` that is there stays as it is**, and an export that is not refused leaves its
own. -/
theorem config_that_is_there_stays {α : Type*} [DecidableEq α] (there : Option α) (new : α) :
    (∀ c, there = some c → (writeBeside there new).1 = some c) ∧
      ((writeBeside there new).2 = false → (writeBeside there new).1 = some new) := by
  unfold writeBeside
  constructor
  · rintro c rfl
    by_cases h : c = new <;> simp [h]
  · split <;> simp

/-- The old `q4k` writer, `build_q4k_metadata`: it knew only the shapes of the tensors and said
Qwen2 for the rest; `qRows`, `kRows` are the rows of the query and key matrices. -/
def oldQ4k (layers qRows kRows : Option ℕ) : Facts where
  arch := some "qwen2"
  hfClass := some "Qwen2ForCausalLM"
  layers := layers
  heads := qRows.map (· / 64)
  kvHeads := kRows.map (· / 64)
  context := some 32768
  ropeTheta := some 1000000

/-- What the `config.json` of a small Llama model says. -/
def smallLlama : Facts :=
  ⟨some "llama", some "LlamaForCausalLM", some 1, some 4, some 2, some 128, some 10000⟩

/-- What the old rule made of it: another model, with 0 heads. -/
def smallLlamaOld : Facts :=
  ⟨some "qwen2", some "Qwen2ForCausalLM", some 1, some 0, some 0, some 32768, some 1000000⟩

/-- The small model exported: its `config.json` says what it is. A head count of 0 is left out. -/
example : companion id smallLlama = smallLlama ∧ (companion id smallLlamaOld).heads = none := by
  decide

/-- **The old rule was wrong**: a Llama model with 4 heads of 8 (32 rows for the queries, 16 for the
keys) came out as a Qwen2 model with 0 heads, another context length and another rotation base. The
new rule keeps it. -/
theorem old_q4k_says_qwen2 :
    oldQ4k (some 1) (some 32) (some 16) = smallLlamaOld ∧ smallLlamaOld ≠ smallLlama ∧
      fromConfig smallLlama = some smallLlama := by
  refine ⟨rfl, by decide, by decide⟩

/-- **The number of heads cannot be read off the tensors.** Whatever rule makes a number of heads
out of the shape of the query matrix (rows, width of the model), it is wrong for some model. A
source that does not state its heads can only be refused, or written without them. -/
theorem no_rule_finds_heads (rule : ℕ × ℕ → Option ℕ) :
    ∃ heads size, 0 < heads ∧ 0 < size ∧ rule (heads * size, heads * size) ≠ some heads := by
  by_cases h : rule (4096, 4096) = some 32
  · exact ⟨64, 64, by norm_num, by norm_num, by norm_num [h]⟩
  · exact ⟨32, 128, by norm_num, by norm_num, by norm_num [h]⟩

/-- `infer_mha_heads`: the first of these head sizes that divides the width. -/
def inferHeads (width : ℕ) : Option ℕ :=
  ([64, 128, 96, 80].find? fun size => width % size = 0).map (width / ·)

/-- The code guesses all the same: for a width of 4096 it writes 64 heads, and a 7B Llama has 32. -/
theorem code_guesses_heads : inferHeads 4096 = some 64 := by decide

end ProvableContracts.Formats
