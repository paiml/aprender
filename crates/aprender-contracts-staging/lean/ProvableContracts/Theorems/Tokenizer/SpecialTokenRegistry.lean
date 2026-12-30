import Mathlib.Data.List.Nodup

/-!
# The special token registry, and the check of token ids at load time

`contracts/special-tokens-registry-v1.yaml` lists the special token ids of nine model families and
maps architecture names to families. `SpecialTokens` in `crates/aprender-core/src/demo/mod.rs` holds
the same numbers, one constructor per family, and `SpecialTokens::from_architecture` the same map.
`falsify_st_001_rust_constructors_match_yaml` in
`crates/aprender-core/src/format/special_tokens_contract_falsify.rs` compares every id of the code
with the YAML file, so a change on either side is seen there. In the registry the id 0 means "none".

`ValidatedModelConfig::validate` (`crates/aprender-serve/src/gguf/config.rs`) checks the ids of a
loaded model. There an absent id is `None`, and 0 is an id like any other. It runs its other checks
first, then `check_token_within_vocab` on eos, then on bos.
-/

namespace ProvableContracts.Tokenizer.SpecialTokenRegistry

/-- One entry of `families:`. -/
structure Family where
  name : String
  vocab : ℕ
  bos : ℕ
  eos : ℕ
  pad : ℕ
  imStart : ℕ
  imEnd : ℕ

/-- The five ids of a family. -/
def Family.ids (f : Family) : List ℕ := [f.bos, f.eos, f.pad, f.imStart, f.imEnd]

/-- The section `families:`. -/
def families : List Family :=
  [⟨"qwen2", 151936, 151643, 151645, 151643, 151644, 151645⟩,
   ⟨"qwen3_5", 248320, 0, 248044, 0, 0, 0⟩,
   ⟨"llama", 128256, 128000, 128001, 128001, 0, 0⟩,
   ⟨"mistral", 32000, 1, 2, 0, 0, 0⟩,
   ⟨"gemma", 256000, 2, 1, 0, 0, 0⟩,
   ⟨"deepseek", 102400, 0, 1, 0, 0, 0⟩,
   ⟨"phi3", 32064, 1, 32000, 32000, 0, 0⟩,
   ⟨"phi2", 51200, 0, 50256, 50256, 0, 0⟩,
   ⟨"gpt2", 50257, 0, 50256, 50256, 0, 0⟩]

/-- The section `architecture_mapping:`. -/
def architectureMapping : List (String × String) :=
  [("qwen2", "qwen2"), ("qwen3", "qwen2"), ("qwen3moe", "qwen2"), ("qwen3_5", "qwen3_5"),
   ("llama", "llama"), ("mistral", "mistral"), ("gemma", "gemma"), ("gemma2", "gemma"),
   ("deepseek", "deepseek"), ("deepseek2", "deepseek"), ("phi3", "phi3"), ("phi", "phi2"),
   ("phi2", "phi2"), ("gpt2", "gpt2")]

-- Status: proved
/-- **Every id of the registry that is in use lies in the vocabulary of its family.** -/
theorem registry_ids_lt_vocab : ∀ f ∈ families, ∀ t ∈ f.ids, 0 < t → t < f.vocab := by
  decide

-- Status: proved
/-- **Every architecture leads to exactly one family of the registry.** No name on the right side
of the mapping is missing from `families:`, and none stands for two entries. -/
theorem mapping_targets_are_families :
    ∀ p ∈ architectureMapping, ∃! f, f ∈ families ∧ f.name = p.2 := by
  have h : ∀ p ∈ architectureMapping, ∃ f ∈ families, f.name = p.2 := by decide
  have inj : (families.map Family.name).Nodup := by decide
  intro p hp
  obtain ⟨f, hf, hn⟩ := h p hp
  exact ⟨f, ⟨hf, hn⟩, fun g hg =>
    List.inj_on_of_nodup_map inj hg.1 hf (hg.2.trans hn.symm)⟩

/-- The fields of `GGUFConfig` that the token check reads. -/
structure Config where
  vocab : ℕ
  bos : Option ℕ
  eos : Option ℕ

/-- Why `validate` refuses a model. -/
inductive Refusal
  | other
  | eosOutOfVocab
  | bosOutOfVocab

/-- `check_token_within_vocab`: refuse a present id that is not below the vocabulary size. -/
def checkToken (id : Option ℕ) (vocab : ℕ) (why : Refusal) : Except Refusal Unit :=
  match id with
  | some t => if vocab ≤ t then .error why else .ok ()
  | none => .ok ()

/-- `ValidatedModelConfig::validate`. `others` stands for all checks that come before the tokens. -/
def validate (others : Config → Bool) (c : Config) : Except Refusal Config := do
  if !others c then .error .other
  checkToken c.eos c.vocab .eosOutOfVocab
  checkToken c.bos c.vocab .bosOutOfVocab
  return c

theorem checkToken_ok_iff (id : Option ℕ) (vocab : ℕ) (why : Refusal) :
    checkToken id vocab why = .ok () ↔ ∀ t, id = some t → t < vocab := by
  cases id with
  | none => simp [checkToken]
  | some t =>
    by_cases h : vocab ≤ t
    · simp [checkToken, h]
    · simp [checkToken, h, Nat.lt_of_not_le h]

-- Status: proved
/-- **A model is accepted exactly if its present ids lie in the vocabulary** (and the other checks
pass), and it is accepted unchanged. So no accepted model has an eos or bos id that sampling can
never produce, and an absent id is never a reason to refuse. -/
theorem validate_accepts_iff (others : Config → Bool) (c d : Config) :
    validate others c = .ok d ↔
      d = c ∧ others c = true ∧
        (∀ t, c.eos = some t → t < c.vocab) ∧ (∀ t, c.bos = some t → t < c.vocab) := by
  rw [← checkToken_ok_iff c.eos c.vocab .eosOutOfVocab,
    ← checkToken_ok_iff c.bos c.vocab .bosOutOfVocab]
  unfold validate
  cases others c <;> cases checkToken c.eos c.vocab .eosOutOfVocab <;>
    cases checkToken c.bos c.vocab .bosOutOfVocab <;>
    simp [bind, Except.bind, pure, Except.pure, eq_comm]

/-- The models of the Rust tests: vocabulary 32000. The id 32000 is refused as eos and as bos,
31999 and 0 are accepted, and so are absent ids. -/
theorem validate_examples :
    validate (fun _ => true) ⟨32000, some 1, some 32000⟩ = .error .eosOutOfVocab ∧
      validate (fun _ => true) ⟨32000, some 32000, some 2⟩ = .error .bosOutOfVocab ∧
      validate (fun _ => true) ⟨32000, some 0, some 31999⟩ = .ok ⟨32000, some 0, some 31999⟩ ∧
      validate (fun _ => true) ⟨32000, none, none⟩ = .ok ⟨32000, none, none⟩ :=
  ⟨rfl, rfl, rfl, rfl⟩

end ProvableContracts.Tokenizer.SpecialTokenRegistry
