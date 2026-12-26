import Mathlib.Data.List.Basic

/-!
# Reading a prompt with one LM head

A prompt goes through the model token by token. Each token advances the KV cache, and only the
logits after the last one are read. `prefill_eq` says that running the final norm and the LM head
for the last token alone leaves the same cache and gives the same logits as running them for every
token. `generate_tokens` says that the decode loop may stop before the forward whose logits nobody
reads, and `generate_forwards` counts what it saves.

Code: `OwnedQuantizedModel::forward_tokens_with_cache`
(`crates/aprender-serve/src/gguf/inference/forward/ffn_block.rs`) and `generate` of
`crates/aprender-orchestrate/src/serve/banco/inference.rs`.
-/

namespace ProvableContracts.Theorems.Serving.PrefillLastLogits

variable {Cache Token Hidden Logits : Type*}
  (layers : Cache → ℕ → Token → Cache × Hidden) (head : Hidden → Logits)

/-- The old loop: every token goes through the layers and the head. `last` holds the logits of
    the token before, the third component counts heads. -/
def everyHead (cache : Cache) (pos : ℕ) (last : Option Logits) (heads : ℕ) :
    List Token → Cache × Option Logits × ℕ
  | [] => (cache, last, heads)
  | t :: rest =>
    let r := layers cache pos t
    everyHead r.1 (pos + 1) (some (head r.2)) (heads + 1) rest

/-- `forward_tokens_with_cache`: the head runs for the last token only. -/
def lastHead (cache : Cache) (pos : ℕ) (last : Option Logits) (heads : ℕ) :
    List Token → Cache × Option Logits × ℕ
  | [] => (cache, last, heads)
  | [t] =>
    let r := layers cache pos t
    (r.1, some (head r.2), heads + 1)
  | t :: u :: rest => lastHead (layers cache pos t).1 (pos + 1) last heads (u :: rest)

/-- The same cache and the same logits, for every prompt, start position and earlier logits. -/
theorem prefill_eq (prompt : List Token) (cache : Cache) (pos : ℕ) (last₁ last₂ : Option Logits)
    (n₁ n₂ : ℕ) (h : prompt ≠ []) :
    (everyHead layers head cache pos last₁ n₁ prompt).1 =
        (lastHead layers head cache pos last₂ n₂ prompt).1 ∧
      (everyHead layers head cache pos last₁ n₁ prompt).2.1 =
        (lastHead layers head cache pos last₂ n₂ prompt).2.1 := by
  induction prompt generalizing cache pos last₁ n₁ with
  | nil => exact absurd rfl h
  | cons t rest ih =>
    cases rest with
    | nil => exact ⟨rfl, rfl⟩
    | cons u rest =>
      exact ih (layers cache pos t).1 (pos + 1) (some (head (layers cache pos t).2)) (n₁ + 1)
        (List.cons_ne_nil u rest)

/-- The old loop runs one head per prompt token. -/
theorem everyHead_heads (prompt : List Token) (cache : Cache) (pos : ℕ) (last : Option Logits)
    (n : ℕ) : (everyHead layers head cache pos last n prompt).2.2 = n + prompt.length := by
  induction prompt generalizing cache pos last n with
  | nil => rfl
  | cons t rest ih =>
    rw [everyHead, ih, List.length_cons]
    omega

/-- The new one runs a single head. -/
theorem lastHead_heads (prompt : List Token) (cache : Cache) (pos : ℕ) (last : Option Logits)
    (n : ℕ) (h : prompt ≠ []) :
    (lastHead layers head cache pos last n prompt).2.2 = n + 1 := by
  induction prompt generalizing cache pos with
  | nil => exact absurd rfl h
  | cons t rest ih =>
    cases rest with
    | nil => rfl
    | cons u rest => exact ih _ _ (List.cons_ne_nil u rest)

variable (forward : Cache → ℕ → Token → Cache × Logits) (pick : Logits → Token)
  (stop : Token → Bool)

/-- The old decode loop: a forward follows every token that is kept. The second component counts
    forwards. -/
def generateBefore (cache : Cache) (pos : ℕ) (logits : Logits) : ℕ → List Token × ℕ
  | 0 => ([], 0)
  | budget + 1 =>
    let t := pick logits
    if stop t then ([], 0)
    else
      let f := forward cache pos t
      let r := generateBefore f.1 (pos + 1) f.2 budget
      (t :: r.1, r.2 + 1)

/-- The new one: no forward after the token that uses up the budget. -/
def generate (cache : Cache) (pos : ℕ) (logits : Logits) : ℕ → List Token × ℕ
  | 0 => ([], 0)
  | 1 =>
    let t := pick logits
    if stop t then ([], 0) else ([t], 0)
  | budget + 2 =>
    let t := pick logits
    if stop t then ([], 0)
    else
      let f := forward cache pos t
      let r := generate f.1 (pos + 1) f.2 (budget + 1)
      (t :: r.1, r.2 + 1)

/-- Both loops give the same tokens. -/
theorem generate_tokens (budget : ℕ) (cache : Cache) (pos : ℕ) (logits : Logits) :
    (generate forward pick stop cache pos logits budget).1 =
      (generateBefore forward pick stop cache pos logits budget).1 := by
  induction budget generalizing cache pos logits with
  | zero => rfl
  | succ budget ih =>
    cases budget with
    | zero => simp only [generate, generateBefore]; split <;> rfl
    | succ budget =>
      simp only [generate]
      rw [generateBefore]
      simp only [ih]
      split <;> rfl

/-- A reply that uses up its budget needs one forward less than it has tokens. -/
theorem generate_forwards (budget : ℕ) (cache : Cache) (pos : ℕ) (logits : Logits)
    (full : (generate forward pick stop cache pos logits (budget + 1)).1.length = budget + 1) :
    (generate forward pick stop cache pos logits (budget + 1)).2 = budget := by
  induction budget generalizing cache pos logits with
  | zero => simp only [generate]; split <;> rfl
  | succ budget ih =>
    simp only [generate] at full ⊢
    split at full
    · simp at full
    · next h =>
      rw [if_neg h]
      simp only [List.length_cons, Nat.add_right_cancel_iff] at full
      simp only [ih _ _ _ full]

end ProvableContracts.Theorems.Serving.PrefillLastLogits
