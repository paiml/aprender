import Mathlib.Data.Option.Basic
import Mathlib.Tactic

/-!
# Loaded once and kept

A batch loaded its tokenizer for every prompt; now a successful load is kept (`keep_loaded` in
`crates/aprender-serve/src/infer/gguf_gpu_generate.rs`, used by `infer/batch.rs`). A load that fails
is not kept, so the next prompt tries again. `load i` is what loading for prompt `i` gives.
-/

namespace ProvableContracts.LoadedOnce

variable {T : Type*}

/-- What is kept before prompt `i` -/
def kept (load : ℕ → Option T) : ℕ → Option T
  | 0 => none
  | i + 1 => (kept load i).or (load i)

/-- What prompt `i` works with: the kept one, or what it loads now -/
def used (load : ℕ → Option T) (i : ℕ) : Option T := (kept load i).or (load i)

theorem kept_from_a_load (load : ℕ → Option T) : ∀ (i : ℕ) (t : T), kept load i = some t →
    ∃ j < i, load j = some t
  | 0, _, h => by simp [kept] at h
  | i + 1, t, h => by
    rw [kept, Option.or_eq_some_iff] at h
    rcases h with h | ⟨-, h⟩
    · obtain ⟨j, hj, e⟩ := kept_from_a_load load i t h
      exact ⟨j, by omega, e⟩
    · exact ⟨i, by omega, h⟩

/-- While the file does not change, a prompt that could load works with just that -/
theorem same_as_loading_again {load : ℕ → Option T}
    (unchanged : ∀ i j a b, load i = some a → load j = some b → a = b) {i : ℕ} {t : T}
    (h : load i = some t) : used load i = some t := by
  unfold used
  cases hk : kept load i with
  | none => simpa using h
  | some s =>
    obtain ⟨j, -, hj⟩ := kept_from_a_load load i s hk
    simp [unchanged j i s t hj h]

/-- A prompt goes without only if its own load and every one before it failed -/
theorem failure_is_not_kept (load : ℕ → Option T) : ∀ i,
    used load i = none ↔ ∀ j ≤ i, load j = none
  | 0 => by simp [used, kept]
  | i + 1 => by
    have ih := failure_is_not_kept load i
    rw [used, Option.or_eq_none_iff, kept, ← used, ih]
    constructor
    · rintro ⟨h, g⟩ j hj
      rcases Nat.lt_or_eq_of_le hj with hj | rfl
      · exact h j (by omega)
      · exact g
    · exact fun h => ⟨fun j hj => h j (by omega), h _ le_rfl⟩

/-- If the file changes, the first one stays: `unchanged` is needed -/
example : used (fun i => some i) 1 = some 0 := by decide

end ProvableContracts.LoadedOnce

/-!
## Cases for a load that is kept

Lean checks them below; the test `keep_loaded_gives_the_proved_cases` reads the same lines. A case
is: what each load would give, prompt by prompt (0 is a failed load), then what each prompt works
with, then how many times a load ran.
-/

namespace ProvableContracts.LoadedOnce

def cases : List (List ℕ × List ℕ × List ℕ) :=
  [
  ([1, 2, 3], [1, 1, 1], [1]),
  ([0, 2, 3], [0, 2, 2], [2]),
  ([0, 0, 0], [0, 0, 0], [3]),
  ([1, 0, 0], [1, 1, 1], [1]),
  ([0, 0, 7, 0], [0, 0, 7, 7], [3])]

def load (outcomes : List ℕ) (i : ℕ) : Option ℕ :=
  match outcomes.getD i 0 with
  | 0 => none
  | t + 1 => some (t + 1)

def holds (c : List ℕ × List ℕ × List ℕ) : Bool :=
  let prompts := List.range c.1.length
  prompts.map (fun i => (used (load c.1) i).getD 0) == c.2.1 &&
    [prompts.countP fun i => (kept (load c.1) i).isNone] == c.2.2

theorem cases_hold : ∀ c ∈ cases, holds c = true := by decide

end ProvableContracts.LoadedOnce
