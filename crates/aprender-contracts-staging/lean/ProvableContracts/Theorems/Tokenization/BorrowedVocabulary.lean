import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# Token strings read from the array, not from a copy of it

`GGUFModel::decode` (`crates/aprender-serve/src/gguf/token.rs`) copied all strings of the token
array for every call and took entry `id` of the copy. It now takes entry `id` of the array. The copy
kept the strings only. `text v` is the string of an array value, if it is one; `d` is what stands
for an id with no string.
-/

namespace ProvableContracts.BorrowedVocabulary

variable {V S : Type*}

/-- Before: entry `id` of the strings of the array -/
def fromCopy (text : V → Option S) (d : S) (entries : List V) (id : ℕ) : S :=
  ((entries.filterMap text)[id]?).getD d

/-- Now: the string of entry `id` of the array -/
def borrowed (text : V → Option S) (d : S) (entries : List V) (id : ℕ) : S :=
  (entries[id]?.bind text).getD d

/-- When every entry is a string, which a parsed array of strings has, the two are the same for
every id, past the end included -/
theorem same_token (text : V → Option S) (d : S) : ∀ (entries : List V),
    (∀ v ∈ entries, (text v).isSome) → ∀ id, borrowed text d entries id = fromCopy text d entries id
  | [], _, _ => by simp [borrowed, fromCopy]
  | v :: entries, strings, id => by
    obtain ⟨s, hs⟩ := Option.isSome_iff_exists.1 (strings v (by simp))
    have ih := same_token text d entries fun w hw => strings w (by simp [hw])
    cases id with
    | zero => simp [borrowed, fromCopy, hs]
    | succ id => simpa [borrowed, fromCopy, hs] using ih id

/-- The new code looks at the first entry only to choose between the array and no vocabulary; the
old one asked whether the copy was empty -/
theorem same_choice (text : V → Option S) (entries : List V)
    (strings : ∀ v ∈ entries, (text v).isSome) :
    (entries.head?.bind text).isSome = !(entries.filterMap text).isEmpty := by
  cases entries with
  | nil => rfl
  | cons v entries =>
    obtain ⟨s, hs⟩ := Option.isSome_iff_exists.1 (strings v (by simp))
    simp [hs]

/-- With a value that is no string the copy moves the later tokens up: `strings` is needed -/
example : borrowed (fun v : Option ℕ => v) 0 [none, some 7] 0 ≠
    fromCopy (fun v => v) 0 [none, some 7] 0 := by decide

/-! ## Cases

The test `decode_gives_the_proved_cases` reads the same lines. A case is: the strings of the token
array, an id, and what `decode` gives for it. -/

/-- What stands for an id with no string -/
def replacement : String := "\uFFFD"

def cases : List (List String × ℕ × String) :=
  [
  (["a", "b", "c"], 0, "a"),
  (["a", "b", "c"], 2, "c"),
  (["a", "b", "c"], 3, "\uFFFD"),
  (["x", "", "y"], 1, ""),
  (["x", "", "y"], 2, "y"),
  (["t"], 7, "\uFFFD")]

theorem cases_hold : ∀ c ∈ cases,
    borrowed some replacement c.1 c.2.1 = c.2.2 ∧ fromCopy some replacement c.1 c.2.1 = c.2.2 := by
  decide

end ProvableContracts.BorrowedVocabulary
