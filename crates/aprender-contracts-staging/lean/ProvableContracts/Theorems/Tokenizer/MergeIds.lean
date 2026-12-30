import Mathlib.Logic.Function.Basic
import Mathlib.Data.List.Basic

/-!
# BPE training — the id of a merged token

Model of the vocabulary of `train_fast` (`crates/aprender-train/src/tokenizer/bpe.rs`):
a map `ids : α → Option ℕ` from token to id, and `n`, the number of tokens in it
(`vocab.len()`). Each merge of training yields a string `s`.

* `oldStep` is the code before the fix: `s` gets the id `n` whatever happens, and `n`
  grows only when `s` was not a token yet (a `HashMap` insert of an existing key does
  not change its length).
* `newStep` is the code after the fix: a string that is already a token keeps its id;
  only a new string gets the id `n`, and `n` grows by one.

`Inv ids n` says that every id is below `n` and that no two tokens share an id.
-/

namespace ProvableContracts.Tokenizer.MergeIds

variable {α : Type*} [DecidableEq α]

/-- Every id is below `n`, and two tokens with the same id are the same token. -/
def Inv (ids : α → Option ℕ) (n : ℕ) : Prop :=
  (∀ a i, ids a = some i → i < n) ∧ (∀ a b i, ids a = some i → ids b = some i → a = b)

/-- One merge before the fix: `new_id = vocab.len()`, then `vocab.insert(merged, new_id)`. -/
def oldStep (st : (α → Option ℕ) × ℕ) (s : α) : (α → Option ℕ) × ℕ :=
  (Function.update st.1 s (some st.2), if (st.1 s).isSome then st.2 else st.2 + 1)

/-- One merge after the fix: an existing token keeps its id, a new one gets `vocab.len()`. -/
def newStep (st : (α → Option ℕ) × ℕ) (s : α) : (α → Option ℕ) × ℕ :=
  match st.1 s with
  | some _ => st
  | none => (Function.update st.1 s (some st.2), st.2 + 1)

/-- The fix keeps the invariant: after a merge, ids are still below the length and
    still belong to one token each. -/
theorem newStep_inv (ids : α → Option ℕ) (n : ℕ) (s : α) (h : Inv ids n) :
    Inv (newStep (ids, n) s).1 (newStep (ids, n) s).2 := by
  unfold newStep
  cases hs : ids s with
  | some j => simpa [hs] using h
  | none =>
    simp only [hs]
    refine ⟨fun a i ha => ?_, fun a b i ha hb => ?_⟩
    · by_cases e : a = s
      · subst e; simp at ha; omega
      · rw [Function.update_of_ne e] at ha; exact Nat.lt_succ_of_lt (h.1 a i ha)
    · by_cases ea : a = s <;> by_cases eb : b = s
      · rw [ea, eb]
      · subst ea; simp at ha; subst ha
        rw [Function.update_of_ne eb] at hb; exact absurd (h.1 b _ hb) (Nat.lt_irrefl _)
      · subst eb; simp at hb; subst hb
        rw [Function.update_of_ne ea] at ha; exact absurd (h.1 a _ ha) (Nat.lt_irrefl _)
      · rw [Function.update_of_ne ea] at ha; rw [Function.update_of_ne eb] at hb
        exact h.2 a b i ha hb

/-- The invariant holds after any sequence of merges, in the order training makes them. -/
theorem newSteps_inv (merged : List α) (st : (α → Option ℕ) × ℕ) (h : Inv st.1 st.2) :
    Inv (merged.foldl newStep st).1 (merged.foldl newStep st).2 := by
  induction merged generalizing st with
  | nil => simpa using h
  | cons s rest ih => exact ih (newStep st s) (newStep_inv st.1 st.2 s h)

/-- After the fix a token that was already there keeps its id, so the words that hold it
    and the merges that name it still mean the same token. -/
theorem newStep_keeps_id (ids : α → Option ℕ) (n : ℕ) (s t : α) (i : ℕ)
    (ht : ids t = some i) : (newStep (ids, n) s).1 t = some i := by
  unfold newStep
  cases hs : ids s with
  | some j => simpa [hs] using ht
  | none =>
    have : t ≠ s := by rintro rfl; rw [hs] at ht; cases ht
    simp only [hs, Function.update_of_ne this, ht]

/-- After the fix a new string gets an id no token had. -/
theorem newStep_fresh (ids : α → Option ℕ) (n : ℕ) (s : α) (h : Inv ids n)
    (hs : ids s = none) (t : α) (ht : t ≠ s) : (newStep (ids, n) s).1 t ≠ some n := by
  unfold newStep
  simp only [hs, Function.update_of_ne ht]
  intro e; exact Nat.lt_irrefl _ (h.1 t n e)

/-- Before the fix: a merge whose string `s` is already a token, followed by a merge
    of any other string `t`, gives both strings the same id `n`. -/
theorem oldStep_collides (ids : α → Option ℕ) (n : ℕ) (s t : α) (i : ℕ)
    (hs : ids s = some i) (hst : s ≠ t) :
    let st := oldStep (oldStep (ids, n) s) t
    st.1 s = some n ∧ st.1 t = some n := by
  simp [oldStep, hs, Function.update_of_ne hst, Function.update_apply]

/-- The collision breaks the invariant: before the fix, `Inv` does not survive. -/
theorem oldStep_breaks_inv (ids : α → Option ℕ) (n : ℕ) (s t : α) (i : ℕ)
    (hs : ids s = some i) (hst : s ≠ t) :
    ¬ Inv (oldStep (oldStep (ids, n) s) t).1 (oldStep (oldStep (ids, n) s) t).2 := by
  intro h
  obtain ⟨h1, h2⟩ := oldStep_collides ids n s t i hs hst
  exact hst (h.2 s t n h1 h2)

end ProvableContracts.Tokenizer.MergeIds
