import Mathlib.Data.List.Basic
import Mathlib.Order.WithBot
import Mathlib.Tactic

/-!
# Greedy token in two steps

The greedy token is the first one with the greatest logit. The program used to walk over all
logits and remember the place of the best one. Now it finds the greatest value of each block, keeps
the first block with the greatest one, and looks for the place of the value from there on.

Logits are values of any linear order here. A NaN is never greater than another value, so the
program passes over it; the theorems are about the logits that are left.
-/

namespace ProvableContracts.Sampling.BlockArgmax

variable {α : Type*} [LinearOrder α]

/-- The first place of the greatest value: `i` holds a greatest value and no earlier place does. -/
def IsFirstMax (x : List α) (i : ℕ) : Prop :=
  ∃ v, x[i]? = some v ∧ (∀ w ∈ x, w ≤ v) ∧ ∀ j < i, ∀ w, x[j]? = some w → w < v

/-- There is only one first place of the greatest value. -/
theorem isFirstMax_unique {x : List α} {i j : ℕ} (hi : IsFirstMax x i) (hj : IsFirstMax x j) :
    i = j := by
  obtain ⟨v, hv, hvmax, hvfirst⟩ := hi
  obtain ⟨w, hw, hwmax, hwfirst⟩ := hj
  rcases lt_trichotomy i j with h | h | h
  · exact absurd (hvmax w (List.mem_of_getElem? hw)) (not_le.mpr (hwfirst i h v hv))
  · exact h
  · exact absurd (hwmax v (List.mem_of_getElem? hv)) (not_le.mpr (hvfirst j h w hw))

/-- One step of the walk over all logits: `(place, value)` of the best one so far. -/
def step (best : ℕ × WithBot α) (v : α × ℕ) : ℕ × WithBot α :=
  if best.2 < (v.1 : WithBot α) then (v.2, v.1) else best

/-- The walk that remembers the place of the best value, starting below every value. -/
def walk (x : List α) : ℕ × WithBot α := x.zipIdx.foldl step (0, ⊥)

theorem walk_snoc (x : List α) (v : α) : walk (x ++ [v]) = step (walk x) (v, x.length) := by
  simp [walk, List.zipIdx_append]

/-- The walk over all logits ends at the first place of the greatest value. -/
theorem walk_isFirstMax (x : List α) (h : x ≠ []) :
    ∃ v : α, (walk x).2 = v ∧ x[(walk x).1]? = some v ∧ (∀ w ∈ x, w ≤ v) ∧
      ∀ j < (walk x).1, ∀ w, x[j]? = some w → w < v := by
  induction x using List.reverseRecOn with
  | nil => exact absurd rfl h
  | append_singleton x v ih =>
    rw [walk_snoc]
    by_cases hx : x = []
    · subst hx
      exact ⟨v, by simp [step, walk]⟩
    obtain ⟨m, hm, hplace, hmax, hfirst⟩ := ih hx
    have hlt : (walk x).1 < x.length := (List.getElem?_eq_some_iff.mp hplace).1
    by_cases hv : m < v
    · refine ⟨v, ?_⟩
      have hs : step (walk x) (v, x.length) = (x.length, (v : WithBot α)) := by
        simp [step, hm, hv]
      rw [hs]
      refine ⟨rfl, by simp, ?_, ?_⟩
      · intro w hw
        rcases List.mem_append.mp hw with hw | hw
        · exact (lt_of_le_of_lt (hmax w hw) hv).le
        · exact (List.mem_singleton.mp hw).le
      · intro j hj w hw
        rw [List.getElem?_append_left hj] at hw
        exact lt_of_le_of_lt (hmax w (List.mem_of_getElem? hw)) hv
    · have hs : step (walk x) (v, x.length) = walk x := by simp [step, hm, hv]
      rw [hs]
      refine ⟨m, hm, by rw [List.getElem?_append_left hlt, hplace], ?_, ?_⟩
      · intro w hw
        rcases List.mem_append.mp hw with hw | hw
        · exact hmax w hw
        · exact (List.mem_singleton.mp hw).le.trans (not_lt.mp hv)
      · intro j hj w hw
        rw [List.getElem?_append_left (hj.trans hlt)] at hw
        exact hfirst j hj w hw

/-- **Skipping whole blocks is safe.** If every value of `skipped` is below `v`, `rest` starts with
values below `v` and then has `v`, and nothing in `rest` is above `v`, then the place of `v` in the
whole list is the first place of the greatest value. -/
theorem search_from_block (skipped rest : List α) (v : α) (k : ℕ)
    (hskip : ∀ w ∈ skipped, w < v) (hrest : ∀ w ∈ rest, w ≤ v)
    (hk : rest[k]? = some v) (hfirst : ∀ j < k, rest[j]? ≠ some v) :
    IsFirstMax (skipped ++ rest) (skipped.length + k) := by
  refine ⟨v, ?_, ?_, ?_⟩
  · rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left, hk]
  · intro w hw
    rcases List.mem_append.mp hw with h | h
    · exact (hskip w h).le
    · exact hrest w h
  · intro j hj w hw
    by_cases h : j < skipped.length
    · rw [List.getElem?_append_left h] at hw
      exact hskip w (List.mem_of_getElem? hw)
    · rw [List.getElem?_append_right (not_lt.mp h)] at hw
      refine lt_of_le_of_ne (hrest w (List.mem_of_getElem? hw)) ?_
      rintro rfl
      exact hfirst _ (by omega) hw

/-- **Both ways give the same token**: the place found from the block with the greatest value on is
the place where the walk over all logits ends. -/
theorem block_search_eq_walk (skipped rest : List α) (v : α) (k : ℕ)
    (hskip : ∀ w ∈ skipped, w < v) (hrest : ∀ w ∈ rest, w ≤ v)
    (hk : rest[k]? = some v) (hfirst : ∀ j < k, rest[j]? ≠ some v) :
    skipped.length + k = (walk (skipped ++ rest)).1 := by
  have hne : skipped ++ rest ≠ [] := by
    intro h
    rw [(List.append_eq_nil_iff.mp h).2] at hk
    simp at hk
  obtain ⟨m, -, hm⟩ := walk_isFirstMax _ hne
  exact isFirstMax_unique (search_from_block skipped rest v k hskip hrest hk hfirst) ⟨m, hm⟩

end ProvableContracts.Sampling.BlockArgmax
