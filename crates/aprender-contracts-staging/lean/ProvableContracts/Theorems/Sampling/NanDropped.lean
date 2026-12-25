import Mathlib.Data.List.Sort
import Mathlib.Tactic

/-!
# Ordering the tokens when a logit is NaN

The sampler sorted `(index, value)` pairs with `partial_cmp(..).unwrap_or(Equal)`, so a NaN was
"equal" to every value. `nan_as_equal_is_no_order` shows that this is not an order: a sort may give
anything, and the sort of the standard library panics when it notices. The sampler now drops the
NaN tokens first. What is left is ordered by value, largest first, and equal values by index.
`before_trans` and `before_total` say that this is a strict total order, `sorted_unique` that only
one sorted list exists, and `selection_is_sort_cut` that selecting the best `k` and sorting those
gives the first `k` of that list.

A logit is an `Option α`: `none` is NaN, and `α` is any linear order, so the infinities are inside.

Code: `best_first` and `draw` in `crates/aprender-serve/src/sampling.rs`.
-/

namespace ProvableContracts.Theorems.Sampling.NanDropped

variable {α : Type*} [LinearOrder α]

/-- The comparison before: values descending, anything next to a NaN "equal". -/
def compareBefore : Option α → Option α → Ordering
  | some x, some y => compare y x
  | _, _ => .eq

/-- 1 may stand before NaN, and NaN before 2, but 1 may not stand before 2. -/
theorem nan_as_equal_is_no_order :
    ∃ a b c : Option ℕ, compareBefore a b ≠ .gt ∧ compareBefore b c ≠ .gt ∧
      compareBefore a c = .gt :=
  ⟨some 1, none, some 2, by decide, by decide, by decide⟩

/-- The tokens that have a value, with their own index. -/
def survivors (entries : List (ℕ × Option α)) : List (ℕ × α) :=
  entries.filterMap fun e => e.2.map fun x => (e.1, x)

omit [LinearOrder α] in
/-- Dropping loses the NaN tokens and nothing else. -/
theorem mem_survivors (entries : List (ℕ × Option α)) (i : ℕ) (x : α) :
    (i, x) ∈ survivors entries ↔ (i, some x) ∈ entries := by
  simp only [survivors, List.mem_filterMap, Option.map_eq_some_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨j, v⟩, hmem, y, hv, rfl, rfl⟩
    simp only at hv
    exact hv ▸ hmem
  · exact fun h => ⟨(i, some x), h, x, rfl, rfl, rfl⟩

/-- The order of the sampler: the larger value first, equal values by index. -/
def before (a b : ℕ × α) : Prop := b.2 < a.2 ∨ (a.2 = b.2 ∧ a.1 < b.1)

theorem before_trans {a b c : ℕ × α} (h₁ : before a b) (h₂ : before b c) : before a c := by
  rcases h₁ with h₁ | ⟨e₁, l₁⟩ <;> rcases h₂ with h₂ | ⟨e₂, l₂⟩
  · exact Or.inl (h₂.trans h₁)
  · exact Or.inl (e₂ ▸ h₁)
  · exact Or.inl (e₁ ▸ h₂)
  · exact Or.inr ⟨e₁.trans e₂, l₁.trans l₂⟩

theorem before_asymm {a b : ℕ × α} (h₁ : before a b) : ¬ before b a := by
  rintro (h₂ | ⟨e₂, l₂⟩) <;> rcases h₁ with h₁ | ⟨e₁, l₁⟩
  · exact lt_asymm h₁ h₂
  · exact absurd e₁ h₂.ne
  · exact absurd e₂ h₁.ne
  · omega

/-- Of two different tokens one stands before the other. -/
theorem before_total {a b : ℕ × α} (h : a ≠ b) : before a b ∨ before b a := by
  rcases lt_trichotomy a.2 b.2 with hv | hv | hv
  · exact Or.inr (Or.inl hv)
  · rcases lt_trichotomy a.1 b.1 with hi | hi | hi
    · exact Or.inl (Or.inr ⟨hv, hi⟩)
    · exact absurd (Prod.ext hi hv) h
    · exact Or.inr (Or.inr ⟨hv.symm, hi⟩)
  · exact Or.inl (Or.inl hv)

/-- Only one sorted list has the given tokens. -/
theorem sorted_unique {xs ys : List (ℕ × α)} (same : xs.Perm ys) (hx : xs.Pairwise before)
    (hy : ys.Pairwise before) : xs = ys :=
  same.eq_of_pairwise (fun _ _ _ _ h₁ h₂ => absurd h₂ (before_asymm h₁)) hx hy

/-- **Selecting is sorting and cutting.** If the front holds tokens that all stand before the
    rest, sorting the front alone gives the first tokens of the sorted whole. -/
theorem selection_is_sort_cut {entries front rest whole : List (ℕ × α)}
    (parts : (front ++ rest).Perm entries) (sorted : front.Pairwise before)
    (cut : ∀ a ∈ front, ∀ b ∈ rest, before a b)
    (all : whole.Perm entries) (hw : whole.Pairwise before) :
    front = whole.take front.length := by
  -- `whole` without the front tokens is a sorted list of the rest.
  have disjoint : ∀ x ∈ front, x ∉ rest := fun x hx hr =>
    before_asymm (cut x hx x hr) (cut x hx x hr)
  have perm : whole.Perm (front ++ rest) := all.trans parts.symm
  have tail : (whole.filter fun x => decide (x ∉ front)).Perm rest := by
    refine (perm.filter _).trans (List.Perm.of_eq ?_)
    rw [List.filter_append, List.filter_eq_nil_iff.mpr (by simp),
      List.filter_eq_self.mpr fun x hx => by
        simpa using fun hf => disjoint x hf hx, List.nil_append]
  have joined : (front ++ whole.filter fun x => decide (x ∉ front)).Pairwise before :=
    List.pairwise_append.mpr ⟨sorted, hw.filter _, fun a ha b hb => cut a ha b (tail.mem_iff.mp hb)⟩
  have eq := sorted_unique (((List.Perm.refl front).append tail).trans perm.symm) joined hw
  rw [← eq, List.take_left']
  rfl

end ProvableContracts.Theorems.Sampling.NanDropped
