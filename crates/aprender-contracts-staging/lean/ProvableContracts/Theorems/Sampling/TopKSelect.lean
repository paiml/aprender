import Mathlib.Data.List.Nodup
import Mathlib.Order.Basic
import Mathlib.Tactic

/-!
# Selecting the best k is sorting everything and cutting

`sort_best_first` (`crates/aprender-serve/src/sampling.rs`) finds the best `k` entries without
sorting the whole vocabulary. An entry is an index with a value. `key` is the place of a value
in the order of the numbers: `-0.0` and `0.0` are two values with one key. NaN has no key; with one
present the program sorts everything, as before.

What the theorems take from the standard library is what its documentation says:
- `sort_by` gives the entries in order and is stable (`Sorted`),
- `select_nth_unstable_by` puts the best `k` in front, in any order (`hcut`),
- `sort_unstable_by` gives the entries in order (`hS`).
-/

namespace ProvableContracts.Sampling.TopKSelect

variable {α β : Type*} [LinearOrder β]

/-- The order the selection compares by: the larger value first, equal values by index -/
def Before (key : α → β) (a b : ℕ × α) : Prop :=
  key b.2 < key a.2 ∨ key a.2 = key b.2 ∧ a.1 < b.1

/-- `T` is `L` after a stable sort by value, the largest first -/
structure Sorted (key : α → β) (L T : List (ℕ × α)) : Prop where
  perm : T.Perm L
  value : T.Pairwise fun a b => key b.2 ≤ key a.2
  stable : ∀ a b, key a.2 = key b.2 → [a, b].Sublist L → [a, b].Sublist T

theorem Before.asymm {key : α → β} {a b : ℕ × α} (h : Before key a b) : ¬Before key b a := by
  rcases h with h | ⟨h, i⟩
  · rintro (g | ⟨g, -⟩)
    · exact lt_asymm h g
    · exact absurd g h.ne
  · rintro (g | ⟨-, j⟩)
    · exact absurd h g.ne
    · exact lt_asymm i j

/-- There is only one way to put a list in this order -/
theorem one_order {key : α → β} : ∀ {S T : List (ℕ × α)}, S.Perm T → S.Pairwise (Before key) →
    T.Pairwise (Before key) → S = T
  | [], T, p, _, _ => p.nil_eq
  | a :: S, [], p, _, _ => absurd p.symm.nil_eq (by simp)
  | a :: S, b :: T, p, hS, hT => by
    have e : a = b := by
      by_contra ne
      have ha : a ∈ T := by
        have := p.subset (List.mem_cons_self (a := a) (l := S))
        exact (List.mem_cons.1 this).resolve_left ne
      have hb : b ∈ S := by
        have := p.symm.subset (List.mem_cons_self (a := b) (l := T))
        exact (List.mem_cons.1 this).resolve_left (Ne.symm ne)
      exact ((List.pairwise_cons.1 hS).1 b hb).asymm ((List.pairwise_cons.1 hT).1 a ha)
    subst e
    rw [one_order (List.perm_cons a |>.1 p) (List.pairwise_cons.1 hS).2 (List.pairwise_cons.1 hT).2]

/-- Entries that come in index order leave the stable sort in the order of the selection -/
theorem sorted_is_in_order {key : α → β} {L T : List (ℕ × α)}
    (hL : L.Pairwise fun a b => a.1 < b.1) (hT : Sorted key L T) : T.Pairwise (Before key) := by
  have nd : T.Nodup := hT.perm.nodup_iff.2 (hL.imp fun h e => absurd (e ▸ h) (lt_irrefl _))
  rw [List.pairwise_iff_forall_sublist]
  intro a b hab
  have hv := List.pairwise_iff_forall_sublist.1 hT.value hab
  rcases hv.lt_or_eq with h | h
  · exact Or.inl h
  refine Or.inr ⟨h.symm, ?_⟩
  have ne : a ≠ b := by
    have := hab.nodup nd
    simpa using this
  have ha : a ∈ L := hT.perm.subset (hab.subset (by simp))
  have hb : b ∈ L := hT.perm.subset (hab.subset (by simp))
  -- Were `b` first in `L`, stability would put it first in `T` too, where `a` is
  by_contra hi
  have hba : [b, a].Sublist L := by
    have two : ∀ {M : List (ℕ × α)}, (M.Pairwise fun a b => a.1 < b.1) → a ∈ M → b ∈ M →
        [b, a].Sublist M := by
      intro M
      induction M with
      | nil => intro _ h; simp at h
      | cons x M ih =>
        intro hM h1 h2
        obtain ⟨hx, hM⟩ := List.pairwise_cons.1 hM
        rcases List.mem_cons.1 h2 with rfl | h4
        · exact List.Sublist.cons₂ _ (List.singleton_sublist.2
            ((List.mem_cons.1 h1).resolve_left ne))
        · rcases List.mem_cons.1 h1 with rfl | h3
          · exact absurd (hx b h4) hi
          · exact (ih hM h3 h4).cons x
    exact two hL ha hb
  have hTba := hT.stable b a h hba
  have twice : ∀ {M : List (ℕ × α)}, M.Nodup → [a, b].Sublist M → ¬[b, a].Sublist M := by
    intro M
    induction M with
    | nil => intro _ h; simp at h
    | cons x M ih =>
      intro hM h1 h2
      obtain ⟨hx, hM⟩ := List.nodup_cons.1 hM
      rcases List.sublist_cons_iff.1 h1 with h1 | ⟨r, hr, h1⟩
      · rcases List.sublist_cons_iff.1 h2 with h2 | ⟨s, hs, h2⟩
        · exact ih hM h1 h2
        · simp only [List.cons.injEq] at hs
          exact hx (hs.1 ▸ h1.subset (by simp))
      · simp only [List.cons.injEq] at hr
        rcases List.sublist_cons_iff.1 h2 with h2 | ⟨s, hs, h2⟩
        · exact hx (hr.1 ▸ h2.subset (by simp))
        · simp only [List.cons.injEq] at hs
          exact ne (hr.1.trans hs.1.symm)
  exact twice nd hab hTba

/-- The best `k` entries, selected and then sorted, are the first `k` of the whole sorted list: the
same entries in the same order. `F` is what the selection puts in front,
`R` the rest. -/
theorem select_is_sort_and_cut {key : α → β} {L T F R S : List (ℕ × α)}
    (hL : L.Pairwise fun a b => a.1 < b.1) (hT : Sorted key L T) (hp : (F ++ R).Perm L)
    (hcut : ∀ a ∈ F, ∀ b ∈ R, Before key a b) (hSF : S.Perm F) (hS : S.Pairwise (Before key)) :
    S = T.take F.length := by
  classical
  have ordered := sorted_is_in_order hL hT
  have ndL : L.Nodup := hL.imp fun h e => absurd (e ▸ h) (lt_irrefl _)
  have ndT : T.Nodup := hT.perm.nodup_iff.2 ndL
  have ndR : R.Nodup := ((hp.nodup_iff.2 ndL).sublist (List.sublist_append_right F R))
  have hR : (T.filter (· ∈ R)).Perm R := by
    rw [List.perm_ext_iff_of_nodup (ndT.filter _) ndR]
    intro x
    simp only [List.mem_filter, decide_eq_true_eq, and_iff_right_iff_imp]
    exact fun hx => hT.perm.symm.subset (hp.subset (List.mem_append_right F hx))
  have whole : (S ++ T.filter (· ∈ R)).Pairwise (Before key) := by
    rw [List.pairwise_append]
    exact ⟨hS, ordered.sublist List.filter_sublist, fun a ha b hb =>
      hcut a (hSF.subset ha) b (hR.subset hb)⟩
  have e := one_order (((hSF.append hR).trans hp).trans hT.perm.symm) whole ordered
  rw [← e, ← hSF.length_eq, List.take_left]

/-- Without the index in the comparison the cut may take another one of two equal entries: both
lists hold a best entry of `[(0, 5), (1, 5)]`, and they differ. -/
theorem value_alone_is_not_enough :
    ∃ F G : List (ℕ × ℕ), F.length = 1 ∧ G.length = 1 ∧ F ≠ G ∧
      ∀ a ∈ F ++ G, a ∈ [(0, 5), (1, 5)] ∧ ∀ b ∈ [(0, 5), (1, 5)], b.2 ≤ a.2 :=
  ⟨[(0, 5)], [(1, 5)], rfl, rfl, by decide, by decide⟩

/-- The hypotheses can be met: the best two of four entries, with a tie at the cut -/
example : [(1, 7), (0, 5)] = [(1, 7), (0, 5), (2, 5), (3, 1)].take 2 :=
  select_is_sort_and_cut (key := id) (L := [(0, 5), (1, 7), (2, 5), (3, 1)])
    (T := [(1, 7), (0, 5), (2, 5), (3, 1)]) (F := [(0, 5), (1, 7)]) (R := [(2, 5), (3, 1)])
    (by decide)
    ⟨by decide, by decide, by
      intro a b h hs
      have ha : a ∈ [(0, 5), (1, 7), (2, 5), (3, 1)] := hs.subset (by simp)
      have hb : b ∈ [(0, 5), (1, 7), (2, 5), (3, 1)] := hs.subset (by simp)
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ha hb
      rcases ha with rfl | rfl | rfl | rfl <;> rcases hb with rfl | rfl | rfl | rfl <;>
        first | (exfalso; revert h; decide) | (revert hs; decide)⟩
    (by decide) (by simp [Before]) (by decide) (by simp [Before])

/-! ### The table of cases that the Rust test reads too -/

/-- The full sort: an insertion sort by value, the largest first -/
def fullSort (key : α → β) (L : List (ℕ × α)) : List (ℕ × α) :=
  L.insertionSort fun a b => key b.2 ≤ key a.2

/-- It is a stable sort, so `select_is_sort_and_cut` speaks about it -/
theorem fullSort_sorted (key : α → β) (L : List (ℕ × α)) : Sorted key L (fullSort key L) := by
  have total : Std.Total fun a b : ℕ × α => key b.2 ≤ key a.2 := ⟨fun a b => le_total _ _⟩
  have trans : IsTrans (ℕ × α) fun a b => key b.2 ≤ key a.2 := ⟨fun a b c h g => g.trans h⟩
  refine ⟨List.perm_insertionSort _ _, List.pairwise_insertionSort _ _, fun a b h s => ?_⟩
  exact List.pair_sublist_insertionSort (r := fun a b : ℕ × α => key b.2 ≤ key a.2) (by simp [h]) s

/-- Logits, top-k, and the tokens in front -/
def cases : List (List ℤ × ℕ × List ℕ) :=
  [([3, 1, 2, 9, 5, 4, 0, 7], 1, [3]),
   ([5, 5, 5, 5, 5, 5, 5, 5], 1, [0]),
   ([1, 7, 5, 2, 5, 0, 5, 3, -4, 5, 6, 1], 2, [1, 10]),
   ([2, 2, 1, 2, 0, 1, 2, 2, 1, 0, 2, 2], 2, [0, 1]),
   ([1, 8, 5, 2, 5, 0, 5, 3, -4, 5, 6, 1, 5, 5, 0, -1], 3, [1, 10, 2]),
   ([-3, -1, -2, -1, -9, -8, -7, -6, -5], 2, [1, 3]),
   ([4, 6, 6], 2, [1, 2]),
   ([4, 6, 6, 1], 4, [1, 2, 0, 3])]

theorem cases_hold : ∀ c ∈ cases,
    ((fullSort id (c.1.zipIdx.map fun x => (x.2, x.1))).take c.2.1).map Prod.fst = c.2.2 := by
  decide +kernel

end ProvableContracts.Sampling.TopKSelect
