import Mathlib.Data.List.Basic
import Mathlib.Data.Int.Basic
import Mathlib.Tactic.Ring

/-!
# BPE training — counts kept up to date, merge chosen from a lazy heap

Model of the merge loop of `BpeTokenizer::train_with_special_tokens`
(`crates/aprender-core/src/text/tokenize/bpe_training.rs`, `bpe_merge_loop`), which is
also the method of `train_fast` in `crates/aprender-train/src/tokenizer/bpe.rs`.

A pair `(left_id, right_id)` is written as one natural number `q`; the code compares
pairs lexicographically, and `left * 2^32 + right` is a number with that order.
`cnt q` is the current count of `q` over the corpus. A heap entry is `(count, q)`.

* `better e f` is the order of `Ord for BpeHeapEntry`: the larger count first, the
  smaller pair on equal counts.
* `Covers cnt heap`: every pair with a positive count has an entry with its current
  count. The heap may hold stale entries besides.

Proved: when the top of such a heap is fresh, its pair is the pair a full recount
would choose; dropping a stale top keeps `Covers`; pushing one entry for every pair
whose count changed restores `Covers`; a merge leaves a word without the pair as it
is, so the code may visit only the words its index lists; and subtracting the old
pairs of each visited word and adding its new ones gives the count of the merged
corpus.
-/

namespace ProvableContracts.Tokenizer.MergeHeap

/-- A heap entry: count and pair. -/
abbrev Entry := ℤ × ℕ

/-- `e` comes out of the heap before `f`. -/
def better (e f : Entry) : Prop := f.1 < e.1 ∨ (e.1 = f.1 ∧ e.2 < f.2)

/-- Every pair with a positive count has an entry with its current count. -/
def Covers (cnt : ℕ → ℤ) (heap : List Entry) : Prop := ∀ q, 0 < cnt q → (cnt q, q) ∈ heap

/-- `e` is the top of the heap: no entry of it is better. -/
def IsTop (heap : List Entry) (e : Entry) : Prop := e ∈ heap ∧ ∀ f ∈ heap, ¬ better f e

/-- What a full recount chooses: a pair with a positive count that is better than every
    other pair with a positive count. -/
def RecountChoice (cnt : ℕ → ℤ) (p : ℕ) : Prop :=
  0 < cnt p ∧ ∀ q, 0 < cnt q → q ≠ p → better (cnt p, p) (cnt q, q)

/-- **The fresh top is the recount's choice.** If the heap covers the counts and its top
    entry is fresh (its count is the current one, and positive), its pair is the one a
    full recount of the corpus would merge. -/
theorem fresh_top_is_recount_choice (cnt : ℕ → ℤ) (heap : List Entry) (e : Entry)
    (hc : Covers cnt heap) (ht : IsTop heap e) (hfresh : cnt e.2 = e.1) (hpos : 0 < e.1) :
    RecountChoice cnt e.2 := by
  refine ⟨by omega, fun q hq hne => ?_⟩
  have hnot := ht.2 _ (hc q hq)
  unfold better at hnot ⊢
  simp only at hnot ⊢
  have hne' : e.2 ≠ q := fun h => hne h.symm
  omega

/-- The recount's choice is unique, so the heap and the recount pick the same pair. -/
theorem recount_choice_unique (cnt : ℕ → ℤ) (p p' : ℕ)
    (h : RecountChoice cnt p) (h' : RecountChoice cnt p') : p = p' := by
  by_contra hne
  have a := h.2 p' h'.1 (fun e => hne e.symm)
  have b := h'.2 p h.1 hne
  unfold better at a b
  simp only at a b
  omega

/-- **Dropping a stale top keeps `Covers`.** The code drops a popped entry unless its
    count is positive and current; such an entry is not needed by any pair. -/
theorem drop_stale_covers (cnt : ℕ → ℤ) (heap : List Entry) (e : Entry)
    (hc : Covers cnt heap) (hstale : ¬ (0 < e.1 ∧ cnt e.2 = e.1)) :
    Covers cnt (heap.erase e) := by
  intro q hq
  have hmem := hc q hq
  have hne : (cnt q, q) ≠ e := by
    intro h; apply hstale; rw [← h]; exact ⟨hq, rfl⟩
  exact (List.mem_erase_of_ne hne).2 hmem

/-- **Refreshing restores `Covers`.** After a merge only the pairs in `touched` change
    count; pushing one entry with the new count for each touched pair whose count is
    positive covers the new counts. -/
theorem refresh_covers (cnt cnt' : ℕ → ℤ) (heap : List Entry) (touched : List ℕ)
    (hc : Covers cnt heap) (hsame : ∀ q, q ∉ touched → cnt' q = cnt q) :
    Covers cnt' (heap ++ ((touched.filter (fun q => decide (0 < cnt' q))).map
      (fun q => (cnt' q, q)))) := by
  intro q hq
  by_cases ht : q ∈ touched
  · apply List.mem_append_right
    exact List.mem_map.2 ⟨q, List.mem_filter.2 ⟨ht, by simpa using hq⟩, rfl⟩
  · apply List.mem_append_left
    have := hsame q ht
    rw [this] at hq ⊢
    exact hc q hq

/-- Without the refresh, `Covers` can fail: a pair whose count changed has no entry
    with its new count. -/
theorem no_refresh_breaks_covers :
    ¬ Covers (fun q => if q = 0 then 2 else 0) [((1 : ℤ), 0)] := by
  intro h
  have := h 0 (by simp)
  simp at this

/-- One merge of the adjacent pair `(a, b)` into `c`, left to right
    (`bpe_merge_word`). -/
def mergeWord (a b c : ℕ) : List ℕ → List ℕ
  | x :: y :: rest =>
    if x = a ∧ y = b then c :: mergeWord a b c rest else x :: mergeWord a b c (y :: rest)
  | l => l

/-- The adjacent pairs of a word. -/
def adjacent : List ℕ → List (ℕ × ℕ)
  | x :: y :: rest => (x, y) :: adjacent (y :: rest)
  | _ => []

/-- **Only the indexed words change.** A word in which `a` never stands right before `b`
    is left as it is by the merge, so visiting only the words that the index lists
    for `(a, b)` gives the corpus a full pass would give. -/
theorem mergeWord_eq_self (a b c : ℕ) :
    ∀ w : List ℕ, (a, b) ∉ adjacent w → mergeWord a b c w = w
  | [] , _ => by simp [mergeWord]
  | [x], _ => by simp [mergeWord]
  | x :: y :: rest, h => by
    have hxy : ¬ (x = a ∧ y = b) := by
      rintro ⟨rfl, rfl⟩; exact h (by simp [adjacent])
    have hrest : (a, b) ∉ adjacent (y :: rest) := fun hm => h (by simp [adjacent, hm])
    simp only [mergeWord, if_neg hxy]
    rw [mergeWord_eq_self a b c (y :: rest) hrest]

/-- A word that holds the pair does change: the merge is not skipped there. -/
theorem mergeWord_changes (a b c : ℕ) (hc : c ≠ a) (rest : List ℕ) :
    mergeWord a b c (a :: b :: rest) ≠ a :: b :: rest := by
  simp [mergeWord, hc]

/-- Count of the pair `p` in a corpus of words with multiplicities. -/
def total (p : ℕ × ℕ) (ws : List (List ℕ × ℕ)) : ℤ :=
  (ws.map fun x => (x.2 : ℤ) * ((adjacent x.1).count p : ℤ)).sum

/-- What `replace_word` adds to the count of `p` for one word: nothing for a word without
    `(a, b)`, else its multiplicity times (new occurrences minus old ones). -/
def delta (a b c : ℕ) (p : ℕ × ℕ) (x : List ℕ × ℕ) : ℤ :=
  if (a, b) ∈ adjacent x.1 then
    (x.2 : ℤ) * (((adjacent (mergeWord a b c x.1)).count p : ℤ) - ((adjacent x.1).count p : ℤ))
  else 0

/-- **The kept counts are the recount.** The count of any pair in the merged corpus is
    the old count plus the changes of the words that hold `(a, b)`, the only words the
    code visits. -/
theorem total_after_merge (a b c : ℕ) (p : ℕ × ℕ) (ws : List (List ℕ × ℕ)) :
    total p (ws.map fun x => (mergeWord a b c x.1, x.2)) =
      total p ws + (ws.map (delta a b c p)).sum := by
  induction ws with
  | nil => simp [total]
  | cons x rest ih =>
    simp only [total, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    unfold delta
    split_ifs with h
    · ring
    · rw [mergeWord_eq_self a b c x.1 h]; ring

end ProvableContracts.Tokenizer.MergeHeap
