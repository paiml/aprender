import ProvableContracts.Theorems.Serving.SharedPageUpdate
import Mathlib.Data.Finset.Union
import Mathlib.Data.List.Nodup
import Mathlib.Tactic.Ring

/-!
# The pool of cache pages

Models every method of `PagedKvCache` that changes which sequence holds which page:
`new`, `allocate_sequence`, `extend`, `allocate_blocks`, `fork_sequence`, `free_sequence`, `get_page_mut`,
`update_tokens` (`crates/aprender-serve/src/paged_kv/mod_paged.rs`) and `compact_sequence`
(`crates/aprender-serve/src/paged_kv/contiguous.rs`), and `slot`. The cache is that of `SharedPageUpdate`.

`Reachable` holds the caches that `new` and any run of these methods give. A caller may also write any
token count and any data into a page, but not its `ref_count`. The table of a sequence that is not in
`live` has no meaning.
-/

namespace ProvableContracts.Serving.PagePool

open ProvableContracts.Serving.SharedPageUpdate

variable {δ : Type*}

/-! ## The methods -/

/-- `tokens_to_pages`: `num_tokens.div_ceil(block_size)` -/
def pagesFor (B n : ℕ) : ℕ := if 0 < n % B then n / B + 1 else n / B

/-- `new`. The reference count of a new page is 1, though nothing holds it. -/
def newCache (total : ℕ) (d : ℕ → δ) : Cache δ :=
  { tokens := fun _ => 0, data := d, refs := fun _ => 1, free := List.range total, live := ∅,
    table := fun _ => [] }

/-- The first `n` free pages, emptied, go to the end of sequence `s`. -/
def grow (c : Cache δ) (s n : ℕ) : Cache δ :=
  { c with
    tokens := fun x => if x ∈ c.free.take n then 0 else c.tokens x
    refs := fun x => if x ∈ c.free.take n then 1 else c.refs x
    free := c.free.drop n
    table := Function.update c.table s (c.table s ++ c.free.take n) }

/-- `allocate_blocks`. `none` is an error, and then the cache is the old one. -/
def allocateBlocks (s n : ℕ) (c : Cache δ) : Option (Cache δ) :=
  if s ∈ c.live then if c.free.length < n then none else some (grow c s n) else none

/-- A new sequence without pages. -/
def openSequence (c : Cache δ) (s : ℕ) : Cache δ :=
  { c with live := insert s c.live, table := Function.update c.table s [] }

/-- `allocate_sequence`, where `s` is the new id. -/
def allocateSequence (B s num : ℕ) (c : Cache δ) : Option (Cache δ) :=
  if c.free.length < pagesFor B num then none
  else some (grow (openSequence c s) s (pagesFor B num))

/-- `extend` -/
def extend (B s num : ℕ) (c : Cache δ) : Option (Cache δ) :=
  if s ∈ c.live then
    if sequenceTokens c s + num ≤ (c.table s).length * B then some c
    else if c.free.length < pagesFor B (sequenceTokens c s + num) - (c.table s).length then none
    else some (grow c s (pagesFor B (sequenceTokens c s + num) - (c.table s).length))
  else none

/-- `fork_sequence`, where `t` is the new id: one more reference for each entry of the parent. -/
def fork (s t : ℕ) (c : Cache δ) : Option (Cache δ) :=
  if s ∈ c.live then
    some { c with
      refs := fun x => c.refs x + (c.table s).count x
      live := insert t c.live
      table := Function.update c.table t (c.table s) }
  else none

/-- The loop of `free_sequence`: a page without a reference left goes to the end of the free list. -/
def release : List ℕ → Cache δ → Cache δ
  | [], c => c
  | p :: l, c =>
    release l { c with
      refs := Function.update c.refs p (c.refs p - 1)
      free := if c.refs p - 1 = 0 then c.free ++ [p] else c.free }

/-- `free_sequence` -/
def freeSequence (s : ℕ) (c : Cache δ) : Cache δ :=
  if s ∈ c.live then release (c.table s) { c with live := c.live.erase s } else c

/-- `get_page_mut` for page `i` of sequence `s`: the page to write to, copied before if shared. -/
def pageMut (s i : ℕ) (c : Cache δ) : Option (Cache δ × ℕ) :=
  if s ∈ c.live then
    match (c.table s)[i]? with
    | none => none
    | some p =>
      if 1 < c.refs p then
        match c.free with
        | [] => none
        | q :: rest => some (copyPage c s ((c.table s).take i) ((c.table s).drop (i + 1)) p q rest, q)
      else some (c, p)
  else none

/-- The caller writes a token count and data into page `p`. -/
def writeTo (c : Cache δ) (p n : ℕ) (d : δ) : Cache δ :=
  { c with tokens := Function.update c.tokens p n, data := Function.update c.data p d }

/-- `compact_sequence` moves the content of page `p` to the free page `q`. -/
def movePage (c : Cache δ) (s : ℕ) (done todo : List ℕ) (p q : ℕ) : Cache δ :=
  { c with
    tokens := Function.update (Function.update c.tokens q (c.tokens p)) p 0
    data := Function.update c.data q (c.data p)
    refs := Function.update (Function.update c.refs q 1) p 0
    free := c.free.filter (· ≠ q) ++ [p]
    table := Function.update c.table s (done ++ q :: todo) }

/-- The loop of `compact_sequence`; `prev` is the last page of `done`. The code writes the table once,
after the loop, and does not read it in between. -/
def compactLoop (total s : ℕ) : List ℕ → ℕ → List ℕ → Cache δ → Cache δ
  | _, _, [], c => c
  | done, prev, p :: todo, c =>
    if p = prev + 1 then compactLoop total s (done ++ [p]) p todo c
    else if prev + 1 < total ∧ prev + 1 ∈ c.free ∧ ¬ 1 < c.refs p then
      compactLoop total s (done ++ [prev + 1]) (prev + 1) todo (movePage c s done todo p (prev + 1))
    else compactLoop total s (done ++ [p]) p todo c

/-- `compact_sequence`; `defragment` calls it for each sequence. Its early return for neighbouring pages
is the case in which the loop changes nothing. -/
def compact (total s : ℕ) (c : Cache δ) : Cache δ :=
  if s ∈ c.live then
    match c.table s with
    | [] => c
    | p :: todo => compactLoop total s [p] p todo c
  else c

/-- The caches that `new` and any run of the methods give. An id is new if no live sequence has it. -/
inductive Reachable (B total : ℕ) : Cache δ → Prop
  | new (d : ℕ → δ) : Reachable B total (newCache total d)
  | allocate {c c' s num} : Reachable B total c → s ∉ c.live →
      allocateSequence B s num c = some c' → Reachable B total c'
  | extend {c c' s num} : Reachable B total c → extend B s num c = some c' → Reachable B total c'
  | blocks {c c' s n} : Reachable B total c → allocateBlocks s n c = some c' → Reachable B total c'
  | fork {c c' s t} : Reachable B total c → t ∉ c.live → fork s t c = some c' → Reachable B total c'
  | free {c} (s) : Reachable B total c → Reachable B total (freeSequence s c)
  | pageMut {c c' s i q} : Reachable B total c → pageMut s i c = some (c', q) → Reachable B total c'
  | write {c} (p n d) : Reachable B total c → Reachable B total (writeTo c p n d)
  | update {c c' s num} : Reachable B total c → updateTokens B num s c = some c' →
      Reachable B total c'
  | compact {c} (s) : Reachable B total c → Reachable B total (compact total s c)

/-! ## What they keep -/

/-- A page of the pool is free or held, and not both; `ref_count` counts the holders of a held page; and
all entries of a page are at the same place of their tables. -/
structure Sound (total : ℕ) (c : Cache δ) : Prop where
  free_nodup : c.free.Nodup
  covers : ∀ p, p < total ↔ p ∈ c.free ∨ ∃ s ∈ c.live, p ∈ c.table s
  free_unused : ∀ p ∈ c.free, ∀ s ∈ c.live, p ∉ c.table s
  refs_eq : ∀ s ∈ c.live, ∀ p ∈ c.table s, c.refs p = (holders c p).card
  aligned : ∀ s ∈ c.live, ∀ t ∈ c.live, ∀ i j p : ℕ,
    (c.table s)[i]? = some p → (c.table t)[j]? = some p → i = j

theorem Sound.table_nodup {total : ℕ} {c : Cache δ} (h : Sound total c) :
    ∀ s ∈ c.live, (c.table s).Nodup := by
  intro s hs
  rw [List.nodup_iff_getElem?_ne_getElem?]
  intro i j hij hj e
  have hi := hij.trans hj
  have := h.aligned s hs s hs i j _ (List.getElem?_eq_getElem hi)
    (e ▸ List.getElem?_eq_getElem hi)
  omega

theorem Sound.valid {total : ℕ} {c : Cache δ} (h : Sound total c) : Valid c :=
  ⟨h.free_nodup, h.free_unused, h.table_nodup, h.refs_eq⟩

theorem mem_holders {c : Cache δ} {p s : ℕ} : s ∈ holders c p ↔ s ∈ c.live ∧ p ∈ c.table s := by
  simp [holders]

/-- Tokens and data play no role. -/
theorem Sound.of_same_shape {total : ℕ} {c c' : Cache δ} (h : Sound total c) (hr : c'.refs = c.refs)
    (hf : c'.free = c.free) (hl : c'.live = c.live) (ht : c'.table = c.table) : Sound total c' := by
  cases c; cases c'
  simp only at hr hf hl ht
  subst hr hf hl ht
  exact ⟨h.free_nodup, h.covers, h.free_unused, h.refs_eq, h.aligned⟩

theorem sound_new (total : ℕ) (d : ℕ → δ) : Sound total (newCache total d) := by
  refine ⟨List.nodup_range, ?_, ?_, ?_, ?_⟩ <;> simp [newCache]

theorem sound_open {total : ℕ} {c : Cache δ} (h : Sound total c) {s : ℕ} (hs : s ∉ c.live) :
    Sound total (openSequence c s) := by
  have ht : ∀ t ∈ c.live, (openSequence c s).table t = c.table t := fun t ht =>
    Function.update_of_ne (fun e : t = s => hs (e ▸ ht)) _ _
  have h0 : (openSequence c s).table s = [] := Function.update_self _ _ _
  have hl : ∀ t, t ∈ (openSequence c s).live ↔ t = s ∨ t ∈ c.live := fun t => Finset.mem_insert
  have hh : ∀ p, holders (openSequence c s) p = holders c p := by
    intro p; ext t
    rw [mem_holders, mem_holders, hl]
    constructor
    · rintro ⟨rfl | h1, h2⟩
      · simp [h0] at h2
      · exact ⟨h1, ht t h1 ▸ h2⟩
    · rintro ⟨h1, h2⟩; exact ⟨Or.inr h1, (ht t h1).symm ▸ h2⟩
  refine ⟨h.free_nodup, ?_, ?_, ?_, ?_⟩
  · intro p
    rw [h.covers p]
    refine or_congr Iff.rfl ⟨?_, ?_⟩
    · rintro ⟨t, h1, h2⟩; exact ⟨t, (hl t).mpr (Or.inr h1), (ht t h1).symm ▸ h2⟩
    · rintro ⟨t, h1, h2⟩
      rcases (hl t).mp h1 with rfl | h1
      · simp [h0] at h2
      · exact ⟨t, h1, ht t h1 ▸ h2⟩
  · intro p hp t h1 h2
    rcases (hl t).mp h1 with rfl | h1
    · simp [h0] at h2
    · exact h.free_unused p hp t h1 (ht t h1 ▸ h2)
  · intro t h1 p h2
    rcases (hl t).mp h1 with rfl | h1
    · simp [h0] at h2
    · rw [hh]; exact h.refs_eq t h1 p (ht t h1 ▸ h2)
  · intro t h1 u h2 i j p h3 h4
    rcases (hl t).mp h1 with rfl | h1
    · simp [h0] at h3
    rcases (hl u).mp h2 with rfl | h2
    · simp [h0] at h4
    rw [ht t h1] at h3; rw [ht u h2] at h4
    exact h.aligned t h1 u h2 i j p h3 h4

theorem sound_grow {total : ℕ} {c : Cache δ} (h : Sound total c) {s : ℕ} (hs : s ∈ c.live) (n : ℕ) :
    Sound total (grow c s n) := by
  set new := c.free.take n with hnew
  have hsub : ∀ p ∈ new, p ∈ c.free := fun p hp => List.mem_of_mem_take hp
  have hunused : ∀ p ∈ new, ∀ t ∈ c.live, p ∉ c.table t := fun p hp => h.free_unused p (hsub p hp)
  have hsplit : ∀ p, p ∈ c.free ↔ p ∈ new ∨ p ∈ c.free.drop n := fun p => by
    rw [hnew, ← List.mem_append, List.take_append_drop]
  have hnd := h.free_nodup
  rw [← List.take_append_drop n c.free, List.nodup_append] at hnd
  obtain ⟨hn1, hn2, hn3⟩ := hnd
  have hts : (grow c s n).table s = c.table s ++ new := Function.update_self _ _ _
  have htt : ∀ t, t ≠ s → (grow c s n).table t = c.table t := fun t e => Function.update_of_ne e _ _
  have hmem : ∀ t ∈ c.live, ∀ p, p ∈ (grow c s n).table t ↔ p ∈ c.table t ∨ (t = s ∧ p ∈ new) := by
    intro t _ p
    by_cases e : t = s
    · subst e; rw [hts]; simp
    · rw [htt t e]; simp [e]
  refine ⟨hn2, ?_, ?_, ?_, ?_⟩
  · intro p
    rw [h.covers p, hsplit p]
    constructor
    · rintro ((h1 | h1) | ⟨t, h1, h2⟩)
      · exact Or.inr ⟨s, hs, (hmem s hs p).mpr (Or.inr ⟨rfl, h1⟩)⟩
      · exact Or.inl h1
      · exact Or.inr ⟨t, h1, (hmem t h1 p).mpr (Or.inl h2)⟩
    · rintro (h1 | ⟨t, h1, h2⟩)
      · exact Or.inl (Or.inr h1)
      · rcases (hmem t h1 p).mp h2 with h3 | ⟨_, h3⟩
        · exact Or.inr ⟨t, h1, h3⟩
        · exact Or.inl (Or.inl h3)
  · intro p hp t h1 h2
    rcases (hmem t h1 p).mp h2 with h3 | ⟨_, h3⟩
    · exact h.free_unused p ((hsplit p).mpr (Or.inr hp)) t h1 h3
    · exact hn3 p h3 p hp rfl
  · intro t h1 p h2
    by_cases hp : p ∈ new
    · have h3 : (grow c s n).refs p = 1 := if_pos hp
      have h4 : holders (grow c s n) p = {s} := by
        ext u
        rw [mem_holders, Finset.mem_singleton]
        constructor
        · rintro ⟨hu, h5⟩
          rcases (hmem u hu p).mp h5 with h6 | h6
          · exact absurd h6 (hunused p hp u hu)
          · exact h6.1
        · rintro rfl; exact ⟨hs, (hmem _ hs p).mpr (Or.inr ⟨rfl, hp⟩)⟩
      rw [h3, h4, Finset.card_singleton]
    · have h3 : (grow c s n).refs p = c.refs p := if_neg hp
      have h4 : holders (grow c s n) p = holders c p := by
        ext u
        rw [mem_holders, mem_holders]
        refine and_congr_right fun hu => ?_
        rw [hmem u hu p]; simp [hp]
      rw [h3, h4]
      exact h.refs_eq t h1 p (((hmem t h1 p).mp h2).resolve_right fun e => hp e.2)
  · -- An old page is at its old place, a new one only in `s`.
    have old : ∀ t ∈ c.live, ∀ i p : ℕ, ((grow c s n).table t)[i]? = some p → p ∉ new →
        (c.table t)[i]? = some p := by
      intro t _ i p h1 hp
      by_cases e : t = s
      · subst e
        rw [hts, List.getElem?_append] at h1
        split at h1
        · exact h1
        · exact absurd (List.mem_of_getElem? h1) hp
      · rwa [htt t e] at h1
    have fresh : ∀ t ∈ c.live, ∀ i p : ℕ, ((grow c s n).table t)[i]? = some p → p ∈ new →
        (c.table s).length ≤ i ∧ new[i - (c.table s).length]? = some p := by
      intro t ht i p h1 hp
      by_cases e : t = s
      · subst e
        rw [hts, List.getElem?_append] at h1
        split at h1
        · exact absurd (List.mem_of_getElem? h1) (hunused p hp _ ht)
        · next h2 => exact ⟨not_lt.mp h2, h1⟩
      · rw [htt t e] at h1
        exact absurd (List.mem_of_getElem? h1) (hunused p hp t ht)
    intro t h1 u h2 i j p h3 h4
    by_cases hp : p ∈ new
    · obtain ⟨a1, a2⟩ := fresh t h1 i p h3 hp
      obtain ⟨b1, b2⟩ := fresh u h2 j p h4 hp
      have := List.getElem?_inj (List.getElem?_eq_some_iff.mp a2).1 hn1 (a2.trans b2.symm)
      omega
    · exact h.aligned t h1 u h2 i j p (old t h1 i p h3 hp) (old u h2 j p h4 hp)

theorem sound_fork {total : ℕ} {c : Cache δ} (h : Sound total c) {s t : ℕ} (hs : s ∈ c.live)
    (ht : t ∉ c.live) {c' : Cache δ} (hc : fork s t c = some c') : Sound total c' := by
  unfold fork at hc
  rw [if_pos hs] at hc
  obtain rfl := Option.some.inj hc
  set c' : Cache δ := { c with
      refs := fun x => c.refs x + (c.table s).count x
      live := insert t c.live
      table := Function.update c.table t (c.table s) } with hc'
  have hl : ∀ u, u ∈ c'.live ↔ u = t ∨ u ∈ c.live := fun u => Finset.mem_insert
  have htt : c'.table t = c.table s := Function.update_self _ _ _
  have hto : ∀ u ∈ c.live, c'.table u = c.table u := fun u hu =>
    Function.update_of_ne (fun e : u = t => ht (e ▸ hu)) _ _
  -- Every live sequence has the table of an old one.
  have like : ∀ u ∈ c'.live, ∃ v ∈ c.live, c'.table u = c.table v := by
    intro u hu
    rcases (hl u).mp hu with rfl | hu
    · exact ⟨s, hs, htt⟩
    · exact ⟨u, hu, hto u hu⟩
  refine ⟨h.free_nodup, ?_, ?_, ?_, ?_⟩
  · intro p
    rw [h.covers p]
    refine or_congr Iff.rfl ⟨?_, ?_⟩
    · rintro ⟨u, h1, h2⟩; exact ⟨u, (hl u).mpr (Or.inr h1), (hto u h1).symm ▸ h2⟩
    · rintro ⟨u, h1, h2⟩
      obtain ⟨v, h3, h4⟩ := like u h1
      exact ⟨v, h3, h4 ▸ h2⟩
  · intro p hp u h1 h2
    obtain ⟨v, h3, h4⟩ := like u h1
    exact h.free_unused p hp v h3 (h4 ▸ h2)
  · intro u h1 p h2
    obtain ⟨v, h3, h4⟩ := like u h1
    have hr : c'.refs p = c.refs p + (c.table s).count p := rfl
    rw [hr, h.refs_eq v h3 p (h4 ▸ h2)]
    by_cases hp : p ∈ c.table s
    · have : holders c' p = insert t (holders c p) := by
        ext w
        rw [Finset.mem_insert, mem_holders, mem_holders, hl]
        constructor
        · rintro ⟨rfl | h5, h6⟩
          · exact Or.inl rfl
          · exact Or.inr ⟨h5, hto w h5 ▸ h6⟩
        · rintro (rfl | ⟨h5, h6⟩)
          · exact ⟨Or.inl rfl, htt.symm ▸ hp⟩
          · exact ⟨Or.inr h5, (hto w h5).symm ▸ h6⟩
      rw [this, Finset.card_insert_of_notMem fun e => ht (mem_holders.mp e).1,
        List.count_eq_one_of_mem (h.table_nodup s hs) hp]
    · have : holders c' p = holders c p := by
        ext w
        rw [mem_holders, mem_holders, hl]
        constructor
        · rintro ⟨rfl | h5, h6⟩
          · exact absurd (htt ▸ h6) hp
          · exact ⟨h5, hto w h5 ▸ h6⟩
        · rintro ⟨h5, h6⟩; exact ⟨Or.inr h5, (hto w h5).symm ▸ h6⟩
      rw [this, List.count_eq_zero_of_not_mem hp, Nat.add_zero]
  · intro u h1 v h2 i j p h3 h4
    obtain ⟨u', h5, h6⟩ := like u h1
    obtain ⟨v', h7, h8⟩ := like v h2
    exact h.aligned u' h5 v' h7 i j p (h6 ▸ h3) (h8 ▸ h4)

/-- What the loop of `free_sequence` does to pages that are all different. -/
theorem release_spec (l : List ℕ) : ∀ (c : Cache δ), l.Nodup →
    (release l c).refs = (fun x => if x ∈ l then c.refs x - 1 else c.refs x) ∧
    (release l c).free = c.free ++ l.filter (fun x => c.refs x - 1 = 0) ∧
    (release l c).live = c.live ∧ (release l c).table = c.table ∧
    (release l c).tokens = c.tokens ∧ (release l c).data = c.data := by
  induction l with
  | nil => intro c _; simp [release]
  | cons p l ih =>
    intro c hnd
    obtain ⟨hp, hl⟩ := List.nodup_cons.mp hnd
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := ih { c with
      refs := Function.update c.refs p (c.refs p - 1)
      free := if c.refs p - 1 = 0 then c.free ++ [p] else c.free } hl
    have ne : ∀ x ∈ l, x ≠ p := fun x hx e => hp (e ▸ hx)
    refine ⟨?_, ?_, h3, h4, h5, h6⟩
    · rw [release, h1]
      funext x
      by_cases e : x = p
      · subst e; simp [hp]
      · simp [e]
    · have hf : l.filter (fun x => Function.update c.refs p (c.refs p - 1) x - 1 = 0) =
          l.filter (fun x => c.refs x - 1 = 0) :=
        List.filter_congr fun x hx => by rw [Function.update_of_ne (ne x hx)]
      rw [release, h2, hf]
      by_cases e : c.refs p - 1 = 0 <;> simp [e]

theorem sound_free {total : ℕ} {c : Cache δ} (h : Sound total c) (s : ℕ) :
    Sound total (freeSequence s c) := by
  unfold freeSequence
  split
  case isFalse => exact h
  case isTrue hs =>
  have hnd := h.table_nodup s hs
  obtain ⟨h1, h2, h3, h4, _, _⟩ :=
    release_spec (c.table s) { c with live := c.live.erase s } hnd
  set c' := release (c.table s) { c with live := c.live.erase s }
  simp only at h1 h2 h3 h4
  have hl : ∀ t, t ∈ c'.live ↔ t ≠ s ∧ t ∈ c.live := fun t => by rw [h3]; exact Finset.mem_erase
  have hh : ∀ p, holders c' p = (holders c p).erase s := by
    intro p; ext t
    rw [Finset.mem_erase, mem_holders, mem_holders, hl, h4, and_assoc]
  have hcard : ∀ p ∈ c.table s, c.refs p - 1 = (holders c' p).card := fun p hp => by
    rw [hh, Finset.card_erase_of_mem (mem_holders.mpr ⟨hs, hp⟩), h.refs_eq s hs p hp]
  have hfree : ∀ p, p ∈ c'.free ↔ p ∈ c.free ∨ (p ∈ c.table s ∧ (holders c' p).card = 0) := by
    intro p
    rw [h2, List.mem_append, List.mem_filter, decide_eq_true_eq]
    refine or_congr Iff.rfl (and_congr_right fun hp => ?_)
    rw [hcard p hp]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [h2, List.nodup_append]
    refine ⟨h.free_nodup, hnd.filter _, fun p hp q hq e => ?_⟩
    exact h.free_unused p hp s hs (e ▸ (List.mem_filter.mp hq).1)
  · intro p
    rw [h.covers p, hfree p]
    constructor
    · rintro (h5 | ⟨t, h5, h6⟩)
      · exact Or.inl (Or.inl h5)
      · by_cases e : holders c' p = ∅
        · refine Or.inl (Or.inr ⟨?_, by rw [e]; rfl⟩)
          by_contra hp
          have hts : t ≠ s := fun e' => hp (e' ▸ h6)
          have : t ∈ holders c' p := mem_holders.mpr ⟨(hl t).mpr ⟨hts, h5⟩, h4.symm ▸ h6⟩
          simp [e] at this
        · obtain ⟨u, hu⟩ := Finset.nonempty_iff_ne_empty.mpr e
          exact Or.inr ⟨u, mem_holders.mp hu⟩
    · rintro ((h5 | ⟨h5, _⟩) | ⟨t, h5, h6⟩)
      · exact Or.inl h5
      · exact Or.inr ⟨s, hs, h5⟩
      · exact Or.inr ⟨t, ((hl t).mp h5).2, h4 ▸ h6⟩
  · intro p hp t h5 h6
    rcases (hfree p).mp hp with h7 | ⟨_, h7⟩
    · exact h.free_unused p h7 t ((hl t).mp h5).2 (h4 ▸ h6)
    · rw [Finset.card_eq_zero] at h7
      have : t ∈ holders c' p := mem_holders.mpr ⟨h5, h6⟩
      simp [h7] at this
  · intro t h5 p h6
    rw [h1]
    by_cases hp : p ∈ c.table s
    · simp only [if_pos hp]; exact hcard p hp
    · simp only [if_neg hp]
      rw [hh, Finset.erase_eq_of_notMem fun e => hp (mem_holders.mp e).2]
      exact h.refs_eq t ((hl t).mp h5).2 p (h4 ▸ h6)
  · intro t h5 u h6 i j p h7 h8
    rw [h4] at h7 h8
    exact h.aligned t ((hl t).mp h5).2 u ((hl u).mp h6).2 i j p h7 h8

/-- One entry `p` of the table of `s` becomes the free page `q`. Then the entries stay aligned. -/
theorem aligned_replace {total : ℕ} {c c' : Cache δ} (h : Sound total c) {s : ℕ} (hs : s ∈ c.live)
    {done todo : List ℕ} {p q : ℕ} (ht : c.table s = done ++ p :: todo) (hq : q ∈ c.free)
    (hl : c'.live = c.live) (ht' : c'.table = Function.update c.table s (done ++ q :: todo)) :
    ∀ t ∈ c'.live, ∀ u ∈ c'.live, ∀ i j x : ℕ,
      (c'.table t)[i]? = some x → (c'.table u)[j]? = some x → i = j := by
  have hts : c'.table s = done ++ q :: todo := by rw [ht', Function.update_self]
  have hto : ∀ t, t ≠ s → c'.table t = c.table t := fun t e => by
    rw [ht', Function.update_of_ne e]
  have old : ∀ t ∈ c.live, ∀ i x : ℕ, x ≠ q → (c'.table t)[i]? = some x → (c.table t)[i]? = some x := by
    intro t _ i x hx h1
    by_cases e : t = s
    · subst e
      rw [hts, List.getElem?_append] at h1
      rw [ht, List.getElem?_append]
      split at h1
      · next h2 => rw [if_pos h2]; exact h1
      · next h2 =>
        rw [if_neg h2]
        cases hk : i - done.length with
        | zero => rw [hk] at h1; simp at h1; exact absurd h1.symm hx
        | succ k => rw [hk] at h1; simpa using h1
    · rwa [hto t e] at h1
  have new : ∀ t ∈ c.live, ∀ i : ℕ, (c'.table t)[i]? = some q → i = done.length := by
    intro t ht1 i h1
    by_cases e : t = s
    · subst e
      have hn : ∀ l : List ℕ, (∀ y ∈ l, y ∈ c.table t) → q ∉ l := fun l hy hm =>
        h.free_unused q hq t ht1 (hy q hm)
      rw [hts, List.getElem?_append] at h1
      split at h1
      · exact absurd (List.mem_of_getElem? h1) (hn done fun y hy => by simp [ht, hy])
      · next h2 =>
        cases hk : i - done.length with
        | zero => omega
        | succ k =>
          rw [hk, List.getElem?_cons_succ] at h1
          exact absurd (List.mem_of_getElem? h1) (hn todo fun y hy => by simp [ht, hy])
    · rw [hto t e] at h1
      exact absurd (List.mem_of_getElem? h1) (h.free_unused q hq t ht1)
  intro t h1 u h2 i j x h3 h4
  rw [hl] at h1 h2
  by_cases e : x = q
  · subst e; rw [new t h1 i h3, new u h2 j h4]
  · exact h.aligned t h1 u h2 i j x (old t h1 i x e h3) (old u h2 j x e h4)

theorem sound_copy {total : ℕ} {c : Cache δ} (h : Sound total c) {s : ℕ} (hs : s ∈ c.live)
    {done todo : List ℕ} {p q : ℕ} {rest : List ℕ} (ht : c.table s = done ++ p :: todo)
    (hf : c.free = q :: rest) (hr : 1 < c.refs p) :
    Sound total (copyPage c s done todo p q rest) := by
  have hv := (step_with_copy h.valid hs ht hf (c.tokens p)).valid
  have hv' : Valid (copyPage c s done todo p q rest) :=
    ⟨hv.free_nodup, hv.free_unused, hv.table_nodup, hv.refs_eq⟩
  have hts : (copyPage c s done todo p q rest).table s = done ++ q :: todo :=
    Function.update_self _ _ _
  have hto : ∀ t, t ≠ s → (copyPage c s done todo p q rest).table t = c.table t := fun t e =>
    Function.update_of_ne e _ _
  have hps : p ∈ c.table s := by simp [ht]
  obtain ⟨u, hu, hus⟩ : ∃ u ∈ holders c p, u ≠ s := by
    rw [h.refs_eq s hs p hps] at hr
    exact Finset.exists_mem_ne hr s
  have hqs : q ∈ c.free := by simp [hf]
  refine ⟨hv'.free_nodup, ?_, hv'.free_unused, hv'.refs_eq,
    aligned_replace h hs ht hqs rfl rfl⟩
  intro x
  rw [h.covers x, hf]
  show _ ↔ x ∈ rest ∨ ∃ t ∈ c.live, _
  constructor
  · rintro (h1 | ⟨t, h1, h2⟩)
    · rcases List.mem_cons.mp h1 with rfl | h1
      · exact Or.inr ⟨s, hs, by rw [hts]; simp⟩
      · exact Or.inl h1
    · by_cases e : t = s
      · subst e
        by_cases e' : x = p
        · subst e'
          exact Or.inr ⟨u, (mem_holders.mp hu).1, by rw [hto u hus]; exact (mem_holders.mp hu).2⟩
        · refine Or.inr ⟨t, h1, ?_⟩
          rw [ht] at h2; rw [hts]
          simp only [List.mem_append, List.mem_cons] at h2 ⊢; tauto
      · exact Or.inr ⟨t, h1, by rw [hto t e]; exact h2⟩
  · rintro (h1 | ⟨t, h1, h2⟩)
    · exact Or.inl (List.mem_cons_of_mem _ h1)
    · by_cases e : t = s
      · subst e
        rw [hts] at h2
        simp only [List.mem_append, List.mem_cons] at h2
        rcases h2 with h2 | rfl | h2
        · exact Or.inr ⟨t, h1, by simp [ht, h2]⟩
        · exact Or.inl List.mem_cons_self
        · exact Or.inr ⟨t, h1, by simp [ht, h2]⟩
      · exact Or.inr ⟨t, h1, by rw [hto t e] at h2; exact h2⟩

theorem sound_update {total : ℕ} (B num s : ℕ) (todo : List ℕ) : ∀ (done : List ℕ) (c c' : Cache δ),
    Sound total c → s ∈ c.live → c.table s = done ++ todo → loop B num s done todo c = some c' →
    Sound total c' := by
  induction todo with
  | nil => intro done c c' h _ _ hc; simp only [loop, Option.some.injEq] at hc; exact hc ▸ h
  | cons p todo ih =>
    intro done c c' h hs ht hc
    unfold loop at hc
    split at hc
    · exact ih _ c c' h hs (by simp [ht]) hc
    · split at hc
      · next hr =>
        cases hf : c.free with
        | nil => simp [hf] at hc
        | cons q rest =>
          simp only [hf] at hc
          have hS : Sound total (setTokens (copyPage c s done todo p q rest) q
              (count B num done.length)) :=
            (sound_copy h hs ht hf hr).of_same_shape rfl rfl rfl rfl
          exact ih _ _ c' hS hs (by simp [setTokens, copyPage]) hc
      · have hS : Sound total (setTokens c p (count B num done.length)) :=
          h.of_same_shape rfl rfl rfl rfl
        exact ih (done ++ [p]) _ c' hS hs (by simp [setTokens, ht]) hc

theorem sound_move {total : ℕ} {c : Cache δ} (h : Sound total c) {s : ℕ} (hs : s ∈ c.live)
    {done todo : List ℕ} {p q : ℕ} (ht : c.table s = done ++ p :: todo) (hq : q ∈ c.free)
    (hr : ¬ 1 < c.refs p) : Sound total (movePage c s done todo p q) := by
  set c' := movePage c s done todo p q with hc'
  have hps : p ∈ c.table s := by simp [ht]
  have hpq : p ≠ q := fun e => h.free_unused q hq s hs (e ▸ hps)
  have hts : c'.table s = done ++ q :: todo := Function.update_self _ _ _
  have hto : ∀ t, t ≠ s → c'.table t = c.table t := fun t e => Function.update_of_ne e _ _
  have hnd := h.table_nodup s hs
  rw [ht] at hnd
  have hp : p ∉ done ++ todo := (List.nodup_cons.mp (List.nodup_middle.mp hnd)).1
  have hqs : q ∉ c.table s := h.free_unused q hq s hs
  have alone : ∀ t ∈ c.live, t ≠ s → p ∉ c.table t := by
    intro t h1 h2 h3
    refine hr ?_
    rw [h.refs_eq s hs p hps, Finset.one_lt_card]
    exact ⟨t, mem_holders.mpr ⟨h1, h3⟩, s, mem_holders.mpr ⟨hs, hps⟩, h2⟩
  have hfree : ∀ x, x ∈ c'.free ↔ (x ∈ c.free ∧ x ≠ q) ∨ x = p := fun x => by
    simp [hc', movePage]
  have hp' : ∀ t ∈ c.live, p ∉ c'.table t := by
    intro t h1
    by_cases e : t = s
    · subst e; rw [hts]
      simp only [List.mem_append, List.mem_cons] at hp ⊢; tauto
    · rw [hto t e]; exact alone t h1 e
  have hq' : ∀ t ∈ c.live, q ∈ c'.table t ↔ t = s := by
    intro t h1
    by_cases e : t = s
    · subst e; rw [hts]; simp
    · rw [hto t e]; exact ⟨fun h2 => absurd h2 (h.free_unused q hq t h1), fun h2 => absurd h2 e⟩
  have hmem : ∀ x, x ≠ p → x ≠ q → ∀ t, x ∈ c'.table t ↔ x ∈ c.table t := by
    intro x e e' t
    by_cases e'' : t = s
    · subst e''; rw [hts, ht]; simp [e, e']
    · rw [hto t e'']
  refine ⟨?_, ?_, ?_, ?_, aligned_replace h hs ht hq rfl rfl⟩
  · have : p ∉ c.free.filter (· ≠ q) := fun e =>
      h.free_unused p (List.mem_filter.mp e).1 s hs hps
    show (c.free.filter (· ≠ q) ++ [p]).Nodup
    rw [List.nodup_append]
    refine ⟨h.free_nodup.filter _, List.nodup_singleton p, fun x hx y hy e => ?_⟩
    rw [List.mem_singleton] at hy
    exact this (hy ▸ e ▸ hx)
  · intro x
    rw [h.covers x, hfree x]
    show _ ↔ _ ∨ ∃ t ∈ c.live, _
    by_cases e : x = p
    · subst e; exact ⟨fun _ => Or.inl (Or.inr rfl), fun _ => Or.inr ⟨s, hs, hps⟩⟩
    · by_cases e' : x = q
      · subst e'
        exact ⟨fun _ => Or.inr ⟨s, hs, (hq' s hs).mpr rfl⟩, fun _ => Or.inl hq⟩
      · simp [e, e', hmem x e e']
  · intro x hx t h1 h2
    change t ∈ c.live at h1
    rcases (hfree x).mp hx with ⟨h3, h4⟩ | rfl
    · have e : x ≠ p := fun e => hp' t h1 (e ▸ h2)
      exact h.free_unused x h3 t h1 ((hmem x e h4 t).mp h2)
    · exact hp' t h1 h2
  · intro t h1 x h2
    change t ∈ c.live at h1
    have e : x ≠ p := fun e => hp' t h1 (e ▸ h2)
    by_cases e' : x = q
    · subst e'
      have h3 : c'.refs x = 1 := by simp [hc', movePage, Function.update_of_ne e]
      have h4 : holders c' x = {s} := by
        ext u
        rw [mem_holders, Finset.mem_singleton]
        exact ⟨fun h5 => (hq' u h5.1).mp h5.2, fun h5 => h5 ▸ ⟨hs, (hq' s hs).mpr rfl⟩⟩
      rw [h3, h4, Finset.card_singleton]
    · have h3 : c'.refs x = c.refs x := by
        simp [hc', movePage, Function.update_of_ne e, Function.update_of_ne e']
      have h4 : holders c' x = holders c x := by
        ext u
        rw [mem_holders, mem_holders, hmem x e e' u]
        rfl
      rw [h3, h4]
      exact h.refs_eq t h1 x ((hmem x e e' t).mp h2)

theorem sound_compact {total : ℕ} (s : ℕ) (todo : List ℕ) : ∀ (done : List ℕ) (prev : ℕ)
    (c : Cache δ), Sound total c → s ∈ c.live → c.table s = done ++ todo →
    Sound total (compactLoop total s done prev todo c) := by
  induction todo with
  | nil => intro _ _ c h _ _; exact h
  | cons p todo ih =>
    intro done prev c h hs ht
    unfold compactLoop
    split
    · exact ih _ _ c h hs (by simp [ht])
    · split
      · next h1 =>
        refine ih _ _ _ (sound_move h hs ht h1.2.1 h1.2.2) hs ?_
        simp [movePage]
      · exact ih _ _ c h hs (by simp [ht])

theorem table_split {l : List ℕ} {i p : ℕ} (h : l[i]? = some p) :
    l = l.take i ++ p :: l.drop (i + 1) := by
  obtain ⟨h1, h2⟩ := List.getElem?_eq_some_iff.mp h
  rw [← h2, List.getElem_cons_drop, List.take_append_drop]

/-- Every method keeps the pool sound. -/
theorem reachable_sound {B total : ℕ} {c : Cache δ} (h : Reachable B total c) : Sound total c := by
  induction h with
  | new d => exact sound_new total d
  | allocate _ hs hc ih =>
    unfold allocateSequence at hc
    split at hc
    · simp at hc
    · exact Option.some.inj hc ▸ sound_grow (sound_open ih hs) (Finset.mem_insert_self _ _) _
  | extend _ hc ih =>
    unfold extend at hc
    split at hc
    · next hs =>
      split at hc
      · exact Option.some.inj hc ▸ ih
      · split at hc
        · simp at hc
        · exact Option.some.inj hc ▸ sound_grow ih hs _
    · simp at hc
  | blocks _ hc ih =>
    unfold allocateBlocks at hc
    split at hc
    · next hs =>
      split at hc
      · simp at hc
      · exact Option.some.inj hc ▸ sound_grow ih hs _
    · simp at hc
  | fork _ ht hc ih =>
    refine sound_fork ih ?_ ht hc
    by_contra hs
    simp [fork, hs] at hc
  | free s _ ih => exact sound_free ih s
  | @pageMut c c' s i q _ hc ih =>
    unfold pageMut at hc
    split at hc
    · next hs =>
      split at hc
      · simp at hc
      · next p hp =>
        split at hc
        · next hr =>
          split at hc
          · simp at hc
          · next q rest hf =>
            obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hc)
            exact sound_copy ih hs (table_split hp) hf hr
        · obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hc)
          exact ih
    · simp at hc
  | write p n d _ ih => exact ih.of_same_shape rfl rfl rfl rfl
  | update _ hc ih =>
    unfold updateTokens at hc
    split at hc
    · next hs =>
      split at hc
      · simp at hc
      · exact sound_update _ _ _ _ [] _ _ ih hs rfl hc
    · simp at hc
  | compact s _ ih =>
    unfold compact
    split
    · next hs =>
      split
      · exact ih
      · next p todo ht => exact sound_compact s todo [p] p _ ih hs (by simp [ht])
    · exact ih

/-! ## The promises -/

/-- `slot` -/
def slot (B : ℕ) (c : Cache δ) (s pos : ℕ) : Option ℕ :=
  if s ∈ c.live then (c.table s)[pos / B]?.map fun p => p * B + pos % B else none

theorem slot_eq_some {B : ℕ} {c : Cache δ} {s pos a : ℕ} (h : slot B c s pos = some a) :
    s ∈ c.live ∧ ∃ p, (c.table s)[pos / B]? = some p ∧ a = p * B + pos % B := by
  unfold slot at h
  split at h
  · next hs =>
    obtain ⟨p, h1, h2⟩ := Option.map_eq_some_iff.mp h
    exact ⟨hs, p, h1, h2.symm⟩
  · simp at h

-- Status: proved
/-- **Two positions meet only in a shared page.** Two slots are equal if and only if it is the same
position, and the page there is the same. For two different sequences the page is then shared, so with
`ref_count` 1 their slots differ. Every slot lies in the pool. -/
theorem slots_meet_only_in_shared_pages {B total : ℕ} (hB : 0 < B) {c : Cache δ}
    (hc : Reachable B total c) {s t i j a b : ℕ} (ha : slot B c s i = some a)
    (hb : slot B c t j = some b) :
    (a = b ↔ i = j ∧ (c.table s)[i / B]? = (c.table t)[j / B]?) ∧
      (a = b → s ≠ t → ∀ p, (c.table s)[i / B]? = some p → 1 < c.refs p) ∧ a < total * B := by
  have h := reachable_sound hc
  obtain ⟨hs, p, hp, rfl⟩ := slot_eq_some ha
  obtain ⟨ht, q, hq, rfl⟩ := slot_eq_some hb
  have mi := Nat.mod_lt i hB
  have mj := Nat.mod_lt j hB
  have key : p * B + i % B = q * B + j % B → p = q ∧ i % B = j % B := by
    intro e
    have h1 : (p * B + i % B) / B = p := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt mi, Nat.zero_add]
    have h2 : (q * B + j % B) / B = q := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt mj, Nat.zero_add]
    have h3 : p = q := by rw [← h1, e, h2]
    subst h3
    exact ⟨rfl, by omega⟩
  refine ⟨⟨fun e => ?_, ?_⟩, fun e hst x hx => ?_, ?_⟩
  · obtain ⟨rfl, h1⟩ := key e
    have h2 := h.aligned s hs t ht _ _ p hp hq
    refine ⟨?_, hp.trans hq.symm⟩
    rw [← Nat.div_add_mod i B, ← Nat.div_add_mod j B, h1, h2]
  · rintro ⟨rfl, e⟩
    rw [hp, hq] at e
    rw [Option.some.inj e]
  · obtain ⟨rfl, -⟩ := key e
    obtain rfl := Option.some.inj (hp.symm.trans hx)
    rw [h.refs_eq s hs p (List.mem_of_getElem? hp), Finset.one_lt_card]
    exact ⟨s, mem_holders.mpr ⟨hs, List.mem_of_getElem? hp⟩, t,
      mem_holders.mpr ⟨ht, List.mem_of_getElem? hq⟩, hst⟩
  · have : p < total := (h.covers p).mpr (Or.inr ⟨s, hs, List.mem_of_getElem? hp⟩)
    calc p * B + i % B < p * B + B := by omega
      _ = (p + 1) * B := by ring
      _ ≤ total * B := Nat.mul_le_mul_right B this

-- Status: proved
/-- **A longer sequence takes no fewer pages.** -/
theorem pages_grow_with_length (B : ℕ) {m n : ℕ} (h : m ≤ n) : pagesFor B m ≤ pagesFor B n := by
  rcases Nat.eq_zero_or_pos B with rfl | hB
  · simp only [pagesFor, Nat.mod_zero, Nat.div_zero]; split <;> split <;> omega
  · have h1 : m / B ≤ n / B := Nat.div_le_div_right h
    rcases h1.lt_or_eq with h2 | h2
    · unfold pagesFor; split <;> split <;> omega
    · have h3 := Nat.div_add_mod m B
      have h4 := Nat.div_add_mod n B
      rw [h2] at h3
      unfold pagesFor; split <;> split <;> omega

-- Status: proved
/-- **Enough room, and less than a page too much.** -/
theorem less_than_a_page_unused {B : ℕ} (hB : 0 < B) (n : ℕ) :
    n ≤ pagesFor B n * B ∧ pagesFor B n * B - n < B := by
  have h1 := Nat.div_add_mod n B
  have h2 := Nat.mod_lt n hB
  have h3 : (n / B + 1) * B = B * (n / B) + B := by ring
  have h4 : n / B * B = B * (n / B) := by ring
  unfold pagesFor
  split <;> [rw [h3]; rw [h4]] <;> omega

-- Status: proved
/-- **No page twice in a sequence, and none outside the pool.** -/
theorem pages_distinct_and_in_pool {B total : ℕ} {c : Cache δ} (hc : Reachable B total c) {s : ℕ}
    (hs : s ∈ c.live) : (c.table s).Nodup ∧ ∀ p ∈ c.table s, p < total :=
  have h := reachable_sound hc
  ⟨h.table_nodup s hs, fun p hp => (h.covers p).mpr (Or.inr ⟨s, hs, hp⟩)⟩

/-- The pages that some live sequence holds, each once. -/
def held (c : Cache δ) : Finset ℕ := c.live.biUnion fun s => (c.table s).toFinset

-- Status: proved
/-- **Free pages and held pages make up the pool.** A page is free or held, never both, never free
twice, and the numbers add up to the size of the pool. -/
theorem free_and_held_make_the_pool {B total : ℕ} {c : Cache δ} (hc : Reachable B total c) :
    c.free.length + (held c).card = total ∧ c.free.Nodup ∧ Disjoint c.free.toFinset (held c) := by
  have h := reachable_sound hc
  have hd : Disjoint c.free.toFinset (held c) := by
    rw [Finset.disjoint_left]
    intro p hp hq
    obtain ⟨s, hs, h1⟩ := Finset.mem_biUnion.mp hq
    exact h.free_unused p (List.mem_toFinset.mp hp) s hs (List.mem_toFinset.mp h1)
  refine ⟨?_, h.free_nodup, hd⟩
  have hu : c.free.toFinset ∪ held c = Finset.range total := by
    ext p
    simp only [held, Finset.mem_union, List.mem_toFinset, Finset.mem_biUnion, Finset.mem_range]
    exact (h.covers p).symm
  rw [← List.toFinset_card_of_nodup h.free_nodup, ← Finset.card_union_of_disjoint hd, hu,
    Finset.card_range]

-- Status: proved
/-- **`ref_count` counts the holders** of every held page. -/
theorem ref_count_counts_the_holders {B total : ℕ} {c : Cache δ} (hc : Reachable B total c) {p : ℕ}
    (hp : p ∈ held c) : c.refs p = (c.live.filter fun s => p ∈ c.table s).card := by
  obtain ⟨s, hs, h1⟩ := Finset.mem_biUnion.mp hp
  exact (reachable_sound hc).refs_eq s hs p (List.mem_toFinset.mp h1)

-- Status: proved
/-- **Blocks come back.** `allocate_blocks` gives the sequence `n` more pages, takes them from the free
ones, and changes no other table. When the sequence is freed, exactly the pages it alone held are free
again: with the `n` blocks as many as if they had never been handed out. -/
theorem blocks_come_back {B total : ℕ} {c c' : Cache δ} (hc : Reachable B total c) {s n : ℕ}
    (h : allocateBlocks s n c = some c') :
    (c'.table s).length = (c.table s).length + n ∧ c'.free.length + n = c.free.length ∧
      (∀ t ≠ s, c'.table t = c.table t) ∧
      (freeSequence s c').free.length = (freeSequence s c).free.length := by
  have hs : s ∈ c.live := by by_contra e; simp [allocateBlocks, e] at h
  have hn : n ≤ c.free.length := by
    by_contra e; simp [allocateBlocks, hs, not_le.mp e] at h
  obtain rfl : grow c s n = c' := by
    simpa [allocateBlocks, hs, not_lt.mpr hn] using h
  have hS := reachable_sound hc
  have hts : (grow c s n).table s = c.table s ++ c.free.take n := Function.update_self _ _ _
  refine ⟨?_, ?_, fun t e => Function.update_of_ne e _ _, ?_⟩
  · rw [hts, List.length_append, List.length_take, Nat.min_eq_left hn]
  · show (c.free.drop n).length + n = _
    rw [List.length_drop]; omega
  · have h1 := (release_spec (c.table s) { c with live := c.live.erase s }
      (hS.table_nodup s hs)).2.1
    have h2 := (release_spec ((grow c s n).table s)
      { grow c s n with live := (grow c s n).live.erase s }
      ((sound_grow hS hs n).table_nodup s hs)).2.1
    have e1 : (c.table s).filter (fun x => (grow c s n).refs x - 1 = 0) =
        (c.table s).filter (fun x => c.refs x - 1 = 0) := List.filter_congr fun x hx => by
      have : x ∉ c.free.take n := fun e => hS.free_unused x (List.mem_of_mem_take e) s hs hx
      simp [grow, this]
    have e2 : (c.free.take n).filter (fun x => (grow c s n).refs x - 1 = 0) = c.free.take n :=
      List.filter_eq_self.mpr fun x hx => by simp [grow, hx]
    have hl : s ∈ (grow c s n).live := hs
    simp only [freeSequence, if_pos hs, if_pos hl, h1, h2]
    rw [hts, List.filter_append, e1, e2]
    show (c.free.drop n ++ _).length = _
    simp only [List.length_append, List.length_drop, List.length_take]
    omega

-- Status: proved
/-- **A write needs a page of one's own.** The page that `get_page_mut` gives for page `i` of `s` is that
page of `s`, has one reference, and is in no other sequence. All sequences see what they saw before, and
whatever is then written into the page, no other sequence sees it. -/
theorem written_page_has_one_holder {B total : ℕ} {c c' : Cache δ} (hc : Reachable B total c)
    {s i q : ℕ} (h : pageMut s i c = some (c', q)) :
    (c'.table s)[i]? = some q ∧ c'.refs q = 1 ∧ holders c' q = {s} ∧
      (∀ t ∈ c.live, view c' t = view c t) ∧
      ∀ n d, ∀ t ∈ c.live, t ≠ s → view (writeTo c' q n d) t = view c t := by
  have hS := reachable_sound hc
  have hS' := reachable_sound (Reachable.pageMut hc h)
  have hs : s ∈ c.live := by by_contra e; simp [pageMut, e] at h
  -- It is enough that the views stay and that `q` is at place `i` with one reference.
  suffices hh : c'.live = c.live ∧ (c'.table s)[i]? = some q ∧ c'.refs q = 1 ∧
      ∀ t ∈ c.live, view c' t = view c t by
    obtain ⟨h1, h2, h3, h4⟩ := hh
    have hs' : s ∈ c'.live := h1 ▸ hs
    have hq := List.mem_of_getElem? h2
    have h5 : holders c' q = {s} := by
      have h6 := hS'.refs_eq s hs' q hq
      rw [h3] at h6
      obtain ⟨u, hu⟩ := Finset.card_eq_one.mp h6.symm
      have : s ∈ holders c' q := mem_holders.mpr ⟨hs', hq⟩
      rw [hu, Finset.mem_singleton] at this
      rw [hu, this]
    refine ⟨h2, h3, h5, h4, fun n d t ht hts => ?_⟩
    rw [← h4 t ht]
    refine view_congr rfl fun p hp => ?_
    have : p ≠ q := by
      rintro rfl
      have : t ∈ holders c' p := mem_holders.mpr ⟨h1.symm ▸ ht, hp⟩
      rw [h5, Finset.mem_singleton] at this
      exact hts this
    simp [writeTo, Function.update_of_ne this]
  unfold pageMut at h
  rw [if_pos hs] at h
  split at h
  · simp at h
  · next p hp =>
    have hps := List.mem_of_getElem? hp
    split at h
    · next hr =>
      split at h
      · simp at h
      · next q' rest hf =>
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
        have hsplit := table_split hp
        have st := step_with_copy hS.valid hs hsplit hf (c.tokens p)
        set d := copyPage c s ((c.table s).take i) ((c.table s).drop (i + 1)) p q' rest with hd
        have hsame : setTokens d q' (c.tokens p) = d := by
          have : d.tokens q' = c.tokens p := by simp [hd, copyPage]
          rw [setTokens, ← this, Function.update_eq_self]
        rw [hsame] at st
        have hi : i < (c.table s).length := (List.getElem?_eq_some_iff.mp hp).1
        refine ⟨rfl, ?_, by simp [hd, copyPage], fun t ht => ?_⟩
        · rw [st.table, List.getElem?_append_right (by simp)]
          simp [Nat.min_eq_left hi.le]
        · by_cases e : t = s
          · subst e
            have kept : ∀ l : List ℕ, (∀ x ∈ l, x ∈ (c.table t).take i ++ (c.table t).drop (i + 1)) →
                l.map (fun x => (d.tokens x, d.data x)) = l.map fun x => (c.tokens x, c.data x) :=
              fun l hl => List.map_congr_left fun x hx => by
                rw [(st.kept x (hl x hx)).1, (st.kept x (hl x hx)).2.1]
            have hv : view c t = ((c.table t).take i ++ p :: (c.table t).drop (i + 1)).map
                fun x => (c.tokens x, c.data x) := by rw [view, ← hsplit]
            rw [hv, view, st.table]
            simp only [List.map_append, List.map_cons, st.tokens, st.data]
            rw [kept _ fun x hx => List.mem_append_left _ hx,
              kept _ fun x hx => List.mem_append_right _ hx]
          · exact st.others t ht e
    · next hr =>
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      refine ⟨rfl, hp, ?_, fun _ _ => rfl⟩
      have h1 := hS.refs_eq s hs p hps
      have h2 : 0 < (holders c p).card := Finset.card_pos.mpr ⟨s, mem_holders.mpr ⟨hs, hps⟩⟩
      omega

/-- `allocate_blocks` before December 2026: the pages left the free list and entered no table. -/
def oldAllocateBlocks (n : ℕ) (c : Cache δ) : Cache δ := { c with free := c.free.drop n }

-- Status: proved
/-- **The old code lost pages.** One page for a sequence, two blocks, and the sequence freed: 6 of 8
pages were free, though nothing held a page. Now all 8 are. -/
theorem old_blocks_were_lost :
    ((allocateSequence 4 0 4 (newCache 8 fun _ => ())).map fun c =>
        ((freeSequence 0 (oldAllocateBlocks 2 c)).free.length,
          (held (freeSequence 0 (oldAllocateBlocks 2 c))).card)) = some (6, 0) ∧
      (((allocateSequence 4 0 4 (newCache 8 fun _ => ())).bind (allocateBlocks 0 2)).map fun c =>
        (freeSequence 0 c).free.length) = some 8 := by
  decide

end ProvableContracts.Serving.PagePool
