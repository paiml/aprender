import Mathlib.Data.Finset.Card
import Mathlib.Logic.Function.Basic

/-!
# Token counts of shared cache pages

Models `PagedKvCache::update_tokens` with the copy of `get_page_mut`
(`crates/aprender-serve/src/paged_kv/mod_paged.rs`). A sequence is a list of pages. `fork_sequence` lets
two sequences hold the same pages, and `ref_count` says how many do. A page has a token count and the
data of its keys and values.

The loop over the index is a loop over the rest of the page list here: `done` are the pages before
the index and `todo` those from it on.
-/

namespace ProvableContracts.Serving.SharedPageUpdate

variable {δ : Type*}

/-- `PagedKvCache`: the pages, the free list and the page tables of the live sequences. -/
structure Cache (δ : Type*) where
  tokens : ℕ → ℕ
  data : ℕ → δ
  refs : ℕ → ℕ
  free : List ℕ
  live : Finset ℕ
  table : ℕ → List ℕ

/-- What a sequence sees: the token count and the data of each of its pages. -/
def view (c : Cache δ) (s : ℕ) : List (ℕ × δ) := (c.table s).map fun p => (c.tokens p, c.data p)

/-- `get_sequence_tokens` -/
def sequenceTokens (c : Cache δ) (s : ℕ) : ℕ := ((c.table s).map c.tokens).sum

/-- The sequences that hold page `p`. -/
def holders (c : Cache δ) (p : ℕ) : Finset ℕ := c.live.filter fun s => p ∈ c.table s

/-- What `new`, `allocate_sequence`, `fork_sequence` and `free_sequence` keep: a free page is free once
and in no sequence, a sequence holds a page once, and `ref_count` is the number of holders. -/
structure Valid (c : Cache δ) : Prop where
  free_nodup : c.free.Nodup
  free_unused : ∀ p ∈ c.free, ∀ s ∈ c.live, p ∉ c.table s
  table_nodup : ∀ s ∈ c.live, (c.table s).Nodup
  refs_eq : ∀ s ∈ c.live, ∀ p ∈ c.table s, c.refs p = (holders c p).card

/-- `count(index)`: the tokens in page `index` of a sequence of `num` tokens, `B` to a page. -/
def count (B num index : ℕ) : ℕ := min (num - index * B) B

/-- The copy in `get_page_mut`: free page `q` takes the place of the shared page `p`. -/
def copyPage (c : Cache δ) (s : ℕ) (done todo : List ℕ) (p q : ℕ) (rest : List ℕ) : Cache δ :=
  { c with
    tokens := Function.update c.tokens q (c.tokens p)
    data := Function.update c.data q (c.data p)
    refs := Function.update (Function.update c.refs p (c.refs p - 1)) q 1
    free := rest
    table := Function.update c.table s (done ++ q :: todo) }

/-- `page.num_tokens = n` -/
def setTokens (c : Cache δ) (p n : ℕ) : Cache δ := { c with tokens := Function.update c.tokens p n }

/-- The loop of `update_tokens`. `none` is the error of `get_page_mut` without a free page. -/
def loop (B num s : ℕ) : List ℕ → List ℕ → Cache δ → Option (Cache δ)
  | _, [], c => some c
  | done, p :: todo, c =>
    if c.tokens p = count B num done.length then loop B num s (done ++ [p]) todo c
    else if 1 < c.refs p then
      match c.free with
      | [] => none
      | q :: rest =>
        loop B num s (done ++ [q]) todo
          (setTokens (copyPage c s done todo p q rest) q (count B num done.length))
    else loop B num s (done ++ [p]) todo (setTokens c p (count B num done.length))

/-- `copies`: the shared pages whose count changes. -/
def copies (B num : ℕ) (c : Cache δ) : ℕ → List ℕ → ℕ
  | _, [] => 0
  | i, p :: todo =>
    (if 1 < c.refs p ∧ c.tokens p ≠ count B num i then 1 else 0) + copies B num c (i + 1) todo

/-- `PagedKvCache::update_tokens`. `none` is an error, and then the cache is the old one. -/
def updateTokens (B num s : ℕ) (c : Cache δ) : Option (Cache δ) :=
  if s ∈ c.live then
    if c.free.length < copies B num c 0 (c.table s) then none
    else loop B num s [] (c.table s) c
  else none

/-- The loop before December 2026: it wrote the count into the page, shared or not, and stopped at
the page with the last token. -/
def oldLoop (B : ℕ) : ℕ → List ℕ → Cache δ → Cache δ
  | _, [], c => c
  | remaining, p :: todo, c =>
    let c' := setTokens c p (min remaining B)
    if remaining - B = 0 then c' else oldLoop B (remaining - B) todo c'

/-! ## One page -/

/-- The new cache is valid, other sequences see the same, and page `p` of `s` became `q` with the
new count and the old data. The pages not yet visited are as they were. -/
structure Stepped (c c' : Cache δ) (s : ℕ) (done todo : List ℕ) (p q n : ℕ) : Prop where
  valid : Valid c'
  live : c'.live = c.live
  others : ∀ t ∈ c.live, t ≠ s → view c' t = view c t
  table : c'.table s = done ++ q :: todo
  tokens : c'.tokens q = n
  data : c'.data q = c.data p
  kept : ∀ x ∈ done ++ todo,
    c'.tokens x = c.tokens x ∧ c'.data x = c.data x ∧ c'.refs x = c.refs x

theorem view_congr {c c' : Cache δ} {t : ℕ} (ht : c'.table t = c.table t)
    (h : ∀ p ∈ c.table t, c'.tokens p = c.tokens p ∧ c'.data p = c.data p) :
    view c' t = view c t := by
  unfold view
  rw [ht]
  exact List.map_congr_left fun p hp => by rw [(h p hp).1, (h p hp).2]

theorem step_in_place {c : Cache δ} (hv : Valid c) {s : ℕ} (hs : s ∈ c.live) {done todo : List ℕ}
    {p : ℕ} (ht : c.table s = done ++ p :: todo) (hr : ¬ 1 < c.refs p) (n : ℕ) :
    Stepped c (setTokens c p n) s done todo p p n := by
  have hps : p ∈ c.table s := by simp [ht]
  have hnd := hv.table_nodup s hs
  rw [ht] at hnd
  have hp : p ∉ done ++ todo := (List.nodup_middle.mp hnd |> List.nodup_cons.mp).1
  have alone : ∀ t ∈ c.live, t ≠ s → p ∉ c.table t := by
    intro t htl hts hpt
    refine hr ?_
    rw [hv.refs_eq s hs p hps, Finset.one_lt_card]
    exact ⟨t, by simp [holders, htl, hpt], s, by simp [holders, hs, hps], hts⟩
  refine ⟨⟨hv.free_nodup, hv.free_unused, hv.table_nodup, hv.refs_eq⟩, rfl, ?_, ht, ?_, rfl, ?_⟩
  · intro t htl hts
    refine view_congr rfl fun x hx => ⟨?_, rfl⟩
    refine Function.update_of_ne (fun h => ?_) _ _
    subst h; exact alone t htl hts hx
  · simp [setTokens]
  · intro x hx
    refine ⟨Function.update_of_ne (fun h => ?_) _ _, rfl, rfl⟩
    subst h; exact hp hx

theorem step_with_copy {c : Cache δ} (hv : Valid c) {s : ℕ} (hs : s ∈ c.live) {done todo : List ℕ}
    {p q : ℕ} {rest : List ℕ} (ht : c.table s = done ++ p :: todo) (hf : c.free = q :: rest)
    (n : ℕ) : Stepped c (setTokens (copyPage c s done todo p q rest) q n) s done todo p q n := by
  have hps : p ∈ c.table s := by simp [ht]
  have hnd := hv.table_nodup s hs
  rw [ht] at hnd
  obtain ⟨hp, hrest⟩ := List.nodup_cons.mp (List.nodup_middle.mp hnd)
  have hqf : q ∈ c.free := by simp [hf]
  have hq : ∀ t ∈ c.live, q ∉ c.table t := hv.free_unused q hqf
  have hqs : q ∉ done ++ todo := fun h => hq s hs (by
    rw [ht]; simp only [List.mem_append, List.mem_cons] at h ⊢; tauto)
  have hpq : p ≠ q := fun h => hq s hs (h ▸ hps)
  obtain ⟨hqr, hrn⟩ := List.nodup_cons.mp (hf ▸ hv.free_nodup)
  set c' := setTokens (copyPage c s done todo p q rest) q n with hc'
  have hts : c'.table s = done ++ q :: todo := by simp [hc', setTokens, copyPage]
  have htt : ∀ t, t ≠ s → c'.table t = c.table t := fun t h => by
    simp [hc', setTokens, copyPage, Function.update_of_ne h]
  have htok : ∀ x, x ≠ q → c'.tokens x = c.tokens x := fun x h => by
    simp [hc', setTokens, copyPage, Function.update_of_ne h]
  have hdat : ∀ x, x ≠ q → c'.data x = c.data x := fun x h => by
    simp [hc', setTokens, copyPage, Function.update_of_ne h]
  have href : ∀ x, x ≠ q → x ≠ p → c'.refs x = c.refs x := fun x h h' => by
    simp [hc', setTokens, copyPage, Function.update_of_ne h, Function.update_of_ne h']
  have hmem : ∀ x, x ≠ q → x ≠ p → ∀ t, x ∈ c'.table t ↔ x ∈ c.table t := by
    intro x h h' t
    by_cases e : t = s
    · subst e; rw [hts, ht]; simp [h, h']
    · rw [htt t e]
  have hne : ∀ t ∈ c.live, ∀ x ∈ c.table t, x ≠ q := fun t htl x hx h => hq t htl (h ▸ hx)
  refine ⟨⟨hrn, ?_, ?_, ?_⟩, rfl, ?_, hts, by simp [hc', setTokens],
    by simp [hc', setTokens, copyPage], ?_⟩
  · intro x hx t htl hxt
    have hxf : x ∈ c.free := by rw [hf]; exact List.mem_cons_of_mem _ hx
    have hxq : x ≠ q := fun h => hqr (h ▸ hx)
    have hxp : x ≠ p := fun h => hv.free_unused x hxf s hs (h ▸ hps)
    exact hv.free_unused x hxf t htl ((hmem x hxq hxp t).mp hxt)
  · intro t htl
    by_cases e : t = s
    · subst e; rw [hts]; exact List.nodup_middle.mpr (List.nodup_cons.mpr ⟨hqs, hrest⟩)
    · rw [htt t e]; exact hv.table_nodup t htl
  · intro t htl x hx
    by_cases hxq : x = q
    · subst hxq
      have h1 : c'.refs x = 1 := by simp [hc', setTokens, copyPage]
      have h2 : holders c' x = {s} := by
        ext u
        simp only [holders, Finset.mem_filter, Finset.mem_singleton]
        constructor
        · rintro ⟨hu, hxu⟩
          by_contra e
          rw [htt u e] at hxu
          exact hq u hu hxu
        · rintro rfl; exact ⟨hs, by rw [hts]; simp⟩
      rw [h1, h2, Finset.card_singleton]
    · by_cases hxp : x = p
      · subst hxp
        have h1 : c'.refs x = c.refs x - 1 := by
          simp [hc', setTokens, copyPage, Function.update_of_ne hxq]
        have h2 : holders c' x = (holders c x).erase s := by
          ext u
          simp only [holders, Finset.mem_filter, Finset.mem_erase]
          by_cases e : u = s
          · subst e
            rw [hts]
            have : x ∉ done ++ q :: todo := by
              simp only [List.mem_append, List.mem_cons] at hp ⊢; tauto
            simp [this]
          · rw [htt u e]
            exact ⟨fun h => ⟨e, h⟩, fun h => h.2⟩
        rw [h1, h2, Finset.card_erase_of_mem (by simp [holders, hs, hps]),
          hv.refs_eq s hs x hps]
      · have h2 : holders c' x = holders c x := by
          ext u
          simp only [holders, Finset.mem_filter, hmem x hxq hxp u]
          rfl
        rw [href x hxq hxp, h2]
        exact hv.refs_eq t htl x ((hmem x hxq hxp t).mp hx)
  · intro t htl hts'
    exact view_congr (htt t hts') fun x hx => ⟨htok x (hne t htl x hx), hdat x (hne t htl x hx)⟩
  · intro x hx
    have hxq : x ≠ q := fun h => hqs (h ▸ hx)
    have hxp : x ≠ p := fun h => hp (h ▸ hx)
    exact ⟨htok x hxq, hdat x hxq, href x hxq hxp⟩

/-! ## The loop -/

/-- The counts that the pages from index `i` on get. -/
def counts (B num : ℕ) (i len : ℕ) : List ℕ := (List.range' i len).map (count B num)

theorem copies_congr (B num : ℕ) {c c' : Cache δ} (l : List ℕ) (i : ℕ)
    (h : ∀ x ∈ l, c'.tokens x = c.tokens x ∧ c'.refs x = c.refs x) :
    copies B num c' i l = copies B num c i l := by
  induction l generalizing i with
  | nil => rfl
  | cons p l ih =>
    have hp := h p List.mem_cons_self
    simp only [copies, hp.1, hp.2, ih (i + 1) fun x hx => h x (List.mem_cons_of_mem _ hx)]

/-- With enough free pages the loop ends well. Other sequences see the same, the pages of `done` stay,
and those of `todo` get their counts and keep their data. -/
theorem loop_spec (B num s : ℕ) (todo : List ℕ) : ∀ (done : List ℕ) (c : Cache δ), Valid c →
    s ∈ c.live → c.table s = done ++ todo → copies B num c done.length todo ≤ c.free.length →
    ∃ c', loop B num s done todo c = some c' ∧ Valid c' ∧ c'.live = c.live ∧
      (∀ t ∈ c.live, t ≠ s → view c' t = view c t) ∧
      (view c' s).map Prod.fst = done.map c.tokens ++ counts B num done.length todo.length ∧
      (view c' s).map Prod.snd = (done ++ todo).map c.data := by
  induction todo with
  | nil =>
    intro done c hv _ ht _
    refine ⟨c, rfl, hv, rfl, fun _ _ _ => rfl, ?_, ?_⟩ <;>
      simp [view, ht, counts, List.map_map, Function.comp_def]
  | cons p todo ih =>
    intro done c hv hs ht hfree
    -- Every branch goes on with some page `q` in the place of `p`.
    have next : ∀ (c₁ : Cache δ) (q : ℕ),
        Stepped c c₁ s done todo p q (count B num done.length) →
        copies B num c (done.length + 1) todo ≤ c₁.free.length →
        ∃ c', loop B num s (done ++ [q]) todo c₁ = some c' ∧ Valid c' ∧ c'.live = c.live ∧
          (∀ t ∈ c.live, t ≠ s → view c' t = view c t) ∧
          (view c' s).map Prod.fst =
            done.map c.tokens ++ counts B num done.length (p :: todo).length ∧
          (view c' s).map Prod.snd = (done ++ p :: todo).map c.data := by
      intro c₁ q h hf
      obtain ⟨c', h1, h2, h3, h4, h5, h6⟩ := ih (done ++ [q]) c₁ h.valid (h.live ▸ hs)
        (by simp [h.table]) (by
          rw [List.length_append, List.length_singleton, copies_congr B num todo _ fun x hx =>
            ⟨(h.kept x (List.mem_append_right _ hx)).1, (h.kept x (List.mem_append_right _ hx)).2.2⟩]
          exact hf)
      have kd : done.map c₁.tokens = done.map c.tokens :=
        List.map_congr_left fun x hx => (h.kept x (List.mem_append_left _ hx)).1
      have k1 : done.map c₁.data = done.map c.data :=
        List.map_congr_left fun x hx => (h.kept x (List.mem_append_left _ hx)).2.1
      have k2 : todo.map c₁.data = todo.map c.data :=
        List.map_congr_left fun x hx => (h.kept x (List.mem_append_right _ hx)).2.1
      refine ⟨c', h1, h2, h3.trans h.live, fun t ht' hts => ?_, ?_, ?_⟩
      · rw [h4 t (h.live ▸ ht') hts, h.others t ht' hts]
      · rw [h5]
        simp [kd, h.tokens, counts, List.range'_succ]
      · rw [h6]
        simp [k1, k2, h.data]
    have hle : copies B num c (done.length + 1) todo ≤ copies B num c done.length (p :: todo) := by
      simp only [copies]; omega
    unfold loop
    split
    · next heq =>
      refine next c p ⟨hv, rfl, fun _ _ _ => rfl, ht, heq, rfl, fun _ _ => ⟨rfl, rfl, rfl⟩⟩
        (hle.trans hfree)
    · next hneq =>
      split
      · next hr =>
        have hc : copies B num c done.length (p :: todo) =
            1 + copies B num c (done.length + 1) todo := by
          simp only [copies]; rw [if_pos ⟨hr, hneq⟩]
        rw [hc] at hfree
        cases hf : c.free with
        | nil => simp [hf] at hfree
        | cons q rest =>
          rw [hf, List.length_cons] at hfree
          exact next _ q (step_with_copy hv hs ht hf _) (by
            show _ ≤ rest.length
            omega)
      · next hr => exact next _ p (step_in_place hv hs ht hr _) (hle.trans hfree)

theorem counts_sum (B num len : ℕ) : (counts B num 0 len).sum = min num (len * B) := by
  induction len with
  | zero => simp [counts]
  | succ len ih =>
    have : counts B num 0 (len + 1) = counts B num 0 len ++ [count B num len] := by
      simp [counts, List.range'_concat]
    rw [this, List.sum_append, ih, List.sum_singleton, count, Nat.succ_mul]
    omega

-- Status: proved
/-- **An update changes one sequence only.** If `update_tokens` succeeds on a valid cache, every other
sequence sees the same counts and the same data as before, and the cache is valid again. -/
theorem no_other_sequence_changes (B num s : ℕ) {c c' : Cache δ} (hv : Valid c)
    (h : updateTokens B num s c = some c') :
    Valid c' ∧ c'.live = c.live ∧ ∀ t ∈ c.live, t ≠ s → view c' t = view c t := by
  unfold updateTokens at h
  split at h
  · next hs =>
    split at h
    · simp at h
    · next hf =>
      obtain ⟨d, h1, h2, h3, h4, _⟩ := loop_spec B num s (c.table s) [] c hv hs rfl (not_lt.mp hf)
      obtain rfl : d = c' := Option.some.inj (h1.symm.trans h)
      exact ⟨h2, h3, h4⟩
  · simp at h

-- Status: proved
/-- **The count is the one that was set.** After a success, page `i` of the sequence has
`min (num - i * B) B` tokens, all together `num` up to the capacity, and its data is unchanged. -/
theorem count_read_is_count_set (B num s : ℕ) {c c' : Cache δ} (hv : Valid c)
    (h : updateTokens B num s c = some c') :
    (c'.table s).map c'.tokens = (List.range (c.table s).length).map (count B num) ∧
      sequenceTokens c' s = min num ((c.table s).length * B) ∧
      (view c' s).map Prod.snd = (view c s).map Prod.snd := by
  unfold updateTokens at h
  split at h
  · next hs =>
    split at h
    · simp at h
    · next hf =>
      obtain ⟨d, h1, _, _, _, h5, h6⟩ :=
        loop_spec B num s (c.table s) [] c hv hs rfl (not_lt.mp hf)
      obtain rfl : d = c' := Option.some.inj (h1.symm.trans h)
      have h7 : (d.table s).map d.tokens = counts B num 0 (c.table s).length := by
        simpa [view, List.map_map, Function.comp_def] using h5
      refine ⟨by rw [h7, counts, List.range_eq_range'], ?_, ?_⟩
      · rw [sequenceTokens, h7, counts_sum]
      · rw [h6]; simp [view, List.map_map, Function.comp_def]
  · simp at h

-- Status: proved
/-- **It fails only for want of pages.** On a live sequence of a valid cache, `update_tokens` fails if
and only if fewer pages are free than shared pages must change. The check comes before any change. -/
theorem fails_iff_too_few_pages (B num s : ℕ) {c : Cache δ} (hv : Valid c)
    (hs : s ∈ c.live) :
    updateTokens B num s c = none ↔ c.free.length < copies B num c 0 (c.table s) := by
  unfold updateTokens
  rw [if_pos hs]
  split
  · next h => simp [h]
  · next h =>
    obtain ⟨d, h1, _⟩ := loop_spec B num s (c.table s) [] c hv hs rfl (not_lt.mp h)
    simp [h1, h]

/-- Sequence 0 with 10 tokens in three pages of 4, its fork 1, and one free page. -/
def forked : Cache Unit :=
  { tokens := fun p => [4, 4, 2, 0].getD p 0, data := fun _ => (),
    refs := fun p => [2, 2, 2, 0].getD p 0, free := [3], live := {0, 1},
    table := fun _ => [0, 1, 2] }

-- Status: proved
/-- **The old code changed the parent.** The fork takes 12 tokens. The old loop gave the parent 12 as
well; now it keeps 10. And the old loop left 9 tokens after a cut from 12 to 5, for it stopped at the
second page. -/
theorem old_loop_changes_the_parent :
    sequenceTokens (oldLoop 4 12 [0, 1, 2] forked) 0 = 12 ∧
      (updateTokens 4 12 1 forked).map (fun c => (sequenceTokens c 0, sequenceTokens c 1)) =
        some (10, 12) ∧
      sequenceTokens (oldLoop 4 5 [0, 1, 2] (oldLoop 4 12 [0, 1, 2] forked)) 0 = 9 := by
  decide

end ProvableContracts.Serving.SharedPageUpdate
