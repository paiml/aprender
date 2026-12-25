import Mathlib.Data.List.Pairwise
import Mathlib.Tactic

/-!
# The merge sweep with an index is the plain sweep

`merge_segments` (`crates/aprender-serve/src/apr/bpe_merge_sweep.rs`) applies the merge rules of a
byte-level tokenizer. Before, every rule walked over the whole text. Now an index holds the pairs of
neighbours the text has, and a rule visits only the places noted for its pair, from left to right.

A symbol is its place in the text with its characters. The index is a list of entries: the place of
the left symbol, its characters, and those of its right neighbour. An entry may be out of date, so
`mergeAt` looks again before it merges.

`same_tokens`: the new sweep gives the symbols of the plain one for every text, every division into
segments and every list of rules: rules that repeat, rules with an empty side and rules that come
too early for their pair included.

Not here: `seen`, which only skips a rule that has no entry, and the lookup of the ids.
-/

namespace ProvableContracts.MergeSweep

variable {α : Type*} [DecidableEq α]

/-- Place and characters -/
abbrev Sym (α : Type*) := ℕ × List α

/-- Place and characters of a symbol, characters of its right neighbour -/
abbrev Entry (α : Type*) := ℕ × List α × List α

/-- The plain walk of one rule over a segment, as `reference_merge` in the test does it -/
def pass (a b : List α) : List (Sym α) → List (Sym α)
  | [] => []
  | [x] => [x]
  | x :: y :: t => if x.2 = a ∧ y.2 = b then (x.1, a ++ b) :: pass a b t else x :: pass a b (y :: t)

/-- The rule at place `i`, if its pair is still there -/
def mergeAt (a b : List α) (i : ℕ) : List (Sym α) → List (Sym α)
  | [] => []
  | [x] => [x]
  | x :: y :: t =>
    if x.1 = i then if x.2 = a ∧ y.2 = b then (x.1, a ++ b) :: t else x :: y :: t
    else x :: mergeAt a b i (y :: t)

/-- The pairs of neighbours of a segment -/
def adj : List (Sym α) → List (Entry α)
  | x :: y :: t => (x.1, x.2, y.2) :: adj (y :: t)
  | _ => []

/-- What `merge` notes in the index: the new symbol with its right and its left neighbour -/
def news (a b : List α) (i : ℕ) (l : List (Sym α)) : List (Entry α) :=
  if mergeAt a b i l = l then []
  else (adj (mergeAt a b i l)).filter fun e => e.1 = i ∨ e.2.2 = a ++ b

theorem mergeAt_absent {a b : List α} {i : ℕ} : ∀ {l : List (Sym α)}, (∀ x ∈ l, x.1 ≠ i) →
    mergeAt a b i l = l
  | [], _ => rfl
  | [_], _ => rfl
  | x :: y :: t, h => by
    rw [mergeAt, if_neg (h x (by simp)), mergeAt_absent fun z hz => h z (by simp [hz])]

theorem places_mergeAt {a b : List α} {i : ℕ} : ∀ {l : List (Sym α)} {z : Sym α},
    z ∈ mergeAt a b i l → ∃ w ∈ l, w.1 = z.1
  | [], _, h => by simp [mergeAt] at h
  | [x], z, h => ⟨z, by simpa [mergeAt] using h, rfl⟩
  | x :: y :: t, z, h => by
    rw [mergeAt] at h
    split_ifs at h
    · rcases List.mem_cons.1 h with rfl | h
      · exact ⟨x, by simp, rfl⟩
      · exact ⟨z, by simp [h], rfl⟩
    · exact ⟨z, h, rfl⟩
    · rcases List.mem_cons.1 h with rfl | h
      · exact ⟨z, by simp, rfl⟩
      · obtain ⟨w, hw, e⟩ := places_mergeAt h
        exact ⟨w, List.mem_cons_of_mem _ hw, e⟩

/-- The symbols of a segment stand in the order of their places -/
def Ordered (l : List (Sym α)) : Prop := l.Pairwise fun x y => x.1 < y.1

theorem ordered_mergeAt {a b : List α} {i : ℕ} : ∀ {l : List (Sym α)}, Ordered l →
    Ordered (mergeAt a b i l)
  | [], h => h
  | [_], h => h
  | x :: y :: t, h => by
    obtain ⟨hx, ht⟩ := List.pairwise_cons.1 h
    rw [mergeAt]
    split_ifs
    · exact List.pairwise_cons.2 ⟨fun z hz => hx z (by simp [hz]), (List.pairwise_cons.1 ht).2⟩
    · exact h
    · refine List.pairwise_cons.2 ⟨fun z hz => ?_, ordered_mergeAt ht⟩
      obtain ⟨w, hw, e⟩ := places_mergeAt hz
      exact e ▸ hx w hw

/-- The segment begins with the characters `b` -/
def Meets (b : List α) (l : List (Sym α)) : Prop := ∃ y t, l = y :: t ∧ y.2 = b

theorem meets_mergeAt {a b : List α} {i : ℕ} (ha : a ≠ []) : ∀ {l : List (Sym α)},
    Meets b (mergeAt a b i l) → Meets b l
  | [], h => h
  | [_], h => h
  | x :: y :: t, ⟨z, s, e, hz⟩ => by
    rw [mergeAt] at e
    split_ifs at e
    · obtain ⟨rfl, -⟩ := List.cons.inj e
      exact absurd (List.append_left_eq_self.1 hz) ha
    · exact ⟨z, s, e, hz⟩
    · obtain ⟨rfl, -⟩ := List.cons.inj e
      exact ⟨x, y :: t, rfl, hz⟩

/-- A symbol that is not the left side of the pair stays, and the rule goes on behind it -/
theorem mergeAt_cons {a b : List α} {i : ℕ} {x : Sym α} {l : List (Sym α)}
    (hx : ∀ y ∈ l, x.1 < y.1) (h : ¬(x.2 = a ∧ Meets b l)) :
    mergeAt a b i (x :: l) = x :: mergeAt a b i l := by
  cases l with
  | nil => rfl
  | cons y t =>
    have h : ¬(x.2 = a ∧ y.2 = b) := fun g => h ⟨g.1, y, t, rfl, g.2⟩
    rw [mergeAt, if_neg h]
    split_ifs with e
    · rw [mergeAt_absent fun z hz => (e ▸ hx z hz).ne']
    · rfl

/-- The rule at the places `c`, one after the other -/
def sweep (a b : List α) (c : List ℕ) (l : List (Sym α)) : List (Sym α) :=
  c.foldl (fun l i => mergeAt a b i l) l

theorem sweep_cons {a b : List α} (ha : a ≠ []) {x : Sym α} : ∀ (c : List ℕ) {l : List (Sym α)},
    (∀ y ∈ l, x.1 < y.1) → ¬(x.2 = a ∧ Meets b l) → sweep a b c (x :: l) = x :: sweep a b c l
  | [], _, _, _ => rfl
  | i :: c, l, hx, h => by
    simp only [sweep, List.foldl_cons]
    rw [mergeAt_cons hx h]
    refine sweep_cons ha c (fun y hy => ?_) fun g => h ⟨g.1, meets_mergeAt ha g.2⟩
    obtain ⟨w, hw, e⟩ := places_mergeAt hy
    exact e ▸ hx w hw

theorem sweep_absent {a b : List α} {l : List (Sym α)} : ∀ (c : List ℕ),
    (∀ i ∈ c, ∀ x ∈ l, x.1 ≠ i) → sweep a b c l = l
  | [], _ => rfl
  | i :: c, h => by
    simp only [sweep, List.foldl_cons]
    rw [mergeAt_absent (h i (by simp))]
    exact sweep_absent c fun j hj => h j (by simp [hj])

omit [DecidableEq α] in
theorem adj_place {l : List (Sym α)} : ∀ {e : Entry α}, e ∈ adj l → ∃ x ∈ l, x.1 = e.1 := by
  induction l with
  | nil => intro e h; simp [adj] at h
  | cons x l ih =>
    intro e h
    cases l with
    | nil => simp [adj] at h
    | cons y t =>
      rcases List.mem_cons.1 h with rfl | h
      · exact ⟨x, by simp, rfl⟩
      · obtain ⟨w, hw, g⟩ := ih h
        exact ⟨w, List.mem_cons_of_mem _ hw, g⟩

/-- The places in order, with every place of the pair among them, give the plain walk. More places
than those do no harm. -/
theorem sweep_is_pass {a b : List α} (ha : a ≠ []) (hb : b ≠ []) : ∀ (l : List (Sym α)),
    Ordered l → ∀ c : List ℕ, c.Pairwise (· ≤ ·) →
      (∀ e ∈ adj l, e.2 = (a, b) → e.1 ∈ c) → sweep a b c l = pass a b l
  | [], _, c, _, _ => sweep_absent c (by simp)
  | [x], _, c, _, _ => by
    have h := sweep_cons (b := b) ha (x := x) c (l := []) (by simp)
      (by rintro ⟨-, y, t, e, -⟩; simp at e)
    rw [h, sweep_absent c (by simp)]
    rfl
  | x :: y :: t, hl, c, hc, full => by
    obtain ⟨hx, ht⟩ := List.pairwise_cons.1 hl
    rw [pass]
    split_ifs with m
    · have hi : x.1 ∈ c := full (x.1, x.2, y.2) (by simp [adj]) (by simp [m.1, m.2])
      obtain ⟨c1, c2, rfl, h1⟩ := List.eq_append_cons_of_mem hi
      have before : ∀ i ∈ c1, i < x.1 := fun i h =>
        lt_of_le_of_ne ((List.pairwise_append.1 hc).2.2 i h _ (by simp)) fun e => h1 (e ▸ h)
      have hx' : ∀ z ∈ t, x.1 < z.1 := fun z hz => hx z (by simp [hz])
      have step : sweep a b (c1 ++ x.1 :: c2) (x :: y :: t) =
          sweep a b c2 (mergeAt a b x.1 (sweep a b c1 (x :: y :: t))) := by
        simp [sweep, List.foldl_append]
      rw [step, sweep_absent c1, mergeAt, if_pos rfl, if_pos m,
        sweep_cons (x := (x.1, a ++ b)) (b := b) ha c2 hx']
      · congr 1
        refine sweep_is_pass ha hb t (List.pairwise_cons.1 ht).2 c2
          (List.pairwise_cons.1 (List.pairwise_append.1 hc).2.1).2 fun e he hk => ?_
        have hmem := full e (by
          cases t with
          | nil => simp [adj] at he
          | cons z s => simp [adj, he]) hk
        obtain ⟨w, hw, g⟩ := adj_place he
        have far : x.1 < e.1 := g ▸ hx' w hw
        rcases List.mem_append.1 hmem with h | h
        · exact absurd (before _ h) (by omega)
        · rcases List.mem_cons.1 h with h | h
          · omega
          · exact h
      · exact fun g => hb (List.append_right_eq_self.1 g.1)
      · intro i h z hz
        have := before i h
        rcases List.mem_cons.1 hz with rfl | hz
        · omega
        · have := hx z hz
          omega
    · rw [sweep_cons ha c hx]
      · congr 1
        exact sweep_is_pass ha hb (y :: t) ht c hc fun e he hk => full e (by simp [adj, he]) hk
      · rintro ⟨g, z, s, e, hz⟩
        obtain ⟨rfl, -⟩ := List.cons.inj e
        exact m ⟨g, hz⟩

/-- Where the pair does not stand, neither the walk nor any place changes the segment -/
theorem nothing_to_merge {a b : List α} : ∀ {l : List (Sym α)}, (∀ e ∈ adj l, e.2 ≠ (a, b)) →
    pass a b l = l ∧ ∀ i, mergeAt a b i l = l
  | [], _ => ⟨rfl, fun _ => rfl⟩
  | [_], _ => ⟨rfl, fun _ => rfl⟩
  | x :: y :: t, h => by
    have h0 : ¬(x.2 = a ∧ y.2 = b) := fun g =>
      h (x.1, x.2, y.2) (by simp [adj]) (by simp [g.1, g.2])
    obtain ⟨h1, h2⟩ := nothing_to_merge (l := y :: t) fun e he => h e (by simp [adj, he])
    exact ⟨by rw [pass, if_neg h0, h1], fun i => by rw [mergeAt, if_neg h0, h2, ite_self]⟩

/-- After the walk the pair stands nowhere: a second walk finds nothing, so walking until nothing is
found is walking once -/
theorem pass_leaves_none {a b : List α} (ha : a ≠ []) (hb : b ≠ []) : ∀ (l : List (Sym α)),
    (Meets b (pass a b l) → Meets b l) ∧ ∀ e ∈ adj (pass a b l), e.2 ≠ (a, b)
  | [] => ⟨id, by simp [pass, adj]⟩
  | [_] => ⟨id, by simp [pass, adj]⟩
  | x :: y :: t => by
    have cons : ∀ (z : Sym α) (s : List (Sym α)), ¬(z.2 = a ∧ Meets b s) →
        (∀ e ∈ adj s, e.2 ≠ (a, b)) → ∀ e ∈ adj (z :: s), e.2 ≠ (a, b) := by
      intro z s hz hs e he
      cases s with
      | nil => simp [adj] at he
      | cons w r =>
        rcases List.mem_cons.1 he with rfl | he
        · intro g
          simp only [Prod.mk.injEq] at g
          exact hz ⟨g.1, w, r, rfl, g.2⟩
        · exact hs e he
    rw [pass]
    split_ifs with m
    · refine ⟨?_, cons _ _ (fun g => hb (List.append_right_eq_self.1 g.1))
        (pass_leaves_none ha hb t).2⟩
      rintro ⟨z, s, e, hz⟩
      obtain ⟨rfl, -⟩ := List.cons.inj e
      exact absurd (List.append_left_eq_self.1 hz) ha
    · obtain ⟨h1, h2⟩ := pass_leaves_none ha hb (y :: t)
      refine ⟨?_, cons _ _ (fun g => ?_) h2⟩
      · rintro ⟨z, s, e, hz⟩
        obtain ⟨rfl, -⟩ := List.cons.inj e
        exact ⟨x, y :: t, rfl, hz⟩
      · obtain ⟨z, s, e, hz⟩ := h1 g.2
        obtain ⟨rfl, -⟩ := List.cons.inj e
        exact m ⟨g.1, hz⟩

/-- A merge makes no neighbours but those it notes -/
theorem new_pairs_are_noted {a b : List α} {i : ℕ} : ∀ {l : List (Sym α)} {e : Entry α},
    e ∈ adj (mergeAt a b i l) → e ∈ adj l ∨ e.1 = i ∨ e.2.2 = a ++ b
  | [], _, h => .inl h
  | [_], _, h => .inl h
  | x :: y :: t, e, h => by
    rw [mergeAt] at h
    split_ifs at h with h1 m
    · cases t with
      | nil => simp [adj] at h
      | cons z s =>
        rcases List.mem_cons.1 h with rfl | h
        · exact .inr (.inl h1)
        · exact .inl (by simp [adj, h])
    · exact .inl h
    · have head : ∀ s, mergeAt a b i (y :: t) = s → e ∈ adj (x :: s) →
          (e ∈ adj s) ∨ e ∈ adj (x :: y :: t) ∨ e.2.2 = a ++ b := by
        intro s hs he
        cases t with
        | nil => subst hs; exact .inr (.inl he)
        | cons z r =>
          rw [mergeAt] at hs
          split_ifs at hs <;> subst hs <;> rcases List.mem_cons.1 he with rfl | he
          · exact .inr (.inr rfl)
          · exact .inl he
          · exact .inr (.inl (by simp [adj]))
          · exact .inl he
          · exact .inr (.inl (by simp [adj]))
          · exact .inl he
      rcases head _ rfl h with h | h | h
      · rcases new_pairs_are_noted h with h | h
        · exact .inl (by simp [adj, h])
        · exact .inr h
      · exact .inl h
      · exact .inr (.inr h)

theorem noted {a b : List α} {i : ℕ} {l : List (Sym α)} {e : Entry α}
    (h : e ∈ adj (mergeAt a b i l)) : e ∈ adj l ∨ e ∈ news a b i l := by
  by_cases same : mergeAt a b i l = l
  · exact .inl (same ▸ h)
  · rcases new_pairs_are_noted h with g | g
    · exact .inl g
    · exact .inr (by simp [news, same, h, g])

/-- `apply_rule`: take the places of the pair out of the index, sort them, visit each one in every
segment, and note the new neighbours -/
def applyRule (s : List (List (Sym α)) × List (Entry α)) (r : List α × List α) :
    List (List (Sym α)) × List (Entry α) :=
  (((s.2.filter (·.2 = r)).map (·.1)).mergeSort (· ≤ ·)).foldl
    (fun s i => (s.1.map (mergeAt r.1 r.2 i), s.2 ++ s.1.flatMap (news r.1 r.2 i)))
    (s.1, s.2.filter (·.2 ≠ r))

/-- The index knows every pair of neighbours -/
def Complete (s : List (List (Sym α)) × List (Entry α)) : Prop :=
  ∀ l ∈ s.1, Ordered l ∧ ∀ e ∈ adj l, e ∈ s.2

theorem visits {a b : List α} : ∀ (c : List ℕ) (segs : List (List (Sym α))) 
    (index : List (Entry α)), (∀ l ∈ segs, Ordered l ∧ ∀ e ∈ adj l, e ∈ index ∨ e.2 = (a, b)) →
    let s := c.foldl (fun s i =>
      (s.1.map (mergeAt a b i), s.2 ++ s.1.flatMap (news a b i))) (segs, index)
    s.1 = segs.map (sweep a b c) ∧ ∀ l ∈ s.1, Ordered l ∧ ∀ e ∈ adj l, e ∈ s.2 ∨ e.2 = (a, b)
  | [], segs, index, h => ⟨(List.map_id segs).symm, h⟩
  | i :: c, segs, index, h => by
    have next := visits c (segs.map (mergeAt a b i)) (index ++ segs.flatMap (news a b i)) (by
      intro l hl
      obtain ⟨m, hm, rfl⟩ := List.mem_map.1 hl
      refine ⟨ordered_mergeAt (h m hm).1, fun e he => ?_⟩
      rcases noted he with g | g
      · rcases (h m hm).2 e g with g | g
        · exact .inl (List.mem_append_left _ g)
        · exact .inr g
      · exact .inl (List.mem_append_right _ (List.mem_flatMap.2 ⟨m, hm, g⟩)))
    refine ⟨?_, next.2⟩
    have := next.1
    simp only [List.foldl_cons] at this ⊢
    rw [this, List.map_map]
    rfl

/-- One rule: the segments of the plain walk, and the index still knows every pair -/
theorem one_rule {s : List (List (Sym α)) × List (Entry α)} (h : Complete s)
    (letters : ∀ l ∈ s.1, ∀ x ∈ l, x.2 ≠ []) (r : List α × List α) :
    (applyRule s r).1 = s.1.map (pass r.1 r.2) ∧ Complete (applyRule s r) := by
  obtain ⟨segs, index⟩ := s
  obtain ⟨a, b⟩ := r
  set c := ((index.filter (·.2 = (a, b))).map (·.1)).mergeSort (· ≤ ·) with hc
  have sorted : c.Pairwise (· ≤ ·) := by
    simpa using List.pairwise_mergeSort (le := fun x y : ℕ => decide (x ≤ y))
      (by intro x y z; simpa using le_trans) (by intro x y; simpa using le_total x y) _
  have inside : ∀ l ∈ segs, ∀ e ∈ adj l, e.2 = (a, b) → e.1 ∈ c := fun l hl e he hk =>
    (List.mergeSort_perm _ _).mem_iff.2 (List.mem_map.2 ⟨e, by simp [(h l hl).2 e he, hk], rfl⟩)
  have v := visits (a := a) (b := b) c segs (index.filter (·.2 ≠ (a, b))) fun l hl =>
    ⟨(h l hl).1, fun e he => by
      by_cases hk : e.2 = (a, b)
      · exact .inr hk
      · exact .inl (by simp [(h l hl).2 e he, hk])⟩
  have one : ∀ l ∈ segs, sweep a b c l = pass a b l ∧ ∀ e ∈ adj (pass a b l), e.2 ≠ (a, b) := by
    intro l hl
    by_cases sides : a ≠ [] ∧ b ≠ []
    · exact ⟨sweep_is_pass sides.1 sides.2 l (h l hl).1 c sorted (inside l hl),
        (pass_leaves_none sides.1 sides.2 l).2⟩
    · -- a rule with an empty side fits no symbol
      have none_ : ∀ {l : List (Sym α)}, (∀ x ∈ l, x.2 ≠ []) → ∀ e ∈ adj l, e.2 ≠ (a, b) := by
        intro l
        induction l with
        | nil => intro _ e he; simp [adj] at he
        | cons x l ih =>
          intro hl e he
          cases l with
          | nil => simp [adj] at he
          | cons y t =>
            rcases List.mem_cons.1 he with rfl | he
            · intro g
              simp only [Prod.mk.injEq] at g
              exact sides ⟨g.1 ▸ hl x (by simp), g.2 ▸ hl y (by simp)⟩
            · exact ih (fun z hz => hl z (List.mem_cons_of_mem _ hz)) e he
      have n := nothing_to_merge (none_ (letters l hl))
      refine ⟨?_, n.1.symm ▸ none_ (letters l hl)⟩
      rw [n.1]
      have : ∀ c : List ℕ, sweep a b c l = l := by
        intro c
        induction c with
        | nil => rfl
        | cons i c ih => simp only [sweep, List.foldl_cons, n.2 i] at ih ⊢; exact ih
      exact this c
  have first : (applyRule (segs, index) (a, b)).1 = segs.map (pass a b) :=
    v.1.trans (List.map_congr_left fun l hl => (one l hl).1)
  refine ⟨first, fun l hl => ⟨(v.2 l hl).1, fun e he => ?_⟩⟩
  refine ((v.2 l hl).2 e he).resolve_right ?_
  rw [first] at hl
  obtain ⟨m, hm, rfl⟩ := List.mem_map.1 hl
  exact (one m hm).2 e he

theorem letters_pass {a b : List α} : ∀ {l : List (Sym α)}, (∀ x ∈ l, x.2 ≠ []) →
    ∀ x ∈ pass a b l, x.2 ≠ []
  | [], h => h
  | [_], h => h
  | x :: y :: t, h => by
    rw [pass]
    split_ifs with m
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · have := h x (by simp)
        simp [← m.1, this]
      · exact letters_pass (fun w hw => h w (by simp [hw])) z hz
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact h z (by simp)
      · exact letters_pass (fun w hw => h w (List.mem_cons_of_mem _ hw)) z hz

/-- All rules, one after the other: every segment ends as in the plain sweep. The index begins with
all pairs of neighbours, and every symbol begins with one character. -/
theorem same_tokens : ∀ (rules : List (List α × List α)) (s : List (List (Sym α)) × List (Entry α)),
    Complete s → (∀ l ∈ s.1, ∀ x ∈ l, x.2 ≠ []) →
      (rules.foldl applyRule s).1 = s.1.map fun l => rules.foldl (fun l r => pass r.1 r.2 l) l
  | [], s, _, _ => by simp
  | r :: rules, s, h, letters => by
    obtain ⟨h1, h2⟩ := one_rule h letters r
    have := same_tokens rules (applyRule s r) h2 (by
      rw [h1]
      intro l hl
      obtain ⟨m, hm, rfl⟩ := List.mem_map.1 hl
      exact letters_pass (letters m hm))
    rw [List.foldl_cons, this, h1, List.map_map]
    rfl

/-- `a a a` under the rule `a a` gives `aa a`: the leftmost place first -/
example : (([([97], [97])] : List (List ℕ × List ℕ)).foldl applyRule
    ([[(0, [97]), (1, [97]), (2, [97])]], [(1, [97], [97]), (0, [97], [97])])).1 =
      [[(0, [97, 97]), (2, [97])]] := by
  refine (same_tokens _ _ ?_ ?_).trans ?_
  · refine List.forall_mem_singleton.2 ⟨by simp [Ordered], ?_⟩
    decide
  · decide
  · decide

end ProvableContracts.MergeSweep

/-!
## Cases for one rule after the other

Lean checks them below; the test `bpe_encode_gives_the_proved_cases` reads the same lines. A case
is: the rules, the text, its tokens. The table covers the plain walk
and the indexed sweep.
-/

namespace ProvableContracts.MergeSweep

def cases : List (List (String × String) × String × List String) :=
  [
  ([("a", "a")], "aaa", ["aa", "a"]),
  ([("a", "a")], "aaaaa", ["aa", "aa", "a"]),
  ([("a", "a"), ("aa", "a")], "aaa", ["aaa"]),
  ([("ab", "c"), ("a", "b")], "abc", ["ab", "c"]),
  ([("ab", "c"), ("a", "b"), ("ab", "c")], "abc", ["abc"]),
  ([], "abc", ["a", "b", "c"]),
  ([("b", "c"), ("a", "bc"), ("a", "b")], "abcab", ["abc", "ab"]),
  ([("a", "b"), ("b", "a")], "ababa", ["ab", "ab", "a"])]

def codes (s : String) : List ℕ := s.toList.map Char.toNat

def holds (c : List (String × String) × String × List String) : Bool :=
  let rules := c.1.map fun r => (codes r.1, codes r.2)
  let letters : List (Sym ℕ) := (codes c.2.1).zipIdx.map fun x => (x.2, [x.1])
  let want := c.2.2.map codes
  (rules.foldl (fun l r => pass r.1 r.2 l) letters).map (·.2) == want &&
    (rules.foldl applyRule ([letters], adj letters)).1.map (·.map (·.2)) == [want]

theorem cases_hold : ∀ c ∈ cases, holds c = true := by
  unfold holds applyRule
  simp only [List.mergeSort_eq_insertionSort]
  decide +kernel

end ProvableContracts.MergeSweep
