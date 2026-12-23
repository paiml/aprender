import ProvableContracts.Theorems.Autograd.GraphLayers

/-!
# Max-Row Aggregation Backward Step (`gnn/message.rs` `max_rows`)

Proves `RightBackward` for `gnn/message.rs` `max_rows` (used by `global_max_pool`,
`GraphSAGEConv`, `SAGEConv`, and `EdgeConv`) wherever every nonempty list attains its maximum
at a unique node index, and proves that an empty list gives `0`. Tie behaviour and
non-differentiability at a tie are proved in `GraphMaxTie.lean`.
-/

namespace ProvableContracts.Autograd

/-- Maximum of `v` over the indices in `l`, or `0` when `l` is empty (`gnn/message.rs`
`max_rows`). -/
noncomputable def listMax {N : Type*} [DecidableEq N] (v : N → ℝ) (l : List N) : ℝ :=
  if h : l.toFinset.Nonempty then l.toFinset.sup' h v else 0

/-- First index in `l` whose value under `v` equals `m`, or `none` (`list.iter().find(...)`
in `gnn/message.rs` `max_rows`). At a tie, the FIRST index in list order is picked. -/
noncomputable def firstEq {N : Type*} (v : N → ℝ) (m : ℝ) : List N → Option N
  | [] => none
  | i :: rest => if v i = m then some i else firstEq v m rest

/-- `gnn/message.rs` `max_rows`: entry `(r, d)` is the largest `x (i, d)` for `i ∈ lists r`,
or `0` when `lists r` is empty. -/
noncomputable def maxRows {N R D : Type*} [DecidableEq N]
    (lists : R → List N) (x : N × D → ℝ) (p : R × D) : ℝ :=
  listMax (fun i => x (i, p.2)) (lists p.1)

/-- Index picks built by `gnn/message.rs` `max_rows` for `take`: picks the FIRST index in
`lists p.1` attaining `maxRows lists x p` (so on a tie the first index in list order gets the
whole gradient), or `none` when `lists p.1` is empty. -/
noncomputable def maxRowsPick {N R D : Type*} [DecidableEq N]
    (lists : R → List N) (x : N × D → ℝ) (p : R × D) : Option (N × D) :=
  (firstEq (fun i => x (i, p.2)) (maxRows lists x p) (lists p.1)).map (fun i => (i, p.2))

/-- `gnn/message.rs` `max_rows`: an empty list (`h : lists r = []`) produces `0` (`lists`, `x`
fixed; when `h` fails, `maxRows` evaluates `listMax` via `Finset.sup'` over the list). -/
theorem maxRows_empty {N R D : Type*} [DecidableEq N]
    (lists : R → List N) (x : N × D → ℝ) (r : R) (d : D) (h : lists r = []) :
    maxRows lists x (r, d) = 0 := by
  unfold maxRows listMax; rw [h]; simp

example : maxRows (fun _ : Fin 1 => ([] : List (Fin 2)))
    (fun _ : Fin 2 × Fin 1 => (9 : ℝ)) (0, 0) = 0 :=
  maxRows_empty _ _ 0 0 rfl

private lemma listMax_eq_of_max {N : Type*} [DecidableEq N]
    (v : N → ℝ) (l : List N) (i : N) (hi : i ∈ l) (hmax : ∀ k ∈ l, v k ≤ v i) :
    listMax v l = v i := by
  unfold listMax
  have hne : l.toFinset.Nonempty := ⟨i, List.mem_toFinset.mpr hi⟩
  rw [dif_pos hne]
  exact le_antisymm
    (Finset.sup'_le hne _ fun k hk => hmax k (List.mem_toFinset.mp hk))
    (Finset.le_sup' v (List.mem_toFinset.mpr hi))

private lemma firstEq_unique_max {N : Type*} (v : N → ℝ) (l : List N) (i : N)
    (hi : i ∈ l) (huniq : ∀ k ∈ l, k ≠ i → v k < v i) :
    firstEq v (v i) l = some i := by
  induction l with
  | nil => cases hi
  | cons a rest ih =>
    unfold firstEq
    by_cases hai : a = i
    · subst hai; rw [if_pos rfl]
    · have hlt : v a < v i := huniq a (List.mem_cons.mpr (Or.inl rfl)) hai
      rw [if_neg (ne_of_lt hlt)]
      have hi' : i ∈ rest := (List.mem_cons.mp hi).resolve_left (Ne.symm hai)
      exact ih hi' fun k hk hki => huniq k (List.mem_cons.mpr (Or.inr hk)) hki

private lemma eventually_all_finset {α β : Type*} {l : Filter α} (s : Finset β)
    {P : β → α → Prop} (h : ∀ b ∈ s, ∀ᶠ a in l, P b a) :
    ∀ᶠ a in l, ∀ b ∈ s, P b a := by
  letI : DecidableEq β := fun a b => Classical.propDecidable (a = b)
  induction s using Finset.induction_on with
  | empty => exact Filter.Eventually.of_forall fun _ _ hb => by simp at hb
  | insert b s _ ih =>
    have hb := h b (Finset.mem_insert_self b s)
    have hs := ih fun c hc => h c (Finset.mem_insert_of_mem hc)
    exact (hb.and hs).mono fun a ha c hc => by
      rcases Finset.mem_insert.mp hc with rfl | hc'
      · exact ha.1
      · exact ha.2 c hc'

private lemma eventually_lt_list {ι : Type*} [Fintype ι] {x : ι → ℝ} (a : ι)
    (l : List ι) (hl : ∀ b ∈ l, b ≠ a → x b < x a) :
    ∀ᶠ y in nhds x, ∀ b ∈ l, b ≠ a → y b < y a := by
  induction l with
  | nil => exact Filter.Eventually.of_forall fun _ _ h => by simp at h
  | cons b rest ih =>
    have hrest := ih fun c hc => hl c (List.mem_cons.mpr (Or.inr hc))
    by_cases hba : b = a
    · exact hrest.mono fun y hy c hc hca => by
        rcases List.mem_cons.mp hc with rfl | hc'
        · exact absurd hba hca
        · exact hy c hc' hca
    · have hb : ∀ᶠ y in nhds x, y b < y a :=
        (isOpen_lt (continuous_apply b) (continuous_apply a)).mem_nhds
          (hl b (List.mem_cons.mpr (Or.inl rfl)) hba)
      exact (hb.and hrest).mono fun y hy c hc hca => by
        rcases List.mem_cons.mp hc with rfl | hc'
        · exact hy.1
        · exact hy.2 c hc' hca

/-- `gnn/message.rs` `max_rows`: when every nonempty list attains its maximum at a unique node
index for each feature (`huniq`), `takeBwd (maxRowsPick lists x)` is the right backward step of
`maxRows lists` at `x` (`lists` fixed; empty lists pick `none` and see `maxRows_empty`). When
`huniq` fails (two distinct nodes in some `lists r` tie for the maximum at some feature), the
code sends the whole gradient to the FIRST maximizing index in list order, and
`maxRows_distinct_tie_no_rightBackward` shows no right backward step exists at all (a repeated
single node such as `[0, 0]` still meets `huniq`). -/
theorem maxRows_rightBackward {N R D : Type*}
    [Fintype N] [Fintype R] [Fintype D] [DecidableEq N] [DecidableEq D]
    (lists : R → List N) (x : N × D → ℝ)
    (huniq : ∀ (r : R) (d : D), lists r ≠ [] →
      ∃ i ∈ lists r, ∀ k ∈ lists r, k ≠ i → x (k, d) < x (i, d)) :
    RightBackward (maxRows lists) (takeBwd (maxRowsPick lists x)) x := by
  have hcoord (p : R × D) :
      ∀ᶠ y in nhds x, maxRows lists y p = take (maxRowsPick lists x) y p := by
    rcases p with ⟨r, d⟩
    cases hl : lists r with
    | nil =>
      refine Filter.Eventually.of_forall fun y => ?_
      unfold maxRows take maxRowsPick; rw [hl]; simp [listMax, firstEq]
    | cons _ _ =>
      obtain ⟨i, hi, hlt⟩ := huniq r d (by simp [hl])
      have hmx : maxRows lists x (r, d) = x (i, d) :=
        listMax_eq_of_max _ _ i hi fun k hk => by
          by_cases hki : k = i
          · rw [hki]
          · exact le_of_lt (hlt k hk hki)
      have hpick : maxRowsPick lists x (r, d) = some (i, d) := by
        unfold maxRowsPick
        rw [hmx, firstEq_unique_max (fun k => x (k, d)) (lists r) i hi hlt]; rfl
      have hev := eventually_lt_list (i, d) ((lists r).map (fun k => (k, d))) fun q hq hqi => by
        rcases List.mem_map.mp hq with ⟨k, hk, rfl⟩
        exact hlt k hk fun hki => hqi (by rw [hki])
      exact hev.mono fun y hy => by
        unfold take; rw [hpick]
        exact listMax_eq_of_max (fun k => y (k, d)) (lists r) i hi fun k hk => by
          by_cases hki : k = i
          · rw [hki]
          · exact le_of_lt (hy (k, d) (List.mem_map.mpr ⟨k, hk, rfl⟩) fun h =>
              hki (congrArg Prod.fst h))
  have hall := eventually_all_finset (Finset.univ : Finset (R × D)) fun p _ => hcoord p
  intro g
  refine (take_rightBackward (maxRowsPick lists x) x g).congr_of_eventuallyEq ?_
  exact hall.mono fun y hy => Finset.sum_congr rfl fun p _ => by rw [hy p (Finset.mem_univ p)]

example :
    let lists : Fin 1 → List (Fin 2) := fun _ => [0, 1]
    let x : Fin 2 × Fin 1 → ℝ := fun p => if p.1 = 0 then 2 else 5
    RightBackward (maxRows lists) (takeBwd (maxRowsPick lists x)) x := by
  intro lists x
  refine maxRows_rightBackward lists x fun _ _ _ => ⟨1, by simp [lists], fun k hk hne => ?_⟩
  have hk0 : k = 0 := (by simpa [lists] using hk : k = 0 ∨ k = 1).resolve_right hne
  subst hk0; have h10 : (1 : Fin 2) ≠ 0 := by decide
  dsimp only [x]; rw [if_pos (rfl : (0 : Fin 2) = 0), if_neg h10]; norm_num

end ProvableContracts.Autograd
