import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.Order.BigOperators.Group.List

/-!
# The tiled online softmax

Models `OwnedQuantizedModel::online_softmax` and `standard_softmax` of
`crates/aprender-serve/src/gguf/inference/forward/attention.rs` over the reals. The scan goes through
the scores tile by tile and keeps the largest score so far and the sum of `exp (x - max)`. `none` is
the start value `f32::NEG_INFINITY`: `exp` of `-∞` minus a score is 0, so the first rescale gives 0.
-/

namespace ProvableContracts.Softmax.OnlineScan

/-- The tiles `scores[tile_start..tile_end]` for `(0..n).step_by(tile_size.max(1))` -/
def tiles {α : Type} (t : ℕ) (xs : List α) : List (List α) :=
  if _ : xs = [] then [] else xs.take (max t 1) :: tiles t (xs.drop (max t 1))
termination_by xs.length
decreasing_by
  have := List.length_pos_iff.mpr (by assumption)
  simp only [List.length_drop]; omega

/-- `f32::max`, from `NEG_INFINITY` on -/
noncomputable def maxStep : Option ℝ → ℝ → Option ℝ
  | none, x => some x
  | some m, x => some (max m x)

/-- `iter().cloned().fold(f32::NEG_INFINITY, f32::max)` -/
noncomputable def largest (xs : List ℝ) : Option ℝ := xs.foldl maxStep none

/-- `for &s in tile { global_sum += (s - global_max).exp(); }` -/
noncomputable def addExps (m d : ℝ) (tile : List ℝ) : ℝ :=
  tile.foldl (fun d s => d + Real.exp (s - m)) d

/-- One round of the first pass on `(global_max, global_sum)` -/
noncomputable def tileStep (st : Option ℝ × ℝ) (tile : List ℝ) : Option ℝ × ℝ :=
  match st.1, largest tile with
  | none, some l => (some l, addExps l (st.2 * 0) tile)
  | some m, some l =>
    if m < l then (some l, addExps l (st.2 * Real.exp (m - l)) tile)
    else (some m, addExps m st.2 tile)
  | _, none => st

/-- The state after the first `k` tiles -/
noncomputable def scan (t : ℕ) (xs : List ℝ) (k : ℕ) : Option ℝ × ℝ :=
  ((tiles t xs).take k).foldl tileStep (none, 0)

/-- `(s - max).exp() / sum` for every score -/
noncomputable def normalize (st : Option ℝ × ℝ) (xs : List ℝ) : List ℝ :=
  match st.1 with
  | none => []
  | some m => xs.map fun x => Real.exp (x - m) / st.2

/-- `online_softmax` -/
noncomputable def online (t : ℕ) (xs : List ℝ) : List ℝ :=
  normalize (scan t xs (tiles t xs).length) xs

/-- `standard_softmax` -/
noncomputable def standard (xs : List ℝ) : List ℝ :=
  match largest xs with
  | none => []
  | some m => xs.map fun x => Real.exp (x - m) / (xs.map fun y => Real.exp (y - m)).sum

/-- `st` holds the largest of the scores `seen` and the sum of their exponentials, taken from it -/
def Good (seen : List ℝ) (st : Option ℝ × ℝ) : Prop :=
  match st.1 with
  | none => seen = [] ∧ st.2 = 0
  | some m => (m ∈ seen ∧ ∀ x ∈ seen, x ≤ m) ∧ st.2 = (seen.map fun x => Real.exp (x - m)).sum

theorem largest_from (xs : List ℝ) (m : ℝ) :
    ∃ l, xs.foldl maxStep (some m) = some l ∧ (l = m ∨ l ∈ xs) ∧ m ≤ l ∧ ∀ x ∈ xs, x ≤ l := by
  induction xs generalizing m with
  | nil => exact ⟨m, rfl, Or.inl rfl, le_refl _, by simp⟩
  | cons a xs ih =>
    obtain ⟨l, h1, h2, h3, h4⟩ := ih (max m a)
    refine ⟨l, h1, ?_, (le_max_left _ _).trans h3, ?_⟩
    · rcases h2 with h2 | h2
      · rcases max_choice m a with h | h
        · exact Or.inl (h2.trans h)
        · exact Or.inr (by rw [h2, h]; exact List.mem_cons_self)
      · exact Or.inr (List.mem_cons_of_mem _ h2)
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact (le_max_right _ _).trans h3
      · exact h4 x hx

theorem largest_spec (xs : List ℝ) (h : xs ≠ []) :
    ∃ l, largest xs = some l ∧ l ∈ xs ∧ ∀ x ∈ xs, x ≤ l := by
  cases xs with
  | nil => exact absurd rfl h
  | cons a xs =>
    obtain ⟨l, h1, h2, h3, h4⟩ := largest_from xs a
    refine ⟨l, h1, ?_, ?_⟩
    · rcases h2 with rfl | h2
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ h2
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact h3
      · exact h4 x hx

theorem addExps_eq (m : ℝ) (tile : List ℝ) (d : ℝ) :
    addExps m d tile = d + (tile.map fun x => Real.exp (x - m)).sum := by
  unfold addExps
  induction tile generalizing d with
  | nil => simp
  | cons a tile ih => simp [ih, add_assoc]

theorem sum_rescale (xs : List ℝ) (m l : ℝ) :
    (xs.map fun x => Real.exp (x - m)).sum * Real.exp (m - l) =
      (xs.map fun x => Real.exp (x - l)).sum := by
  rw [← List.sum_map_mul_right]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  rw [← Real.exp_add]; congr 1; ring

-- Status: proved
/-- **The update of the normalizer.** After a tile the new maximum is the larger of the old one and the
largest score of the tile, and the new sum is the old one times `exp (old max - new max)` plus the
exponentials of the tile. For tiles of one score this is the update rule of the contract. -/
theorem normalizer_update (m d : ℝ) (tile : List ℝ) (h : tile ≠ []) :
    ∃ l, largest tile = some l ∧
      tileStep (some m, d) tile = (some (max m l),
        d * Real.exp (m - max m l) + (tile.map fun x => Real.exp (x - max m l)).sum) := by
  obtain ⟨l, hl, -, -⟩ := largest_spec tile h
  refine ⟨l, hl, ?_⟩
  simp only [tileStep, hl]
  split_ifs with hlt
  · rw [max_eq_right hlt.le, addExps_eq]
  · rw [max_eq_left (not_lt.mp hlt), addExps_eq, sub_self, Real.exp_zero, mul_one]

theorem step_good (seen tile : List ℝ) (st : Option ℝ × ℝ) (h : tile ≠ []) (hg : Good seen st) :
    Good (seen ++ tile) (tileStep st tile) := by
  obtain ⟨o, d⟩ := st
  cases o with
  | none =>
    obtain ⟨rfl, hd⟩ := hg
    obtain ⟨l, hl, hm, hub⟩ := largest_spec tile h
    simp only [tileStep, hl, Good, List.nil_append]
    exact ⟨⟨hm, hub⟩, by rw [addExps_eq]; simp⟩
  | some m =>
    obtain ⟨⟨hm, hub⟩, hd⟩ := hg
    obtain ⟨l, hl, hstep⟩ := normalizer_update m d tile h
    obtain ⟨l', hl', hlm, hlub⟩ := largest_spec tile h
    obtain rfl : l' = l := Option.some.inj (hl'.symm.trans hl)
    rw [hstep]
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · rcases max_choice m l' with e | e <;> rw [e]
      · exact List.mem_append_left _ hm
      · exact List.mem_append_right _ hlm
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact (hub x hx).trans (le_max_left _ _)
      · exact (hlub x hx).trans (le_max_right _ _)
    · change d * _ + _ = _
      change d = _ at hd
      rw [hd, sum_rescale, List.map_append, List.sum_append]

theorem tiles_nil {α : Type} (t : ℕ) : tiles t ([] : List α) = [] := by
  rw [tiles]; simp

theorem tiles_ne {α : Type} (t : ℕ) (xs : List α) (h : xs ≠ []) :
    tiles t xs = xs.take (max t 1) :: tiles t (xs.drop (max t 1)) := by
  rw [tiles]; simp [h]

theorem tiles_drop {α : Type} (t k : ℕ) (xs : List α) :
    (tiles t xs).drop k = tiles t (xs.drop (k * max t 1)) := by
  induction k generalizing xs with
  | zero => simp
  | succ k ih =>
    by_cases h : xs = []
    · subst h; simp [tiles_nil]
    · rw [tiles_ne t xs h, List.drop_succ_cons, ih, List.drop_drop]
      congr 2; ring

theorem tiles_take {α : Type} (t k : ℕ) (xs : List α) :
    ((tiles t xs).take k).flatten = xs.take (k * max t 1) := by
  induction k generalizing xs with
  | zero => simp
  | succ k ih =>
    by_cases h : xs = []
    · subst h; simp [tiles_nil]
    · rw [tiles_ne t xs h, List.take_succ_cons, List.flatten_cons, ih,
        show (k + 1) * max t 1 = max t 1 + k * max t 1 by ring, List.take_add]

theorem tiles_flatten {α : Type} (t : ℕ) (xs : List α) : (tiles t xs).flatten = xs := by
  have h := tiles_take t (max (tiles t xs).length xs.length) xs
  rw [List.take_of_length_le (le_max_left _ _), List.take_of_length_le] at h
  · exact h
  · exact (le_max_right _ _).trans (Nat.le_mul_of_pos_right _ (by omega))

theorem tiles_nonempty {α : Type} (t : ℕ) (xs : List α) : ∀ b ∈ tiles t xs, b ≠ [] := by
  induction hn : xs.length using Nat.strong_induction_on generalizing xs with
  | _ n ih =>
    by_cases h : xs = []
    · subst h; simp [tiles_nil]
    · have hp := List.length_pos_iff.mpr h
      rw [tiles_ne t xs h]
      intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · intro e
        have := congrArg List.length e
        simp only [List.length_take, List.length_nil] at this; omega
      · exact ih _ (by rw [List.length_drop]; omega) (xs.drop (max t 1)) rfl b hb

-- Status: proved
/-- **The loop invariant.** After `k` tiles the state holds the largest of the scores seen so far, which
are the first `k * tile_size`, and the sum of `exp (x - max)` over them. -/
theorem scan_holds_max_and_sum (t : ℕ) (xs : List ℝ) (k : ℕ) :
    Good (xs.take (k * max t 1)) (scan t xs k) := by
  rw [← tiles_take]
  unfold scan
  have h : ∀ (bs : List (List ℝ)) (seen : List ℝ) (st : Option ℝ × ℝ), (∀ b ∈ bs, b ≠ []) →
      Good seen st → Good (seen ++ bs.flatten) (bs.foldl tileStep st) := by
    intro bs
    induction bs with
    | nil => intro seen st _ hg; simpa using hg
    | cons b bs ih =>
      intro seen st hb hg
      rw [List.flatten_cons, ← List.append_assoc]
      exact ih _ _ (fun c hc => hb c (List.mem_cons_of_mem _ hc))
        (step_good seen b st (hb b List.mem_cons_self) hg)
  have := h ((tiles t xs).take k) [] (none, 0)
    (fun b hb => tiles_nonempty t xs b (List.mem_of_mem_take hb)) ⟨rfl, rfl⟩
  simpa using this

-- Status: proved
/-- **The loop ends.** After `k` tiles `n - k * tile_size` scores are left. While some are left the next
tile takes at least one of them. When the tiles are used up, none is left. -/
theorem tiles_use_up_the_scores {α : Type} (t : ℕ) (xs : List α) (k : ℕ) :
    ((tiles t xs).drop k).flatten.length = xs.length - k * max t 1 ∧
      (k < (tiles t xs).length → ((tiles t xs).drop (k + 1)).flatten.length <
        ((tiles t xs).drop k).flatten.length) ∧
      ((tiles t xs).drop (tiles t xs).length).flatten.length = 0 := by
  refine ⟨by rw [tiles_drop, tiles_flatten, List.length_drop], fun h => ?_, by simp⟩
  rw [List.drop_eq_getElem_cons h, List.flatten_cons, List.length_append]
  have := List.length_pos_iff.mpr (tiles_nonempty t xs _ (List.getElem_mem h))
  omega

theorem exps_pos (xs : List ℝ) (h : xs ≠ []) (m : ℝ) :
    0 < (xs.map fun x => Real.exp (x - m)).sum := by
  refine List.sum_pos _ ?_ (by simpa using h)
  intro y hy
  obtain ⟨x, -, rfl⟩ := List.mem_map.mp hy
  exact Real.exp_pos _

theorem quotient_free_of_max (xs : List ℝ) (m : ℝ) :
    (xs.map fun x => Real.exp (x - m) / (xs.map fun y => Real.exp (y - m)).sum) =
      xs.map fun x => Real.exp x / (xs.map Real.exp).sum := by
  refine List.map_congr_left fun x _ => ?_
  have h : (xs.map fun y => Real.exp (y - m)).sum = (xs.map Real.exp).sum * Real.exp (-m) := by
    rw [← List.sum_map_mul_right]
    congr 1
    exact List.map_congr_left fun y _ => by rw [← Real.exp_add]; congr 1
  rw [h, sub_eq_add_neg, Real.exp_add, mul_div_mul_right _ _ (Real.exp_pos _).ne']

-- Status: proved
/-- **Online equals standard.** For every tile size and all scores the two functions give the same
list, and it is the softmax `exp x / Σ exp y`. -/
theorem online_is_standard (t : ℕ) (xs : List ℝ) :
    online t xs = standard xs ∧
      online t xs = xs.map fun x => Real.exp x / (xs.map Real.exp).sum := by
  have on : online t xs = xs.map fun x => Real.exp x / (xs.map Real.exp).sum := by
    have hg := scan_holds_max_and_sum t xs (tiles t xs).length
    rw [← tiles_take, List.take_length, tiles_flatten] at hg
    unfold online normalize
    revert hg
    generalize scan t xs (tiles t xs).length = st
    obtain ⟨o, d⟩ := st
    cases o with
    | none => rintro ⟨rfl, -⟩; rfl
    | some m =>
      rintro ⟨-, hd⟩
      change d = _ at hd
      change (xs.map fun x => Real.exp (x - m) / d) = _
      rw [hd]; exact quotient_free_of_max xs m
  refine ⟨on.trans ?_, on⟩
  by_cases h : xs = []
  · subst h; rfl
  · obtain ⟨l, hl, -⟩ := largest_spec xs h
    rw [standard, hl]; exact (quotient_free_of_max xs l).symm

-- Status: proved
/-- **The weights sum to 1**, one for each score. -/
theorem weights_sum_to_one (t : ℕ) (xs : List ℝ) (h : xs ≠ []) :
    (online t xs).length = xs.length ∧ (online t xs).sum = 1 := by
  rw [(online_is_standard t xs).2]
  refine ⟨List.length_map _, ?_⟩
  have hp := exps_pos xs h 0
  simp only [sub_zero] at hp
  simp only [div_eq_mul_inv]
  rw [List.sum_map_mul_right]
  exact mul_inv_cancel₀ hp.ne'

-- Status: proved
/-- **Every weight is positive**, however far its score lies below the largest. -/
theorem weights_positive (t : ℕ) (xs : List ℝ) : ∀ w ∈ online t xs, 0 < w := by
  rw [(online_is_standard t xs).2]
  intro w hw
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hw
  have hp := exps_pos xs (List.ne_nil_of_mem hx) 0
  simp only [sub_zero] at hp
  exact div_pos (Real.exp_pos _) hp

-- Status: proved
/-- **A larger score gets a larger weight.** -/
theorem order_is_kept (t : ℕ) (xs : List ℝ) (i j : ℕ) (a b : ℝ) (ha : xs[i]? = some a)
    (hb : xs[j]? = some b) (h : a < b) :
    ∃ p q, (online t xs)[i]? = some p ∧ (online t xs)[j]? = some q ∧ p < q := by
  rw [(online_is_standard t xs).2]
  have hp := exps_pos xs (List.ne_nil_of_mem (List.mem_of_getElem? ha)) 0
  simp only [sub_zero] at hp
  refine ⟨_, _, by rw [List.getElem?_map, ha]; rfl, by rw [List.getElem?_map, hb]; rfl, ?_⟩
  exact div_lt_div_of_pos_right (Real.exp_lt_exp.mpr h) hp

-- Status: proved
/-- **A shift of all scores changes nothing.** -/
theorem shift_changes_nothing (t : ℕ) (xs : List ℝ) (c : ℝ) :
    online t (xs.map (· + c)) = online t xs := by
  rw [(online_is_standard t _).2, (online_is_standard t xs).2, ← quotient_free_of_max xs (-c)]
  simp [List.map_map, Function.comp_def, sub_neg_eq_add]

/-- The positions of `scores` in the order in which `online_softmax` reads them: each tile for its
maximum and again for its sum, then all scores for the result -/
def reads (t n : ℕ) : List ℕ :=
  ((tiles t (List.range n)).map fun b => b ++ b).flatten ++ List.range n

-- Status: proved
/-- **Three reads per score.** Each of the `n` scores is read twice within its tile and once at the end,
whatever the tile size. Nothing past the scores is read. -/
theorem every_score_is_read_three_times (t n i : ℕ) :
    (reads t n).count i = if i < n then 3 else 0 := by
  have h : ∀ bs : List (List ℕ),
      ((bs.map fun b => b ++ b).flatten).count i = 2 * bs.flatten.count i := by
    intro bs
    induction bs with
    | nil => rfl
    | cons b bs ih =>
      simp only [List.map_cons, List.flatten_cons, List.count_append, ih]; ring
  have hc : (List.range n).count i = if i < n then 1 else 0 := by
    split_ifs with hi
    · exact List.count_eq_one_of_mem List.nodup_range (List.mem_range.mpr hi)
    · exact List.count_eq_zero_of_not_mem (fun hm => hi (List.mem_range.mp hm))
  rw [reads, List.count_append, h, tiles_flatten, hc]
  split_ifs <;> rfl

end ProvableContracts.Softmax.OnlineScan
