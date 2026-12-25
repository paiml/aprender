import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-!
# One draw of the sampler, and the greedy pick

`draw` sorts the logits, keeps the first `k` (top-k), of these the shortest leading part whose
probabilities reach `p` (top-p), and walks through the kept tokens until the sum of their
probabilities reaches the random number `r`. Here `xs` is the sorted list of (token, logit);
that the program may select the first `k` without sorting all is proved in `TopKSelect.lean`. The
numbers are real numbers: rounding, NaN and infinite logits are left out.
-/

namespace ProvableContracts.Sampling.SeededDraw

open MeasureTheory

/-- Tokens with a number each -/
abbrev Weighted (K : Type*) := List (ℕ × K)

abbrev Tokens := Weighted ℝ

/-- The softmax at temperature `T` -/
noncomputable def probs (T : ℝ) (xs : Tokens) : Tokens :=
  xs.map fun x => (x.1, Real.exp (x.2 / T) / (xs.map fun y => Real.exp (y.2 / T)).sum)

section
variable {K : Type*} [Field K] [LinearOrder K]

/-- How many tokens top-p keeps: up to the first one with which the sum reaches `p` -/
def cut (p : K) : K → Weighted K → ℕ
  | _, [] => 0
  | acc, x :: t => if p ≤ acc + x.2 then 1 else 1 + cut p (acc + x.2) t

def topK (k : ℕ) (xs : Weighted K) : Weighted K := if 0 < k then xs.take k else xs

/-- The walk: the first token with which the sum reaches `r` -/
def walk (r : K) : K → Weighted K → Option ℕ
  | _, [] => none
  | acc, x :: t => if r ≤ acc + x.2 then some x.1 else walk r (acc + x.2) t

end

noncomputable def kept (T : ℝ) (k : ℕ) (p : ℝ) (xs : Tokens) : Tokens :=
  if 0 < p ∧ p < 1 then (topK k xs).take (cut p 0 (probs T (topK k xs))) else topK k xs

/-- `draw`: if the walk ends without a token, the last one is taken -/
noncomputable def draw (T : ℝ) (k : ℕ) (p r : ℝ) (xs : Tokens) : ℕ :=
  (walk r 0 (probs T (kept T k p xs))).getD ((kept T k p xs).getLast?.elim 0 Prod.fst)

theorem sum_pos (T : ℝ) {xs : Tokens} (h : xs ≠ []) :
    0 < (xs.map fun y => Real.exp (y.2 / T)).sum :=
  List.sum_pos _ (fun a ha => by
    obtain ⟨y, -, rfl⟩ := List.mem_map.1 ha
    exact Real.exp_pos _) (by simpa using h)

theorem probs_pos {T : ℝ} {xs : Tokens} {x : ℕ × ℝ} (h : x ∈ probs T xs) : 0 < x.2 := by
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 h
  exact div_pos (Real.exp_pos _) (sum_pos T (List.ne_nil_of_mem hy))

theorem probs_sum (T : ℝ) {xs : Tokens} (h : xs ≠ []) : ((probs T xs).map Prod.snd).sum = 1 := by
  have share : ∀ (S : ℝ) (l : Tokens), ((l.map fun x => (x.1, Real.exp (x.2 / T) / S)).map
      Prod.snd).sum = (l.map fun y => Real.exp (y.2 / T)).sum / S := by
    intro S l
    induction l with
    | nil => simp
    | cons y t ih => simp only [List.map_cons, List.sum_cons, ih, add_div]
  rw [probs, share, div_self (sum_pos T h).ne']

theorem kept_ne_nil {T p : ℝ} {k : ℕ} {xs : Tokens} (h : xs ≠ []) : kept T k p xs ≠ [] := by
  have h1 : topK k xs ≠ [] := by
    unfold topK
    split
    · simp only [ne_eq, List.take_eq_nil_iff, not_or]
      exact ⟨by omega, h⟩
    · exact h
  unfold kept
  split
  · obtain ⟨x, t, hx⟩ := List.exists_cons_of_ne_nil h1
    rw [hx]
    simp only [probs, List.map_cons, cut]
    split <;> simp [Nat.add_comm 1]
  · exact h1

/-- The walk stops at a token exactly when `r` lies in the part of the line that belongs to it -/
theorem walk_iff {r : ℝ} {pre post : Tokens} {x : ℕ × ℝ}
    (hn : ((pre ++ x :: post).map Prod.fst).Nodup) (hp : ∀ y ∈ pre ++ x :: post, 0 < y.2) :
    ∀ acc, acc < r → (walk r acc (pre ++ x :: post) = some x.1 ↔
      acc + (pre.map Prod.snd).sum < r ∧ r ≤ acc + (pre.map Prod.snd).sum + x.2) := by
  have rest : ∀ (l : Tokens) (acc : ℝ), x.1 ∉ l.map Prod.fst → walk r acc l ≠ some x.1 := by
    intro l
    induction l with
    | nil => simp [walk]
    | cons y t ih =>
      intro acc h
      simp only [List.map_cons, List.mem_cons, not_or] at h
      rw [walk]
      split
      · simpa using Ne.symm h.1
      · exact ih _ h.2
  induction pre with
  | nil =>
    intro acc hr
    simp only [List.nil_append, List.map_cons, List.nodup_cons] at hn
    simp only [List.nil_append, walk, List.map_nil, List.sum_nil, add_zero]
    split
    · next h => simp [hr, h]
    · next h => simp [h, rest post _ hn.1]
  | cons y t ih =>
    intro acc hr
    simp only [List.cons_append, List.map_cons, List.nodup_cons] at hn
    have hy := hp y (by simp)
    have hs : 0 ≤ (t.map Prod.snd).sum := List.sum_nonneg (by
      intro a ha
      obtain ⟨z, hz, rfl⟩ := List.mem_map.1 ha
      exact (hp z (by simp [hz])).le)
    simp only [List.cons_append, walk, List.map_cons, List.sum_cons]
    split
    · next h =>
      have : y.1 ≠ x.1 := fun e => hn.1 (by simp [e])
      simp only [Option.some.injEq, this, false_iff, not_and]
      intro h1
      linarith
    · next h =>
      rw [ih hn.2 (fun z hz => hp z (by simp [List.mem_cons_of_mem _ hz])) _ (not_le.1 h)]
      constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith

theorem walk_ends {r : ℝ} : ∀ {l : Tokens} {acc : ℝ}, l ≠ [] → r ≤ acc + (l.map Prod.snd).sum →
    ∃ i ∈ l.map Prod.fst, walk r acc l = some i := by
  intro l
  induction l with
  | nil => intro _ h; exact absurd rfl h
  | cons y t ih =>
    intro acc _ h
    simp only [List.map_cons, List.sum_cons] at h
    rw [walk]
    split
    · exact ⟨y.1, by simp, rfl⟩
    · next hy =>
      have ht : t ≠ [] := by
        rintro rfl
        simp at h
        exact hy h
      obtain ⟨i, hi, hw⟩ := ih (acc := acc + y.2) ht (by linarith)
      exact ⟨i, by simp [hi], hw⟩

/-- Every draw is one of the kept tokens -/
theorem draw_is_kept {T p r : ℝ} {k : ℕ} {xs : Tokens} (h : xs ≠ []) (hr : r ≤ 1) :
    draw T k p r xs ∈ (kept T k p xs).map Prod.fst := by
  have hk := kept_ne_nil (T := T) (p := p) (k := k) h
  obtain ⟨i, hi, hw⟩ := walk_ends (r := r) (l := probs T (kept T k p xs)) (acc := 0)
    (by simpa [probs] using hk) (by rw [probs_sum T hk]; linarith)
  rw [draw, hw]
  simpa [probs, Function.comp_def] using hi

/-- The kept tokens are the first ones of the sorted list, with top-k at most `k` -/
theorem kept_is_a_leading_part (T p : ℝ) (k : ℕ) (xs : Tokens) :
    kept T k p xs <+: xs ∧ (0 < k → (kept T k p xs).length ≤ k) := by
  have h1 : topK k xs <+: xs := by
    unfold topK
    split
    · exact List.take_prefix _ _
    · exact List.prefix_rfl
  have h2 : kept T k p xs <+: topK k xs := by
    unfold kept
    split
    · exact List.take_prefix _ _
    · exact List.prefix_rfl
  refine ⟨h2.trans h1, fun hk => h2.length_le.trans ?_⟩
  rw [topK, if_pos hk]
  exact List.length_take_le _ _

/-- A token is drawn exactly when `r` lies in its own part of the line from 0 to 1. The parts follow
each other in the order of the kept tokens, and each is as long as the probability of its token. -/
theorem drawn_iff_in_its_part {T p r : ℝ} {k : ℕ} {xs pre post : Tokens} {x : ℕ × ℝ}
    (hn : (xs.map Prod.fst).Nodup) (hx : probs T (kept T k p xs) = pre ++ x :: post)
    (h0 : 0 < r) (h1 : r ≤ 1) :
    draw T k p r xs = x.1 ↔ (pre.map Prod.snd).sum < r ∧ r ≤ (pre.map Prod.snd).sum + x.2 := by
  have hp : ∀ y ∈ pre ++ x :: post, 0 < y.2 := fun y hy => probs_pos (hx ▸ hy)
  have hk : kept T k p xs ≠ [] := by
    intro h
    rw [h] at hx
    simp [probs] at hx
  have hnd : ((pre ++ x :: post).map Prod.fst).Nodup := by
    rw [← hx]
    have : (probs T (kept T k p xs)).map Prod.fst = (kept T k p xs).map Prod.fst := by
      simp [probs, Function.comp_def]
    rw [this]
    exact hn.sublist ((kept_is_a_leading_part T p k xs).1.sublist.map _)
  have key := walk_iff (r := r) hnd hp 0 h0
  simp only [zero_add] at key
  rw [← key]
  obtain ⟨i, -, hw⟩ := walk_ends (r := r) (l := probs T (kept T k p xs)) (acc := 0)
    (by simpa [probs] using hk) (by rw [probs_sum T hk]; linarith)
  rw [draw, hw, Option.getD_some, ← hx, hw, Option.some.injEq]

/-- So the share of the numbers from 0 to 1 that draw a token is its probability. The program takes
`r` from 0 on and below 1: that moves one single number, which draws the first token. -/
theorem share_is_probability {T p : ℝ} {k : ℕ} {xs pre post : Tokens} {x : ℕ × ℝ}
    (hn : (xs.map Prod.fst).Nodup) (hx : probs T (kept T k p xs) = pre ++ x :: post) :
    volume {r | r ∈ Set.Ioc (0 : ℝ) 1 ∧ draw T k p r xs = x.1} = ENNReal.ofReal x.2 := by
  have hp : ∀ y ∈ pre ++ x :: post, 0 < y.2 := fun y hy => probs_pos (hx ▸ hy)
  have hk : kept T k p xs ≠ [] := by
    intro h
    rw [h] at hx
    simp [probs] at hx
  have hs := probs_sum T hk
  rw [hx] at hs
  have hnn : ∀ l : Tokens, (∀ y ∈ l, 0 < y.2) → 0 ≤ (l.map Prod.snd).sum := by
    intro l hl
    refine List.sum_nonneg fun a ha => ?_
    obtain ⟨z, hz, rfl⟩ := List.mem_map.1 ha
    exact (hl z hz).le
  have h1 := hnn pre fun y hy => hp y (by simp [hy])
  have h2 := hnn post fun y hy => hp y (by simp [hy])
  simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons] at hs
  have hset : {r | r ∈ Set.Ioc (0 : ℝ) 1 ∧ draw T k p r xs = x.1} =
      Set.Ioc (pre.map Prod.snd).sum ((pre.map Prod.snd).sum + x.2) := by
    ext r
    constructor
    · rintro ⟨⟨h0, h3⟩, hd⟩
      exact (drawn_iff_in_its_part hn hx h0 h3).1 hd
    · rintro ⟨h3, h4⟩
      have h0 : 0 < r := by linarith
      have h5 : r ≤ 1 := by linarith
      exact ⟨⟨h0, h5⟩, (drawn_iff_in_its_part hn hx h0 h5).2 ⟨h3, h4⟩⟩
  rw [hset, Real.volume_Ioc]
  congr 1
  ring

/-- The same with the probability written out: the softmax at temperature `T` over the kept tokens
-/
theorem share_is_softmax {T p a : ℝ} {k t : ℕ} {xs pre post : Tokens}
    (hn : (xs.map Prod.fst).Nodup) (hx : kept T k p xs = pre ++ (t, a) :: post) :
    volume {r | r ∈ Set.Ioc (0 : ℝ) 1 ∧ draw T k p r xs = t} =
      ENNReal.ofReal (Real.exp (a / T) / ((kept T k p xs).map fun y => Real.exp (y.2 / T)).sum) :=
  share_is_probability (x := (t, _)) (pre := pre.map fun x => (x.1, Real.exp (x.2 / T) /
      ((kept T k p xs).map fun y => Real.exp (y.2 / T)).sum))
    (post := post.map fun x => (x.1, Real.exp (x.2 / T) /
      ((kept T k p xs).map fun y => Real.exp (y.2 / T)).sum)) hn (by simp [probs, hx])

/-- Rounding can leave the sum of the program below `r`: past the end the last kept token is drawn
-/
theorem past_the_end_the_last {T p r : ℝ} {k : ℕ} {xs : Tokens} (h : xs ≠ []) (hr : 1 < r) :
    (kept T k p xs).getLast?.map Prod.fst = some (draw T k p r xs) := by
  have none_left : ∀ (l : Tokens) (acc : ℝ), (∀ y ∈ l, 0 < y.2) →
      acc + (l.map Prod.snd).sum < r → walk r acc l = none := by
    intro l
    induction l with
    | nil => intros; rfl
    | cons y t ih =>
      intro acc hp hs
      simp only [List.map_cons, List.sum_cons] at hs
      have ht : 0 ≤ (t.map Prod.snd).sum := by
        refine List.sum_nonneg fun a ha => ?_
        obtain ⟨z, hz, rfl⟩ := List.mem_map.1 ha
        exact (hp z (by simp [hz])).le
      rw [walk, if_neg (by linarith)]
      exact ih _ (fun z hz => hp z (by simp [hz])) (by linarith)
  have hk := kept_ne_nil (T := T) (p := p) (k := k) h
  rw [draw, none_left _ _ (fun y hy => probs_pos hy) (by rw [probs_sum T hk]; linarith),
    List.getLast?_eq_getLast_of_ne_nil hk]
  simp

/-! ### What top-k and top-p keep -/

/-- Without top-p the first `k` tokens are kept, and all of them at `k = 0` -/
theorem top_k_alone {T p : ℝ} {k : ℕ} {xs : Tokens} (hp : p ≤ 0 ∨ 1 ≤ p) :
    kept T k p xs = if k = 0 then xs else xs.take k := by
  rw [kept, if_neg (by rintro ⟨h0, h1⟩; rcases hp with h | h <;> linarith), topK]
  rcases Nat.eq_zero_or_pos k with rfl | h
  · simp
  · rw [if_pos h, if_neg h.ne']

theorem cut_spec {p : ℝ} : ∀ (l : Tokens) (acc : ℝ), acc < p → p ≤ acc + (l.map Prod.snd).sum →
    p ≤ acc + ((l.take (cut p acc l)).map Prod.snd).sum ∧
      ∀ j < cut p acc l, acc + ((l.take j).map Prod.snd).sum < p := by
  intro l
  induction l with
  | nil => intro acc h h1; simp at h1; linarith
  | cons x t ih =>
    intro acc h h1
    simp only [List.map_cons, List.sum_cons] at h1
    rw [cut]
    split
    · next hx => exact ⟨by simpa using hx, fun j hj => by simpa [Nat.lt_one_iff.1 hj] using h⟩
    · next hx =>
      obtain ⟨h2, h3⟩ := ih (acc + x.2) (not_le.1 hx) (by linarith)
      refine ⟨by simpa [Nat.add_comm 1, add_assoc] using h2, fun j hj => ?_⟩
      cases j with
      | zero => simpa using h
      | succ j => simpa [add_assoc] using h3 j (by omega)

/-- With `p` between 0 and 1 the kept tokens are the shortest leading part of the first `k` whose
probabilities, among those `k`, reach `p` -/
theorem top_p_keeps_the_shortest_part {T p : ℝ} {k : ℕ} {xs : Tokens} (h : xs ≠ []) (h0 : 0 < p)
    (h1 : p < 1) :
    ∃ c, kept T k p xs = (topK k xs).take c ∧
      p ≤ (((probs T (topK k xs)).take c).map Prod.snd).sum ∧
      ∀ j < c, (((probs T (topK k xs)).take j).map Prod.snd).sum < p := by
  have hk : topK k xs ≠ [] := by
    unfold topK
    split
    · simp only [ne_eq, List.take_eq_nil_iff, not_or]
      exact ⟨by omega, h⟩
    · exact h
  have := cut_spec (p := p) (probs T (topK k xs)) 0 h0 (by rw [probs_sum T hk]; linarith)
  simp only [zero_add] at this
  exact ⟨_, by rw [kept, if_pos ⟨h0, h1⟩], this⟩

/-! ### Temperature 0 -/

/-- `greedy_argmax`: position `i` and value of the best so far, which begins at minus infinity -/
def greedy {K : Type*} [LinearOrder K] : ℕ → ℕ → WithBot K → List K → ℕ
  | _, best, _, [] => best
  | i, best, v, x :: t => if v < x then greedy (i + 1) i x t else greedy (i + 1) best v t

theorem first_largest_spec (l : List ℝ) : ∀ (pre : List ℝ) (g : ℕ) (hg : g < pre.length),
    (∀ j (hj : j < pre.length), pre[j] ≤ pre[g]) → (∀ j (hj : j < g), pre[j] < pre[g]) →
    ∃ h : greedy pre.length g pre[g] l < (pre ++ l).length,
      (∀ j (hj : j < (pre ++ l).length), (pre ++ l)[j] ≤ (pre ++ l)[greedy pre.length g pre[g] l]) ∧
      ∀ j (hj : j < greedy pre.length g pre[g] l),
        (pre ++ l)[j] < (pre ++ l)[greedy pre.length g pre[g] l] := by
  induction l with
  | nil => intro pre g hg h1 h2; simpa [greedy, hg] using ⟨h1, h2⟩
  | cons x t ih =>
    intro pre g hg h1 h2
    unfold greedy
    split
    · next h =>
      have h : pre[g] < x := by exact_mod_cast h
      have := ih (pre ++ [x]) pre.length (by simp) (by
        intro j hj
        rcases Nat.lt_or_ge j pre.length with hj' | hj'
        · simpa [List.getElem_append_left hj'] using (h1 j hj').trans h.le
        · have : j = pre.length := by simp at hj; omega
          subst this; exact le_rfl) (by
        intro j hj
        simpa [List.getElem_append_left hj] using (h1 j hj).trans_lt h)
      simpa using this
    · next h =>
      have h : x ≤ pre[g] := by
        have := not_lt.1 h
        exact_mod_cast this
      have := ih (pre ++ [x]) g (by simp; omega) (by
        intro j hj
        rcases Nat.lt_or_ge j pre.length with hj' | hj'
        · simpa [List.getElem_append_left hj', List.getElem_append_left hg] using h1 j hj'
        · have : j = pre.length := by simp at hj; omega
          subst this; simpa [List.getElem_append_left hg] using h) (by
        intro j hj
        simpa [List.getElem_append_left hg, List.getElem_append_left (hj.trans hg)] using h2 j hj)
      simpa [List.getElem_append_left hg] using this

/-- The greedy pick is a largest logit, and the first of them -/
theorem the_first_largest_is_picked {l : List ℝ} (hl : l ≠ []) :
    ∃ h : greedy 0 0 ⊥ l < l.length, (∀ j (hj : j < l.length), l[j] ≤ l[greedy 0 0 ⊥ l]) ∧
      ∀ j (hj : j < greedy 0 0 ⊥ l), l[j] < l[greedy 0 0 ⊥ l] := by
  obtain ⟨x, t, rfl⟩ := List.exists_cons_of_ne_nil hl
  have := first_largest_spec t [x] 0 (by simp) (by intro j hj; simp at hj; subst hj; exact le_rfl)
    (by intro j hj; omega)
  simpa [greedy, WithBot.bot_lt_coe] using this

/-! ### The tables of cases that the Rust tests read too

The exponential of a real number cannot be computed. `draw` sees the logits only through their
weights `exp (x / T)`, so the table gives the weights, and the test takes their logarithms. -/

section
variable {K : Type*} [Field K] [LinearOrder K]

/-- Each weight as a share of their sum -/
def shares (ws : Weighted K) : Weighted K :=
  ws.map fun x => (x.1, x.2 / (ws.map Prod.snd).sum)

/-- What the filters keep of the weights -/
def keptWeights (k : ℕ) (p : K) (ws : Weighted K) : Weighted K :=
  if 0 < p ∧ p < 1 then (topK k ws).take (cut p 0 (shares (topK k ws))) else topK k ws

/-- `draw` on weights -/
def drawWeights (k : ℕ) (p r : K) (ws : Weighted K) : ℕ :=
  (walk r 0 (shares (keptWeights k p ws))).getD ((keptWeights k p ws).getLast?.elim 0 Prod.fst)

end

/-- `draw` sees nothing of the logits and the temperature but the weights -/
theorem draw_sees_the_weights (T p r : ℝ) (k : ℕ) (xs : Tokens) :
    draw T k p r xs = drawWeights k p r (xs.map fun x => (x.1, Real.exp (x.2 / T))) := by
  have first : topK k (xs.map fun x => (x.1, Real.exp (x.2 / T))) =
      (topK k xs).map fun x => (x.1, Real.exp (x.2 / T)) := by
    unfold topK
    split <;> simp
  have share : ∀ l : Tokens, shares (l.map fun x => (x.1, Real.exp (x.2 / T))) = probs T l := by
    intro l
    simp [shares, probs, Function.comp_def]
  have same : keptWeights k p (xs.map fun x => (x.1, Real.exp (x.2 / T))) =
      (kept T k p xs).map fun x => (x.1, Real.exp (x.2 / T)) := by
    unfold keptWeights kept
    rw [first, share]
    split <;> simp
  rw [draw, drawWeights, same, share, List.getLast?_map]
  cases (kept T k p xs).getLast? <;> rfl

/-- top-k, `100 * top-p`, `100 * r`, the tokens with their weights, the best first, and the token
that is drawn -/
def drawCases : List (ℕ × ℕ × ℕ × List (ℕ × ℕ) × ℕ) :=
  [(0, 100, 0, [(2, 5), (0, 3), (1, 2)], 2),
   (0, 100, 30, [(2, 5), (0, 3), (1, 2)], 2),
   (0, 100, 60, [(2, 5), (0, 3), (1, 2)], 0),
   (0, 100, 90, [(2, 5), (0, 3), (1, 2)], 1),
   (0, 100, 100, [(2, 5), (0, 3), (1, 2)], 1),
   (2, 100, 60, [(2, 5), (0, 3), (1, 2)], 2),
   (2, 100, 90, [(2, 5), (0, 3), (1, 2)], 0),
   (1, 100, 99, [(2, 5), (0, 3), (1, 2)], 2),
   (5, 100, 90, [(2, 5), (0, 3), (1, 2)], 1),
   (0, 40, 99, [(2, 5), (0, 3), (1, 2)], 2),
   (0, 60, 99, [(2, 5), (0, 3), (1, 2)], 0),
   (0, 90, 99, [(2, 5), (0, 3), (1, 2)], 1),
   (0, 0, 90, [(2, 5), (0, 3), (1, 2)], 1),
   (2, 60, 50, [(2, 5), (0, 3), (1, 2)], 2),
   (2, 70, 99, [(2, 5), (0, 3), (1, 2)], 0),
   (0, 100, 45, [(0, 4), (1, 4), (2, 4)], 1),
   (1, 100, 99, [(3, 9), (0, 1), (1, 1), (2, 1), (4, 1), (5, 1), (6, 1), (7, 1)], 3),
   (1, 100, 50, [(1, 6), (4, 6), (0, 2), (2, 2), (3, 2), (5, 2), (6, 2), (7, 2)], 1),
   (3, 100, 95,
    [(5, 8), (2, 4), (9, 4), (11, 4), (0, 1), (1, 1), (3, 1), (4, 1), (6, 1), (7, 1), (8, 1),
      (10, 1)], 9),
   (3, 100, 70,
    [(5, 8), (2, 4), (9, 4), (11, 4), (0, 1), (1, 1), (3, 1), (4, 1), (6, 1), (7, 1), (8, 1),
      (10, 1)], 2),
   (0, 30, 90,
    [(5, 8), (2, 4), (9, 4), (11, 4), (0, 1), (1, 1), (3, 1), (4, 1), (6, 1), (7, 1), (8, 1),
      (10, 1)], 2),
   (0, 100, 80,
    [(5, 8), (2, 4), (9, 4), (11, 4), (0, 1), (1, 1), (3, 1), (4, 1), (6, 1), (7, 1), (8, 1),
      (10, 1)], 3),
   (0, 50, 50, [(0, 7)], 0)]

theorem draw_cases_hold : ∀ c ∈ drawCases,
    drawWeights c.1 ((c.2.1 : ℚ) / 100) ((c.2.2.1 : ℚ) / 100)
      (c.2.2.2.1.map fun x => (x.1, (x.2 : ℚ))) = c.2.2.2.2 := by
  decide +kernel

/-- Logits, and the greedy pick -/
def greedyCases : List (List ℤ × ℕ) :=
  [([4], 0),
   ([1, 2, 3], 2),
   ([3, 2, 1], 0),
   ([2, 5, 5, 1], 1),
   ([-3, -1, -2], 1),
   ([-7, -7], 0),
   ([0, -1, 0, 1, 1], 3),
   ([9, 1, 9], 0)]

theorem pick_cases_hold : ∀ c ∈ greedyCases, greedy 0 0 ⊥ c.1 = c.2 := by
  decide +kernel

end ProvableContracts.Sampling.SeededDraw
