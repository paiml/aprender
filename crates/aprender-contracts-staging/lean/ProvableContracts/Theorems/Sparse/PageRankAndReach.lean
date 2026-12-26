import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Ring.Pow
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Logic.Relation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# PageRank scores and breadth-first search of the graph crate

Contract: `trueno-graph/graph-pagerank-bfs-v1`. Code: `pagerank` in
`crates/aprender-graph/src/algorithms/pagerank.rs` and `bfs` in
`crates/aprender-graph/src/algorithms/traversal.rs`.

A graph has `n` nodes, and `out u` is the list of targets of node `u`, as in the CSR arrays: with
repeats if an edge was given twice, and empty for a dangling node.

**PageRank** is modelled with rounding. `fl` is any rounding with relative error at most `u`, so
`u = 0` is exact arithmetic and `u = 2^-24` is f32. No value of the loop is near the smallest f32:
with at most `2^32` nodes and edges every one is above `2^-100`.
-/

namespace ProvableContracts.Sparse.PageRankAndReach

open Finset

/-! ## Rounding -/

/-- A rounding with relative error at most `u`. -/
structure RelRound (u : ℝ) (fl : ℝ → ℝ) : Prop where
  nonneg : 0 ≤ u
  small : u < 1
  err : ∀ x, |fl x - x| ≤ u * |x|

/-- `y` is the non-negative number `x` after at most `k` roundings. -/
def Near (u : ℝ) (k : ℕ) (y x : ℝ) : Prop := x * (1 - u) ^ k ≤ y ∧ y * (1 - u) ^ k ≤ x

namespace Near

variable {u : ℝ} {fl : ℝ → ℝ}

theorem refl (x : ℝ) : Near u 0 x x := by simp [Near]

theorem nonneg (h : RelRound u fl) {k : ℕ} {x y : ℝ} (hx : 0 ≤ x) (hy : Near u k y x) : 0 ≤ y :=
  (mul_nonneg hx (pow_nonneg (by linarith [h.small]) k)).trans hy.1

theorem pos (h : RelRound u fl) {k : ℕ} {x y : ℝ} (hx : 0 < x) (hy : Near u k y x) : 0 < y :=
  lt_of_lt_of_le (mul_pos hx (pow_pos (by linarith [h.small]) k)) hy.1

/-- One more rounding. -/
theorem round (h : RelRound u fl) {k : ℕ} {x y : ℝ} (hx : 0 ≤ x) (hy : Near u k y x) :
    Near u (k + 1) (fl y) x := by
  have hy0 := nonneg h hx hy
  have hp : 0 ≤ (1 - u) ^ k := pow_nonneg (by linarith [h.small]) k
  have e := h.err y
  rw [abs_of_nonneg hy0, abs_le] at e
  have hu := h.nonneg
  have hs := h.small
  constructor
  · calc x * (1 - u) ^ (k + 1) = x * (1 - u) ^ k * (1 - u) := by ring
      _ ≤ y * (1 - u) := mul_le_mul_of_nonneg_right hy.1 (by linarith)
      _ ≤ fl y := by linarith [e.1]
  · calc fl y * (1 - u) ^ (k + 1) = fl y * (1 - u) * (1 - u) ^ k := by ring
      _ ≤ y * (1 - u) ^ k := by
          refine mul_le_mul_of_nonneg_right ?_ hp
          have h1 : fl y ≤ y * (1 + u) := by linarith [e.2]
          calc fl y * (1 - u) ≤ y * (1 + u) * (1 - u) :=
                mul_le_mul_of_nonneg_right h1 (by linarith)
            _ = y - y * u ^ 2 := by ring
            _ ≤ y := by linarith [mul_nonneg hy0 (sq_nonneg u)]
      _ ≤ x := hy.2

theorem mono (h : RelRound u fl) {k l : ℕ} (hkl : k ≤ l) {x y : ℝ} (hx : 0 ≤ x)
    (hy : Near u k y x) : Near u l y x := by
  have hy0 := nonneg h hx hy
  have hp : (1 - u) ^ l ≤ (1 - u) ^ k :=
    pow_le_pow_of_le_one (by linarith [h.small]) (by linarith [h.nonneg]) hkl
  exact ⟨(mul_le_mul_of_nonneg_left hp hx).trans hy.1,
    (mul_le_mul_of_nonneg_left hp hy0).trans hy.2⟩

theorem add {k : ℕ} {x x' y y' : ℝ} (hy : Near u k y x) (hy' : Near u k y' x') :
    Near u k (y + y') (x + x') :=
  ⟨by have := hy.1; have := hy'.1; linarith [add_mul x x' ((1 - u) ^ k)],
    by have := hy.2; have := hy'.2; linarith [add_mul y y' ((1 - u) ^ k)]⟩

theorem mul_left {k : ℕ} {c x y : ℝ} (hc : 0 ≤ c) (hy : Near u k y x) :
    Near u k (c * y) (c * x) :=
  ⟨by have := mul_le_mul_of_nonneg_left hy.1 hc; linarith [mul_assoc c x ((1 - u) ^ k)],
    by have := mul_le_mul_of_nonneg_left hy.2 hc; linarith [mul_assoc c y ((1 - u) ^ k)]⟩

/-- Division of two rounded numbers. -/
theorem div (h : RelRound u fl) {k l : ℕ} {x y a b : ℝ} (hx : 0 ≤ x) (ha : 0 < a)
    (hy : Near u k y x) (hb : Near u l b a) : Near u (k + l) (y / b) (x / a) := by
  have hy0 := nonneg h hx hy
  have hb0 := pos h ha hb
  have hp : ∀ m : ℕ, 0 ≤ (1 - u) ^ m := fun m => pow_nonneg (by linarith [h.small]) m
  constructor
  · rw [div_mul_eq_mul_div, div_le_div_iff₀ ha hb0]
    calc x * (1 - u) ^ (k + l) * b = x * (1 - u) ^ k * (b * (1 - u) ^ l) := by ring
      _ ≤ y * a := mul_le_mul hy.1 hb.2 (mul_nonneg hb0.le (hp l)) hy0
  · rw [div_mul_eq_mul_div, div_le_div_iff₀ hb0 ha]
    calc y * (1 - u) ^ (k + l) * a = y * (1 - u) ^ k * (a * (1 - u) ^ l) := by ring
      _ ≤ x * b := mul_le_mul hy.2 hb.1 (mul_nonneg ha.le (hp l)) hx

theorem sum {ι : Type*} (s : Finset ι) {k : ℕ} {x y : ι → ℝ} (h : ∀ i ∈ s, Near u k (y i) (x i)) :
    Near u k (∑ i ∈ s, y i) (∑ i ∈ s, x i) := by
  constructor
  · rw [Finset.sum_mul]; exact Finset.sum_le_sum fun i hi => (h i hi).1
  · rw [Finset.sum_mul]; exact Finset.sum_le_sum fun i hi => (h i hi).2

end Near

/-! ## PageRank -/

section pagerank

variable {n : ℕ} (fl : ℝ → ℝ) (D : ℝ) (out : Fin n → List (Fin n))

/-- What node `v` hands to each target: `DAMPING_FACTOR * ranks[node] / out_degree`, the degree
being `n` for a dangling node. -/
noncomputable def share (r : Fin n → ℝ) (v : Fin n) : ℝ :=
  fl (fl (D * r v) / fl (if out v = [] then (n : ℝ) else (out v).length))

/-- The body of the loop over the nodes: `new_ranks[target] += share`, over all nodes for a
dangling node. -/
noncomputable def pushNode (r new : Fin n → ℝ) (v : Fin n) : Fin n → ℝ :=
  if out v = [] then fun j => fl (new j + share fl D out r v)
  else (out v).foldl (fun a t => Function.update a t (fl (a t + share fl D out r v))) new

/-- One power iteration. -/
noncomputable def iterate (r : Fin n → ℝ) : Fin n → ℝ :=
  (List.finRange n).foldl (pushNode fl D out r) fun _ => fl (fl (1 - D) / fl n)

/-- `pagerank` for a graph with nodes, with `fuel = max_iterations`. `stop old new` is the test of
the tolerance; the proofs hold for every such test. -/
noncomputable def ranks (stop : (Fin n → ℝ) → (Fin n → ℝ) → Bool) : ℕ → (Fin n → ℝ) → Fin n → ℝ
  | 0, r => r
  | fuel + 1, r =>
    let new := iterate fl D out r
    if stop r new then new else ranks stop fuel new

/-- The scores that `pagerank` returns. -/
noncomputable def scores (stop : (Fin n → ℝ) → (Fin n → ℝ) → Bool) (maxIterations : ℕ) :
    Fin n → ℝ :=
  ranks fl D out stop maxIterations fun _ => fl (1 / fl n)

/-- How often the pass over the nodes of `l` adds to node `j`. -/
def addsOf (l : List (Fin n)) (j : Fin n) : ℕ :=
  (l.map fun v => if out v = [] then 1 else (out v).count j).sum

/-- How often one iteration adds to node `j`: once for each edge into it and for each dangling
node. -/
def adds (j : Fin n) : ℕ := addsOf out (List.finRange n) j

/-- The exact share. -/
noncomputable def exactShare (r : Fin n → ℝ) (v : Fin n) : ℝ :=
  D * r v / (if out v = [] then (n : ℝ) else (out v).length)

/-- The exact sum of what the nodes of `l` add to `j`. -/
noncomputable def exactAdded (r : Fin n → ℝ) (l : List (Fin n)) (j : Fin n) : ℝ :=
  (l.map fun v => ((if out v = [] then 1 else (out v).count j : ℕ) : ℝ) * exactShare D out r v).sum

variable {fl D out} {u : ℝ}

theorem positive_degree (hn : 0 < n) (v : Fin n) :
    (0 : ℝ) < if out v = [] then (n : ℝ) else (out v).length := by
  split_ifs with h
  · exact_mod_cast hn
  · exact_mod_cast List.length_pos_iff.mpr h

theorem share_near (h : RelRound u fl) (hD : 0 ≤ D) (hn : 0 < n) {r : Fin n → ℝ}
    (hr : ∀ i, 0 ≤ r i) (v : Fin n) :
    Near u 3 (share fl D out r v) (exactShare D out r v) := by
  have hd := positive_degree (out := out) hn v
  have hx : 0 ≤ D * r v := mul_nonneg hD (hr v)
  exact Near.round h (div_nonneg hx hd.le)
    (Near.div h (k := 1) (l := 1) hx hd (Near.round h hx (Near.refl _))
      (Near.round h hd.le (Near.refl _)))

theorem exactShare_nonneg (hD : 0 ≤ D) (hn : 0 < n) {r : Fin n → ℝ} (hr : ∀ i, 0 ≤ r i)
    (v : Fin n) : 0 ≤ exactShare D out r v :=
  div_nonneg (mul_nonneg hD (hr v)) (positive_degree hn v).le

/-- One addition of a share. -/
theorem add_share (h : RelRound u fl) {k : ℕ} {a x s e : ℝ} (hx : 0 ≤ x) (he : 0 ≤ e)
    (ha : Near u (3 + k) a x) (hs : Near u 3 s e) : Near u (3 + (k + 1)) (fl (a + s)) (x + e) :=
  Near.round h (add_nonneg hx he) (ha.add (hs.mono h (by omega) he))

theorem push_targets (h : RelRound u fl) {s e : ℝ} (he : 0 ≤ e) (hs : Near u 3 s e)
    (ts : List (Fin n)) : ∀ (a : Fin n → ℝ) (x : Fin n → ℝ) (k : Fin n → ℕ), (∀ j, 0 ≤ x j) →
      (∀ j, Near u (3 + k j) (a j) (x j)) → ∀ j,
      Near u (3 + (k j + ts.count j))
        (ts.foldl (fun a t => Function.update a t (fl (a t + s))) a j) (x j + ts.count j * e) := by
  induction ts with
  | nil => intro a x k _ ha j; simpa using ha j
  | cons t ts ih =>
    intro a x k hx ha j
    have := ih (Function.update a t (fl (a t + s))) (Function.update x t (x t + e))
      (Function.update k t (k t + 1)) (fun i => by
        rcases eq_or_ne i t with rfl | hi
        · simpa using add_nonneg (hx i) he
        · simpa [hi] using hx i) (fun i => by
        rcases eq_or_ne i t with rfl | hi
        · simpa using add_share h (hx i) he (ha i) hs
        · simpa [hi] using ha i) j
    rw [List.foldl_cons]
    rcases eq_or_ne j t with rfl | hj
    · simp only [Function.update_self, List.count_cons_self] at this ⊢
      have e1 : k j + 1 + ts.count j = k j + (ts.count j + 1) := by ring
      have e2 : x j + e + ts.count j * e = x j + ((ts.count j + 1 : ℕ) : ℝ) * e := by
        push_cast; ring
      rwa [e1, e2] at this
    · simpa [hj, List.count_cons_of_ne (Ne.symm hj)] using this

theorem push_nodes (h : RelRound u fl) (hD : 0 ≤ D) (hn : 0 < n) {r : Fin n → ℝ}
    (hr : ∀ i, 0 ≤ r i) (l : List (Fin n)) : ∀ (a x : Fin n → ℝ) (k : Fin n → ℕ), (∀ j, 0 ≤ x j) →
      (∀ j, Near u (3 + k j) (a j) (x j)) → ∀ j,
      Near u (3 + (k j + addsOf out l j)) (l.foldl (pushNode fl D out r) a j)
        (x j + exactAdded D out r l j) := by
  induction l with
  | nil => intro a x k _ ha j; simpa [addsOf, exactAdded] using ha j
  | cons v l ih =>
    intro a x k hx ha j
    have he := exactShare_nonneg (out := out) hD hn hr v
    have hs := share_near (out := out) h hD hn hr v
    have step : ∀ j, Near u (3 + (k j + if out v = [] then 1 else (out v).count j))
        (pushNode fl D out r a v j)
        (x j + ((if out v = [] then 1 else (out v).count j : ℕ) : ℝ) * exactShare D out r v) := by
      intro j
      unfold pushNode
      split_ifs with hv
      · simpa using add_share h (hx j) he (ha j) hs
      · exact push_targets h he hs (out v) a x k hx ha j
    have := ih _ _ _ (fun j => add_nonneg (hx j) (mul_nonneg (Nat.cast_nonneg _) he)) step j
    simpa [addsOf, exactAdded, add_assoc] using this

/-- **What one iteration computes**: every new score is the exact PageRank formula applied to the
old scores, after at most `adds j + 3` roundings. -/
theorem iterate_near (h : RelRound u fl) (hD : 0 ≤ D) (hD1 : D ≤ 1) (hn : 0 < n) {r : Fin n → ℝ}
    (hr : ∀ i, 0 ≤ r i) (j : Fin n) :
    Near u (3 + adds out j) (iterate fl D out r j)
      ((1 - D) / n + exactAdded D out r (List.finRange n) j) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 : (0 : ℝ) ≤ 1 - D := by linarith
  have ht : Near u 3 (fl (fl (1 - D) / fl n)) ((1 - D) / n) :=
    Near.round h (div_nonneg h1 hn'.le)
      (Near.div h (k := 1) (l := 1) h1 hn' (Near.round h h1 (Near.refl _))
        (Near.round h hn'.le (Near.refl _)))
  have := push_nodes (out := out) h hD hn hr (List.finRange n) (fun _ => fl (fl (1 - D) / fl n))
    (fun _ => (1 - D) / n) (fun _ => 0) (fun _ => div_nonneg h1 hn'.le) (fun _ => ht) j
  simpa [iterate, adds] using this

theorem exactAdded_nonneg (hD : 0 ≤ D) (hn : 0 < n) {r : Fin n → ℝ} (hr : ∀ i, 0 ≤ r i)
    (l : List (Fin n)) (j : Fin n) : 0 ≤ exactAdded D out r l j := by
  refine List.sum_nonneg fun x hx => ?_
  obtain ⟨v, -, rfl⟩ := List.mem_map.mp hx
  exact mul_nonneg (Nat.cast_nonneg _) (exactShare_nonneg hD hn hr v)

/-- **No rank is lost**: the shares of a node add up to `D` times its rank. -/
theorem sum_exactAdded (hn : 0 < n) (r : Fin n → ℝ) :
    ∑ j, exactAdded D out r (List.finRange n) j = D * ∑ v, r v := by
  have hone : ∀ v, ∑ j, ((if out v = [] then 1 else (out v).count j : ℕ) : ℝ) *
      exactShare D out r v = D * r v := by
    intro v
    have hd := positive_degree (out := out) hn v
    rw [← Finset.sum_mul, exactShare, ← mul_div_assoc, div_eq_iff hd.ne', mul_comm]
    congr 1
    split_ifs with hv
    · simp
    · have : ∑ j, (out v).count j = (out v).length := by
        simpa using (Multiset.sum_count_eq_card (s := (Finset.univ : Finset (Fin n)))
          (m := (out v : Multiset (Fin n))) (fun a _ => Finset.mem_univ a))
      exact_mod_cast this
  have hlist : ∀ j, exactAdded D out r (List.finRange n) j =
      ∑ v, ((if out v = [] then 1 else (out v).count j : ℕ) : ℝ) * exactShare D out r v := by
    intro j
    rw [exactAdded, ← List.ofFn_eq_map, List.sum_ofFn]
  simp only [hlist]
  rw [Finset.sum_comm, Finset.mul_sum]
  exact Finset.sum_congr rfl fun v _ => hone v

/-- Scores are positive or zero, and their sum is `1` up to `E`. -/
def Good (E : ℝ) (r : Fin n → ℝ) : Prop := (∀ i, 0 ≤ r i) ∧ |∑ i, r i - 1| ≤ E

theorem iterate_good (h : RelRound u fl) (hD : 0 ≤ D) (hD1 : D ≤ 1) (hn : 0 < n) {K : ℕ}
    (hK : ∀ j, adds out j ≤ K) {E : ℝ} (hE : 1 - (1 - u) ^ (3 + K) ≤ E * ((1 - u) ^ (3 + K) - D))
    (hE0 : 0 ≤ E) {r : Fin n → ℝ} (hr : Good E r) : Good E (iterate fl D out r) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have ex0 : ∀ j, 0 ≤ (1 - D) / n + exactAdded D out r (List.finRange n) j := fun j =>
    add_nonneg (div_nonneg (by linarith) hn'.le) (exactAdded_nonneg hD hn hr.1 _ j)
  have near : ∀ j, Near u (3 + K) (iterate fl D out r j)
      ((1 - D) / n + exactAdded D out r (List.finRange n) j) := fun j =>
    (iterate_near h hD hD1 hn hr.1 j).mono h (by have := hK j; omega) (ex0 j)
  refine ⟨fun j => (near j).nonneg h (ex0 j), ?_⟩
  have total := Near.sum Finset.univ fun j _ => near j
  have hs : ∑ j, ((1 - D) / n + exactAdded D out r (List.finRange n) j) =
      1 - D + D * ∑ v, r v := by
    rw [Finset.sum_add_distrib, sum_exactAdded hn, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_div_cancel₀ _ hn'.ne']
  rw [hs] at total
  obtain ⟨lo, hi⟩ := total
  have hr2 := abs_le.mp hr.2
  set S := ∑ v, r v
  set S' := ∑ j, iterate fl D out r j
  set q := (1 - u) ^ (3 + K)
  have q1 : q ≤ 1 := pow_le_one₀ (by linarith [h.small]) (by linarith [h.nonneg])
  have q0 : 0 < q := pow_pos (by linarith [h.small]) _
  have b1 : D * S ≤ D * (1 + E) := mul_le_mul_of_nonneg_left (by linarith) hD
  have b2 : D * (1 - E) ≤ D * S := mul_le_mul_of_nonneg_left (by linarith) hD
  rw [abs_le]
  constructor
  · -- `S' ≥ (1 - D E) q ≥ 1 - E`
    have c1 : (1 - D * E) * q ≤ S' :=
      (mul_le_mul_of_nonneg_right (by linarith) q0.le).trans lo
    have c2 : 0 ≤ E * (1 - q) * (1 + D) :=
      mul_nonneg (mul_nonneg hE0 (by linarith)) (by linarith)
    nlinarith
  · -- `S' q ≤ 1 + D E ≤ (1 + E) q`
    have c1 : S' * q ≤ (1 + E) * q := by nlinarith
    have := le_of_mul_le_mul_right c1 q0
    linarith

theorem ranks_good (h : RelRound u fl) (hD : 0 ≤ D) (hD1 : D ≤ 1) (hn : 0 < n) {K : ℕ}
    (hK : ∀ j, adds out j ≤ K) {E : ℝ} (hE : 1 - (1 - u) ^ (3 + K) ≤ E * ((1 - u) ^ (3 + K) - D))
    (hE0 : 0 ≤ E) (stop : (Fin n → ℝ) → (Fin n → ℝ) → Bool) (fuel : ℕ) :
    ∀ r : Fin n → ℝ, Good E r → Good E (ranks fl D out stop fuel r) := by
  induction fuel with
  | zero => exact fun r hr => hr
  | succ fuel ih =>
    intro r hr
    have hi := iterate_good h hD hD1 hn hK hE hE0 hr
    unfold ranks
    dsimp only
    split_ifs
    · exact hi
    · exact ih _ hi

theorem start_near (h : RelRound u fl) (hn : 0 < n) : Near u 2 (fl (1 / fl n)) (1 / n) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  exact Near.round h (by positivity)
    (Near.div h (k := 0) (l := 1) zero_le_one hn' (Near.refl _) (Near.round h hn'.le (Near.refl _)))

theorem start_good (h : RelRound u fl) (hD : 0 ≤ D) (hn : 0 < n) {K : ℕ} {E : ℝ}
    (hE : 1 - (1 - u) ^ (3 + K) ≤ E * ((1 - u) ^ (3 + K) - D)) (hE0 : 0 ≤ E) :
    Good E fun _ : Fin n => fl (1 / fl n) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have near : Near u (3 + K) (fl (1 / fl n)) (1 / n) :=
    (start_near h hn).mono h (by omega) (by positivity)
  refine ⟨fun _ => near.nonneg h (by positivity), ?_⟩
  obtain ⟨lo, hi⟩ := Near.sum (Finset.univ : Finset (Fin n)) fun _ _ => near
  have hs : ∑ _i : Fin n, (1 : ℝ) / n = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_div_cancel₀ _ hn'.ne']
  rw [hs] at lo hi
  set S := ∑ _i : Fin n, fl (1 / fl n)
  set q := (1 - u) ^ (3 + K)
  have q1 : q ≤ 1 := pow_le_one₀ (by linarith [h.small]) (by linarith [h.nonneg])
  have q0 : 0 < q := pow_pos (by linarith [h.small]) _
  have hED : 0 ≤ E * D := mul_nonneg hE0 hD
  rw [abs_le]
  constructor
  · nlinarith [mul_nonneg hE0 (sub_nonneg.mpr q1)]
  · have : S * q ≤ (1 + E) * q := by nlinarith
    have := le_of_mul_le_mul_right this q0
    linarith

/-- `DAMPING_FACTOR`, the f32 nearest to 0.85. -/
noncomputable def damping : ℝ := 14260634 / 2 ^ 24

-- Status: proved
/-- **The scores sum to 1**, exactly without rounding. In f32 the exact sum of the returned scores
is within `7 (K + 3) 2^-24` of 1, where `K` is the largest number of additions into one score: the
edges into the node plus the dangling nodes. It holds for every graph with a node, tolerance and
number of iterations, as long as `K + 3 ≤ 2^16`. -/
theorem scores_sum_to_one (hn : 0 < n) (out : Fin n → List (Fin n))
    (stop : (Fin n → ℝ) → (Fin n → ℝ) → Bool) (maxIterations : ℕ) :
    ∑ i, scores id damping out stop maxIterations i = 1 ∧
    ∀ fl, RelRound (1 / 2 ^ 24) fl → ∀ K, (∀ j, adds out j ≤ K) → K + 3 ≤ 2 ^ 16 →
      |∑ i, scores fl damping out stop maxIterations i - 1| ≤ 7 * (K + 3) / 2 ^ 24 := by
  have hD : 0 ≤ damping := by unfold damping; positivity
  have hD1 : damping ≤ 1 := by unfold damping; norm_num
  constructor
  · have h : RelRound 0 id := ⟨le_rfl, zero_lt_one, fun x => by simp⟩
    have hE : 1 - (1 - (0 : ℝ)) ^ (3 + ∑ j, adds out j) ≤
        0 * ((1 - 0) ^ (3 + ∑ j, adds out j) - damping) := by simp
    have := (ranks_good h hD hD1 hn (fun j => Finset.single_le_sum (f := adds out)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ j)) hE le_rfl stop maxIterations _
      (start_good h hD hn hE le_rfl)).2
    exact sub_eq_zero.mp (abs_nonpos_iff.mp this)
  · intro fl h K hK hsmall
    have hE0 : (0 : ℝ) ≤ 7 * (K + 3) / 2 ^ 24 := by positivity
    have hm : ((K : ℝ) + 3) ≤ 2 ^ 16 := by exact_mod_cast hsmall
    -- Bernoulli: `(1 - u)^m ≥ 1 - m u`
    have bern : 1 - ((K : ℝ) + 3) / 2 ^ 24 ≤ (1 - 1 / 2 ^ 24) ^ (3 + K) := by
      have := one_add_mul_le_pow (a := (-(1 / 2 ^ 24) : ℝ)) (by norm_num) (3 + K)
      push_cast at this
      rw [← sub_eq_add_neg] at this
      linarith
    have hE : 1 - (1 - (1 / 2 ^ 24 : ℝ)) ^ (3 + K) ≤
        7 * (K + 3) / 2 ^ 24 * ((1 - 1 / 2 ^ 24) ^ (3 + K) - damping) := by
      set q := (1 - (1 / 2 ^ 24 : ℝ)) ^ (3 + K)
      have hq : 1 / 7 ≤ q - damping := by unfold damping; norm_num at hm bern ⊢; linarith
      have := mul_le_mul_of_nonneg_left hq hE0
      have e : 7 * ((K : ℝ) + 3) / 2 ^ 24 * (1 / 7) = (K + 3) / 2 ^ 24 := by ring
      linarith
    exact (ranks_good h hD hD1 hn hK hE hE0 stop maxIterations _
      (start_good h hD hn hE hE0)).2

-- Status: proved
/-- **No score is negative**, in f32 as over the reals, for every graph, tolerance and number of
iterations. -/
theorem scores_nonneg (h : RelRound u fl) (out : Fin n → List (Fin n))
    (stop : (Fin n → ℝ) → (Fin n → ℝ) → Bool) (maxIterations : ℕ) (j : Fin n) :
    0 ≤ scores fl damping out stop maxIterations j := by
  have hn : 0 < n := j.pos
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hD : 0 ≤ damping := by unfold damping; positivity
  have hD1 : damping ≤ 1 := by unfold damping; norm_num
  have key : ∀ fuel (r : Fin n → ℝ), (∀ i, 0 ≤ r i) →
      ∀ i, 0 ≤ ranks fl damping out stop fuel r i := by
    intro fuel
    induction fuel with
    | zero => exact fun r hr => hr
    | succ fuel ih =>
      intro r hr
      have hi : ∀ i, 0 ≤ iterate fl damping out r i := fun i =>
        (iterate_near h hD hD1 hn hr i).nonneg h
          (add_nonneg (div_nonneg (by linarith) hn'.le) (exactAdded_nonneg hD hn hr _ i))
      unfold ranks
      dsimp only
      split_ifs
      · exact hi
      · exact ih _ hi
  exact key _ _ (fun _ => (start_near h hn).nonneg h (by positivity)) j

end pagerank

/-! ## Breadth-first search -/

section bfs

variable {n : ℕ} (out : Fin n → List (Fin n))

/-- The inner loop: an unseen neighbour is marked and put at the end of the queue. -/
def scan : List (Fin n) → Finset (Fin n) → List (Fin n) → Finset (Fin n) × List (Fin n)
  | [], seen, queue => (seen, queue)
  | v :: vs, seen, queue =>
    if v ∈ seen then scan vs seen queue else scan vs (insert v seen) (queue ++ [v])

theorem scan_measure (vs : List (Fin n)) : ∀ (seen : Finset (Fin n)) (queue : List (Fin n)),
    2 * (n - (scan vs seen queue).1.card) + (scan vs seen queue).2.length ≤
      2 * (n - seen.card) + queue.length := by
  induction vs with
  | nil => intro seen queue; exact le_rfl
  | cons v vs ih =>
    intro seen queue
    unfold scan
    split_ifs with hv
    · exact ih _ _
    · have h1 := ih (insert v seen) (queue ++ [v])
      have h2 := Finset.card_insert_of_notMem hv
      have h3 : (insert v seen).card ≤ n := by simpa using Finset.card_le_univ (insert v seen)
      simp only [List.length_append, List.length_singleton] at h1
      omega

/-- The outer loop. -/
def visit (seen : Finset (Fin n)) : List (Fin n) → Finset (Fin n)
  | [] => seen
  | v :: queue => visit (scan (out v) seen queue).1 (scan (out v) seen queue).2
termination_by queue => 2 * (n - seen.card) + queue.length
decreasing_by
  have := scan_measure (out v) seen queue
  simp only [List.length_cons]
  omega

/-- `bfs`: the nodes seen, or an error for a source that is no node. The code collects a hash set
into a list, so each node is there once, in no fixed order. -/
def bfs (source : ℕ) : Option (Finset (Fin n)) :=
  if h : source < n then some (visit out {⟨source, h⟩} [⟨source, h⟩]) else none

/-- `v` can be reached from `s` along edges. -/
def Reach (s v : Fin n) : Prop := Relation.ReflTransGen (fun a b => b ∈ out a) s v

/-- What holds between two rounds of the outer loop. -/
structure Inv (s : Fin n) (seen : Finset (Fin n)) (queue : List (Fin n)) : Prop where
  source : s ∈ seen
  reach : ∀ v ∈ seen, Reach out s v
  queued : ∀ v ∈ queue, v ∈ seen
  closed : ∀ v ∈ seen, v ∉ queue → ∀ w ∈ out v, w ∈ seen

theorem scan_spec (vs : List (Fin n)) : ∀ (seen : Finset (Fin n)) (queue : List (Fin n)),
    (∀ v, v ∈ (scan vs seen queue).1 ↔ v ∈ seen ∨ v ∈ vs) ∧
    (∀ v, v ∈ (scan vs seen queue).2 ↔ v ∈ queue ∨ (v ∈ vs ∧ v ∉ seen)) := by
  induction vs with
  | nil => intro seen queue; simp [scan]
  | cons a vs ih =>
    intro seen queue
    unfold scan
    split_ifs with ha
    · obtain ⟨h1, h2⟩ := ih seen queue
      constructor
      · intro v
        rw [h1, List.mem_cons]
        constructor
        · tauto
        · rintro (h | rfl | h)
          · exact Or.inl h
          · exact Or.inl ha
          · exact Or.inr h
      · intro v
        rw [h2, List.mem_cons]
        constructor
        · tauto
        · rintro (h | ⟨rfl | h, h'⟩)
          · exact Or.inl h
          · exact absurd ha h'
          · exact Or.inr ⟨h, h'⟩
    · obtain ⟨h1, h2⟩ := ih (insert a seen) (queue ++ [a])
      constructor
      · intro v
        rw [h1, Finset.mem_insert, List.mem_cons]
        tauto
      · intro v
        rw [h2, List.mem_append, List.mem_singleton, Finset.mem_insert, List.mem_cons]
        constructor
        · rintro ((h | rfl) | ⟨h, h'⟩)
          · exact Or.inl h
          · exact Or.inr ⟨Or.inl rfl, ha⟩
          · exact Or.inr ⟨Or.inr h, fun h'' => h' (Or.inr h'')⟩
        · rintro (h | ⟨rfl | h, h'⟩)
          · exact Or.inl (Or.inl h)
          · exact Or.inl (Or.inr rfl)
          · by_cases hva : v = a
            · exact Or.inl (Or.inr hva)
            · exact Or.inr ⟨h, by tauto⟩

theorem visit_spec (s : Fin n) : ∀ (seen : Finset (Fin n)) (queue : List (Fin n)),
    Inv out s seen queue → ∀ v, v ∈ visit out seen queue ↔ Reach out s v := by
  intro seen queue
  induction seen, queue using visit.induct out with
  | case1 seen =>
    intro inv v
    rw [visit]
    refine ⟨inv.reach v, fun h => ?_⟩
    induction h with
    | refl => exact inv.source
    | tail _ hw hv => exact inv.closed _ hv (List.not_mem_nil) _ hw
  | case2 seen a queue ih =>
    intro inv v
    rw [visit]
    obtain ⟨h1, h2⟩ := scan_spec (out a) seen queue
    have ha : a ∈ seen := inv.queued a List.mem_cons_self
    refine ih ⟨(h1 _).mpr (Or.inl inv.source), ?_, ?_, ?_⟩ v
    · intro w hw
      rcases (h1 w).mp hw with hw | hw
      · exact inv.reach w hw
      · exact (inv.reach a ha).tail hw
    · intro w hw
      rcases (h2 w).mp hw with hw | hw
      · exact (h1 w).mpr (Or.inl (inv.queued w (List.mem_cons_of_mem _ hw)))
      · exact (h1 w).mpr (Or.inr hw.1)
    · intro w hw hq x hx
      have hq' : w ∉ queue ∧ (w ∈ out a → w ∈ seen) := by
        rw [h2] at hq; tauto
      have hs : w ∈ seen := by
        rcases (h1 w).mp hw with h | h
        · exact h
        · exact hq'.2 h
      by_cases hwa : w = a
      · subst hwa; exact (h1 x).mpr (Or.inr hx)
      · exact (h1 x).mpr (Or.inl (inv.closed w hs (by simp [hwa, hq'.1]) x hx))

-- Status: proved
/-- **Exactly the reachable nodes.** For a source that is a node, `bfs` returns the nodes that a
path of edges reaches from it, and no others. In particular the end of every edge that starts in
the result is in the result. -/
theorem bfs_returns_reachable (s : Fin n) :
    ∃ found, bfs out s = some found ∧ (∀ v, v ∈ found ↔ Reach out s v) ∧
      ∀ a ∈ found, ∀ b ∈ out a, b ∈ found := by
  have h := visit_spec out s {s} [s] ⟨by simp, by
    intro v hv; rw [Finset.mem_singleton] at hv; subst hv; exact Relation.ReflTransGen.refl,
    by simp, by intro v hv hq; simp_all⟩
  refine ⟨_, by simp [bfs], h, fun a ha b hb => ?_⟩
  rw [h] at ha ⊢
  exact ha.tail hb

-- Status: proved
/-- **The source is found**, and a source that is no node of the graph gives an error. -/
theorem source_is_returned (source : ℕ) :
    (∀ h : source < n, ∃ found, bfs out source = some found ∧ ⟨source, h⟩ ∈ found) ∧
    (n ≤ source → bfs out source = none) := by
  constructor
  · intro h
    obtain ⟨found, h1, h2, -⟩ := bfs_returns_reachable out ⟨source, h⟩
    exact ⟨found, h1, (h2 _).mpr Relation.ReflTransGen.refl⟩
  · intro h
    simp [bfs, Nat.not_lt.mpr h]

end bfs

end ProvableContracts.Sparse.PageRankAndReach
