import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.Order.WithBot
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# K-means: Lloyd's iteration
Contract: `contracts/kmeans-kernel-v1.yaml`.

Code: `kmeans_assign_scalar` and `kmeans_update_scalar` in
`crates/aprender-contracts/src/kernels/kmeans.rs`, and `KMeans` in
`crates/aprender-core/src/cluster/kmeans_impl.rs` (`assign_labels`, `nearest`, `squared_distance`,
`squared_distances`, `centroids_by_feature`, `update_centroids`, `fit`).

Points and centroids are read by row: `x i j` is feature `j` of point `i`, `c k j` feature `j` of
centroid `k`. The two loops for the labels and the reordering of the centroids are modelled for
values of any type, so no law of real numbers is used and floats are included. The minimum, the
sign and the descent of the objective are over the reals.

A cluster without points keeps its centroid in both updates (`meanStep_empty`). The descent does not
depend on that: it is proved for any centroid of an empty cluster.
-/

namespace ProvableContracts.Clustering.LloydIteration

open Finset

/-! ## The code -/

section Code

variable {α β : Type} [Zero α] [Add α] [Sub α] [Mul α] [LT β] [DecidableLT β]

/-- `squared_distance`: one point, one centroid, added up in feature order. -/
def sqDist (D : ℕ) (p q : ℕ → α) : α :=
  (List.range D).foldl (fun acc j => acc + (p j - q j) * (p j - q j)) 0

/-- The loop of `nearest` over the first `m` clusters: best distance and its cluster. The distance
starts at `top`, and only a smaller one replaces it. -/
def searchState (top : β) (dist : ℕ → β) (m : ℕ) : β × ℕ :=
  (List.range m).foldl (fun s k => if dist k < s.1 then (dist k, k) else s) (top, 0)

/-- `nearest`. -/
def nearest (top : β) (dist : ℕ → β) (K : ℕ) : ℕ := (searchState top dist K).2

/-- Label of one point, by row. `key` maps a distance into the type it is compared in: the identity
for floats, the inclusion into the reals with infinity for reals. -/
def rowLabel (top : β) (key : α → β) (K D : ℕ) (p : ℕ → α) (c : ℕ → ℕ → α) : ℕ :=
  nearest top (fun k => key (sqDist D p (c k))) K

/-- The four loops of `centroids_by_feature`, as the list of `(k, j)` they visit. -/
def tileOrder (K D : ℕ) : List (ℕ × ℕ) :=
  (List.range ((K + 15) / 16)).flatMap fun a =>
    (List.range ((D + 15) / 16)).flatMap fun b =>
      (List.range' (16 * a) (min (16 * a + 16) K - 16 * a)).flatMap fun k =>
        (List.range' (16 * b) (min (16 * b + 16) D - 16 * b)).map fun j => (k, j)

/-- `centroids_by_feature`: `by_feature[j * n_clusters + k] = rows[k][j]`, tile by tile. -/
def featureBuffer (K D : ℕ) (c : ℕ → ℕ → α) : ℕ → α :=
  (tileOrder K D).foldl (fun buf p => Function.update buf (p.2 * K + p.1) (c p.1 p.2)) (fun _ => 0)

/-- `squared_distances`: all clusters advance together, one feature at a time. -/
def allDistances (K D : ℕ) (p : ℕ → α) (buf : ℕ → α) : ℕ → α :=
  (List.range D).foldl
    (fun dist j k => dist k + (p j - buf (j * K + k)) * (p j - buf (j * K + k))) (fun _ => 0)

/-- Label of one point, by feature. -/
def featureLabel (top : β) (key : α → β) (K D : ℕ) (p : ℕ → α) (buf : ℕ → α) : ℕ :=
  nearest top (fun k => key (allDistances K D p buf k)) K

/-- The closure `assign(first, labels)` for `len` labels. -/
def assignFrom (label : ℕ → ℕ) (first len : ℕ) : List ℕ :=
  (List.range len).map fun i => label (first + i)

/-- `par_chunks_mut(size)`: chunk `m` starts at `m * size`, the last one may be short. -/
def assignInChunks (label : ℕ → ℕ) (size n : ℕ) : List ℕ :=
  (List.range ((n + size - 1) / size)).flatMap fun m =>
    assignFrom label (m * size) (min size (n - m * size))

/-- `assign_labels`, with the outcome of its two speed tests as arguments: whether it goes by
feature, and the chunk size if it runs in parallel. -/
def assignLabels (byFeature : Bool) (chunk : Option ℕ) (top : β) (key : α → β) (n K D : ℕ)
    (x c : ℕ → ℕ → α) : List ℕ :=
  let buf := featureBuffer K D c
  let label := fun i =>
    if byFeature then featureLabel top key K D (x i) buf else rowLabel top key K D (x i) c
  match chunk with
  | some size => assignInChunks label size n
  | none => assignFrom label 0 n

/-- The loop of `fit`: assign, update, stop when converged or after `max_iter` rounds. Gives the
centroids, the last labels and the number of rounds. -/
def fitLoop {C : Type} (assign : C → List ℕ) (upd : C → List ℕ → C) (converged : C → C → Bool) :
    ℕ → ℕ → C → List ℕ → C × List ℕ × ℕ
  | 0, done, c, labels => (c, labels, done)
  | fuel + 1, done, c, _ =>
    let labels := assign c
    let c' := upd c labels
    if converged c c' then (c', labels, done + 1)
    else fitLoop assign upd converged fuel (done + 1) c' labels

end Code

/-- First loop of the update: the sums and the counts, one point after the other. -/
noncomputable def sumsAndCounts (n : ℕ) (x : ℕ → ℕ → ℝ) (label : ℕ → ℕ) : (ℕ → ℕ → ℝ) × (ℕ → ℕ) :=
  (List.range n).foldl
    (fun s i => (Function.update s.1 (label i) fun j => s.1 (label i) j + x i j,
      Function.update s.2 (label i) (s.2 (label i) + 1))) (fun _ _ => 0, fun _ => 0)

/-- `update_centroids` and `kmeans_update_scalar`: divide where the count is positive. A cluster
without points keeps its old centroid `c k`. -/
noncomputable def meanStep (n : ℕ) (x : ℕ → ℕ → ℝ) (label : ℕ → ℕ) (c : ℕ → ℕ → ℝ) (k j : ℕ) : ℝ :=
  let s := sumsAndCounts n x label
  if 0 < s.2 k then s.1 k j / s.2 k else c k j

/-- The objective of the contract. -/
noncomputable def objective (n D : ℕ) (x c : ℕ → ℕ → ℝ) (label : ℕ → ℕ) : ℝ :=
  ∑ i ∈ range n, sqDist D (x i) (c (label i))

/-- The label the code gives point `i`. `top` is infinity in `KMeans` and in `kmeans_assign_scalar`.
-/
noncomputable def labelOf (top : WithTop ℝ) (K D : ℕ) (x c : ℕ → ℕ → ℝ) (i : ℕ) : ℕ :=
  rowLabel top (fun r : ℝ => (r : WithTop ℝ)) K D (x i) c

/-- Centroids after `t` rounds of assignment and update. -/
noncomputable def centroidsAfter (top : WithTop ℝ) (n K D : ℕ) (x c₀ : ℕ → ℕ → ℝ) : ℕ → ℕ → ℕ → ℝ
  | 0 => c₀
  | t + 1 =>
    let c := centroidsAfter top n K D x c₀ t
    meanStep n x (labelOf top K D x c) c

/-! ## Labels: valid, and the same on every path, for values of any type -/

section AnyType

theorem searchState_succ {β : Type} [LT β] [DecidableLT β] (top : β) (dist : ℕ → β) (m : ℕ) :
    searchState top dist (m + 1) =
      if dist m < (searchState top dist m).1 then (dist m, m) else searchState top dist m := by
  simp [searchState, List.range_succ]

theorem nearest_lt {β : Type} [LT β] [DecidableLT β] (top : β) (dist : ℕ → β) {K : ℕ} (hK : 0 < K) : nearest top dist K < K := by
  have h : ∀ m, m ≤ K → (searchState top dist m).2 < K := by
    intro m
    induction m with
    | zero => intro _; exact hK
    | succ m ih =>
      intro hm
      rw [searchState_succ]
      split
      · exact hm
      · exact ih (by omega)
  exact h K le_rfl

theorem nearest_congr {β : Type} [LT β] [DecidableLT β] (top : β) {d₁ d₂ : ℕ → β} {K : ℕ} (h : ∀ k < K, d₁ k = d₂ k) :
    nearest top d₁ K = nearest top d₂ K := by
  unfold nearest searchState
  congr 1
  apply List.foldl_ext
  intro s k hk
  rw [h k (List.mem_range.mp hk)]

theorem mem_tileOrder {K D k j : ℕ} : (k, j) ∈ tileOrder K D ↔ k < K ∧ j < D := by
  simp only [tileOrder, List.mem_flatMap, List.mem_map, List.mem_range, List.mem_range'_1,
    Prod.mk.injEq]
  constructor
  · rintro ⟨a, _, b, _, k', hk', j', hj', rfl, rfl⟩
    omega
  · rintro ⟨hk, hj⟩
    exact ⟨k / 16, by omega, j / 16, by omega, k, by omega, j, by omega, rfl, rfl⟩

theorem address_inj {K k k' j j' : ℕ} (hk : k < K) (hk' : k' < K)
    (h : j * K + k = j' * K + k') : j = j' ∧ k = k' := by
  have hj : j = j' := by
    have := congrArg (· / K) h
    simpa [Nat.mul_comm _ K, Nat.mul_add_div (by omega : 0 < K), Nat.div_eq_of_lt hk,
      Nat.div_eq_of_lt hk'] using this
  subst hj
  exact ⟨rfl, by omega⟩

/-- The tiled loops leave the centroids by feature. -/
theorem featureBuffer_apply {α : Type} [Zero α] (c : ℕ → ℕ → α) {K D k j : ℕ} (hk : k < K) (hj : j < D) :
    featureBuffer K D c (j * K + k) = c k j := by
  have h : ∀ (l : List (ℕ × ℕ)) (buf : ℕ → α), (∀ p ∈ l, p.1 < K) →
      ((k, j) ∈ l ∨ buf (j * K + k) = c k j) →
      l.foldl (fun buf p => Function.update buf (p.2 * K + p.1) (c p.1 p.2)) buf (j * K + k)
        = c k j := by
    intro l
    induction l with
    | nil => intro buf _ h; simpa using h
    | cons p l ih =>
      intro buf hl h
      rw [List.foldl_cons]
      apply ih _ (fun q hq => hl q (List.mem_cons_of_mem _ hq))
      by_cases hp : j * K + k = p.2 * K + p.1
      · right
        obtain ⟨h1, h2⟩ := address_inj hk (hl p List.mem_cons_self) hp
        rw [hp, Function.update_self, ← h1, ← h2]
      · rcases h with h | h
        · rcases List.mem_cons.mp h with h | h
          · exact absurd (by rw [← h]) hp
          · exact Or.inl h
        · right
          rw [Function.update_of_ne hp, h]
  exact h _ _ (fun p hp => (mem_tileOrder.mp hp).1) (Or.inl (mem_tileOrder.mpr ⟨hk, hj⟩))

theorem allDistances_eq {α : Type} [Zero α] [Add α] [Sub α] [Mul α] (p : ℕ → α) (c : ℕ → ℕ → α) {K D k : ℕ} (hk : k < K) :
    allDistances K D p (featureBuffer K D c) k = sqDist D p (c k) := by
  have h : ∀ m, m ≤ D → (List.range m).foldl
      (fun (dist : ℕ → α) j k => dist k + (p j - featureBuffer K D c (j * K + k)) *
        (p j - featureBuffer K D c (j * K + k))) (fun _ => 0) k =
      (List.range m).foldl (fun acc j => acc + (p j - c k j) * (p j - c k j)) 0 := by
    intro m
    induction m with
    | zero => intro _; rfl
    | succ m ih =>
      intro hm
      rw [List.range_succ, List.foldl_append, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      rw [ih (by omega), featureBuffer_apply c hk (by omega : m < D)]
  exact h D le_rfl

/-- The chunks, one after the other, are the labels of one pass. -/
theorem assignInChunks_eq (label : ℕ → ℕ) {size : ℕ} (hs : 0 < size) (n : ℕ) :
    assignInChunks label size n = assignFrom label 0 n := by
  have h : ∀ m, (List.range m).flatMap (fun m =>
      assignFrom label (m * size) (min size (n - m * size))) =
      assignFrom label 0 (min (m * size) n) := by
    intro m
    induction m with
    | zero => simp [assignFrom]
    | succ m ih =>
      rw [List.range_succ, List.flatMap_append, ih]
      simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, assignFrom, Nat.zero_add]
      rcases Nat.le_total (m * size) n with hm | hm
      · have e : min ((m + 1) * size) n = m * size + min size (n - m * size) := by
          rw [Nat.add_mul, Nat.one_mul]; omega
        rw [e, List.range_add, List.map_append, List.map_map, Nat.min_eq_left hm]
        rfl
      · have e : min ((m + 1) * size) n = n := by
          rw [Nat.add_mul, Nat.one_mul]; omega
        rw [e, Nat.min_eq_right hm, Nat.sub_eq_zero_of_le hm]
        simp
  have hc : n ≤ (n + size - 1) / size * size := by
    have h1 := Nat.div_add_mod (n + size - 1) size
    have h2 := Nat.mod_lt (n + size - 1) hs
    rw [Nat.mul_comm] at h1
    omega
  rw [assignInChunks, h, Nat.min_eq_right hc]

/-- KM-EQ-006, for values of any type. The tiled loops visit exactly the entries of the centroids
and leave them by feature. The distances of the loop over clusters are those of the loop over rows.
So, whatever the two speed tests decide and for any chunk size, `assign_labels` gives the labels of
the plain loop by row, and `fit` gives the same centroids, labels and number of rounds. -/
theorem fast_assignment_matches_row_reference {α β : Type} [Zero α] [Add α] [Sub α] [Mul α]
    [LT β] [DecidableLT β] (top : β) (key : α → β) (n K D : ℕ) (x : ℕ → ℕ → α)
    (byFeature : Bool) (chunk : Option ℕ) (hchunk : ∀ s ∈ chunk, 0 < s) :
    (∀ k j, (k, j) ∈ tileOrder K D ↔ k < K ∧ j < D) ∧
    (∀ (c : ℕ → ℕ → α) k j, k < K → j < D → featureBuffer K D c (j * K + k) = c k j) ∧
    (∀ (c : ℕ → ℕ → α) p k, k < K →
      allDistances K D p (featureBuffer K D c) k = sqDist D p (c k)) ∧
    (∀ c, assignLabels byFeature chunk top key n K D x c =
      (List.range n).map fun i => rowLabel top key K D (x i) c) ∧
    (∀ upd converged fuel done c labels,
      fitLoop (assignLabels byFeature chunk top key n K D x) upd converged fuel done c labels =
      fitLoop (fun c => (List.range n).map fun i => rowLabel top key K D (x i) c)
        upd converged fuel done c labels) := by
  have hl : ∀ c, assignLabels byFeature chunk top key n K D x c =
      (List.range n).map fun i => rowLabel top key K D (x i) c := by
    intro c
    have hf : ∀ i, (if byFeature then featureLabel top key K D (x i) (featureBuffer K D c)
        else rowLabel top key K D (x i) c) = rowLabel top key K D (x i) c := by
      intro i
      cases byFeature with
      | false => rfl
      | true => exact nearest_congr top fun k hk => by rw [allDistances_eq (x i) c hk]
    cases chunk with
    | none => simp only [assignLabels, hf, assignFrom, Nat.zero_add]
    | some s =>
      simp only [assignLabels, hf]
      rw [assignInChunks_eq _ (hchunk s rfl)]
      simp only [assignFrom, Nat.zero_add]
  refine ⟨fun k j => mem_tileOrder, fun c k j => featureBuffer_apply c,
    fun c p k => allDistances_eq p c, hl, ?_⟩
  intro upd converged fuel done c labels
  rw [show assignLabels byFeature chunk top key n K D x = _ from funext hl]

/-- KM-INV-004, for values of any type and any order on them: with at least one cluster every label
of `assign_labels` is below the number of clusters, and there is one for each point. -/
theorem labels_stay_below_k {α β : Type} [Zero α] [Add α] [Sub α] [Mul α]
    [LT β] [DecidableLT β] (top : β) (key : α → β) (n : ℕ) {K : ℕ} (hK : 0 < K) (D : ℕ)
    (x c : ℕ → ℕ → α) (byFeature : Bool) (chunk : Option ℕ) (hchunk : ∀ s ∈ chunk, 0 < s) :
    (assignLabels byFeature chunk top key n K D x c).length = n ∧
    ∀ l ∈ assignLabels byFeature chunk top key n K D x c, l < K := by
  rw [(fast_assignment_matches_row_reference top key n K D x byFeature chunk hchunk).2.2.2.1 c]
  refine ⟨by simp, fun l hl => ?_⟩
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp hl
  exact nearest_lt top _ hK

end AnyType

/-! ## The nearest centroid, over the reals -/

theorem sqDist_eq_sum (D : ℕ) (p q : ℕ → ℝ) : sqDist D p q = ∑ j ∈ range D, (p j - q j) ^ 2 := by
  unfold sqDist
  induction D with
  | zero => simp
  | succ D ih =>
    rw [List.range_succ, List.foldl_append, ih, Finset.sum_range_succ]
    simp only [List.foldl_cons, List.foldl_nil]
    ring

theorem sqDist_nonneg (D : ℕ) (p q : ℕ → ℝ) : 0 ≤ sqDist D p q := by
  rw [sqDist_eq_sum]
  exact Finset.sum_nonneg fun j _ => sq_nonneg _

/-- If some distance is below the start value, the label has the smallest distance. -/
theorem nearest_le {β : Type} [LinearOrder β] (top : β) (dist : ℕ → β) {K : ℕ}
    (h : ∃ k < K, dist k < top) : ∀ j < K, dist (nearest top dist K) ≤ dist j := by
  have inv : ∀ m, (searchState top dist m).1 ≤ top ∧
      (∀ j < m, (searchState top dist m).1 ≤ dist j) ∧
      ((searchState top dist m).1 < top →
        dist (searchState top dist m).2 = (searchState top dist m).1) := by
    intro m
    induction m with
    | zero => simp [searchState]
    | succ m ih =>
      rw [searchState_succ]
      obtain ⟨h1, h2, h3⟩ := ih
      split
      · rename_i hlt
        refine ⟨hlt.le.trans h1, fun j hj => ?_, fun _ => rfl⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
        · exact hlt.le.trans (h2 j hj)
        · exact le_rfl
      · rename_i hlt
        refine ⟨h1, fun j hj => ?_, h3⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
        · exact h2 j hj
        · exact not_lt.mp hlt
  obtain ⟨_, h2, h3⟩ := inv K
  obtain ⟨k, hk, hkt⟩ := h
  intro j hj
  unfold nearest
  rw [h3 ((h2 k hk).trans_lt hkt)]
  exact h2 j hj

/-- KM-INV-001. The label is a cluster, and no centroid is nearer. For a start value of infinity,
as in the code, always; for a finite start value, if some centroid is nearer than that. -/
theorem chosen_centroid_is_nearest (K D : ℕ) (x c : ℕ → ℕ → ℝ) (i : ℕ) (top : WithTop ℝ)
    (hK : 0 < K) (htop : top = ⊤ ∨ ∃ k < K, ((sqDist D (x i) (c k) : ℝ) : WithTop ℝ) < top) :
    labelOf top K D x c i < K ∧
    ∀ j < K, sqDist D (x i) (c (labelOf top K D x c i)) ≤ sqDist D (x i) (c j) ∧
      √(∑ f ∈ range D, (x i f - c (labelOf top K D x c i) f) ^ 2) ≤
        √(∑ f ∈ range D, (x i f - c j f) ^ 2) := by
  have h : ∃ k < K, ((sqDist D (x i) (c k) : ℝ) : WithTop ℝ) < top := by
    rcases htop with rfl | h
    · exact ⟨0, hK, WithTop.coe_lt_top _⟩
    · exact h
  refine ⟨nearest_lt _ _ hK, fun j hj => ?_⟩
  have hle : sqDist D (x i) (c (labelOf top K D x c i)) ≤ sqDist D (x i) (c j) :=
    WithTop.coe_le_coe.mp (nearest_le top _ h j hj)
  refine ⟨hle, Real.sqrt_le_sqrt ?_⟩
  rwa [← sqDist_eq_sum, ← sqDist_eq_sum]

/-! ## The objective -/

/-- KM-BND-003, for any centroids and any labels. -/
theorem objective_is_nonneg (n D : ℕ) (x c : ℕ → ℕ → ℝ) (label : ℕ → ℕ) :
    0 ≤ objective n D x c label :=
  Finset.sum_nonneg fun _ _ => sqDist_nonneg _ _ _

theorem sumsAndCounts_eq (n : ℕ) (x : ℕ → ℕ → ℝ) (label : ℕ → ℕ) (k j : ℕ) :
    (sumsAndCounts n x label).1 k j = ∑ i ∈ range n with label i = k, x i j ∧
    (sumsAndCounts n x label).2 k = #{i ∈ range n | label i = k} := by
  unfold sumsAndCounts
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, Finset.range_add_one, Finset.filter_insert]
    simp only [List.foldl_cons, List.foldl_nil]
    by_cases h : label n = k
    · subst h
      rw [if_pos rfl, Finset.sum_insert (by simp), Finset.card_insert_of_notMem (by simp)]
      simp only [Function.update_self]
      exact ⟨by rw [ih.1, add_comm], by rw [ih.2]⟩
    · rw [if_neg h, Function.update_of_ne (Ne.symm h), Function.update_of_ne (Ne.symm h)]
      exact ih

/-- What the update does with a cluster that has points: its centroid is their mean. -/
theorem meanStep_of_points {n : ℕ} (x : ℕ → ℕ → ℝ) (label : ℕ → ℕ) (c : ℕ → ℕ → ℝ) {k : ℕ}
    (h : ∃ i < n, label i = k) (j : ℕ) :
    meanStep n x label c k j =
      (∑ i ∈ range n with label i = k, x i j) / #{i ∈ range n | label i = k} := by
  obtain ⟨i, hi, hik⟩ := h
  have hpos : 0 < #{i ∈ range n | label i = k} :=
    Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hi, hik⟩⟩
  simp only [meanStep, (sumsAndCounts_eq n x label k j).1, (sumsAndCounts_eq n x label k j).2,
    if_pos hpos]

/-- What the update does with a cluster without points: its centroid stays where it was. -/
theorem meanStep_empty {n : ℕ} (x : ℕ → ℕ → ℝ) (label : ℕ → ℕ) (c : ℕ → ℕ → ℝ) {k : ℕ}
    (h : ∀ i < n, label i ≠ k) (j : ℕ) : meanStep n x label c k j = c k j := by
  have he : {i ∈ range n | label i = k} = (∅ : Finset ℕ) :=
    Finset.filter_eq_empty_iff.mpr fun i hi => h i (Finset.mem_range.mp hi)
  simp only [meanStep, (sumsAndCounts_eq n x label k j).2, he]
  simp

/-- KM-INV-007. The update equation, both halves: a cluster with points gets their mean, and a
cluster without points keeps its centroid. -/
theorem new_centroid_is_mean_or_old (n : ℕ) (x : ℕ → ℕ → ℝ) (label : ℕ → ℕ) (c : ℕ → ℕ → ℝ)
    (k j : ℕ) :
    ((∃ i < n, label i = k) → meanStep n x label c k j =
      (∑ i ∈ range n with label i = k, x i j) / #{i ∈ range n | label i = k}) ∧
    ((∀ i < n, label i ≠ k) → meanStep n x label c k j = c k j) :=
  ⟨fun h => meanStep_of_points x label c h j, fun h => meanStep_empty x label c h j⟩

/-- The mean of some numbers has the smallest sum of squared differences to them. -/
theorem mean_minimizes (s : Finset ℕ) (y : ℕ → ℝ) (a : ℝ) :
    ∑ i ∈ s, (y i - (∑ i ∈ s, y i) / #s) ^ 2 ≤ ∑ i ∈ s, (y i - a) ^ 2 := by
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  · have hn : (#s : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr hs)
    set m := (∑ i ∈ s, y i) / #s with hm
    have hsum : ∑ i ∈ s, (y i - m) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, hm]
      field_simp
      ring
    have e : ∑ i ∈ s, (y i - a) ^ 2 =
        ∑ i ∈ s, (y i - m) ^ 2 + 2 * (m - a) * ∑ i ∈ s, (y i - m) + ∑ _i ∈ s, (m - a) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    have : 0 ≤ ∑ _i ∈ s, (m - a) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    rw [e, hsum]
    linarith

/-- With the labels fixed, moving each centroid that has points to their mean does not raise the
objective. The other centroids may be anything. -/
theorem objective_mean_le (n D : ℕ) (x c c' : ℕ → ℕ → ℝ) (label : ℕ → ℕ)
    (hc' : ∀ k, (∃ i < n, label i = k) → c' k = meanStep n x label c k) :
    objective n D x c' label ≤ objective n D x c label := by
  simp only [objective, sqDist_eq_sum]
  rw [Finset.sum_comm, Finset.sum_comm (s := range n)]
  refine Finset.sum_le_sum fun j _ => ?_
  have hmaps : ∀ i ∈ range n, label i ∈ (range n).image label := fun i hi =>
    Finset.mem_image_of_mem label hi
  rw [← Finset.sum_fiberwise_of_maps_to hmaps, ← Finset.sum_fiberwise_of_maps_to hmaps]
  refine Finset.sum_le_sum fun k hk => ?_
  obtain ⟨i, hi, hik⟩ := Finset.mem_image.mp hk
  have hp : ∃ i < n, label i = k := ⟨i, Finset.mem_range.mp hi, hik⟩
  have e1 : ∑ i ∈ range n with label i = k, (x i j - c' (label i) j) ^ 2 =
      ∑ i ∈ range n with label i = k, (x i j -
        (∑ i ∈ range n with label i = k, x i j) / #{i ∈ range n | label i = k}) ^ 2 :=
    Finset.sum_congr rfl fun i hi => by
      rw [(Finset.mem_filter.mp hi).2, hc' k hp, meanStep_of_points x label c hp]
  have e2 : ∑ i ∈ range n with label i = k, (x i j - c (label i) j) ^ 2 =
      ∑ i ∈ range n with label i = k, (x i j - c k j) ^ 2 :=
    Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.mp hi).2]
  rw [e1, e2]
  exact mean_minimizes _ (fun i => x i j) (c k j)

/-- KM-MON-002. Write `J c` for the objective of centroids `c` with the labels the code gives them.

One round of assignment and update, then the next assignment, does not raise `J`. This holds for the
centroids of the code, where a cluster without points keeps its own, and for any other choice for
those clusters. So `J` never grows from round to round, from any
starting centroids. The start value `top` of the search is infinity, as in the code, or else must
exceed some distance of each point. -/
theorem objective_never_grows (n K D : ℕ) (hK : 0 < K) (x : ℕ → ℕ → ℝ) (top : WithTop ℝ) :
    let J := fun c => objective n D x c (labelOf top K D x c)
    let inRange := fun c : ℕ → ℕ → ℝ =>
      top = ⊤ ∨ ∀ i < n, ∃ k < K, ((sqDist D (x i) (c k) : ℝ) : WithTop ℝ) < top
    (∀ c, inRange (meanStep n x (labelOf top K D x c) c) →
      J (meanStep n x (labelOf top K D x c) c) ≤ J c) ∧
    (∀ c c' : ℕ → ℕ → ℝ, inRange c' →
      (∀ k, (∃ i < n, labelOf top K D x c i = k) → c' k = meanStep n x (labelOf top K D x c) c k) →
      J c' ≤ J c) ∧
    (∀ c₀ t, inRange (centroidsAfter top n K D x c₀ (t + 1)) →
      J (centroidsAfter top n K D x c₀ (t + 1)) ≤ J (centroidsAfter top n K D x c₀ t)) := by
  intro J inRange
  have key : ∀ c c' : ℕ → ℕ → ℝ, inRange c' →
      (∀ k, (∃ i < n, labelOf top K D x c i = k) → c' k = meanStep n x (labelOf top K D x c) c k) →
      J c' ≤ J c := by
    intro c c' hr hc'
    refine le_trans (Finset.sum_le_sum fun i hi => ?_) (objective_mean_le n D x c c' _ hc')
    exact ((chosen_centroid_is_nearest K D x c' i top hK
      (hr.imp id fun h => h i (Finset.mem_range.mp hi))).2 _ (nearest_lt _ _ hK)).1
  exact ⟨fun c hr => key c _ hr fun _ _ => rfl, key, fun c₀ t hr => key _ _ hr fun _ _ => rfl⟩

end ProvableContracts.Clustering.LloydIteration
