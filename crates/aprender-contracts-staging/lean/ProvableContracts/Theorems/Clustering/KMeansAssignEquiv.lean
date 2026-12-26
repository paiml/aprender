/-!
# K-Means Feature-Major Loop, Threshold Dispatch & Parallel Assignment Equivalence (#9856 / #9885)
Contract: `contracts/kmeans-kernel-v1.yaml` (`KM-EQ-006`, `crates/aprender-core/src/cluster/kmeans_impl.rs`).
Pure Lean 4 core (no Mathlib). SIMD/FMA/NaN behavior is witnessed by `tests_kmeans_reference.rs`.
-/
namespace ProvableContracts.Theorems.Clustering.KMeansAssignEquiv
def rowFold {α β : Type} (init : α) (step : α → β → β → α)
    (point : Nat → β) (centroidRow : Nat → β) : Nat → α
  | 0 => init
  | j + 1 => step (rowFold init step point centroidRow j) (point j) (centroidRow j)
def featureFold {α β : Type} (init : α) (step : α → β → β → α)
    (point : Nat → β) (byFeature : Nat → Nat → β) : Nat → (Nat → α)
  | 0 => fun _ => init
  | j + 1 => let prev := featureFold init step point byFeature j; fun k => step (prev k) (point j) (byFeature j k)
def nearestLoop {α : Type} (lt : α → α → Bool) (dist : Nat → α) : Nat → Nat → Nat → α → Nat
  | _, 0, bestIdx, _ => bestIdx
  | k, rem + 1, bestIdx, bestDist =>
    let d := dist k
    if lt d bestDist then nearestLoop lt dist (k + 1) rem k d else nearestLoop lt dist (k + 1) rem bestIdx bestDist
def assignDispatch {α β : Type} (byFeat : Bool) (init : α) (step : α → β → β → α)
    (lt : α → α → Bool) (infVal : α) (K D : Nat)
    (point : Nat → β) (rows : Nat → Nat → β) (byFeature : Nat → Nat → β) : Nat :=
  if byFeat then nearestLoop lt (featureFold init step point byFeature D) 0 K 0 infVal
  else nearestLoop lt (fun k => rowFold init step point (rows k) D) 0 K 0 infVal
def assignBatch {α β : Type} (byFeat isPar : Bool) (init : α) (step : α → β → β → α)
    (lt : α → α → Bool) (infVal : α) (K D : Nat) (chunks : List (List (Nat → β)))
    (rows : Nat → Nat → β) : List Nat :=
  let byFeature : Nat → Nat → β := fun j k => rows k j
  let f := fun p => assignDispatch byFeat init step lt infVal K D p rows byFeature
  if isPar then (chunks.map (List.map f)).flatten else chunks.flatten.map f
def lloydIter {C L : Type} (assign : C → L) (update : L → C) : Nat → C → C
  | 0, c => c
  | t + 1, c => lloydIter assign update t (update (assign c))
theorem blocked_tile_covers_all (K D k j k0 j0 : Nat) (hk : k < K) (hj : j < D) :
    ((k / 16) * 16 ≤ k ∧ k < min ((k / 16) * 16 + 16) K ∧
     (j / 16) * 16 ≤ j ∧ j < min ((j / 16) * 16 + 16) D) ∧
    (k0 % 16 = 0 → j0 % 16 = 0 → k0 ≤ k → k < k0 + 16 → j0 ≤ j → j < j0 + 16 →
      k0 = (k / 16) * 16 ∧ j0 = (j / 16) * 16) := by omega
theorem feature_major_index_inj (K D k1 k2 j1 j2 : Nat)
    (hk1 : k1 < K) (hk2 : k2 < K) (hj1 : j1 < D) :
    j1 * K + k1 < K * D ∧ (j1 * K + k1 = j2 * K + k2 → j1 = j2 ∧ k1 = k2) := by
  constructor
  · have h1 : (j1 + 1) * K ≤ D * K := Nat.mul_le_mul_right K hj1
    have h2 : j1 * K + k1 < (j1 + 1) * K := by rw [Nat.add_mul, Nat.one_mul]; omega
    rw [Nat.mul_comm K D]; omega
  · intro heq
    have hK : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le k1) hk1
    have hd1 : (j1 * K + k1) / K = j1 := by rw [Nat.mul_comm, Nat.mul_add_div hK, Nat.div_eq_of_lt hk1, Nat.add_zero]
    have hd2 : (j2 * K + k2) / K = j2 := by rw [Nat.mul_comm, Nat.mul_add_div hK, Nat.div_eq_of_lt hk2, Nat.add_zero]
    have hj : j1 = j2 := by rw [← hd1, ← hd2, heq]
    subst hj; exact ⟨rfl, by omega⟩
theorem feature_loop_eq_row_loop {α β : Type} (init : α) (step : α → β → β → α)
    (point : Nat → β) (rows : Nat → Nat → β) (byFeature : Nat → Nat → β)
    (htrans : ∀ j k, byFeature j k = rows k j) (D k : Nat) :
    featureFold init step point byFeature D k = rowFold init step point (rows k) D := by
  induction D with
  | zero => rfl
  | succ j ih => simp only [featureFold, rowFold, ih, htrans j k]
theorem assign_labels_equiv {α β : Type} (byFeat isPar : Bool)
    (init : α) (step : α → β → β → α) (lt : α → α → Bool) (infVal : α) (K D : Nat)
    (rows byFeature : Nat → Nat → β) (htrans : ∀ j k, byFeature j k = rows k j)
    (chunks : List (List (Nat → β))) :
    let f := fun p => assignDispatch byFeat init step lt infVal K D p rows byFeature
    let ref := fun p => assignDispatch false init step lt infVal K D p rows byFeature
    (if isPar then (chunks.map (List.map f)).flatten else chunks.flatten.map f) =
      chunks.flatten.map ref := by
  have hf : (fun p => assignDispatch byFeat init step lt infVal K D p rows byFeature) =
      (fun p => assignDispatch false init step lt infVal K D p rows byFeature) := by
    funext p
    cases byFeat with
    | false => rfl
    | true =>
      have hfun : featureFold init step p byFeature D = (fun k => rowFold init step p (rows k) D) := by
        funext k; exact feature_loop_eq_row_loop init step p rows byFeature htrans D k
      simp only [assignDispatch, ↓reduceIte, Bool.false_eq_true, hfun]
  have hpar : ∀ (g : (Nat → β) → Nat) (cs : List (List (Nat → β))),
      (cs.map (List.map g)).flatten = cs.flatten.map g := by
    intro g cs; induction cs with | nil => rfl | cons c cs ih => simp only [List.map_cons, List.flatten_cons, List.map_append, ih]
  cases isPar with
  | false => simp only [Bool.false_eq_true, ↓reduceIte, hf]
  | true => simp only [↓reduceIte, hf, hpar]
theorem lloyd_iter_equiv {C L : Type} (assign1 assign2 : C → L) (update : L → C)
    (heq : ∀ c, assign1 c = assign2 c) (t : Nat) (c0 : C) :
    lloydIter assign1 update t c0 = lloydIter assign2 update t c0 := by
  induction t generalizing c0 with
  | zero => rfl
  | succ t ih => simp only [lloydIter, heq c0, ih]
/-- Combined soundness property for `KM-EQ-006` with per-conjunct bounds (valid for `D = 0` and `K = 0`)
    and `lloydIter` instantiated directly on `assignBatch`. -/
theorem kmeans_assign_equiv_sound {α β : Type} (byFeat isPar : Bool)
    (init : α) (step : α → β → β → α) (lt : α → α → Bool) (infVal : α)
    (K D t : Nat) (point : Nat → β) (rows : Nat → Nat → β)
    (chunks : List (List (Nat → β))) (update : List Nat → (Nat → Nat → β)) :
    (∀ k j k0 j0, k < K → j < D →
      ((k / 16) * 16 ≤ k ∧ k < min ((k / 16) * 16 + 16) K ∧
       (j / 16) * 16 ≤ j ∧ j < min ((j / 16) * 16 + 16) D) ∧
      (k0 % 16 = 0 → j0 % 16 = 0 → k0 ≤ k → k < k0 + 16 → j0 ≤ j → j < j0 + 16 →
        k0 = (k / 16) * 16 ∧ j0 = (j / 16) * 16)) ∧
    (∀ k1 k2 j1 j2, k1 < K → k2 < K → j1 < D →
      j1 * K + k1 < K * D ∧ (j1 * K + k1 = j2 * K + k2 → j1 = j2 ∧ k1 = k2)) ∧
    (∀ byFeature, (∀ j k, byFeature j k = rows k j) →
      (∀ k, featureFold init step point byFeature D k = rowFold init step point (rows k) D) ∧
      ((if isPar then (chunks.map (List.map (fun p => assignDispatch byFeat init step lt infVal K D p rows byFeature))).flatten
        else chunks.flatten.map (fun p => assignDispatch byFeat init step lt infVal K D p rows byFeature)) =
        chunks.flatten.map (fun p => assignDispatch false init step lt infVal K D p rows byFeature))) ∧
    lloydIter (assignBatch byFeat isPar init step lt infVal K D chunks) update t rows =
      lloydIter (assignBatch false false init step lt infVal K D chunks) update t rows := by
  refine ⟨fun k j k0 j0 hk hj => blocked_tile_covers_all K D k j k0 j0 hk hj,
    fun k1 k2 j1 j2 hk1 hk2 hj1 => feature_major_index_inj K D k1 k2 j1 j2 hk1 hk2 hj1,
    fun byFeature htrans => ⟨fun k => feature_loop_eq_row_loop init step point rows byFeature htrans D k,
      assign_labels_equiv byFeat isPar init step lt infVal K D rows byFeature htrans chunks⟩, ?_⟩
  exact lloyd_iter_equiv _ _ update
    (fun r => assign_labels_equiv byFeat isPar init step lt infVal K D r (fun j k => r k j) (fun _ _ => rfl) chunks)
    t rows
end ProvableContracts.Theorems.Clustering.KMeansAssignEquiv
