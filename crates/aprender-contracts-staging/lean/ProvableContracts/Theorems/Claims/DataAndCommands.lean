import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.SplitIfs

/-!
# Claims: Data Splitting, CLI Exit Codes, Model Merging, and NF4 Codebook

Machine-checked proofs backing claims 42, 86, 89, 116, 165, and 339:
- **Claims 42 & 89**: Row conservation for two-way/three-way splits
  (`aprender::model_selection::train_test_split` in
  `crates/aprender-core/src/model_selection/alpha.rs`,
  `alimentar::split::DatasetSplit::from_ratios` and `DatasetSplit::stratified`
  with `collect_groups` in `crates/aprender-data/src/split.rs`).
- **Claim 86**: Non-zero exit codes and failure-class partition for all 19
  variants of `CliError::exit_code_value` (`crates/apr-cli/src/error.rs`).
- **Claims 116 & 165**: Reference-model tensor conservation for model merging
  (`crates/aprender-core/src/format/converter/merge.rs`, `ties_merge.rs`,
  `advanced_merge.rs`; `crates/aprender-train/src/merge/ensemble/weighted.rs`,
  `crates/aprender-train/src/merge/mod.rs`).
- **Claim 339**: NF4 codebook strict monotonicity, exact roundtrip, tie
  handling, near-optimality of the hardcoded `f32` thresholds, exact-midpoint
  nearest-neighbor optimality, and counterexamples at thresholds 0 and 3
  (`crates/aprender-compute/src/brick/quant_ops/nf4.rs`).

Whole-number and list steps are proved exactly over `Nat`, `Int`, `UInt8`,
`Fin`, and `List`; NF4 codebook/threshold steps are modeled over `ℝ` using the
exact IEEE-754 `f32` dyadic rationals (`m / 2^e`) compiled by `nf4.rs`.
-/

namespace ProvableContracts.Claims

/-! ## Part 1: Data Splitting (Claims 42 & 89) -/

/-- Two-way index slice matching `aprender::model_selection::train_test_split`
    (`crates/aprender-core/src/model_selection/alpha.rs`). -/
def splitTwoWay (p : List Nat) (a : Nat) : List Nat × List Nat :=
  (p.take a, p.drop a)

/-- Three-way index slice matching `alimentar::split::DatasetSplit::from_ratios`
    (`crates/aprender-data/src/split.rs`: `Take(a)`, `Skip(a)` then `Take(b)`,
    `Skip(b)`). Valid for all `a b : Nat` without requiring `a + b ≤ p.length`. -/
def splitThreeWay (p : List Nat) (a b : Nat) : List Nat × List Nat × List Nat :=
  (p.take a, (p.drop a).take b, (p.drop a).drop b)

private theorem splitThreeWay_append (p : List Nat) (a b : Nat) :
    (splitThreeWay p a b).1 ++ (splitThreeWay p a b).2.1 ++ (splitThreeWay p a b).2.2 = p := by
  simp only [splitThreeWay, List.append_assoc, List.take_append_drop]

private theorem nodup_disjoint {α : Type} {l₁ l₂ : List α} (h : (l₁ ++ l₂).Nodup) :
    ∀ x ∈ l₁, x ∉ l₂ := by
  intro x hx₁ hx₂
  exact (List.nodup_append.mp h).2.2 x hx₁ x hx₂ rfl

/-- **Claim 42 (three-way unstratified split).**
    Models `alimentar::split::DatasetSplit::from_ratios`
    (`crates/aprender-data/src/split.rs`): slicing any permutation `p` of
    `0..n` by `Take(a)` / `Skip(a)` / `Take(b)` / `Skip(b)` loses no row,
    uses no row twice, keeps all three splits pairwise disjoint, and conserves
    total length `n` exactly (no tolerance).
    Hypothesis `hp` states that `shuffle_indices` permutes `0..n`. -/
theorem split_three_way_conserves (n a b : Nat) (p tr te va : List Nat)
    (hp : p.Perm (List.range n))
    (hsplit : splitThreeWay p a b = (tr, te, va)) :
    (tr ++ te ++ va).Perm (List.range n) ∧
    (tr ++ te ++ va).Nodup ∧
    tr.length + te.length + va.length = n ∧
    (∀ x ∈ tr, x ∉ te ∧ x ∉ va) ∧
    (∀ x ∈ te, x ∉ va) := by
  have heq : tr ++ te ++ va = p := by
    have h := splitThreeWay_append p a b
    rw [hsplit] at h
    exact h
  have hperm : (tr ++ te ++ va).Perm (List.range n) := heq ▸ hp
  have hnd : (tr ++ te ++ va).Nodup := hperm.nodup_iff.mpr List.nodup_range
  have hlen : tr.length + te.length + va.length = n := by
    have hl := hperm.length_eq
    simp only [List.length_append, List.length_range] at hl
    omega
  have hnd_tr_te : (tr ++ te).Nodup := (List.nodup_append.mp hnd).1
  have hd_tr_te : ∀ x ∈ tr, x ∉ te := nodup_disjoint hnd_tr_te
  have hd_trte_va : ∀ x ∈ tr ++ te, x ∉ va := nodup_disjoint hnd
  refine ⟨hperm, hnd, hlen, ?_, fun x hx => hd_trte_va x (List.mem_append_right tr hx)⟩
  intro x hx
  exact ⟨hd_tr_te x hx, hd_trte_va x (List.mem_append_left te hx)⟩

example :
    (([1, 0, 2] ++ [3] ++ [4]) : List Nat).Perm (List.range 5) ∧
    (([1, 0, 2] ++ [3] ++ [4]) : List Nat).Nodup ∧
    ([1, 0, 2] : List Nat).length + ([3] : List Nat).length + ([4] : List Nat).length = 5 ∧
    (∀ x ∈ ([1, 0, 2] : List Nat), x ∉ ([3] : List Nat) ∧ x ∉ ([4] : List Nat)) ∧
    (∀ x ∈ ([3] : List Nat), x ∉ ([4] : List Nat)) := by
  have hp : ([1, 0, 2, 3, 4] : List Nat).Perm (List.range 5) := by
    rw [show List.range 5 = [0, 1, 2, 3, 4] by decide]
    exact List.Perm.swap 0 1 [2, 3, 4]
  exact split_three_way_conserves 5 3 1 [1, 0, 2, 3, 4] [1, 0, 2] [3] [4] hp rfl

/-- **Claim 42 (two-way split).**
    Models `aprender::model_selection::train_test_split`
    (`crates/aprender-core/src/model_selection/alpha.rs`): slicing a shuffled
    index permutation `p` of `0..n` at `n_train` conserves all `n` rows without
    duplicates or overlap. -/
theorem train_test_split_conserves (n a : Nat) (p tr te : List Nat)
    (hp : p.Perm (List.range n))
    (hsplit : splitTwoWay p a = (tr, te)) :
    (tr ++ te).Perm (List.range n) ∧
    (tr ++ te).Nodup ∧
    tr.length + te.length = n ∧
    (∀ x ∈ tr, x ∉ te) := by
  have heq : tr ++ te = p := by
    have h : (splitTwoWay p a).1 ++ (splitTwoWay p a).2 = p := List.take_append_drop a p
    rw [hsplit] at h
    exact h
  have hperm : (tr ++ te).Perm (List.range n) := heq ▸ hp
  have hnd : (tr ++ te).Nodup := hperm.nodup_iff.mpr List.nodup_range
  have hlen : tr.length + te.length = n := by
    have hl := hperm.length_eq
    simp only [List.length_append, List.length_range] at hl
    exact hl
  exact ⟨hperm, hnd, hlen, nodup_disjoint hnd⟩

example :
    (([1, 0, 2] ++ [3]) : List Nat).Perm (List.range 4) ∧
    (([1, 0, 2] ++ [3]) : List Nat).Nodup ∧
    ([1, 0, 2] : List Nat).length + ([3] : List Nat).length = 4 ∧
    (∀ x ∈ ([1, 0, 2] : List Nat), x ∉ ([3] : List Nat)) := by
  have hp : ([1, 0, 2, 3] : List Nat).Perm (List.range 4) := by
    rw [show List.range 4 = [0, 1, 2, 3] by decide]
    exact List.Perm.swap 0 1 [2, 3]
  exact train_test_split_conserves 4 3 [1, 0, 2, 3] [1, 0, 2] [3] hp rfl

/-- Attach 0-based row indices starting at `k`. -/
def indexRows {α : Type} : Nat → List α → List (Nat × α)
  | _, [] => []
  | k, x :: xs => (k, x) :: indexRows (k + 1) xs

/-- Row indices whose label is `none` (null). `collect_groups` in
    `crates/aprender-data/src/split.rs` silently skips every row in this list. -/
def nullLabelRows (labels : List (Option Int)) : List Nat :=
  (indexRows 0 labels).filterMap fun p => if p.2.isNone then some p.1 else none

/-- Row indices whose label is `some _` (non-null). -/
def labeledRows (labels : List (Option Int)) : List Nat :=
  (indexRows 0 labels).filterMap fun p => if p.2.isSome then some p.1 else none

/-- Insert row index `i` into label bucket `k`, modeling
    `groups.entry(to_i64(v)).or_default().push(i)` in `collect_groups`. -/
def insertGroup (k : Int) (i : Nat) : List (Int × List Nat) → List (Int × List Nat)
  | [] => [(k, [i])]
  | (k', xs) :: rest =>
    if k = k' then (k', xs ++ [i]) :: rest
    else (k', xs) :: insertGroup k i rest

/-- Group non-null row indices by label, skipping `none` labels exactly as
    `collect_groups` in `crates/aprender-data/src/split.rs` does. -/
def collectGroups (labels : List (Option Int)) : List (Int × List Nat) :=
  (indexRows 0 labels).foldl
    (fun acc p => match p.2 with
      | some v => insertGroup v p.1 acc
      | none => acc)
    []

/-- Partition each (possibly shuffled) label group with `splitThreeWay` and
    concatenate across groups, modeling `DatasetSplit::stratified`
    (`crates/aprender-data/src/split.rs`). -/
def stratifiedSplit (groups : List (List Nat × Nat × Nat)) :
    List Nat × List Nat × List Nat :=
  groups.foldl
    (fun acc entry =>
      let cut := splitThreeWay entry.1 entry.2.1 entry.2.2
      (acc.1 ++ cut.1, acc.2.1 ++ cut.2.1, acc.2.2 ++ cut.2.2))
    ([], [], [])

private theorem indexRows_map_fst {α : Type} (k : Nat) (xs : List α) :
    (indexRows k xs).map Prod.fst = List.range' k xs.length := by
  induction xs generalizing k with
  | nil => rfl
  | cons x xs ih =>
    simp only [indexRows, List.map_cons, List.length_cons, List.range'_succ]
    exact congrArg (k :: ·) (ih (k + 1))

private theorem range'_zero_eq_range (n : Nat) : List.range' 0 n = List.range n := by
  apply List.ext_getElem
  · simp
  · intro i hi₁ hi₂
    simp

private theorem filterMap_isSome_isNone_perm (xs : List (Nat × Option Int)) :
    ((xs.filterMap fun p => if p.2.isSome then some p.1 else none) ++
     (xs.filterMap fun p => if p.2.isNone then some p.1 else none)).Perm
      (xs.map Prod.fst) := by
  induction xs with
  | nil => simp
  | cons p xs ih =>
    rcases p with ⟨i, o⟩
    cases o with
    | none => simpa using List.perm_middle.trans (ih.cons i)
    | some v => simpa using ih.cons i

private theorem labeled_append_null_perm (labels : List (Option Int)) :
    (labeledRows labels ++ nullLabelRows labels).Perm (List.range labels.length) := by
  unfold labeledRows nullLabelRows
  have h1 := filterMap_isSome_isNone_perm (indexRows 0 labels)
  rw [indexRows_map_fst, range'_zero_eq_range] at h1
  exact h1

private theorem insertGroup_flatMap_perm (k : Int) (i : Nat) (acc : List (Int × List Nat)) :
    ((insertGroup k i acc).flatMap Prod.snd).Perm (acc.flatMap Prod.snd ++ [i]) := by
  induction acc with
  | nil => simp [insertGroup]
  | cons p rest ih =>
    rcases p with ⟨k', xs⟩
    simp only [insertGroup]
    by_cases h : k = k'
    · simp only [if_pos h, List.flatMap_cons, List.append_assoc]
      exact List.Perm.append_left xs
        (List.perm_append_comm (l₁ := [i]) (l₂ := rest.flatMap Prod.snd))
    · simp only [if_neg h, List.flatMap_cons, List.append_assoc]
      exact List.Perm.append_left xs ih

private theorem collectGroups_foldl_perm (xs : List (Nat × Option Int))
    (acc : List (Int × List Nat)) :
    ((xs.foldl (fun a p => match p.2 with | some v => insertGroup v p.1 a | none => a) acc).flatMap
      Prod.snd).Perm
      (acc.flatMap Prod.snd ++ xs.filterMap fun p => if p.2.isSome then some p.1 else none) := by
  induction xs generalizing acc with
  | nil => simp
  | cons p xs ih =>
    rcases p with ⟨i, o⟩
    cases o with
    | none => simpa using ih acc
    | some v =>
      have h1 := ih (insertGroup v i acc)
      have h2 := insertGroup_flatMap_perm v i acc
      have h3 := h2.append_right (xs.filterMap fun q => if q.2.isSome then some q.1 else none)
      simpa [List.append_assoc] using h1.trans h3

/-- `collectGroups` keeps every non-null row index exactly once and drops every
    null-labeled row index. -/
theorem collectGroups_flatMap_perm (labels : List (Option Int)) :
    ((collectGroups labels).flatMap Prod.snd).Perm (labeledRows labels) := by
  simpa [collectGroups, labeledRows] using collectGroups_foldl_perm (indexRows 0 labels) []

private theorem perm_pair_interleave {α : Type} (a b x y : List α) :
    ((a ++ x) ++ (b ++ y)).Perm ((a ++ b) ++ (x ++ y)) := by
  simp only [List.append_assoc]
  apply List.Perm.append_left a
  have h1 : (x ++ (b ++ y)).Perm ((x ++ b) ++ y) := by simp [List.append_assoc]
  have h2 : ((x ++ b) ++ y).Perm ((b ++ x) ++ y) := List.perm_append_comm.append_right y
  have h3 : ((b ++ x) ++ y).Perm (b ++ (x ++ y)) := by simp [List.append_assoc]
  exact h1.trans (h2.trans h3)

private theorem perm_triple_interleave {α : Type} (a b c x y z : List α) :
    (((a ++ x) ++ (b ++ y)) ++ (c ++ z)).Perm (((a ++ b) ++ c) ++ ((x ++ y) ++ z)) :=
  ((perm_pair_interleave a b x y).append_right (c ++ z)).trans
    (perm_pair_interleave (a ++ b) c (x ++ y) z)

private theorem stratifiedSplit_foldl_perm (groups : List (List Nat × Nat × Nat))
    (tr0 te0 va0 : List Nat) :
    let r := groups.foldl
      (fun acc entry =>
        let cut := splitThreeWay entry.1 entry.2.1 entry.2.2
        (acc.1 ++ cut.1, acc.2.1 ++ cut.2.1, acc.2.2 ++ cut.2.2))
      (tr0, te0, va0)
    ((r.1 ++ r.2.1) ++ r.2.2).Perm (((tr0 ++ te0) ++ va0) ++ groups.flatMap Prod.fst) := by
  induction groups generalizing tr0 te0 va0 with
  | nil => simp
  | cons entry rest ih =>
    rcases entry with ⟨g, a, b⟩
    dsimp only [List.foldl_cons, List.flatMap_cons]
    have hih := ih (tr0 ++ (splitThreeWay g a b).1)
      (te0 ++ (splitThreeWay g a b).2.1) (va0 ++ (splitThreeWay g a b).2.2)
    have hcut : ((splitThreeWay g a b).1 ++ (splitThreeWay g a b).2.1) ++
        (splitThreeWay g a b).2.2 = g := by
      simpa [List.append_assoc] using splitThreeWay_append g a b
    have hrearr := perm_triple_interleave tr0 te0 va0
      (splitThreeWay g a b).1 (splitThreeWay g a b).2.1 (splitThreeWay g a b).2.2
    rw [hcut] at hrearr
    have hfin := hih.trans (hrearr.append_right (rest.flatMap Prod.fst))
    simpa [List.append_assoc] using hfin

/-- **Claim 89 (what `DatasetSplit::stratified` actually computes).**
    Models `alimentar::split::DatasetSplit::stratified` and `collect_groups` in
    `crates/aprender-data/src/split.rs` (invoked by `apr data split`).
    Every row in `nullLabelRows labels` is silently dropped, while every
    non-null row in `labeledRows labels` appears in exactly one split:
    `tr.length + te.length + va.length + (nullLabelRows labels).length = labels.length`.
    Hypothesis `hperm` models arbitrary `HashMap` bucket order and per-group
    Fisher-Yates shuffling (`shuffle_indices`). -/
theorem stratified_split_drops_null_labels (labels : List (Option Int))
    (groups : List (List Nat × Nat × Nat)) (tr te va : List Nat)
    (hperm : (groups.flatMap Prod.fst).Perm ((collectGroups labels).flatMap Prod.snd))
    (hsplit : stratifiedSplit groups = (tr, te, va)) :
    (tr ++ te ++ va).Perm (labeledRows labels) ∧
    ((tr ++ te ++ va) ++ nullLabelRows labels).Perm (List.range labels.length) ∧
    (tr ++ te ++ va).Nodup ∧
    tr.length + te.length + va.length + (nullLabelRows labels).length = labels.length ∧
    (∀ i ∈ nullLabelRows labels, i ∉ tr ∧ i ∉ te ∧ i ∉ va) ∧
    (∀ x ∈ tr, x ∉ te ∧ x ∉ va) ∧
    (∀ x ∈ te, x ∉ va) := by
  have hbase := stratifiedSplit_foldl_perm groups [] [] []
  dsimp only at hbase
  unfold stratifiedSplit at hsplit
  rw [hsplit] at hbase
  simp only [List.nil_append] at hbase
  have hkept : (tr ++ te ++ va).Perm (labeledRows labels) :=
    hbase.trans (hperm.trans (collectGroups_flatMap_perm labels))
  have hall : ((tr ++ te ++ va) ++ nullLabelRows labels).Perm (List.range labels.length) :=
    (hkept.append_right (nullLabelRows labels)).trans (labeled_append_null_perm labels)
  have hnd_all : ((tr ++ te ++ va) ++ nullLabelRows labels).Nodup :=
    hall.nodup_iff.mpr List.nodup_range
  have hnd : (tr ++ te ++ va).Nodup := (List.nodup_append.mp hnd_all).1
  have hlen : tr.length + te.length + va.length + (nullLabelRows labels).length =
      labels.length := by
    have hl := hall.length_eq
    simp only [List.length_append, List.length_range] at hl
    omega
  have hdrop : ∀ i ∈ nullLabelRows labels, i ∉ tr ∧ i ∉ te ∧ i ∉ va := by
    intro i hi
    have hdisj := (List.nodup_append.mp hnd_all).2.2
    have hnot : i ∉ tr ++ te ++ va := fun hmem => hdisj i hmem i hi rfl
    simp only [List.mem_append, not_or] at hnot
    exact ⟨hnot.1.1, hnot.1.2, hnot.2⟩
  have hnd_tr_te : (tr ++ te).Nodup := (List.nodup_append.mp hnd).1
  have hd_tr_te : ∀ x ∈ tr, x ∉ te := nodup_disjoint hnd_tr_te
  have hd_trte_va : ∀ x ∈ tr ++ te, x ∉ va := nodup_disjoint hnd
  have hd_tr : ∀ x ∈ tr, x ∉ te ∧ x ∉ va := fun x hx =>
    ⟨hd_tr_te x hx, hd_trte_va x (List.mem_append_left te hx)⟩
  have hd_te : ∀ x ∈ te, x ∉ va := fun x hx =>
    hd_trte_va x (List.mem_append_right tr hx)
  exact ⟨hkept, hall, hnd, hlen, hdrop, hd_tr, hd_te⟩

example :
    (([0] ++ [1] ++ []) : List Nat).Perm (labeledRows [some 0, some 0, none]) ∧
    ((([0] ++ [1] ++ []) ++ nullLabelRows [some 0, some 0, none]) : List Nat).Perm
      (List.range 3) ∧
    (([0] ++ [1] ++ []) : List Nat).Nodup ∧
    ([0] : List Nat).length + ([1] : List Nat).length + ([] : List Nat).length +
      (nullLabelRows [some 0, some 0, none]).length = 3 ∧
    (∀ i ∈ nullLabelRows [some 0, some 0, none],
      i ∉ ([0] : List Nat) ∧ i ∉ ([1] : List Nat) ∧ i ∉ ([] : List Nat)) ∧
    (∀ x ∈ ([0] : List Nat), x ∉ ([1] : List Nat) ∧ x ∉ ([] : List Nat)) ∧
    (∀ x ∈ ([1] : List Nat), x ∉ ([] : List Nat)) := by
  have hperm : (([([0, 1], 1, 1)] : List (List Nat × Nat × Nat)).flatMap Prod.fst).Perm
      ((collectGroups [some 0, some 0, none]).flatMap Prod.snd) := by
    exact List.Perm.refl [0, 1]
  exact stratified_split_drops_null_labels [some 0, some 0, none]
    [([0, 1], 1, 1)] [0] [1] [] hperm rfl

/-- Corollary of `stratified_split_drops_null_labels`: when no label is null,
    `nullLabelRows labels = []` and `DatasetSplit::stratified` conserves all
    `labels.length` rows. -/
theorem stratified_split_conserves_when_no_nulls (labels : List (Option Int))
    (groups : List (List Nat × Nat × Nat)) (tr te va : List Nat)
    (hnonnull : ∀ v ∈ labels, v.isSome = true)
    (hperm : (groups.flatMap Prod.fst).Perm ((collectGroups labels).flatMap Prod.snd))
    (hsplit : stratifiedSplit groups = (tr, te, va)) :
    (tr ++ te ++ va).Perm (List.range labels.length) ∧
    (tr ++ te ++ va).Nodup ∧
    tr.length + te.length + va.length = labels.length := by
  have hnull : nullLabelRows labels = [] := by
    unfold nullLabelRows
    suffices ∀ k (xs : List (Option Int)), (∀ v ∈ xs, v.isSome = true) →
        ((indexRows k xs).filterMap fun p => if p.2.isNone then some p.1 else none) = [] by
      exact this 0 labels hnonnull
    intro k xs hxs
    induction xs generalizing k with
    | nil => rfl
    | cons x xs ih =>
      have hx : x.isSome = true := hxs x (by simp)
      cases x with
      | none => simp at hx
      | some v =>
        simp only [indexRows, List.filterMap_cons, Option.isNone_some]
        simpa using ih (k + 1) (fun y hy => hxs y (by simp [hy]))
  have hmain := stratified_split_drops_null_labels labels groups tr te va hperm hsplit
  rw [hnull, List.append_nil, List.length_nil, Nat.add_zero] at hmain
  exact ⟨hmain.2.1, hmain.2.2.1, hmain.2.2.2.1⟩

/-- Concrete counterexample witnessing the Claim 89 defect in
    `crates/aprender-data/src/split.rs::collect_groups`: 3 rows with labels
    `[some 0, some 0, none]` drop row 2 and emit only 2 rows across splits. -/
theorem stratified_split_null_counterexample :
    nullLabelRows [some 0, some 0, none] = [2] ∧
    (stratifiedSplit [([0, 1], 1, 1)]).1.length +
      (stratifiedSplit [([0, 1], 1, 1)]).2.1.length +
      (stratifiedSplit [([0, 1], 1, 1)]).2.2.length = 2 ∧
    (stratifiedSplit [([0, 1], 1, 1)]).1.length +
      (stratifiedSplit [([0, 1], 1, 1)]).2.1.length +
      (stratifiedSplit [([0, 1], 1, 1)]).2.2.length <
      ([some 0, some 0, none] : List (Option Int)).length ∧
    2 ∉ (stratifiedSplit [([0, 1], 1, 1)]).1 ∧
    2 ∉ (stratifiedSplit [([0, 1], 1, 1)]).2.1 ∧
    2 ∉ (stratifiedSplit [([0, 1], 1, 1)]).2.2 := by
  decide

example :
    (([2, 1] ++ [0, 3] ++ []) : List Nat).Perm (List.range 4) ∧
    (([2, 1] ++ [0, 3] ++ []) : List Nat).Nodup ∧
    ([2, 1] : List Nat).length + ([0, 3] : List Nat).length + ([] : List Nat).length = 4 := by
  have hnonnull : ∀ v ∈ ([some 0, some 1, some 0, some 1] : List (Option Int)),
      v.isSome = true := by decide
  have hperm : (([([2, 0], 1, 1), ([1, 3], 1, 1)] : List (List Nat × Nat × Nat)).flatMap
      Prod.fst).Perm ((collectGroups [some 0, some 1, some 0, some 1]).flatMap Prod.snd) := by
    change ([2, 0, 1, 3] : List Nat).Perm [0, 2, 1, 3]
    exact List.Perm.swap 0 2 [1, 3]
  exact stratified_split_conserves_when_no_nulls [some 0, some 1, some 0, some 1]
    [([2, 0], 1, 1), ([1, 3], 1, 1)] [2, 1] [0, 3] [] hnonnull hperm rfl

/-! ## Part 2: CLI Error Exit Codes (Claim 86) -/

/-- Exact 19-variant copy of `CliError` in `crates/apr-cli/src/error.rs`. -/
inductive CliErr where
  | fileNotFound
  | notAFile
  | invalidFormat
  | invalidInput
  | invalidModelFile
  | missingCompanionFile
  | io
  | validationFailed
  | aprender
  | modelLoadFailed
  | inferenceFailed
  | featureDisabled
  | networkError
  | httpNotFound
  | notImplemented
  | parityFailed
  | backendUnavailable
  | constraintRefused
  | refused
  deriving DecidableEq

/-- Exact `u8` mapping of `CliError::exit_code_value` in
    `crates/apr-cli/src/error.rs`. -/
def cliExitCode : CliErr → UInt8
  | .fileNotFound         => 3
  | .notAFile             => 3
  | .missingCompanionFile => 3
  | .invalidFormat        => 4
  | .invalidInput         => 4
  | .invalidModelFile     => 4
  | .io                   => 7
  | .validationFailed     => 5
  | .aprender             => 1
  | .modelLoadFailed      => 6
  | .inferenceFailed      => 8
  | .featureDisabled      => 9
  | .networkError         => 10
  | .httpNotFound         => 11
  | .notImplemented       => 12
  | .parityFailed         => 13
  | .backendUnavailable   => 14
  | .constraintRefused    => 15
  | .refused              => 12

/-- Exit code of `Result<(), CliError>`: `0` on `Ok(())`, else `cliExitCode`. -/
def cliResultExitCode : Option CliErr → UInt8
  | none   => 0
  | some e => cliExitCode e

/-- The 14 distinct failure classes realized by `CliError::exit_code_value`. -/
inductive CliErrorClass where
  | aprender
  | fileMissing
  | invalidInput
  | validation
  | modelLoad
  | io
  | inference
  | featureDisabled
  | network
  | httpNotFound
  | unimplementedOrRefused
  | parity
  | backendUnavailable
  | constraintRefused
  deriving DecidableEq

/-- Maps each of the 19 `CliError` variants to its exit-code class. -/
def cliErrorClass : CliErr → CliErrorClass
  | .aprender             => .aprender
  | .fileNotFound         => .fileMissing
  | .notAFile             => .fileMissing
  | .missingCompanionFile => .fileMissing
  | .invalidFormat        => .invalidInput
  | .invalidInput         => .invalidInput
  | .invalidModelFile     => .invalidInput
  | .validationFailed     => .validation
  | .modelLoadFailed      => .modelLoad
  | .io                   => .io
  | .inferenceFailed      => .inference
  | .featureDisabled      => .featureDisabled
  | .networkError         => .network
  | .httpNotFound         => .httpNotFound
  | .notImplemented       => .unimplementedOrRefused
  | .refused              => .unimplementedOrRefused
  | .parityFailed         => .parity
  | .backendUnavailable   => .backendUnavailable
  | .constraintRefused    => .constraintRefused

/-- **Claim 86 (non-zero range invariant).**
    Every `CliError` variant maps to a non-zero `u8` exit code in `1..=15`,
    distinct from both `0` (success) and `2` (clap argument parse error). -/
theorem cli_exit_code_semantics (e : CliErr) :
    cliExitCode e ≠ 0 ∧ 1 ≤ cliExitCode e ∧ cliExitCode e ≤ 15 ∧ cliExitCode e ≠ 2 := by
  cases e <;> decide

/-- A command exits `0` if and only if it returned `Ok(())` (`none`). -/
theorem cli_exit_code_zero_iff_ok (r : Option CliErr) :
    cliResultExitCode r = 0 ↔ r = none := by
  cases r with
  | none => simp [cliResultExitCode]
  | some e =>
    have hne := (cli_exit_code_semantics e).1
    simp [cliResultExitCode, hne]

/-- Exact characterization of exit-code equality across all 19 variants:
    two variants share an exit code if and only if they belong to the same
    one of the 14 failure classes. -/
theorem cli_exit_code_eq_iff_same_class (e₁ e₂ : CliErr) :
    cliExitCode e₁ = cliExitCode e₂ ↔ cliErrorClass e₁ = cliErrorClass e₂ := by
  cases e₁ <;> cases e₂ <;> decide

/-- Witness that `CliError::exit_code_value` is not 1-to-1 per variant:
    `NotImplemented` ("this build cannot do that") and `Refused` (a `bio`
    policy refusal) both return exit code `12`. -/
theorem cli_exit_code_collision_refused_not_implemented :
    CliErr.notImplemented ≠ CliErr.refused ∧
    cliExitCode .notImplemented = 12 ∧
    cliExitCode .refused = 12 := by
  decide

/-! ## Part 3: Model Merging Conservation (Claims 116 & 165) -/

/-- Combinatorial core of `verify_tensor_compatibility`
    (`crates/aprender-core/src/format/converter/merge.rs`):
    if two duplicate-free key lists have equal length and every key of `ks₁`
    appears in `ks₂`, they are permutations of each other (identical key sets,
    no extra tensor in `ks₂`). -/
theorem compat_keys_perm {α : Type} (ks₁ ks₂ : List α)
    (h₁ : ks₁.Nodup) (h₂ : ks₂.Nodup)
    (hlen : ks₂.length = ks₁.length)
    (hsub : ∀ k ∈ ks₁, k ∈ ks₂) :
    ks₁.Perm ks₂ := by
  induction ks₁ generalizing ks₂ with
  | nil =>
    cases ks₂ with
    | nil => exact List.Perm.refl []
    | cons _ _ => simp at hlen
  | cons a l ih =>
    have ha_not_l : a ∉ l := (List.nodup_cons.mp h₁).1
    have hl_nd : l.Nodup := (List.nodup_cons.mp h₁).2
    obtain ⟨s, t, rfl⟩ := List.mem_iff_append.mp (hsub a (by simp))
    have hmid : (s ++ a :: t).Perm (a :: (s ++ t)) := List.perm_middle
    have hst_nd : (s ++ t).Nodup := (List.nodup_cons.mp (hmid.nodup_iff.mp h₂)).2
    have hst_len : (s ++ t).length = l.length := by
      simp only [List.length_append, List.length_cons] at hlen ⊢
      omega
    have hst_sub : ∀ k ∈ l, k ∈ s ++ t := by
      intro k hk
      have hne : k ≠ a := fun heq => ha_not_l (heq ▸ hk)
      have hmem := hsub k (by simp [hk])
      simp only [List.mem_append, List.mem_cons] at hmem ⊢
      rcases hmem with hs | rfl | ht
      · exact Or.inl hs
      · exact absurd rfl hne
      · exact Or.inr ht
    have hrec : l.Perm (s ++ t) := ih (s ++ t) hl_nd hst_nd hst_len hst_sub
    exact (hrec.cons a).trans hmid.symm

example : (["a", "b", "c"] : List String).Perm ["c", "a", "b"] :=
  compat_keys_perm ["a", "b", "c"] ["c", "a", "b"]
    (by decide) (by decide) rfl (by decide)

/-- Single-pass reference-key merge modeling `merge_tensors`, `slerp_tensors`,
    `nuslerp_tensors`, `ties_merge`, `dare_merge`, `task_arithmetic_merge`,
    `della_merge`, `breadcrumbs_merge`, and `sce_merge` in
    `crates/aprender-core/src/format/converter/{merge,ties_merge,advanced_merge}.rs`. -/
def mergeByReference {α β : Type} (ref : List (String × α))
    (combine : String → α → β) : List (String × β) :=
  ref.map fun p => (p.1, combine p.1 p.2)

/-- Iterated reference-key merge modeling `multi_slerp_tensors`
    (`crates/aprender-core/src/format/converter/advanced_merge.rs`) folding
    `nuslerp_tensors` over models `1..n` (and 1-step strategies when `steps`
    has length 1). -/
def iteratedMerge {α : Type} (init : List (String × α))
    (steps : List (String → α → α)) : List (String × α) :=
  steps.foldl mergeByReference init

private theorem iteratedMerge_keys {α : Type} (init : List (String × α))
    (steps : List (String → α → α)) :
    (iteratedMerge init steps).map Prod.fst = init.map Prod.fst := by
  unfold iteratedMerge
  induction steps generalizing init with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.foldl_cons]
    rw [ih (mergeByReference init f)]
    simp [mergeByReference, List.map_map, Function.comp_def]

/-- **Claim 116 (`aprender-core` model merge conservation).**
    Covers all 11 non-passthrough strategies in
    `crates/aprender-core/src/format/converter/{merge,ties_merge,advanced_merge}.rs`
    (`Average`, `Weighted`, `Slerp`, `NuSlerp`, `MultiSlerp`, `Ties`, `Dare`,
    `TaskArithmetic`, `Della`, `Breadcrumbs`, `Sce`). `Passthrough`
    (frankenmerge) is excluded because it intentionally changes layer count.
    Given a duplicate-free reference tensor map `ref` (as `BTreeMap` enforces),
    the merged output has exact length `ref.length`, the exact tensor names of
    `ref`, no duplicates, and exact name-membership equivalence. -/
theorem core_merge_conserves {α : Type}
    (ref : List (String × α)) (hnd : (ref.map Prod.fst).Nodup)
    (steps : List (String → α → α)) :
    (iteratedMerge ref steps).length = ref.length ∧
    (iteratedMerge ref steps).map Prod.fst = ref.map Prod.fst ∧
    ((iteratedMerge ref steps).map Prod.fst).Nodup ∧
    (∀ k, (∃ v, (k, v) ∈ iteratedMerge ref steps) ↔ (∃ v, (k, v) ∈ ref)) := by
  have hkeys := iteratedMerge_keys ref steps
  have hlen : (iteratedMerge ref steps).length = ref.length := by
    have h := congrArg List.length hkeys
    simpa [List.length_map] using h
  have hnd_out : ((iteratedMerge ref steps).map Prod.fst).Nodup := hkeys ▸ hnd
  have hmem : ∀ k, (∃ v, (k, v) ∈ iteratedMerge ref steps) ↔ (∃ v, (k, v) ∈ ref) := by
    intro k
    have hiff : k ∈ (iteratedMerge ref steps).map Prod.fst ↔ k ∈ ref.map Prod.fst := by
      rw [hkeys]
    simpa [List.mem_map] using hiff
  exact ⟨hlen, hkeys, hnd_out, hmem⟩

example :
    (iteratedMerge ([("w0", 10), ("w1", 20)] : List (String × Nat))
      [fun _ x => x + 1, fun _ x => x * 2]).length = 2 ∧
    (iteratedMerge ([("w0", 10), ("w1", 20)] : List (String × Nat))
      [fun _ x => x + 1, fun _ x => x * 2]).map Prod.fst = ["w0", "w1"] ∧
    ((iteratedMerge ([("w0", 10), ("w1", 20)] : List (String × Nat))
      [fun _ x => x + 1, fun _ x => x * 2]).map Prod.fst).Nodup ∧
    (∀ k, (∃ v, (k, v) ∈ iteratedMerge ([("w0", 10), ("w1", 20)] : List (String × Nat))
      [fun _ x => x + 1, fun _ x => x * 2]) ↔
      (∃ v, (k, v) ∈ ([("w0", 10), ("w1", 20)] : List (String × Nat)))) :=
  core_merge_conserves [("w0", 10), ("w1", 20)] (by decide)
    [fun _ x => x + 1, fun _ x => x * 2]

/-- Shape preservation for all 11 non-passthrough `aprender-core` merge
    strategies: every step keeps each tensor's `(name, shape)` pair unchanged. -/
theorem core_merge_preserves_shapes {D S : Type}
    (ref : List (String × D × S))
    (steps : List (String → D → D)) :
    (iteratedMerge ref (steps.map fun f k ds => (f k ds.1, ds.2))).map
      (fun p => (p.1, p.2.2)) = ref.map (fun p => (p.1, p.2.2)) := by
  unfold iteratedMerge
  induction steps generalizing ref with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.map_cons, List.foldl_cons]
    rw [ih (mergeByReference ref (fun k ds => (f k ds.1, ds.2)))]
    simp [mergeByReference, List.map_map, Function.comp_def]

/-- Fallible per-key merge modeling `weighted_average_merge` in
    `crates/aprender-train/src/merge/ensemble/weighted.rs` (and `slerp_merge` /
    `iterative_slerp_merge` / `hierarchical_merge` over `WeightedAverage` or
    `IterativeSlerp`). -/
def fallibleMerge {α β : Type} (ref : List (String × α))
    (combine : String → α → Option β) : Option (List (String × β)) :=
  ref.mapM fun p => (combine p.1 p.2).map fun v => (p.1, v)

private theorem fallibleMerge_keys {α β : Type}
    (ref : List (String × α)) (combine : String → α → Option β)
    (out : List (String × β)) (hok : fallibleMerge ref combine = some out) :
    out.map Prod.fst = ref.map Prod.fst := by
  unfold fallibleMerge at hok
  induction ref generalizing out with
  | nil =>
    simp only [List.mapM_nil, Option.pure_def, Option.some.injEq] at hok
    subst hok
    rfl
  | cons p rest ih =>
    rcases p with ⟨k, v⟩
    simp only [List.mapM_cons] at hok
    cases hcomb : combine k v with
    | none => simp [hcomb] at hok
    | some w =>
      cases hrest : rest.mapM (fun q => (combine q.1 q.2).map fun u => (q.1, u)) with
      | none => simp [hcomb, hrest] at hok
      | some tl =>
        simp only [hcomb, hrest] at hok
        have heq : (k, w) :: tl = out := Option.some.inj hok
        subst heq
        simp only [List.map_cons]
        exact congrArg (k :: ·) (ih tl hrest)

/-- **Claim 165 (`aprender-train` `weighted_average_merge` conservation).**
    Models `entrenar::merge::ensemble::weighted::weighted_average_merge`
    (`crates/aprender-train/src/merge/ensemble/weighted.rs`): whenever the merge
    returns `Ok(out)`, `out` has the exact tensor count, exact tensor names, no
    duplicates, and exact membership of the reference model `models[0]`.
    Scoped to `WeightedAverage` (and `IterativeSlerp`/`Hierarchical` over it):
    note `validate_models` does not reject extra keys in `models[1..]`, and
    `ties_merge`/`dare_merge` follow `base`'s keys via `merge_with_base`. -/
theorem train_weighted_merge_conserves {α β : Type}
    (ref : List (String × α)) (hnd : (ref.map Prod.fst).Nodup)
    (combine : String → α → Option β) (out : List (String × β))
    (hok : fallibleMerge ref combine = some out) :
    out.length = ref.length ∧
    out.map Prod.fst = ref.map Prod.fst ∧
    (out.map Prod.fst).Nodup ∧
    (∀ k, (∃ v, (k, v) ∈ out) ↔ (∃ v, (k, v) ∈ ref)) := by
  have hkeys := fallibleMerge_keys ref combine out hok
  have hlen : out.length = ref.length := by
    have h := congrArg List.length hkeys
    simpa [List.length_map] using h
  have hnd_out : (out.map Prod.fst).Nodup := hkeys ▸ hnd
  have hmem : ∀ k, (∃ v, (k, v) ∈ out) ↔ (∃ v, (k, v) ∈ ref) := by
    intro k
    have hiff : k ∈ out.map Prod.fst ↔ k ∈ ref.map Prod.fst := by rw [hkeys]
    simpa [List.mem_map] using hiff
  exact ⟨hlen, hkeys, hnd_out, hmem⟩

example :
    ([("layer.w", 3), ("layer.b", 5)] : List (String × Nat)).length = 2 ∧
    ([("layer.w", 3), ("layer.b", 5)] : List (String × Nat)).map Prod.fst =
      ["layer.w", "layer.b"] ∧
    (([("layer.w", 3), ("layer.b", 5)] : List (String × Nat)).map Prod.fst).Nodup ∧
    (∀ k, (∃ v, (k, v) ∈ ([("layer.w", 3), ("layer.b", 5)] : List (String × Nat))) ↔
      (∃ v, (k, v) ∈ ([("layer.w", 2), ("layer.b", 4)] : List (String × Nat)))) :=
  train_weighted_merge_conserves [("layer.w", 2), ("layer.b", 4)] (by decide)
    (fun _ x => some (x + 1)) [("layer.w", 3), ("layer.b", 5)] rfl

/-- Models `merge_with_base` (`crates/aprender-train/src/merge/mod.rs`), used as
    the final step of `ties_merge` and `dare_merge`: iterates over `base`'s
    keys, not `models[0]`'s keys. -/
def mergeWithBase {α : Type} (base delta : List (String × α))
    (add : α → α → α) : List (String × α) :=
  base.map fun p =>
    match delta.lookup p.1 with
    | some d => (p.1, add p.2 d)
    | none => p

/-- `merge_with_base` preserves `base`'s keys and length (which differs from
    `models[0]` whenever `base` contains extra tensors absent from `models[0]`). -/
theorem train_merge_with_base_keys {α : Type}
    (base delta : List (String × α)) (add : α → α → α) :
    (mergeWithBase base delta add).length = base.length ∧
    (mergeWithBase base delta add).map Prod.fst = base.map Prod.fst := by
  refine ⟨by simp [mergeWithBase], ?_⟩
  unfold mergeWithBase
  induction base with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨k, v⟩
    simp only [List.map_cons]
    cases delta.lookup k <;> simp [ih]

/-- Counterexample for Claim 165 on `ties_merge`/`dare_merge`: when `base` has
    `["w", "b"]` and `models[0]` has only `["w"]`, `merge_with_base` emits 2
    tensors (`≠ 1 = models[0].length`). -/
theorem train_ties_extra_base_key_counterexample :
    (mergeWithBase ([("w", 0), ("b", 2)] : List (String × Int)) [("w", 1)] (· + ·)).length = 2 ∧
    (mergeWithBase ([("w", 0), ("b", 2)] : List (String × Int)) [("w", 1)] (· + ·)).length ≠
      ([("w", 1)] : List (String × Int)).length := by
  decide

/-! ## Part 4: 4-Bit NF4 Codebook (Claim 339) -/

/-- Exact IEEE-754 `f32` dyadic values compiled for `NF4_LUT` in
    `crates/aprender-compute/src/brick/quant_ops/nf4.rs`, interpreted in `ℝ`. -/
noncomputable def nf4Lut (i : Fin 16) : ℝ :=
  match i.val with
  | 0  => -1
  | 1  => -11680177 / 16777216
  | 2  => -8809264 / 16777216
  | 3  => -13251232 / 33554432
  | 4  => -9544269 / 33554432
  | 5  => -12399935 / 67108864
  | 6  => -12220529 / 134217728
  | 7  => 0
  | 8  => 10681087 / 134217728
  | 9  => 10799843 / 67108864
  | 10 => 16516317 / 67108864
  | 11 => 11338554 / 33554432
  | 12 => 14787768 / 33554432
  | 13 => 9439147 / 16777216
  | 14 => 12129203 / 16777216
  | _  => 1

/-- Exact IEEE-754 `f32` dyadic values compiled for the 15 thresholds in
    `quantize_nf4` (`crates/aprender-compute/src/brick/quant_ops/nf4.rs`). -/
noncomputable def nf4Thresh (k : Fin 15) : ℝ :=
  match k.val with
  | 0  => -14228696 / 16777216
  | 1  => -10244721 / 16777216
  | 2  => -15434880 / 33554432
  | 3  => -11397750 / 33554432
  | 4  => -15744237 / 67108864
  | 5  => -9255100 / 67108864
  | 6  => -12220529 / 268435456
  | 7  => 10681087 / 268435456
  | 8  => 16140386 / 134217728
  | 9  => 13658080 / 67108864
  | 10 => 9798356 / 33554432
  | 11 => 13063161 / 33554432
  | 12 => 8416515 / 16777216
  | 13 => 10784175 / 16777216
  | _  => 14453209 / 16777216

/-- Exact midpoint between consecutive codebook entries `nf4Lut k` and
    `nf4Lut (k + 1)`. -/
noncomputable def nf4Mid (k : Fin 15) : ℝ :=
  (nf4Lut k.castSucc + nf4Lut k.succ) / 2

section
open Classical

/-- The 4-level binary search tree of `quantize_nf4` parameterized by its 15
    strict `>` thresholds (`crates/aprender-compute/src/brick/quant_ops/nf4.rs`). -/
noncomputable def quantizeTree (t : Fin 15 → ℝ) (x : ℝ) : Fin 16 :=
  if x > t ⟨7, by decide⟩ then
    if x > t ⟨11, by decide⟩ then
      if x > t ⟨13, by decide⟩ then
        if x > t ⟨14, by decide⟩ then ⟨15, by decide⟩ else ⟨14, by decide⟩
      else if x > t ⟨12, by decide⟩ then ⟨13, by decide⟩ else ⟨12, by decide⟩
    else if x > t ⟨9, by decide⟩ then
      if x > t ⟨10, by decide⟩ then ⟨11, by decide⟩ else ⟨10, by decide⟩
    else if x > t ⟨8, by decide⟩ then ⟨9, by decide⟩ else ⟨8, by decide⟩
  else if x > t ⟨3, by decide⟩ then
    if x > t ⟨5, by decide⟩ then
      if x > t ⟨6, by decide⟩ then ⟨7, by decide⟩ else ⟨6, by decide⟩
    else if x > t ⟨4, by decide⟩ then ⟨5, by decide⟩ else ⟨4, by decide⟩
  else if x > t ⟨1, by decide⟩ then
    if x > t ⟨2, by decide⟩ then ⟨3, by decide⟩ else ⟨2, by decide⟩
  else if x > t ⟨0, by decide⟩ then ⟨1, by decide⟩ else ⟨0, by decide⟩

end

/-- Real-valued model of `quantize_nf4` using the exact compiled `f32` dyadic
    thresholds from `nf4.rs` (agrees bit-for-bit with Rust on all finite `f32`). -/
noncomputable def quantizeNf4 (x : ℝ) : Fin 16 :=
  quantizeTree nf4Thresh x

/-- Exact-midpoint NF4 quantizer (repaired rule): same binary tree with exact
    midpoints `(nf4Lut k + nf4Lut (k + 1)) / 2`. -/
noncomputable def quantizeNf4Exact (x : ℝ) : Fin 16 :=
  quantizeTree nf4Mid x

private theorem fin_lt_of_step {n : Nat} {f : Fin (n + 1) → ℝ}
    (h : ∀ k : Fin n, f k.castSucc < f k.succ)
    {a b : Fin (n + 1)} (hab : a < b) : f a < f b := by
  have hval : a.val < b.val := hab
  have hb_lt := b.isLt
  suffices ∀ d : Nat, ∀ hb : a.val + d + 1 < n + 1,
      f a < f ⟨a.val + d + 1, hb⟩ by
    have hd : a.val + (b.val - a.val - 1) + 1 = b.val := by omega
    have hres := this (b.val - a.val - 1) (by omega)
    have heq : (⟨a.val + (b.val - a.val - 1) + 1, by omega⟩ : Fin (n + 1)) = b :=
      Fin.ext hd
    exact heq ▸ hres
  intro d
  induction d with
  | zero =>
    intro hb
    have h0 := h ⟨a.val, by omega⟩
    have hcast : (⟨a.val, by omega⟩ : Fin n).castSucc = a := Fin.ext rfl
    have hsucc : (⟨a.val, by omega⟩ : Fin n).succ = ⟨a.val + 0 + 1, hb⟩ := Fin.ext rfl
    rw [hcast, hsucc] at h0
    exact h0
  | succ d ih =>
    intro hb
    have hstep := h ⟨a.val + d + 1, by omega⟩
    have hcast : (⟨a.val + d + 1, by omega⟩ : Fin n).castSucc =
        ⟨a.val + d + 1, by omega⟩ := Fin.ext rfl
    have hsucc : (⟨a.val + d + 1, by omega⟩ : Fin n).succ =
        ⟨a.val + (d + 1) + 1, hb⟩ := Fin.ext (by simp only [Fin.val_succ]; omega)
    rw [hcast, hsucc] at hstep
    exact lt_trans (ih (by omega)) hstep

private theorem fin_le_of_lt {n : Nat} {f : Fin n → ℝ}
    (hmono : ∀ {a b : Fin n}, a < b → f a < f b)
    {a b : Fin n} (hab : a ≤ b) : f a ≤ f b := by
  rcases eq_or_lt_of_le (Fin.le_def.mp hab) with heq | hlt
  · exact le_of_eq (congrArg f (Fin.ext heq))
  · exact le_of_lt (hmono (Fin.lt_def.mpr hlt))

private theorem quantizeTree_lower (t : Fin 15 → ℝ) (x : ℝ) (i : Fin 16)
    (hq : quantizeTree t x = i) (h : 0 < i.val) :
    t ⟨i.val - 1, by omega⟩ < x := by
  unfold quantizeTree at hq
  split_ifs at hq <;> subst hq <;> dsimp only at h ⊢ <;> omega

private theorem quantizeTree_upper (t : Fin 15 → ℝ) (x : ℝ) (i : Fin 16)
    (hq : quantizeTree t x = i) (h : i.val < 15) :
    x ≤ t ⟨i.val, h⟩ := by
  unfold quantizeTree at hq
  split_ifs at hq <;> subst hq <;> dsimp only at h ⊢ <;> (try omega) <;> linarith

private theorem quantizeTree_eq_of_bounds (t : Fin 15 → ℝ)
    (ht : ∀ {a b : Fin 15}, a < b → t a < t b)
    (x : ℝ) (i : Fin 16)
    (hlo : ∀ h : 0 < i.val, t ⟨i.val - 1, by omega⟩ < x)
    (hhi : ∀ h : i.val < 15, x ≤ t ⟨i.val, h⟩) :
    quantizeTree t x = i := by
  by_contra hne
  set q := quantizeTree t x with hq
  have hqi := q.isLt
  have hii := i.isLt
  have hqne : q.val ≠ i.val := fun hv => hne (Fin.ext hv)
  rcases lt_or_gt_of_ne hqne with hlt | hgt
  · have h1 := quantizeTree_upper t x q hq.symm (by omega)
    have h2 := hlo (by omega)
    have h3 : t ⟨q.val, by omega⟩ ≤ t ⟨i.val - 1, by omega⟩ :=
      fin_le_of_lt ht (Fin.le_def.mpr (by dsimp only; omega))
    linarith
  · have h1 := quantizeTree_lower t x q hq.symm (by omega)
    have h2 := hhi (by omega)
    have h3 : t ⟨i.val, by omega⟩ ≤ t ⟨q.val - 1, by omega⟩ :=
      fin_le_of_lt ht (Fin.le_def.mpr (by dsimp only; omega))
    linarith

private theorem quantizeTree_near_optimal (lut : Fin 16 → ℝ) (t : Fin 15 → ℝ) (δ : ℝ)
    (hlut : ∀ {a b : Fin 16}, a < b → lut a < lut b) (hδ : 0 ≤ δ)
    (hclose : ∀ k : Fin 15, |t k - (lut k.castSucc + lut k.succ) / 2| ≤ δ)
    (x : ℝ) (j : Fin 16) :
    |x - lut (quantizeTree t x)| ≤ |x - lut j| + 2 * δ := by
  set i := quantizeTree t x with hi
  have hii := i.isLt
  have hji := j.isLt
  have hpos : 0 ≤ |x - lut j| := abs_nonneg _
  rcases lt_trichotomy i.val j.val with hij | heq | hji'
  · have hi15 : i.val < 15 := by omega
    have hx : x ≤ t ⟨i.val, hi15⟩ := quantizeTree_upper t x i hi.symm hi15
    have htk := (abs_le.mp (hclose ⟨i.val, hi15⟩)).2
    have hsucc_le : lut ⟨i.val + 1, by omega⟩ ≤ lut j :=
      fin_le_of_lt hlut (Fin.le_def.mpr (by dsimp only; omega))
    have hi_lt_j : lut i < lut j := hlut (Fin.lt_def.mpr hij)
    have hmid : x ≤ (lut i + lut j) / 2 + δ := by
      have hcast : (⟨i.val, hi15⟩ : Fin 15).castSucc = i := Fin.ext rfl
      have hsucc : (⟨i.val, hi15⟩ : Fin 15).succ = ⟨i.val + 1, by omega⟩ := Fin.ext rfl
      rw [hcast, hsucc] at htk
      linarith
    rw [abs_le]
    rcases le_or_gt x (lut i) with hle | hgt'
    · have habs : |x - lut j| = lut j - x := by
        rw [abs_of_neg (by linarith)]; linarith
      rw [habs]; constructor <;> linarith
    · have h2 : lut j - x ≤ |x - lut j| := by
        have := neg_le_abs (x - lut j); linarith
      constructor <;> linarith
  · rw [Fin.ext heq]; linarith
  · have hi0 : 0 < i.val := by omega
    have hx : t ⟨i.val - 1, by omega⟩ < x := quantizeTree_lower t x i hi.symm hi0
    have htk := (abs_le.mp (hclose ⟨i.val - 1, by omega⟩)).1
    have hj_le_pred : lut j ≤ lut ⟨i.val - 1, by omega⟩ :=
      fin_le_of_lt hlut (Fin.le_def.mpr (by dsimp only; omega))
    have hj_lt_i : lut j < lut i := hlut (Fin.lt_def.mpr hji')
    have hmid : (lut j + lut i) / 2 - δ ≤ x := by
      have hcast : (⟨i.val - 1, by omega⟩ : Fin 15).castSucc = ⟨i.val - 1, by omega⟩ :=
        Fin.ext rfl
      have hsucc : (⟨i.val - 1, by omega⟩ : Fin 15).succ = i :=
        Fin.ext (by simp only [Fin.val_succ]; omega)
      rw [hcast, hsucc] at htk
      linarith
    rw [abs_le]
    rcases le_or_gt (lut i) x with hle | hlt'
    · have habs : |x - lut j| = x - lut j := abs_of_pos (by linarith)
      rw [habs]; constructor <;> linarith
    · have h2 : x - lut j ≤ |x - lut j| := le_abs_self (x - lut j)
      constructor <;> linarith

/-- `NF4_LUT` is strictly increasing (hence injective across all 16 codes). -/
theorem nf4_lut_strictMono (i j : Fin 16) (h : i < j) : nf4Lut i < nf4Lut j :=
  fin_lt_of_step (fun ⟨k, hk⟩ => by
    match k, hk with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
    | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ =>
      simp only [nf4Lut, Fin.val_castSucc, Fin.val_succ, Nat.reduceAdd]; norm_num
    | _ + 15, hk => omega) h

example : nf4Lut ⟨0, by decide⟩ < nf4Lut ⟨7, by decide⟩ :=
  nf4_lut_strictMono ⟨0, by decide⟩ ⟨7, by decide⟩ (by decide)

private theorem nf4Thresh_strictMono (i j : Fin 15) (h : i < j) :
    nf4Thresh i < nf4Thresh j :=
  fin_lt_of_step (fun ⟨k, hk⟩ => by
    match k, hk with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
    | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ =>
      simp only [nf4Thresh, Fin.val_castSucc, Fin.val_succ, Nat.reduceAdd]; norm_num
    | _ + 14, hk => omega) h

private theorem nf4Mid_strictMono (i j : Fin 15) (h : i < j) :
    nf4Mid i < nf4Mid j :=
  fin_lt_of_step (fun k => by
    unfold nf4Mid
    have h1 := nf4_lut_strictMono k.castSucc.castSucc k.succ.castSucc
      (Fin.lt_def.mpr (by simp only [Fin.val_castSucc, Fin.val_succ]; omega))
    have h2 := nf4_lut_strictMono k.castSucc.succ k.succ.succ
      (Fin.lt_def.mpr (by simp only [Fin.val_castSucc, Fin.val_succ]; omega))
    linarith) h

private theorem nf4Thresh_close_to_mid (k : Fin 15) :
    |nf4Thresh k - nf4Mid k| ≤ (1 : ℝ) / 33554432 := by
  rcases k with ⟨k, hk⟩
  match k, hk with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ =>
    simp only [nf4Mid, nf4Thresh, nf4Lut, Fin.val_castSucc, Fin.val_succ, Nat.reduceAdd]
    norm_num
  | _ + 15, hk => omega

/-- **Claim 339 (codebook roundtrip).**
    Quantizing every one of the 16 `NF4_LUT` table values via `quantize_nf4`
    returns its own 4-bit code `i`. -/
theorem nf4_roundtrip (i : Fin 16) : quantizeNf4 (nf4Lut i) = i := by
  rcases i with ⟨i, hi⟩
  apply quantizeTree_eq_of_bounds nf4Thresh (fun {a b} h => nf4Thresh_strictMono a b h)
  · intro h
    match i, hi, h with
    | 0, _, h => dsimp only at h; omega
    | 1, _, _ | 2, _, _ | 3, _, _ | 4, _, _ | 5, _, _ | 6, _, _ | 7, _, _ | 8, _, _
    | 9, _, _ | 10, _, _ | 11, _, _ | 12, _, _ | 13, _, _ | 14, _, _ | 15, _, _ =>
      simp only [nf4Lut, nf4Thresh, Nat.reduceSub]; norm_num
    | _ + 16, hi, _ => omega
  · intro h
    match i, hi, h with
    | 0, _, _ | 1, _, _ | 2, _, _ | 3, _, _ | 4, _, _ | 5, _, _ | 6, _, _ | 7, _, _
    | 8, _, _ | 9, _, _ | 10, _, _ | 11, _, _ | 12, _, _ | 13, _, _ | 14, _, _ =>
      simp only [nf4Lut, nf4Thresh]; norm_num
    | 15, _, h => dsimp only at h; omega
    | _ + 16, hi, _ => omega

/-- **Claim 339 (combined `QDR-INV-004` invariant).**
    All 16 `NF4_LUT` entries roundtrip through `quantize_nf4` and are strictly
    increasing. -/
theorem nf4_roundtrip_and_mono :
    (∀ i : Fin 16, quantizeNf4 (nf4Lut i) = i) ∧
    (∀ i j : Fin 16, i < j → nf4Lut i < nf4Lut j) :=
  ⟨nf4_roundtrip, nf4_lut_strictMono⟩

/-- **Claim 339 (tie-breaking on live thresholds).**
    Because `quantize_nf4` uses strict `>`, any input equal to threshold
    `nf4Thresh k` maps to the lower index `k` (ties break left, toward `-∞`). -/
theorem nf4_tie_left (k : Fin 15) : quantizeNf4 (nf4Thresh k) = k.castSucc := by
  apply quantizeTree_eq_of_bounds nf4Thresh (fun {a b} h => nf4Thresh_strictMono a b h)
  · intro h
    exact nf4Thresh_strictMono _ _
      (Fin.lt_def.mpr (by dsimp only; simp only [Fin.val_castSucc] at h ⊢; omega))
  · intro h
    exact le_of_eq (congrArg nf4Thresh (Fin.ext (by simp)))

/-- **Claim 339 (sharp near-optimality of live `quantize_nf4`).**
    For every real `x` and every code `j : Fin 16`, the table entry chosen by
    the compiled `f32` tree `quantize_nf4` is within `2^-24 = 1 / 16777216`
    (`≈ 5.96e-8`) of the true nearest codebook value. This bound is sharp:
    `x = -0.848_096_4_f32` attains exact excess `2^-24`. -/
theorem nf4_near_optimal (x : ℝ) (j : Fin 16) :
    |x - nf4Lut (quantizeNf4 x)| ≤ |x - nf4Lut j| + (1 : ℝ) / 16777216 := by
  have h := quantizeTree_near_optimal nf4Lut nf4Thresh ((1 : ℝ) / 33554432)
    (fun {a b} h => nf4_lut_strictMono a b h) (by norm_num) nf4Thresh_close_to_mid x j
  have h2 : 2 * ((1 : ℝ) / 33554432) = (1 : ℝ) / 16777216 := by norm_num
  rw [h2] at h
  exact h

/-- Outside thresholds 0 and 3, every compiled `f32` threshold satisfies
    `nf4Thresh k ≤ nf4Mid k` (never rounds above the midpoint), so no `f32`
    nearest-neighbor miss occurs at any of the other 13 boundaries. -/
theorem nf4_thresh_le_mid_except_0_3 (k : Fin 15) (h0 : k.val ≠ 0) (h3 : k.val ≠ 3) :
    nf4Thresh k ≤ nf4Mid k := by
  rcases k with ⟨k, hk⟩
  match k, hk, h0, h3 with
  | 0, _, h0, _ => exact absurd rfl h0
  | 3, _, _, h3 => exact absurd rfl h3
  | 1, _, _, _ | 2, _, _, _ | 4, _, _, _ | 5, _, _, _ | 6, _, _, _ | 7, _, _, _
  | 8, _, _, _ | 9, _, _, _ | 10, _, _, _ | 11, _, _, _ | 12, _, _, _
  | 13, _, _, _ | 14, _, _, _ =>
    simp only [nf4Mid, nf4Thresh, nf4Lut, Fin.val_castSucc, Fin.val_succ, Nat.reduceAdd]
    norm_num
  | _ + 15, hk, _, _ => omega

example : nf4Thresh ⟨5, by decide⟩ ≤ nf4Mid ⟨5, by decide⟩ :=
  nf4_thresh_le_mid_except_0_3 ⟨5, by decide⟩ (by decide) (by decide)

/-- **Claim 339 (repaired exact-midpoint rule: true nearest-neighbor).**
    Replacing the 15 `f32` thresholds by the exact midpoints `nf4Mid` yields
    a nearest-neighbor quantizer over all `x ∈ ℝ`. -/
theorem nf4_exact_nearest (x : ℝ) (j : Fin 16) :
    |x - nf4Lut (quantizeNf4Exact x)| ≤ |x - nf4Lut j| := by
  have h := quantizeTree_near_optimal nf4Lut nf4Mid 0
    (fun {a b} h => nf4_lut_strictMono a b h) (le_refl 0)
    (fun k => by simp [nf4Mid]) x j
  simpa [quantizeNf4Exact] using h

/-- **Claim 339 (exact midpoint tie-breaking).**
    Under the exact-midpoint rule, the midpoint `(nf4Lut k + nf4Lut (k+1)) / 2`
    breaks ties to the lower index `k` (left / toward `-∞`) because the tree
    tests strict `x > midpoint`. -/
theorem nf4_exact_tie_left (k : Fin 15) :
    quantizeNf4Exact (nf4Mid k) = k.castSucc := by
  apply quantizeTree_eq_of_bounds nf4Mid (fun {a b} h => nf4Mid_strictMono a b h)
  · intro h
    exact nf4Mid_strictMono _ _
      (Fin.lt_def.mpr (by dsimp only; simp only [Fin.val_castSucc] at h ⊢; omega))
  · intro h
    exact le_of_eq (congrArg nf4Mid (Fin.ext (by simp)))

/-- **Claim 339 counterexample 1 (threshold 0, exact sharpness of `2^-24`).**
    At `x = -0.848_096_4_f32 = -14228696 / 2^24` (`nf4Thresh 0`), `quantizeNf4`
    returns code `0` (`-1.0`), even though `nf4Lut 1` is strictly closer by
    exactly `2^-24 = 1 / 16777216` (`≈ 5.96e-8`). -/
theorem nf4_thresh0_not_nearest :
    quantizeNf4 (nf4Thresh ⟨0, by decide⟩) = ⟨0, by decide⟩ ∧
    |nf4Thresh ⟨0, by decide⟩ - nf4Lut ⟨1, by decide⟩| <
    |nf4Thresh ⟨0, by decide⟩ - nf4Lut ⟨0, by decide⟩| ∧
    |nf4Thresh ⟨0, by decide⟩ - nf4Lut ⟨0, by decide⟩| -
    |nf4Thresh ⟨0, by decide⟩ - nf4Lut ⟨1, by decide⟩| = (1 : ℝ) / 16777216 := by
  refine ⟨nf4_tie_left ⟨0, by decide⟩, ?_, ?_⟩ <;> (simp only [nf4Thresh, nf4Lut]; norm_num)

/-- **Claim 339 counterexample 2 (threshold 3).**
    At `x = -0.339_679_43_f32 = -11397750 / 2^25` (`nf4Thresh 3`), `quantizeNf4`
    returns code `3`, even though `nf4Lut 4` is strictly closer by exactly
    `2^-25 = 1 / 33554432` (`≈ 2.98e-8`). -/
theorem nf4_thresh3_not_nearest :
    quantizeNf4 (nf4Thresh ⟨3, by decide⟩) = ⟨3, by decide⟩ ∧
    |nf4Thresh ⟨3, by decide⟩ - nf4Lut ⟨4, by decide⟩| <
    |nf4Thresh ⟨3, by decide⟩ - nf4Lut ⟨3, by decide⟩| ∧
    |nf4Thresh ⟨3, by decide⟩ - nf4Lut ⟨3, by decide⟩| -
    |nf4Thresh ⟨3, by decide⟩ - nf4Lut ⟨4, by decide⟩| = (1 : ℝ) / 33554432 := by
  refine ⟨nf4_tie_left ⟨3, by decide⟩, ?_, ?_⟩ <;> (simp only [nf4Thresh, nf4Lut]; norm_num)

/-- Witness correcting the stale contract claim "Codebook is symmetric around 0":
    `NF4_LUT` has 7 negative values, `0.0` at index 7, and 8 positive values,
    with `NF4_LUT[6] + NF4_LUT[8] ≠ 0`. -/
theorem nf4_not_symmetric :
    nf4Lut ⟨6, by decide⟩ + nf4Lut ⟨8, by decide⟩ ≠ 0 := by
  simp only [nf4Lut]
  norm_num

end ProvableContracts.Claims
