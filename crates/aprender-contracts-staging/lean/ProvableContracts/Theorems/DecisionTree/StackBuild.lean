import Mathlib.Data.List.Perm.Basic

/-!
# Explicit-Stack Decision Tree Build & Drop (aprender#9879 Row 23, commit `fc421135c6`)

Formal verification of iterative, stack-based decision tree construction and
deallocation replacing recursive calls in:

* `crates/aprender-core/src/tree/helpers.rs`:
  `build_tree`, `drop_tree`, `check_stopping_criteria`, `split_indices_by_threshold`
* `crates/aprender-core/src/tree/regression_helpers.rs`:
  `build_regression_tree`, `drop_regression_tree`, `at_max_depth`, `partition_by_threshold`
* `crates/aprender-core/src/tree/classifier.rs`, `regressor.rs`:
  `Drop` implementations delegating to `drop_tree` and `drop_regression_tree`

## What is proved

1. **Bounded-depth equivalence & termination** (`buildStack_eq_buildRec` and
   `buildSlot_eq_buildRec`): for EVERY sample type `S`, payload types `L N`,
   split rule `SplitRule S L N`, sample set `s`, starting depth `depth`, and
   depth limit `maxDepth : ℕ`, both the explicit open/finish stack builder and
   the Rust-exact placeholder-slot pending stack builder terminate (via explicit
   closed-form `ℕ` measures) and construct the exact same tree as `buildRec`.
2. **Unbounded-depth (`Option ℕ`) equivalence & termination**
   (`buildStackOpt_eq_buildRecOpt`): when `maxDepth = none`, any split rule
   whose partitions strictly shrink sample count (`ShrinkingRule`, matching
   `left_indices.is_empty() || right_indices.is_empty()` in Rust) terminates
   and matches `buildRecOpt`.
3. **Iterative drop completeness & termination** (`dropVisited_perm_preorder`,
   `dropVisited_length_eq_nodeCount`, `mem_dropVisited_iff`): modeling
   `pending.extend([*node.left, *node.right])` + `pending.pop()` terminates in
   exactly `nodeCount t` steps and visits every node with exact multiplicity.
4. **Falsification of all four planted faults**: concrete negative theorems
   showing the equivalence statements are FALSE when left/right children are
   swapped, an open node is dropped, a node is finished before its children,
   or the depth limit is off by one (in either direction), plus a drop fault.

## Scope & honest relation to Rust

This module is `test_witnessed`: floating-point Gini/MSE impurity arithmetic
and correspondence to the Rust code are tested by `tests_build_stack.rs`, not
extracted from Rust.
-/

namespace ProvableContracts.DecisionTreeStack

/-! ## 1. Core Tree, Split Rules, and Recursive Reference Builders -/

/-- Polymorphic binary decision tree covering both `TreeNode` (classification)
    and `RegressionTreeNode` (regression). -/
inductive DTree (L N : Type) where
  | leaf (payload : L)
  | node (payload : N) (left right : DTree L N)
deriving DecidableEq, Repr

/-- Abstract split rule for a node: `makeLeaf` builds a leaf payload when
    stopping, and `decide` returns `none` if no valid split exists or
    `some (nodePayload, leftSamples, rightSamples)` otherwise. -/
structure SplitRule (S L N : Type) where
  makeLeaf : S → L
  decide : S → Option (N × S × S)

/-- A split rule whose non-trivial partitions strictly decrease sample count,
    matching `split_indices_by_threshold` and `min_samples_leaf ≥ 1` in Rust. -/
structure ShrinkingRule (S L N : Type) extends SplitRule S L N where
  sampleCount : S → ℕ
  left_lt : ∀ s p sL sR, decide s = some (p, sL, sR) → sampleCount sL < sampleCount s
  right_lt : ∀ s p sL sR, decide s = some (p, sL, sR) → sampleCount sR < sampleCount s

/-- Exact Rust depth guard `max_depth.is_some_and(|max_d| depth >= max_d)`. -/
def atMaxDepth (depth : ℕ) : Option ℕ → Bool
  | none => false
  | some maxD => decide (maxD ≤ depth)

/-- Arithmetic helper for the open/finish stack termination measure. -/
theorem pow_three_children_lt (a b r : ℕ) (ha : a < r) (hb : b < r) :
    3 ^ (a + 1) + 3 ^ (b + 1) + 1 < 3 ^ (r + 1) := by
  have h1 : 3 ^ (a + 1) ≤ 3 ^ r := Nat.pow_le_pow_right (by omega) (by omega)
  have h2 : 3 ^ (b + 1) ≤ 3 ^ r := Nat.pow_le_pow_right (by omega) (by omega)
  have h3 : 3 ^ 1 ≤ 3 ^ r := Nat.pow_le_pow_right (by omega) (by omega)
  have h4 : 3 ^ (r + 1) = 3 ^ r * 3 := Nat.pow_succ 3 r
  omega

/-- Arithmetic helper for the placeholder-slot pending stack measure. -/
theorem pow_three_slot_lt (a b r : ℕ) (ha : a < r) (hb : b < r) :
    3 ^ a + 3 ^ b < 3 ^ r := by
  have h1 : 3 ^ a ≤ 3 ^ (r - 1) := Nat.pow_le_pow_right (by omega) (by omega)
  have h2 : 3 ^ b ≤ 3 ^ (r - 1) := Nat.pow_le_pow_right (by omega) (by omega)
  have hpos : 0 < 3 ^ (r - 1) := Nat.pow_pos (by omega)
  have hr : r = (r - 1) + 1 := by omega
  have h3 : 3 ^ r = 3 ^ (r - 1) * 3 := by
    conv_lhs => rw [hr]
    exact Nat.pow_succ 3 (r - 1)
  omega

/-- Reference recursive decision tree builder for finite `maxDepth : ℕ`. -/
def buildRec {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) : DTree L N :=
  if _h : maxDepth ≤ depth then
    DTree.leaf (rule.makeLeaf samples)
  else
    match rule.decide samples with
    | none => DTree.leaf (rule.makeLeaf samples)
    | some (payload, leftS, rightS) =>
        DTree.node payload
          (buildRec rule maxDepth leftS (depth + 1))
          (buildRec rule maxDepth rightS (depth + 1))
termination_by maxDepth - depth
decreasing_by all_goals omega

/-- Reference recursive builder for `maxDepth : Option ℕ` under a shrinking rule. -/
def buildRecOpt {S L N : Type} (rule : ShrinkingRule S L N) (maxDepth : Option ℕ)
    (samples : S) (depth : ℕ) : DTree L N :=
  if atMaxDepth depth maxDepth then
    DTree.leaf (rule.makeLeaf samples)
  else
    match h : rule.decide samples with
    | none => DTree.leaf (rule.makeLeaf samples)
    | some (payload, leftS, rightS) =>
        DTree.node payload
          (buildRecOpt rule maxDepth leftS (depth + 1))
          (buildRecOpt rule maxDepth rightS (depth + 1))
termination_by rule.sampleCount samples
decreasing_by
  · exact rule.left_lt samples payload leftS rightS h
  · exact rule.right_lt samples payload leftS rightS h

theorem buildRecOpt_stop {S L N : Type} (rule : ShrinkingRule S L N) (maxDepth : Option ℕ)
    (samples : S) (depth : ℕ) (hmax : atMaxDepth depth maxDepth = true) :
    buildRecOpt rule maxDepth samples depth = DTree.leaf (rule.makeLeaf samples) := by
  rw [buildRecOpt, hmax]
  simp only [↓reduceIte]

theorem buildRecOpt_none {S L N : Type} (rule : ShrinkingRule S L N) (maxDepth : Option ℕ)
    (samples : S) (depth : ℕ) (hmax : atMaxDepth depth maxDepth = false)
    (hd : rule.decide samples = none) :
    buildRecOpt rule maxDepth samples depth = DTree.leaf (rule.makeLeaf samples) := by
  rw [buildRecOpt, hmax]
  simp only [Bool.false_eq_true, ↓reduceIte]
  split <;> simp_all

theorem buildRecOpt_some {S L N : Type} (rule : ShrinkingRule S L N) (maxDepth : Option ℕ)
    (samples : S) (depth : ℕ) (payload : N) (leftS rightS : S)
    (hmax : atMaxDepth depth maxDepth = false)
    (hd : rule.decide samples = some (payload, leftS, rightS)) :
    buildRecOpt rule maxDepth samples depth =
      DTree.node payload
        (buildRecOpt rule maxDepth leftS (depth + 1))
        (buildRecOpt rule maxDepth rightS (depth + 1)) := by
  rw [buildRecOpt, hmax]
  simp only [Bool.false_eq_true, ↓reduceIte]
  split <;> simp_all

/-! ## 2. Explicit Open/Finish Stack Builder (Bounded Depth) -/

/-- Explicit stack frames: `openNode` schedules a pending subtree;
    `finishNode` assembles an internal node once both children are built. -/
inductive StackFrame (S N : Type) where
  | openNode (samples : S) (depth : ℕ)
  | finishNode (payload : N)

/-- Weight of a single stack frame under finite `maxDepth`. -/
def frameWeight {S N : Type} (maxDepth : ℕ) : StackFrame S N → ℕ
  | .openNode _ depth => 3 ^ (maxDepth - depth + 1)
  | .finishNode _ => 1

/-- Explicit termination measure for the open/finish stack loop. -/
def stackMeasure {S N : Type} (maxDepth : ℕ) : List (StackFrame S N) → ℕ
  | [] => 0
  | f :: fs => frameWeight maxDepth f + stackMeasure maxDepth fs

/-- Tail-recursive explicit-stack tree builder loop. -/
def buildStackLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (frames : List (StackFrame S N)) (built : List (DTree L N)) : List (DTree L N) :=
  match frames with
  | [] => built
  | .openNode samples depth :: rest =>
      if _h : maxDepth ≤ depth then
        buildStackLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
      else
        match rule.decide samples with
        | none =>
            buildStackLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
        | some (payload, leftS, rightS) =>
            buildStackLoop rule maxDepth
              (.openNode leftS (depth + 1) :: .openNode rightS (depth + 1) ::
                .finishNode payload :: rest)
              built
  | .finishNode payload :: rest =>
      match built with
      | right :: left :: bs =>
          buildStackLoop rule maxDepth rest (DTree.node payload left right :: bs)
      | _ => []
termination_by stackMeasure maxDepth frames
decreasing_by
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hlt := pow_three_children_lt (maxDepth - (depth + 1)) (maxDepth - (depth + 1))
      (maxDepth - depth) (by omega) (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    omega

/-- Top-level explicit-stack tree builder returning `some t` iff the stack
    finishes with a single root tree and no underflow or leftover items. -/
def buildStack {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) : Option (DTree L N) :=
  match buildStackLoop rule maxDepth [.openNode samples depth] [] with
  | [t] => some t
  | _ => none

/-- Denotation of a frame stack in terms of the recursive builder `buildRec`. -/
def evalFrames {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) :
    List (StackFrame S N) → List (DTree L N) → List (DTree L N)
  | [], built => built
  | .openNode samples depth :: rest, built =>
      evalFrames rule maxDepth rest (buildRec rule maxDepth samples depth :: built)
  | .finishNode payload :: rest, right :: left :: bs =>
      evalFrames rule maxDepth rest (DTree.node payload left right :: bs)
  | .finishNode _ :: _, _ => []

/-- Loop invariant: `buildStackLoop` computes `evalFrames` for any stack state. -/
theorem buildStackLoop_eq_evalFrames {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (frames : List (StackFrame S N)) (built : List (DTree L N)) :
    buildStackLoop rule maxDepth frames built = evalFrames rule maxDepth frames built := by
  match frames with
  | [] =>
      rw [buildStackLoop, evalFrames]
  | .openNode samples depth :: rest =>
      rw [buildStackLoop]
      by_cases h : maxDepth ≤ depth
      · rw [dif_pos h, buildStackLoop_eq_evalFrames rule maxDepth rest]
        rw [evalFrames, buildRec, dif_pos h]
      · rw [dif_neg h]
        cases hd : rule.decide samples with
        | none =>
            dsimp only
            rw [buildStackLoop_eq_evalFrames rule maxDepth rest]
            rw [evalFrames, buildRec, dif_neg h, hd]
        | some res =>
            rcases res with ⟨payload, leftS, rightS⟩
            dsimp only
            rw [buildStackLoop_eq_evalFrames rule maxDepth
              (.openNode leftS (depth + 1) :: .openNode rightS (depth + 1) ::
                .finishNode payload :: rest) built]
            simp only [evalFrames]
            conv_rhs => rw [buildRec, dif_neg h, hd]
  | .finishNode payload :: rest =>
      cases built with
      | nil => simp [buildStackLoop, evalFrames]
      | cons r bs =>
          cases bs with
          | nil => simp [buildStackLoop, evalFrames]
          | cons l restB =>
              rw [buildStackLoop, buildStackLoop_eq_evalFrames rule maxDepth rest, evalFrames]
termination_by stackMeasure maxDepth frames
decreasing_by
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hlt := pow_three_children_lt (maxDepth - (depth + 1)) (maxDepth - (depth + 1))
      (maxDepth - depth) (by omega) (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    omega

/-- **Main theorem (explicit open/finish stack):** for every split rule, sample
    set, starting depth, and finite `maxDepth`, `buildStack` terminates and
    produces the exact same tree as `buildRec`. -/
theorem buildStack_eq_buildRec {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) :
    buildStack rule maxDepth samples depth = some (buildRec rule maxDepth samples depth) := by
  unfold buildStack
  rw [buildStackLoop_eq_evalFrames]
  rfl

/-! ## 3. Rust-Exact Placeholder-Slot Pending Stack Builder -/

/-- Branch direction addressing a `&mut TreeNode` slot from the root. -/
inductive BranchDir where
  | left
  | right
deriving DecidableEq, Repr

/-- Pending work item `(slotPath, samples, depth)` mirroring Rust's
    `pending.push((&mut node.right, ...))` and `pending.push((&mut node.left, ...))`. -/
structure PendingSlot (S : Type) where
  path : List BranchDir
  samples : S
  depth : ℕ

/-- Functional analogue of `*slot = sub`: replaces the subtree at `path`. -/
def replaceAt {L N : Type} : DTree L N → List BranchDir → DTree L N → DTree L N
  | _, [], sub => sub
  | .node p l r, .left :: ds, sub => .node p (replaceAt l ds sub) r
  | .node p l r, .right :: ds, sub => .node p l (replaceAt r ds sub)
  | .leaf v, _ :: _, _ => .leaf v

/-- Predicate asserting `path` addresses a placeholder leaf slot in `tree`. -/
def leafSlot {L N : Type} : DTree L N → List BranchDir → Prop
  | .leaf _, [] => True
  | .node _ l _, .left :: ds => leafSlot l ds
  | .node _ _ r, .right :: ds => leafSlot r ds
  | _, _ => False

/-- Disjointness invariant mirroring Rust's borrow checker on `&mut TreeNode`
    entries: every pending path targets a leaf slot, and paths are pairwise distinct. -/
def ValidPending {S L N : Type} (tree : DTree L N) (pending : List (PendingSlot S)) : Prop :=
  (∀ item ∈ pending, leafSlot tree item.path) ∧ (pending.map PendingSlot.path).Nodup

theorem replaceAt_node_children {L N : Type} (tree : DTree L N) (path : List BranchDir)
    (hslot : leafSlot tree path) (p : N) (dL dR tL tR : DTree L N) :
    replaceAt
      (replaceAt (replaceAt tree path (.node p dL dR)) (path ++ [.left]) tL)
      (path ++ [.right]) tR =
    replaceAt tree path (.node p tL tR) := by
  induction path generalizing tree with
  | nil =>
      cases tree <;> simp [replaceAt]
  | cons d ds ih =>
      cases tree with
      | leaf _ => cases d <;> exact False.elim hslot
      | node q l r =>
          cases d with
          | left =>
              simp only [List.cons_append, replaceAt]
              rw [ih l hslot]
          | right =>
              simp only [List.cons_append, replaceAt]
              rw [ih r hslot]

theorem leafSlot_replaceAt_other {L N : Type} (tree : DTree L N) (p q : List BranchDir)
    (hp : leafSlot tree p) (hq : leafSlot tree q) (hne : p ≠ q) (sub : DTree L N) :
    leafSlot (replaceAt tree p sub) q := by
  induction p generalizing tree q with
  | nil =>
      cases tree with
      | leaf _ =>
          cases q with
          | nil => exact False.elim (hne rfl)
          | cons d _ => cases d <;> exact False.elim hq
      | node _ _ _ => exact False.elim hp
  | cons dp ps ih =>
      cases tree with
      | leaf _ => cases dp <;> exact False.elim hp
      | node _ l r =>
          cases dp with
          | left =>
              cases q with
              | nil => exact False.elim hq
              | cons dq qs =>
                  cases dq with
                  | left =>
                      simp only [replaceAt, leafSlot]
                      exact ih l qs hp hq (fun h => hne (congrArg (BranchDir.left :: ·) h))
                  | right =>
                      simp only [replaceAt, leafSlot]
                      exact hq
          | right =>
              cases q with
              | nil => exact False.elim hq
              | cons dq qs =>
                  cases dq with
                  | left =>
                      simp only [replaceAt, leafSlot]
                      exact hq
                  | right =>
                      simp only [replaceAt, leafSlot]
                      exact ih r qs hp hq (fun h => hne (congrArg (BranchDir.right :: ·) h))

theorem leafSlot_replaceAt_node_left {L N : Type} (tree : DTree L N) (p : List BranchDir)
    (hp : leafSlot tree p) (payload : N) (dL dR : L) :
    leafSlot (replaceAt tree p (.node payload (.leaf dL) (.leaf dR))) (p ++ [.left]) := by
  induction p generalizing tree with
  | nil =>
      cases tree <;> simp [replaceAt, leafSlot]
  | cons d ps ih =>
      cases tree with
      | leaf _ => cases d <;> exact False.elim hp
      | node _ l r =>
          cases d with
          | left => exact ih l hp
          | right => exact ih r hp

theorem leafSlot_replaceAt_node_right {L N : Type} (tree : DTree L N) (p : List BranchDir)
    (hp : leafSlot tree p) (payload : N) (dL dR : L) :
    leafSlot (replaceAt tree p (.node payload (.leaf dL) (.leaf dR))) (p ++ [.right]) := by
  induction p generalizing tree with
  | nil =>
      cases tree <;> simp [replaceAt, leafSlot]
  | cons d ps ih =>
      cases tree with
      | leaf _ => cases d <;> exact False.elim hp
      | node _ l r =>
          cases d with
          | left => exact ih l hp
          | right => exact ih r hp

theorem leafSlot_not_extend {L N : Type} (tree : DTree L N) (p : List BranchDir)
    (hp : leafSlot tree p) (d : BranchDir) (ds : List BranchDir) :
    ¬ leafSlot tree (p ++ d :: ds) := by
  induction p generalizing tree with
  | nil =>
      cases tree with
      | leaf _ => cases d <;> simp [leafSlot]
      | node _ _ _ => exact False.elim hp
  | cons dp ps ih =>
      cases tree with
      | leaf _ => cases dp <;> exact False.elim hp
      | node _ l r =>
          cases dp with
          | left => exact ih l hp
          | right => exact ih r hp

theorem validPending_leaf_step {S L N : Type} {tree : DTree L N}
    {item : PendingSlot S} {rest : List (PendingSlot S)}
    (hvalid : ValidPending tree (item :: rest)) (v : L) :
    ValidPending (replaceAt tree item.path (.leaf v)) rest := by
  rcases hvalid with ⟨hslots, hnodup⟩
  simp only [List.map_cons, List.nodup_cons] at hnodup
  rcases hnodup with ⟨hnotmem, hnodupRest⟩
  refine ⟨?_, hnodupRest⟩
  intro other hmem
  have hne : item.path ≠ other.path := by
    intro heq
    apply hnotmem
    rw [heq]
    exact List.mem_map.mpr ⟨other, hmem, rfl⟩
  exact leafSlot_replaceAt_other tree item.path other.path
    (hslots item (List.mem_cons_self))
    (hslots other (List.mem_cons_of_mem item hmem))
    hne (.leaf v)

theorem validPending_split_step {S L N : Type} {tree : DTree L N}
    {item : PendingSlot S} {rest : List (PendingSlot S)}
    (hvalid : ValidPending tree (item :: rest))
    (payload : N) (dummy : L) (leftS rightS : S) :
    ValidPending
      (replaceAt tree item.path (.node payload (.leaf dummy) (.leaf dummy)))
      (⟨item.path ++ [.left], leftS, item.depth + 1⟩ ::
       ⟨item.path ++ [.right], rightS, item.depth + 1⟩ :: rest) := by
  rcases hvalid with ⟨hslots, hnodup⟩
  simp only [List.map_cons, List.nodup_cons] at hnodup
  rcases hnodup with ⟨hnotmem, hnodupRest⟩
  have hitem : leafSlot tree item.path := hslots item List.mem_cons_self
  constructor
  · intro other hmem
    rcases List.mem_cons.mp hmem with rfl | hmem1
    · exact leafSlot_replaceAt_node_left tree item.path hitem payload dummy dummy
    · rcases List.mem_cons.mp hmem1 with rfl | hmem2
      · exact leafSlot_replaceAt_node_right tree item.path hitem payload dummy dummy
      · have hne : item.path ≠ other.path := by
          intro heq
          apply hnotmem
          rw [heq]
          exact List.mem_map.mpr ⟨other, hmem2, rfl⟩
        exact leafSlot_replaceAt_other tree item.path other.path hitem
          (hslots other (List.mem_cons_of_mem item hmem2)) hne _
  · simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, ?_, hnodupRest⟩
    · intro hmem
      rcases List.mem_cons.mp hmem with heq | hmemR
      · have hcons := List.append_cancel_left heq
        cases hcons
      · rcases List.mem_map.mp hmemR with ⟨other, hother, hpath⟩
        have hslotOther := hslots other (List.mem_cons_of_mem item hother)
        rw [hpath] at hslotOther
        exact leafSlot_not_extend tree item.path hitem .left [] hslotOther
    · intro hmemR
      rcases List.mem_map.mp hmemR with ⟨other, hother, hpath⟩
      have hslotOther := hslots other (List.mem_cons_of_mem item hother)
      rw [hpath] at hslotOther
      exact leafSlot_not_extend tree item.path hitem .right [] hslotOther

/-- Termination measure for the Rust-exact pending slot stack. -/
def slotMeasure {S : Type} (maxDepth : ℕ) : List (PendingSlot S) → ℕ
  | [] => 0
  | item :: rest => 3 ^ (maxDepth - item.depth) + slotMeasure maxDepth rest

/-- Tail-recursive slot-filling loop mirroring `build_tree` and
    `build_regression_tree` in Rust line-for-line: pops `left` before `right`
    after pushing `right` then `left` onto the LIFO stack. -/
def buildSlotLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) (dummy : L)
    (tree : DTree L N) (pending : List (PendingSlot S)) : DTree L N :=
  match pending with
  | [] => tree
  | item :: rest =>
      if _h : maxDepth ≤ item.depth then
        buildSlotLoop rule maxDepth dummy
          (replaceAt tree item.path (.leaf (rule.makeLeaf item.samples))) rest
      else
        match rule.decide item.samples with
        | none =>
            buildSlotLoop rule maxDepth dummy
              (replaceAt tree item.path (.leaf (rule.makeLeaf item.samples))) rest
        | some (payload, leftS, rightS) =>
            buildSlotLoop rule maxDepth dummy
              (replaceAt tree item.path (.node payload (.leaf dummy) (.leaf dummy)))
              (⟨item.path ++ [.left], leftS, item.depth + 1⟩ ::
               ⟨item.path ++ [.right], rightS, item.depth + 1⟩ :: rest)
termination_by slotMeasure maxDepth pending
decreasing_by
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hlt := pow_three_slot_lt (maxDepth - (item.depth + 1)) (maxDepth - (item.depth + 1))
      (maxDepth - item.depth) (by omega) (by omega)
    omega

/-- Top-level Rust-exact slot builder initialized with a placeholder root leaf. -/
def buildSlot {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) (dummy : L)
    (samples : S) (depth : ℕ) : DTree L N :=
  buildSlotLoop rule maxDepth dummy (.leaf dummy) [⟨[], samples, depth⟩]

/-- Denotation of a pending slot stack: fills each slot with `buildRec`. -/
def fillSlots {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (tree : DTree L N) : List (PendingSlot S) → DTree L N
  | [] => tree
  | item :: rest =>
      fillSlots rule maxDepth
        (replaceAt tree item.path (buildRec rule maxDepth item.samples item.depth))
        rest

/-- Loop invariant for the placeholder-slot builder. -/
theorem buildSlotLoop_eq_fillSlots {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (dummy : L) (tree : DTree L N) (pending : List (PendingSlot S))
    (hvalid : ValidPending tree pending) :
    buildSlotLoop rule maxDepth dummy tree pending = fillSlots rule maxDepth tree pending := by
  match pending with
  | [] =>
      rw [buildSlotLoop, fillSlots]
  | item :: rest =>
      rw [buildSlotLoop]
      by_cases h : maxDepth ≤ item.depth
      · rw [dif_pos h]
        rw [buildSlotLoop_eq_fillSlots rule maxDepth dummy _ rest
          (validPending_leaf_step hvalid _)]
        rw [fillSlots, buildRec, dif_pos h]
      · rw [dif_neg h]
        cases hd : rule.decide item.samples with
        | none =>
            dsimp only
            rw [buildSlotLoop_eq_fillSlots rule maxDepth dummy _ rest
              (validPending_leaf_step hvalid _)]
            rw [fillSlots, buildRec, dif_neg h, hd]
        | some res =>
            rcases res with ⟨payload, leftS, rightS⟩
            dsimp only
            rw [buildSlotLoop_eq_fillSlots rule maxDepth dummy _ _
              (validPending_split_step hvalid payload dummy leftS rightS)]
            simp only [fillSlots]
            have hslot : leafSlot tree item.path := hvalid.1 item List.mem_cons_self
            rw [replaceAt_node_children tree item.path hslot payload]
            conv_rhs => rw [buildRec, dif_neg h, hd]
termination_by slotMeasure maxDepth pending
decreasing_by
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hlt := pow_three_slot_lt (maxDepth - (item.depth + 1)) (maxDepth - (item.depth + 1))
      (maxDepth - item.depth) (by omega) (by omega)
    omega

/-- **Main theorem (Rust-exact placeholder-slot stack):** for every split rule,
    dummy placeholder, sample set, starting depth, and `maxDepth : ℕ`,
    `buildSlot` terminates and equals `buildRec` (and is independent of `dummy`). -/
theorem buildSlot_eq_buildRec {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (dummy : L) (samples : S) (depth : ℕ) :
    buildSlot rule maxDepth dummy samples depth = buildRec rule maxDepth samples depth := by
  unfold buildSlot
  have hvalid : ValidPending (DTree.leaf dummy : DTree L N) [⟨[], samples, depth⟩] := by
    refine ⟨?_, by simp⟩
    intro item hmem
    rcases List.mem_singleton.mp hmem with rfl
    trivial
  rw [buildSlotLoop_eq_fillSlots rule maxDepth dummy (.leaf dummy) _ hvalid]
  rfl

/-- Both iterative stack formulations agree identically on every input. -/
theorem buildStack_eq_some_buildSlot {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (dummy : L) (samples : S) (depth : ℕ) :
    buildStack rule maxDepth samples depth =
      some (buildSlot rule maxDepth dummy samples depth) := by
  rw [buildStack_eq_buildRec, buildSlot_eq_buildRec]

/-! ## 4. Unbounded Depth (`Option ℕ`) Under Shrinking Split Rules -/

/-- Weight of a stack frame measured by sample count (works for `maxDepth = none`). -/
def frameWeightOpt {S L N : Type} (rule : ShrinkingRule S L N) : StackFrame S N → ℕ
  | .openNode samples _ => 3 ^ (rule.sampleCount samples + 1)
  | .finishNode _ => 1

/-- Explicit termination measure for `maxDepth : Option ℕ`. -/
def stackMeasureOpt {S L N : Type} (rule : ShrinkingRule S L N) : List (StackFrame S N) → ℕ
  | [] => 0
  | f :: fs => frameWeightOpt rule f + stackMeasureOpt rule fs

/-- Explicit-stack builder loop supporting `maxDepth = none` (unbounded depth). -/
def buildStackOptLoop {S L N : Type} (rule : ShrinkingRule S L N) (maxDepth : Option ℕ)
    (frames : List (StackFrame S N)) (built : List (DTree L N)) : List (DTree L N) :=
  match frames with
  | [] => built
  | .openNode samples depth :: rest =>
      if atMaxDepth depth maxDepth then
        buildStackOptLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
      else
        match h : rule.decide samples with
        | none =>
            buildStackOptLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
        | some (payload, leftS, rightS) =>
            buildStackOptLoop rule maxDepth
              (.openNode leftS (depth + 1) :: .openNode rightS (depth + 1) ::
                .finishNode payload :: rest)
              built
  | .finishNode payload :: rest =>
      match built with
      | right :: left :: bs =>
          buildStackOptLoop rule maxDepth rest (DTree.node payload left right :: bs)
      | _ => []
termination_by stackMeasureOpt rule frames
decreasing_by
  · simp only [stackMeasureOpt, frameWeightOpt]
    have hpos : 0 < 3 ^ (rule.sampleCount samples + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasureOpt, frameWeightOpt]
    have hpos : 0 < 3 ^ (rule.sampleCount samples + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasureOpt, frameWeightOpt]
    have hlt := pow_three_children_lt
      (rule.sampleCount leftS) (rule.sampleCount rightS) (rule.sampleCount samples)
      (rule.left_lt samples payload leftS rightS h)
      (rule.right_lt samples payload leftS rightS h)
    omega
  · simp only [stackMeasureOpt, frameWeightOpt]
    omega

/-- Top-level explicit-stack builder for `maxDepth : Option ℕ`. -/
def buildStackOpt {S L N : Type} (rule : ShrinkingRule S L N) (maxDepth : Option ℕ)
    (samples : S) (depth : ℕ) : Option (DTree L N) :=
  match buildStackOptLoop rule maxDepth [.openNode samples depth] [] with
  | [t] => some t
  | _ => none

/-- Denotation of a frame stack under `buildRecOpt`. -/
def evalFramesOpt {S L N : Type} (rule : ShrinkingRule S L N) (maxDepth : Option ℕ) :
    List (StackFrame S N) → List (DTree L N) → List (DTree L N)
  | [], built => built
  | .openNode samples depth :: rest, built =>
      evalFramesOpt rule maxDepth rest (buildRecOpt rule maxDepth samples depth :: built)
  | .finishNode payload :: rest, right :: left :: bs =>
      evalFramesOpt rule maxDepth rest (DTree.node payload left right :: bs)
  | .finishNode _ :: _, _ => []

theorem buildStackOptLoop_stop {S L N : Type} (rule : ShrinkingRule S L N)
    (maxDepth : Option ℕ) (samples : S) (depth : ℕ)
    (rest : List (StackFrame S N)) (built : List (DTree L N))
    (hmax : atMaxDepth depth maxDepth = true) :
    buildStackOptLoop rule maxDepth (.openNode samples depth :: rest) built =
      buildStackOptLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built) := by
  rw [buildStackOptLoop, hmax]
  simp only [↓reduceIte]

theorem buildStackOptLoop_none {S L N : Type} (rule : ShrinkingRule S L N)
    (maxDepth : Option ℕ) (samples : S) (depth : ℕ)
    (rest : List (StackFrame S N)) (built : List (DTree L N))
    (hmax : atMaxDepth depth maxDepth = false) (hd : rule.decide samples = none) :
    buildStackOptLoop rule maxDepth (.openNode samples depth :: rest) built =
      buildStackOptLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built) := by
  rw [buildStackOptLoop, hmax]
  simp only [Bool.false_eq_true, ↓reduceIte]
  split <;> simp_all

theorem buildStackOptLoop_some {S L N : Type} (rule : ShrinkingRule S L N)
    (maxDepth : Option ℕ) (samples : S) (depth : ℕ)
    (payload : N) (leftS rightS : S)
    (rest : List (StackFrame S N)) (built : List (DTree L N))
    (hmax : atMaxDepth depth maxDepth = false)
    (hd : rule.decide samples = some (payload, leftS, rightS)) :
    buildStackOptLoop rule maxDepth (.openNode samples depth :: rest) built =
      buildStackOptLoop rule maxDepth
        (.openNode leftS (depth + 1) :: .openNode rightS (depth + 1) ::
          .finishNode payload :: rest)
        built := by
  rw [buildStackOptLoop, hmax]
  simp only [Bool.false_eq_true, ↓reduceIte]
  split <;> simp_all

theorem buildStackOptLoop_eq_evalFramesOpt {S L N : Type} (rule : ShrinkingRule S L N)
    (maxDepth : Option ℕ) (frames : List (StackFrame S N)) (built : List (DTree L N)) :
    buildStackOptLoop rule maxDepth frames built =
      evalFramesOpt rule maxDepth frames built := by
  match frames with
  | [] =>
      rw [buildStackOptLoop, evalFramesOpt]
  | .openNode samples depth :: rest =>
      cases hmax : atMaxDepth depth maxDepth with
      | false =>
          cases hd : rule.decide samples with
          | none =>
              rw [buildStackOptLoop_none rule maxDepth samples depth rest built hmax hd]
              rw [buildStackOptLoop_eq_evalFramesOpt rule maxDepth rest]
              rw [evalFramesOpt, buildRecOpt_none rule maxDepth samples depth hmax hd]
          | some res =>
              rcases res with ⟨payload, leftS, rightS⟩
              rw [buildStackOptLoop_some rule maxDepth samples depth payload leftS rightS
                rest built hmax hd]
              rw [buildStackOptLoop_eq_evalFramesOpt rule maxDepth
                (.openNode leftS (depth + 1) :: .openNode rightS (depth + 1) ::
                  .finishNode payload :: rest) built]
              simp only [evalFramesOpt]
              rw [buildRecOpt_some rule maxDepth samples depth payload leftS rightS hmax hd]
      | true =>
          rw [buildStackOptLoop_stop rule maxDepth samples depth rest built hmax]
          rw [buildStackOptLoop_eq_evalFramesOpt rule maxDepth rest]
          rw [evalFramesOpt, buildRecOpt_stop rule maxDepth samples depth hmax]
  | .finishNode payload :: rest =>
      cases built with
      | nil => simp [buildStackOptLoop, evalFramesOpt]
      | cons r bs =>
          cases bs with
          | nil => simp [buildStackOptLoop, evalFramesOpt]
          | cons l restB =>
              rw [buildStackOptLoop, buildStackOptLoop_eq_evalFramesOpt rule maxDepth rest,
                evalFramesOpt]
termination_by stackMeasureOpt rule frames
decreasing_by
  · simp only [stackMeasureOpt, frameWeightOpt]
    have hpos : 0 < 3 ^ (rule.sampleCount samples + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasureOpt, frameWeightOpt]
    have hlt := pow_three_children_lt
      (rule.sampleCount leftS) (rule.sampleCount rightS) (rule.sampleCount samples)
      (rule.left_lt samples payload leftS rightS hd)
      (rule.right_lt samples payload leftS rightS hd)
    omega
  · simp only [stackMeasureOpt, frameWeightOpt]
    have hpos : 0 < 3 ^ (rule.sampleCount samples + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasureOpt, frameWeightOpt]
    omega

/-- **Main theorem (`Option ℕ` depth including `none`):** under any shrinking
    split rule, the explicit-stack builder terminates and matches `buildRecOpt`
    even with unbounded depth (`maxDepth = none`). -/
theorem buildStackOpt_eq_buildRecOpt {S L N : Type} (rule : ShrinkingRule S L N)
    (maxDepth : Option ℕ) (samples : S) (depth : ℕ) :
    buildStackOpt rule maxDepth samples depth =
      some (buildRecOpt rule maxDepth samples depth) := by
  unfold buildStackOpt
  rw [buildStackOptLoop_eq_evalFramesOpt]
  rfl

/-! ## 5. Explicit-Stack Iterative Drop (`drop_tree` & `drop_regression_tree`) -/

/-- Total number of nodes (leaves and internal nodes) in a tree. -/
def nodeCount {L N : Type} : DTree L N → ℕ
  | .leaf _ => 1
  | .node _ l r => 1 + nodeCount l + nodeCount r

/-- Explicit termination measure for the drop stack: total pending nodes. -/
def pendingNodeCount {L N : Type} : List (DTree L N) → ℕ
  | [] => 0
  | t :: ts => nodeCount t + pendingNodeCount ts

/-- Standard recursive preorder traversal of all leaf and internal payloads. -/
def preorder {L N : Type} : DTree L N → List (Sum L N)
  | .leaf v => [Sum.inl v]
  | .node p l r => Sum.inr p :: (preorder l ++ preorder r)

/-- Reverse-child preorder (root, right, left), the exact visitation order of
    Rust's `pending.extend([*node.left, *node.right]); pending.pop()`. -/
def revPreorder {L N : Type} : DTree L N → List (Sum L N)
  | .leaf v => [Sum.inl v]
  | .node p l r => Sum.inr p :: (revPreorder r ++ revPreorder l)

def pendingRevPreorder {L N : Type} : List (DTree L N) → List (Sum L N)
  | [] => []
  | t :: ts => revPreorder t ++ pendingRevPreorder ts

/-- Tail-recursive drop loop modeling `drop_tree` and `drop_regression_tree`.
    Each iteration drops one node and strictly decreases `pendingNodeCount` by 1. -/
def dropLoop {L N : Type} (pending : List (DTree L N)) (visited : List (Sum L N)) :
    List (Sum L N) :=
  match pending with
  | [] => visited.reverse
  | .leaf v :: rest => dropLoop rest (Sum.inl v :: visited)
  | .node p l r :: rest => dropLoop (r :: l :: rest) (Sum.inr p :: visited)
termination_by pendingNodeCount pending
decreasing_by
  · simp [pendingNodeCount, nodeCount]
  · simp [pendingNodeCount, nodeCount]; omega

/-- Trace of nodes visited and freed by `drop_tree(tree: Option<TreeNode>)`. -/
def dropVisited {L N : Type} : Option (DTree L N) → List (Sum L N)
  | none => []
  | some t => dropLoop [t] []

theorem dropLoop_eq_append {L N : Type} (pending : List (DTree L N))
    (visited : List (Sum L N)) :
    dropLoop pending visited = visited.reverse ++ pendingRevPreorder pending := by
  match pending with
  | [] =>
      simp [dropLoop, pendingRevPreorder]
  | .leaf v :: rest =>
      rw [dropLoop, dropLoop_eq_append rest (Sum.inl v :: visited)]
      simp [pendingRevPreorder, revPreorder, List.append_assoc]
  | .node p l r :: rest =>
      rw [dropLoop, dropLoop_eq_append (r :: l :: rest) (Sum.inr p :: visited)]
      simp [pendingRevPreorder, revPreorder, List.append_assoc]
termination_by pendingNodeCount pending
decreasing_by
  · simp [pendingNodeCount, nodeCount]
  · simp [pendingNodeCount, nodeCount]; omega

theorem revPreorder_perm_preorder {L N : Type} (t : DTree L N) :
    (revPreorder t).Perm (preorder t) := by
  induction t with
  | leaf v => exact List.Perm.refl _
  | node p l r ihl ihr =>
      exact (ihr.append ihl |>.trans List.perm_append_comm).cons (Sum.inr p)

theorem preorder_length_eq_nodeCount {L N : Type} (t : DTree L N) :
    (preorder t).length = nodeCount t := by
  induction t with
  | leaf _ => rfl
  | node _ l r ihl ihr =>
      simp only [preorder, nodeCount, List.length_cons, List.length_append, ihl, ihr]
      omega

/-- Exact visitation sequence of `dropVisited (some t)`. -/
theorem dropVisited_some_eq_revPreorder {L N : Type} (t : DTree L N) :
    dropVisited (some t) = revPreorder t := by
  dsimp only [dropVisited]
  rw [dropLoop_eq_append]
  simp [pendingRevPreorder]

/-- Dropping `none` visits zero nodes. -/
theorem dropVisited_none {L N : Type} :
    dropVisited (none : Option (DTree L N)) = [] := rfl

/-- **Main theorem (iterative drop completeness):** `dropVisited (some t)`
    visits every node of `t` with exact multiplicity (a permutation of `preorder t`). -/
theorem dropVisited_perm_preorder {L N : Type} (t : DTree L N) :
    (dropVisited (some t)).Perm (preorder t) := by
  rw [dropVisited_some_eq_revPreorder]
  exact revPreorder_perm_preorder t

/-- **Main theorem (iterative drop step count):** `dropVisited (some t)` frees
    every node in exactly `nodeCount t` loop iterations. -/
theorem dropVisited_length_eq_nodeCount {L N : Type} (t : DTree L N) :
    (dropVisited (some t)).length = nodeCount t := by
  rw [(dropVisited_perm_preorder t).length_eq, preorder_length_eq_nodeCount]

/-- Every node payload in `t` is visited by `dropVisited (some t)` and vice versa. -/
theorem mem_dropVisited_iff {L N : Type} (t : DTree L N) (x : Sum L N) :
    x ∈ dropVisited (some t) ↔ x ∈ preorder t :=
  (dropVisited_perm_preorder t).mem_iff

/-! ## 6. Concrete Witnesses (1D Threshold Split Rule) -/

/-- Helper: filtering by `p` and `!p` partitions list length. -/
theorem length_filter_add_not {α : Type} (p : α → Bool) (xs : List α) :
    (xs.filter p).length + (xs.filter (fun x => !p x)).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      cases hx : p x <;> simp [List.filter, hx] <;> omega

/-- Concrete 1D threshold split rule on `List ℕ`: splits around the first
    sample `t` into `≤ t` and `> t` when both partitions are non-empty; leaf
    payload is the sample sum so distinct subsets yield distinct leaf labels. -/
def thresholdRule : SplitRule (List ℕ) ℕ ℕ where
  makeLeaf xs := xs.sum
  decide xs :=
    match xs with
    | [] => none
    | t :: _ =>
        let leftS := xs.filter (fun x => decide (x ≤ t))
        let rightS := xs.filter (fun x => !decide (x ≤ t))
        if leftS.isEmpty || rightS.isEmpty then none
        else some (t, leftS, rightS)

/-- `thresholdRule` strictly shrinks sample count on every split. -/
def thresholdShrinkingRule : ShrinkingRule (List ℕ) ℕ ℕ where
  toSplitRule := thresholdRule
  sampleCount := List.length
  left_lt := by
    intro s p sL sR h
    cases s with
    | nil => simp [thresholdRule] at h
    | cons t ts =>
        dsimp only [thresholdRule] at h
        have hsum := length_filter_add_not (fun x => decide (x ≤ t)) (t :: ts)
        cases hR : ((t :: ts).filter (fun x => !decide (x ≤ t))) with
        | nil => simp [hR] at h
        | cons y ys =>
            cases hL : ((t :: ts).filter (fun x => decide (x ≤ t))) with
            | nil => simp [hL] at h
            | cons x xs =>
                simp only [hL, hR, List.isEmpty_cons, Bool.or_self, Bool.false_eq_true,
                  ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h
                rcases h with ⟨_, rfl, rfl⟩
                rw [hL, hR] at hsum
                simp only [List.length_cons] at hsum ⊢
                omega
  right_lt := by
    intro s p sL sR h
    cases s with
    | nil => simp [thresholdRule] at h
    | cons t ts =>
        dsimp only [thresholdRule] at h
        have hsum := length_filter_add_not (fun x => decide (x ≤ t)) (t :: ts)
        cases hR : ((t :: ts).filter (fun x => !decide (x ≤ t))) with
        | nil => simp [hR] at h
        | cons y ys =>
            cases hL : ((t :: ts).filter (fun x => decide (x ≤ t))) with
            | nil => simp [hL] at h
            | cons x xs =>
                simp only [hL, hR, List.isEmpty_cons, Bool.or_self, Bool.false_eq_true,
                  ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h
                rcases h with ⟨_, rfl, rfl⟩
                rw [hL, hR] at hsum
                simp only [List.length_cons] at hsum ⊢
                omega

theorem thresholdRule_decide_123 :
    thresholdRule.decide [1, 2, 3] = some (1, [1], [2, 3]) := rfl

theorem thresholdRule_decide_23 :
    thresholdRule.decide [2, 3] = some (2, [2], [3]) := rfl

theorem thresholdRule_decide_1 :
    thresholdRule.decide [1] = none := rfl

theorem thresholdRule_decide_2 :
    thresholdRule.decide [2] = none := rfl

theorem thresholdRule_decide_3 :
    thresholdRule.decide [3] = none := rfl

theorem buildRec_witness_0 :
    buildRec thresholdRule 0 [1, 2, 3] 0 = .leaf 6 := by
  rw [buildRec, dif_pos (by omega)]
  rfl

theorem buildRec_witness_1 :
    buildRec thresholdRule 1 [1, 2, 3] 0 = .node 1 (.leaf 1) (.leaf 5) := by
  rw [buildRec, dif_neg (by omega), thresholdRule_decide_123]
  dsimp only
  rw [buildRec, dif_pos (by omega), buildRec, dif_pos (by omega)]
  rfl

theorem buildRec_witness_2 :
    buildRec thresholdRule 2 [1, 2, 3] 0 =
      .node 1 (.leaf 1) (.node 2 (.leaf 2) (.leaf 3)) := by
  rw [buildRec, dif_neg (by omega), thresholdRule_decide_123]
  dsimp only
  rw [buildRec, dif_neg (by omega), thresholdRule_decide_1]
  rw [buildRec, dif_neg (by omega), thresholdRule_decide_23]
  dsimp only
  rw [buildRec, dif_pos (by omega), buildRec, dif_pos (by omega)]
  rfl

/-- Concrete witness: depth-2 asymmetric tree on `[1, 2, 3]` matches across
    `buildStack`, `buildSlot`, `buildStackOpt (maxDepth = none)`, and `buildRec`. -/
example :
    buildStack thresholdRule 2 [1, 2, 3] 0 =
      some (.node 1 (.leaf 1) (.node 2 (.leaf 2) (.leaf 3))) := by
  rw [buildStack_eq_buildRec, buildRec_witness_2]

example :
    buildSlot thresholdRule 2 0 [1, 2, 3] 0 =
      .node 1 (.leaf 1) (.node 2 (.leaf 2) (.leaf 3)) := by
  rw [buildSlot_eq_buildRec, buildRec_witness_2]

example :
    buildStackOpt thresholdShrinkingRule none [1, 2, 3] 0 =
      some (.node 1 (.leaf 1) (.node 2 (.leaf 2) (.leaf 3))) := by
  rw [buildStackOpt_eq_buildRecOpt]
  rw [buildRecOpt_some thresholdShrinkingRule none [1, 2, 3] 0 1 [1] [2, 3]
    rfl thresholdRule_decide_123]
  rw [buildRecOpt_none thresholdShrinkingRule none [1] 1 rfl thresholdRule_decide_1]
  rw [buildRecOpt_some thresholdShrinkingRule none [2, 3] 1 2 [2] [3]
    rfl thresholdRule_decide_23]
  rw [buildRecOpt_none thresholdShrinkingRule none [2] 2 rfl thresholdRule_decide_2]
  rw [buildRecOpt_none thresholdShrinkingRule none [3] 2 rfl thresholdRule_decide_3]
  rfl

/-- Concrete witness for iterative drop: visits all 5 nodes of the asymmetric
    depth-2 tree in exact reverse-child preorder. -/
example :
    dropVisited (some (DTree.node 1 (.leaf 1) (.node 2 (.leaf 2) (.leaf 3)))) =
      [Sum.inr 1, Sum.inr 2, Sum.inl 3, Sum.inl 2, Sum.inl 1] := by
  rw [dropVisited_some_eq_revPreorder]
  rfl

/-! ## 7. Falsification Theorems for All Four Planted Faults (Plus Drop Fault) -/

/-! ### Fault 1: Left and right child swapped -/

/-- Faulty open/finish stack builder that pushes `right` above `left`, swapping children. -/
def buildStackSwapLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (frames : List (StackFrame S N)) (built : List (DTree L N)) : List (DTree L N) :=
  match frames with
  | [] => built
  | .openNode samples depth :: rest =>
      if _h : maxDepth ≤ depth then
        buildStackSwapLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
      else
        match rule.decide samples with
        | none =>
            buildStackSwapLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
        | some (payload, leftS, rightS) =>
            buildStackSwapLoop rule maxDepth
              (.openNode rightS (depth + 1) :: .openNode leftS (depth + 1) ::
                .finishNode payload :: rest)
              built
  | .finishNode payload :: rest =>
      match built with
      | right :: left :: bs =>
          buildStackSwapLoop rule maxDepth rest (DTree.node payload left right :: bs)
      | _ => []
termination_by stackMeasure maxDepth frames
decreasing_by
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hlt := pow_three_children_lt (maxDepth - (depth + 1)) (maxDepth - (depth + 1))
      (maxDepth - depth) (by omega) (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    omega

def buildStackSwap {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) : Option (DTree L N) :=
  match buildStackSwapLoop rule maxDepth [.openNode samples depth] [] with
  | [t] => some t
  | _ => none

theorem buildStackSwap_witness :
    buildStackSwap thresholdRule 1 [1, 2, 3] 0 = some (.node 1 (.leaf 5) (.leaf 1)) := by
  unfold buildStackSwap
  rw [buildStackSwapLoop, dif_neg (by omega), thresholdRule_decide_123]
  dsimp only
  rw [buildStackSwapLoop, dif_pos (by omega)]
  rw [buildStackSwapLoop, dif_pos (by omega)]
  rw [buildStackSwapLoop]
  rw [buildStackSwapLoop]
  rfl

/-- Fault 1 (swapped children) falsifies the main open/finish equivalence statement. -/
theorem fault_swap_children_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (samples : List ℕ) (depth : ℕ),
        buildStackSwap rule maxDepth samples depth =
          some (buildRec rule maxDepth samples depth)) := by
  intro h
  have h0 := h thresholdRule 1 [1, 2, 3] 0
  rw [buildStackSwap_witness, buildRec_witness_1] at h0
  cases h0

/-- Faulty slot builder that assigns left data to the right slot and right data to the left. -/
def buildSlotSwapLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) (dummy : L)
    (tree : DTree L N) (pending : List (PendingSlot S)) : DTree L N :=
  match pending with
  | [] => tree
  | item :: rest =>
      if _h : maxDepth ≤ item.depth then
        buildSlotSwapLoop rule maxDepth dummy
          (replaceAt tree item.path (.leaf (rule.makeLeaf item.samples))) rest
      else
        match rule.decide item.samples with
        | none =>
            buildSlotSwapLoop rule maxDepth dummy
              (replaceAt tree item.path (.leaf (rule.makeLeaf item.samples))) rest
        | some (payload, leftS, rightS) =>
            buildSlotSwapLoop rule maxDepth dummy
              (replaceAt tree item.path (.node payload (.leaf dummy) (.leaf dummy)))
              (⟨item.path ++ [.right], leftS, item.depth + 1⟩ ::
               ⟨item.path ++ [.left], rightS, item.depth + 1⟩ :: rest)
termination_by slotMeasure maxDepth pending
decreasing_by
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hlt := pow_three_slot_lt (maxDepth - (item.depth + 1)) (maxDepth - (item.depth + 1))
      (maxDepth - item.depth) (by omega) (by omega)
    omega

def buildSlotSwap {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) (dummy : L)
    (samples : S) (depth : ℕ) : DTree L N :=
  buildSlotSwapLoop rule maxDepth dummy (.leaf dummy) [⟨[], samples, depth⟩]

theorem buildSlotSwap_witness :
    buildSlotSwap thresholdRule 1 0 [1, 2, 3] 0 = .node 1 (.leaf 5) (.leaf 1) := by
  unfold buildSlotSwap
  rw [buildSlotSwapLoop, dif_neg (by decide), thresholdRule_decide_123]
  dsimp only
  rw [buildSlotSwapLoop, dif_pos (by decide)]
  rw [buildSlotSwapLoop, dif_pos (by decide)]
  rw [buildSlotSwapLoop]
  rfl

/-- Fault 1 (swapped children) also falsifies the Rust-exact slot equivalence statement. -/
theorem fault_slot_swap_children_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (dummy : ℕ)
        (samples : List ℕ) (depth : ℕ),
        buildSlotSwap rule maxDepth dummy samples depth =
          buildRec rule maxDepth samples depth) := by
  intro h
  have h0 := h thresholdRule 1 0 [1, 2, 3] 0
  rw [buildSlotSwap_witness, buildRec_witness_1] at h0
  cases h0

/-! ### Fault 2: An open node dropped -/

/-- Faulty open/finish stack builder that drops the open right child on split. -/
def buildStackDropLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (frames : List (StackFrame S N)) (built : List (DTree L N)) : List (DTree L N) :=
  match frames with
  | [] => built
  | .openNode samples depth :: rest =>
      if _h : maxDepth ≤ depth then
        buildStackDropLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
      else
        match rule.decide samples with
        | none =>
            buildStackDropLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
        | some (payload, leftS, _rightS) =>
            buildStackDropLoop rule maxDepth
              (.openNode leftS (depth + 1) :: .finishNode payload :: rest)
              built
  | .finishNode payload :: rest =>
      match built with
      | right :: left :: bs =>
          buildStackDropLoop rule maxDepth rest (DTree.node payload left right :: bs)
      | _ => []
termination_by stackMeasure maxDepth frames
decreasing_by
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - (depth + 1) + 1) := Nat.pow_pos (by omega)
    have hlt := pow_three_children_lt (maxDepth - (depth + 1)) (maxDepth - (depth + 1))
      (maxDepth - depth) (by omega) (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    omega

def buildStackDrop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) : Option (DTree L N) :=
  match buildStackDropLoop rule maxDepth [.openNode samples depth] [] with
  | [t] => some t
  | _ => none

theorem buildStackDrop_witness :
    buildStackDrop thresholdRule 1 [1, 2, 3] 0 = none := by
  unfold buildStackDrop
  rw [buildStackDropLoop, dif_neg (by omega), thresholdRule_decide_123]
  dsimp only
  rw [buildStackDropLoop, dif_pos (by omega)]
  simp [buildStackDropLoop]

/-- Fault 2 (open node dropped) falsifies the main open/finish equivalence statement. -/
theorem fault_drop_open_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (samples : List ℕ) (depth : ℕ),
        buildStackDrop rule maxDepth samples depth =
          some (buildRec rule maxDepth samples depth)) := by
  intro h
  have h0 := h thresholdRule 1 [1, 2, 3] 0
  rw [buildStackDrop_witness, buildRec_witness_1] at h0
  cases h0

/-- Faulty slot builder that forgets to push the right child slot, leaving a placeholder. -/
def buildSlotDropLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) (dummy : L)
    (tree : DTree L N) (pending : List (PendingSlot S)) : DTree L N :=
  match pending with
  | [] => tree
  | item :: rest =>
      if _h : maxDepth ≤ item.depth then
        buildSlotDropLoop rule maxDepth dummy
          (replaceAt tree item.path (.leaf (rule.makeLeaf item.samples))) rest
      else
        match rule.decide item.samples with
        | none =>
            buildSlotDropLoop rule maxDepth dummy
              (replaceAt tree item.path (.leaf (rule.makeLeaf item.samples))) rest
        | some (payload, leftS, _rightS) =>
            buildSlotDropLoop rule maxDepth dummy
              (replaceAt tree item.path (.node payload (.leaf dummy) (.leaf dummy)))
              (⟨item.path ++ [.left], leftS, item.depth + 1⟩ :: rest)
termination_by slotMeasure maxDepth pending
decreasing_by
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
    omega
  · simp only [slotMeasure]
    have hpos : 0 < 3 ^ (maxDepth - (item.depth + 1)) := Nat.pow_pos (by omega)
    have hlt := pow_three_slot_lt (maxDepth - (item.depth + 1)) (maxDepth - (item.depth + 1))
      (maxDepth - item.depth) (by omega) (by omega)
    omega

def buildSlotDrop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) (dummy : L)
    (samples : S) (depth : ℕ) : DTree L N :=
  buildSlotDropLoop rule maxDepth dummy (.leaf dummy) [⟨[], samples, depth⟩]

theorem buildSlotDrop_witness :
    buildSlotDrop thresholdRule 1 0 [1, 2, 3] 0 = .node 1 (.leaf 1) (.leaf 0) := by
  unfold buildSlotDrop
  rw [buildSlotDropLoop, dif_neg (by decide), thresholdRule_decide_123]
  dsimp only
  rw [buildSlotDropLoop, dif_pos (by decide)]
  rw [buildSlotDropLoop]
  rfl

/-- Fault 2 (open node dropped) also falsifies the Rust-exact slot equivalence statement. -/
theorem fault_slot_drop_open_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (dummy : ℕ)
        (samples : List ℕ) (depth : ℕ),
        buildSlotDrop rule maxDepth dummy samples depth =
          buildRec rule maxDepth samples depth) := by
  intro h
  have h0 := h thresholdRule 1 0 [1, 2, 3] 0
  rw [buildSlotDrop_witness, buildRec_witness_1] at h0
  cases h0

/-! ### Fault 3: A node finished before its children -/

/-- Faulty open/finish stack builder that schedules `finishNode` BEFORE its two children. -/
def buildStackEarlyLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (frames : List (StackFrame S N)) (built : List (DTree L N)) : List (DTree L N) :=
  match frames with
  | [] => built
  | .openNode samples depth :: rest =>
      if _h : maxDepth ≤ depth then
        buildStackEarlyLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
      else
        match rule.decide samples with
        | none =>
            buildStackEarlyLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
        | some (payload, leftS, rightS) =>
            buildStackEarlyLoop rule maxDepth
              (.finishNode payload :: .openNode leftS (depth + 1) ::
                .openNode rightS (depth + 1) :: rest)
              built
  | .finishNode payload :: rest =>
      match built with
      | right :: left :: bs =>
          buildStackEarlyLoop rule maxDepth rest (DTree.node payload left right :: bs)
      | _ => []
termination_by stackMeasure maxDepth frames
decreasing_by
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hlt := pow_three_children_lt (maxDepth - (depth + 1)) (maxDepth - (depth + 1))
      (maxDepth - depth) (by omega) (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    omega

def buildStackEarly {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) : Option (DTree L N) :=
  match buildStackEarlyLoop rule maxDepth [.openNode samples depth] [] with
  | [t] => some t
  | _ => none

theorem buildStackEarly_witness :
    buildStackEarly thresholdRule 1 [1, 2, 3] 0 = none := by
  unfold buildStackEarly
  rw [buildStackEarlyLoop, dif_neg (by omega), thresholdRule_decide_123]
  dsimp only
  simp [buildStackEarlyLoop]

/-- Fault 3 (node finished before its children) falsifies the open/finish statement. -/
theorem fault_finish_early_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (samples : List ℕ) (depth : ℕ),
        buildStackEarly rule maxDepth samples depth =
          some (buildRec rule maxDepth samples depth)) := by
  intro h
  have h0 := h thresholdRule 1 [1, 2, 3] 0
  rw [buildStackEarly_witness, buildRec_witness_1] at h0
  cases h0

/-- Faulty slot builder that finishes a splittable node prematurely as a leaf
    before expanding its children. -/
def buildSlotEarlyLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (tree : DTree L N) (pending : List (PendingSlot S)) : DTree L N :=
  match pending with
  | [] => tree
  | item :: rest =>
      buildSlotEarlyLoop rule maxDepth
        (replaceAt tree item.path (.leaf (rule.makeLeaf item.samples))) rest
termination_by slotMeasure maxDepth pending
decreasing_by
  simp only [slotMeasure]
  have hpos : 0 < 3 ^ (maxDepth - item.depth) := Nat.pow_pos (by omega)
  omega

def buildSlotEarly {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ) (dummy : L)
    (samples : S) (depth : ℕ) : DTree L N :=
  buildSlotEarlyLoop rule maxDepth (.leaf dummy) [⟨[], samples, depth⟩]

theorem buildSlotEarly_witness :
    buildSlotEarly thresholdRule 1 0 [1, 2, 3] 0 = .leaf 6 := by
  unfold buildSlotEarly
  rw [buildSlotEarlyLoop, buildSlotEarlyLoop]
  rfl

/-- Fault 3 (node finished before its children) also falsifies the slot statement. -/
theorem fault_slot_finish_early_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (dummy : ℕ)
        (samples : List ℕ) (depth : ℕ),
        buildSlotEarly rule maxDepth dummy samples depth =
          buildRec rule maxDepth samples depth) := by
  intro h
  have h0 := h thresholdRule 1 0 [1, 2, 3] 0
  rw [buildSlotEarly_witness, buildRec_witness_1] at h0
  cases h0

/-! ### Fault 4: The depth limit off by one (both +1 and -1 directions) -/

/-- Faulty builder checking `maxDepth < depth` (`depth > max_d`, off by +1). -/
def buildStackDepthOver {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) : Option (DTree L N) :=
  buildStack rule (maxDepth + 1) samples depth

/-- Fault 4a (depth limit off by +1: `depth > maxDepth`) falsifies the statement. -/
theorem fault_depth_over_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (samples : List ℕ) (depth : ℕ),
        buildStackDepthOver rule maxDepth samples depth =
          some (buildRec rule maxDepth samples depth)) := by
  intro h
  have h0 := h thresholdRule 0 [1, 2, 3] 0
  unfold buildStackDepthOver at h0
  rw [buildStack_eq_buildRec, buildRec_witness_1, buildRec_witness_0] at h0
  cases h0

/-- Faulty builder checking `maxDepth ≤ depth + 1` (stops one level early, off by -1). -/
def buildStackDepthUnderLoop {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (frames : List (StackFrame S N)) (built : List (DTree L N)) : List (DTree L N) :=
  match frames with
  | [] => built
  | .openNode samples depth :: rest =>
      if _h : maxDepth ≤ depth + 1 then
        buildStackDepthUnderLoop rule maxDepth rest (DTree.leaf (rule.makeLeaf samples) :: built)
      else
        match rule.decide samples with
        | none =>
            buildStackDepthUnderLoop rule maxDepth rest
              (DTree.leaf (rule.makeLeaf samples) :: built)
        | some (payload, leftS, rightS) =>
            buildStackDepthUnderLoop rule maxDepth
              (.openNode leftS (depth + 1) :: .openNode rightS (depth + 1) ::
                .finishNode payload :: rest)
              built
  | .finishNode payload :: rest =>
      match built with
      | right :: left :: bs =>
          buildStackDepthUnderLoop rule maxDepth rest (DTree.node payload left right :: bs)
      | _ => []
termination_by stackMeasure maxDepth frames
decreasing_by
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hpos : 0 < 3 ^ (maxDepth - depth + 1) := Nat.pow_pos (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    have hlt := pow_three_children_lt (maxDepth - (depth + 1)) (maxDepth - (depth + 1))
      (maxDepth - depth) (by omega) (by omega)
    omega
  · simp only [stackMeasure, frameWeight]
    omega

def buildStackDepthUnder {S L N : Type} (rule : SplitRule S L N) (maxDepth : ℕ)
    (samples : S) (depth : ℕ) : Option (DTree L N) :=
  match buildStackDepthUnderLoop rule maxDepth [.openNode samples depth] [] with
  | [t] => some t
  | _ => none

theorem buildStackDepthUnder_witness :
    buildStackDepthUnder thresholdRule 1 [1, 2, 3] 0 = some (.leaf 6) := by
  unfold buildStackDepthUnder
  rw [buildStackDepthUnderLoop, dif_pos (by omega), buildStackDepthUnderLoop]
  rfl

/-- Fault 4b (depth limit off by -1: `depth + 1 ≥ maxDepth`) falsifies the statement. -/
theorem fault_depth_under_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (samples : List ℕ) (depth : ℕ),
        buildStackDepthUnder rule maxDepth samples depth =
          some (buildRec rule maxDepth samples depth)) := by
  intro h
  have h0 := h thresholdRule 1 [1, 2, 3] 0
  rw [buildStackDepthUnder_witness, buildRec_witness_1] at h0
  cases h0

/-- Fault 4 (depth limit off by +1) also falsifies the Rust-exact slot builder. -/
theorem fault_slot_depth_over_refuted :
    ¬ (∀ (rule : SplitRule (List ℕ) ℕ ℕ) (maxDepth : ℕ) (dummy : ℕ)
        (samples : List ℕ) (depth : ℕ),
        buildSlot rule (maxDepth + 1) dummy samples depth =
          buildRec rule maxDepth samples depth) := by
  intro h
  have h0 := h thresholdRule 0 0 [1, 2, 3] 0
  rw [buildSlot_eq_buildRec, buildRec_witness_1, buildRec_witness_0] at h0
  cases h0

/-! ### Bonus Fault 5: Iterative drop skips a child subtree -/

/-- Faulty drop loop that pushes only the left child, leaking the right subtree. -/
def dropSkipRightLoop {L N : Type} (pending : List (DTree L N)) (visited : List (Sum L N)) :
    List (Sum L N) :=
  match pending with
  | [] => visited.reverse
  | .leaf v :: rest => dropSkipRightLoop rest (Sum.inl v :: visited)
  | .node p l _ :: rest => dropSkipRightLoop (l :: rest) (Sum.inr p :: visited)
termination_by pendingNodeCount pending
decreasing_by
  · simp [pendingNodeCount, nodeCount]
  · simp [pendingNodeCount, nodeCount]; omega

def dropVisitedSkipRight {L N : Type} : Option (DTree L N) → List (Sum L N)
  | none => []
  | some t => dropSkipRightLoop [t] []

theorem dropVisitedSkipRight_witness :
    dropVisitedSkipRight (some (DTree.node 1 (.leaf 1) (.leaf 5))) =
      [Sum.inr 1, Sum.inl 1] := by
  dsimp only [dropVisitedSkipRight]
  rw [dropSkipRightLoop, dropSkipRightLoop, dropSkipRightLoop]
  rfl

/-- Dropping a child in `drop_tree` falsifies the node-count completeness statement. -/
theorem fault_drop_skip_child_refuted :
    ¬ (∀ t : DTree ℕ ℕ, (dropVisitedSkipRight (some t)).length = nodeCount t) := by
  intro h
  have h0 := h (.node 1 (.leaf 1) (.leaf 5))
  rw [dropVisitedSkipRight_witness] at h0
  simp [nodeCount] at h0

end ProvableContracts.DecisionTreeStack
