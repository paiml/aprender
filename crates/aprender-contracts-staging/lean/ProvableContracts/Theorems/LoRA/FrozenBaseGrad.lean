import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Logic.Equiv.Defs
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# LoRA Frozen-Base Backward Pass and Optimizer Equivalence

Formalizes the training invariant for commit `51e0a43dfd`
(`crates/aprender-train/src/train/transformer_trainer/trainer.rs::freeze_base_weights`,
`autograd/backward.rs`, `autograd/tensor.rs::accumulate_grad`,
`autograd/ops/matmul.rs::MatmulNtBackward`, `autograd/ops/basic.rs::AddScaledBackward`,
`transformer/norm.rs::RMSNorm::forward_batched`,
`optim/clip.rs::clip_grad_norm_refs`, `optim/adamw.rs::AdamW::step_refs`).

When LoRA is active, `freeze_base_weights` sets `requires_grad = false` on all base
weights while preserving the existing `requires_grad` flags of trained norm weights
(and LoRA adapters `A, B` keep `requires_grad = true`).

## What is proved (for all graph sizes, tensor sizes, micro-batch counts, and LoRA shapes)
1. **Exact reverse-mode gradient characterization** (`frozen_base_grad_eq_adjoint`):
   For every active trained leaf `p`, the frozen-base backward pass produces the exact
   chain-rule adjoint `adjoint t g0 p` (including pre-existing accumulated gradient `g0 p`
   and all fan-out paths).
2. **Frozen vs. unfrozen gradient identity** (`frozen_base_grad_eq_unfrozen`):
   Every trained leaf receives the exact same gradient with frozen base weights as when
   base weights also computed gradients, and `freeze_base_weights` never enables a norm
   that was already frozen (`freezeReq_preserves_frozen_leaf`).
3. **Mixed frozen/active intermediate ops** (`mixed_input_op_propagates_grad`):
   Operations with one frozen input and one active/trained input remain active via
   logical OR (`||`), propagating the exact gradient to the active input while leaving
   the frozen input untouched.
4. **Multi-batch gradient accumulation** (`frozen_base_multi_batch_accum_eq_sum`,
   `frozen_base_multi_batch_accum_eq_unfrozen`):
   Across `K` micro-batches, every trained parameter accumulates
   `g0 p + ∑ b, batchGrad b p`, matching the unfrozen-base run identically.
5. **Optimizer update identity** (`frozen_base_opt_step_eq_unfrozen`,
   `frozen_base_opt_step_preserves_base_weights`):
   Per-param scaling (LoRA+), global-norm clipping, and AdamW over trained parameters
   produce the exact same updated weights and moments `(m, v)`, leaving frozen base
   weights untouched.
6. **Closed-form LoRA projection and exact directional derivatives**
   (`adapter_proj_frozen_base_grad_A/B/X`, `adapter_proj_frozen_base_matches_unfrozen`,
   `lora_proj_grad_A/B/X_directional_deriv`):
   Instantiates the general tape for `Y = X @ W^T + s * ((X @ A^T) @ B^T)` for all
   `(seq, dIn, dOut, rank)` and proves the frozen-base gradients match the exact
   directional derivatives of `loraProjFwd` with respect to `A`, `B`, and `X`.
7. **Planted-fault refutations** (`fault_*_refutes_spec`):
   Proves `¬ FrozenBaseGradSpec` for every planted fault:
   - Fault 1a/1b: a trained weight gets no gradient (freeze bug OR dropped gradient write).
   - Fault 2: an operation is skipped because one of its inputs is frozen (`&&` vs `||`).
   - Fault 3a/3b: an old gradient is dropped instead of added to (accumulation & fan-out).

## Modeling scope
This module proves identities over exact real numbers `ℝ`. IEEE-754 `f32` rounding and
correspondence with the Rust implementation are witnessed by Rust tests
(`test_ent_lora_002_frozen_base_trains_bit_identically`), not proved here.
-/

open Finset

namespace ProvableContracts.LoRAFrozenBase

/-! ## Core autograd tape and engine model -/

/-- Gradient buffer assigning a finite real vector of length `dim v` to each node `v`. -/
abbrev GradMap {N : ℕ} (dim : Fin N → ℕ) := (v : Fin N) → Fin (dim v) → ℝ

/-- Zero gradient buffer on all nodes. -/
def zeroGrad {N : ℕ} {dim : Fin N → ℕ} : GradMap dim :=
  fun _ _ => 0

/-- One incoming input edge of op node `dst` on a topologically ordered tape:
    `src` is strictly earlier than `dst` (matching `Tensor::born` / `numbered(op)`),
    and `vjp` is the local vector-Jacobian pullback `(∂op/∂src)^T`. -/
structure TapeEdge {N : ℕ} (dim : Fin N → ℕ) (dst : Fin N) where
  src : Fin N
  src_lt : src.val < dst.val
  vjp : (Fin (dim dst) → ℝ) → (Fin (dim src) → ℝ)

/-- Topologically ordered autograd DAG tape of `N` nodes with arbitrary per-node sizes.
    A leaf tensor has `edges i = []`; an operation node has non-empty `edges i`. -/
structure GradTape {N : ℕ} (dim : Fin N → ℕ) where
  edges : (i : Fin N) → List (TapeEdge dim i)

/-- Parameterized backward engine capturing the three algorithmic choices under test:
    - `freezeKeep isTrained origReq`: leaf `requires_grad` after `freeze_base_weights`
    - `opNeedsGrad inputFlags`: whether an op with given input flags records a backward op
    - `accum oldGrad newContrib`: how `Tensor::accumulate_grad` combines gradients -/
structure GradEngine where
  freezeKeep : Bool → Bool → Bool
  opNeedsGrad : List Bool → Bool
  accum : ℝ → ℝ → ℝ

/-- Faithful model of the Rust implementation (`trainer.rs:66`, `ops/*.rs`, `tensor.rs:82`). -/
def realEngine : GradEngine where
  freezeKeep := fun isTrained origReq => isTrained && origReq
  opNeedsGrad := fun flags => flags.any id
  accum := fun old contrib => old + contrib

/-- Planted fault 1a: `freeze_base_weights` freezes trained weights too. -/
def faultFreezeTrainedEngine : GradEngine where
  freezeKeep := fun _ _ => false
  opNeedsGrad := fun flags => flags.any id
  accum := fun old contrib => old + contrib

/-- Planted fault 1b: backward pass drops new gradient contributions on trained weights
    (affects both frozen and unfrozen passes equally). -/
def faultDropNewGradEngine : GradEngine where
  freezeKeep := fun isTrained origReq => isTrained && origReq
  opNeedsGrad := fun flags => flags.any id
  accum := fun old _ => old

/-- Planted fault 2: an op is skipped unless ALL inputs require grad (`&&` vs `||`). -/
def faultSkipMixedOpEngine : GradEngine where
  freezeKeep := fun isTrained origReq => isTrained && origReq
  opNeedsGrad := fun flags => flags.all id
  accum := fun old contrib => old + contrib

/-- Planted fault 3: `accumulate_grad` overwrites instead of adding (`g_old` dropped). -/
def faultDropOldGradEngine : GradEngine where
  freezeKeep := fun isTrained origReq => isTrained && origReq
  opNeedsGrad := fun flags => flags.any id
  accum := fun _ contrib => contrib

/-! ## Forward `requires_grad` propagation -/

/-- Leaf `requires_grad` map produced by freezing base weights under `eng`. -/
def freezeReq (eng : GradEngine) {N : ℕ}
    (isTrained origReq : Fin N → Bool) : Fin N → Bool :=
  fun i => eng.freezeKeep (isTrained i) (origReq i)

private lemma attach_map_eq {α β : Type*} (l : List α) (f : α → β) :
    l.attach.map (fun x => f x.1) = l.map f := by
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp

/-- Recursive forward evaluation of `requires_grad` along the topological order. -/
def reqFlagAux (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) : (k : ℕ) → k < N → Bool
  | k, hk =>
    match t.edges ⟨k, hk⟩ with
    | [] => leafReq ⟨k, hk⟩
    | e :: es =>
      eng.opNeedsGrad
        ((e :: es).attach.map fun ⟨e', _⟩ =>
          reqFlagAux eng t leafReq e'.src.val (Nat.lt_trans e'.src_lt hk))
termination_by k => k
decreasing_by
  exact e'.src_lt

/-- Node-level `requires_grad` flag computed in forward topological order. -/
def reqFlag (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) (i : Fin N) : Bool :=
  reqFlagAux eng t leafReq i.val i.isLt

lemma reqFlag_leaf (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) {i : Fin N} (h : t.edges i = []) :
    reqFlag eng t leafReq i = leafReq i := by
  rcases i with ⟨k, hk⟩
  unfold reqFlag
  rw [reqFlagAux]
  simp [h]

lemma reqFlag_cons (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) {i : Fin N}
    {e : TapeEdge dim i} {es : List (TapeEdge dim i)}
    (h : t.edges i = e :: es) :
    reqFlag eng t leafReq i =
      eng.opNeedsGrad ((e :: es).map fun e' => reqFlag eng t leafReq e'.src) := by
  rcases i with ⟨k, hk⟩
  unfold reqFlag
  rw [reqFlagAux]
  simp only [h]
  congr 1
  exact attach_map_eq (e :: es) (fun e' => reqFlagAux eng t leafReq e'.src.val e'.src.isLt)

/-- `freeze_base_weights` never turns on `requires_grad` for a norm weight that was
    already frozen (`origReq p = false`). -/
theorem freezeReq_preserves_frozen_leaf {N : ℕ} (isTrained origReq : Fin N → Bool)
    (p : Fin N) (h : origReq p = false) :
    freezeReq realEngine isTrained origReq p = false := by
  simp [freezeReq, realEngine, h]

/-- Under logical-OR propagation (`realEngine`), any operation having at least one
    active/trained input is itself active (`requires_grad = true`). -/
theorem reqFlag_upward_closed {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) {i : Fin N} {e : TapeEdge dim i}
    (he : e ∈ t.edges i) (hsrc : reqFlag realEngine t leafReq e.src = true) :
    reqFlag realEngine t leafReq i = true := by
  cases h : t.edges i with
  | nil => simp [h] at he
  | cons e0 es =>
    rw [reqFlag_cons realEngine t leafReq h]
    simp only [realEngine, List.any_eq_true, List.mem_map, id_eq]
    rw [h] at he
    exact ⟨true, ⟨e, he, hsrc⟩, rfl⟩

/-- Monotonicity of `reqFlag` under `realEngine`: adding `requires_grad` to base weights
    never turns off `requires_grad` on any node. -/
theorem reqFlag_mono {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (r1 r2 : Fin N → Bool) (hle : ∀ j, r1 j = true → r2 j = true) :
    ∀ i : Fin N, reqFlag realEngine t r1 i = true → reqFlag realEngine t r2 i = true := by
  intro i
  suffices ∀ (k : ℕ) (hk : k < N),
      reqFlag realEngine t r1 ⟨k, hk⟩ = true → reqFlag realEngine t r2 ⟨k, hk⟩ = true from
    this i.val i.isLt
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro hk h1
    cases he : t.edges ⟨k, hk⟩ with
    | nil =>
      rw [reqFlag_leaf realEngine t r1 he] at h1
      rw [reqFlag_leaf realEngine t r2 he]
      exact hle ⟨k, hk⟩ h1
    | cons e0 es =>
      rw [reqFlag_cons realEngine t r1 he] at h1
      rw [reqFlag_cons realEngine t r2 he]
      simp only [realEngine, List.any_eq_true, List.mem_map, id_eq] at h1 ⊢
      rcases h1 with ⟨_, ⟨e, hmem, rfl⟩, hsrc⟩
      exact ⟨true, ⟨e, hmem, ih e.src.val e.src_lt e.src.isLt hsrc⟩, rfl⟩

/-! ## Backward pass execution and exact reverse-mode adjoint -/

/-- Contribution of edge `e` (from op `i` to `e.src`) evaluated at node `v`,
    equal to `e.vjp gi` when `e.src = v` and `0` otherwise. -/
def edgeContrib {N : ℕ} {dim : Fin N → ℕ} {i : Fin N}
    (e : TapeEdge dim i) (gi : Fin (dim i) → ℝ) (v : Fin N) : Fin (dim v) → ℝ :=
  if h : e.src = v then h ▸ e.vjp gi else fun _ => 0

lemma edgeContrib_self {N : ℕ} {dim : Fin N → ℕ} {i : Fin N}
    (e : TapeEdge dim i) (gi : Fin (dim i) → ℝ) :
    edgeContrib e gi e.src = e.vjp gi := by
  simp [edgeContrib]

lemma edgeContrib_ne {N : ℕ} {dim : Fin N → ℕ} {i : Fin N}
    (e : TapeEdge dim i) (gi : Fin (dim i) → ℝ) {v : Fin N} (hv : e.src ≠ v) :
    edgeContrib e gi v = fun _ => 0 := by
  simp [edgeContrib, hv]

private lemma list_sum_eq_zero {α : Type*} (l : List α) (f : α → ℝ)
    (h : ∀ x ∈ l, f x = 0) : (l.map f).sum = 0 := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, h x (List.mem_cons.mpr (Or.inl rfl)), zero_add]
    exact ih (fun y hy => h y (List.mem_cons.mpr (Or.inr hy)))

/-- Accumulate a single edge's VJP into `e.src` iff `req e.src = true`
    (skipping computation when `req e.src = false`). -/
def applyEdge (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} {i : Fin N}
    (req : Fin N → Bool) (gi : Fin (dim i) → ℝ)
    (g : GradMap dim) (e : TapeEdge dim i) : GradMap dim :=
  if req e.src then
    fun v c =>
      if h : e.src = v then
        eng.accum (g v c) ((h ▸ e.vjp gi) c)
      else
        g v c
  else
    g

/-- Backward step for op node `i`: skipped when `req i = false`, otherwise folds
    `applyEdge` over every input edge of `i`. -/
def stepNode (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (req : Fin N → Bool) (i : Fin N) (g : GradMap dim) : GradMap dim :=
  if req i then
    (t.edges i).foldl (applyEdge eng req (g i)) g
  else
    g

/-- Structural reverse-topological backward pass running nodes `N - 1` down to `N - k`
    (for `k ≤ N`), matching `BTreeMap::pop_last` in `autograd/backward.rs`. -/
def runSteps (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (req : Fin N → Bool) (g0 : GradMap dim) : (k : ℕ) → k ≤ N → GradMap dim
  | 0, _ => g0
  | k + 1, hk =>
    stepNode eng t req ⟨N - (k + 1), by omega⟩ (runSteps eng t req g0 k (by omega))

/-- Full backward pass on tape `t` with leaf `requires_grad` flags `leafReq` and
    pre-existing gradient buffer `g0`. -/
def runBackward (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) (g0 : GradMap dim) : GradMap dim :=
  runSteps eng t (reqFlag eng t leafReq) g0 N (le_refl N)

/-- Exact mathematical reverse-mode chain-rule adjoint defined independently of
    `requires_grad` flags, by downward recursion on `N - 1 - v.val`. -/
noncomputable def adjointAux {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (g0 : GradMap dim) : (d : ℕ) → (v : Fin N) → N - 1 - v.val = d → Fin (dim v) → ℝ
  | _d, v, _hd, c =>
    g0 v c +
      ∑ i : Fin N,
        if _hvi : v.val < i.val then
          ((t.edges i).map fun e =>
            edgeContrib e (adjointAux t g0 (N - 1 - i.val) i rfl) v c).sum
        else
          0
termination_by _d => _d
decreasing_by
  have := i.isLt
  have := v.isLt
  omega

/-- Exact reverse-mode adjoint vector at node `v` for tape `t` and initial buffer `g0`. -/
noncomputable def adjoint {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (g0 : GradMap dim) (v : Fin N) : Fin (dim v) → ℝ :=
  adjointAux t g0 (N - 1 - v.val) v rfl

private lemma list_sum_edgeContrib_zero_of_le {N : ℕ} {dim : Fin N → ℕ}
    {i v : Fin N} (hvi : ¬ v.val < i.val) (es : List (TapeEdge dim i))
    (gi : Fin (dim i) → ℝ) (c : Fin (dim v)) :
    (es.map fun e => edgeContrib e gi v c).sum = 0 := by
  apply list_sum_eq_zero
  intro e _
  have hne : e.src ≠ v := by
    intro heq
    have hlt := e.src_lt
    rw [heq] at hlt
    exact hvi hlt
  simp [edgeContrib_ne e gi hne]

/-- Unfolding identity for the exact reverse-mode adjoint: `g0 v` plus the sum of
    pullbacks along every incoming edge from every downstream op `i`. -/
theorem adjoint_eq {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (g0 : GradMap dim) (v : Fin N) (c : Fin (dim v)) :
    adjoint t g0 v c =
      g0 v c + ∑ i : Fin N, ((t.edges i).map fun e => edgeContrib e (adjoint t g0 i) v c).sum := by
  unfold adjoint
  conv_lhs => rw [adjointAux]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  split_ifs with hvi
  · rfl
  · exact (list_sum_edgeContrib_zero_of_le hvi (t.edges i) _ c).symm

/-! ## Soundness of `realEngine`: exact adjoint, frozen invariance, and mixed ops -/

private lemma applyEdge_eq_of_not_req (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ}
    {i : Fin N} (req : Fin N → Bool) (gi : Fin (dim i) → ℝ) (g : GradMap dim)
    (e : TapeEdge dim i) {v : Fin N} (hv : req v = false) (c : Fin (dim v)) :
    applyEdge eng req gi g e v c = g v c := by
  by_cases hreq : req e.src
  · simp only [applyEdge, hreq, ↓reduceIte]
    split_ifs with h
    · subst h
      simp [hreq] at hv
    · rfl
  · simp [applyEdge, hreq]

private lemma foldl_applyEdge_eq_of_not_req (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ}
    {i : Fin N} (req : Fin N → Bool) (gi : Fin (dim i) → ℝ) (es : List (TapeEdge dim i))
    (g : GradMap dim) {v : Fin N} (hv : req v = false) (c : Fin (dim v)) :
    (es.foldl (applyEdge eng req gi) g) v c = g v c := by
  induction es generalizing g with
  | nil => rfl
  | cons e rest ih =>
    simp only [List.foldl_cons]
    rw [ih, applyEdge_eq_of_not_req eng req gi g e hv c]

private lemma runSteps_eq_init_of_not_req (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ}
    (t : GradTape dim) (req : Fin N → Bool) (g0 : GradMap dim)
    {v : Fin N} (hv : req v = false) (c : Fin (dim v)) :
    ∀ (k : ℕ) (hk : k ≤ N), runSteps eng t req g0 k hk v c = g0 v c := by
  intro k
  induction k with
  | zero =>
    intro _
    rfl
  | succ k ih =>
    intro hk
    simp only [runSteps, stepNode]
    split_ifs
    · rw [foldl_applyEdge_eq_of_not_req eng req _ _ _ hv c]
      exact ih (by omega)
    · exact ih (by omega)

/-- Any node with `reqFlag = false` is never written to during `runBackward`. -/
theorem runBackward_eq_init_of_not_req (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ}
    (t : GradTape dim) (leafReq : Fin N → Bool) (g0 : GradMap dim)
    {v : Fin N} (hv : reqFlag eng t leafReq v = false) :
    runBackward eng t leafReq g0 v = g0 v := by
  funext c
  exact runSteps_eq_init_of_not_req eng t (reqFlag eng t leafReq) g0 hv c N (le_refl N)

private lemma applyEdge_real_of_req {N : ℕ} {dim : Fin N → ℕ} {i : Fin N}
    (req : Fin N → Bool) (gi : Fin (dim i) → ℝ) (g : GradMap dim)
    (e : TapeEdge dim i) {v : Fin N} (hv : req v = true) (c : Fin (dim v)) :
    applyEdge realEngine req gi g e v c = g v c + edgeContrib e gi v c := by
  by_cases h : e.src = v
  · subst h
    simp [applyEdge, edgeContrib, realEngine, hv]
  · by_cases hreq : req e.src <;> simp [applyEdge, edgeContrib, h, hreq]

private lemma foldl_applyEdge_real_of_req {N : ℕ} {dim : Fin N → ℕ} {i : Fin N}
    (req : Fin N → Bool) (gi : Fin (dim i) → ℝ) (es : List (TapeEdge dim i))
    (g : GradMap dim) {v : Fin N} (hv : req v = true) (c : Fin (dim v)) :
    (es.foldl (applyEdge realEngine req gi) g) v c =
      g v c + (es.map fun e => edgeContrib e gi v c).sum := by
  induction es generalizing g with
  | nil => simp
  | cons e rest ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    rw [ih, applyEdge_real_of_req req gi g e hv c]
    ring

private lemma sum_ge_split {N : ℕ} (m : ℕ) (hlt : m < N) (f : Fin N → ℝ) :
    (∑ i : Fin N, if m ≤ i.val then f i else 0) =
      (∑ i : Fin N, if m + 1 ≤ i.val then f i else 0) + f ⟨m, hlt⟩ := by
  have hsingle : f ⟨m, hlt⟩ = ∑ i : Fin N, if i = ⟨m, hlt⟩ then f i else 0 := by
    simp
  rw [hsingle, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases heq : i = ⟨m, hlt⟩
  · subst heq
    simp
  · have hne : i.val ≠ m := fun h => heq (Fin.ext h)
    by_cases hle : m ≤ i.val
    · have hle1 : m + 1 ≤ i.val := by omega
      simp [heq, hle, hle1]
    · have hle1 : ¬ m + 1 ≤ i.val := by omega
      simp [heq, hle, hle1]

private lemma runSteps_real_invariant {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) (g0 : GradMap dim) :
    ∀ (k : ℕ) (hk : k ≤ N) (v : Fin N),
      reqFlag realEngine t leafReq v = true → ∀ (c : Fin (dim v)),
        runSteps realEngine t (reqFlag realEngine t leafReq) g0 k hk v c =
          g0 v c +
            ∑ i : Fin N,
              if N - k ≤ i.val then
                ((t.edges i).map fun e => edgeContrib e (adjoint t g0 i) v c).sum
              else
                0 := by
  intro k
  induction k with
  | zero =>
    intro _ v _ c
    have hzero : ∀ i : Fin N, ¬ N ≤ i.val := fun i => Nat.not_le.mpr i.isLt
    simp [runSteps, hzero]
  | succ k ih =>
    intro hk v hv c
    have hlt : N - (k + 1) < N := by omega
    have hplus : N - (k + 1) + 1 = N - k := by omega
    simp only [runSteps, stepNode]
    rw [sum_ge_split (N - (k + 1)) hlt, hplus]
    by_cases hreqj : reqFlag realEngine t leafReq ⟨N - (k + 1), hlt⟩ = true
    · have hj_eq :
          runSteps realEngine t (reqFlag realEngine t leafReq) g0 k (by omega) ⟨N - (k + 1), hlt⟩ =
            adjoint t g0 ⟨N - (k + 1), hlt⟩ := by
        funext cj
        rw [ih (by omega) ⟨N - (k + 1), hlt⟩ hreqj cj, adjoint_eq]
        congr 1
        apply Finset.sum_congr rfl
        intro i _
        split_ifs with hmi
        · rfl
        · exact (list_sum_edgeContrib_zero_of_le (show ¬ N - (k + 1) < i.val by omega)
            (t.edges i) _ cj).symm
      simp only [hreqj, ↓reduceIte]
      rw [foldl_applyEdge_real_of_req _ _ _ _ hv c]
      rw [ih (by omega) v hv c, hj_eq]
      ring
    · have hreqj_f : reqFlag realEngine t leafReq ⟨N - (k + 1), hlt⟩ = false :=
        Bool.eq_false_iff.mpr hreqj
      simp only [hreqj_f, Bool.false_eq_true, ↓reduceIte]
      have hzero_j :
          ((t.edges ⟨N - (k + 1), hlt⟩).map fun e =>
            edgeContrib e (adjoint t g0 ⟨N - (k + 1), hlt⟩) v c).sum = 0 := by
        apply list_sum_eq_zero
        intro e he
        have hne : e.src ≠ v := by
          intro heq
          rw [← heq] at hv
          exact hreqj (reqFlag_upward_closed t leafReq he hv)
        simp [edgeContrib_ne e _ hne]
      rw [ih (by omega) v hv c, hzero_j, add_zero]

/-- Core theorem: under `realEngine`, every node with `reqFlag = true` receives the
    exact reverse-mode chain-rule adjoint `adjoint t g0 v`. -/
theorem runBackward_eq_adjoint_of_req {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (leafReq : Fin N → Bool) (g0 : GradMap dim)
    {v : Fin N} (hv : reqFlag realEngine t leafReq v = true) :
    runBackward realEngine t leafReq g0 v = adjoint t g0 v := by
  funext c
  have h := runSteps_real_invariant t leafReq g0 N (le_refl N) v hv c
  rw [runBackward, h, adjoint_eq]
  simp

/-- Every active trained leaf receives the exact reverse-mode adjoint in LoRA frozen-base mode. -/
theorem frozen_base_grad_eq_adjoint {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isTrained origReq : Fin N → Bool) (g0 : GradMap dim) (p : Fin N)
    (hleaf : t.edges p = []) (htr : isTrained p = true) (hreq : origReq p = true) :
    runBackward realEngine t (freezeReq realEngine isTrained origReq) g0 p = adjoint t g0 p := by
  apply runBackward_eq_adjoint_of_req
  rw [reqFlag_leaf realEngine t _ hleaf]
  simp [freezeReq, realEngine, htr, hreq]

/-- Every trained leaf (active or pre-frozen) receives the exact same gradient in LoRA
    frozen-base mode as in unfrozen-base mode. -/
theorem frozen_base_grad_eq_unfrozen {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isTrained origReq : Fin N → Bool) (g0 : GradMap dim) (p : Fin N)
    (hleaf : t.edges p = []) (htr : isTrained p = true) :
    runBackward realEngine t (freezeReq realEngine isTrained origReq) g0 p =
      runBackward realEngine t origReq g0 p := by
  cases hreq : origReq p with
  | true =>
    rw [frozen_base_grad_eq_adjoint t isTrained origReq g0 p hleaf htr hreq]
    symm
    apply runBackward_eq_adjoint_of_req
    rw [reqFlag_leaf realEngine t origReq hleaf]
    exact hreq
  | false =>
    have hf1 : reqFlag realEngine t (freezeReq realEngine isTrained origReq) p = false := by
      rw [reqFlag_leaf realEngine t _ hleaf]
      simp [freezeReq, realEngine, hreq]
    have hf2 : reqFlag realEngine t origReq p = false := by
      rw [reqFlag_leaf realEngine t origReq hleaf]
      exact hreq
    rw [runBackward_eq_init_of_not_req realEngine t _ g0 hf1]
    rw [runBackward_eq_init_of_not_req realEngine t _ g0 hf2]

/-- Every non-trained leaf (frozen base weight) retains its pre-pass gradient untouched. -/
theorem frozen_base_untrained_untouched {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isTrained origReq : Fin N → Bool) (g0 : GradMap dim) (q : Fin N)
    (hleaf : t.edges q = []) (hfr : isTrained q = false) :
    runBackward realEngine t (freezeReq realEngine isTrained origReq) g0 q = g0 q := by
  apply runBackward_eq_init_of_not_req
  rw [reqFlag_leaf realEngine t _ hleaf]
  simp [freezeReq, realEngine, hfr]

/-- Intermediate operations with one active/trained input `u` and one frozen input `w`
    remain active (`reqFlag = true`), propagate the exact adjoint to `u` (matching the
    unfrozen pass), and leave `w` untouched at `g0 w`. -/
theorem mixed_input_op_propagates_grad {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isTrained origReq : Fin N → Bool) (g0 : GradMap dim)
    (op : Fin N) (eAct eFrz : TapeEdge dim op)
    (hActMem : eAct ∈ t.edges op) (_hFrzMem : eFrz ∈ t.edges op)
    (hActReq : reqFlag realEngine t (freezeReq realEngine isTrained origReq) eAct.src = true)
    (hFrzReq : reqFlag realEngine t (freezeReq realEngine isTrained origReq) eFrz.src = false) :
    reqFlag realEngine t (freezeReq realEngine isTrained origReq) op = true ∧
    runBackward realEngine t (freezeReq realEngine isTrained origReq) g0 eAct.src =
      adjoint t g0 eAct.src ∧
    runBackward realEngine t (freezeReq realEngine isTrained origReq) g0 eAct.src =
      runBackward realEngine t origReq g0 eAct.src ∧
    runBackward realEngine t (freezeReq realEngine isTrained origReq) g0 eFrz.src =
      g0 eFrz.src := by
  have hop : reqFlag realEngine t (freezeReq realEngine isTrained origReq) op = true :=
    reqFlag_upward_closed t _ hActMem hActReq
  have hActUnf : reqFlag realEngine t origReq eAct.src = true := by
    apply reqFlag_mono t (freezeReq realEngine isTrained origReq) origReq
    · intro j hj
      simp only [freezeReq, realEngine, Bool.and_eq_true] at hj
      exact hj.2
    · exact hActReq
  refine ⟨hop, ?_, ?_, ?_⟩
  · exact runBackward_eq_adjoint_of_req t _ g0 hActReq
  · rw [runBackward_eq_adjoint_of_req t _ g0 hActReq,
        runBackward_eq_adjoint_of_req t origReq g0 hActUnf]
  · exact runBackward_eq_init_of_not_req realEngine t _ g0 hFrzReq

/-! ## Multi-batch gradient accumulation (`accumulation_steps` batches) -/

/-- Build the initial gradient map for a micro-batch: retain accumulated parameter
    gradients on parameter leaves (`isParam i = true`), and place fresh loss/activation
    seeds on non-parameter nodes (`isParam i = false`). -/
def batchInitGrad {N : ℕ} {dim : Fin N → ℕ}
    (isParam : Fin N → Bool) (paramGrad seed : GradMap dim) : GradMap dim :=
  fun i c => if isParam i then paramGrad i c else seed i c

private lemma adjoint_nonparam_indep {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isParam : Fin N → Bool) (hParamLeaf : ∀ i, isParam i = true → t.edges i = [])
    (paramGrad seed : GradMap dim) :
    ∀ (d : ℕ) (v : Fin N), N - 1 - v.val = d → isParam v = false →
      adjoint t (batchInitGrad isParam paramGrad seed) v =
        adjoint t (batchInitGrad isParam zeroGrad seed) v := by
  intro d
  induction d using Nat.strong_induction_on with
  | h d ih =>
    intro v hd hv
    funext c
    rw [adjoint_eq, adjoint_eq]
    simp only [batchInitGrad, hv, Bool.false_eq_true, ↓reduceIte]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    cases he : t.edges i with
    | nil => simp
    | cons e0 es =>
      have hip : isParam i = false := by
        cases h : isParam i with
        | false => rfl
        | true =>
          have hnil := hParamLeaf i h
          rw [hnil] at he
          cases he
      by_cases hvi : v.val < i.val
      · have hiLt := i.isLt
        have hvLt := v.isLt
        have hlt : N - 1 - i.val < d := by omega
        have heqi := ih (N - 1 - i.val) hlt i rfl hip
        rw [← he, heqi]
      · rw [← he, list_sum_edgeContrib_zero_of_le hvi, list_sum_edgeContrib_zero_of_le hvi]

/-- A single micro-batch adds its fresh adjoint to any pre-existing gradient on a
    parameter leaf: `adjoint(batchInitGrad paramGrad seed) p = paramGrad p + freshAdjoint p`. -/
theorem adjoint_param_accum_eq {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isParam : Fin N → Bool) (hParamLeaf : ∀ i, isParam i = true → t.edges i = [])
    (paramGrad seed : GradMap dim) (p : Fin N) (hp : isParam p = true) (c : Fin (dim p)) :
    adjoint t (batchInitGrad isParam paramGrad seed) p c =
      paramGrad p c + adjoint t (batchInitGrad isParam zeroGrad seed) p c := by
  rw [adjoint_eq, adjoint_eq]
  simp only [batchInitGrad, hp, ↓reduceIte, zeroGrad, zero_add]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  cases he : t.edges i with
  | nil => simp
  | cons e0 es =>
    have hip : isParam i = false := by
      cases h : isParam i with
      | false => rfl
      | true =>
        have hnil := hParamLeaf i h
        rw [hnil] at he
        cases he
    rw [← he, adjoint_nonparam_indep t isParam hParamLeaf paramGrad seed (N - 1 - i.val) i rfl hip]

/-- Run `K` micro-batches sequentially, accumulating gradients on parameter leaves
    (modeling `train_batch` over `accumulation_steps = K`). -/
def runAccumBatches (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ}
    (isParam leafReq : Fin N → Bool) (g0 : GradMap dim) :
    (K : ℕ) → (Fin K → GradTape dim) → (Fin K → GradMap dim) → GradMap dim
  | 0, _, _ => g0
  | K + 1, tapes, seeds =>
    runBackward eng (tapes (Fin.last K)) leafReq
      (batchInitGrad isParam
        (runAccumBatches eng isParam leafReq g0 K
          (fun b => tapes b.castSucc) (fun b => seeds b.castSucc))
        (seeds (Fin.last K)))

/-- Across `K` micro-batches in frozen-base mode, every active trained parameter accumulates
    exactly `g0 p + ∑ b, batchAdjoint b p`. -/
theorem frozen_base_multi_batch_accum_eq_sum {N : ℕ} {dim : Fin N → ℕ}
    (isParam isTrained origReq : Fin N → Bool) (g0 : GradMap dim) (K : ℕ)
    (tapes : Fin K → GradTape dim) (seeds : Fin K → GradMap dim)
    (hParamLeaf : ∀ b i, isParam i = true → (tapes b).edges i = [])
    (p : Fin N) (hp : isParam p = true) (htr : isTrained p = true) (hreq : origReq p = true)
    (c : Fin (dim p)) :
    runAccumBatches realEngine isParam (freezeReq realEngine isTrained origReq) g0 K tapes seeds p c
      = g0 p c + ∑ b : Fin K, adjoint (tapes b) (batchInitGrad isParam zeroGrad (seeds b)) p c := by
  induction K with
  | zero => simp [runAccumBatches]
  | succ K ih =>
    simp only [runAccumBatches]
    rw [frozen_base_grad_eq_adjoint (tapes (Fin.last K)) isTrained origReq _ p
        (hParamLeaf (Fin.last K) p hp) htr hreq]
    rw [adjoint_param_accum_eq (tapes (Fin.last K)) isParam (hParamLeaf (Fin.last K)) _ _ p hp c]
    rw [ih (fun b => tapes b.castSucc) (fun b => seeds b.castSucc)
        (fun b => hParamLeaf b.castSucc)]
    rw [Fin.sum_univ_castSucc]
    ring

/-- Across `K` micro-batches, every trained parameter accumulates the exact same gradient
    in frozen-base LoRA mode as in unfrozen-base mode. -/
theorem frozen_base_multi_batch_accum_eq_unfrozen {N : ℕ} {dim : Fin N → ℕ}
    (isParam isTrained origReq : Fin N → Bool) (g0 : GradMap dim) (K : ℕ)
    (tapes : Fin K → GradTape dim) (seeds : Fin K → GradMap dim)
    (hParamLeaf : ∀ b i, isParam i = true → (tapes b).edges i = [])
    (p : Fin N) (hp : isParam p = true) (htr : isTrained p = true) :
    runAccumBatches realEngine isParam (freezeReq realEngine isTrained origReq) g0 K tapes seeds p =
      runAccumBatches realEngine isParam origReq g0 K tapes seeds p := by
  induction K with
  | zero => rfl
  | succ K ih =>
    simp only [runAccumBatches]
    have hprev := ih (fun b => tapes b.castSucc) (fun b => seeds b.castSucc)
      (fun b => hParamLeaf b.castSucc)
    have hstep_eq :
        runBackward realEngine (tapes (Fin.last K)) (freezeReq realEngine isTrained origReq)
          (batchInitGrad isParam
            (runAccumBatches realEngine isParam (freezeReq realEngine isTrained origReq) g0 K
              (fun b => tapes b.castSucc) (fun b => seeds b.castSucc))
            (seeds (Fin.last K))) p =
        runBackward realEngine (tapes (Fin.last K)) origReq
          (batchInitGrad isParam
            (runAccumBatches realEngine isParam (freezeReq realEngine isTrained origReq) g0 K
              (fun b => tapes b.castSucc) (fun b => seeds b.castSucc))
            (seeds (Fin.last K))) p :=
      frozen_base_grad_eq_unfrozen (tapes (Fin.last K)) isTrained origReq _ p
        (hParamLeaf (Fin.last K) p hp) htr
    rw [hstep_eq]
    cases hreq : origReq p with
    | true =>
      have hact : reqFlag realEngine (tapes (Fin.last K)) origReq p = true := by
        rw [reqFlag_leaf realEngine _ origReq (hParamLeaf (Fin.last K) p hp)]
        exact hreq
      rw [runBackward_eq_adjoint_of_req _ origReq _ hact,
          runBackward_eq_adjoint_of_req _ origReq _ hact]
      funext c
      have hL := adjoint_param_accum_eq (tapes (Fin.last K)) isParam (hParamLeaf (Fin.last K))
        (runAccumBatches realEngine isParam (freezeReq realEngine isTrained origReq) g0 K
          (fun b => tapes b.castSucc) (fun b => seeds b.castSucc))
        (seeds (Fin.last K)) p hp c
      have hR := adjoint_param_accum_eq (tapes (Fin.last K)) isParam (hParamLeaf (Fin.last K))
        (runAccumBatches realEngine isParam origReq g0 K
          (fun b => tapes b.castSucc) (fun b => seeds b.castSucc))
        (seeds (Fin.last K)) p hp c
      rw [hL, hR, hprev]
    | false =>
      have hact : reqFlag realEngine (tapes (Fin.last K)) origReq p = false := by
        rw [reqFlag_leaf realEngine _ origReq (hParamLeaf (Fin.last K) p hp)]
        exact hreq
      rw [runBackward_eq_init_of_not_req realEngine _ origReq _ hact,
          runBackward_eq_init_of_not_req realEngine _ origReq _ hact]
      funext c
      simp [batchInitGrad, hp, hprev]

/-! ## Optimizer step: LoRA+ scaling, global-norm clipping, and AdamW -/

/-- AdamW + clipping hyperparameters matching `AdamW` (`optim/adamw.rs`) and
    `clip_grad_norm_refs` (`optim/clip.rs`). -/
structure AdamWHyper where
  lr : ℝ
  beta1 : ℝ
  beta2 : ℝ
  eps : ℝ
  wd : ℝ
  maxNorm : Option ℝ

/-- Optimizer state `(step, theta, m, v)` over all graph nodes. -/
structure OptState {N : ℕ} (dim : Fin N → ℕ) where
  step : ℕ
  theta : GradMap dim
  m : GradMap dim
  v : GradMap dim

/-- Mask of leaf parameters that are both trained by LoRA and originally active. -/
def trainedActiveLeaf {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isTrained origReq : Fin N → Bool) (i : Fin N) : Bool :=
  (t.edges i).isEmpty && isTrained i && origReq i

/-- Per-parameter LoRA+ gradient scaling restricted to `active` parameters. -/
def scaleTrainedGrads {N : ℕ} {dim : Fin N → ℕ}
    (active : Fin N → Bool) (gradScale : Fin N → ℝ) (g : GradMap dim) : GradMap dim :=
  fun i c => if active i then gradScale i * g i c else 0

/-- Squared global L2 norm computed over ONLY the `active` (trained) parameters,
    matching `clip_grad_norm_refs(&mut params, max_norm)` in `trainer.rs:278`. -/
noncomputable def trainedGradNormSq {N : ℕ} {dim : Fin N → ℕ}
    (active : Fin N → Bool) (g : GradMap dim) : ℝ :=
  ∑ i : Fin N, if active i then ∑ c : Fin (dim i), (g i c) ^ 2 else 0

/-- Global-norm clipping multiplier (`maxNorm / globalNorm` if exceeded, else `1`). -/
noncomputable def clipScale {N : ℕ} {dim : Fin N → ℕ}
    (active : Fin N → Bool) (maxNorm : Option ℝ) (g : GradMap dim) : ℝ :=
  match maxNorm with
  | none => 1
  | some mx =>
    if mx < Real.sqrt (trainedGradNormSq active g) then
      mx / Real.sqrt (trainedGradNormSq active g)
    else
      1

/-- Clipped gradients on `active` parameters. -/
noncomputable def clipTrainedGrads {N : ℕ} {dim : Fin N → ℕ}
    (active : Fin N → Bool) (maxNorm : Option ℝ) (g : GradMap dim) : GradMap dim :=
  fun i c => if active i then clipScale active maxNorm g * g i c else g i c

/-- Bias-corrected learning rate `lr * sqrt(1 - beta2^t) / (1 - beta1^t)`. -/
noncomputable def adamwLrT (h : AdamWHyper) (stepNext : ℕ) : ℝ :=
  h.lr * (Real.sqrt (1 - h.beta2 ^ stepNext) / (1 - h.beta1 ^ stepNext))

/-- First-moment AdamW update `m1 = beta1 * m0 + (1 - beta1) * g`. -/
def adamwM1 (h : AdamWHyper) (m0 g : ℝ) : ℝ :=
  h.beta1 * m0 + (1 - h.beta1) * g

/-- Second-moment AdamW update `v1 = beta2 * v0 + (1 - beta2) * g^2`. -/
def adamwV1 (h : AdamWHyper) (v0 g : ℝ) : ℝ :=
  h.beta2 * v0 + (1 - h.beta2) * (g * g)

/-- Weight coordinate AdamW update matching `AdamW::step_refs` (`optim/adamw.rs:234`). -/
noncomputable def adamwTheta1 (h : AdamWHyper) (stepNext : ℕ) (th m0 v0 g : ℝ) : ℝ :=
  (1 - h.lr * h.wd) * th -
    adamwLrT h stepNext * (adamwM1 h m0 g / (Real.sqrt (adamwV1 h v0 g) + h.eps))

/-- Full LoRA `clip_and_step` update: per-parameter LoRA+ scaling, global-norm clipping
    over `active` parameters, and AdamW update on `active` parameters only. -/
noncomputable def loraOptStep {N : ℕ} {dim : Fin N → ℕ}
    (h : AdamWHyper) (active : Fin N → Bool) (gradScale : Fin N → ℝ)
    (g : GradMap dim) (st : OptState dim) : OptState dim :=
  { step := st.step + 1
    theta := fun i c =>
      if active i then
        adamwTheta1 h (st.step + 1) (st.theta i c) (st.m i c) (st.v i c)
          (clipTrainedGrads active h.maxNorm (scaleTrainedGrads active gradScale g) i c)
      else
        st.theta i c
    m := fun i c =>
      if active i then
        adamwM1 h (st.m i c)
          (clipTrainedGrads active h.maxNorm (scaleTrainedGrads active gradScale g) i c)
      else
        st.m i c
    v := fun i c =>
      if active i then
        adamwV1 h (st.v i c)
          (clipTrainedGrads active h.maxNorm (scaleTrainedGrads active gradScale g) i c)
      else
        st.v i c }

/-- `loraOptStep` depends ONLY on gradients of `active` parameters. -/
theorem adapter_opt_step_eq_of_trained_grads_eq {N : ℕ} {dim : Fin N → ℕ}
    (h : AdamWHyper) (active : Fin N → Bool) (gradScale : Fin N → ℝ)
    (g1 g2 : GradMap dim) (st : OptState dim)
    (heq : ∀ i : Fin N, active i = true → g1 i = g2 i) :
    loraOptStep h active gradScale g1 st = loraOptStep h active gradScale g2 st := by
  have hscaled :
      scaleTrainedGrads active gradScale g1 = scaleTrainedGrads active gradScale g2 := by
    funext i c
    unfold scaleTrainedGrads
    by_cases ha : active i = true
    · simp [ha, heq i ha]
    · simp [ha]
  simp only [loraOptStep, hscaled]

/-- Frozen-base LoRA optimizer update equals the unfrozen-base optimizer update identically
    on all weights and AdamW moment buffers `(m, v)`. -/
theorem frozen_base_opt_step_eq_unfrozen {N : ℕ} {dim : Fin N → ℕ}
    (t : GradTape dim) (isTrained origReq : Fin N → Bool) (g0 : GradMap dim)
    (gradScale : Fin N → ℝ) (h : AdamWHyper) (st : OptState dim) :
    loraOptStep h (trainedActiveLeaf t isTrained origReq) gradScale
        (runBackward realEngine t (freezeReq realEngine isTrained origReq) g0) st =
      loraOptStep h (trainedActiveLeaf t isTrained origReq) gradScale
        (runBackward realEngine t origReq g0) st := by
  apply adapter_opt_step_eq_of_trained_grads_eq
  intro p hp
  simp only [trainedActiveLeaf, Bool.and_eq_true, List.isEmpty_iff] at hp
  exact frozen_base_grad_eq_unfrozen t isTrained origReq g0 p hp.1.1 hp.1.2

/-- Every frozen base weight (`isTrained q = false`) is unchanged by `loraOptStep`. -/
theorem frozen_base_opt_step_preserves_base_weights {N : ℕ} {dim : Fin N → ℕ}
    (t : GradTape dim) (isTrained origReq : Fin N → Bool) (g0 : GradMap dim)
    (gradScale : Fin N → ℝ) (h : AdamWHyper) (st : OptState dim)
    (q : Fin N) (hfr : isTrained q = false) :
    (loraOptStep h (trainedActiveLeaf t isTrained origReq) gradScale
      (runBackward realEngine t (freezeReq realEngine isTrained origReq) g0) st).theta q =
      st.theta q := by
  funext c
  simp [loraOptStep, trainedActiveLeaf, hfr]

/-! ## Complete specification predicate and positive discharge -/

/-- Unified specification for LoRA frozen-base training under a `GradEngine`:
    for all graph sizes `N`, all tensor dimensions `dim`, all tapes `t`, all trained/orig
    masks, all prior gradients `g0`, and all optimizer configurations:
    1. Every active trained leaf receives the exact chain-rule adjoint `adjoint t g0 p`.
    2. Every trained leaf receives the exact same gradient as in unfrozen-base mode.
    3. Every non-trained base leaf retains `g0 q` untouched.
    4. `loraOptStep` on frozen-base gradients matches `loraOptStep` on exact adjoints.
    5. `loraOptStep` on frozen-base gradients matches `loraOptStep` on unfrozen-base grads. -/
def FrozenBaseGradSpec (eng : GradEngine) : Prop :=
  ∀ {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (isTrained origReq : Fin N → Bool) (g0 : GradMap dim)
    (gradScale : Fin N → ℝ) (h : AdamWHyper) (st : OptState dim),
    (∀ p : Fin N, t.edges p = [] → isTrained p = true → origReq p = true →
      runBackward eng t (freezeReq eng isTrained origReq) g0 p = adjoint t g0 p) ∧
    (∀ p : Fin N, t.edges p = [] → isTrained p = true →
      runBackward eng t (freezeReq eng isTrained origReq) g0 p =
        runBackward eng t origReq g0 p) ∧
    (∀ q : Fin N, t.edges q = [] → isTrained q = false →
      runBackward eng t (freezeReq eng isTrained origReq) g0 q = g0 q) ∧
    (loraOptStep h (trainedActiveLeaf t isTrained origReq) gradScale
        (runBackward eng t (freezeReq eng isTrained origReq) g0) st =
      loraOptStep h (trainedActiveLeaf t isTrained origReq) gradScale
        (adjoint t g0) st) ∧
    (loraOptStep h (trainedActiveLeaf t isTrained origReq) gradScale
        (runBackward eng t (freezeReq eng isTrained origReq) g0) st =
      loraOptStep h (trainedActiveLeaf t isTrained origReq) gradScale
        (runBackward eng t origReq g0) st)

/-- Main theorem: `realEngine` satisfies the full `FrozenBaseGradSpec` for all graph sizes,
    tensor shapes, operations, initial gradients, and optimizer states. -/
theorem real_engine_satisfies_frozen_base_spec : FrozenBaseGradSpec realEngine := by
  intro N dim t isTrained origReq g0 gradScale h st
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro p hleaf htr hreq
    exact frozen_base_grad_eq_adjoint t isTrained origReq g0 p hleaf htr hreq
  · intro p hleaf htr
    exact frozen_base_grad_eq_unfrozen t isTrained origReq g0 p hleaf htr
  · intro q hleaf hfr
    exact frozen_base_untrained_untouched t isTrained origReq g0 q hleaf hfr
  · apply adapter_opt_step_eq_of_trained_grads_eq
    intro p hp
    simp only [trainedActiveLeaf, Bool.and_eq_true, List.isEmpty_iff] at hp
    exact frozen_base_grad_eq_adjoint t isTrained origReq g0 p hp.1.1 hp.1.2 hp.2
  · exact frozen_base_opt_step_eq_unfrozen t isTrained origReq g0 gradScale h st

/-! ## Concrete all-dimensions LoRA projection (`Y = X @ W^T + s * (X @ A^T) @ B^T`) -/

/-- Row-major flat index `(i, j) ↦ i * cols + j` into `Fin (rows * cols)`. -/
def flatIdx {rows cols : ℕ} (i : Fin rows) (j : Fin cols) : Fin (rows * cols) :=
  ⟨i.val * cols + j.val, by
    have h1 : (i.val + 1) * cols ≤ rows * cols := Nat.mul_le_mul_right cols i.isLt
    have h2 : i.val * cols + j.val < i.val * cols + cols := Nat.add_lt_add_left j.isLt _
    rw [Nat.add_one_mul] at h1
    exact Nat.lt_of_lt_of_le h2 h1⟩

/-- Row index `idx / cols` recovered from a flat index in `Fin (rows * cols)`. -/
def matRow {rows cols : ℕ} (idx : Fin (rows * cols)) : Fin rows :=
  ⟨idx.val / cols, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm rows cols))⟩

/-- Column index `idx % cols` recovered from a flat index in `Fin (rows * cols)`. -/
def matCol {rows cols : ℕ} (idx : Fin (rows * cols)) : Fin cols :=
  ⟨idx.val % cols, Nat.mod_lt _ (Nat.pos_of_ne_zero (by
    intro h0; subst h0; exact Nat.not_lt_zero _ idx.isLt))⟩

lemma matRow_flatIdx {rows cols : ℕ} (i : Fin rows) (j : Fin cols) :
    matRow (flatIdx i j) = i := by
  apply Fin.ext
  have hc : 0 < cols := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
  change (i.val * cols + j.val) / cols = i.val
  rw [Nat.mul_comm, Nat.mul_add_div hc, Nat.div_eq_of_lt j.isLt, Nat.add_zero]

lemma matCol_flatIdx {rows cols : ℕ} (i : Fin rows) (j : Fin cols) :
    matCol (flatIdx i j) = j := by
  apply Fin.ext
  change (i.val * cols + j.val) % cols = j.val
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]

lemma flatIdx_matRow_matCol {rows cols : ℕ} (idx : Fin (rows * cols)) :
    flatIdx (matRow idx) (matCol idx) = idx := by
  apply Fin.ext
  change idx.val / cols * cols + idx.val % cols = idx.val
  rw [Nat.mul_comm]
  exact Nat.div_add_mod idx.val cols

/-- Row-major flattening equivalence `Fin rows × Fin cols ≃ Fin (rows * cols)`. -/
def flatIdxEquiv (rows cols : ℕ) : Fin rows × Fin cols ≃ Fin (rows * cols) where
  toFun p := flatIdx p.1 p.2
  invFun idx := (matRow idx, matCol idx)
  left_inv p := Prod.ext (matRow_flatIdx p.1 p.2) (matCol_flatIdx p.1 p.2)
  right_inv idx := flatIdx_matRow_matCol idx

private lemma sum_flatIdx {rows cols : ℕ} (f : Fin (rows * cols) → ℝ) :
    (∑ idx : Fin (rows * cols), f idx) =
      ∑ i : Fin rows, ∑ j : Fin cols, f (flatIdx i j) := by
  rw [← Fintype.sum_equiv (flatIdxEquiv rows cols) (fun p => f (flatIdx p.1 p.2)) f
        (fun _ => rfl)]
  exact Fintype.sum_prod_type _

/-- Forward `C = A @ B^T` where `A` is `(m, k)`, `B` is `(n, k)`, `C` is `(m, n)`. -/
noncomputable def matmulNtFwd (m k n : ℕ)
    (A : Fin (m * k) → ℝ) (B : Fin (n * k) → ℝ) : Fin (m * n) → ℝ :=
  fun idx => ∑ p : Fin k, A (flatIdx (matRow idx) p) * B (flatIdx (matCol idx) p)

/-- Forward formula for `proj_lora` (`attention.rs:327`) and `project_with_lora`
    (`feedforward.rs:207`): `Y = X @ W^T + s * ((X @ A^T) @ B^T)`. -/
noncomputable def loraProjFwd (seq dIn dOut rank : ℕ)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ) :
    Fin (seq * dOut) → ℝ :=
  fun idx =>
    matmulNtFwd seq dIn dOut X W idx +
      s * matmulNtFwd seq rank dOut (matmulNtFwd seq dIn rank X A) B idx

/-- `MatmulNtBackward` VJP w.r.t. LHS `A`: `dA = dC @ B`, shape `(m, k)`. -/
noncomputable def matmulNtVjpLhs (m k n : ℕ)
    (B : Fin (n * k) → ℝ) (dC : Fin (m * n) → ℝ) : Fin (m * k) → ℝ :=
  fun idx => ∑ j : Fin n, dC (flatIdx (matRow idx) j) * B (flatIdx j (matCol idx))

/-- `MatmulNtBackward` VJP w.r.t. RHS `B`: `dB = dC^T @ A`, shape `(n, k)`. -/
noncomputable def matmulNtVjpRhs (m k n : ℕ)
    (A : Fin (m * k) → ℝ) (dC : Fin (m * n) → ℝ) : Fin (n * k) → ℝ :=
  fun idx => ∑ i : Fin m, dC (flatIdx i (matRow idx)) * A (flatIdx i (matCol idx))

/-- Elementwise scalar VJP for `AddScaledBackward` RHS. -/
def scaleVec {d : ℕ} (s : ℝ) (g : Fin d → ℝ) : Fin d → ℝ :=
  fun c => s * g c

/-- Node sizes of the 8-node LoRA projection graph:
    `0: X (seq×d_in)`, `1: W (d_out×d_in)`, `2: A (rank×d_in)`, `3: B (d_out×rank)`,
    `4: base (seq×d_out)`, `5: mid (seq×rank)`, `6: loraTerm (seq×d_out)`,
    `7: projRes (seq×d_out)`. -/
def loraProjDim (seq dIn dOut rank : ℕ) : Fin 8 → ℕ
  | ⟨0, _⟩ => seq * dIn
  | ⟨1, _⟩ => dOut * dIn
  | ⟨2, _⟩ => rank * dIn
  | ⟨3, _⟩ => dOut * rank
  | ⟨4, _⟩ => seq * dOut
  | ⟨5, _⟩ => seq * rank
  | ⟨6, _⟩ => seq * dOut
  | ⟨7, _⟩ => seq * dOut

/-- 8-node autograd tape for `proj_lora` / `project_with_lora`:
    `projRes = add_scaled(matmul_nt(X, W), matmul_nt(matmul_nt(X, A), B), s)`. -/
noncomputable def loraProjTape (seq dIn dOut rank : ℕ)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ) :
    GradTape (loraProjDim seq dIn dOut rank) where
  edges
    | ⟨0, _⟩ => []
    | ⟨1, _⟩ => []
    | ⟨2, _⟩ => []
    | ⟨3, _⟩ => []
    | ⟨4, _⟩ =>
      [ ⟨⟨0, by decide⟩, (by decide : 0 < 4), matmulNtVjpLhs seq dIn dOut W⟩,
        ⟨⟨1, by decide⟩, (by decide : 1 < 4), matmulNtVjpRhs seq dIn dOut X⟩ ]
    | ⟨5, _⟩ =>
      [ ⟨⟨0, by decide⟩, (by decide : 0 < 5), matmulNtVjpLhs seq dIn rank A⟩,
        ⟨⟨2, by decide⟩, (by decide : 2 < 5), matmulNtVjpRhs seq dIn rank X⟩ ]
    | ⟨6, _⟩ =>
      [ ⟨⟨5, by decide⟩, (by decide : 5 < 6), matmulNtVjpLhs seq rank dOut B⟩,
        ⟨⟨3, by decide⟩, (by decide : 3 < 6),
          matmulNtVjpRhs seq rank dOut (matmulNtFwd seq dIn rank X A)⟩ ]
    | ⟨7, _⟩ =>
      [ ⟨⟨4, by decide⟩, (by decide : 4 < 7), id⟩,
        ⟨⟨6, by decide⟩, (by decide : 6 < 7), scaleVec s⟩ ]

/-- Initial gradient buffer on the 8-node LoRA projection tape with prior accumulated
    leaf gradients `gX0, gW0, gA0, gB0` and upstream gradient `dY` at node `7`. -/
def loraProjInitGrad (seq dIn dOut rank : ℕ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    GradMap (loraProjDim seq dIn dOut rank)
  | ⟨0, _⟩ => gX0
  | ⟨1, _⟩ => gW0
  | ⟨2, _⟩ => gA0
  | ⟨3, _⟩ => gB0
  | ⟨4, _⟩ => fun _ => 0
  | ⟨5, _⟩ => fun _ => 0
  | ⟨6, _⟩ => fun _ => 0
  | ⟨7, _⟩ => dY

/-- Trained mask for LoRA projection: `X` trained/active per `xReq`, `W` frozen (`false`),
    `A` and `B` trained (`true`). -/
def loraProjTrained (xReq : Bool) : Fin 8 → Bool
  | ⟨0, _⟩ => xReq
  | ⟨1, _⟩ => false
  | ⟨2, _⟩ => true
  | ⟨3, _⟩ => true
  | _ => false

/-- Pre-freeze `requires_grad` mask: `X` active per `xReq`, base `W` and adapters `A, B` active. -/
def loraProjOrigReq (xReq : Bool) : Fin 8 → Bool
  | ⟨0, _⟩ => xReq
  | ⟨1, _⟩ => true
  | ⟨2, _⟩ => true
  | ⟨3, _⟩ => true
  | _ => false

private lemma sum_fin8_mk (f : Fin 8 → ℝ) :
    (∑ i : Fin 8, f i) =
      f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ + f ⟨3, by decide⟩ +
      f ⟨4, by decide⟩ + f ⟨5, by decide⟩ + f ⟨6, by decide⟩ + f ⟨7, by decide⟩ :=
  Fin.sum_univ_eight f

private lemma loraProj_adjoint_7 (seq dIn dOut rank : ℕ)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    adjoint (loraProjTape seq dIn dOut rank X W A B s)
      (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨7, by decide⟩ = dY := by
  funext c
  rw [adjoint_eq, sum_fin8_mk]
  simp [loraProjTape, loraProjInitGrad, edgeContrib]

private lemma loraProj_adjoint_6 (seq dIn dOut rank : ℕ)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    adjoint (loraProjTape seq dIn dOut rank X W A B s)
      (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨6, by decide⟩ =
      scaleVec s dY := by
  funext c
  rw [adjoint_eq, sum_fin8_mk,
      loraProj_adjoint_7 seq dIn dOut rank X W A B s gX0 gW0 gA0 gB0 dY]
  simp [loraProjTape, loraProjInitGrad, edgeContrib]
  rfl

private lemma loraProj_adjoint_5 (seq dIn dOut rank : ℕ)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    adjoint (loraProjTape seq dIn dOut rank X W A B s)
      (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨5, by decide⟩ =
      matmulNtVjpLhs seq rank dOut B (scaleVec s dY) := by
  funext c
  rw [adjoint_eq, sum_fin8_mk,
      loraProj_adjoint_6 seq dIn dOut rank X W A B s gX0 gW0 gA0 gB0 dY]
  simp [loraProjTape, loraProjInitGrad, edgeContrib]

private lemma loraProj_adjoint_4 (seq dIn dOut rank : ℕ)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    adjoint (loraProjTape seq dIn dOut rank X W A B s)
      (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨4, by decide⟩ = dY := by
  funext c
  rw [adjoint_eq, sum_fin8_mk,
      loraProj_adjoint_7 seq dIn dOut rank X W A B s gX0 gW0 gA0 gB0 dY]
  simp [loraProjTape, loraProjInitGrad, edgeContrib]

/-- Explicit closed-form gradient on LoRA `A` in frozen-base mode (for all dimensions
    `seq, dIn, dOut, rank`, whether `X` is active or frozen):
    `grad_A[p, j] = gA0[p, j] + ∑ t, (∑ o, (s * dY[t, o]) * B[o, p]) * X[t, j]`. -/
theorem adapter_proj_frozen_base_grad_A (seq dIn dOut rank : ℕ) (xReq : Bool)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) (p : Fin rank) (j : Fin dIn) :
    runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨2, by decide⟩ (flatIdx p j) =
      gA0 (flatIdx p j) +
        ∑ t : Fin seq,
          (∑ o : Fin dOut, (s * dY (flatIdx t o)) * B (flatIdx o p)) * X (flatIdx t j) := by
  rw [frozen_base_grad_eq_adjoint _ _ _ _ ⟨2, by decide⟩ rfl rfl rfl]
  rw [adjoint_eq, sum_fin8_mk,
      loraProj_adjoint_5 seq dIn dOut rank X W A B s gX0 gW0 gA0 gB0 dY]
  simp [loraProjTape, loraProjInitGrad, edgeContrib,
        matmulNtVjpRhs, matmulNtVjpLhs, scaleVec, matRow_flatIdx, matCol_flatIdx]

/-- Explicit closed-form gradient on LoRA `B` in frozen-base mode (for all dimensions
    `seq, dIn, dOut, rank`, whether `X` is active or frozen):
    `grad_B[o, p] = gB0[o, p] + ∑ t, (s * dY[t, o]) * (∑ j, X[t, j] * A[p, j])`. -/
theorem adapter_proj_frozen_base_grad_B (seq dIn dOut rank : ℕ) (xReq : Bool)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) (o : Fin dOut) (p : Fin rank) :
    runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨3, by decide⟩ (flatIdx o p) =
      gB0 (flatIdx o p) +
        ∑ t : Fin seq,
          (s * dY (flatIdx t o)) * (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) := by
  rw [frozen_base_grad_eq_adjoint _ _ _ _ ⟨3, by decide⟩ rfl rfl rfl]
  rw [adjoint_eq, sum_fin8_mk,
      loraProj_adjoint_6 seq dIn dOut rank X W A B s gX0 gW0 gA0 gB0 dY]
  simp [loraProjTape, loraProjInitGrad, edgeContrib,
        matmulNtVjpRhs, matmulNtFwd, scaleVec, matRow_flatIdx, matCol_flatIdx]

/-- Explicit closed-form gradient on active input `X` in frozen-base mode, accumulating
    BOTH the frozen-base branch `dY @ W` and the LoRA branch `s * ((dY @ B) @ A)`. -/
theorem adapter_proj_frozen_base_grad_X (seq dIn dOut rank : ℕ)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) (t : Fin seq) (j : Fin dIn) :
    runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (freezeReq realEngine (loraProjTrained true) (loraProjOrigReq true))
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨0, by decide⟩ (flatIdx t j) =
      gX0 (flatIdx t j) +
        (∑ o : Fin dOut, dY (flatIdx t o) * W (flatIdx o j)) +
        ∑ p : Fin rank,
          (∑ o : Fin dOut, (s * dY (flatIdx t o)) * B (flatIdx o p)) * A (flatIdx p j) := by
  rw [frozen_base_grad_eq_adjoint _ _ _ _ ⟨0, by decide⟩ rfl rfl rfl]
  rw [adjoint_eq, sum_fin8_mk,
      loraProj_adjoint_4 seq dIn dOut rank X W A B s gX0 gW0 gA0 gB0 dY,
      loraProj_adjoint_5 seq dIn dOut rank X W A B s gX0 gW0 gA0 gB0 dY]
  simp [loraProjTape, loraProjInitGrad, edgeContrib,
        matmulNtVjpLhs, scaleVec, matRow_flatIdx, matCol_flatIdx]
  ring

/-- Base weight `W` receives no gradient in frozen-base LoRA projection mode. -/
theorem adapter_proj_frozen_base_grad_W_untouched (seq dIn dOut rank : ℕ) (xReq : Bool)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨1, by decide⟩ = gW0 :=
  frozen_base_untrained_untouched _ _ _ _ ⟨1, by decide⟩ rfl rfl

/-- Exact directional-derivative identity for LoRA `A`: for every perturbation `dA` and
    step `eps`, the frozen-base backward gradient on `A` (minus prior `gA0`) is the exact
    derivative of `⟨dY, loraProjFwd(X, W, A, B, s)⟩` with respect to `A`. -/
theorem adapter_proj_grad_A_directional_deriv (seq dIn dOut rank : ℕ) (xReq : Bool)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A dA : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s eps : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    (∑ idx : Fin (seq * dOut),
      dY idx *
        (loraProjFwd seq dIn dOut rank X W (fun u => A u + eps * dA u) B s idx -
         loraProjFwd seq dIn dOut rank X W A B s idx)) =
      eps * ∑ idx : Fin (rank * dIn),
        (runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨2, by decide⟩ idx -
         gA0 idx) * dA idx := by
  rw [sum_flatIdx, sum_flatIdx]
  have hLhs :
      (∑ t : Fin seq, ∑ o : Fin dOut,
        dY (flatIdx t o) *
          (loraProjFwd seq dIn dOut rank X W (fun u => A u + eps * dA u) B s (flatIdx t o) -
           loraProjFwd seq dIn dOut rank X W A B s (flatIdx t o))) =
      ∑ t : Fin seq, ∑ o : Fin dOut, ∑ p : Fin rank, ∑ j : Fin dIn,
        eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) * dA (flatIdx p j)) := by
    apply Finset.sum_congr rfl; intro t _
    apply Finset.sum_congr rfl; intro o _
    simp only [loraProjFwd, matmulNtFwd, matRow_flatIdx, matCol_flatIdx]
    have hdiff :
        (∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * (A (flatIdx p j) + eps * dA (flatIdx p j))) *
              B (flatIdx o p)) -
        (∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p)) =
        ∑ p : Fin rank, ∑ j : Fin dIn,
          eps * (X (flatIdx t j) * dA (flatIdx p j) * B (flatIdx o p)) := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro p _
      rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.sum_mul]
      apply Finset.sum_congr rfl; intro j _
      ring
    calc
      dY (flatIdx t o) *
        ((∑ j : Fin dIn, X (flatIdx t j) * W (flatIdx o j)) +
          s * ∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * (A (flatIdx p j) + eps * dA (flatIdx p j))) *
              B (flatIdx o p) -
        ((∑ j : Fin dIn, X (flatIdx t j) * W (flatIdx o j)) +
          s * ∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p)))
          = dY (flatIdx t o) * (s *
              ((∑ p : Fin rank,
                  (∑ j : Fin dIn, X (flatIdx t j) * (A (flatIdx p j) + eps * dA (flatIdx p j))) *
                    B (flatIdx o p)) -
               (∑ p : Fin rank,
                  (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p)))) := by
            ring
      _ = dY (flatIdx t o) * (s * ∑ p : Fin rank, ∑ j : Fin dIn,
            eps * (X (flatIdx t j) * dA (flatIdx p j) * B (flatIdx o p))) := by rw [hdiff]
      _ = ∑ p : Fin rank, ∑ j : Fin dIn,
            eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) *
              dA (flatIdx p j)) := by
            rw [Finset.mul_sum, Finset.mul_sum]
            apply Finset.sum_congr rfl; intro p _
            rw [Finset.mul_sum, Finset.mul_sum]
            apply Finset.sum_congr rfl; intro j _
            ring
  have hRhs :
      eps * (∑ p : Fin rank, ∑ j : Fin dIn,
        (runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨2, by decide⟩ (flatIdx p j) -
         gA0 (flatIdx p j)) * dA (flatIdx p j)) =
      ∑ p : Fin rank, ∑ j : Fin dIn, ∑ t : Fin seq, ∑ o : Fin dOut,
        eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) * dA (flatIdx p j)) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro p _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [adapter_proj_frozen_base_grad_A, add_sub_cancel_left, Finset.sum_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl; intro t _
    rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
  rw [hLhs, hRhs]
  calc
    (∑ t : Fin seq, ∑ o : Fin dOut, ∑ p : Fin rank, ∑ j : Fin dIn,
        eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) * dA (flatIdx p j)))
      = ∑ t : Fin seq, ∑ p : Fin rank, ∑ o : Fin dOut, ∑ j : Fin dIn,
          eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) * dA (flatIdx p j)) := by
        apply Finset.sum_congr rfl; intro t _; exact Finset.sum_comm
    _ = ∑ p : Fin rank, ∑ t : Fin seq, ∑ o : Fin dOut, ∑ j : Fin dIn,
          eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) * dA (flatIdx p j)) := by
        exact Finset.sum_comm
    _ = ∑ p : Fin rank, ∑ t : Fin seq, ∑ j : Fin dIn, ∑ o : Fin dOut,
          eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) * dA (flatIdx p j)) := by
        apply Finset.sum_congr rfl; intro p _
        apply Finset.sum_congr rfl; intro t _; exact Finset.sum_comm
    _ = ∑ p : Fin rank, ∑ j : Fin dIn, ∑ t : Fin seq, ∑ o : Fin dOut,
          eps * (s * dY (flatIdx t o) * B (flatIdx o p) * X (flatIdx t j) * dA (flatIdx p j)) := by
        apply Finset.sum_congr rfl; intro p _; exact Finset.sum_comm

/-- Exact directional-derivative identity for LoRA `B`: for every perturbation `dB` and
    step `eps`, the frozen-base backward gradient on `B` (minus prior `gB0`) is the exact
    derivative of `⟨dY, loraProjFwd(X, W, A, B, s)⟩` with respect to `B`. -/
theorem adapter_proj_grad_B_directional_deriv (seq dIn dOut rank : ℕ) (xReq : Bool)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B dB : Fin (dOut * rank) → ℝ) (s eps : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    (∑ idx : Fin (seq * dOut),
      dY idx *
        (loraProjFwd seq dIn dOut rank X W A (fun u => B u + eps * dB u) s idx -
         loraProjFwd seq dIn dOut rank X W A B s idx)) =
      eps * ∑ idx : Fin (dOut * rank),
        (runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨3, by decide⟩ idx -
         gB0 idx) * dB idx := by
  rw [sum_flatIdx, sum_flatIdx]
  have hLhs :
      (∑ t : Fin seq, ∑ o : Fin dOut,
        dY (flatIdx t o) *
          (loraProjFwd seq dIn dOut rank X W A (fun u => B u + eps * dB u) s (flatIdx t o) -
           loraProjFwd seq dIn dOut rank X W A B s (flatIdx t o))) =
      ∑ t : Fin seq, ∑ o : Fin dOut, ∑ p : Fin rank,
        eps * ((s * dY (flatIdx t o)) *
          (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * dB (flatIdx o p)) := by
    apply Finset.sum_congr rfl; intro t _
    apply Finset.sum_congr rfl; intro o _
    simp only [loraProjFwd, matmulNtFwd, matRow_flatIdx, matCol_flatIdx]
    have hdiff :
        (∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) *
              (B (flatIdx o p) + eps * dB (flatIdx o p))) -
        (∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p)) =
        ∑ p : Fin rank,
          eps * ((∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * dB (flatIdx o p)) := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro p _
      ring
    calc
      dY (flatIdx t o) *
        ((∑ j : Fin dIn, X (flatIdx t j) * W (flatIdx o j)) +
          s * ∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) *
              (B (flatIdx o p) + eps * dB (flatIdx o p)) -
        ((∑ j : Fin dIn, X (flatIdx t j) * W (flatIdx o j)) +
          s * ∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p)))
          = dY (flatIdx t o) * (s *
              ((∑ p : Fin rank,
                  (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) *
                    (B (flatIdx o p) + eps * dB (flatIdx o p))) -
               (∑ p : Fin rank,
                  (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p)))) := by
            ring
      _ = dY (flatIdx t o) * (s * ∑ p : Fin rank,
            eps * ((∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) *
              dB (flatIdx o p))) := by rw [hdiff]
      _ = ∑ p : Fin rank,
            eps * ((s * dY (flatIdx t o)) *
              (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * dB (flatIdx o p)) := by
            rw [Finset.mul_sum, Finset.mul_sum]
            apply Finset.sum_congr rfl; intro p _
            ring
  have hRhs :
      eps * (∑ o : Fin dOut, ∑ p : Fin rank,
        (runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨3, by decide⟩ (flatIdx o p) -
         gB0 (flatIdx o p)) * dB (flatIdx o p)) =
      ∑ o : Fin dOut, ∑ p : Fin rank, ∑ t : Fin seq,
        eps * ((s * dY (flatIdx t o)) *
          (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * dB (flatIdx o p)) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro o _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro p _
    rw [adapter_proj_frozen_base_grad_B, add_sub_cancel_left, Finset.sum_mul, Finset.mul_sum]
  rw [hLhs, hRhs]
  calc
    (∑ t : Fin seq, ∑ o : Fin dOut, ∑ p : Fin rank,
        eps * ((s * dY (flatIdx t o)) *
          (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * dB (flatIdx o p)))
      = ∑ o : Fin dOut, ∑ t : Fin seq, ∑ p : Fin rank,
          eps * ((s * dY (flatIdx t o)) *
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * dB (flatIdx o p)) := by
        exact Finset.sum_comm
    _ = ∑ o : Fin dOut, ∑ p : Fin rank, ∑ t : Fin seq,
          eps * ((s * dY (flatIdx t o)) *
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * dB (flatIdx o p)) := by
        apply Finset.sum_congr rfl; intro o _; exact Finset.sum_comm

/-- Exact directional-derivative identity for active input `X`: for every perturbation `dX`
    and step `eps`, the frozen-base backward gradient on `X` (minus prior `gX0`) is the exact
    derivative of `⟨dY, loraProjFwd(X, W, A, B, s)⟩` with respect to `X` (combining both
    the frozen-base branch `W` and the trained LoRA branch `s * B @ A`). -/
theorem adapter_proj_grad_X_directional_deriv (seq dIn dOut rank : ℕ)
    (X dX : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s eps : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    (∑ idx : Fin (seq * dOut),
      dY idx *
        (loraProjFwd seq dIn dOut rank (fun u => X u + eps * dX u) W A B s idx -
         loraProjFwd seq dIn dOut rank X W A B s idx)) =
      eps * ∑ idx : Fin (seq * dIn),
        (runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (freezeReq realEngine (loraProjTrained true) (loraProjOrigReq true))
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨0, by decide⟩ idx -
         gX0 idx) * dX idx := by
  rw [sum_flatIdx, sum_flatIdx]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl; intro t _
  have hBase :
      (∑ o : Fin dOut, dY (flatIdx t o) *
        ((∑ j : Fin dIn, (X (flatIdx t j) + eps * dX (flatIdx t j)) * W (flatIdx o j)) -
         (∑ j : Fin dIn, X (flatIdx t j) * W (flatIdx o j)))) =
      eps * ∑ j : Fin dIn,
        (∑ o : Fin dOut, dY (flatIdx t o) * W (flatIdx o j)) * dX (flatIdx t j) := by
    have h1 :
        (∑ o : Fin dOut, dY (flatIdx t o) *
          ((∑ j : Fin dIn, (X (flatIdx t j) + eps * dX (flatIdx t j)) * W (flatIdx o j)) -
           (∑ j : Fin dIn, X (flatIdx t j) * W (flatIdx o j)))) =
        ∑ o : Fin dOut, ∑ j : Fin dIn,
          eps * (dY (flatIdx t o) * W (flatIdx o j) * dX (flatIdx t j)) := by
      apply Finset.sum_congr rfl; intro o _
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro j _
      ring
    rw [h1, Finset.sum_comm, Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [Finset.sum_mul, Finset.mul_sum]
  have hLora :
      (∑ o : Fin dOut, dY (flatIdx t o) * (s *
        ((∑ p : Fin rank,
            (∑ j : Fin dIn, (X (flatIdx t j) + eps * dX (flatIdx t j)) * A (flatIdx p j)) *
              B (flatIdx o p)) -
         (∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p))))) =
      eps * ∑ j : Fin dIn,
        (∑ p : Fin rank,
          (∑ o : Fin dOut, (s * dY (flatIdx t o)) * B (flatIdx o p)) * A (flatIdx p j)) *
            dX (flatIdx t j) := by
    have h1 :
        (∑ o : Fin dOut, dY (flatIdx t o) * (s *
          ((∑ p : Fin rank,
              (∑ j : Fin dIn, (X (flatIdx t j) + eps * dX (flatIdx t j)) * A (flatIdx p j)) *
                B (flatIdx o p)) -
           (∑ p : Fin rank,
              (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p))))) =
        ∑ o : Fin dOut, ∑ p : Fin rank, ∑ j : Fin dIn,
          eps * ((s * dY (flatIdx t o)) * B (flatIdx o p) * A (flatIdx p j) *
            dX (flatIdx t j)) := by
      apply Finset.sum_congr rfl; intro o _
      rw [← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro p _
      rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro j _
      ring
    have h2 :
        eps * ∑ j : Fin dIn,
          (∑ p : Fin rank,
            (∑ o : Fin dOut, (s * dY (flatIdx t o)) * B (flatIdx o p)) * A (flatIdx p j)) *
              dX (flatIdx t j) =
        ∑ j : Fin dIn, ∑ p : Fin rank, ∑ o : Fin dOut,
          eps * ((s * dY (flatIdx t o)) * B (flatIdx o p) * A (flatIdx p j) *
            dX (flatIdx t j)) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro j _
      rw [Finset.sum_mul, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro p _
      rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
    rw [h1, h2]
    calc
      (∑ o : Fin dOut, ∑ p : Fin rank, ∑ j : Fin dIn,
          eps * ((s * dY (flatIdx t o)) * B (flatIdx o p) * A (flatIdx p j) * dX (flatIdx t j)))
        = ∑ p : Fin rank, ∑ o : Fin dOut, ∑ j : Fin dIn,
            eps * ((s * dY (flatIdx t o)) * B (flatIdx o p) * A (flatIdx p j) *
              dX (flatIdx t j)) := Finset.sum_comm
      _ = ∑ p : Fin rank, ∑ j : Fin dIn, ∑ o : Fin dOut,
            eps * ((s * dY (flatIdx t o)) * B (flatIdx o p) * A (flatIdx p j) *
              dX (flatIdx t j)) := by
          apply Finset.sum_congr rfl; intro p _; exact Finset.sum_comm
      _ = ∑ j : Fin dIn, ∑ p : Fin rank, ∑ o : Fin dOut,
            eps * ((s * dY (flatIdx t o)) * B (flatIdx o p) * A (flatIdx p j) *
              dX (flatIdx t j)) := Finset.sum_comm
  have hSplitL :
      (∑ o : Fin dOut,
        dY (flatIdx t o) *
          (loraProjFwd seq dIn dOut rank (fun u => X u + eps * dX u) W A B s (flatIdx t o) -
           loraProjFwd seq dIn dOut rank X W A B s (flatIdx t o))) =
      (∑ o : Fin dOut, dY (flatIdx t o) *
        ((∑ j : Fin dIn, (X (flatIdx t j) + eps * dX (flatIdx t j)) * W (flatIdx o j)) -
         (∑ j : Fin dIn, X (flatIdx t j) * W (flatIdx o j)))) +
      (∑ o : Fin dOut, dY (flatIdx t o) * (s *
        ((∑ p : Fin rank,
            (∑ j : Fin dIn, (X (flatIdx t j) + eps * dX (flatIdx t j)) * A (flatIdx p j)) *
              B (flatIdx o p)) -
         (∑ p : Fin rank,
            (∑ j : Fin dIn, X (flatIdx t j) * A (flatIdx p j)) * B (flatIdx o p))))) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro o _
    simp only [loraProjFwd, matmulNtFwd, matRow_flatIdx, matCol_flatIdx]
    ring
  have hSplitR :
      eps * ∑ j : Fin dIn,
        (runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (freezeReq realEngine (loraProjTrained true) (loraProjOrigReq true))
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨0, by decide⟩ (flatIdx t j) -
         gX0 (flatIdx t j)) * dX (flatIdx t j) =
      eps * ∑ j : Fin dIn,
        (∑ o : Fin dOut, dY (flatIdx t o) * W (flatIdx o j)) * dX (flatIdx t j) +
      eps * ∑ j : Fin dIn,
        (∑ p : Fin rank,
          (∑ o : Fin dOut, (s * dY (flatIdx t o)) * B (flatIdx o p)) * A (flatIdx p j)) *
            dX (flatIdx t j) := by
    rw [← mul_add, ← Finset.sum_add_distrib]
    congr 1
    apply Finset.sum_congr rfl; intro j _
    rw [adapter_proj_frozen_base_grad_X]
    ring
  rw [hSplitL, hSplitR, hBase, hLora]

/-- Frozen-base LoRA projection gradients on `A`, `B`, and `X` match the unfrozen-`W` pass
    identically for all dimensions `(seq, dIn, dOut, rank)`. -/
theorem adapter_proj_frozen_base_matches_unfrozen (seq dIn dOut rank : ℕ) (xReq : Bool)
    (X : Fin (seq * dIn) → ℝ) (W : Fin (dOut * dIn) → ℝ)
    (A : Fin (rank * dIn) → ℝ) (B : Fin (dOut * rank) → ℝ) (s : ℝ)
    (gX0 : Fin (seq * dIn) → ℝ) (gW0 : Fin (dOut * dIn) → ℝ)
    (gA0 : Fin (rank * dIn) → ℝ) (gB0 : Fin (dOut * rank) → ℝ)
    (dY : Fin (seq * dOut) → ℝ) :
    runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨2, by decide⟩ =
      runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (loraProjOrigReq xReq)
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨2, by decide⟩ ∧
    runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨3, by decide⟩ =
      runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
        (loraProjOrigReq xReq)
        (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨3, by decide⟩ ∧
    (xReq = true →
      runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (freezeReq realEngine (loraProjTrained xReq) (loraProjOrigReq xReq))
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨0, by decide⟩ =
        runBackward realEngine (loraProjTape seq dIn dOut rank X W A B s)
          (loraProjOrigReq xReq)
          (loraProjInitGrad seq dIn dOut rank gX0 gW0 gA0 gB0 dY) ⟨0, by decide⟩) := by
  refine ⟨?_, ?_, ?_⟩
  · exact frozen_base_grad_eq_unfrozen _ _ _ _ ⟨2, by decide⟩ rfl rfl
  · exact frozen_base_grad_eq_unfrozen _ _ _ _ ⟨3, by decide⟩ rfl rfl
  · intro hx
    subst hx
    exact frozen_base_grad_eq_unfrozen _ _ _ _ ⟨0, by decide⟩ rfl rfl

/-! ## Planted-fault refutation theorems (each fault makes `FrozenBaseGradSpec` FALSE) -/

/-- Simple 3-node mixed-input tape:
    node 0 = trained scalar leaf, node 1 = frozen scalar leaf,
    node 2 = binary op `add(node 0, node 1)` with identity VJPs. -/
def mixedBinaryTape : GradTape (fun (_ : Fin 3) => 1) where
  edges
    | ⟨0, _⟩ => []
    | ⟨1, _⟩ => []
    | ⟨2, _⟩ =>
      [ ⟨⟨0, by decide⟩, (by decide : 0 < 2), id⟩,
        ⟨⟨1, by decide⟩, (by decide : 1 < 2), id⟩ ]

def mixedTrained : Fin 3 → Bool
  | ⟨0, _⟩ => true
  | _ => false

def mixedOrigReq : Fin 3 → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | ⟨2, _⟩ => false

def mixedInitGrad (g0Prev seed : ℝ) : GradMap (fun (_ : Fin 3) => 1)
  | ⟨0, _⟩ => fun _ => g0Prev
  | ⟨1, _⟩ => fun _ => 0
  | ⟨2, _⟩ => fun _ => seed

private def witnessHyper : AdamWHyper where
  lr := 1
  beta1 := 0
  beta2 := 0
  eps := 1
  wd := 0
  maxNorm := none

private def witnessOptState {N : ℕ} (dim : Fin N → ℕ) : OptState dim where
  step := 0
  theta := zeroGrad
  m := zeroGrad
  v := zeroGrad

private lemma sum_fin3_mk (f : Fin 3 → ℝ) :
    (∑ i : Fin 3, f i) = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ :=
  Fin.sum_univ_three f

private lemma sum_fin4_mk (f : Fin 4 → ℝ) :
    (∑ i : Fin 4, f i) =
      f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ + f ⟨3, by decide⟩ :=
  Fin.sum_univ_four f

private lemma stepNode_leaf (eng : GradEngine) {N : ℕ} {dim : Fin N → ℕ} (t : GradTape dim)
    (req : Fin N → Bool) (i : Fin N) (h : t.edges i = []) (g : GradMap dim) :
    stepNode eng t req i g = g := by
  simp [stepNode, h]

private lemma runBackward_3 (eng : GradEngine) {dim : Fin 3 → ℕ} (t : GradTape dim)
    (leafReq : Fin 3 → Bool) (g0 : GradMap dim) :
    runBackward eng t leafReq g0 =
      stepNode eng t (reqFlag eng t leafReq) ⟨0, by decide⟩
        (stepNode eng t (reqFlag eng t leafReq) ⟨1, by decide⟩
          (stepNode eng t (reqFlag eng t leafReq) ⟨2, by decide⟩ g0)) := rfl

private lemma runBackward_4 (eng : GradEngine) {dim : Fin 4 → ℕ} (t : GradTape dim)
    (leafReq : Fin 4 → Bool) (g0 : GradMap dim) :
    runBackward eng t leafReq g0 =
      stepNode eng t (reqFlag eng t leafReq) ⟨0, by decide⟩
        (stepNode eng t (reqFlag eng t leafReq) ⟨1, by decide⟩
          (stepNode eng t (reqFlag eng t leafReq) ⟨2, by decide⟩
            (stepNode eng t (reqFlag eng t leafReq) ⟨3, by decide⟩ g0))) := rfl

private lemma mixedBinaryTape_adjoint_0 (g0Prev seed : ℝ) :
    adjoint mixedBinaryTape (mixedInitGrad g0Prev seed) ⟨0, by decide⟩ ⟨0, by decide⟩ =
      g0Prev + seed := by
  have h2 : adjoint mixedBinaryTape (mixedInitGrad g0Prev seed) ⟨2, by decide⟩ = fun _ => seed := by
    funext c
    rw [adjoint_eq, sum_fin3_mk]
    simp [mixedBinaryTape, mixedInitGrad, edgeContrib]
  rw [adjoint_eq, sum_fin3_mk, h2]
  simp [mixedBinaryTape, mixedInitGrad, edgeContrib]

private lemma mixed_reqFlag_0 (eng : GradEngine) :
    reqFlag eng mixedBinaryTape (freezeReq eng mixedTrained mixedOrigReq) ⟨0, by decide⟩ =
      eng.freezeKeep true true := by
  rw [reqFlag_leaf eng mixedBinaryTape _ rfl]
  rfl

private lemma mixed_reqFlag_1 (eng : GradEngine) :
    reqFlag eng mixedBinaryTape (freezeReq eng mixedTrained mixedOrigReq) ⟨1, by decide⟩ =
      eng.freezeKeep false true := by
  rw [reqFlag_leaf eng mixedBinaryTape _ rfl]
  rfl

private lemma mixed_reqFlag_2 (eng : GradEngine) :
    reqFlag eng mixedBinaryTape (freezeReq eng mixedTrained mixedOrigReq) ⟨2, by decide⟩ =
      eng.opNeedsGrad [eng.freezeKeep true true, eng.freezeKeep false true] := by
  rw [reqFlag_cons eng mixedBinaryTape _ rfl]
  simp only [List.map_cons, List.map_nil]
  rw [mixed_reqFlag_0, mixed_reqFlag_1]

private lemma mixed_edges_2 :
    mixedBinaryTape.edges ⟨2, by decide⟩ =
      [⟨⟨0, by decide⟩, (by decide : 0 < 2), id⟩,
       ⟨⟨1, by decide⟩, (by decide : 1 < 2), id⟩] := rfl

private lemma mixedBinaryTape_runBackward_0 (eng : GradEngine) (g0Prev seed : ℝ) :
    runBackward eng mixedBinaryTape (freezeReq eng mixedTrained mixedOrigReq)
        (mixedInitGrad g0Prev seed) ⟨0, by decide⟩ ⟨0, by decide⟩ =
      if eng.opNeedsGrad [eng.freezeKeep true true, eng.freezeKeep false true] &&
         eng.freezeKeep true true then
        eng.accum g0Prev seed
      else
        g0Prev := by
  have h0 := mixed_reqFlag_0 eng
  have h1 := mixed_reqFlag_1 eng
  have h2 := mixed_reqFlag_2 eng
  rw [runBackward_3,
      stepNode_leaf eng mixedBinaryTape _ ⟨0, by decide⟩ rfl,
      stepNode_leaf eng mixedBinaryTape _ ⟨1, by decide⟩ rfl]
  simp only [stepNode, h2]
  cases eng.opNeedsGrad [eng.freezeKeep true true, eng.freezeKeep false true]
  · simp [mixedInitGrad]
  · simp only [↓reduceIte, mixed_edges_2, List.foldl_cons, List.foldl_nil, applyEdge, h0, h1]
    cases eng.freezeKeep true true <;> cases eng.freezeKeep false true <;>
      simp [mixedInitGrad]

/-- Planted fault 1a refutation: if `freeze_base_weights` freezes a trained weight
    (`faultFreezeTrainedEngine`), `FrozenBaseGradSpec` is FALSE (`0 ≠ 1`). -/
theorem fault_freeze_trained_refutes_spec : ¬ FrozenBaseGradSpec faultFreezeTrainedEngine := by
  intro hspec
  have h1 := (hspec mixedBinaryTape mixedTrained mixedOrigReq (mixedInitGrad 0 1)
    (fun _ => 1) witnessHyper (witnessOptState _)).1 ⟨0, by decide⟩ rfl rfl rfl
  have hval := congrFun h1 ⟨0, by decide⟩
  rw [mixedBinaryTape_runBackward_0, mixedBinaryTape_adjoint_0] at hval
  change (0 : ℝ) = 0 + 1 at hval
  norm_num at hval

/-- Planted fault 1b refutation: if the backward pass drops new gradient writes for trained
    weights in BOTH passes (`faultDropNewGradEngine`), `FrozenBaseGradSpec` is FALSE (`0 ≠ 1`).
    Note: a statement that only compared frozen vs. unfrozen would miss this fault. -/
theorem fault_drop_new_grad_refutes_spec : ¬ FrozenBaseGradSpec faultDropNewGradEngine := by
  intro hspec
  have h1 := (hspec mixedBinaryTape mixedTrained mixedOrigReq (mixedInitGrad 0 1)
    (fun _ => 1) witnessHyper (witnessOptState _)).1 ⟨0, by decide⟩ rfl rfl rfl
  have hval := congrFun h1 ⟨0, by decide⟩
  rw [mixedBinaryTape_runBackward_0, mixedBinaryTape_adjoint_0] at hval
  change (0 : ℝ) = 0 + 1 at hval
  norm_num at hval

/-- Planted fault 2 refutation: if an op with one frozen input and one trained input is
    skipped (`faultSkipMixedOpEngine`, using `&&` instead of `||`), `FrozenBaseGradSpec`
    is FALSE (`0 ≠ 1`). -/
theorem fault_skip_mixed_op_refutes_spec : ¬ FrozenBaseGradSpec faultSkipMixedOpEngine := by
  intro hspec
  have h1 := (hspec mixedBinaryTape mixedTrained mixedOrigReq (mixedInitGrad 0 1)
    (fun _ => 1) witnessHyper (witnessOptState _)).1 ⟨0, by decide⟩ rfl rfl rfl
  have hval := congrFun h1 ⟨0, by decide⟩
  rw [mixedBinaryTape_runBackward_0, mixedBinaryTape_adjoint_0] at hval
  change (0 : ℝ) = 0 + 1 at hval
  norm_num at hval

/-- Planted fault 3a refutation: if `accumulate_grad` drops a pre-existing accumulated
    gradient (`faultDropOldGradEngine`, overwriting with `g_new` instead of `g_old + g_new`),
    `FrozenBaseGradSpec` is FALSE (`3 ≠ 5`).
    Note: a statement that only compared frozen vs. unfrozen would miss this fault. -/
theorem fault_drop_old_grad_refutes_spec : ¬ FrozenBaseGradSpec faultDropOldGradEngine := by
  intro hspec
  have h1 := (hspec mixedBinaryTape mixedTrained mixedOrigReq (mixedInitGrad 2 3)
    (fun _ => 1) witnessHyper (witnessOptState _)).1 ⟨0, by decide⟩ rfl rfl rfl
  have hval := congrFun h1 ⟨0, by decide⟩
  rw [mixedBinaryTape_runBackward_0, mixedBinaryTape_adjoint_0] at hval
  change (3 : ℝ) = 2 + 3 at hval
  norm_num at hval

/-- 4-node fan-out tape (zero initial parameter gradient, trained leaf 0 feeds both
    op 1 and op 2, summed at op 3): tests intra-pass accumulation `g_old + g_new`. -/
def fanoutTape : GradTape (fun (_ : Fin 4) => 1) where
  edges
    | ⟨0, _⟩ => []
    | ⟨1, _⟩ => [⟨⟨0, by decide⟩, (by decide : 0 < 1), id⟩]
    | ⟨2, _⟩ => [⟨⟨0, by decide⟩, (by decide : 0 < 2), id⟩]
    | ⟨3, _⟩ => [⟨⟨1, by decide⟩, (by decide : 1 < 3), id⟩,
                 ⟨⟨2, by decide⟩, (by decide : 2 < 3), id⟩]

def fanoutTrained : Fin 4 → Bool
  | ⟨0, _⟩ => true
  | _ => false

def fanoutInitGrad : GradMap (fun (_ : Fin 4) => 1)
  | ⟨3, _⟩ => fun _ => 1
  | _ => fun _ => 0

private lemma fanout_reqFlag_0 :
    reqFlag faultDropOldGradEngine fanoutTape
      (freezeReq faultDropOldGradEngine fanoutTrained fanoutTrained) ⟨0, by decide⟩ = true := by
  rw [reqFlag_leaf _ _ _ rfl]; rfl

private lemma fanout_reqFlag_1 :
    reqFlag faultDropOldGradEngine fanoutTape
      (freezeReq faultDropOldGradEngine fanoutTrained fanoutTrained) ⟨1, by decide⟩ = true := by
  rw [reqFlag_cons _ _ _ rfl]
  simp only [List.map_cons, List.map_nil]
  rw [fanout_reqFlag_0]; rfl

private lemma fanout_reqFlag_2 :
    reqFlag faultDropOldGradEngine fanoutTape
      (freezeReq faultDropOldGradEngine fanoutTrained fanoutTrained) ⟨2, by decide⟩ = true := by
  rw [reqFlag_cons _ _ _ rfl]
  simp only [List.map_cons, List.map_nil]
  rw [fanout_reqFlag_0]; rfl

private lemma fanout_reqFlag_3 :
    reqFlag faultDropOldGradEngine fanoutTape
      (freezeReq faultDropOldGradEngine fanoutTrained fanoutTrained) ⟨3, by decide⟩ = true := by
  rw [reqFlag_cons _ _ _ rfl]
  simp only [List.map_cons, List.map_nil]
  rw [fanout_reqFlag_1, fanout_reqFlag_2]; rfl

private lemma fanout_edges_1 :
    fanoutTape.edges ⟨1, by decide⟩ = [⟨⟨0, by decide⟩, (by decide : 0 < 1), id⟩] := rfl

private lemma fanout_edges_2 :
    fanoutTape.edges ⟨2, by decide⟩ = [⟨⟨0, by decide⟩, (by decide : 0 < 2), id⟩] := rfl

private lemma fanout_edges_3 :
    fanoutTape.edges ⟨3, by decide⟩ =
      [⟨⟨1, by decide⟩, (by decide : 1 < 3), id⟩,
       ⟨⟨2, by decide⟩, (by decide : 2 < 3), id⟩] := rfl

/-- Planted fault 3b refutation: even with zero initial parameter gradients (`g0 = 0`),
    dropping old gradients during single-pass fan-out makes `FrozenBaseGradSpec` FALSE
    (`1 ≠ 2`). -/
theorem fault_drop_old_grad_fanout_refutes_spec : ¬ FrozenBaseGradSpec faultDropOldGradEngine := by
  intro hspec
  have h1 := (hspec fanoutTape fanoutTrained fanoutTrained fanoutInitGrad
    (fun _ => 1) witnessHyper (witnessOptState _)).1 ⟨0, by decide⟩ rfl rfl rfl
  have hval := congrFun h1 ⟨0, by decide⟩
  have h3 : adjoint fanoutTape fanoutInitGrad ⟨3, by decide⟩ = fun _ => 1 := by
    funext c; rw [adjoint_eq, sum_fin4_mk]
    simp [fanoutTape, fanoutInitGrad, edgeContrib]
  have h2 : adjoint fanoutTape fanoutInitGrad ⟨2, by decide⟩ = fun _ => 1 := by
    funext c; rw [adjoint_eq, sum_fin4_mk, h3]
    simp [fanoutTape, fanoutInitGrad, edgeContrib]
  have h1a : adjoint fanoutTape fanoutInitGrad ⟨1, by decide⟩ = fun _ => 1 := by
    funext c; rw [adjoint_eq, sum_fin4_mk, h3]
    simp [fanoutTape, fanoutInitGrad, edgeContrib]
  have hadj0 : adjoint fanoutTape fanoutInitGrad ⟨0, by decide⟩ ⟨0, by decide⟩ = 2 := by
    rw [adjoint_eq, sum_fin4_mk, h1a, h2]
    simp [fanoutTape, fanoutInitGrad, edgeContrib]
    norm_num
  have hlhs :
      runBackward faultDropOldGradEngine fanoutTape
        (freezeReq faultDropOldGradEngine fanoutTrained fanoutTrained)
        fanoutInitGrad ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by
    rw [runBackward_4, stepNode_leaf faultDropOldGradEngine fanoutTape _ ⟨0, by decide⟩ rfl]
    simp only [stepNode, fanout_reqFlag_1, fanout_reqFlag_2, fanout_reqFlag_3, ↓reduceIte]
    simp only [fanout_edges_1, fanout_edges_2, fanout_edges_3, List.foldl_cons, List.foldl_nil]
    simp only [applyEdge, fanout_reqFlag_0, fanout_reqFlag_1, fanout_reqFlag_2, ↓reduceIte]
    simp [faultDropOldGradEngine, fanoutInitGrad]
  rw [hlhs, hadj0] at hval
  norm_num at hval

/-! ## Concrete numerical witness examples -/

/-- Witness 1: Mixed frozen/trained binary op with prior accumulated gradient `g_old = 2`
    and upstream gradient `3` gives exact gradient `5` on the trained leaf and leaves
    the frozen leaf at `0`. -/
example :
    runBackward realEngine mixedBinaryTape
        (freezeReq realEngine mixedTrained mixedOrigReq)
        (mixedInitGrad 2 3) ⟨0, by decide⟩ ⟨0, by decide⟩ = 5 ∧
    runBackward realEngine mixedBinaryTape
        (freezeReq realEngine mixedTrained mixedOrigReq)
        (mixedInitGrad 2 3) ⟨1, by decide⟩ ⟨0, by decide⟩ = 0 := by
  constructor
  · have h := frozen_base_grad_eq_adjoint mixedBinaryTape mixedTrained mixedOrigReq
      (mixedInitGrad 2 3) ⟨0, by decide⟩ rfl rfl rfl
    rw [congrFun h ⟨0, by decide⟩, mixedBinaryTape_adjoint_0]
    norm_num
  · have h := frozen_base_untrained_untouched mixedBinaryTape mixedTrained mixedOrigReq
      (mixedInitGrad 2 3) ⟨1, by decide⟩ rfl rfl
    simpa [mixedInitGrad] using congrFun h ⟨0, by decide⟩

/-- Witness 2: Scalar 1×1×1×1 LoRA projection with `X = 2`, frozen `W = 5`, trained `A = 3`,
    `B = 4`, scale `s = 1/2`, upstream `dY = 6`, prior `gA0 = 1, gB0 = 2, gX0 = 3, gW0 = 0`:
    - `grad_A = 1 + (1/2 * 6 * 4) * 2 = 25`
    - `grad_B = 2 + (1/2 * 6) * (2 * 3) = 20`
    - `grad_X = 3 + 6 * 5 + (1/2 * 6 * 4) * 3 = 69`
    - `grad_W = 0` (untouched). -/
example :
    runBackward realEngine
      (loraProjTape 1 1 1 1 (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2))
      (freezeReq realEngine (loraProjTrained true) (loraProjOrigReq true))
      (loraProjInitGrad 1 1 1 1 (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6))
      ⟨2, by decide⟩ ⟨0, by decide⟩ = 25 ∧
    runBackward realEngine
      (loraProjTape 1 1 1 1 (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2))
      (freezeReq realEngine (loraProjTrained true) (loraProjOrigReq true))
      (loraProjInitGrad 1 1 1 1 (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6))
      ⟨3, by decide⟩ ⟨0, by decide⟩ = 20 ∧
    runBackward realEngine
      (loraProjTape 1 1 1 1 (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2))
      (freezeReq realEngine (loraProjTrained true) (loraProjOrigReq true))
      (loraProjInitGrad 1 1 1 1 (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6))
      ⟨0, by decide⟩ ⟨0, by decide⟩ = 69 ∧
    runBackward realEngine
      (loraProjTape 1 1 1 1 (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2))
      (freezeReq realEngine (loraProjTrained true) (loraProjOrigReq true))
      (loraProjInitGrad 1 1 1 1 (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6))
      ⟨1, by decide⟩ ⟨0, by decide⟩ = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hA := adapter_proj_frozen_base_grad_A 1 1 1 1 true
      (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2)
      (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6)
      ⟨0, by decide⟩ ⟨0, by decide⟩
    simp only [Fin.sum_univ_one] at hA
    norm_num at hA
    exact hA
  · have hB := adapter_proj_frozen_base_grad_B 1 1 1 1 true
      (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2)
      (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6)
      ⟨0, by decide⟩ ⟨0, by decide⟩
    simp only [Fin.sum_univ_one] at hB
    norm_num at hB
    exact hB
  · have hX := adapter_proj_frozen_base_grad_X 1 1 1 1
      (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2)
      (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6)
      ⟨0, by decide⟩ ⟨0, by decide⟩
    simp only [Fin.sum_univ_one] at hX
    norm_num at hX
    exact hX
  · have hw := adapter_proj_frozen_base_grad_W_untouched 1 1 1 1 true
      (fun _ => 2) (fun _ => 5) (fun _ => 3) (fun _ => 4) (1 / 2)
      (fun _ => 3) (fun _ => 0) (fun _ => 1) (fun _ => 2) (fun _ => 6)
    exact congrFun hw ⟨0, by decide⟩

/-- Witness 3: End-to-end AdamW step on the mixed-input tape (`g_old = 0, seed = 1`,
    `lr = 1, beta1 = 0, beta2 = 0, eps = 1, wd = 0`): trained parameter moves from
    `0` to `-1/2` identically in frozen and unfrozen modes, while frozen base stays `0`. -/
example :
    loraOptStep witnessHyper
      (trainedActiveLeaf mixedBinaryTape mixedTrained mixedOrigReq) (fun _ => 1)
      (runBackward realEngine mixedBinaryTape
        (freezeReq realEngine mixedTrained mixedOrigReq) (mixedInitGrad 0 1))
      (witnessOptState _) =
    loraOptStep witnessHyper
      (trainedActiveLeaf mixedBinaryTape mixedTrained mixedOrigReq) (fun _ => 1)
      (runBackward realEngine mixedBinaryTape mixedOrigReq (mixedInitGrad 0 1))
      (witnessOptState _) ∧
    (loraOptStep witnessHyper
      (trainedActiveLeaf mixedBinaryTape mixedTrained mixedOrigReq) (fun _ => 1)
      (runBackward realEngine mixedBinaryTape
        (freezeReq realEngine mixedTrained mixedOrigReq) (mixedInitGrad 0 1))
      (witnessOptState _)).theta ⟨0, by decide⟩ ⟨0, by decide⟩ = -(1 / 2 : ℝ) ∧
    (loraOptStep witnessHyper
      (trainedActiveLeaf mixedBinaryTape mixedTrained mixedOrigReq) (fun _ => 1)
      (runBackward realEngine mixedBinaryTape
        (freezeReq realEngine mixedTrained mixedOrigReq) (mixedInitGrad 0 1))
      (witnessOptState _)).theta ⟨1, by decide⟩ ⟨0, by decide⟩ = 0 := by
  refine ⟨frozen_base_opt_step_eq_unfrozen _ _ _ _ _ _ _, ?_, ?_⟩
  · have hg := frozen_base_grad_eq_adjoint mixedBinaryTape mixedTrained mixedOrigReq
      (mixedInitGrad 0 1) ⟨0, by decide⟩ rfl rfl rfl
    have hg0 : runBackward realEngine mixedBinaryTape
        (freezeReq realEngine mixedTrained mixedOrigReq) (mixedInitGrad 0 1)
        ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by
      rw [congrFun hg ⟨0, by decide⟩, mixedBinaryTape_adjoint_0]
      norm_num
    have hact :
        trainedActiveLeaf mixedBinaryTape mixedTrained mixedOrigReq ⟨0, by decide⟩ = true := rfl
    have hclip :
        clipTrainedGrads (trainedActiveLeaf mixedBinaryTape mixedTrained mixedOrigReq)
          witnessHyper.maxNorm
          (scaleTrainedGrads (trainedActiveLeaf mixedBinaryTape mixedTrained mixedOrigReq)
            (fun _ => 1)
            (runBackward realEngine mixedBinaryTape
              (freezeReq realEngine mixedTrained mixedOrigReq) (mixedInitGrad 0 1)))
          ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by
      simp only [clipTrainedGrads, clipScale, scaleTrainedGrads, witnessHyper, hact,
                 ↓reduceIte, hg0, mul_one]
    have hlr : adamwLrT witnessHyper 1 = 1 := by
      simp [adamwLrT, witnessHyper]
    have hth : adamwTheta1 witnessHyper 1 0 0 0 1 = -(1 / 2 : ℝ) := by
      rw [adamwTheta1, hlr]
      simp [adamwM1, adamwV1, witnessHyper]
      norm_num
    simp only [loraOptStep, witnessOptState, zeroGrad, hact, ↓reduceIte, hclip]
    exact hth
  · have hb := frozen_base_opt_step_preserves_base_weights mixedBinaryTape mixedTrained
      mixedOrigReq (mixedInitGrad 0 1) (fun _ => 1) witnessHyper (witnessOptState _)
      ⟨1, by decide⟩ rfl
    simpa [witnessOptState, zeroGrad] using congrFun hb ⟨0, by decide⟩

end ProvableContracts.LoRAFrozenBase
