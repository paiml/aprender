import Mathlib.Data.List.Basic

/-!
# Autograd Inference Tape — No-Grad State Preservation

Single-threaded deeply embedded model of `crates/aprender-core/src/autograd/`
(`mod.rs`, `graph.rs`, `ops/mod.rs`, `tensor.rs`) and the repaired inference entry
points (`setfit/classify.rs`, `setfit/artifact.rs`, `models/bert/cross_encoder.rs`).
The theorems hold for `Prog` programs in this model, which have no `clear_graph` or
enable-recording op, compute op payloads from numbers alone, and omit the
flag-dependent choice in `nn/linear.rs` (`Linear::forward` transposes live `weight`
when `requires_grad` is set, else uses cached `weight_t`). Thus the model matches the
Rust code only when `weight_t` equals the transpose of the live weight; correspondence
to the Rust code is test-witnessed, not proved.
-/

namespace ProvableContracts.Autograd

/-- Tensor value: payload and `requires_grad` flag (`autograd/tensor.rs`: `Tensor`). -/
structure Val (α : Type) where
  val : α
  grad : Bool

/-- Recorded tape entry: output index and input indices (`autograd/graph.rs`: `TapeEntry`). -/
structure Entry where
  out : ℕ
  inputs : List ℕ

/-- Thread-local autograd state: tape (`GRAPH`) and switch (`GRAD_ENABLED`)
    (`autograd/mod.rs`, `autograd/graph.rs`: `ComputationGraph`). -/
structure State where
  tape : List Entry
  on : Bool

/-- First-order deeply embedded programs over the thread-local autograd state
    (no `clear_graph` or enable-recording constructor is present in `Prog`):
    - `done`: normal return.
    - `op`: differentiable op computing its payload from argument numbers alone, then
      gating recording on `on && any arg grad` (`autograd/ops/mod.rs`: `Tensor::add`,
      `mul`, `matmul`, ...; `autograd/graph.rs`: `ComputationGraph::record`).
    - `branch`: data-dependent control flow reading only numbers, never flags or `on`.
      This omits the flag-dependent branch in `nn/linear.rs` (`Linear::forward` chooses
      live `weight.transpose()` vs cached `weight_t` on `weight.requires_grad_enabled()`),
      so the model matches the code only when `weight_t` equals the live weight transpose.
    - `noGrad`: guard (`autograd/mod.rs`: `no_grad`, `GradGuard`, `Drop::drop`).
    - `fail`: early `?` error or panic in the new guard (`setfit/classify.rs`,
      `setfit/artifact.rs`, `nn/inference_tape_tests.rs`); in Rust an `Err` return is a
      normal return, so only an unwinding panic breaks the pre-repair `no_grad`.
    - `attempt`: error/panic catch (`catch_unwind` / `match` in
      `nn/inference_tape_tests.rs`). -/
inductive Prog (α : Type) : Type where
  | done
  | op (f : List α → α) (args : List ℕ) (rest : Prog α)
  | branch (i : ℕ) (k : α → Prog α)
  | noGrad (body : Prog α) (rest : Prog α)
  | fail
  | attempt (body : Prog α) (rest : Prog α)

/-- Argument payloads selected from `env` at indices `args`. -/
def argVals {α : Type} (env : List (Val α)) (args : List ℕ) : List α :=
  args.filterMap (fun i => (env[i]?).map Val.val)

/-- True iff any in-bounds argument requires gradients (`autograd/ops/mod.rs`). -/
def argGrad {α : Type} (env : List (Val α)) (args : List ℕ) : Bool :=
  args.any (fun i => match env[i]? with | some v => v.grad | none => false)

/-- Operational semantics returning `(state, env, ok)`; `ok = false` marks error/panic. -/
def run {α : Type} : Prog α → State → List (Val α) → State × List (Val α) × Bool
  | .done, st, env => (st, env, true)
  | .op f args rest, st, env =>
    let req := st.on && argGrad env args
    let tape' := match req with
      | true => st.tape ++ [⟨env.length, args⟩]
      | false => st.tape
    run rest ⟨tape', st.on⟩ (env ++ [⟨f (argVals env args), req⟩])
  | .branch i k, st, env =>
    match env[i]? with
    | some v => run (k v.val) st env
    | none => (st, env, false)
  | .noGrad body rest, st, env =>
    let r := run body ⟨st.tape, false⟩ env
    let st₂ : State := ⟨r.1.tape, st.on⟩
    match r.2.2 with
    | true => run rest st₂ r.2.1
    | false => (st₂, r.2.1, false)
  | .fail, st, env => (st, env, false)
  | .attempt body rest, st, env =>
    let r := run body st env
    run rest r.1 r.2.1

/-- Repaired inference entry point: wraps `body` in `no_grad`
    (`setfit/classify.rs`: `classify`, `setfit/artifact.rs`: `embed` and probes,
    `models/bert/cross_encoder.rs`: `CrossEncoder::score`). -/
def repaired {α : Type} (body : Prog α) : Prog α :=
  .noGrad body .done

/-- State transition of one call to `p` with inputs `env` (locals dropped on return). -/
def call {α : Type} (p : Prog α) (env : List (Val α)) (st : State) : State :=
  (run p st env).1

/-- Iterate a state transition `n` times. -/
def iter (n : ℕ) (f : State → State) (st : State) : State :=
  match n with
  | 0 => st
  | n + 1 => f (iter n f st)

/-- Numerical payloads of `env`, discarding `requires_grad` flags. -/
def vals {α : Type} (env : List (Val α)) : List α :=
  env.map Val.val

private theorem run_branch_none {α : Type} (i : ℕ) (k : α → Prog α)
    (st : State) (env : List (Val α)) (h : env[i]? = none) :
    run (.branch i k) st env = (st, env, false) := by
  simp only [run, h]

private theorem run_branch_some {α : Type} (i : ℕ) (k : α → Prog α)
    (st : State) (env : List (Val α)) (v : Val α) (h : env[i]? = some v) :
    run (.branch i k) st env = run (k v.val) st env := by
  simp only [run, h]

/-- 1. Every `Prog` leaves `GRAD_ENABLED` as it found it, including after error/panic
    (`autograd/mod.rs`: `no_grad`, `GradGuard::drop`; no `Prog` can turn recording on). -/
theorem run_on {α : Type} (p : Prog α) (st : State) (env : List (Val α)) :
    (run p st env).1.on = st.on := by
  induction p generalizing st env with
  | done => rfl
  | op _ _ _ ih => exact ih _ _
  | branch i _ ih =>
    cases h : env[i]? with
    | none => rw [run_branch_none _ _ _ _ h]
    | some v => rw [run_branch_some _ _ _ _ _ h]; exact ih v.val st env
  | noGrad body _ _ ihr =>
    dsimp only [run]
    cases (run body ⟨st.tape, false⟩ env).2.2 with | false => rfl | true => exact ihr _ _
  | fail => rfl
  | attempt _ _ ihb ihr => dsimp only [run]; rw [ihr, ihb]

/-- 2. With `st.on = false`, no `Prog` changes the tape, including nested `noGrad`
    (`autograd/ops/mod.rs`: `is_grad_enabled()` gate; `Prog` has no `clear_graph`
    or enable-recording constructor). -/
theorem run_tape_of_off {α : Type} (p : Prog α) (st : State) (env : List (Val α))
    (hoff : st.on = false) : (run p st env).1.tape = st.tape := by
  induction p generalizing st env with
  | done => rfl
  | op _ _ _ ih => dsimp only [run]; rw [hoff]; exact ih ⟨st.tape, false⟩ _ rfl
  | branch i _ ih =>
    cases h : env[i]? with
    | none => rw [run_branch_none _ _ _ _ h]
    | some v => rw [run_branch_some _ _ _ _ _ h]; exact ih v.val st env hoff
  | noGrad body _ ihb ihr =>
    dsimp only [run]
    have hb : (run body ⟨st.tape, false⟩ env).1.tape = st.tape :=
      ihb ⟨st.tape, false⟩ env rfl
    cases (run body ⟨st.tape, false⟩ env).2.2 with
    | false => exact hb
    | true => exact (ihr ⟨(run body ⟨st.tape, false⟩ env).1.tape, st.on⟩ _ hoff).trans hb
  | fail => rfl
  | attempt body _ ihb ihr =>
    dsimp only [run]
    exact (ihr _ _ ((run_on body st env).trans hoff)).trans (ihb st env hoff)

example :
    (run (.op (fun xs => xs.foldl (· + ·) 0) [0] .done)
      ⟨[⟨0, [0]⟩], false⟩ [⟨(2 : ℕ), true⟩]).1.tape = [⟨0, [0]⟩] :=
  run_tape_of_off _ _ _ rfl

/-- 3. For every `body : Prog α`, `repaired body` leaves both `tape` and `on` unchanged,
    whether `on` was true or false and whether `body` succeeds or fails/panics (relies on
    `Prog` having no `clear_graph` or enable-recording constructor). -/
theorem inference_leaves_state {α : Type} (body : Prog α) (st : State) (env : List (Val α)) :
    (run (repaired body) st env).1 = st := by
  cases st with
  | mk tape on =>
    have ht : (run body ⟨tape, false⟩ env).1.tape = tape :=
      run_tape_of_off body ⟨tape, false⟩ env rfl
    dsimp only [repaired, run]
    cases (run body ⟨tape, false⟩ env).2.2 <;>
      exact congrArg (fun t => State.mk t on) ht

/-- Corollary (inside training): interleaving a repaired inference call (locals dropped)
    between two training segments yields the exact same result as omitting it. -/
theorem training_around_inference {α β : Type}
    (before after : Prog α) (infer : Prog β)
    (st : State) (envTrain : List (Val α)) (envInf : List (Val β)) :
    run after (call (repaired infer) envInf (run before st envTrain).1)
      (run before st envTrain).2.1 =
    run after (run before st envTrain).1 (run before st envTrain).2.1 := by
  dsimp only [call]; rw [inference_leaves_state]

/-- 4a. After `n` repeated calls to `repaired body`, tape length is unchanged
    (model construction/loading is outside `repaired body`). -/
theorem repaired_n_calls {α : Type} (n : ℕ) (body : Prog α)
    (env : List (Val α)) (st : State) :
    (iter n (call (repaired body) env) st).tape.length = st.tape.length := by
  induction n with
  | zero => rfl
  | succ _ ih => dsimp only [iter, call]; rw [inference_leaves_state]; exact ih

private theorem iter_call_on {α : Type} (n : ℕ) (p : Prog α)
    (env : List (Val α)) (st : State) : (iter n (call p env) st).on = st.on := by
  induction n with | zero => rfl | succ _ ih => exact (run_on p _ env).trans ih

private theorem run_tape_append_aux {α : Type} (p : Prog α)
    (st : State) (env : List (Val α)) :
    (run p st env).1.tape = st.tape ++ (run p ⟨[], st.on⟩ env).1.tape ∧
      (run p st env).2 = (run p ⟨[], st.on⟩ env).2 := by
  induction p generalizing st env with
  | done => exact ⟨(List.append_nil st.tape).symm, rfl⟩
  | op f args _ ih =>
    dsimp only [run]
    cases st.on && argGrad env args with
    | false => exact ih ⟨st.tape, st.on⟩ _
    | true =>
      rw [List.nil_append]
      have ⟨h1, h2⟩ := ih ⟨st.tape ++ [⟨env.length, args⟩], st.on⟩
        (env ++ [⟨f (argVals env args), true⟩])
      have ⟨h1', h2'⟩ := ih ⟨[⟨env.length, args⟩], st.on⟩
        (env ++ [⟨f (argVals env args), true⟩])
      exact ⟨by rw [h1, h1', List.append_assoc], h2.trans h2'.symm⟩
  | branch i _ ih =>
    cases h : env[i]? with
    | none =>
      rw [run_branch_none _ _ _ _ h, run_branch_none _ _ _ _ h]
      exact ⟨(List.append_nil st.tape).symm, rfl⟩
    | some v =>
      rw [run_branch_some _ _ _ _ _ h, run_branch_some _ _ _ _ _ h]
      exact ih v.val st env
  | noGrad body _ ihb ihr =>
    dsimp only [run]
    have ht₁ : (run body ⟨st.tape, false⟩ env).1.tape = st.tape :=
      run_tape_of_off body ⟨st.tape, false⟩ env rfl
    have ht₂ : (run body ⟨[], false⟩ env).1.tape = [] :=
      run_tape_of_off body ⟨[], false⟩ env rfl
    have hb2 : (run body ⟨st.tape, false⟩ env).2 = (run body ⟨[], false⟩ env).2 :=
      (ihb ⟨st.tape, false⟩ env).2
    have he := congrArg Prod.fst hb2
    rw [ht₁, ht₂, congrArg Prod.snd hb2]
    cases (run body ⟨[], false⟩ env).2.2 with
    | false => exact ⟨(List.append_nil st.tape).symm, congrArg (·, false) he⟩
    | true => rw [he]; exact ihr ⟨st.tape, st.on⟩ _
  | fail => exact ⟨(List.append_nil st.tape).symm, rfl⟩
  | attempt body _ ihb ihr =>
    dsimp only [run]
    have ⟨hb1, hb2⟩ := ihb st env
    have hon : (run body st env).1.on = st.on := run_on body st env
    have hon' : (run body ⟨[], st.on⟩ env).1.on = st.on := run_on body ⟨[], st.on⟩ env
    rw [congrArg Prod.fst hb2]
    have ⟨hr1, hr2⟩ := ihr (run body st env).1 (run body ⟨[], st.on⟩ env).2.1
    have ⟨hr1', hr2'⟩ := ihr (run body ⟨[], st.on⟩ env).1 (run body ⟨[], st.on⟩ env).2.1
    rw [hon] at hr1 hr2; rw [hon'] at hr1' hr2'
    exact ⟨by rw [hr1, hr1', hb1, List.append_assoc], hr2.trans hr2'.symm⟩

/-- 4b. A run appends to `st.tape` the exact entries it appends to an empty tape
    (`autograd/graph.rs`: `ComputationGraph::record` pushes to `self.tape`). -/
theorem run_tape_append {α : Type} (p : Prog α) (st : State) (env : List (Val α)) :
    (run p st env).1.tape = st.tape ++ (run p ⟨[], st.on⟩ env).1.tape :=
  (run_tape_append_aux p st env).1

/-- 4c. Without `no_grad`, `n` calls with recording on grow the tape to `size + n * k`,
    where `k` is the number of entries one call appends to an empty tape. -/
theorem old_n_calls {α : Type} (n : ℕ) (body : Prog α)
    (env : List (Val α)) (st : State) (hon : st.on = true) :
    (iter n (call body env) st).tape.length =
      st.tape.length + n * (run body ⟨[], true⟩ env).1.tape.length := by
  induction n with
  | zero => dsimp only [iter]; rw [Nat.zero_mul, Nat.add_zero]
  | succ _ ih =>
    dsimp only [iter, call]
    rw [run_tape_append, List.length_append, iter_call_on, hon, ih,
      Nat.add_mul, Nat.one_mul, Nat.add_assoc]

private def threeOpBody : Prog ℕ :=
  .op (fun xs => xs.foldl (· + ·) 0) [0]
    (.op (fun xs => xs.foldl (· + ·) 0) [1, 2]
      (.op (fun xs => xs.foldl (· + ·) 0) [3] .done))

example (tape : List Entry) :
    (iter 1000 (call threeOpBody [⟨1, true⟩, ⟨2, false⟩]) ⟨tape, true⟩).tape.length =
      tape.length + 3000 ∧
    (iter 1000 (call (repaired threeOpBody) [⟨1, true⟩, ⟨2, false⟩])
      ⟨tape, true⟩).tape.length = tape.length :=
  ⟨(old_n_calls 1000 threeOpBody _ ⟨tape, true⟩ rfl).trans
     (congrArg (fun k => tape.length + 1000 * k)
       (rfl : (run threeOpBody ⟨[], true⟩ [⟨1, true⟩, ⟨2, false⟩]).1.tape.length = 3)),
   repaired_n_calls 1000 threeOpBody _ ⟨tape, true⟩⟩

private theorem getElem?_val_eq {α : Type} {env₁ env₂ : List (Val α)}
    (h : vals env₁ = vals env₂) (i : ℕ) :
    (env₁[i]?).map Val.val = (env₂[i]?).map Val.val := by
  have h' : (env₁.map Val.val)[i]? = (env₂.map Val.val)[i]? := congrArg (·[i]?) h
  rw [List.getElem?_map, List.getElem?_map] at h'
  exact h'

/-- 5. Computed numbers and ok/fail status depend only on input numbers: independence from
    `on` and the tape matches `autograd/ops/mod.rs` (data is computed before checking
    `is_grad_enabled()`), whereas independence from `grad` flags holds in this model only
    because `Prog.branch` cannot read a flag. It omits `Linear::forward`'s weight-flag
    branch (`nn/linear.rs`) and matches the code only when `weight_t` equals the transpose
    of the live weight (optimizers in `nn/optim` mutate weights via `data_mut` without
    refreshing `weight_t`). -/
theorem run_values_indep {α : Type} (p : Prog α)
    (st₁ st₂ : State) (env₁ env₂ : List (Val α))
    (h : vals env₁ = vals env₂) :
    vals (run p st₁ env₁).2.1 = vals (run p st₂ env₂).2.1 ∧
      (run p st₁ env₁).2.2 = (run p st₂ env₂).2.2 := by
  induction p generalizing st₁ st₂ env₁ env₂ with
  | done => exact ⟨h, rfl⟩
  | op _ args _ ih =>
    dsimp only [run]
    have hxs : argVals env₁ args = argVals env₂ args :=
      congrArg (fun g => args.filterMap g) (funext (getElem?_val_eq h))
    apply ih
    dsimp only [vals] at h ⊢
    rw [List.map_append, List.map_append]; dsimp only [List.map]; rw [h, hxs]
  | branch i _ ih =>
    have hi := getElem?_val_eq h i
    cases h1 : env₁[i]? with
    | none =>
      cases h2 : env₂[i]? with
      | none =>
        rw [run_branch_none _ _ _ _ h1, run_branch_none _ _ _ _ h2]
        exact ⟨h, rfl⟩
      | some _ =>
        rw [h1, h2] at hi
        have hf : false = true := congrArg Option.isSome hi
        exact Bool.noConfusion hf
    | some v₁ =>
      cases h2 : env₂[i]? with
      | none =>
        rw [h1, h2] at hi
        have hf : true = false := congrArg Option.isSome hi
        exact Bool.noConfusion hf
      | some v₂ =>
        rw [run_branch_some _ _ _ _ _ h1, run_branch_some _ _ _ _ _ h2]
        rw [h1, h2] at hi
        rw [Option.some.inj (hi : some v₁.val = some v₂.val)]
        exact ih v₂.val st₁ st₂ env₁ env₂ h
  | noGrad body _ ihb ihr =>
    dsimp only [run]
    have ⟨hbv, hbo⟩ := ihb ⟨st₁.tape, false⟩ ⟨st₂.tape, false⟩ env₁ env₂ h
    rw [hbo]
    cases (run body ⟨st₂.tape, false⟩ env₂).2.2 with
    | false => exact ⟨hbv, rfl⟩
    | true => exact ihr _ _ _ _ hbv
  | fail => exact ⟨h, rfl⟩
  | attempt body _ ihb ihr =>
    dsimp only [run]; exact ihr _ _ _ _ (ihb st₁ st₂ env₁ env₂ h).1

example :
    let p : Prog ℕ := .op (fun xs => xs.foldl (· + ·) 0) [0] .done
    vals (run p ⟨[], true⟩ [⟨3, true⟩]).2.1 =
      vals (run p ⟨[⟨0, []⟩], false⟩ [⟨3, false⟩]).2.1 ∧
    (run p ⟨[], true⟩ [⟨3, true⟩]).2.2 =
      (run p ⟨[⟨0, []⟩], false⟩ [⟨3, false⟩]).2.2 :=
  run_values_indep _ _ _ _ _ rfl

example :
    let p : Prog ℕ := .op (fun xs => xs.foldl (· + ·) 0) [0] .done
    let env : List (Val ℕ) := [⟨3, true⟩]
    let rOn := run p ⟨[], true⟩ env
    let rOff := run p ⟨[], false⟩ env
    vals rOn.2.1 = vals rOff.2.1 ∧
      rOn.1.tape.length ≠ rOff.1.tape.length ∧
      rOn.2.1.map Val.grad ≠ rOff.2.1.map Val.grad :=
  ⟨rfl, fun h : (1 : ℕ) = 0 => Nat.noConfusion h,
    fun h : [true, true] = [true, false] =>
      Bool.noConfusion (List.cons.inj (List.cons.inj h).2).1⟩

/-- 6a. Every `Prog` preserves prior tape entries as a prefix of the resulting tape
    (`autograd/graph.rs`: `ComputationGraph::record` only appends; `Prog` has no
    `clear_graph`). -/
theorem run_tape_prefix {α : Type} (p : Prog α) (st : State) (env : List (Val α)) :
    List.IsPrefix st.tape (run p st env).1.tape :=
  ⟨(run p ⟨[], st.on⟩ env).1.tape, (run_tape_append p st env).symm⟩

/-- 6b. For any pure function `backward : List Entry → γ` over the tape (modelling the
    tape-reading pass `ComputationGraph::backward` without `ComputationGraph::tensors`),
    interleaving `repaired infer` between two training segments returns the same result
    as running them without it. -/
theorem backward_around_inference {α β γ : Type}
    (backward : List Entry → γ)
    (before after : Prog α) (infer : Prog β)
    (st : State) (envTrain : List (Val α)) (envInf : List (Val β)) :
    backward (run after (call (repaired infer) envInf (run before st envTrain).1)
      (run before st envTrain).2.1).1.tape =
    backward (run after (run before st envTrain).1
      (run before st envTrain).2.1).1.tape :=
  congrArg (fun r => backward r.1.tape)
    (training_around_inference before after infer st envTrain envInf)

/-- Pre-repair `no_grad` (`autograd/mod.rs` before `GradGuard`): restores `st.on` only on
    normal return (`ok = true`, which in Rust includes returning `Err`). On an unwinding
    panic (`ok = false` here), restoration is skipped and `GRAD_ENABLED` stays `false`. -/
def oldNoGrad {α : Type} (body : Prog α) (st : State) (env : List (Val α)) :
    State × List (Val α) × Bool :=
  let r := run body ⟨st.tape, false⟩ env
  match r.2.2 with
  | true => (⟨r.1.tape, st.on⟩, r.2.1, true)
  | false => (r.1, r.2.1, false)

/-- Concrete panicking body (`nn/inference_tape_tests.rs`: `no_grad_restores_flag_after_panic`). -/
def panicBody : Prog ℕ :=
  .op (fun xs => xs.foldl (· + ·) 0) [0, 1] .fail

/-- Concrete training op run after catching a panic. -/
def trainAddOp : Prog ℕ :=
  .op (fun xs => xs.foldl (· + ·) 0) [0, 1] .done

/-- 7. Pre-repair `no_grad` is broken on a panic: after a caught panic `GRAD_ENABLED` stays
    `false` and a following training op records nothing (tape stays empty, recording no entry
    for backward), whereas repaired `noGrad` (`GradGuard::drop`) restores `true` and records
    one entry. Note: `fail` covers both early `Err` and panic under `noGrad`, whereas in Rust
    an `Err` return is a normal return and only a panic breaks `oldNoGrad`. -/
theorem old_no_grad_broken_on_panic :
    (oldNoGrad panicBody ⟨[], true⟩ [⟨1, true⟩, ⟨2, true⟩]).1.on = false ∧
    (run trainAddOp (oldNoGrad panicBody ⟨[], true⟩ [⟨1, true⟩, ⟨2, true⟩]).1
      [⟨1, true⟩, ⟨2, true⟩]).1.tape = [] ∧
    (run (repaired panicBody) ⟨[], true⟩ [⟨1, true⟩, ⟨2, true⟩]).1.on = true ∧
    (run trainAddOp (run (repaired panicBody) ⟨[], true⟩ [⟨1, true⟩, ⟨2, true⟩]).1
      [⟨1, true⟩, ⟨2, true⟩]).1.tape.length = 1 :=
  ⟨rfl, rfl, rfl, rfl⟩

end ProvableContracts.Autograd
