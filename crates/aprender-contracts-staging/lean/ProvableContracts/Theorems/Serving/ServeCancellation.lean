/-!
# APR Serve Cancellation & Two-Phase Stream Settlement (`apr-serve-cancellation-v1`)

Pure Core Lean 4 (zero Mathlib) formalization of `ASC-INV-001..007`:
- Top-of-loop `CancelToken` polling bounds (`ASC-INV-001`, `ASC-INV-002`).
- `CancelOnDrop` middleware guard semantics & normal-completion invariance (`ASC-INV-003`, `ASC-INV-005`).
- Streaming `streaming_token_sink` single-abandonment exit (`ASC-INV-004`).
- Dedicated-thread Q4K scheduler cancellation (`ASC-INV-006`).
- Exact 1:1 mirror of `crates/aprender-serve/src/api/stream_gate.rs` (`StreamSettlementGate` + `settle`, `ASC-INV-007`).
-/

namespace ProvableContracts.Theorems.Serving.ServeCancellation

/-! ### 1. Top-of-Loop Decode Cancellation (`ASC-INV-001`, `ASC-INV-002`, `ASC-INV-006`) -/

/-- Recursive model of a decode loop that polls `isCancelled` at the TOP of each step.
    Returns `(tokensGenerated, pollsMade)` after at most `remaining` steps starting from `step`. -/
def runDecodeFrom (step : Nat) (isCancelled : Nat → Bool) : Nat → Nat × Nat
  | 0 => (0, 0)
  | n + 1 =>
    if isCancelled step then
      (0, 1)
    else
      let (toks, polls) := runDecodeFrom (step + 1) isCancelled n
      (toks + 1, polls + 1)

/-- Run a decode loop with effective budget `min maxTokens ctxBudget`. -/
def runDecode (maxTokens ctxBudget : Nat) (isCancelled : Nat → Bool) : Nat × Nat :=
  runDecodeFrom 0 isCancelled (min maxTokens ctxBudget)

/-- Budgeted `CancelToken::with_budget(b)` poll predicate: returns `true` once `step ≥ b`. -/
def budgetPoll (b : Nat) (step : Nat) : Bool :=
  decide (b ≤ step)

/-- Uncancelled `CancelToken::never()` poll predicate. -/
def neverPoll (_step : Nat) : Bool := false

private theorem runDecodeFrom_never (step n : Nat) :
    runDecodeFrom step neverPoll n = (n, n) := by
  induction n generalizing step with
  | zero => rfl
  | succ n ih =>
    simp [runDecodeFrom, neverPoll, ih]

/-- ASC-INV-001: An uncancelled decode loop (`CancelToken::never()`) produces exactly
    `min maxTokens ctxBudget` tokens. -/
theorem uncancelled_decode_reaches_budget (maxTokens ctxBudget : Nat) :
    (runDecode maxTokens ctxBudget neverPoll).1 = min maxTokens ctxBudget := by
  unfold runDecode
  rw [runDecodeFrom_never]

private theorem runDecodeFrom_budget (step b n : Nat) :
    (runDecodeFrom step (budgetPoll b) n).1 = min n (b - step) ∧
    (runDecodeFrom step (budgetPoll b) n).2 ≤ (runDecodeFrom step (budgetPoll b) n).1 + 1 := by
  induction n generalizing step with
  | zero =>
    simp [runDecodeFrom]
  | succ n ih =>
    unfold runDecodeFrom
    by_cases h : b ≤ step
    · have hbp : budgetPoll b step = true := by simp [budgetPoll, h]
      rw [hbp]
      simp only [ite_true]
      omega
    · have hbp : budgetPoll b step = false := by simp [budgetPoll, h]
      rw [hbp]
      simp only [Bool.false_eq_true, ite_false]
      have ⟨h1, h2⟩ := ih (step + 1)
      omega

/-- ASC-INV-002: Cancellation is observed within one decode step: for any budget `b`,
    `tokens = min (min maxTokens ctxBudget) b ≤ b`, `polls ≤ tokens + 1`, and a
    pre-cancelled token (`b = 0`) performs zero decode work (`tokens = 0`). -/
theorem cancelled_decode_bounded_within_one_step (maxTokens ctxBudget b : Nat) :
    let res := runDecode maxTokens ctxBudget (budgetPoll b)
    res.1 = min (min maxTokens ctxBudget) b ∧
    res.1 ≤ b ∧
    res.2 ≤ res.1 + 1 ∧
    (b = 0 → res.1 = 0) := by
  dsimp only [runDecode]
  have ⟨h1, h2⟩ := runDecodeFrom_budget 0 b (min maxTokens ctxBudget)
  simp only [Nat.sub_zero] at h1
  refine ⟨h1, by omega, h2, fun hb => by subst hb; omega⟩

/-! ### 2. Middleware `CancelOnDrop` Guard & Normal-Completion Invariance (`ASC-INV-003`, `ASC-INV-005`) -/

/-- Shared cancellation token cell observed by both `CancelOnDrop` and the decode loop. -/
structure CancelToken where
  cancelled : Bool
  deriving DecidableEq, Repr

/-- State of the `CancelOnDrop` guard installed by `cancel_on_disconnect`, holding the shared `CancelToken`. -/
structure CancelGuard where
  armed : Bool
  token : CancelToken
  deriving DecidableEq, Repr

def CancelGuard.new : CancelGuard := { armed := true, token := { cancelled := false } }

def CancelGuard.disarm (g : CancelGuard) : CancelGuard :=
  { g with armed := false }

def CancelGuard.onDrop (g : CancelGuard) : CancelGuard :=
  if g.armed then { g with token := { cancelled := true } } else g

/-- Middleware state at decode step `step`: if the request future drops at `some b` and `step ≥ b`,
    `CancelGuard.onDrop` mutates the shared `token`; otherwise the guard remains in its current state. -/
def guardAtStep (g : CancelGuard) (dropAt : Option Nat) (step : Nat) : CancelGuard :=
  match dropAt with
  | none => g
  | some b => if b ≤ step then g.onDrop else g

/-- Run a handler under `cancel_on_disconnect` middleware with a shared `CancelGuard`/`CancelToken`:
    the decode loop polls `(guardAtStep g dropAt step).token.cancelled` at the top of every step.
    If the request completes (`dropAt = none`), the guard is disarmed before dropping and the
    handler's response is returned verbatim; if dropped at `some b`, the armed guard drops and
    sets the shared token's `cancelled := true`. -/
def runWithCancelMiddleware {α : Type} (maxTokens ctxBudget : Nat) (dropAt : Option Nat)
    (handler : Nat × Nat → α) : CancelGuard × (Nat × Nat) × Option α :=
  let g0 := CancelGuard.new
  let poll : Nat → Bool := fun step => (guardAtStep g0 dropAt step).token.cancelled
  let res := runDecode maxTokens ctxBudget poll
  match dropAt with
  | some _ => (g0.onDrop, res, none)
  | none => (g0.disarm.onDrop, res, some (handler res))

private theorem guardAtStep_some_eq_budgetPoll (b : Nat) :
    (fun step => (guardAtStep CancelGuard.new (some b) step).token.cancelled) = budgetPoll b := by
  funext step
  unfold guardAtStep CancelGuard.new CancelGuard.onDrop budgetPoll
  by_cases h : b ≤ step
  · simp [h]
  · simp [h]

private theorem guardAtStep_none_eq_neverPoll :
    (fun step => (guardAtStep CancelGuard.new none step).token.cancelled) = neverPoll := by
  rfl

/-- ASC-INV-003: Dropping an armed request future at step `b < min maxTokens ctxBudget` sets
    the shared `CancelToken.cancelled = true`, causing the decode loop polling that exact token
    to halt at `b < maxTokens` tokens within one poll step and yield no completed response. -/
theorem dropped_future_cancels_armed_guard {α : Type} (maxTokens ctxBudget b : Nat)
    (handler : Nat × Nat → α) (hdrop : b < min maxTokens ctxBudget) :
    let out := runWithCancelMiddleware maxTokens ctxBudget (some b) handler
    out.1.token.cancelled = true ∧
    out.2.1.1 = b ∧
    out.2.1.1 < maxTokens ∧
    out.2.1.2 ≤ out.2.1.1 + 1 ∧
    out.2.2 = none := by
  unfold runWithCancelMiddleware
  dsimp only
  rw [guardAtStep_some_eq_budgetPoll b]
  have ⟨h1, _, h3, _⟩ := cancelled_decode_bounded_within_one_step maxTokens ctxBudget b
  have hmin : min (min maxTokens ctxBudget) b = b := by omega
  rw [hmin] at h1
  refine ⟨rfl, h1, by omega, h3, rfl⟩

/-- ASC-INV-005: Normal request completion disarms the guard (shared `token.cancelled = false`
    after drop), produces the exact same `(tokens, polls)` as invoking the handler directly with
    `neverPoll`, and passes through the handler's response verbatim. -/
theorem completed_request_response_unchanged {α : Type} (maxTokens ctxBudget : Nat)
    (handler : Nat × Nat → α) :
    let out := runWithCancelMiddleware maxTokens ctxBudget none handler
    out.1.token.cancelled = false ∧
    out.2.1 = runDecode maxTokens ctxBudget neverPoll ∧
    out.2.2 = some (handler (runDecode maxTokens ctxBudget neverPoll)) := by
  unfold runWithCancelMiddleware
  dsimp only
  rw [guardAtStep_none_eq_neverPoll]
  exact ⟨rfl, rfl, rfl⟩

/-! ### 3. Streaming Sink Single-Abandonment Exit (`ASC-INV-004`) -/

/-- Recursive model of `openai_handlers::streaming_token_sink`: sends tokens while the
    receiver is open and breaks immediately on the FIRST failed send, recording 1 abandonment.
    Returns `(tokensEmitted, abandonmentsRecorded)`. -/
def runStreamFrom (step : Nat) (receiverOpen : Nat → Bool) : Nat → Nat × Nat
  | 0 => (0, 0)
  | n + 1 =>
    if receiverOpen step then
      let (emitted, aband) := runStreamFrom (step + 1) receiverOpen n
      (emitted + 1, aband)
    else
      (0, 1)

private theorem runStreamFrom_open (step n : Nat) (receiverOpen : Nat → Bool)
    (hopen : ∀ i, step ≤ i → i < step + n → receiverOpen i = true) :
    runStreamFrom step receiverOpen n = (n, 0) := by
  induction n generalizing step with
  | zero => rfl
  | succ n ih =>
    unfold runStreamFrom
    have h0 : receiverOpen step = true := hopen step (Nat.le_refl _) (by omega)
    rw [h0]
    simp only [ite_true]
    have ih' := ih (step + 1) (fun i hi1 hi2 => hopen i (by omega) (by omega))
    rw [ih']

private theorem runStreamFrom_drop_at (step k n : Nat) (receiverOpen : Nat → Bool)
    (hbefore : ∀ i, step ≤ i → i < step + k → receiverOpen i = true)
    (hdrop : receiverOpen (step + k) = false)
    (hk : k < n) :
    runStreamFrom step receiverOpen n = (k, 1) := by
  induction k generalizing step n with
  | zero =>
    cases n with
    | zero => omega
    | succ n =>
      unfold runStreamFrom
      simp only [Nat.add_zero] at hdrop
      rw [hdrop]
      rfl
  | succ k ih =>
    cases n with
    | zero => omega
    | succ n =>
      unfold runStreamFrom
      have h0 : receiverOpen step = true := hbefore step (Nat.le_refl _) (by omega)
      rw [h0]
      simp only [ite_true]
      have hrec := ih (step + 1) n
        (fun i hi1 hi2 => hbefore i (by omega) (by omega))
        (by simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hdrop)
        (by omega)
      rw [hrec]

/-- ASC-INV-004: An abandoned stream stops immediately after exactly one failed `on_token` send
    (`abandonments = 1`), while a stream read to completion records `0` abandonments. -/
theorem abandoned_stream_stops_after_one_failed_send
    (limit k : Nat) (receiverOpen : Nat → Bool)
    (hbefore : ∀ i, i < k → receiverOpen i = true)
    (hdrop : receiverOpen k = false)
    (hk : k < limit) :
    runStreamFrom 0 receiverOpen limit = (k, 1) ∧
    runStreamFrom 0 (fun _ => true) limit = (limit, 0) := by
  refine ⟨?_, ?_⟩
  · exact runStreamFrom_drop_at 0 k limit receiverOpen
      (fun i _ hi => hbefore i (by omega)) (by simpa using hdrop) hk
  · exact runStreamFrom_open 0 limit (fun _ => true) (fun _ _ _ => rfl)

/-! ### 4. Dedicated-Thread Q4K Scheduler Cancellation (`ASC-INV-006`) -/

/-- Q4K scheduler work item carrying `cancelBudget` as a required field. -/
structure Q4kWorkItem where
  maxTokens : Nat
  cancelBudget : Option Nat
  deriving DecidableEq, Repr

/-- Q4K decode stats: `(emittedTokens, decodeForwards, pollsMade)` where the first token comes
    from prefill and each subsequent token requires one decode forward pass after polling. -/
def runQ4kDecode (item : Q4kWorkItem) : Nat × Nat × Nat :=
  let (toks, polls) :=
    match item.cancelBudget with
    | none => runDecode item.maxTokens item.maxTokens neverPoll
    | some b => runDecode item.maxTokens item.maxTokens (budgetPoll b)
  (toks, toks - 1, polls)

/-- ASC-INV-006: A Q4K scheduler work item carrying `cancelBudget = some b` (`1 ≤ b < maxTokens`)
    emits exactly `b` tokens, performs `b - 1` decode forward passes, and polls `≤ b + 1` times. -/
theorem scheduler_thread_token_cancels_q4k_loop (maxTokens b : Nat)
    (hb1 : 1 ≤ b) (hblt : b < maxTokens) :
    let res := runQ4kDecode { maxTokens := maxTokens, cancelBudget := some b }
    res.1 = b ∧ res.2.1 = b - 1 ∧ res.2.2 ≤ b + 1 := by
  have ⟨h1, _, h3, _⟩ := cancelled_decode_bounded_within_one_step maxTokens maxTokens b
  simp only [runQ4kDecode]
  have hmin : min (min maxTokens maxTokens) b = b := by omega
  rw [hmin] at h1
  refine ⟨h1, by rw [h1], by omega⟩

/-! ### 5. Two-Phase Stream Settlement Gate (`ASC-INV-007`, exact mirror of `api/stream_gate.rs`) -/

inductive SettleAction where
  | ignoreStale
  | deferBackpressure
  | emitAndContinue
  | emitAndRetire
  | silenceAndRetire
  deriving DecidableEq, Repr

structure SettleDecision where
  action : SettleAction
  emitOutput : Bool
  retireKv : Bool
  consumeCredit : Bool
  backpressure : Bool
  deriving DecidableEq, Repr

def SettleDecision.fromAction : SettleAction → SettleDecision
  | .ignoreStale => ⟨.ignoreStale, false, false, false, false⟩
  | .deferBackpressure => ⟨.deferBackpressure, false, false, false, true⟩
  | .emitAndContinue => ⟨.emitAndContinue, true, false, true, false⟩
  | .emitAndRetire => ⟨.emitAndRetire, true, true, true, false⟩
  | .silenceAndRetire => ⟨.silenceAndRetire, false, true, false, false⟩

/-- Exact mirror of `stream_gate::settle`. -/
def settle (cur recv : Nat) (cancelled : Bool) (remaining : Nat)
    (finalChunk eos queueHasRoom : Bool) : SettleDecision :=
  let action :=
    if recv != cur then SettleAction.ignoreStale
    else if cancelled then SettleAction.silenceAndRetire
    else if !queueHasRoom then SettleAction.deferBackpressure
    else if finalChunk || eos || remaining == 0 then SettleAction.emitAndRetire
    else SettleAction.emitAndContinue
  SettleDecision.fromAction action

inductive GatePhase where
  | active
  | stopping
  | retired
  deriving DecidableEq, Repr

/-- Exact mirror of `stream_gate::StreamSettlementGate`. -/
structure StreamSettlementGate where
  inFlight : Option Nat
  nextTicket : Option Nat
  phase : GatePhase
  queueCapacity : Nat
  queueInFlight : Nat
  retiredCount : Nat
  deriving DecidableEq, Repr

def StreamSettlementGate.new (initialTicket queueCapacity : Nat) : StreamSettlementGate :=
  { inFlight := none
  , nextTicket := some initialTicket
  , phase := .active
  , queueCapacity := queueCapacity
  , queueInFlight := 0
  , retiredCount := 0 }

def StreamSettlementGate.stepInFlight (g : StreamSettlementGate) : Bool :=
  g.inFlight.isSome

def StreamSettlementGate.queueHasRoom (g : StreamSettlementGate) : Bool :=
  decide (g.queueInFlight < g.queueCapacity)

def StreamSettlementGate.beginStep (g : StreamSettlementGate) : StreamSettlementGate × Option Nat :=
  if g.phase != .active || g.inFlight.isSome then
    (g, none)
  else
    match g.nextTicket with
    | none => (g, none)
    | some t => ({ g with inFlight := some t, nextTicket := some (t + 1) }, some t)

def StreamSettlementGate.requestStop (g : StreamSettlementGate) : StreamSettlementGate × Bool :=
  if g.phase != .active then
    (g, false)
  else if g.inFlight.isSome then
    ({ g with phase := .stopping }, false)
  else
    ({ g with phase := .retired, retiredCount := g.retiredCount + 1 }, true)

def StreamSettlementGate.releaseCredit (g : StreamSettlementGate) (count : Nat) : StreamSettlementGate :=
  { g with queueInFlight := g.queueInFlight - count }

def StreamSettlementGate.onStepComplete (g : StreamSettlementGate)
    (recv remaining : Nat) (finalChunk eos : Bool) : StreamSettlementGate × SettleDecision :=
  if g.phase == .retired then
    (g, SettleDecision.fromAction .ignoreStale)
  else
    match g.inFlight with
    | none => (g, SettleDecision.fromAction .ignoreStale)
    | some active =>
      let d := settle active recv (g.phase == .stopping) remaining finalChunk eos g.queueHasRoom
      let q' := g.queueInFlight + if d.consumeCredit then 1 else 0
      let g' :=
        if d.retireKv then
          { g with queueInFlight := q', phase := .retired, inFlight := none, retiredCount := g.retiredCount + 1 }
        else if d.action == .emitAndContinue then
          { g with queueInFlight := q', inFlight := none }
        else
          { g with queueInFlight := q' }
      (g', d)

/-- Inductive safety invariant for `StreamSettlementGate`. -/
structure ValidGate (g : StreamSettlementGate) : Prop where
  retiredBound : g.retiredCount ≤ 1
  retiredPhaseIff : g.phase = .retired ↔ g.retiredCount = 1
  retiredNoInFlight : g.phase = .retired → g.inFlight = none
  queueBound : g.queueInFlight ≤ g.queueCapacity

private theorem valid_new (t cap : Nat) : ValidGate (StreamSettlementGate.new t cap) := by
  refine ⟨Nat.zero_le 1, ?_, ?_, Nat.zero_le _⟩
  · simp [StreamSettlementGate.new]
  · simp [StreamSettlementGate.new]

private theorem valid_beginStep (g : StreamSettlementGate) (hv : ValidGate g) :
    ValidGate (g.beginStep).1 := by
  unfold StreamSettlementGate.beginStep
  by_cases hguard : (g.phase != .active || g.inFlight.isSome) = true
  · rw [hguard]; exact hv
  · simp only [hguard, Bool.false_eq_true, ite_false]
    cases hnt : g.nextTicket with
    | none => exact hv
    | some t =>
      have hact : g.phase = .active := by
        cases hp : g.phase <;> simp [hp] at hguard ⊢
      refine ⟨hv.retiredBound, ?_, ?_, hv.queueBound⟩
      · simpa [hact] using hv.retiredPhaseIff
      · intro hret; rw [hact] at hret; cases hret

private theorem valid_requestStop (g : StreamSettlementGate) (hv : ValidGate g) :
    ValidGate (g.requestStop).1 := by
  unfold StreamSettlementGate.requestStop
  cases hp : g.phase with
  | active =>
    have hrc0 : g.retiredCount = 0 := by
      have hne : g.retiredCount ≠ 1 := fun h1 => by
        have := hv.retiredPhaseIff.mpr h1
        rw [hp] at this; cases this
      have := hv.retiredBound
      omega
    cases hinf : g.inFlight with
    | some t =>
      simp only [bne_self_eq_false, Bool.false_eq_true, ite_false, Option.isSome_some, ite_true]
      refine ⟨hv.retiredBound, ?_, ?_, hv.queueBound⟩
      · simp [hrc0]
      · intro h; cases h
    | none =>
      simp only [bne_self_eq_false, Bool.false_eq_true, ite_false, Option.isSome_none]
      refine ⟨by dsimp; omega, ?_, ?_, hv.queueBound⟩
      · simp [hrc0]
      · intro _; rfl
  | stopping =>
    simp only [bne_iff_ne, ne_eq, reduceCtorEq, not_false_eq_true, ite_true]
    exact hv
  | retired =>
    simp only [bne_iff_ne, ne_eq, reduceCtorEq, not_false_eq_true, ite_true]
    exact hv

private theorem valid_releaseCredit (g : StreamSettlementGate) (count : Nat) (hv : ValidGate g) :
    ValidGate (g.releaseCredit count) :=
  ⟨hv.retiredBound, hv.retiredPhaseIff, hv.retiredNoInFlight, Nat.le_trans (Nat.sub_le _ _) hv.queueBound⟩

private theorem valid_onStepComplete (g : StreamSettlementGate) (hv : ValidGate g)
    (recv remaining : Nat) (finalChunk eos : Bool) :
    ValidGate (g.onStepComplete recv remaining finalChunk eos).1 := by
  cases g with
  | mk inFlight nextTicket phase queueCapacity queueInFlight retiredCount =>
    unfold StreamSettlementGate.onStepComplete
    cases phase with
    | retired => exact hv
    | active =>
      have hrc0 : retiredCount = 0 := by
        have hne : retiredCount ≠ 1 := fun h1 => by
          have := hv.retiredPhaseIff.mpr h1; cases this
        have hrb : retiredCount ≤ 1 := hv.retiredBound; omega
      cases inFlight with
      | none => exact hv
      | some active =>
        dsimp only [beq_iff_eq, reduceCtorEq, ite_false]
        unfold settle
        by_cases hneq : (recv != active) = true
        · simp only [hneq, ite_true, SettleDecision.fromAction, Bool.false_eq_true, ite_false,
            Nat.add_zero]
          exact hv
        · simp only [hneq, Bool.false_eq_true, ite_false]
          by_cases hroom : decide (queueInFlight < queueCapacity) = true
          · have hqlt : queueInFlight < queueCapacity := of_decide_eq_true hroom
            simp only [StreamSettlementGate.queueHasRoom, hroom, Bool.not_true, Bool.false_eq_true, ite_false]
            by_cases hterm : (finalChunk || eos || remaining == 0) = true
            · simp only [hterm, ite_true, SettleDecision.fromAction]
              exact ⟨by dsimp; omega, by simp [hrc0], fun _ => rfl, by dsimp; omega⟩
            · simp only [hterm, Bool.false_eq_true, ite_false, SettleDecision.fromAction]
              exact ⟨hv.retiredBound, by simp [hrc0], (fun h => by cases h), by dsimp; omega⟩
          · have hroomf : decide (queueInFlight < queueCapacity) = false := Bool.eq_false_iff.mpr hroom
            simp only [StreamSettlementGate.queueHasRoom, hroomf, Bool.not_false, ite_true,
              SettleDecision.fromAction]
            exact hv
    | stopping =>
      have hrc0 : retiredCount = 0 := by
        have hne : retiredCount ≠ 1 := fun h1 => by
          have := hv.retiredPhaseIff.mpr h1; cases this
        have hrb : retiredCount ≤ 1 := hv.retiredBound; omega
      cases inFlight with
      | none => exact hv
      | some active =>
        dsimp only [beq_iff_eq, reduceCtorEq, ite_false]
        unfold settle
        by_cases hneq : (recv != active) = true
        · simp only [hneq, ite_true, SettleDecision.fromAction, Bool.false_eq_true, ite_false,
            Nat.add_zero]
          exact hv
        · simp only [hneq, Bool.false_eq_true, ite_false, beq_self_eq_true, ite_true,
            SettleDecision.fromAction]
          exact ⟨by dsimp; omega, by simp [hrc0], fun _ => rfl, hv.queueBound⟩

/-- ASC-INV-007: Complete two-phase stream settlement invariant:
    1. `requestStop` preserves `retiredCount` whenever a step is in flight or `phase ≠ active`.
    2. `requestStop` retires immediately (`Active → Retired`, `retiredCount + 1`) when idle.
    3. `onStepComplete` on a `Retired` gate returns `IgnoreStale` with zero state mutation.
    4. Exact `retireKv` characterization for `settle`.
    5. `ValidGate` (`retiredCount ≤ 1` and `queueInFlight ≤ queueCapacity`) holds on `new` and
       is preserved by `beginStep`, `requestStop`, `releaseCredit`, and `onStepComplete`. -/
theorem two_phase_stream_settlement_invariants
    (g : StreamSettlementGate) (hv : ValidGate g)
    (recv remaining count : Nat) (finalChunk eos : Bool) :
    ((g.stepInFlight = true ∨ g.phase ≠ .active) → (g.requestStop).1.retiredCount = g.retiredCount) ∧
    (g.phase = .active → g.stepInFlight = false →
      (g.requestStop).1.phase = .retired ∧ (g.requestStop).1.retiredCount = g.retiredCount + 1) ∧
    (g.phase = .retired →
      (g.onStepComplete recv remaining finalChunk eos) = (g, SettleDecision.fromAction .ignoreStale)) ∧
    (∀ cur cancelled queueHasRoom,
      (settle cur recv cancelled remaining finalChunk eos queueHasRoom).retireKv = true ↔
        (recv = cur ∧ (cancelled = true ∨
          (queueHasRoom = true ∧ (finalChunk = true ∨ eos = true ∨ remaining = 0))))) ∧
    (g.retiredCount ≤ 1 ∧ g.queueInFlight ≤ g.queueCapacity) ∧
    ValidGate (g.beginStep).1 ∧
    ValidGate (g.requestStop).1 ∧
    ValidGate (g.releaseCredit count) ∧
    ValidGate (g.onStepComplete recv remaining finalChunk eos).1 := by
  refine ⟨?_, ?_, ?_, ?_, ⟨hv.retiredBound, hv.queueBound⟩,
    valid_beginStep g hv, valid_requestStop g hv, valid_releaseCredit g count hv,
    valid_onStepComplete g hv recv remaining finalChunk eos⟩
  · intro h
    unfold StreamSettlementGate.requestStop StreamSettlementGate.stepInFlight at *
    cases hp : g.phase <;> cases hinf : g.inFlight <;> simp_all
  · intro hp hinf
    unfold StreamSettlementGate.requestStop StreamSettlementGate.stepInFlight at *
    simp [hp, hinf]
  · intro hp
    unfold StreamSettlementGate.onStepComplete
    simp [hp]
  · intro cur cancelled queueHasRoom
    unfold settle
    by_cases heq : recv = cur
    · subst heq
      cases cancelled <;> cases queueHasRoom <;> cases finalChunk <;> cases eos <;>
        cases remaining <;> simp [SettleDecision.fromAction]
    · have hne : (recv != cur) = true := bne_iff_ne.mpr heq
      simp [hne, heq, SettleDecision.fromAction]

end ProvableContracts.Theorems.Serving.ServeCancellation
