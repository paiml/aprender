/-!
# Agent Loop Contract — Termination, State Machine, Compaction, Sandbox, Safety, Ordering
Pure Lean 4 core proofs for `contracts/batuta/agent-loop-v1.yaml` (all 8 of 8 obligations).
-/
namespace ProvableContracts.Theorems.Agent.AgentLoop
structure LoopState where
  iter : Nat
  cost : Nat
def stepLoop (maxIter budget : Nat) (stepCost : Nat → Nat) (s : LoopState) : LoopState :=
  if s.iter < maxIter ∧ s.cost + stepCost s.iter ≤ budget then ⟨s.iter + 1, s.cost + stepCost s.iter⟩ else s
def runLoop (fuel maxIter budget : Nat) (stepCost : Nat → Nat) (s : LoopState) : LoopState :=
  match fuel with | 0 => s | n + 1 => runLoop n maxIter budget stepCost (stepLoop maxIter budget stepCost s)
/-- `AL0479-TERM-001`: loop preserves iteration/cost bounds and reaches a fixed point within `maxIter - s.iter` steps. -/
theorem loop_termination_sound (fuel maxIter budget : Nat) (stepCost : Nat → Nat) (s : LoopState) :
    (s.iter ≤ maxIter → s.cost ≤ budget →
      (runLoop fuel maxIter budget stepCost s).iter ≤ maxIter ∧
      (runLoop fuel maxIter budget stepCost s).cost ≤ budget) ∧
    (maxIter - s.iter ≤ fuel →
      stepLoop maxIter budget stepCost (runLoop fuel maxIter budget stepCost s) =
        runLoop fuel maxIter budget stepCost s) := by
  have hfix : ∀ (n : Nat) (st : LoopState), stepLoop maxIter budget stepCost st = st →
      runLoop n maxIter budget stepCost st = st := by
    intro n; induction n with | zero => intro _ _; rfl | succ k ih => intro st h; simpa [runLoop, h] using ih st h
  have hbd : ∀ (n : Nat) (st : LoopState), st.iter ≤ maxIter → st.cost ≤ budget →
      (runLoop n maxIter budget stepCost st).iter ≤ maxIter ∧ (runLoop n maxIter budget stepCost st).cost ≤ budget := by
    intro n; induction n with
    | zero => intro st hi hc; exact ⟨hi, hc⟩
    | succ k ih => intro st hi hc; unfold runLoop stepLoop; split; (next h => exact ih _ (by dsimp; omega) h.2); exact ih _ hi hc
  have hterm : ∀ (k : Nat) (st : LoopState), maxIter - st.iter ≤ k →
      stepLoop maxIter budget stepCost (runLoop k maxIter budget stepCost st) = runLoop k maxIter budget stepCost st := by
    intro k; induction k with
    | zero => intro st hk; unfold runLoop stepLoop; rw [if_neg]; omega
    | succ n ih =>
      intro st hk; unfold runLoop
      by_cases h : st.iter < maxIter ∧ st.cost + stepCost st.iter ≤ budget
      · have hs : stepLoop maxIter budget stepCost st = ⟨st.iter + 1, st.cost + stepCost st.iter⟩ := by unfold stepLoop; exact if_pos h
        rw [hs]; exact ih _ (by dsimp; omega)
      · have hs : stepLoop maxIter budget stepCost st = st := by unfold stepLoop; exact if_neg h
        rw [hs, hfix n st hs]; exact hs
  exact ⟨hbd fuel s, hterm fuel s⟩
inductive AgentState | idle | perceive | reason | act | remember | done | failed deriving DecidableEq
inductive AgentEvent | userMessage | memoryRecalled | toolUse | endTurn | toolResult | success | guardTriggered deriving DecidableEq
def stepState : AgentState → AgentEvent → Option AgentState
  | .idle, .userMessage => some .perceive | .perceive, .memoryRecalled => some .reason
  | .reason, .toolUse => some .act | .reason, .endTurn => some .remember
  | .act, .toolResult => some .reason | .remember, .success => some .done
  | .done, _ | .failed, _ => none | _, .guardTriggered => some .failed | _, _ => none
inductive Reachable : AgentState → AgentState → Prop where
  | refl (s : AgentState) : Reachable s s
  | step {s₁ s₂ s₃ : AgentState} {e : AgentEvent} : stepState s₁ e = some s₂ → Reachable s₂ s₃ → Reachable s₁ s₃
/-- `AL0479-SM-002`: `failed` and `done` are absorbing and any non-guard transition from `act` returns to `reason`. -/
theorem agent_state_machine_sound :
    (∀ s : AgentState, Reachable .failed s → s = .failed) ∧
    (∀ s : AgentState, Reachable .done s → s = .done) ∧
    (∀ (e : AgentEvent) (s : AgentState), e ≠ .guardTriggered → stepState .act e = some s → s = .reason) := by
  refine ⟨fun s h => by cases h with | refl => rfl | step hs _ => simp [stepState] at hs,
          fun s h => by cases h with | refl => rfl | step hs _ => simp [stepState] at hs, ?_⟩
  intro e s hg hs; cases e <;> simp [stepState] at hs <;> first | exact hs.symm | exact absurd rfl hg
structure Context where
  sys : Nat
  msgs : List Nat
def tokenCount (c : Context) : Nat := c.sys + c.msgs.sum
def trim (budget : Nat) : List Nat → List Nat
  | [] => []
  | m :: ms => if m + ms.sum ≤ budget then m :: ms else trim budget ms
def compact (window : Nat) (c : Context) : Context := ⟨c.sys, trim (window - c.sys) c.msgs⟩
/-- `AL0479-INV-003` & `AL0479-IDEM-006`: context compaction obeys `window`, preserves `sys`, and is idempotent. -/
theorem context_compaction_sound (window : Nat) (c : Context) :
    (c.sys ≤ window → tokenCount (compact window c) ≤ window ∧ (compact window c).sys = c.sys) ∧
    compact window (compact window c) = compact window c := by
  have hsum : ∀ (b : Nat) (ms : List Nat), (trim b ms).sum ≤ b := by
    intro b ms; induction ms with | nil => simp [trim] | cons m rest ih => simp only [trim]; split; (next h => simpa [List.sum_cons] using h); exact ih
  have hle : ∀ (b : Nat) (ms : List Nat), ms.sum ≤ b → trim b ms = ms := by
    intro b ms h; cases ms with | nil => rfl | cons m rest => simp only [trim, List.sum_cons] at h ⊢; rw [if_pos h]
  refine ⟨fun hsys => ⟨by have := hsum (window - c.sys) c.msgs; unfold tokenCount compact; dsimp; omega, rfl⟩, ?_⟩
  unfold compact; simp only [hle _ _ (hsum _ _)]
structure ToolCall where
  res : Nat
  isWrite : Bool
def parallelSafe (c₁ c₂ : ToolCall) : Prop := c₁.res ≠ c₂.res ∨ (c₁.isWrite = false ∧ c₂.isWrite = false)
inductive HookStage | preHook | capCheck | execute | postHook deriving DecidableEq
inductive HookVerdict | allow | block deriving DecidableEq
def runHookPipeline (preV capV : HookVerdict) (_toolOk : Bool) : List HookStage :=
  match preV, capV with | .block, _ => [.preHook] | .allow, .block => [.preHook, .capCheck] | .allow, .allow => [.preHook, .capCheck, .execute, .postHook]
/-- `AL0479-INV-005`, `AL0479-FRM-007`, `AL0479-ORD-008`: no write-write race, append prefix frame, and hook ordering. -/
theorem parallel_recovery_hooks_sound {α : Type} (c₁ c₂ : ToolCall) (ms : List α) (m : α) (capV : HookVerdict) (toolOk : Bool) :
    (parallelSafe c₁ c₂ → c₁.isWrite = true → c₂.isWrite = true → c₁.res ≠ c₂.res) ∧
    (∀ (i : Nat) (hi : i < ms.length), (ms ++ [m])[i]'(by simp; omega) = ms[i]) ∧
    runHookPipeline .allow .allow toolOk = [.preHook, .capCheck, .execute, .postHook] ∧
    HookStage.execute ∉ runHookPipeline .block capV toolOk := by
  refine ⟨fun hsafe hw₁ _ => by rcases hsafe with hne | ⟨hr₁, _⟩; exact hne; simp [hw₁] at hr₁,
          fun i hi => List.getElem_append_left hi, rfl, by simp [runHookPipeline]⟩
inductive PrivacyTier | sovereign | priv | standard deriving DecidableEq
inductive McpTransport | stdio | sse | webSocket deriving DecidableEq
inductive CapKind | localOp | fileWrite (path : Nat) | network (host : Nat) deriving DecidableEq
structure SandboxManifest where
  privacy : PrivacyTier
  hasRemoteModel : Bool
  mcpTransports : List McpTransport
  granted : List CapKind
  allowedPaths : List Nat
  allowedHosts : List Nat
def manifestValid (m : SandboxManifest) : Bool :=
  match m.privacy with
  | .sovereign => !m.hasRemoteModel && m.mcpTransports.all (· == .stdio) | _ => true
def capAllowed (m : SandboxManifest) (c : CapKind) : Bool :=
  m.granted.contains c && match c with
  | .localOp => true | .fileWrite p => m.allowedPaths.contains p
  | .network h => m.privacy != .sovereign && m.allowedHosts.contains h
inductive DispatchResult | executed (egress : Nat) | permError deriving DecidableEq
def dispatchTool (m : SandboxManifest) (c : CapKind) : DispatchResult :=
  if capAllowed m c then match c with | .network _ => .executed 1 | _ => .executed 0 else .permError
def egressOf : DispatchResult → Nat | .executed n => n | .permError => 0
def traceEgress (m : SandboxManifest) (calls : List CapKind) : Nat :=
  (calls.map (fun c => egressOf (dispatchTool m c))).sum
/-- `AL0479-INV-004`: Sovereign tier rejects remote models/network MCP, denies all network calls even if granted, returns `permError` on unauthorized calls, and emits zero network egress syscalls across any tool trace. -/
theorem sandbox_enforcement_sound (m : SandboxManifest) (c : CapKind) (h : Nat) (calls : List CapKind) :
    (m.privacy = .sovereign → manifestValid m = true →
      m.hasRemoteModel = false ∧ ∀ t ∈ m.mcpTransports, t = .stdio) ∧
    (capAllowed m c = false → dispatchTool m c = .permError) ∧
    (m.privacy = .sovereign →
      capAllowed m (.network h) = false ∧ dispatchTool m (.network h) = .permError) ∧
    (m.privacy = .sovereign → traceEgress m calls = 0) := by
  have hnet : m.privacy = .sovereign → capAllowed m (.network h) = false := fun hp => by simp [capAllowed, hp]
  have hstep : ∀ (x : CapKind), m.privacy = .sovereign → egressOf (dispatchTool m x) = 0 := by
    intro x hp; cases x with
    | localOp | fileWrite _ => unfold dispatchTool; split <;> rfl
    | network k => simp [dispatchTool, capAllowed, hp, egressOf]
  refine ⟨fun hp hv => by simp [manifestValid, hp, Bool.and_eq_true, List.all_eq_true] at hv; exact ⟨hv.1, fun t ht => hv.2 t ht⟩,
    fun hd => by simp [dispatchTool, hd], fun hp => ⟨hnet hp, by simp [dispatchTool, hnet hp]⟩, fun hp => by
      induction calls with
      | nil => rfl
      | cons x xs ih => simp [traceEgress, List.map_cons, List.sum_cons, hstep x hp]; exact ih⟩
end ProvableContracts.Theorems.Agent.AgentLoop
