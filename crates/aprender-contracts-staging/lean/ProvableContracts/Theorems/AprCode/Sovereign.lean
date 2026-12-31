/-!
# APR-CODE Sovereign Agent Contracts

Mathlib-free Lean 4 core proofs for `contracts/apr-code-sovereign-v1.yaml`
(`PV-CODE-001`, `PV-CODE-002`, `PV-CODE-004`, `PV-CODE-005`).
-/

namespace ProvableContracts.Theorems.AprCode.Sovereign

/-- Network egress policy matching `sovereign/airgap.rs`. -/
inductive NetworkPolicy where
  | localAirGap
  | explicitRemote
  deriving DecidableEq, Repr

/-- Endpoint classification matching `sovereign/airgap.rs`. -/
inductive EndpointKind where
  | loopbackOnly
  | unixSocket
  | externalNetwork
  deriving DecidableEq, Repr

/-- Evaluate `PV-CODE-001`: telemetry is always blocked, and `localAirGap` blocks external egress. -/
def allowEgress : NetworkPolicy → EndpointKind → Bool → Bool
  | _, _, true => false
  | .localAirGap, .externalNetwork, false => false
  | .localAirGap, .loopbackOnly, false => true
  | .localAirGap, .unixSocket, false => true
  | .explicitRemote, _, false => true

theorem airgap_blocks_external (telemetry : Bool) :
    allowEgress .localAirGap .externalNetwork telemetry = false := by
  cases telemetry <;> rfl

theorem telemetry_always_blocked (mode : NetworkPolicy) (endpoint : EndpointKind) :
    allowEgress mode endpoint true = false := by
  cases mode <;> cases endpoint <;> rfl

theorem pv_code_001_airgap_and_telemetry
    (telemetry : Bool) (mode : NetworkPolicy) (endpoint : EndpointKind) :
    allowEgress .localAirGap .externalNetwork telemetry = false ∧
    allowEgress mode endpoint true = false :=
  ⟨airgap_blocks_external telemetry, telemetry_always_blocked mode endpoint⟩

/-- Per-turn prompt accounting and served model identity matching `sovereign/receipt.rs`. -/
structure PromptReceipt where
  inputBytesSent : Nat
  inputBytesConsumed : Nat
  promptSha256 : String
  actualModelSha256 : String
  deriving DecidableEq, Repr

/-- Pure receipt verdict matching `sovereign/receipt.rs`. -/
inductive TurnReceiptVerdict where
  | ok
  | inputNotConsumed
  | missingPromptHash
  | modelRerouteDetected
  deriving DecidableEq, Repr

/-- Lowercase ASCII hex digit predicate (`0-9`, `a-f`). -/
def isLowerHexChar (c : Char) : Bool :=
  decide ((48 ≤ c.toNat ∧ c.toNat ≤ 57) ∨ (97 ≤ c.toNat ∧ c.toNat ≤ 102))

/-- Canonical 64-character lowercase ASCII hex SHA-256 digest predicate. -/
def isValidSha256Hex (s : String) : Bool :=
  decide (s.length = 64) && s.toList.all isLowerHexChar

/-- Classify a `PromptReceipt` against an expected pinned lowercase `model_sha256`. -/
def classifyTurnReceipt (r : PromptReceipt) (expectedModelSha256 : String) : TurnReceiptVerdict :=
  if r.inputBytesConsumed = r.inputBytesSent then
    if isValidSha256Hex r.promptSha256 = true then
      if isValidSha256Hex expectedModelSha256 = true then
        if isValidSha256Hex r.actualModelSha256 = true then
          if r.actualModelSha256 = expectedModelSha256 then .ok
          else .modelRerouteDetected
        else .modelRerouteDetected
      else .modelRerouteDetected
    else .missingPromptHash
  else .inputNotConsumed

theorem drop_triggers_not_consumed
    (r : PromptReceipt) (expectedModelSha256 : String)
    (hdrop : r.inputBytesConsumed < r.inputBytesSent) :
    classifyTurnReceipt r expectedModelSha256 = .inputNotConsumed := by
  have hne : r.inputBytesConsumed ≠ r.inputBytesSent := by omega
  unfold classifyTurnReceipt
  rw [if_neg hne]

theorem ok_implies_integrity
    (r : PromptReceipt) (expectedModelSha256 : String)
    (hok : classifyTurnReceipt r expectedModelSha256 = .ok) :
    r.inputBytesConsumed = r.inputBytesSent
      ∧ isValidSha256Hex r.promptSha256 = true
      ∧ isValidSha256Hex r.actualModelSha256 = true
      ∧ r.actualModelSha256 = expectedModelSha256 := by
  unfold classifyTurnReceipt at hok
  by_cases hbytes : r.inputBytesConsumed = r.inputBytesSent
  · rw [if_pos hbytes] at hok
    by_cases hprompt : isValidSha256Hex r.promptSha256 = true
    · rw [if_pos hprompt] at hok
      by_cases hexp : isValidSha256Hex expectedModelSha256 = true
      · rw [if_pos hexp] at hok
        by_cases hactual : isValidSha256Hex r.actualModelSha256 = true
        · rw [if_pos hactual] at hok
          by_cases hmatch : r.actualModelSha256 = expectedModelSha256
          · exact ⟨hbytes, hprompt, hactual, hmatch⟩
          · rw [if_neg hmatch] at hok; cases hok
        · rw [if_neg hactual] at hok; cases hok
      · rw [if_neg hexp] at hok; cases hok
    · rw [if_neg hprompt] at hok; cases hok
  · rw [if_neg hbytes] at hok; cases hok

theorem ok_iff_integrity
    (r : PromptReceipt) (expectedModelSha256 : String) :
    classifyTurnReceipt r expectedModelSha256 = .ok ↔
      (r.inputBytesConsumed = r.inputBytesSent
        ∧ isValidSha256Hex r.promptSha256 = true
        ∧ isValidSha256Hex r.actualModelSha256 = true
        ∧ r.actualModelSha256 = expectedModelSha256) := by
  constructor
  · exact ok_implies_integrity r expectedModelSha256
  · rintro ⟨hbytes, hprompt, hactual, hmatch⟩
    unfold classifyTurnReceipt
    have hexp : isValidSha256Hex expectedModelSha256 = true := hmatch ▸ hactual
    rw [if_pos hbytes, if_pos hprompt, if_pos hexp, if_pos hactual, if_pos hmatch]

/-- Canonical path zone classification matching `sovereign/sandbox.rs`. -/
inductive PathZone where
  | workspaceWritable
  | readOnlyEvalSuite
  | readOnlyContractPin
  | outsideWorkspace
  deriving DecidableEq, Repr

/-- Evaluate `PV-CODE-004`: writes are permitted strictly inside `workspaceWritable`. -/
def allowWrite : PathZone → Bool
  | .workspaceWritable => true
  | .readOnlyEvalSuite => false
  | .readOnlyContractPin => false
  | .outsideWorkspace => false

theorem readonly_eval_immutable : allowWrite .readOnlyEvalSuite = false := rfl
theorem contract_pin_immutable : allowWrite .readOnlyContractPin = false := rfl
theorem outside_workspace_blocked : allowWrite .outsideWorkspace = false := rfl

theorem allowWrite_true_iff (z : PathZone) :
    allowWrite z = true ↔ z = .workspaceWritable := by
  cases z <;> simp [allowWrite]

/-- Verification receipt outcome matching `sovereign/sandbox.rs`. -/
structure TaskOutcome where
  verifierRan : Bool
  verifierExitCode : Int
  evalSuiteDigestIntact : Bool
  deriving DecidableEq, Repr

/-- Evaluate `PV-CODE-005`: pass iff verifier ran, exited 0, and eval digest is intact. -/
def isVerifiedPass (o : TaskOutcome) : Bool :=
  o.verifierRan && decide (o.verifierExitCode = 0) && o.evalSuiteDigestIntact

theorem pass_requires_measured_green (o : TaskOutcome)
    (hpass : isVerifiedPass o = true) :
    o.verifierRan = true ∧ o.verifierExitCode = 0 ∧ o.evalSuiteDigestIntact = true := by
  unfold isVerifiedPass at hpass
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hpass
  exact ⟨hpass.1.1, hpass.1.2, hpass.2⟩

theorem pass_iff_measured_green (o : TaskOutcome) :
    isVerifiedPass o = true ↔
      (o.verifierRan = true ∧ o.verifierExitCode = 0 ∧ o.evalSuiteDigestIntact = true) := by
  unfold isVerifiedPass
  simp only [Bool.and_eq_true, decide_eq_true_eq, and_assoc]

theorem unmeasured_never_passes (o : TaskOutcome)
    (hunmeasured : o.verifierRan = false) :
    isVerifiedPass o = false := by
  unfold isVerifiedPass
  rw [hunmeasured]
  rfl

end ProvableContracts.Theorems.AprCode.Sovereign
