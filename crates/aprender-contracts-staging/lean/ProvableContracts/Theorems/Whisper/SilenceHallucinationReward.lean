set_option autoImplicit false

/-!
# PV-WAPR-005: Silence Hallucination & Anti-Skip Reward Soundness (`WAPR-SOVEREIGN-001`)

Pure core Lean 4 proof (zero Mathlib, complete proofs) formalizing the deterministic
GRPO speech verifier reward (`src/cli/verify.rs`):
1. `reward_bounded`: reward is always in `[0, 1000]`.
2. `silence_hallucination_zero_reward`: any emitted token on calibrated silence yields 0.
3. `unverified_fixture_zero_reward`: missing or unverified fixtures never yield non-zero reward.
-/

namespace ProvableContracts.Theorems.Whisper.SilenceHallucinationReward

structure AsrEvalResult where
  fixtureVerified : Bool
  isSilence : Bool
  emittedTokens : Nat
  werBps : Nat
  maxAllowedWerBps : Nat
  deriving DecidableEq, Repr

def scoreAsrRlvr (r : AsrEvalResult) : Nat :=
  if !r.fixtureVerified then
    0
  else if r.isSilence then
    if r.emittedTokens = 0 then 1000 else 0
  else if r.werBps ≤ r.maxAllowedWerBps then
    min (1000 - (r.werBps / 10)) 1000
  else
    0

theorem reward_bounded (r : AsrEvalResult) :
    scoreAsrRlvr r ≤ 1000 := by
  unfold scoreAsrRlvr
  split
  · exact Nat.zero_le 1000
  · split
    · split
      · exact Nat.le_refl 1000
      · exact Nat.zero_le 1000
    · split
      · exact Nat.min_le_right _ 1000
      · exact Nat.zero_le 1000

/-- Any hallucinated token on calibrated silence yields strictly 0 reward. -/
theorem silence_hallucination_zero_reward (r : AsrEvalResult)
    (hSil : r.isSilence = true)
    (hTok : 0 < r.emittedTokens) :
    scoreAsrRlvr r = 0 := by
  unfold scoreAsrRlvr
  have hne : r.emittedTokens ≠ 0 := Nat.ne_of_gt hTok
  cases hFix : r.fixtureVerified <;> simp [hFix, hSil, hne]

/-- Missing or unverified fixtures never produce a vacuous pass or non-zero reward. -/
theorem unverified_fixture_zero_reward (r : AsrEvalResult)
    (h : r.fixtureVerified = false) :
    scoreAsrRlvr r = 0 := by
  unfold scoreAsrRlvr
  simp [h]

end ProvableContracts.Theorems.Whisper.SilenceHallucinationReward
