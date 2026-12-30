/-!
# Hugging Face Release Ablation Gate

Mathlib-free Lean 4 core proofs for the fail-closed controlled ablation and
parity publication gate (`contracts/hf-release-ablation-v1.yaml`, PVHF-001 H0).
-/

namespace ProvableContracts.Theorems.Release.AblationGate

/-- Paired evaluation metrics for a release arm in basis points (`0..10000`). -/
structure ArmMetrics where
  cohortSize : Nat
  passBps : Nat
  retentionDropBps : Nat
  parityPass : Bool
  deriving DecidableEq, Repr

/-- Fail-closed publication gate for claiming ungated Arm 3 beats Arm 1 (SFT control). -/
def releaseApproved (arm1 arm3 : ArmMetrics) (minGainBps maxForgetBps : Nat) : Bool :=
  decide (arm1.cohortSize > 0) &&
  decide (arm1.cohortSize = arm3.cohortSize) &&
  decide (arm3.passBps ≥ arm1.passBps + minGainBps) &&
  decide (arm3.retentionDropBps ≤ maxForgetBps) &&
  arm1.parityPass &&
  arm3.parityPass

theorem approved_implies_aligned_cohorts (arm1 arm3 : ArmMetrics) (g f : Nat)
    (h : releaseApproved arm1 arm3 g f = true) :
    arm1.cohortSize > 0 ∧ arm1.cohortSize = arm3.cohortSize := by
  unfold releaseApproved at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hpos, heq⟩, _⟩, _⟩, _⟩, _⟩
  exact ⟨hpos, heq⟩

theorem approved_implies_strict_gain (arm1 arm3 : ArmMetrics) (g f : Nat)
    (hg : g > 0) (h : releaseApproved arm1 arm3 g f = true) :
    arm1.passBps < arm3.passBps := by
  unfold releaseApproved at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨_, _⟩, hgain⟩, _⟩, _⟩, _⟩
  omega

theorem approved_implies_retention_and_parity (arm1 arm3 : ArmMetrics) (g f : Nat)
    (h : releaseApproved arm1 arm3 g f = true) :
    arm3.retentionDropBps ≤ f ∧ arm1.parityPass = true ∧ arm3.parityPass = true := by
  unfold releaseApproved at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨_, _⟩, _⟩, hret⟩, hp1⟩, hp3⟩
  exact ⟨hret, hp1, hp3⟩

theorem mismatched_cohort_never_approved (arm1 arm3 : ArmMetrics) (g f : Nat)
    (hne : arm1.cohortSize ≠ arm3.cohortSize) :
    releaseApproved arm1 arm3 g f = false := by
  cases h : releaseApproved arm1 arm3 g f with
  | false => rfl
  | true =>
      have ⟨_, heq⟩ := approved_implies_aligned_cohorts arm1 arm3 g f h
      exact absurd heq hne

theorem parity_failure_never_approved (arm1 arm3 : ArmMetrics) (g f : Nat)
    (hfail : arm1.parityPass = false ∨ arm3.parityPass = false) :
    releaseApproved arm1 arm3 g f = false := by
  cases h : releaseApproved arm1 arm3 g f with
  | false => rfl
  | true =>
      have ⟨_, hp1, hp3⟩ := approved_implies_retention_and_parity arm1 arm3 g f h
      rcases hfail with h1 | h3
      · rw [hp1] at h1; cases h1
      · rw [hp3] at h3; cases h3

end ProvableContracts.Theorems.Release.AblationGate
