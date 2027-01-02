/-!
# SHACL Fail-Closed Verdict Lattice

Mathlib-free Lean 4 core proofs for the fail-closed SHACL validation gate
exit-code lattice (`contracts/shacl-engine-v1.yaml`).
-/

namespace ProvableContracts.Theorems.Shacl.VerdictLattice

/-- Fail-closed gate exit lattice matching `ontology/verdict.rs`:
    `conforms` (0) < `violation` (1) < `malformed` (2) < `refused` (3). -/
inductive Verdict where
  | conforms : Verdict
  | violation : Verdict
  | malformed : Verdict
  | refused : Verdict
  deriving DecidableEq, Repr

/-- Core three-valued contract verdict (`pass | unknown | fail`). -/
inductive CoreVerdict where
  | pass : CoreVerdict
  | unknown : CoreVerdict
  | fail : CoreVerdict
  deriving DecidableEq, Repr

def Verdict.exitCode : Verdict → Nat
  | .conforms => 0
  | .violation => 1
  | .malformed => 2
  | .refused => 3

def Verdict.toCoreVerdict : Verdict → CoreVerdict
  | .conforms => .pass
  | .violation => .fail
  | .malformed => .unknown
  | .refused => .unknown

def Verdict.merge (a b : Verdict) : Verdict :=
  match a, b with
  | .refused, _ | _, .refused => .refused
  | .malformed, _ | _, .malformed => .malformed
  | .violation, _ | _, .violation => .violation
  | .conforms, .conforms => .conforms

theorem merge_comm (a b : Verdict) : a.merge b = b.merge a := by
  cases a <;> cases b <;> rfl

theorem merge_assoc (a b c : Verdict) : (a.merge b).merge c = a.merge (b.merge c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem merge_idem (a : Verdict) : a.merge a = a := by
  cases a <;> rfl

theorem merge_conforms_left (a : Verdict) : Verdict.conforms.merge a = a := by
  cases a <;> rfl

theorem merge_conforms_right (a : Verdict) : a.merge .conforms = a := by
  cases a <;> rfl

theorem merge_exitCode_eq_max (a b : Verdict) :
    (a.merge b).exitCode = max a.exitCode b.exitCode := by
  cases a <;> cases b <;> rfl

theorem merge_monotone (a₁ a₂ b₁ b₂ : Verdict)
    (ha : a₁.exitCode ≤ a₂.exitCode) (hb : b₁.exitCode ≤ b₂.exitCode) :
    (a₁.merge b₁).exitCode ≤ (a₂.merge b₂).exitCode := by
  rw [merge_exitCode_eq_max, merge_exitCode_eq_max]
  omega

theorem merge_monotone_left (a b : Verdict) : a.exitCode ≤ (a.merge b).exitCode := by
  cases a <;> cases b <;> decide

theorem merge_monotone_right (a b : Verdict) : b.exitCode ≤ (a.merge b).exitCode := by
  cases a <;> cases b <;> decide

theorem fail_closed_no_masking (a b : Verdict) (h : a ≠ .conforms) : a.merge b ≠ .conforms := by
  cases a <;> cases b <;> simp [Verdict.merge] at *

theorem violation_never_conforms (b : Verdict) : Verdict.violation.merge b ≠ .conforms := by
  cases b <;> decide

theorem refused_absorbs (b : Verdict) : Verdict.refused.merge b = .refused := by
  cases b <;> rfl

theorem toCoreVerdict_conforms_iff (a : Verdict) :
    a.toCoreVerdict = .pass ↔ a = .conforms := by
  cases a <;> simp [Verdict.toCoreVerdict]

theorem toCoreVerdict_malformed_unknown :
    Verdict.malformed.toCoreVerdict = .unknown := rfl

theorem toCoreVerdict_refused_unknown :
    Verdict.refused.toCoreVerdict = .unknown := rfl

end ProvableContracts.Theorems.Shacl.VerdictLattice
