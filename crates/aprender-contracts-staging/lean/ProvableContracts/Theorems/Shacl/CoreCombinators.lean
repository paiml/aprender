import ProvableContracts.Theorems.Shacl.VerdictLattice

/-!
# SHACL Core Combinators, Severities, Recursive Refusal & QVS Disjointness

Mathlib-free Lean 4 core proofs separating W3C SHACL 1.0 §3.6.1.1 report
conformance (`sh:conforms = results.isEmpty`) from CLI exit-code policy,
verifying fail-closed recursive-shape re-entry refusal, and proving QVS
disjointness counting monotonicity (`contracts/shacl-engine-v1.yaml`).
-/

namespace ProvableContracts.Theorems.Shacl.CoreCombinators

open ProvableContracts.Theorems.Shacl.VerdictLattice

/-- All three W3C SHACL 1.0 validation result severities. -/
inductive Severity where
  | violation : Severity
  | warning : Severity
  | info : Severity
  deriving DecidableEq, Repr

/-- Pure W3C SHACL 1.0 §3.6.1.1 report conformance: `true` iff no results emitted. -/
def w3cConforms (results : List Severity) : Bool :=
  results.isEmpty

/-- CLI exit-code policy mapping a W3C validation report to [`Verdict`]. -/
inductive ExitPolicy where
  | strictSeverity : ExitPolicy
  | violationOnly : ExitPolicy
  deriving DecidableEq, Repr

/-- Pure policy mapping from W3C results to fail-closed [`Verdict`]. -/
def policyVerdict (pol : ExitPolicy) (results : List Severity) : Verdict :=
  match pol with
  | .strictSeverity => if results.isEmpty then .conforms else .violation
  | .violationOnly => if results.any (fun s => s == .violation) then .violation else .conforms

theorem w3c_conforms_iff_empty (rs : List Severity) :
    w3cConforms rs = true ↔ rs = [] := by
  cases rs <;> simp [w3cConforms]

theorem warning_only_not_w3c_conforms :
    w3cConforms [.warning] = false := rfl

theorem violationOnly_policy_conforms_on_warning_only :
    policyVerdict .violationOnly [.warning] = .conforms := rfl

theorem strictSeverity_policy_matches_w3c (rs : List Severity) :
    policyVerdict .strictSeverity rs = .conforms ↔ w3cConforms rs = true := by
  cases rs <;> simp [policyVerdict, w3cConforms]

/-- Canonical recursive-shape re-entry guard (`(shapeId, focusId)` active stack).
    Re-entering an active pair immediately refuses with `.refused` (exit 3)
    without provisional caching. -/
def evalShapeGuard (active : List (Nat × Nat)) (key : Nat × Nat) (inner : Verdict) : Verdict :=
  if key ∈ active then .refused else inner

theorem recursive_reentry_refuses (active : List (Nat × Nat)) (key : Nat × Nat)
    (inner : Verdict) (h : key ∈ active) :
    evalShapeGuard active key inner = .refused := by
  simp [evalShapeGuard, h]

theorem recursive_reentry_never_masked (active : List (Nat × Nat)) (key : Nat × Nat)
    (inner other : Verdict) (h : key ∈ active) :
    (evalShapeGuard active key inner).merge other = .refused := by
  rw [recursive_reentry_refuses active key inner h]
  exact refused_absorbs other

/-- QVS disjointness counting mode: counts values matching `targetShape` that do
    NOT match any sibling shape (`disjoint`). -/
def qvsCount {α : Type} (targetShape disjoint : α → Bool) (values : List α) : Nat :=
  (values.filter (fun x => targetShape x && !disjoint x)).length

/-- Unfiltered conforming value count (when `sh:qualifiedValueShapesDisjoint` is false). -/
def allConformingCount {α : Type} (targetShape : α → Bool) (values : List α) : Nat :=
  (values.filter targetShape).length

theorem qvs_disjoint_count_le_total {α : Type} (targetShape disjoint : α → Bool)
    (values : List α) :
    qvsCount targetShape disjoint values ≤ allConformingCount targetShape values := by
  unfold qvsCount allConformingCount
  induction values with
  | nil => simp
  | cons x xs ih =>
    cases ht : targetShape x <;> cases hd : disjoint x <;> simp [ht, hd] <;> omega

/-- Main result for `SHACL-INV-006`: W3C conformance policy separation, recursive-shape
    re-entry refusal (never masked by `.malformed`), and QVS disjointness counting bound. -/
theorem core_combinators_sound {α : Type} (rs : List Severity)
    (active : List (Nat × Nat)) (key : Nat × Nat) (inner other : Verdict)
    (targetShape disjoint : α → Bool) (values : List α) :
    (policyVerdict .strictSeverity rs = .conforms ↔ w3cConforms rs = true) ∧
    (w3cConforms rs = true ↔ rs = []) ∧
    (key ∈ active → evalShapeGuard active key inner = .refused) ∧
    (key ∈ active → (evalShapeGuard active key inner).merge other = .refused) ∧
    (qvsCount targetShape disjoint values ≤ allConformingCount targetShape values) :=
  ⟨strictSeverity_policy_matches_w3c rs,
   w3c_conforms_iff_empty rs,
   fun h => recursive_reentry_refuses active key inner h,
   fun h => recursive_reentry_never_masked active key inner other h,
   qvs_disjoint_count_le_total targetShape disjoint values⟩

end ProvableContracts.Theorems.Shacl.CoreCombinators
