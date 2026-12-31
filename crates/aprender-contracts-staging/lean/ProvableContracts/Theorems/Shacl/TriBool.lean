/-!
# SHACL SPARQL 1.1 Effective Boolean Value (TriBool)

Mathlib-free Lean 4 core proofs for W3C SPARQL 1.1 §17.2 three-valued
Effective Boolean Value (`TriBool`) algebraic laws (`contracts/shacl-engine-v1.yaml`).
-/

namespace ProvableContracts.Theorems.Shacl.TriBool

/-- W3C SPARQL 1.1 §17.2 three-valued Effective Boolean Value (EBV). -/
inductive TriBool where
  | t : TriBool
  | f : TriBool
  | err : TriBool
  deriving DecidableEq, Repr

def TriBool.and : TriBool → TriBool → TriBool
  | .f, _ => .f
  | _, .f => .f
  | .t, .t => .t
  | _, _ => .err

def TriBool.or : TriBool → TriBool → TriBool
  | .t, _ => .t
  | _, .t => .t
  | .f, .f => .f
  | _, _ => .err

def TriBool.not : TriBool → TriBool
  | .t => .f
  | .f => .t
  | .err => .err

/-- SPARQL FILTER evaluation: only `TriBool.t` passes; `f` and `err` reject. -/
def TriBool.passesFilter : TriBool → Bool
  | .t => true
  | .f => false
  | .err => false

theorem passesFilter_true_iff (a : TriBool) : a.passesFilter = true ↔ a = .t := by
  cases a <;> simp [TriBool.passesFilter]

theorem and_comm (a b : TriBool) : a.and b = b.and a := by
  cases a <;> cases b <;> rfl

theorem and_assoc (a b c : TriBool) : (a.and b).and c = a.and (b.and c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem and_idem (a : TriBool) : a.and a = a := by
  cases a <;> rfl

theorem or_comm (a b : TriBool) : a.or b = b.or a := by
  cases a <;> cases b <;> rfl

theorem or_assoc (a b c : TriBool) : (a.or b).or c = a.or (b.or c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem or_idem (a : TriBool) : a.or a = a := by
  cases a <;> rfl

theorem and_true_left (a : TriBool) : TriBool.t.and a = a := by
  cases a <;> rfl

theorem and_false_left (a : TriBool) : TriBool.f.and a = .f := by
  cases a <;> rfl

theorem and_false_right (a : TriBool) : a.and .f = .f := by
  cases a <;> rfl

theorem or_false_left (a : TriBool) : TriBool.f.or a = a := by
  cases a <;> rfl

theorem or_true_left (a : TriBool) : TriBool.t.or a = .t := by
  cases a <;> rfl

theorem or_true_right (a : TriBool) : a.or .t = .t := by
  cases a <;> rfl

theorem and_or_distrib (a b c : TriBool) :
    a.and (b.or c) = (a.and b).or (a.and c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem not_not (a : TriBool) : a.not.not = a := by
  cases a <;> rfl

theorem de_morgan_and (a b : TriBool) : (a.and b).not = a.not.or b.not := by
  cases a <;> cases b <;> rfl

theorem de_morgan_or (a b : TriBool) : (a.or b).not = a.not.and b.not := by
  cases a <;> cases b <;> rfl

theorem err_and_true : TriBool.err.and .t = .err := rfl
theorem err_or_false : TriBool.err.or .f = .err := rfl
theorem not_err : TriBool.err.not = .err := rfl

end ProvableContracts.Theorems.Shacl.TriBool
