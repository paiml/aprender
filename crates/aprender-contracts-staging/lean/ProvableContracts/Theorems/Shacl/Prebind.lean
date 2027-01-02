/-!
# SHACL-SPARQL Pre-Binding Invariance & Literal Escaping

Mathlib-free Lean 4 core proofs for SPARQL `$this` pre-binding invariance
across BGP extension, `FILTER`, `OPTIONAL`, and `GROUP BY`/aggregates, plus
N-Triples literal escaping injectivity (`contracts/shacl-engine-v1.yaml`).
-/

namespace ProvableContracts.Theorems.Shacl.Prebind

/-- Solution mapping from variable names to canonical term IDs. -/
abbrev Row := List (String × Nat)

/-- Canonical pre-bound focus variable name (`$this`). -/
def THIS_VAR : String := "this"

/-- First-binding lookup in a solution row. -/
def lookup : Row → String → Option Nat
  | [], _ => none
  | (k, v) :: rest, target => if k == target then some v else lookup rest target

/-- Predicate asserting `$this` is bound to `focus` in `r`. -/
def hasPrebound (focus : Nat) (r : Row) : Prop :=
  lookup r THIS_VAR = some focus

/-- Appendix A guarded row extension: never overwrites `"this"`. -/
def extendRow (r : Row) (v : String) (val : Nat) : Row :=
  if v == THIS_VAR then r else (v, val) :: r

theorem extendRow_preserves_this (r : Row) (focus : Nat) (v : String) (val : Nat)
    (h : hasPrebound focus r) : hasPrebound focus (extendRow r v val) := by
  unfold extendRow hasPrebound at *
  cases hv : (v == THIS_VAR) with
  | true => simp [h]
  | false => simp [lookup, hv, h]

/-- `FILTER` retains a subset of input rows. -/
def evalFilter (pred : Row → Bool) (rows : List Row) : List Row :=
  rows.filter pred

theorem evalFilter_preserves_this (pred : Row → Bool) (rows : List Row) (focus : Nat)
    (h : ∀ r, r ∈ rows → hasPrebound focus r) :
    ∀ r, r ∈ evalFilter pred rows → hasPrebound focus r := by
  intro r hr
  unfold evalFilter at hr
  have hmem : r ∈ rows := (List.mem_filter.mp hr).1
  exact h r hmem

/-- `OPTIONAL` either preserves an existing row or extends it with a non-`this` binding. -/
def evalOptional (ext : Row → Option (String × Nat)) (rows : List Row) : List Row :=
  rows.map fun r =>
    match ext r with
    | none => r
    | some (v, val) => extendRow r v val

theorem evalOptional_preserves_this (ext : Row → Option (String × Nat))
    (rows : List Row) (focus : Nat)
    (h : ∀ r, r ∈ rows → hasPrebound focus r) :
    ∀ r, r ∈ evalOptional ext rows → hasPrebound focus r := by
  intro r hr
  unfold evalOptional at hr
  rcases List.mem_map.mp hr with ⟨r0, hr0, rfl⟩
  cases he : ext r0 with
  | none => exact h r0 hr0
  | some p => exact extendRow_preserves_this r0 focus p.1 p.2 (h r0 hr0)

/-- `GROUP BY` / aggregate projection preserving `$this := focus` in every group row
    (formalizes the F5 `eval_algebra.rs` `$this` preservation fix). -/
def evalGroupByAggregate (aggVar : String) (focus : Nat)
    (groups : List (List Row × Nat)) : List Row :=
  groups.map fun (_, aggVal) => extendRow [(THIS_VAR, focus)] aggVar aggVal

theorem evalGroupBy_preserves_this (aggVar : String) (focus : Nat)
    (groups : List (List Row × Nat)) :
    ∀ r, r ∈ evalGroupByAggregate aggVar focus groups → hasPrebound focus r := by
  intro r hr
  unfold evalGroupByAggregate at hr
  rcases List.mem_map.mp hr with ⟨⟨_, aggVal⟩, _, rfl⟩
  apply extendRow_preserves_this [(THIS_VAR, focus)] focus aggVar aggVal
  simp [hasPrebound, lookup]

/-- Single-character N-Triples escape encoder (escapes `\\` and `"`). -/
def escapeChar (c : Char) : List Char :=
  if c == '\\' then ['\\', '\\']
  else if c == '"' then ['\\', '"']
  else [c]

/-- Escape a list of characters for N-Triples literal serialization. -/
def escapeChars : List Char → List Char
  | [] => []
  | c :: cs => escapeChar c ++ escapeChars cs

private theorem escapeChar_head_ne_backslash {c : Char} (h1 : c ≠ '\\') (h2 : c ≠ '"') :
    escapeChar c = [c] := by
  unfold escapeChar
  have hb1 : (c == '\\') = false := beq_false_of_ne h1
  have hb2 : (c == '"') = false := beq_false_of_ne h2
  simp [hb1, hb2]

theorem escapeChars_injective (xs ys : List Char)
    (h : escapeChars xs = escapeChars ys) : xs = ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      simp only [escapeChars] at h
      unfold escapeChar at h
      split at h
      · cases h
      · split at h <;> cases h
  | cons x xs ih =>
    cases ys with
    | nil =>
      simp only [escapeChars] at h
      unfold escapeChar at h
      split at h
      · cases h
      · split at h <;> cases h
    | cons y ys =>
      simp only [escapeChars] at h
      by_cases hx1 : x = '\\'
      · subst hx1
        by_cases hy1 : y = '\\'
        · subst hy1
          simp [escapeChar] at h
          exact congrArg (List.cons '\\') (ih ys h)
        · by_cases hy2 : y = '"'
          · subst hy2; simp [escapeChar] at h
          · rw [escapeChar_head_ne_backslash hy1 hy2] at h
            simp [escapeChar] at h
            exact absurd h.1.symm hy1
      · by_cases hx2 : x = '"'
        · subst hx2
          by_cases hy1 : y = '\\'
          · subst hy1; simp [escapeChar] at h
          · by_cases hy2 : y = '"'
            · subst hy2
              simp [escapeChar] at h
              exact congrArg (List.cons '"') (ih ys h)
            · rw [escapeChar_head_ne_backslash hy1 hy2] at h
              simp [escapeChar] at h
              exact absurd h.1.symm hy1
        · rw [escapeChar_head_ne_backslash hx1 hx2] at h
          by_cases hy1 : y = '\\'
          · subst hy1
            simp [escapeChar] at h
            exact absurd h.1 hx1
          · by_cases hy2 : y = '"'
            · subst hy2
              simp [escapeChar] at h
              exact absurd h.1 hx1
            · rw [escapeChar_head_ne_backslash hy1 hy2] at h
              simp at h
              rcases h with ⟨hxy, hrest⟩
              rw [hxy, ih ys hrest]

/-- Master theorem for `SHACL-INV-005`: `$this` pre-binding is preserved across
    extension, `FILTER`, `OPTIONAL`, and `GROUP BY` aggregate pipelines. -/
theorem sparql_prebind_invariance (pred : Row → Bool) (ext : Row → Option (String × Nat))
    (aggVar : String) (focus : Nat) (rows : List Row) (groups : List (List Row × Nat))
    (h : ∀ r, r ∈ rows → hasPrebound focus r) :
    (∀ r, r ∈ evalFilter pred (evalOptional ext rows) → hasPrebound focus r) ∧
    (∀ r, r ∈ evalGroupByAggregate aggVar focus groups → hasPrebound focus r) :=
  ⟨evalFilter_preserves_this pred _ focus (evalOptional_preserves_this ext rows focus h),
   evalGroupBy_preserves_this aggVar focus groups⟩

end ProvableContracts.Theorems.Shacl.Prebind
