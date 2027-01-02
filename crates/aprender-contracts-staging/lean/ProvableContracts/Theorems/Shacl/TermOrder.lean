/-!
# Canonical RDF Term Total Ordering

Mathlib-free Lean 4 core proofs for canonical RDF term ordering
(`Blank < Iri < Literal`, with lexical form, datatype, and optional language tag),
matching `ontology/rdf.rs::Term::cmp_canonical` (`contracts/shacl-engine-v1.yaml`).
-/

namespace ProvableContracts.Theorems.Shacl.TermOrder

/-- Canonical RDF term AST matching `ontology/rdf.rs::Term`. -/
inductive RdfTerm where
  | blank (id : Nat)
  | iri (value : String)
  | literal (lexical : String) (datatype : String) (lang : Option String)
  deriving DecidableEq, Repr

/-- Variant rank matching `Blank < Iri < Literal`. -/
def RdfTerm.tag : RdfTerm → Nat
  | .blank _ => 0
  | .iri _ => 1
  | .literal _ _ _ => 2

/-- Lexicographic comparator on `Nat`. -/
def natCmp (a b : Nat) : Ordering :=
  if a < b then .lt else if a = b then .eq else .gt

theorem natCmp_refl (a : Nat) : natCmp a a = .eq := by
  simp [natCmp]

theorem natCmp_eq_iff (a b : Nat) : natCmp a b = .eq ↔ a = b := by
  unfold natCmp
  split
  · constructor
    · intro h; cases h
    · intro h; omega
  · split
    · simp_all
    · constructor
      · intro h; cases h
      · intro h; contradiction

theorem natCmp_swap (a b : Nat) : natCmp a b = (natCmp b a).swap := by
  unfold natCmp
  by_cases h1 : a < b
  · have h2 : ¬ b < a := by omega
    have h3 : ¬ b = a := by omega
    simp [h1, h2, h3, Ordering.swap]
  · by_cases h2 : a = b
    · subst h2; simp [Ordering.swap]
    · have h3 : b < a := by omega
      simp [h1, h2, h3, Ordering.swap]

theorem natCmp_trans_lt (a b c : Nat)
    (h1 : natCmp a b = .lt) (h2 : natCmp b c = .lt) : natCmp a c = .lt := by
  unfold natCmp at h1 h2 ⊢
  split at h1
  · split at h2
    · have : a < c := by omega
      simp [this]
    · split at h2 <;> cases h2
  · split at h1 <;> cases h1

/-- Lexicographic comparator on `List Nat`. -/
def listNatCmp : List Nat → List Nat → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | x :: xs, y :: ys =>
    match natCmp x y with
    | .lt => .lt
    | .gt => .gt
    | .eq => listNatCmp xs ys

theorem listNatCmp_refl (xs : List Nat) : listNatCmp xs xs = .eq := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [listNatCmp, natCmp_refl, ih]

theorem listNatCmp_eq_iff (xs ys : List Nat) : listNatCmp xs ys = .eq ↔ xs = ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => simp [listNatCmp]
    | cons y ys => simp [listNatCmp]
  | cons x xs ih =>
    cases ys with
    | nil => simp [listNatCmp]
    | cons y ys =>
      simp only [listNatCmp]
      cases hxy : natCmp x y with
      | lt =>
        constructor
        · intro h; cases h
        · intro h
          injection h with h1 _
          have := (natCmp_eq_iff x y).mpr h1
          rw [this] at hxy; cases hxy
      | gt =>
        constructor
        · intro h; cases h
        · intro h
          injection h with h1 _
          have := (natCmp_eq_iff x y).mpr h1
          rw [this] at hxy; cases hxy
      | eq =>
        have h1 : x = y := (natCmp_eq_iff x y).mp hxy
        subst h1
        rw [ih ys]
        constructor
        · intro h; subst h; rfl
        · intro h; injection h

theorem listNatCmp_swap (xs ys : List Nat) : listNatCmp xs ys = (listNatCmp ys xs).swap := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons _ _ => rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      simp only [listNatCmp]
      have hsw := natCmp_swap x y
      cases hyx : natCmp y x with
      | lt => rw [hyx] at hsw; simp [hsw, Ordering.swap]
      | gt => rw [hyx] at hsw; simp [hsw, Ordering.swap]
      | eq => rw [hyx] at hsw; simp [hsw, Ordering.swap, ih ys]

theorem listNatCmp_trans_lt (xs ys zs : List Nat)
    (h1 : listNatCmp xs ys = .lt) (h2 : listNatCmp ys zs = .lt) :
    listNatCmp xs zs = .lt := by
  induction xs generalizing ys zs with
  | nil =>
    cases ys with
    | nil => cases h1
    | cons _ _ =>
      cases zs with
      | nil => cases h2
      | cons _ _ => rfl
  | cons x xs ih =>
    cases ys with
    | nil => cases h1
    | cons y ys =>
      cases zs with
      | nil => cases h2
      | cons z zs =>
        simp only [listNatCmp] at h1 h2 ⊢
        cases hxy : natCmp x y with
        | gt => rw [hxy] at h1; cases h1
        | lt =>
          cases hyz : natCmp y z with
          | gt => rw [hyz] at h2; cases h2
          | lt =>
            have hxz := natCmp_trans_lt x y z hxy hyz
            rw [hxz]
          | eq =>
            have hyeq := (natCmp_eq_iff y z).mp hyz
            subst hyeq
            rw [hxy]
        | eq =>
          rw [hxy] at h1
          have hxeq := (natCmp_eq_iff x y).mp hxy
          subst hxeq
          cases hyz : natCmp x z with
          | gt => rw [hyz] at h2; cases h2
          | lt => rfl
          | eq =>
            rw [hyz] at h2
            exact ih ys zs h1 h2

/-- Unicode scalar-value lexicographic comparator on `String`. -/
def strCmp (a b : String) : Ordering :=
  listNatCmp (a.toList.map Char.toNat) (b.toList.map Char.toNat)

private theorem char_toNat_list_inj {xs ys : List Char}
    (h : xs.map Char.toNat = ys.map Char.toNat) : xs = ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons _ _ => cases h
  | cons x xs ih =>
    cases ys with
    | nil => cases h
    | cons y ys =>
      injection h with h1 h2
      have hxy : x = y := by
        cases x with
        | mk xv _ =>
          cases y with
          | mk yv _ =>
            cases xv with
            | ofBitVec xb =>
              cases yv with
              | ofBitVec yb =>
                simp [Char.toNat, UInt32.toNat] at h1
                have : xb = yb := BitVec.eq_of_toNat_eq h1
                subst this; rfl
      rw [hxy, ih h2]

theorem strCmp_refl (a : String) : strCmp a a = .eq :=
  listNatCmp_refl _

theorem strCmp_eq_iff (a b : String) : strCmp a b = .eq ↔ a = b := by
  unfold strCmp
  rw [listNatCmp_eq_iff]
  constructor
  · intro h
    have hlist : a.toList = b.toList := char_toNat_list_inj h
    exact String.ext hlist
  · intro h; subst h; rfl

theorem strCmp_swap (a b : String) : strCmp a b = (strCmp b a).swap :=
  listNatCmp_swap _ _

theorem strCmp_trans_lt (a b c : String)
    (h1 : strCmp a b = .lt) (h2 : strCmp b c = .lt) : strCmp a c = .lt :=
  listNatCmp_trans_lt _ _ _ h1 h2

/-- Comparator on `Option String` (`none < some _`). -/
def optStrCmp : Option String → Option String → Ordering
  | none, none => .eq
  | none, some _ => .lt
  | some _, none => .gt
  | some a, some b => strCmp a b

theorem optStrCmp_refl (a : Option String) : optStrCmp a a = .eq := by
  cases a with
  | none => rfl
  | some s => exact strCmp_refl s

theorem optStrCmp_eq_iff (a b : Option String) : optStrCmp a b = .eq ↔ a = b := by
  cases a <;> cases b <;> simp [optStrCmp, strCmp_eq_iff]

theorem optStrCmp_swap (a b : Option String) : optStrCmp a b = (optStrCmp b a).swap := by
  cases a <;> cases b
  · rfl
  · rfl
  · rfl
  · exact strCmp_swap _ _

theorem optStrCmp_trans_lt (a b c : Option String)
    (h1 : optStrCmp a b = .lt) (h2 : optStrCmp b c = .lt) : optStrCmp a c = .lt := by
  cases a <;> cases b <;> cases c <;> simp [optStrCmp] at h1 h2 ⊢
  exact strCmp_trans_lt _ _ _ h1 h2

/-- Chain two `Ordering` comparisons lexicographically. -/
private def pairOrder (o1 o2 : Ordering) : Ordering :=
  match o1 with
  | .eq => o2
  | o => o

private theorem pairOrder_swap (a b : Ordering) :
    pairOrder a.swap b.swap = (pairOrder a b).swap := by
  cases a <;> cases b <;> rfl

/-- Canonical total comparator on [`RdfTerm`] (`Blank < Iri < Literal`). -/
def RdfTerm.cmp : RdfTerm → RdfTerm → Ordering
  | .blank a, .blank b => natCmp a b
  | .blank _, .iri _ => .lt
  | .blank _, .literal _ _ _ => .lt
  | .iri _, .blank _ => .gt
  | .iri a, .iri b => strCmp a b
  | .iri _, .literal _ _ _ => .lt
  | .literal _ _ _, .blank _ => .gt
  | .literal _ _ _, .iri _ => .gt
  | .literal l1 d1 g1, .literal l2 d2 g2 =>
    pairOrder (strCmp l1 l2) (pairOrder (strCmp d1 d2) (optStrCmp g1 g2))

/-- Non-strict canonical order `a ≤ b` (`a.cmp b ≠ .gt`). -/
def RdfTerm.le (a b : RdfTerm) : Prop :=
  a.cmp b ≠ .gt

theorem blank_lt_iri (n : Nat) (s : String) :
    (RdfTerm.blank n).cmp (RdfTerm.iri s) = .lt := rfl

theorem iri_lt_literal (s l d : String) (g : Option String) :
    (RdfTerm.iri s).cmp (RdfTerm.literal l d g) = .lt := rfl

theorem cmp_refl (a : RdfTerm) : a.cmp a = .eq := by
  cases a with
  | blank n => exact natCmp_refl n
  | iri s => exact strCmp_refl s
  | literal l d g => simp [RdfTerm.cmp, pairOrder, strCmp_refl, optStrCmp_refl]

theorem cmp_eq_iff (a b : RdfTerm) : a.cmp b = .eq ↔ a = b := by
  cases a <;> cases b <;> simp [RdfTerm.cmp, natCmp_eq_iff, strCmp_eq_iff]
  case literal.literal l1 d1 g1 l2 d2 g2 =>
    unfold pairOrder
    cases hl : strCmp l1 l2 with
    | lt =>
      simp
      intro h1 _ _
      have := (strCmp_eq_iff l1 l2).mpr h1
      rw [this] at hl; cases hl
    | gt =>
      simp
      intro h1 _ _
      have := (strCmp_eq_iff l1 l2).mpr h1
      rw [this] at hl; cases hl
    | eq =>
      have hl' := (strCmp_eq_iff l1 l2).mp hl
      subst hl'
      cases hd : strCmp d1 d2 with
      | lt =>
        simp
        intro h2 _
        have := (strCmp_eq_iff d1 d2).mpr h2
        rw [this] at hd; cases hd
      | gt =>
        simp
        intro h2 _
        have := (strCmp_eq_iff d1 d2).mpr h2
        rw [this] at hd; cases hd
      | eq =>
        have hd' := (strCmp_eq_iff d1 d2).mp hd
        subst hd'
        simp [optStrCmp_eq_iff]

theorem cmp_antisymm (a b : RdfTerm) : a.cmp b = (b.cmp a).swap := by
  cases a <;> cases b
  · exact natCmp_swap _ _
  · rfl
  · rfl
  · rfl
  · exact strCmp_swap _ _
  · rfl
  · rfl
  · rfl
  · case literal.literal l1 d1 g1 l2 d2 g2 =>
      simp only [RdfTerm.cmp]
      rw [strCmp_swap l1 l2, strCmp_swap d1 d2, optStrCmp_swap g1 g2]
      rw [pairOrder_swap, pairOrder_swap]

theorem cmp_trans_lt (a b c : RdfTerm)
    (h1 : a.cmp b = .lt) (h2 : b.cmp c = .lt) : a.cmp c = .lt := by
  cases a <;> cases b <;> cases c <;> simp [RdfTerm.cmp] at h1 h2 ⊢
  · exact natCmp_trans_lt _ _ _ h1 h2
  · exact strCmp_trans_lt _ _ _ h1 h2
  · case literal.literal.literal l1 d1 g1 l2 d2 g2 l3 d3 g3 =>
      unfold pairOrder at h1 h2 ⊢
      cases hl12 : strCmp l1 l2 with
      | gt => rw [hl12] at h1; cases h1
      | lt =>
        cases hl23 : strCmp l2 l3 with
        | gt => rw [hl23] at h2; cases h2
        | lt => rw [strCmp_trans_lt l1 l2 l3 hl12 hl23]
        | eq =>
          have := (strCmp_eq_iff l2 l3).mp hl23; subst this
          rw [hl12]
      | eq =>
        rw [hl12] at h1
        have := (strCmp_eq_iff l1 l2).mp hl12; subst this
        cases hl23 : strCmp l1 l3 with
        | gt => rw [hl23] at h2; cases h2
        | lt => rfl
        | eq =>
          rw [hl23] at h2
          cases hd12 : strCmp d1 d2 with
          | gt => rw [hd12] at h1; cases h1
          | lt =>
            cases hd23 : strCmp d2 d3 with
            | gt => rw [hd23] at h2; cases h2
            | lt => rw [strCmp_trans_lt d1 d2 d3 hd12 hd23]
            | eq =>
              have := (strCmp_eq_iff d2 d3).mp hd23; subst this
              rw [hd12]
          | eq =>
            rw [hd12] at h1
            have := (strCmp_eq_iff d1 d2).mp hd12; subst this
            cases hd23 : strCmp d1 d3 with
            | gt => rw [hd23] at h2; cases h2
            | lt => rfl
            | eq =>
              rw [hd23] at h2
              exact optStrCmp_trans_lt g1 g2 g3 h1 h2

theorem le_refl (a : RdfTerm) : a.le a := by
  unfold RdfTerm.le
  rw [cmp_refl]
  decide

theorem le_antisymm (a b : RdfTerm) (hab : a.le b) (hba : b.le a) : a = b := by
  unfold RdfTerm.le at hab hba
  have hsw := cmp_antisymm a b
  cases h : a.cmp b with
  | eq => exact (cmp_eq_iff a b).mp h
  | gt => exact absurd h hab
  | lt =>
    rw [h] at hsw
    cases h2 : b.cmp a with
    | gt => exact absurd h2 hba
    | lt => rw [h2] at hsw; cases hsw
    | eq => rw [h2] at hsw; cases hsw

theorem le_trans (a b c : RdfTerm) (hab : a.le b) (hbc : b.le c) : a.le c := by
  unfold RdfTerm.le at hab hbc ⊢
  cases h1 : a.cmp b with
  | gt => exact absurd h1 hab
  | eq =>
    have := (cmp_eq_iff a b).mp h1; subst this
    exact hbc
  | lt =>
    cases h2 : b.cmp c with
    | gt => exact absurd h2 hbc
    | eq =>
      have := (cmp_eq_iff b c).mp h2; subst this
      rw [h1]; decide
    | lt =>
      rw [cmp_trans_lt a b c h1 h2]; decide

theorem le_total (a b : RdfTerm) : a.le b ∨ b.le a := by
  unfold RdfTerm.le
  have hsw := cmp_antisymm a b
  cases h : a.cmp b with
  | lt => left; decide
  | eq => left; decide
  | gt =>
    right
    rw [h] at hsw
    cases h2 : b.cmp a with
    | lt => decide
    | eq => decide
    | gt => rw [h2] at hsw; cases hsw

/-- Main result for `SHACL-INV-001`: canonical RDF term ordering is a total order. -/
theorem term_total_order (a b c : RdfTerm) :
    a.le a ∧ (a.le b → b.le a → a = b) ∧ (a.le b → b.le c → a.le c) ∧ (a.le b ∨ b.le a) :=
  ⟨le_refl a, le_antisymm a b, le_trans a b c, le_total a b⟩

end ProvableContracts.Theorems.Shacl.TermOrder
