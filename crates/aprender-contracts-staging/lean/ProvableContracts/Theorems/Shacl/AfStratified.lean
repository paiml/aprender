import ProvableContracts.Theorems.Shacl.TermOrder
import ProvableContracts.Theorems.Shacl.VerdictLattice

/-!
# SHACL-AF Stratified Inference, Constructive Allowlist & Herbrand Termination

Mathlib-free Lean 4 core proofs for `PVSHACL-002` Phase 3 (`contracts/pvshacl-af-v1.yaml`):
- Acyclic `NodeExpr` structural termination
- Static-classifier soundness (`isPositiveSafe → Monotone ∧ PreservesUniverse V_s`)
- `NoDup` deduplicated step equivalence
- Finite per-stratum Herbrand-base termination (`≤ |H_s|`)
- Canonical insertion-order confluence
- Strict `[true^^xsd:boolean]` `sh:expression` constraint soundness
- Fail-closed budget exhaustion preservation
-/

namespace ProvableContracts.Theorems.Shacl.AfStratified

open ProvableContracts.Theorems.Shacl.TermOrder
open ProvableContracts.Theorems.Shacl.VerdictLattice

/-- Ground RDF triple `(subject, predicateIri, object)` over full [`RdfTerm`] (with `lang`). -/
abbrev Triple := RdfTerm × String × RdfTerm

/-- Finite RDF graph represented as a list of triples. -/
abbrev Graph := List Triple

/-- Subset relation on graphs (by triple membership). -/
def SubGraph (g₁ g₂ : Graph) : Prop :=
  ∀ t, t ∈ g₁ → t ∈ g₂

/-- Membership equivalence on graphs (order- and multiplicity-independent). -/
def SetEquiv (g₁ g₂ : Graph) : Prop :=
  ∀ t, t ∈ g₁ ↔ t ∈ g₂

/-- Local duplicate-free predicate (Mathlib-free, Lean 4 core only). -/
inductive NoDup {α : Type} : List α → Prop where
  | nil : NoDup []
  | cons {a : α} {l : List α} : a ∉ l → NoDup l → NoDup (a :: l)

/-- Canonical `XSD_BOOLEAN` datatype IRI. -/
def XSD_BOOLEAN : String := "http://www.w3.org/2001/XMLSchema#boolean"

/-- Acyclic SHACL-AF `NodeExpr` AST (structural recursion guarantees termination). -/
inductive NodeExpr where
  | thisNode : NodeExpr
  | constTerm (t : RdfTerm) : NodeExpr
  | pathStep (pred : String) (inner : NodeExpr) : NodeExpr
  | unionExpr (a b : NodeExpr) : NodeExpr
  | interExpr (a b : NodeExpr) : NodeExpr
  | countExpr (inner : NodeExpr) : NodeExpr
  | minusExpr (a b : NodeExpr) : NodeExpr
  deriving DecidableEq, Repr

/-- Objects of `(s, pred)` in graph `g`. -/
def objectsOf (g : Graph) (s : RdfTerm) (pred : String) : List RdfTerm :=
  (g.filter (fun t => t.1 == s && t.2.1 == pred)).map (fun t => t.2.2)

/-- Deterministic structural evaluation of an acyclic [`NodeExpr`] on graph `g` and focus `f`. -/
def evalNodeExpr (g : Graph) (focus : RdfTerm) : NodeExpr → List RdfTerm
  | .thisNode => [focus]
  | .constTerm t => [t]
  | .pathStep pred inner =>
    (evalNodeExpr g focus inner).flatMap (fun s => objectsOf g s pred)
  | .unionExpr a b => evalNodeExpr g focus a ++ evalNodeExpr g focus b
  | .interExpr a b =>
    let bs := evalNodeExpr g focus b
    (evalNodeExpr g focus a).filter (fun x => x ∈ bs)
  | .countExpr inner =>
    [RdfTerm.literal (toString (evalNodeExpr g focus inner).length)
      "http://www.w3.org/2001/XMLSchema#integer" none]
  | .minusExpr a b =>
    let bs := evalNodeExpr g focus b
    (evalNodeExpr g focus a).filter (fun x => !(x ∈ bs))

/-- Acyclic [`NodeExpr`] evaluation is total and terminates for every graph and focus node. -/
theorem acyclic_nodeExpr_terminates (g : Graph) (focus : RdfTerm) (e : NodeExpr) :
    ∃ out : List RdfTerm, evalNodeExpr g focus e = out :=
  ⟨evalNodeExpr g focus e, rfl⟩

/-- Closed constructive $V_s$-preserving static classifier for [`NodeExpr`] inside recursive SCCs. -/
def isExprPositiveSafe (V_s : List RdfTerm) : NodeExpr → Bool
  | .thisNode => true
  | .constTerm t => decide (t ∈ V_s)
  | .pathStep _ inner => isExprPositiveSafe V_s inner
  | .unionExpr a b => isExprPositiveSafe V_s a && isExprPositiveSafe V_s b
  | .interExpr a b => isExprPositiveSafe V_s a && isExprPositiveSafe V_s b
  | .countExpr _ => false
  | .minusExpr _ _ => false

/-- Every term appearing as subject or object in `g` belongs to per-stratum universe `V_s`. -/
def GraphInUniverse (V_s : List RdfTerm) (g : Graph) : Prop :=
  ∀ t, t ∈ g → t.1 ∈ V_s ∧ t.2.2 ∈ V_s

/-- Monotonicity of a [`NodeExpr`] with respect to graph inclusion. -/
def ExprMonotone (e : NodeExpr) : Prop :=
  ∀ g₁ g₂ focus, SubGraph g₁ g₂ → ∀ x, x ∈ evalNodeExpr g₁ focus e → x ∈ evalNodeExpr g₂ focus e

/-- Universe preservation of a [`NodeExpr`] over per-stratum universe `V_s`. -/
def ExprPreservesUniverse (V_s : List RdfTerm) (e : NodeExpr) : Prop :=
  ∀ g focus, GraphInUniverse V_s g → focus ∈ V_s → ∀ x, x ∈ evalNodeExpr g focus e → x ∈ V_s

private theorem objectsOf_mono {g₁ g₂ : Graph} {s : RdfTerm} {pred : String}
    (hsub : SubGraph g₁ g₂) {x : RdfTerm} (hx : x ∈ objectsOf g₁ s pred) :
    x ∈ objectsOf g₂ s pred := by
  unfold objectsOf at hx ⊢
  rcases List.mem_map.mp hx with ⟨t, ht, rfl⟩
  have ⟨htg, hcond⟩ := List.mem_filter.mp ht
  exact List.mem_map.mpr ⟨t, List.mem_filter.mpr ⟨hsub t htg, hcond⟩, rfl⟩

private theorem objectsOf_in_universe {V_s : List RdfTerm} {g : Graph} {s : RdfTerm} {pred : String}
    (hU : GraphInUniverse V_s g) {x : RdfTerm} (hx : x ∈ objectsOf g s pred) : x ∈ V_s := by
  unfold objectsOf at hx
  rcases List.mem_map.mp hx with ⟨t, ht, rfl⟩
  have htg := (List.mem_filter.mp ht).1
  exact (hU t htg).2

theorem isExprPositiveSafe_sound (V_s : List RdfTerm) (e : NodeExpr)
    (h : isExprPositiveSafe V_s e = true) :
    ExprMonotone e ∧ ExprPreservesUniverse V_s e := by
  induction e with
  | thisNode =>
    refine ⟨?_, ?_⟩
    · intro _ _ _ _ x hx; exact hx
    · intro _ focus _ hf x hx
      simp [evalNodeExpr] at hx; subst hx; exact hf
  | constTerm t =>
    simp [isExprPositiveSafe] at h
    refine ⟨?_, ?_⟩
    · intro _ _ _ _ x hx; exact hx
    · intro _ _ _ _ x hx
      simp [evalNodeExpr] at hx; subst hx; exact h
  | pathStep pred inner ih =>
    simp [isExprPositiveSafe] at h
    rcases ih h with ⟨ihm, ihu⟩
    refine ⟨?_, ?_⟩
    · intro g₁ g₂ focus hsub x hx
      simp only [evalNodeExpr, List.mem_flatMap] at hx ⊢
      rcases hx with ⟨s, hs, hxs⟩
      exact ⟨s, ihm g₁ g₂ focus hsub s hs, objectsOf_mono hsub hxs⟩
    · intro g focus hU _ x hx
      simp only [evalNodeExpr, List.mem_flatMap] at hx
      rcases hx with ⟨_, _, hxs⟩
      exact objectsOf_in_universe hU hxs
  | unionExpr a b iha ihb =>
    simp [isExprPositiveSafe] at h
    rcases iha h.1 with ⟨ma, ua⟩
    rcases ihb h.2 with ⟨mb, ub⟩
    refine ⟨?_, ?_⟩
    · intro g₁ g₂ focus hsub x hx
      simp only [evalNodeExpr, List.mem_append] at hx ⊢
      rcases hx with hxa | hxb
      · exact Or.inl (ma g₁ g₂ focus hsub x hxa)
      · exact Or.inr (mb g₁ g₂ focus hsub x hxb)
    · intro g focus hU hf x hx
      simp only [evalNodeExpr, List.mem_append] at hx
      rcases hx with hxa | hxb
      · exact ua g focus hU hf x hxa
      · exact ub g focus hU hf x hxb
  | interExpr a b iha ihb =>
    simp [isExprPositiveSafe] at h
    rcases iha h.1 with ⟨ma, ua⟩
    rcases ihb h.2 with ⟨mb, _⟩
    refine ⟨?_, ?_⟩
    · intro g₁ g₂ focus hsub x hx
      simp only [evalNodeExpr, List.mem_filter, decide_eq_true_eq] at hx ⊢
      exact ⟨ma g₁ g₂ focus hsub x hx.1, mb g₁ g₂ focus hsub x hx.2⟩
    · intro g focus hU hf x hx
      simp only [evalNodeExpr, List.mem_filter, decide_eq_true_eq] at hx
      exact ua g focus hU hf x hx.1
  | countExpr _ => simp [isExprPositiveSafe] at h
  | minusExpr _ _ => simp [isExprPositiveSafe] at h

/-- SHACL-AF triple rule AST: derives `(s, headPred, o)` for each focus node in `targets`. -/
structure AfRuleAst where
  headPred : String
  subjExpr : NodeExpr
  objExpr : NodeExpr
  deriving DecidableEq, Repr

/-- Static classifier for recursive-SCC safety of an [`AfRuleAst`]. -/
def isPositiveSafe (V_s : List RdfTerm) (r : AfRuleAst) : Bool :=
  isExprPositiveSafe V_s r.subjExpr && isExprPositiveSafe V_s r.objExpr

/-- Immediate consequence of a single [`AfRuleAst`] across focus nodes `targets`. -/
def evalRule (targets : List RdfTerm) (r : AfRuleAst) (g : Graph) : Graph :=
  targets.flatMap fun focus =>
    (evalNodeExpr g focus r.subjExpr).flatMap fun s =>
      (evalNodeExpr g focus r.objExpr).map fun o => (s, r.headPred, o)

/-- Monotonicity of a graph operator. -/
def Monotone (f : Graph → Graph) : Prop :=
  ∀ g₁ g₂, SubGraph g₁ g₂ → SubGraph (f g₁) (f g₂)

/-- Universe preservation of a graph operator over `V_s`. -/
def PreservesUniverse (V_s : List RdfTerm) (f : Graph → Graph) : Prop :=
  ∀ g, GraphInUniverse V_s g → GraphInUniverse V_s (f g)

/-- Static-classifier soundness (`AF-INV-001`): every recursive-SCC admitted rule is
    both monotone and $V_s$-universe preserving. -/
theorem isPositiveSafe_sound (V_s targets : List RdfTerm) (r : AfRuleAst)
    (ht : ∀ f, f ∈ targets → f ∈ V_s)
    (h : isPositiveSafe V_s r = true) :
    Monotone (evalRule targets r) ∧ PreservesUniverse V_s (evalRule targets r) := by
  simp [isPositiveSafe] at h
  rcases isExprPositiveSafe_sound V_s r.subjExpr h.1 with ⟨ms, us⟩
  rcases isExprPositiveSafe_sound V_s r.objExpr h.2 with ⟨mo, uo⟩
  refine ⟨?_, ?_⟩
  · intro g₁ g₂ hsub t htmem
    simp only [evalRule, List.mem_flatMap, List.mem_map] at htmem ⊢
    rcases htmem with ⟨focus, hfm, s, hsm, o, hom, rfl⟩
    exact ⟨focus, hfm, s, ms g₁ g₂ focus hsub s hsm, o, mo g₁ g₂ focus hsub o hom, rfl⟩
  · intro g hU t htmem
    simp only [evalRule, List.mem_flatMap, List.mem_map] at htmem
    rcases htmem with ⟨focus, hfm, s, hsm, o, hom, rfl⟩
    exact ⟨us g focus hU (ht focus hfm) s hsm, uo g focus hU (ht focus hfm) o hom⟩

/-- Canonical duplicate elimination preserving triple membership. -/
def dedupTriples : Graph → Graph
  | [] => []
  | t :: ts =>
    let rest := dedupTriples ts
    if t ∈ rest then rest else t :: rest

theorem mem_dedupTriples (g : Graph) (t : Triple) :
    t ∈ dedupTriples g ↔ t ∈ g := by
  induction g with
  | nil => simp [dedupTriples]
  | cons a as ih =>
    simp only [dedupTriples]
    split
    · case isTrue h =>
      rw [ih]
      constructor
      · intro hm; exact List.mem_cons_of_mem a hm
      · intro hm
        cases List.mem_cons.mp hm with
        | inl heq => subst heq; exact ih.mp h
        | inr htail => exact htail
    · case isFalse _ =>
      simp [List.mem_cons, ih]

theorem nodup_dedupTriples (g : Graph) : NoDup (dedupTriples g) := by
  induction g with
  | nil => exact NoDup.nil
  | cons a as ih =>
    simp only [dedupTriples]
    split
    · exact ih
    · case isFalse h => exact NoDup.cons h ih

/-- `NoDup` step equivalence: deduplicating `g ++ delta` preserves exact membership. -/
theorem nodup_step_equiv (g delta : Graph) :
    NoDup (dedupTriples (g ++ delta)) ∧
    ∀ t, t ∈ dedupTriples (g ++ delta) ↔ t ∈ g ∨ t ∈ delta := by
  refine ⟨nodup_dedupTriples _, ?_⟩
  intro t
  rw [mem_dedupTriples, List.mem_append]

/-- Iterate a graph operator `F` for `k` steps. -/
def iterStep (F : Graph → Graph) : Nat → Graph → Graph
  | 0, g => g
  | k + 1, g => iterStep F k (F g)

/-- Count how many elements of a duplicate-free Herbrand base `H` are present in `g`. -/
def countIn (H g : Graph) : Nat :=
  (H.filter (fun t => decide (t ∈ g))).length

private theorem countIn_le_length (H g : Graph) : countIn H g ≤ H.length := by
  unfold countIn
  induction H with
  | nil => simp
  | cons x xs ih =>
    by_cases hx : x ∈ g <;> simp [hx] <;> omega

private theorem countIn_mono {H g₁ g₂ : Graph} (hsub : SubGraph g₁ g₂) :
    countIn H g₁ ≤ countIn H g₂ := by
  unfold countIn
  induction H with
  | nil => simp
  | cons x xs ih =>
    by_cases hx1 : x ∈ g₁
    · have hx2 : x ∈ g₂ := hsub x hx1
      simp [hx1, hx2]; omega
    · by_cases hx2 : x ∈ g₂
      · simp [hx1, hx2]; omega
      · simp [hx1, hx2]; exact ih

private theorem countIn_strict_of_new {H g₁ g₂ : Graph}
    (hsub : SubGraph g₁ g₂) {w : Triple} (hwH : w ∈ H) (hw1 : w ∉ g₁) (hw2 : w ∈ g₂) :
    countIn H g₁ < countIn H g₂ := by
  unfold countIn
  induction H with
  | nil => cases hwH
  | cons x xs ih =>
    cases List.mem_cons.mp hwH with
    | inl hEq =>
      subst hEq
      simp only [List.filter_cons, decide_eq_true_eq, hw1, hw2, ↓reduceIte, List.length_cons]
      have hle := countIn_mono (H := xs) hsub
      unfold countIn at hle
      omega
    | inr htail =>
      have hlt := ih htail
      by_cases hx1 : x ∈ g₁
      · have hx2 : x ∈ g₂ := hsub x hx1
        simp [hx1, hx2]; omega
      · by_cases hx2 : x ∈ g₂
        · simp [hx1, hx2]; omega
        · simp [hx1, hx2]; exact hlt

private theorem iterStep_stable_of_fixpoint (F : Graph → Graph)
    (hcong : ∀ g₁ g₂, SetEquiv g₁ g₂ → SetEquiv (F g₁) (F g₂))
    (g : Graph) (hfix : SetEquiv (F g) g) :
    ∀ k, SetEquiv (iterStep F k g) g := by
  intro k
  induction k generalizing g with
  | zero => intro t; rfl
  | succ k ih =>
    simp only [iterStep]
    have h1 := ih (F g) (hcong (F g) g hfix)
    intro t
    exact (h1 t).trans (hfix t)

private theorem iterStep_in_H (F : Graph → Graph) (H : Graph)
    (hH : ∀ g, SubGraph g H → SubGraph (F g) H)
    (g : Graph) (hg : SubGraph g H) :
    ∀ k, SubGraph (iterStep F k g) H := by
  intro k
  induction k generalizing g with
  | zero => exact hg
  | succ k ih =>
    simp only [iterStep]
    exact ih (F g) (hH g hg)

private theorem fixpoint_within_deficit (F : Graph → Graph) (H : Graph)
    (hinf : ∀ g, SubGraph g (F g))
    (hH : ∀ g, SubGraph g H → SubGraph (F g) H)
    (hcong : ∀ g₁ g₂, SetEquiv g₁ g₂ → SetEquiv (F g₁) (F g₂))
    (k : Nat) (g : Graph) (hg : SubGraph g H) (hdef : H.length - countIn H g ≤ k) :
    SetEquiv (F (iterStep F k g)) (iterStep F k g) := by
  induction k generalizing g with
  | zero =>
    have hge : H.length ≤ countIn H g := by omega
    intro t
    constructor
    · intro hFt
      by_cases htg : t ∈ g
      · exact htg
      · have hlt := countIn_strict_of_new (H := H) (hinf g) (hH g hg t hFt) htg hFt
        have hle := countIn_le_length H (F g)
        omega
    · exact hinf g t
  | succ k ih =>
    simp only [iterStep]
    by_cases hfix : ∀ t, t ∈ F g → t ∈ g
    · have heq : SetEquiv (F g) g := fun t => ⟨hfix t, hinf g t⟩
      have hst := iterStep_stable_of_fixpoint F hcong (F g) (hcong (F g) g heq) k
      intro t
      exact (hcong _ _ hst t).trans ((hcong (F g) g heq t).trans (hst t).symm)
    · have hex : ∃ w, w ∈ F g ∧ w ∉ g := by
        cases hdec : (F g).any (fun t => !decide (t ∈ g)) with
        | true =>
          rcases List.any_eq_true.mp hdec with ⟨w, hwF, hwn⟩
          simp at hwn
          exact ⟨w, hwF, hwn⟩
        | false =>
          exfalso
          apply hfix
          intro t ht
          have h := List.any_eq_false.mp hdec t ht
          simp at h
          exact h
      rcases hex with ⟨w, hwF, hwn⟩
      have hlt := countIn_strict_of_new (H := H) (hinf g) (hH g hg w hwF) hwn hwF
      exact ih (F g) (hH g hg) (by omega)

/-- Finite per-stratum Herbrand-base termination (`AF-INV-002`): any inflationary,
    `H_s`-preserving, extensional operator reaches an exact fixed point in `≤ |H_s|` steps. -/
theorem fixpoint_terminates_le_herbrand (F : Graph → Graph) (H_s g₀ : Graph)
    (hinf : ∀ g, SubGraph g (F g))
    (hH : ∀ g, SubGraph g H_s → SubGraph (F g) H_s)
    (hcong : ∀ g₁ g₂, SetEquiv g₁ g₂ → SetEquiv (F g₁) (F g₂))
    (hg₀ : SubGraph g₀ H_s) :
    SetEquiv (F (iterStep F H_s.length g₀)) (iterStep F H_s.length g₀) :=
  fixpoint_within_deficit F H_s hinf hH hcong H_s.length g₀ hg₀ (Nat.sub_le _ _)

/-- Canonical confluence (`AF-INV-003`): insertion-order equivalent input graphs
    produce membership-identical outputs at every fixpoint iteration `k`. -/
theorem fixpoint_canonical_confluent (F : Graph → Graph)
    (hcong : ∀ g₁ g₂, SetEquiv g₁ g₂ → SetEquiv (F g₁) (F g₂))
    (g₁ g₂ : Graph) (heq : SetEquiv g₁ g₂) :
    ∀ k, SetEquiv (iterStep F k g₁) (iterStep F k g₂) := by
  intro k
  induction k generalizing g₁ g₂ with
  | zero => exact heq
  | succ k ih =>
    simp only [iterStep]
    exact ih (F g₁) (F g₂) (hcong g₁ g₂ heq)

/-- Strict W3C SHACL-AF `sh:expression` conformance: `[true^^xsd:boolean]` only. -/
def conformsExpr (vals : List RdfTerm) : Bool :=
  match vals with
  | [RdfTerm.literal "true" dt none] => dt == XSD_BOOLEAN
  | _ => false

/-- Canonical W3C SHACL-AF `true^^xsd:boolean` RDF term. -/
def XSD_TRUE : RdfTerm := RdfTerm.literal "true" XSD_BOOLEAN none

/-- Soundness of strict `sh:expression` conformance (`AF-INV-004`). -/
theorem conformsExpr_sound (vals : List RdfTerm) :
    conformsExpr vals = true ↔ vals = [XSD_TRUE] := by
  cases vals with
  | nil => simp [conformsExpr, XSD_TRUE]
  | cons v vs =>
    cases vs with
    | cons _ _ => simp [conformsExpr, XSD_TRUE]
    | nil =>
      cases v with
      | blank _ => simp [conformsExpr, XSD_TRUE]
      | iri _ => simp [conformsExpr, XSD_TRUE]
      | literal lex dt lang =>
        cases lang with
        | some _ => simp [conformsExpr, XSD_TRUE]
        | none =>
          by_cases hlex : lex = "true"
          · subst hlex
            simp [conformsExpr, XSD_TRUE]
          · simp [conformsExpr, XSD_TRUE, hlex]

/-- Budget-guarded step evaluator: returns `.refused` (exit 3) when remaining steps hit `0`. -/
def evalBudgeted (remainingSteps : Nat) (inner : Verdict) : Verdict :=
  if remainingSteps == 0 then .refused else inner

/-- Fail-closed budget preservation (`AF-INV-005`): budget exhaustion always yields `.refused`
    and cannot be masked by merging with any other verdict. -/
theorem budget_exhausted_fail_closed (inner other : Verdict) :
    evalBudgeted 0 inner = .refused ∧ (evalBudgeted 0 inner).merge other = .refused :=
  ⟨rfl, refused_absorbs other⟩

end ProvableContracts.Theorems.Shacl.AfStratified
