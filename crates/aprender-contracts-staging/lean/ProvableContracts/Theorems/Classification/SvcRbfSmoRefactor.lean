/-!
# SVC RBF SMO Fit Refactor Equivalence (#9847 / #9885)
Contract: `contracts/svc-rbf-v1.yaml` (`SR-INV-006`, `crates/aprender-core/src/classification/svc_rbf.rs`).
Models symmetric kernel matrix, row/column decision equivalence, SMO box bounds `0 <= L <= H <= C`,
SMO box and equality preservation, and `DualProblem::second_index` (`j != i` with strict `|E_i - E_j| > 0`).
Floating-point bit-parity is witnessed by `tests_svc_smo_reference::fit_matches_the_repeating_solver`.
-/
namespace ProvableContracts.Theorems.Classification.SvcRbfSmoRefactor
def symKernel {α : Type} (k : Nat → Nat → α) (i j : Nat) : α :=
  if i ≤ j then k i j else k j i
def decisionRow (k : Nat → Nat → Int) (alpha signs : Nat → Int)
    (bias : Int) (i : Nat) (indices : List Nat) : Int :=
  indices.foldl
    (fun s j => if alpha j ≠ 0 then s + alpha j * signs j * symKernel k i j else s) bias
def decisionCol (k : Nat → Nat → Int) (alpha signs : Nat → Int)
    (bias : Int) (i : Nat) (indices : List Nat) : Int :=
  indices.foldl
    (fun s j => if alpha j ≠ 0 then s + alpha j * signs j * symKernel k j i else s) bias
def pairBounds (sameSign : Bool) (ai aj c : Int) : Int × Int :=
  if sameSign then (max 0 (ai + aj - c), min c (ai + aj))
  else (max 0 (aj - ai), min c (c + (aj - ai)))
def smoAlphaINew (sameSign : Bool) (ai aj ajNew : Int) : Int :=
  if sameSign then ai + (aj - ajNew) else ai - (aj - ajNew)
/-- Step matching `DualProblem::second_index` (`best_delta` starts at `0`, strict `d > best_delta`). -/
def selectStep (i : Nat) (err : Nat → Int) (state : Option Nat × Nat) (j : Nat) : Option Nat × Nat :=
  if j == i then state
  else
    let d := Int.natAbs (err i - err j)
    if d > state.2 then (some j, d) else state
def selectSecond (i : Nat) (err : Nat → Int) (cand : List Nat) : Option Nat :=
  (cand.foldl (selectStep i err) (none, 0)).1
theorem kernel_matrix_symmetric {α : Type} (k : Nat → Nat → α) (i j : Nat) :
    symKernel k i j = symKernel k j i := by
  unfold symKernel
  by_cases hij : i ≤ j
  · by_cases hji : j ≤ i
    · have heq : i = j := Nat.le_antisymm hij hji; subst heq; simp
    · simp [hij, hji]
  · have hji : j ≤ i := Nat.le_of_not_ge hij; simp [hij, hji]
theorem decision_row_eq_col (k : Nat → Nat → Int) (alpha signs : Nat → Int)
    (bias : Int) (i : Nat) (indices : List Nat) :
    decisionRow k alpha signs bias i indices = decisionCol k alpha signs bias i indices := by
  unfold decisionRow decisionCol
  induction indices generalizing bias with
  | nil => rfl
  | cons j js ih => simp only [List.foldl_cons, kernel_matrix_symmetric k i j]; exact ih _
theorem pair_bounds_valid (sameSign : Bool) (ai aj c : Int)
    (hai0 : 0 ≤ ai) (haic : ai ≤ c) (haj0 : 0 ≤ aj) (hajc : aj ≤ c) :
    let lh := pairBounds sameSign ai aj c
    0 ≤ lh.1 ∧ lh.1 ≤ lh.2 ∧ lh.2 ≤ c := by
  cases sameSign <;> simp only [pairBounds, ↓reduceIte, Bool.false_eq_true] <;> omega
theorem smo_step_preserves_box_and_equality (sameSign : Bool) (ai aj ajNew c : Int)
    (hlo : (pairBounds sameSign ai aj c).1 ≤ ajNew)
    (hhi : ajNew ≤ (pairBounds sameSign ai aj c).2) :
    let aiNew := smoAlphaINew sameSign ai aj ajNew
    (0 ≤ ajNew ∧ ajNew ≤ c) ∧ (0 ≤ aiNew ∧ aiNew ≤ c) ∧
    (if sameSign then aiNew + ajNew = ai + aj else ajNew - aiNew = aj - ai) := by
  cases sameSign <;>
    simp only [pairBounds, smoAlphaINew, ↓reduceIte, Bool.false_eq_true] at hlo hhi ⊢ <;> omega
theorem second_index_ne_i (i j : Nat) (err : Nat → Int) (cand : List Nat)
    (hj : selectSecond i err cand = some j) :
    j ≠ i ∧ 0 < Int.natAbs (err i - err j) := by
  have hfold : ∀ (cs : List Nat) (st : Option Nat × Nat),
      (∀ x, st.1 = some x → x ≠ i ∧ 0 < Int.natAbs (err i - err x)) →
      ∀ x, (cs.foldl (selectStep i err) st).1 = some x → x ≠ i ∧ 0 < Int.natAbs (err i - err x) := by
    intro cs
    induction cs with
    | nil => intro st hst x hx; exact hst x hx
    | cons a as ih =>
      intro st hst x hx
      simp only [List.foldl_cons] at hx
      apply ih (selectStep i err st a) _ x hx
      intro y hy
      unfold selectStep at hy
      by_cases hai : a = i
      · simp [hai] at hy; exact hst y hy
      · have hbeq : (a == i) = false := beq_false_of_ne hai
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hy
        split at hy
        · simp only at hy; injection hy with hya; subst hya
          exact ⟨hai, by omega⟩
        · exact hst y hy
  exact hfold cand (none, 0) (fun _ hc => by cases hc) j hj
/-- Combined soundness result for `SR-INV-006` covering all SMO refactor clauses. -/
theorem svc_rbf_smo_refactor_sound (k : Nat → Nat → Int) (alpha signs err : Nat → Int)
    (bias ai aj ajNew c : Int) (sameSign : Bool) (i j : Nat) (indices cand : List Nat)
    (hai0 : 0 ≤ ai) (haic : ai ≤ c) (haj0 : 0 ≤ aj) (hajc : aj ≤ c)
    (hlo : (pairBounds sameSign ai aj c).1 ≤ ajNew) (hhi : ajNew ≤ (pairBounds sameSign ai aj c).2) :
    decisionRow k alpha signs bias i indices = decisionCol k alpha signs bias i indices ∧
    (0 ≤ (pairBounds sameSign ai aj c).1 ∧ (pairBounds sameSign ai aj c).1 ≤ (pairBounds sameSign ai aj c).2 ∧
      (pairBounds sameSign ai aj c).2 ≤ c) ∧
    ((0 ≤ ajNew ∧ ajNew ≤ c) ∧ (0 ≤ smoAlphaINew sameSign ai aj ajNew ∧ smoAlphaINew sameSign ai aj ajNew ≤ c) ∧
      (if sameSign then smoAlphaINew sameSign ai aj ajNew + ajNew = ai + aj
       else ajNew - smoAlphaINew sameSign ai aj ajNew = aj - ai)) ∧
    (selectSecond i err cand = some j → j ≠ i ∧ 0 < Int.natAbs (err i - err j)) :=
  ⟨decision_row_eq_col k alpha signs bias i indices,
   pair_bounds_valid sameSign ai aj c hai0 haic haj0 hajc,
   smo_step_preserves_box_and_equality sameSign ai aj ajNew c hlo hhi,
   second_index_ne_i i j err cand⟩
end ProvableContracts.Theorems.Classification.SvcRbfSmoRefactor
