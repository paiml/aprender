/-!
# Document Integrity A — Headings, SVG Safety, Table Parity
Contract: `contracts/document-integrity-v1.yaml` (`DI-INV-001`..`DI-INV-003`).
Models `validate_heading_hierarchy`, `validate_svg`, `validate_tables` in
`crates/aprender-contracts/src/doc_integrity.rs`. Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Document.DocumentIntegrityA
def noSkips : List Nat → Bool
  | [] | [_] => true
  | a :: b :: rest => decide (b ≤ a + 1) && noSkips (b :: rest)
def validLevel (n : Nat) : Bool := decide (1 ≤ n ∧ n ≤ 6)
def validHeadings : List Nat → Bool
  | [] => true
  | h :: rest => (h == 1) && rest.all (fun x => x != 1 && validLevel x) && noSkips (h :: rest)
def noSkipsProp (hs : List Nat) : Prop :=
  ∀ i (hi : i + 1 < hs.length), hs[i + 1] ≤ hs[i] + 1
theorem noSkips_iff : ∀ hs, noSkips hs = true ↔ noSkipsProp hs
  | [] => ⟨fun _ i hi => by simp at hi, fun _ => rfl⟩
  | [_] => ⟨fun _ i hi => by simp at hi, fun _ => rfl⟩
  | a :: b :: rest => by
    simp only [noSkips, Bool.and_eq_true, decide_eq_true_eq, noSkips_iff (b :: rest)]
    constructor
    · rintro ⟨hab, hrest⟩ i hi
      cases i with | zero => exact hab | succ k => exact hrest k (by simp at hi ⊢; omega)
    · intro h; exact ⟨h 0 (by simp), fun k hk => h (k + 1) (by simp at hk ⊢; omega)⟩
theorem count_eq_zero_iff {α : Type} [BEq α] [LawfulBEq α] (x : α) :
    ∀ (xs : List α), xs.all (· != x) = true ↔ xs.count x = 0
  | [] => by simp
  | y :: ys => by
    simp only [List.all_cons, Bool.and_eq_true, bne_iff_ne, List.count_cons, count_eq_zero_iff x ys]
    by_cases h : y = x <;> simp [h]
/-- DI-INV-001: Heading list passes iff empty or starts with H1, has one H1, levels in 1..6, no skips. -/
theorem heading_hierarchy_sound_complete (hs : List Nat) :
    validHeadings hs = true ↔
      hs = [] ∨ ∃ h rest, hs = h :: rest ∧ h = 1 ∧ hs.count 1 = 1 ∧
        (∀ x ∈ hs, 1 ≤ x ∧ x ≤ 6) ∧ noSkipsProp hs := by
  cases hs with
  | nil => simp [validHeadings]
  | cons h rest =>
    simp only [validHeadings, validLevel, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
      bne_iff_ne, decide_eq_true_eq, noSkips_iff, List.cons_ne_nil, false_or, List.cons.injEq]
    constructor
    · rintro ⟨⟨rfl, hall⟩, hns⟩
      have hcnt : rest.count 1 = 0 := (count_eq_zero_iff 1 rest).mp
        (List.all_eq_true.mpr fun x hx => bne_iff_ne.mpr (hall x hx).1)
      refine ⟨1, rest, ⟨rfl, rfl⟩, rfl, by simp [hcnt], ?_, hns⟩
      intro x hx; simp only [List.mem_cons] at hx
      rcases hx with rfl | hx
      · exact ⟨by omega, by omega⟩
      · exact (hall x hx).2
    · rintro ⟨h', rest', ⟨rfl, rfl⟩, rfl, hcnt, hbnd, hns⟩
      simp only [List.count_cons, beq_self_eq_true, ↓reduceIte] at hcnt
      have hzero : rest.all (· != 1) = true := (count_eq_zero_iff 1 rest).mpr (by omega)
      refine ⟨⟨rfl, fun x hx => ⟨?_, hbnd x (List.mem_cons_of_mem 1 hx)⟩⟩, hns⟩
      exact bne_iff_ne.mp (List.all_eq_true.mp hzero x hx)
inductive SvgTag where | svg | script | foreignObject | other deriving DecidableEq
structure SvgDoc where
  tags : List SvgTag
  hasViewBox : Bool
  hasXmlns : Bool
def validSvg (d : SvgDoc) : Bool :=
  d.tags.contains .svg && d.hasViewBox && d.hasXmlns &&
    d.tags.all (· != .script) && d.tags.all (· != .foreignObject)
/-- DI-INV-002: Valid SVG contains `<svg>`, `viewBox`, `xmlns`, and zero `<script>`/`<foreignObject>`. -/
theorem svg_no_script_injection (d : SvgDoc) :
    validSvg d = true ↔ .svg ∈ d.tags ∧ d.hasViewBox = true ∧ d.hasXmlns = true ∧
      d.tags.count .script = 0 ∧ d.tags.count .foreignObject = 0 := by
  simp only [validSvg, Bool.and_eq_true, List.contains_iff_mem, count_eq_zero_iff, and_assoc]
def validTable (headerCols sepCols : Nat) (rowCols : List Nat) : Bool :=
  (sepCols == headerCols) && rowCols.all (· == headerCols)
/-- DI-INV-003: Valid GFM table has separator and every row matching header column count. -/
theorem table_column_parity (headerCols sepCols : Nat) (rowCols : List Nat) :
    validTable headerCols sepCols rowCols = true ↔
      sepCols = headerCols ∧ ∀ r ∈ rowCols, r = headerCols := by
  simp only [validTable, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
end ProvableContracts.Theorems.Document.DocumentIntegrityA
