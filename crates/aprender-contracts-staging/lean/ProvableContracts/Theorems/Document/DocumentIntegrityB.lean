/-!
# Document Integrity B — README Drift, Links, Code Fences
Contract: `contracts/document-integrity-v1.yaml` (`DI-POST-004`, `DI-INV-005`, `DI-INV-006`).
Models `detect_readme_drift`, `validate_links`, `validate_code_fences` in
`crates/aprender-contracts/src/doc_integrity.rs`. Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Document.DocumentIntegrityB
def diffLines : List String → List String → Nat
  | [], [] => 0
  | x :: xs, y :: ys => (if x == y then 0 else 1) + diffLines xs ys
  | _ :: xs, [] => 1 + xs.length
  | [], _ :: ys => 1 + ys.length
def isStale (actual generated : List String) : Bool := diffLines actual generated != 0
theorem diffLines_eq_zero_iff : ∀ a g, diffLines a g = 0 ↔ a = g
  | [], [] => by simp [diffLines]
  | _ :: _, [] => by simp [diffLines]
  | [], _ :: _ => by simp [diffLines]
  | x :: xs, y :: ys => by
    simp only [diffLines, Nat.add_eq_zero_iff, diffLines_eq_zero_iff xs ys, List.cons.injEq]
    by_cases h : x = y <;> simp [h]
/-- DI-POST-004: Normalized README drift detection is sound and complete (`¬stale ↔ actual = generated`). -/
theorem readme_drift_sound_complete (actual generated : List String) :
    isStale actual generated = false ↔ actual = generated := by
  simp only [isStale, bne_eq_false_iff_eq, diffLines_eq_zero_iff]
def jsPrefix : List Char := "javascript:".toList
def spaceChar : Char := ' '
def validLink (url : List Char) : Bool :=
  !url.isEmpty && !(jsPrefix.isPrefixOf url) && !url.contains spaceChar
def validLinks (urls : List (List Char)) : Bool := urls.all validLink
/-- DI-INV-005: Valid links are non-empty, free of `javascript:` prefix, and contain no spaces. -/
theorem link_wellformedness (urls : List (List Char)) :
    validLinks urls = true ↔
      ∀ u ∈ urls, u.length > 0 ∧ jsPrefix.isPrefixOf u = false ∧ spaceChar ∉ u := by
  simp only [validLinks, validLink, List.all_eq_true, Bool.and_eq_true, Bool.not_eq_true',
    Bool.eq_false_iff, ne_eq, List.contains_iff_mem]
  constructor
  · intro h u hu; obtain ⟨⟨hne, hjs⟩, hsp⟩ := h u hu
    cases u with | nil => exact absurd rfl hne | cons _ _ => exact ⟨by simp, hjs, hsp⟩
  · intro h u hu; obtain ⟨hlen, hjs, hsp⟩ := h u hu
    cases u with | nil => simp at hlen | cons _ _ => exact ⟨⟨by simp, hjs⟩, hsp⟩
def validCodeFences (langs : List (List Char)) : Bool := langs.all (fun l => !l.isEmpty)
/-- DI-INV-006: Valid code fences all carry non-empty language tags. -/
theorem code_fence_language (langs : List (List Char)) :
    validCodeFences langs = true ↔ ∀ l ∈ langs, l.length > 0 := by
  simp only [validCodeFences, List.all_eq_true, Bool.not_eq_true',
    List.isEmpty_eq_false_iff_exists_mem]
  constructor
  · intro h l hl; obtain ⟨c, hc⟩ := h l hl; exact List.length_pos_of_mem hc
  · intro h l hl; cases l with
    | nil => have := h [] hl; simp at this
    | cons c _ => exact ⟨c, by simp⟩
end ProvableContracts.Theorems.Document.DocumentIntegrityB
