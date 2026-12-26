/-!
# 0-Byte Tied LM-Head Resolution & All-Zero Logits Guard (#9867)
Contract: `contracts/apr-load-fail-closed-config-v1.yaml` (`ALFCC-INV-004`,
`crates/aprender-serve/src/apr/loading_mmap.rs`, `crates/apr-cli/src/commands/{check,stage}.rs`).
Models the concrete `bytes.isEmpty && shape.prod > 0` tied-`lm_head` resolution with
rank-2 `Option` metadata checks and canonical embedding lookup, plus the `logitsValid` guard
rejecting empty, NaN, Inf, and all-zero logit vectors. Pure Lean 4 core (no Mathlib).
-/
namespace ProvableContracts.Theorems.Inference.TiedLmHeadZeroLogits
def lmHeadName : String := "lm_head.weight"
def outputWeightName : String := "output.weight"
structure EmbedEntry where
  size : Nat
  shape : List Nat
  deriving DecidableEq, Repr
def shapeProd (s : List Nat) : Nat := s.foldl (· * ·) 1
def optMatches (metaOpt : Option Nat) (dim : Nat) : Bool :=
  match metaOpt with | none => true | some m => m == dim
/-- Exact model of the 0-byte non-empty branch in `AprV2Model::get_tensor_f32` (`loading_mmap.rs`). -/
def resolveZeroByteTensor (name : String) (bytesLen : Nat) (shape : List Nat)
    (metaVocab metaHidden : Option Nat) (embeds : List EmbedEntry) : Option EmbedEntry :=
  if bytesLen == 0 && shapeProd shape > 0 then
    match shape with
    | [d0, d1] =>
      if (name == lmHeadName || name == outputWeightName) &&
         optMatches metaVocab d0 && optMatches metaHidden d1 then
        embeds.find? (fun e => e.size > 0 && e.shape == [d0, d1])
      else none
    | _ => none
  else none
inductive LogitVal where
  | zero | finiteNonZero | nan | inf
  deriving DecidableEq, Repr
def logitsAreAllZero (xs : List LogitVal) : Bool :=
  !xs.isEmpty && xs.all (fun x => x == .zero)
def logitsValid (xs : List LogitVal) : Bool :=
  !xs.isEmpty && !xs.any (fun x => x == .nan) &&
  !xs.any (fun x => x == .inf) && !logitsAreAllZero xs
theorem zero_byte_tied_resolves_sound (name : String) (bytesLen : Nat) (shape : List Nat)
    (mv mh : Option Nat) (embeds : List EmbedEntry) (e : EmbedEntry)
    (h : resolveZeroByteTensor name bytesLen shape mv mh embeds = some e) :
    bytesLen = 0 ∧ shapeProd shape > 0 ∧
    (name = lmHeadName ∨ name = outputWeightName) ∧
    (∃ d0 d1, shape = [d0, d1] ∧ optMatches mv d0 = true ∧ optMatches mh d1 = true) ∧
    e ∈ embeds ∧ e.size > 0 ∧ e.shape = shape := by
  unfold resolveZeroByteTensor at h
  split at h
  · rename_i hbz
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hbz
    cases shape with
    | nil => simp at h
    | cons d0 rest =>
      cases rest with
      | nil => simp at h
      | cons d1 tail =>
        cases tail with
        | cons _ _ => simp at h
        | nil =>
          simp only at h
          split at h
          · rename_i hcond
            simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hcond
            have hmem := List.mem_of_find?_eq_some h
            have hpred := List.find?_some h
            simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hpred
            exact ⟨hbz.1, hbz.2, hcond.1.1, ⟨d0, d1, rfl, hcond.1.2, hcond.2⟩, hmem, hpred.1, hpred.2⟩
          · cases h
  · cases h
theorem logits_valid_iff (xs : List LogitVal) :
    logitsValid xs = true ↔
      xs ≠ [] ∧ (∀ x ∈ xs, x ≠ .nan ∧ x ≠ .inf) ∧ (∃ x ∈ xs, x = .finiteNonZero) := by
  constructor
  · intro hv
    simp only [logitsValid, logitsAreAllZero, Bool.and_eq_true, Bool.not_eq_true'] at hv
    rcases hv with ⟨⟨⟨hne, hnan⟩, hinf⟩, hnotall⟩
    have hne' : xs ≠ [] := by intro h; subst h; simp at hne
    have hfin : ∀ x ∈ xs, x ≠ .nan ∧ x ≠ .inf := fun x hx =>
      ⟨fun h => by subst h; have : xs.any (fun y => y == .nan) = true := List.any_eq_true.mpr ⟨.nan, hx, rfl⟩; simp_all,
       fun h => by subst h; have : xs.any (fun y => y == .inf) = true := List.any_eq_true.mpr ⟨.inf, hx, rfl⟩; simp_all⟩
    simp [hne] at hnotall
    rcases hnotall with ⟨x, hx, hxz⟩
    have ⟨h1, h2⟩ := hfin x hx
    exact ⟨hne', hfin, by cases x with
      | zero => exact absurd rfl hxz
      | finiteNonZero => exact ⟨.finiteNonZero, hx, rfl⟩
      | nan => exact absurd rfl h1
      | inf => exact absurd rfl h2⟩
  · rintro ⟨hne, hfin, ⟨_, hx₀, rfl⟩⟩
    have hneB : (!xs.isEmpty) = true := by cases xs with | nil => exact absurd rfl hne | cons _ _ => rfl
    have hnan : xs.any (fun x => x == .nan) = false := by
      cases h : xs.any (fun x => x == .nan) with
      | false => rfl
      | true => rcases List.any_eq_true.mp h with ⟨y, hy, hEq⟩; exact absurd (eq_of_beq hEq) (hfin y hy).1
    have hinf : xs.any (fun x => x == .inf) = false := by
      cases h : xs.any (fun x => x == .inf) with
      | false => rfl
      | true => rcases List.any_eq_true.mp h with ⟨y, hy, hEq⟩; exact absurd (eq_of_beq hEq) (hfin y hy).2
    have hnotall : xs.all (fun x => x == .zero) = false := by
      cases h : xs.all (fun x => x == .zero) with
      | false => rfl
      | true => cases List.all_eq_true.mp h .finiteNonZero hx₀
    simp [logitsValid, logitsAreAllZero, hneB, hnan, hinf, hnotall]
/-- Combined soundness property for `ALFCC-INV-004` pinning 0-byte tied `lm_head` and `logitsValid`. -/
theorem tied_lmhead_and_zero_logits_sound (name : String) (bytesLen : Nat) (shape : List Nat)
    (mv mh : Option Nat) (embeds : List EmbedEntry) (e : EmbedEntry) (xs : List LogitVal) :
    (resolveZeroByteTensor name bytesLen shape mv mh embeds = some e →
      bytesLen = 0 ∧ shapeProd shape > 0 ∧ (name = lmHeadName ∨ name = outputWeightName) ∧
      (∃ d0 d1, shape = [d0, d1] ∧ optMatches mv d0 = true ∧ optMatches mh d1 = true) ∧
      e ∈ embeds ∧ e.size > 0 ∧ e.shape = shape) ∧
    (logitsValid xs = true ↔
      xs ≠ [] ∧ (∀ x ∈ xs, x ≠ .nan ∧ x ≠ .inf) ∧ (∃ x ∈ xs, x = .finiteNonZero)) :=
  ⟨zero_byte_tied_resolves_sound name bytesLen shape mv mh embeds e, logits_valid_iff xs⟩
end ProvableContracts.Theorems.Inference.TiedLmHeadZeroLogits
