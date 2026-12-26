import Mathlib.Data.List.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A table of learned positions
Contract: `contracts/learned-position-embedding-v1.yaml`.

Code: `LearnedPositionEmbedding::forward` in `crates/aprender-train/src/transformer/embedding.rs`,
and `add_learned_positions` in `crates/aprender-serve/src/gguf/ops.rs`, which every forward pass with
absolute positions calls. The table is one list, row after row, `d` values each. An error of the
code is `none`.
-/

namespace ProvableContracts.Training.LearnedPositions

/-- `LearnedPositionEmbedding::forward`: the rows `0 .. seqLen`, or an error. -/
def tableRows {α : Type} (table : List α) (maxPos d seqLen : ℕ) : Option (List α) :=
  if maxPos < seqLen then none else some (table.take (seqLen * d))

/-- `add_learned_positions`: adds the rows from `position` on to `hidden`, or an error. -/
def addTableRows {α : Type} [Add α] (hidden table : List α) (d position : ℕ) : Option (List α) :=
  if position * d + hidden.length ≤ table.length then
    some (List.zipWith (· + ·) hidden (table.drop (position * d)))
  else none

/-- LPE-BND-001. There is a result exactly when every position that is asked for has a row in the
table. -/
theorem result_iff_positions_in_table {α : Type} [Add α] (table hidden : List α) (maxPos d : ℕ)
    (hd : 0 < d) (htable : table.length = maxPos * d) :
    (∀ seqLen, (tableRows table maxPos d seqLen).isSome ↔ ∀ pos < seqLen, pos < maxPos) ∧
    (∀ rows position, 0 < rows → hidden.length = rows * d →
      ((addTableRows hidden table d position).isSome ↔ ∀ r < rows, position + r < maxPos)) := by
  constructor
  · intro seqLen
    unfold tableRows
    split
    · rename_i h
      simp only [Option.isSome_none, Bool.false_eq_true, false_iff, not_forall]
      exact ⟨maxPos, h, lt_irrefl _⟩
    · rename_i h
      simp only [Option.isSome_some, true_iff]
      exact fun pos hp => by omega
  · intro rows position hrows hlen
    have key : position * d + hidden.length ≤ table.length ↔ position + rows ≤ maxPos := by
      rw [hlen, htable, ← Nat.add_mul]
      exact Nat.mul_le_mul_right_iff hd
    unfold addTableRows
    split
    · rename_i h
      simp only [Option.isSome_some, true_iff]
      have := key.mp h
      exact fun r hr => by omega
    · rename_i h
      simp only [Option.isSome_none, Bool.false_eq_true, false_iff, not_forall]
      have : ¬ position + rows ≤ maxPos := fun h' => h (key.mpr h')
      exact ⟨rows - 1, by omega, by omega⟩

/-- LPE-EQ-002. Position `pos` gets row `pos` of the table, whatever the length of the sequence and
wherever it starts. -/
theorem each_position_gets_its_own_row {α : Type} [Add α] (table hidden out : List α)
    (maxPos d : ℕ) :
    (∀ seqLen pos j, tableRows table maxPos d seqLen = some out → pos < seqLen → j < d →
      out[pos * d + j]? = table[pos * d + j]?) ∧
    (∀ position r j h t, addTableRows hidden table d position = some out →
      hidden[r * d + j]? = some h → table[(position + r) * d + j]? = some t →
      out[r * d + j]? = some (h + t)) := by
  constructor
  · intro seqLen pos j hout hpos hj
    unfold tableRows at hout
    split at hout
    · cases hout
    · cases hout
      have : pos * d + j < seqLen * d := by
        calc pos * d + j < pos * d + d := by omega
          _ = (pos + 1) * d := by ring
          _ ≤ seqLen * d := Nat.mul_le_mul_right d hpos
      rw [List.getElem?_take_of_lt this]
  · intro position r j h t hout hh ht
    unfold addTableRows at hout
    split at hout
    · cases hout
      rw [List.getElem?_zipWith, List.getElem?_drop, hh,
        show position * d + (r * d + j) = (position + r) * d + j by ring, ht]
    · cases hout

/-- LPE-INV-003. The output holds `d` values for each position. -/
theorem output_holds_d_values_per_position {α : Type} [Add α] (table hidden out : List α)
    (maxPos d : ℕ) (htable : table.length = maxPos * d) :
    (∀ seqLen, tableRows table maxPos d seqLen = some out → out.length = seqLen * d) ∧
    (∀ rows position, hidden.length = rows * d → addTableRows hidden table d position = some out →
      out.length = rows * d) := by
  constructor
  · intro seqLen hout
    unfold tableRows at hout
    split at hout
    · cases hout
    · rename_i h
      cases hout
      rw [List.length_take, htable]
      exact Nat.min_eq_left (Nat.mul_le_mul_right d (by omega))
  · intro rows position hlen hout
    unfold addTableRows at hout
    split at hout
    · rename_i h
      cases hout
      rw [List.length_zipWith, List.length_drop]
      omega
    · cases hout

end ProvableContracts.Training.LearnedPositions
