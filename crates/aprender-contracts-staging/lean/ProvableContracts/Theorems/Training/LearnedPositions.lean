import Mathlib.Data.List.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A table of learned positions
Contract: `contracts/learned-position-embedding-v1.yaml`.

Code: `LearnedPositionEmbedding::forward` in `crates/aprender-train/src/transformer/embedding.rs`,
and `add_learned_positions` in `crates/aprender-serve/src/gguf/ops.rs`, which every forward pass with
absolute positions calls. `checked` in `crates/aprender-serve/src/gguf/position_table.rs` decides if
a model loads with the table its file has. The table is one list, row after row, `d` values each. An
error of the code is `none`.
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
theorem d_values_per_position {α : Type} [Add α] (table hidden out : List α)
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

/-- `checked`: what a loader does with the table of a file, `none` if the file has none. -/
def checkedTable {α : Type} (absolute : Bool) (table : Option (List α)) (d : ℕ) :
    Option (Option (List α)) :=
  if !absolute then some table
  else
    let len := (table.map List.length).getD 0
    if len = 0 ∨ d = 0 ∨ len % d ≠ 0 then none else some table

/-- LPE-PRE-004. A model with absolute positions loads exactly when its file has a table of one or
more whole rows, and then with that table. Any other model loads. -/
theorem loads_iff_whole_rows {α : Type} (table : Option (List α)) (d : ℕ) (hd : 0 < d) :
    ((checkedTable true table d).isSome ↔
      ∃ rows t, 0 < rows ∧ table = some t ∧ t.length = rows * d) ∧
    (∀ out, checkedTable true table d = some out → out = table) ∧
    checkedTable false table d = some table := by
  refine ⟨?_, ?_, rfl⟩
  · cases table with
    | none => simp [checkedTable]
    | some t =>
      simp only [checkedTable, Bool.not_true, Bool.false_eq_true, if_false, Option.map_some,
        Option.getD_some]
      split
      · rename_i h
        simp only [Option.isSome_none, Bool.false_eq_true, false_iff, not_exists, not_and]
        rintro rows t' hrows ht hlen
        cases ht
        have : 0 < rows * d := Nat.mul_pos hrows hd
        rcases h with h | h | h
        · omega
        · omega
        · exact h (by rw [hlen, Nat.mul_mod_left])
      · rename_i h
        simp only [not_or, not_not] at h
        simp only [Option.isSome_some, true_iff]
        have hdiv := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h.2.2)
        refine ⟨t.length / d, t, Nat.pos_of_ne_zero fun h0 => ?_, rfl, hdiv.symm⟩
        rw [h0, Nat.zero_mul] at hdiv
        exact h.1 hdiv.symm
  · intro out hout
    simp only [checkedTable, Bool.not_true, Bool.false_eq_true, if_false] at hout
    split at hout
    · cases hout
    · exact (Option.some.inj hout).symm

end ProvableContracts.Training.LearnedPositions
