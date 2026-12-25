import Mathlib.Data.List.Basic

/-!
# The edge tiles of the shared-`B` matrix product

`SharedBBlock::edge_tile` (`crates/aprender-compute/src/blis/parallel.rs`) used to compute each cell
of a short tile on its own: start at zero, add `A[p, i] * B[p, j]` for `p = 0 … kc - 1`, add the sum
to `C`. Now one step `p` updates all cells of the tile at once, in vectors of a buffer that starts
at zero, and the buffer is added to `C` afterwards.

`cell_of_steps` proves that every cell gets the same operations in the same order. Nothing is
assumed about `add` and `mul`, so the statement holds for rounded floats, bit for bit. What does
matter is where the sum starts: `start_at_c_differs` shows that starting it at `C` instead of adding
at the end is another computation as soon as the addition rounds.
-/

namespace ProvableContracts.MatMul.EdgeSum

variable {α : Type*}

/-- One step: every cell of the tile gets its product. Cells outside `rows × cols` are masked. -/
def step (add mul : α → α → α) (rows cols : ℕ) (a b : ℕ → ℕ → α) (s : ℕ → ℕ → α) (p : ℕ) :
    ℕ → ℕ → α :=
  fun i j => if i < rows ∧ j < cols then add (s i j) (mul (a p i) (b p j)) else s i j

/-- All steps of the tile, from a buffer of zeros. -/
def buffer (add mul : α → α → α) (zero : α) (rows cols : ℕ) (a b : ℕ → ℕ → α) (kc : ℕ) :
    ℕ → ℕ → α :=
  (List.range kc).foldl (step add mul rows cols a b) fun _ _ => zero

/-- The old loop for one cell: the sum over `p`, from zero. -/
def cellSum (add mul : α → α → α) (zero : α) (a b : ℕ → ℕ → α) (kc i j : ℕ) : α :=
  (List.range kc).foldl (fun s p => add s (mul (a p i) (b p j))) zero

theorem foldl_step (add mul : α → α → α) (rows cols : ℕ) (a b : ℕ → ℕ → α) (ps : List ℕ)
    (s : ℕ → ℕ → α) (i j : ℕ) :
    ps.foldl (step add mul rows cols a b) s i j =
      if i < rows ∧ j < cols then ps.foldl (fun t p => add t (mul (a p i) (b p j))) (s i j)
      else s i j := by
  induction ps generalizing s with
  | nil => simp
  | cons p ps ih =>
    rw [List.foldl_cons, ih]
    by_cases h : i < rows ∧ j < cols
    · simp [step, h]
    · simp only [step, if_neg h]

-- Status: proved
/-- **Step by step is cell by cell.** After all steps the buffer holds, in every cell of the tile,
the sum the old loop computed for it, for any addition and multiplication. -/
theorem cell_of_steps (add mul : α → α → α) (zero : α) {rows cols : ℕ} (a b : ℕ → ℕ → α) (kc : ℕ)
    {i j : ℕ} (hi : i < rows) (hj : j < cols) :
    buffer add mul zero rows cols a b kc i j = cellSum add mul zero a b kc i j := by
  rw [buffer, foldl_step, if_pos ⟨hi, hj⟩, cellSum]

-- Status: proved
/-- Adding the buffer to `C` changes the cells of the tile as the old loop did, and no other. -/
theorem tile_update (add mul : α → α → α) (zero : α) (rows cols : ℕ) (a b c : ℕ → ℕ → α)
    (kc i j : ℕ) :
    (if i < rows ∧ j < cols then add (c i j) (buffer add mul zero rows cols a b kc i j)
      else c i j) =
      if i < rows ∧ j < cols then add (c i j) (cellSum add mul zero a b kc i j) else c i j := by
  by_cases h : i < rows ∧ j < cols
  · simp only [if_pos h, cell_of_steps add mul zero a b kc h.1 h.2]
  · simp only [if_neg h]

/-- An addition with few digits, as floats have: from 8 on, results are multiples of 4. -/
def coarseAdd (x y : ℕ) : ℕ := if x + y < 8 then x + y else (x + y) / 4 * 4

/-- **Starting at `C` is another computation.** For `C = 8` and two products of 3, the sum from zero
is 6 and `8 + 6` is stored as 12. Started at 8, each 3 is lost on its own and 8 remains. -/
theorem start_at_c_differs :
    coarseAdd 8 (cellSum coarseAdd (· * ·) 0 (fun _ _ => 1) (fun _ _ => 3) 2 0 0) = 12 ∧
      cellSum coarseAdd (· * ·) 8 (fun _ _ => 1) (fun _ _ => 3) 2 0 0 = 8 := by
  decide

end ProvableContracts.MatMul.EdgeSum
