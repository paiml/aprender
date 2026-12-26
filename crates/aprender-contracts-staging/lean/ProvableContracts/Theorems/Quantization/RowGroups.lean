/-!
# Several rows of a matvec summed side by side

A row of a matvec is a sum in a fixed order: `s := step s row col` for `col = 0, 1, .., n - 1`,
where `step` multiplies and adds with rounding. Rounded addition is not associative, so the
order of one row may not change. The rows do not read each other, though.

`groupSums` walks `g` rows together: column 0 of every row, then column 1 of every row, and so
on. `groupSums_eq` proves that every row still gets the sum of its own loop, for *any* `step`,
and `grouped_matvec_eq` that lane `i % g` of group `i / g` is row `i`, so that the groups give
the whole output. The program reads the columns in squares of `g` and then the rest:
`squareColumns_eq` proves that this is the plain order `0, 1, .., n - 1`, and `squared_matvec_eq`
puts both together. `split_columns_is_wrong` shows that the usual way to use the lanes of a vector
register, several sums over the columns of one row, does change the result.
-/

namespace ProvableContracts.Quantization.RowGroups

variable {S : Type}

/-- The sum of one row over the columns of `cols`, in that order. -/
def rowSum (step : S → Nat → Nat → S) (z : S) (cols : List Nat) (row : Nat) : S :=
  cols.foldl (fun s col => step s row col) z

/-- `g` rows from `first` on: one column of all rows before the next column. -/
def groupSums (step : S → Nat → Nat → S) (g first : Nat) (cols : List Nat) (sums : Fin g → S) :
    Fin g → S :=
  cols.foldl (fun sums col => fun lane => step (sums lane) (first + lane.val) col) sums

/-- Every lane holds the sum of its own row, whatever `step` is. -/
theorem groupSums_eq (step : S → Nat → Nat → S) (g first : Nat) (cols : List Nat)
    (sums : Fin g → S) (lane : Fin g) :
    groupSums step g first cols sums lane =
      rowSum step (sums lane) cols (first + lane.val) := by
  induction cols generalizing sums with
  | nil => rfl
  | cons col cols ih =>
    simpa [groupSums, rowSum] using ih fun lane => step (sums lane) (first + lane.val) col

/-- Output `i` of the grouped matvec, lane `i % g` of the group that starts at row `i / g * g`,
is the sum of row `i` alone. The last group may be short: the statement is about each row. -/
theorem grouped_matvec_eq (step : S → Nat → Nat → S) (z : S) (g : Nat) (hg : 0 < g) (n i : Nat) :
    groupSums step g (i / g * g) (List.range n) (fun _ => z) ⟨i % g, Nat.mod_lt i hg⟩ =
      rowSum step z (List.range n) i := by
  rw [groupSums_eq]
  simp only [Nat.div_add_mod']

/-- The columns in the order of the program: `n / g` squares of `g` columns, then the rest. -/
def squareColumns (g n : Nat) : List Nat :=
  ((List.range (n / g)).flatMap fun square => (List.range g).map fun j => square * g + j) ++
    (List.range (n % g)).map fun j => n / g * g + j

theorem squares_eq (g q : Nat) :
    ((List.range q).flatMap fun square => (List.range g).map fun j => square * g + j) =
      List.range (q * g) := by
  induction q with
  | zero => simp
  | succ q ih => simp [List.range_succ, ih, Nat.succ_mul, List.range_add]

/-- Squares and rest visit every column once, from the first to the last. -/
theorem squareColumns_eq (g n : Nat) : squareColumns g n = List.range n := by
  rw [squareColumns, squares_eq, ← List.range_add, Nat.div_add_mod']

/-- Output `i` of the matvec that walks groups of `g` rows in squares of `g` columns is the sum of
row `i` alone, from its first column to its last. -/
theorem squared_matvec_eq (step : S → Nat → Nat → S) (z : S) (g : Nat) (hg : 0 < g) (n i : Nat) :
    groupSums step g (i / g * g) (squareColumns g n) (fun _ => z) ⟨i % g, Nat.mod_lt i hg⟩ =
      rowSum step z (List.range n) i := by
  rw [squareColumns_eq, grouped_matvec_eq step z g hg n i]

/-- Addition that keeps one decimal digit, a small rounded addition. -/
def add1 (a b : Nat) : Nat := if a + b < 10 then a + b else (a + b) / 10 * 10

/-- Four columns of 9: in order the sum is 10, as two sums over the even and the odd columns
it is 20. -/
theorem split_columns_is_wrong :
    let row := rowSum (fun s _ _ => add1 s 9) 0
    row [0, 1, 2, 3] 0 = 10 ∧ add1 (row [0, 2] 0) (row [1, 3] 0) = 20 := by
  decide

end ProvableContracts.Quantization.RowGroups
