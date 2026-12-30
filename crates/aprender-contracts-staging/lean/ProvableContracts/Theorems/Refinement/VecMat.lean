/-!
# `vecmat_accumulate` reads weights by row and gives the column-by-column sums

Models `trueno::scalar_kernels::vecmat_accumulate`. `α` is any type with any `add` and `mul`: no
algebraic law is assumed, so the equality is about the order of the operations and holds for `f32`
as it is rounded. It does not hold for a kernel that fuses a multiply with an add.
-/

namespace ProvableContracts.Refinement.VecMat

variable {α : Type _}

/-- `y[j] += a * x[j]` for every `j` (`axpy_loop`; `zip` stops at the shorter slice). -/
def axpy (add mul : α → α → α) (y : List α) (a : α) (x : List α) : List α :=
  List.zipWith (fun o v => add o (mul a v)) y x

/-- The kernel: one `axpy` per input value, in order. `rows` holds the rows of `w`. -/
def vecmat (add mul : α → α → α) (y : List α) : List (α × List α) → List α
  | [] => y
  | (a, row) :: rest => vecmat add mul (axpy add mul y a row) rest

/-- The loop it replaced: output `j` starts at `s` and adds its terms in ascending `i`. -/
def column (add mul : α → α → α) (j : Nat) (s : α) (rows : List (α × List α)) : Option α :=
  rows.foldlM (fun s r => (r.2[j]?).map fun v => add s (mul r.1 v)) s

-- Status: proved
/-- The kernel keeps the number of outputs when every weight row is that long. -/
theorem vecmat_length (add mul : α → α → α) (rows : List (α × List α)) (y : List α)
    (h : ∀ r ∈ rows, r.2.length = y.length) : (vecmat add mul y rows).length = y.length := by
  induction rows generalizing y with
  | nil => rfl
  | cons r rest ih =>
    have hr : r.2.length = y.length := h r (by simp)
    have hl : (axpy add mul y r.1 r.2).length = y.length := by simp [axpy, hr]
    rw [vecmat, ih _ (fun q hq => by rw [hl]; exact h q (by simp [hq])), hl]

-- Status: proved
/-- Output `j` of the kernel is the ordered sum down column `j`, operation for operation. -/
theorem vecmat_eq_column (add mul : α → α → α) (rows : List (α × List α)) (y : List α)
    (h : ∀ r ∈ rows, r.2.length = y.length) (j : Nat) (hj : j < y.length) :
    (vecmat add mul y rows)[j]? = column add mul j y[j] rows := by
  induction rows generalizing y with
  | nil => simp [vecmat, column, hj]
  | cons r rest ih =>
    have hr : r.2.length = y.length := h r (by simp)
    have hl : (axpy add mul y r.1 r.2).length = y.length := by simp [axpy, hr]
    have hj' : j < (axpy add mul y r.1 r.2).length := by rw [hl]; exact hj
    rw [vecmat, ih _ (fun q hq => by rw [hl]; exact h q (by simp [hq])) hj']
    have hv : r.2[j]? = some (r.2[j]'(by rw [hr]; exact hj)) := by simp [hr, hj]
    simp [column, axpy, hv]

#check @vecmat_length
#check @vecmat_eq_column

end ProvableContracts.Refinement.VecMat
