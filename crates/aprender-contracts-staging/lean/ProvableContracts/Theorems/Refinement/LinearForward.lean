/-!
# `Linear::forward` adds one weight row at a time and gives the sum per output

Models `realizar::layers::Linear::forward` (`crates/aprender-serve/src/layers/linear.rs`) on the
flat, row-major slices it reads. `α` is any type with any `add` and `mul`: no algebraic law is
assumed, so the equality covers `f32` as it is rounded, infinities and NaN included (Rust does not
fix the payload of a NaN, in either version).

Reads outside a slice give an arbitrary `dflt`; the hypotheses keep every read inside, where the
Rust code would panic otherwise. NOT covered: the shape checks and the debug-only finite check,
which the change leaves as they were, and a kernel that fuses a multiply with an add.
-/

namespace ProvableContracts.Refinement.LinearForward

variable {α : Type _}

/-- `&l[a..a + n]`. -/
def slice (l : List α) (a n : Nat) : List α := (l.drop a).take n

/-- `y[j] += a * x[j]` for every `j` (`axpy_loop`; `zip` stops at the shorter slice). -/
def axpy (add mul : α → α → α) (y : List α) (a : α) (x : List α) : List α :=
  List.zipWith (fun o v => add o (mul a v)) y x

/-- `vecmat_accumulate(y, x, w)`: one `axpy` per input value, with row `i` of the flat `w`. -/
def vecmat (add mul : α → α → α) (y x w : List α) : List α :=
  x.zipIdx.foldl (fun out p => axpy add mul out p.1 (slice w (p.2 * y.length) y.length)) y

/-- `for j in 0..n { output.push(f(j)) }`. -/
def pushLoop {β : Type _} (n : Nat) (f : Nat → β) (output : List β) : List β :=
  (List.range n).foldl (fun out j => out ++ [f j]) output

/-- The old loop. For each input row, for each output `j`: start at `bias[j]`, add
`input[i] * weight[i * out + j]` in ascending `i`, push the sum. -/
def oldForward (add mul : α → α → α) (dflt : α) (inF outF : Nat) (data weight bias : List α) :
    List α :=
  (List.range (data.length / inF)).foldl (fun output r =>
    pushLoop outF (fun j =>
      (slice data (r * inF) inF).zipIdx.foldl
        (fun sum p => add sum (mul p.1 (weight.getD (p.2 * outF + j) dflt)))
        (bias.getD j dflt)) output) []

/-- The new loop. For each input row: append the whole bias, then let `vecmat_accumulate` update
the part of `output` from `out_start` on. -/
def newForward (add mul : α → α → α) (inF : Nat) (data weight bias : List α) : List α :=
  (List.range (data.length / inF)).foldl (fun output r =>
    let extended := output ++ bias
    extended.take output.length ++
      vecmat add mul (extended.drop output.length) (slice data (r * inF) inF) weight) []

-- Status: proved
/-- A slice inside the bounds holds the values that indexing reads. -/
theorem slice_eq_map (dflt : α) (l : List α) (a n : Nat) (h : a + n ≤ l.length) :
    slice l a n = (List.range n).map fun k => l.getD (a + k) dflt := by
  apply List.ext_getElem
  · simp only [slice, List.length_take, List.length_drop, List.length_map, List.length_range]
    omega
  · intro i h₁ h₂
    have hi : i < n := by simpa using h₂
    have hb : a + i < l.length := by omega
    simp [slice, hb]

-- Status: proved
/-- `iter().enumerate()` visits the indices in order and reads the value at each. -/
theorem zipIdx_eq_map (dflt : α) (l : List α) :
    l.zipIdx = (List.range l.length).map fun i => (l.getD i dflt, i) := by
  apply List.ext_getElem
  · simp
  · intro i h₁ h₂
    have hi : i < l.length := by simpa using h₁
    simp [hi]

-- Status: proved
/-- Adding `n` weight rows, one `axpy` after the other, leaves in output `j` the sum that a
loop over `i` alone gives: same start, same terms, same order. -/
theorem axpy_rows (add mul : α → α → α) (dflt : α) (x : Nat → α) (y w : List α) (n : Nat)
    (hw : n * y.length ≤ w.length) :
    (List.range n).foldl
        (fun out i => axpy add mul out (x i) (slice w (i * y.length) y.length)) y =
      (List.range y.length).map fun j =>
        (List.range n).foldl
          (fun s i => add s (mul (x i) (w.getD (i * y.length + j) dflt))) (y.getD j dflt) := by
  induction n with
  | zero =>
    have h := slice_eq_map dflt y 0 y.length (by omega)
    simpa [slice] using h
  | succ n ih =>
    have hn : n * y.length + y.length ≤ w.length := by
      rw [Nat.succ_mul] at hw; exact hw
    rw [List.range_succ, List.foldl_append, ih (by omega)]
    simp only [List.foldl_cons, List.foldl_nil, List.foldl_append]
    rw [slice_eq_map dflt w _ _ hn, axpy, List.zipWith_map, List.zipWith_self]

-- Status: proved
/-- `vecmat_accumulate` gives in output `j` the sum down column `j` of the flat `w`. -/
theorem vecmat_eq_sums (add mul : α → α → α) (dflt : α) (y x w : List α)
    (hw : x.length * y.length ≤ w.length) :
    vecmat add mul y x w = (List.range y.length).map fun j =>
      (List.range x.length).foldl
        (fun s i => add s (mul (x.getD i dflt) (w.getD (i * y.length + j) dflt)))
        (y.getD j dflt) := by
  rw [vecmat, zipIdx_eq_map dflt x, List.foldl_map]
  exact axpy_rows add mul dflt (fun i => x.getD i dflt) y w x.length hw

-- Status: proved
/-- A loop that pushes `f 0, f 1, …` appends those values in order. -/
theorem pushLoop_eq {β : Type _} (n : Nat) (f : Nat → β) (output : List β) :
    pushLoop n f output = output ++ (List.range n).map f := by
  induction n with
  | zero => simp [pushLoop]
  | succ n ih =>
    have h : pushLoop (n + 1) f output = pushLoop n f output ++ [f n] := by
      simp [pushLoop, List.range_succ]
    rw [h, ih]
    simp [List.range_succ]

-- Status: proved
/-- Two loops over the same list agree when their bodies agree on its elements. -/
theorem foldl_congr_mem {β γ : Type _} (f g : β → γ → β) (l : List γ) (s : β)
    (h : ∀ s, ∀ x ∈ l, f s x = g s x) : l.foldl f s = l.foldl g s := by
  induction l generalizing s with
  | nil => rfl
  | cons x rest ih =>
    rw [List.foldl_cons, List.foldl_cons, h s x (by simp)]
    exact ih _ fun s y hy => h s y (by simp [hy])

-- Status: proved
/-- The new loop computes what the old one did, for every number of input rows. The two
hypotheses are what `Linear::new` allocates: `bias` holds `outF` values and `weight` `inF * outF`. -/
theorem new_eq_old (add mul : α → α → α) (dflt : α) (inF outF : Nat)
    (data weight bias : List α) (hb : bias.length = outF) (hw : inF * outF ≤ weight.length) :
    newForward add mul inF data weight bias =
      oldForward add mul dflt inF outF data weight bias := by
  unfold newForward oldForward
  apply foldl_congr_mem
  intro output r hr
  have hr' : r < data.length / inF := by simpa using hr
  have hrow : r * inF + inF ≤ data.length := by
    have h₁ := Nat.mul_le_mul_right inF (Nat.succ_le_of_lt hr')
    have h₂ := Nat.div_mul_le_self data.length inF
    rw [Nat.succ_mul] at h₁
    omega
  have hlen : (slice data (r * inF) inF).length = inF := by
    simp only [slice, List.length_take, List.length_drop]; omega
  subst hb
  simp only [List.take_left, List.drop_left]
  rw [vecmat_eq_sums add mul dflt _ _ _ (by rw [hlen]; exact hw), pushLoop_eq,
    zipIdx_eq_map dflt]
  simp only [List.foldl_map]

#check @new_eq_old

end ProvableContracts.Refinement.LinearForward
