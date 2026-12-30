/-!
# `FusedLayerNormLinear` normalizes each feature once and gives the result of once per output

Models `realizar::layers::FusedLayerNormLinear`: `forward_row`, and `forward` and
`forward_parallel`, which call it for each row
(`crates/aprender-serve/src/layers/fused_layer_norm_linear.rs`). Every scalar operation is an
arbitrary function, so no algebraic law is assumed and the equality covers `f32` as it is rounded,
infinities and NaN included (Rust does not fix the payload of a NaN, in either version).

`mean` and `invStd` are the same expressions in the old and the new code, and are defined once
here. What changed is the loop that uses them.

Reads outside a slice give an arbitrary `dflt`; the hypotheses keep every read inside, where the
Rust code would panic otherwise. NOT covered: the shape checks, which did not change, and the
rayon scheduler. `forward_parallel` runs the row function on disjoint chunks and `collect` keeps
their order, so both of its versions are modelled as the loop over the rows in order.
-/

namespace ProvableContracts.Refinement.FusedLayerNormRow

/-- The scalar operations the layer uses. No law is assumed about them. -/
structure Ops (α : Type _) where
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  sqrt : α → α
  one : α
  zero : α
  /-- `-0.0`, where `Iterator::sum` starts. -/
  negZero : α
  /-- `feature_dim as f32`. -/
  dim : α
  eps : α

variable {α : Type _}

/-- `&l[a..a + n]`. -/
def slice (l : List α) (a n : Nat) : List α := (l.drop a).take n

/-- `y[j] += a * x[j]` for every `j` (`axpy_loop`; `zip` stops at the shorter slice). -/
def axpy (add mul : α → α → α) (y : List α) (a : α) (x : List α) : List α :=
  List.zipWith (fun o v => add o (mul a v)) y x

/-- `for j in 0..n { output.push(f(j)) }`. -/
def pushLoop {β : Type _} (n : Nat) (f : Nat → β) (output : List β) : List β :=
  (List.range n).foldl (fun out j => out ++ [f j]) output

/-- `l.chunks_exact(n)`, for `n > 0`. -/
def chunksExact (n : Nat) (l : List α) : List (List α) :=
  (List.range (l.length / n)).map fun i => slice l (i * n) n

/-- `for (x, y) in xs.zip(out.chunks_exact_mut(n)) { y = f(x, y) }`: the chunks past the end of
`xs`, and the remainder of `out`, keep their values. -/
def zipChunksMut (n : Nat) (f : List α → List α → List α) (xs : List (List α)) (out : List α) :
    List α :=
  (List.zipWith f xs (chunksExact n out)).flatten ++
    out.drop (min xs.length (out.length / n) * n)

/-- `row.iter().sum::<f32>() / feature_dim`. -/
def mean (o : Ops α) (row : List α) : α := o.div (row.foldl o.add o.negZero) o.dim

/-- `1.0 / (variance + eps).sqrt()`. -/
def invStd (o : Ops α) (row : List α) : α :=
  let variance := o.div
    ((row.map fun x => o.mul (o.sub x (mean o row)) (o.sub x (mean o row))).foldl o.add o.negZero)
    o.dim
  o.div o.one (o.sqrt (o.add variance o.eps))

/-- The old row: for each output `j`, normalize every feature again and add its term. -/
def oldRow (o : Ops α) (dflt : α) (outF : Nat) (normW normB weight bias row : List α)
    (output : List α) : List α :=
  let m := mean o row
  let inv := invStd o row
  pushLoop outF (fun j =>
    row.zipIdx.foldl (fun sum p =>
      let normalized := o.mul (o.sub p.1 m) inv
      let transformed := o.add (o.mul normalized (normW.getD p.2 dflt)) (normB.getD p.2 dflt)
      o.add sum (o.mul transformed (weight.getD (p.2 * outF + j) dflt)))
      (bias.getD j dflt)) output

/-- The new `forward_row`: copy the bias over `out` (`copy_from_slice` panics unless `out` is as
long as `bias`, so nothing of `out` is left), then add one weight row per feature. -/
def newRow (o : Ops α) (dflt : α) (outF : Nat) (normW normB weight bias row : List α)
    (_out : List α) : List α :=
  let m := mean o row
  let inv := invStd o row
  (row.zip (chunksExact outF weight)).zipIdx.foldl (fun out p =>
    let normalized := o.mul (o.sub p.1.1 m) inv
    let transformed := o.add (o.mul normalized (normW.getD p.2 dflt)) (normB.getD p.2 dflt)
    axpy o.add o.mul out transformed p.1.2) bias

/-- The old layer: every row pushed onto the output, in order. The old parallel version collected
the same rows in the same order. -/
def oldForward (o : Ops α) (dflt : α) (inF outF : Nat) (normW normB weight bias data : List α) :
    List α :=
  (List.range (data.length / inF)).foldl (fun output r =>
    oldRow o dflt outF normW normB weight bias (slice data (r * inF) inF) output) []

/-- The new layer: `forward_row` over the zipped chunks of the input and of a zeroed output. -/
def newForward (o : Ops α) (dflt : α) (inF outF : Nat) (normW normB weight bias data : List α) :
    List α :=
  zipChunksMut outF (newRow o dflt outF normW normB weight bias) (chunksExact inF data)
    (List.replicate (data.length / inF * outF) o.zero)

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
/-- Zipping whole input rows with the chunks of a zeroed output visits rows `0 .. rows` in order
and leaves nothing of the zeros, when there are at least `rows` input rows. -/
theorem zipChunksMut_zeros (zero : α) (n rows m : Nat) (f : List α → List α → List α)
    (input : List α) (hn : 0 < n) (hrows : rows ≤ input.length / m) :
    zipChunksMut n f (chunksExact m input) (List.replicate (rows * n) zero) =
      ((List.range rows).map fun i =>
        f (slice input (i * m) m) (List.replicate n zero)).flatten := by
  have hdiv : rows * n / n = rows := Nat.mul_div_cancel rows hn
  have hmin : min (input.length / m) rows = rows := Nat.min_eq_right hrows
  have hzip : List.zipWith f (chunksExact m input) (chunksExact n (List.replicate (rows * n) zero)) =
      (List.range rows).map fun i => f (slice input (i * m) m) (List.replicate n zero) := by
    apply List.ext_getElem
    · simp [chunksExact, hdiv, hmin]
    · intro i h₁ h₂
      have hi : i < rows := by simpa using h₂
      have hle : i * n + n ≤ rows * n := by
        have h := Nat.mul_le_mul_right n (Nat.succ_le_of_lt hi)
        rwa [Nat.succ_mul] at h
      have hs : slice (List.replicate (rows * n) zero) (i * n) n = List.replicate n zero := by
        rw [slice, List.drop_replicate, List.take_replicate]
        congr 1
        omega
      simp [chunksExact, hs]
  rw [zipChunksMut, hzip]
  simp [chunksExact, hdiv, hmin]

-- Status: proved
/-- A loop over rows that pushes `f i 0, f i 1, …` is the concatenation of the rows. -/
theorem push_rows {β : Type _} (rows n : Nat) (f : Nat → Nat → β) :
    (List.range rows).foldl (fun out i => pushLoop n (f i) out) [] =
      ((List.range rows).map fun i => (List.range n).map (f i)).flatten := by
  induction rows with
  | zero => rfl
  | succ rows ih =>
    rw [List.range_succ, List.foldl_append, ih]
    simp [pushLoop_eq]

-- Status: proved
/-- One row: the new code gives the values the old code pushed. `hb` and `hw` are what
`FusedLayerNormLinear::new` allocates. -/
theorem row_new_eq_old (o : Ops α) (dflt : α) (outF : Nat)
    (normW normB weight bias row out output : List α) (hout : 0 < outF)
    (hb : bias.length = outF) (hw : weight.length = row.length * outF) :
    output ++ newRow o dflt outF normW normB weight bias row out =
      oldRow o dflt outF normW normB weight bias row output := by
  subst hb
  have hdiv : weight.length / bias.length = row.length := by
    rw [hw]; exact Nat.mul_div_cancel _ hout
  have hz : (row.zip (chunksExact bias.length weight)).zipIdx =
      (List.range row.length).map fun i =>
        ((row.getD i dflt, slice weight (i * bias.length) bias.length), i) := by
    apply List.ext_getElem
    · simp [chunksExact, hdiv]
    · intro i h₁ h₂
      have hi : i < row.length := by simpa using h₂
      simp [chunksExact, hi]
  unfold newRow oldRow
  simp only [hz, List.foldl_map, zipIdx_eq_map dflt row]
  rw [pushLoop_eq, axpy_rows o.add o.mul dflt
    (fun i => o.add (o.mul (o.mul (o.sub (row.getD i dflt) (mean o row)) (invStd o row))
      (normW.getD i dflt)) (normB.getD i dflt)) bias weight row.length (by omega)]

-- Status: proved
/-- The whole layer, serial or parallel: the new output is the old one. -/
theorem forward_new_eq_old (o : Ops α) (dflt : α) (inF outF : Nat)
    (normW normB weight bias data : List α) (hout : 0 < outF)
    (hb : bias.length = outF) (hw : weight.length = inF * outF) :
    newForward o dflt inF outF normW normB weight bias data =
      oldForward o dflt inF outF normW normB weight bias data := by
  rw [newForward, oldForward, zipChunksMut_zeros o.zero outF _ inF _ data hout (Nat.le_refl _)]
  have key : ∀ n, n ≤ data.length / inF →
      ((List.range n).map fun i =>
        newRow o dflt outF normW normB weight bias (slice data (i * inF) inF)
          (List.replicate outF o.zero)).flatten =
      (List.range n).foldl (fun output r =>
        oldRow o dflt outF normW normB weight bias (slice data (r * inF) inF) output) [] := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ n ih =>
      intro hn
      have hrow : n * inF + inF ≤ data.length := by
        have h₁ := Nat.mul_le_mul_right inF hn
        have h₂ := Nat.div_mul_le_self data.length inF
        rw [Nat.succ_mul] at h₁
        omega
      have hlen : (slice data (n * inF) inF).length = inF := by
        simp only [slice, List.length_take, List.length_drop]; omega
      rw [List.range_succ, List.foldl_append, ← ih (by omega)]
      simp only [List.map_append, List.flatten_append, List.map_cons, List.map_nil,
        List.flatten_cons, List.flatten_nil, List.append_nil, List.foldl_cons, List.foldl_nil]
      exact row_new_eq_old o dflt outF normW normB weight bias _ _ _ hout hb (by rw [hlen]; exact hw)
  exact key _ (Nat.le_refl _)

#check @row_new_eq_old
-- Status: proved
/-- REF-09: one row, and the whole layer. -/
theorem row_and_forward (o : Ops α) (dflt : α) (inF outF : Nat)
    (normW normB weight bias data : List α) (hout : 0 < outF) (hb : bias.length = outF)
    (hw : weight.length = inF * outF) :
    (∀ row out output : List α, row.length = inF →
      output ++ newRow o dflt outF normW normB weight bias row out =
        oldRow o dflt outF normW normB weight bias row output) ∧
    newForward o dflt inF outF normW normB weight bias data =
      oldForward o dflt inF outF normW normB weight bias data :=
  ⟨fun row out output h => row_new_eq_old o dflt outF normW normB weight bias row out output hout hb (h ▸ hw),
   forward_new_eq_old o dflt inF outF normW normB weight bias data hout hb hw⟩

#check @forward_new_eq_old

end ProvableContracts.Refinement.FusedLayerNormRow
