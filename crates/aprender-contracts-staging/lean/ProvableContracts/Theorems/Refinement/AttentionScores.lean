/-!
# `Attention::forward` scores and output, a row at a time, against the element loops

Models `realizar::layers::Attention::forward` (`crates/aprender-serve/src/layers/errors.rs`) on
flat, row-major slices. The old code started every score at `0.0`; `Iterator::sum` starts at
`-0.0`, and the new code adds `0.0` to it. Two laws are needed and are named hypotheses:

* `zero_assoc : 0.0 + (x + y) = (0.0 + x) + y`. In `f32`, `0.0 + x` is `x` unless `x = -0.0`.
  For `x = -0.0` both sides are `0.0 + y`. Otherwise the right side is `x + y`, which is `-0.0`
  only when `x` and `y` both are (`x + (-x)` is `+0.0`, and a nonzero sum never rounds to zero),
  so `0.0 +` does not change it. Infinities pass through both sides, and `inf + -inf` is NaN on both.
* `zero_negZero : 0.0 + -0.0 = 0.0`, the IEEE 754 rule for round-to-nearest.

Both sides of `zero_assoc` are NaN for the same inputs. Rust does not specify which payload a NaN
result carries, so for scores that are NaN the claim is "both NaN", not "same bits".

`sum_without_zero_differs` shows that the added `0.0` is needed. The attention output starts from
`0.0` on both sides and needs no law. `softmax` is any function that keeps the length.

The length hypotheses are what `Tensor::from_vec` checks. A `Tensor` made by `Deserialize` skips
that check. The new code returns `Err` for a query shorter than its shape, where the old code
panicked, and for a key length of zero, where the old code returned `Err` too.

NOT covered: `dot_rows` on its AVX2+FMA path (`forward` passes `false`), the shape checks, and the
debug-only finite check, which the change leaves as they were.
-/

namespace ProvableContracts.Refinement.AttentionScores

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

/-- `l.chunks_exact(n)`, for `n > 0`. -/
def chunksExact (n : Nat) (l : List α) : List (List α) :=
  (List.range (l.length / n)).map fun i => slice l (i * n) n

/-- `for (x, y) in xs.zip(out.chunks_exact_mut(n)) { y = f(x, y) }`: the chunks past the end of
`xs`, and the remainder of `out`, keep their values. -/
def zipChunksMut (n : Nat) (f : List α → List α → List α) (xs : List (List α)) (out : List α) :
    List α :=
  (List.zipWith f xs (chunksExact n out)).flatten ++
    out.drop (min xs.length (out.length / n) * n)

/-- `dot_ordered`: `a.iter().zip(b).map(|(x, y)| x * y).sum()`, which starts from `-0.0`. -/
def dotOrdered (add mul : α → α → α) (negZero : α) (a b : List α) : α :=
  (List.zipWith mul a b).foldl add negZero

/-- `dot_rows(x, rows, stride, false, out)`: every element of `out` is written over. -/
def dotRows (add mul : α → α → α) (negZero : α) (x rows : List α) (stride : Nat) (out : List α) :
    List α :=
  out.zipIdx.map fun o => dotOrdered add mul negZero x (slice rows (o.2 * stride) x.length)

/-- The old scores: three nested loops, each sum starting from `0.0`. -/
def oldScores (add mul : α → α → α) (zero scale dflt : α) (hd qn kn : Nat) (q k : List α) :
    List α :=
  (List.range qn).foldl (fun out i =>
    pushLoop kn (fun j =>
      mul ((List.range hd).foldl
        (fun dot c => add dot (mul (q.getD (i * hd + c) dflt) (k.getD (j * hd + c) dflt))) zero)
        scale) out) []

/-- The new scores: `dot_rows` for each query row, then `(0.0 + score) * scale`. -/
def newScores (add mul : α → α → α) (zero negZero scale : α) (hd qn kn : Nat) (q k : List α) :
    List α :=
  zipChunksMut kn
    (fun qRow scoreRow =>
      (dotRows add mul negZero qRow k hd scoreRow).map fun s => mul (add zero s) scale)
    (chunksExact hd q) (List.replicate (qn * kn) zero)

/-- The old output: `output[i][c] = sum_j attn[i][j] * v[j][c]`, one sum at a time. -/
def oldOutput (add mul : α → α → α) (zero dflt : α) (hd qn kn : Nat) (attn v : List α) : List α :=
  (List.range qn).foldl (fun out i =>
    pushLoop hd (fun c =>
      (List.range kn).foldl
        (fun sum j => add sum (mul (attn.getD (i * kn + j) dflt) (v.getD (j * hd + c) dflt)))
        zero) out) []

/-- The new output: `vecmat_accumulate` into a zeroed row for each row of weights. -/
def newOutput (add mul : α → α → α) (zero : α) (hd qn kn : Nat) (attn v : List α) : List α :=
  zipChunksMut hd (fun attnRow outRow => vecmat add mul outRow attnRow v)
    (chunksExact kn attn) (List.replicate (qn * hd) zero)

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
/-- `0.0 +` moves through a whole ordered sum onto its start value. -/
theorem zero_add_foldl (add : α → α → α) (zero : α)
    (zero_assoc : ∀ x y, add zero (add x y) = add (add zero x) y) (l : List α) (s : α) :
    add zero (l.foldl add s) = l.foldl add (add zero s) := by
  induction l generalizing s with
  | nil => rfl
  | cons x rest ih => rw [List.foldl_cons, List.foldl_cons, ih, zero_assoc]

-- Status: proved
/-- `0.0 + dot_ordered(a, b)` is the plain loop that starts from `0.0`. -/
theorem zero_add_dotOrdered (add mul : α → α → α) (zero negZero : α)
    (zero_assoc : ∀ x y, add zero (add x y) = add (add zero x) y)
    (zero_negZero : add zero negZero = zero) (a b : List α) :
    add zero (dotOrdered add mul negZero a b) = (List.zipWith mul a b).foldl add zero := by
  rw [dotOrdered, zero_add_foldl add zero zero_assoc, zero_negZero]

-- Status: proved
/-- The two laws do not make the added `0.0` redundant. In the two-value model of the zeros
(`false` is `+0.0`, `true` is `-0.0`, and a sum is `-0.0` only when both terms are) both laws
hold, and the plain `Iterator::sum` of the single product `-0.0` differs from the old loop. -/
theorem sum_without_zero_differs :
    (∀ x y, and false (and x y) = and (and false x) y) ∧ and false true = false ∧
      dotOrdered and (fun x _ => x) true [true] [true] ≠
        (List.zipWith (fun x _ => x) [true] [true]).foldl and false := by decide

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
/-- The new scores are the old ones, given the two laws about `0.0`. The hypotheses on lengths are
what `Tensor::from_vec` guarantees: no dimension is zero and the data fills the shape. -/
theorem scores_new_eq_old (add mul : α → α → α) (zero negZero scale dflt : α)
    (zero_assoc : ∀ x y, add zero (add x y) = add (add zero x) y)
    (zero_negZero : add zero negZero = zero) (hd qn kn : Nat) (q k : List α)
    (hhd : 0 < hd) (hkn : 0 < kn) (hq : qn * hd ≤ q.length) (hk : kn * hd ≤ k.length) :
    newScores add mul zero negZero scale hd qn kn q k =
      oldScores add mul zero scale dflt hd qn kn q k := by
  rw [newScores, oldScores,
    zipChunksMut_zeros zero kn qn hd _ q hkn ((Nat.le_div_iff_mul_le hhd).2 hq), push_rows]
  congr 1
  apply List.map_congr_left
  intro i hi
  have hi' : i < qn := by simpa using hi
  have hqi : i * hd + hd ≤ q.length := by
    have h := Nat.mul_le_mul_right hd (Nat.succ_le_of_lt hi')
    rw [Nat.succ_mul] at h
    omega
  rw [dotRows, zipIdx_eq_map zero]
  simp only [List.map_map, List.length_replicate]
  apply List.map_congr_left
  intro j hj
  have hj' : j < kn := by simpa using hj
  have hkj : j * hd + hd ≤ k.length := by
    have h := Nat.mul_le_mul_right hd (Nat.succ_le_of_lt hj')
    rw [Nat.succ_mul] at h
    omega
  have hlen : (slice q (i * hd) hd).length = hd := by
    simp only [slice, List.length_take, List.length_drop]; omega
  simp only [Function.comp_apply]
  rw [zero_add_dotOrdered add mul zero negZero zero_assoc zero_negZero, hlen,
    slice_eq_map dflt q _ _ hqi, slice_eq_map dflt k _ _ hkj, List.zipWith_map,
    List.zipWith_self, List.foldl_map]

-- Status: proved
/-- The new output is the old one, with no law assumed: both start every sum from `0.0`. -/
theorem new_output_eq_old (add mul : α → α → α) (zero dflt : α) (hd qn kn : Nat)
    (attn v : List α) (hhd : 0 < hd) (hkn : 0 < kn) (ha : qn * kn ≤ attn.length)
    (hv : kn * hd ≤ v.length) :
    newOutput add mul zero hd qn kn attn v = oldOutput add mul zero dflt hd qn kn attn v := by
  rw [newOutput, oldOutput,
    zipChunksMut_zeros zero hd qn kn _ attn hhd ((Nat.le_div_iff_mul_le hkn).2 ha), push_rows]
  congr 1
  apply List.map_congr_left
  intro i hi
  have hi' : i < qn := by simpa using hi
  have hai : i * kn + kn ≤ attn.length := by
    have h := Nat.mul_le_mul_right kn (Nat.succ_le_of_lt hi')
    rw [Nat.succ_mul] at h
    omega
  have hlen : (slice attn (i * kn) kn).length = kn := by
    simp only [slice, List.length_take, List.length_drop]; omega
  rw [vecmat_eq_sums add mul dflt _ _ _ (by rw [hlen]; simpa using hv), hlen]
  simp only [List.length_replicate]
  apply List.map_congr_left
  intro c hc
  have hc' : c < hd := by simpa using hc
  rw [slice_eq_map dflt attn _ _ hai]
  have hz : (List.replicate hd zero).getD c dflt = zero := by simp [hc']
  rw [hz]
  apply foldl_congr_mem
  intro s j hj
  have hj' : j < kn := by simpa using hj
  simp [hj']

-- Status: proved
/-- The whole of `forward` after its shape checks, with any `softmax` that keeps the length. -/
theorem forward_new_eq_old (add mul : α → α → α) (zero negZero scale dflt : α)
    (softmax : List α → List α) (hsoft : ∀ l, (softmax l).length = l.length)
    (zero_assoc : ∀ x y, add zero (add x y) = add (add zero x) y)
    (zero_negZero : add zero negZero = zero) (hd qn kn : Nat) (q k v : List α)
    (hhd : 0 < hd) (hkn : 0 < kn) (hq : qn * hd ≤ q.length) (hk : kn * hd ≤ k.length)
    (hv : kn * hd ≤ v.length) :
    newOutput add mul zero hd qn kn (softmax (newScores add mul zero negZero scale hd qn kn q k)) v =
      oldOutput add mul zero dflt hd qn kn
        (softmax (oldScores add mul zero scale dflt hd qn kn q k)) v := by
  rw [scores_new_eq_old add mul zero negZero scale dflt zero_assoc zero_negZero hd qn kn q k
    hhd hkn hq hk]
  apply new_output_eq_old add mul zero dflt hd qn kn _ v hhd hkn _ hv
  rw [hsoft, oldScores, push_rows]
  simp [List.length_flatten, Function.comp_def, List.map_const', List.sum_replicate_nat]

#check @sum_without_zero_differs
#check @scores_new_eq_old
#check @new_output_eq_old
-- Status: proved
/-- REF-07: the scores and the output of `Attention::forward`, both at once. The two laws of zero are the ones
`scores_new_eq_old` needs; IEEE 754 addition has them. -/
theorem scores_and_output (add mul : α → α → α) (zero negZero scale dflt : α)
    (softmax : List α → List α) (hsoft : ∀ l, (softmax l).length = l.length)
    (zero_assoc : ∀ x y, add zero (add x y) = add (add zero x) y)
    (zero_negZero : add zero negZero = zero) (hd qn kn : Nat) (q k v : List α)
    (hhd : 0 < hd) (hkn : 0 < kn) (hq : qn * hd ≤ q.length) (hk : kn * hd ≤ k.length)
    (hv : kn * hd ≤ v.length) :
    newScores add mul zero negZero scale hd qn kn q k = oldScores add mul zero scale dflt hd qn kn q k ∧
    newOutput add mul zero hd qn kn (softmax (newScores add mul zero negZero scale hd qn kn q k)) v =
      oldOutput add mul zero dflt hd qn kn (softmax (oldScores add mul zero scale dflt hd qn kn q k)) v :=
  ⟨scores_new_eq_old add mul zero negZero scale dflt zero_assoc zero_negZero hd qn kn q k hhd hkn hq hk,
   forward_new_eq_old add mul zero negZero scale dflt softmax hsoft zero_assoc zero_negZero hd qn kn q k v
     hhd hkn hq hk hv⟩

#check @forward_new_eq_old

end ProvableContracts.Refinement.AttentionScores
