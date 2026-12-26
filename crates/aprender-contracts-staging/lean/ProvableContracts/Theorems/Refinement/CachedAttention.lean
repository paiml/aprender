/-!
# The attention over the KV cache gives what the position-by-position loop gave

Models `AprTransformer::compute_attention_with_cache` and `cached_attention_weights`
(`aprender-serve/src/apr_transformer/cache_attention.rs`), old and new, over all query heads.

The old code pushes `dot * scale` for each cached position and then for the current one, masks,
collects `exp(s - max)` into a second vector, and adds one cached value row at a time. The new
code hands the tail of the cache that starts at this head to `simd_dot_rows` and
`simd_add_weighted_rows`, and scales and normalises in place.

Both versions give each query head its own `head_dim` values of the output, by `chunks_mut` or, for
a long cache, by rayon's `par_chunks_mut`. The chunks do not overlap and no head reads another's, so
a head is a function from its own chunk to the new chunk, and one definition stands for both loops.

`α` is any type and every operation on it is an arbitrary function: no algebraic law is assumed,
so the equality holds for `f32` as it is rounded, for infinities and for a sum that is NaN (the
payload bits of a NaN, which Rust does not fix, aside).
`none` stands for the panic of an index out of range; both sides panic together.

Not covered: rayon itself (that each chunk is visited once), the bodies of the SIMD kernels, `exp` and `sqrt` (arbitrary functions here, the same
on both sides), and the `wasm32` + `simd128` build. The branch for an empty cache and the mask loop
have the same text in the old and the new code, so each is one definition used by both sides.
-/

namespace ProvableContracts.Refinement.CachedAttention

variable {α : Type _}

/-- `&s[a..b]`; `none` is the panic. -/
def slice (s : List α) (a b : Nat) : Option (List α) :=
  if a ≤ b ∧ b ≤ s.length then some ((s.drop a).take (b - a)) else none

/-- `&s[a..]`; `none` is the panic. -/
def sliceFrom (s : List α) (a : Nat) : Option (List α) :=
  if a ≤ s.length then some (s.drop a) else none

/-- The value a kernel writes at position `i`, from the old slice, the row and the weight. -/
abbrev Kernel (α : Type _) := List α → List α → α → Nat → α

/-- Run a kernel on `out: &mut [f32]`: every position gets a value, the length stays. -/
def Kernel.run (k : Kernel α) (out row : List α) (w : α) : List α :=
  (List.range out.length).map (k out row w)

/-- The operations, all arbitrary, and what the CPU and the feature gate say. -/
structure Env (α : Type _) where
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  max : α → α → α
  exp : α → α
  /-- `s > 0.0` -/
  isPos : α → Bool
  /-- `1.0 / (n as f32).sqrt()` -/
  scaleOf : Nat → α
  zero : α
  one : α
  negInf : α
  /-- The value from which `Iterator::sum` starts. -/
  sumStart : α
  dotFused : List α → List α → α
  dotOrdered : List α → List α → α
  addFused : Kernel α
  addScalar : Kernel α
  hasAvx2 : Bool
  hasFma : Bool
  gateAvx2 : Bool
  gateFma : Bool

namespace Env

/-- `cpu_feature!("avx2") && cpu_feature!("fma")`. -/
def allowed (e : Env α) : Bool := (e.hasAvx2 && e.gateAvx2) && (e.hasFma && e.gateFma)

/-- `simd_dot_f32`. -/
def dot (e : Env α) (a b : List α) : α :=
  if e.allowed && decide (a.length ≥ 8) then e.dotFused a b else e.dotOrdered a b

/-- `simd_add_weighted`. -/
def addTo (e : Env α) (out row : List α) (w : α) : List α :=
  if e.allowed && decide (out.length ≥ 8) then e.addFused.run out row w
  else e.addScalar.run out row w

/-- `for pos in (position + 1)..seq_len { scores[pos] = NEG_INFINITY }`, the same loop in both. -/
def mask (e : Env α) (position : Nat) (scores : List α) : List α :=
  (List.range' (position + 1) (scores.length - (position + 1))).foldl
    (fun s pos => s.set pos e.negInf) scores

/-! ### Old code -/

/-- The scores pushed one position at a time: the cached ones, then the current one. -/
def oldScores (e : Env α) (q kCache k : List α) (base kvSize headDim cacheLen : Nat) :
    Option (List α) := do
  let cached ← (List.range cacheLen).foldlM (fun scores pos => do
    let kSlice ← slice kCache (pos * kvSize + base) (pos * kvSize + base + headDim)
    pure (scores ++ [e.mul (e.dot q kSlice) (e.scaleOf headDim)])) []
  let kSlice ← slice k base (base + headDim)
  pure (cached ++ [e.mul (e.dot q kSlice) (e.scaleOf headDim)])

/-- Softmax into a second vector, `map` and `collect`. -/
def oldSoftmax (e : Env α) (scores : List α) : List α :=
  let maxScore := scores.foldl e.max e.negInf
  let expScores := scores.map fun s => e.exp (e.sub s maxScore)
  let sum := expScores.foldl e.add e.sumStart
  if e.isPos sum then
    let invSum := e.div e.one sum
    expScores.map fun s => e.mul s invSum
  else expScores

/-- One head of the old loop: from its own chunk `out` of the output to the new chunk. -/
def oldHead (e : Env α) (q k v kCache vCache : List α) (base kvSize headDim cacheLen position : Nat)
    (qStart : Nat) (out : List α) : Option (List α) := do
  let qSlice ← slice q qStart (qStart + headDim)
  let scores ← oldScores e qSlice kCache k base kvSize headDim cacheLen
  let expScores := oldSoftmax e (e.mask position scores)
  let head1 ← (List.range cacheLen).foldlM (fun head pos => do
    let vSlice ← slice vCache (pos * kvSize + base) (pos * kvSize + base + headDim)
    let w ← expScores[pos]?
    pure (e.addTo head vSlice w)) out
  let vSlice ← slice v base (base + headDim)
  let w ← expScores[cacheLen]?
  pure (e.addTo head1 vSlice w)

/-! ### New code -/

/-- `for s in scores.iter_mut() { *s = f(*s) }`, written as a loop over the positions. -/
def updateEach (f : α → α) (s : List α) : List α :=
  (List.range s.length).foldl
    (fun s i => match s[i]? with
      | some x => s.set i (f x)
      | none => s) s

/-- `simd_dot_rows(x, rows, stride, out)`: one choice of kernel, then `*o = ..` per row. -/
def dotRows (e : Env α) (x rows : List α) (stride outLen : Nat) : Option (List α) :=
  let kernel := if e.allowed && decide (x.length ≥ 8) && (e.hasAvx2 && e.hasFma) then e.dotFused
    else e.dotOrdered
  (List.range outLen).mapM fun r => do
    let row ← slice rows (r * stride) (r * stride + x.length)
    pure (kernel x row)

/-- The loop `for (r, &w) in weights.iter().enumerate()` with one fixed kernel. -/
def rowLoop (k : Kernel α) (rows : List α) (stride n : Nat) :
    Nat → List α → List α → Option (List α)
  | _, [], out => some out
  | r, w :: rest, out => do
    let row ← slice rows (r * stride) (r * stride + n)
    rowLoop k rows stride n (r + 1) rest (k.run out row w)

/-- `simd_add_weighted_rows(out, weights, rows, stride)`. -/
def addWeightedRows (e : Env α) (out weights rows : List α) (stride : Nat) : Option (List α) :=
  let n := out.length
  if e.allowed && decide (n ≥ 8) && (e.hasAvx2 && e.hasFma) then
    rowLoop e.addFused rows stride n 0 weights out
  else rowLoop e.addScalar rows stride n 0 weights out

/-- `softmax_in_place`. -/
def softmaxInPlace (e : Env α) (scores : List α) : List α :=
  let max := scores.foldl e.max e.negInf
  let scores := updateEach (fun s => e.exp (e.sub s max)) scores
  let sum := scores.foldl e.add e.sumStart
  if e.isPos sum then updateEach (fun s => e.mul s (e.div e.one sum)) scores else scores

/-- `cached_attention_weights(q, k_cache, k, kv_size, cache_len, position)`. -/
def weights (e : Env α) (q kCache k : List α) (kvSize cacheLen position : Nat) :
    Option (List α) := do
  let scores := List.replicate (cacheLen + 1) e.zero
  let front ← dotRows e q kCache kvSize cacheLen
  let scores := front ++ scores.drop cacheLen
  let scores := scores.set cacheLen (e.dot q k)
  let scores := updateEach (fun s => e.mul s (e.scaleOf q.length)) scores
  pure (softmaxInPlace e (e.mask position scores))

/-- One head of the new loop: from its own chunk `out` of the output to the new chunk. -/
def newHead (e : Env α) (q k v kCache vCache : List α) (base kvSize headDim cacheLen position : Nat)
    (qStart : Nat) (out : List α) : Option (List α) := do
  let qSlice ← slice q qStart (qStart + headDim)
  let kRows ← sliceFrom kCache base
  let kSlice ← slice k base (base + headDim)
  let expScores ← weights e qSlice kRows kSlice kvSize cacheLen position
  let front ← slice expScores 0 cacheLen
  let vRows ← sliceFrom vCache base
  let head1 ← addWeightedRows e out front vRows kvSize
  let vSlice ← slice v base (base + headDim)
  let w ← expScores[cacheLen]?
  pure (e.addTo head1 vSlice w)

/-! ### The whole function -/

/-- `attn_out[..num_heads * head_dim]` cut in chunks of `head_dim.max(1)`, each given to its head.
The output starts at zero and what follows the last head stays zero. `none` is the panic of the
slice, which comes before any head, or of a head. With `head_dim = 0` there is no chunk. -/
def eachHead (e : Env α) (head : Nat → List α → Option (List α)) (numHeads headDim hiddenDim : Nat) :
    Option (List α) :=
  if numHeads * headDim ≤ hiddenDim then do
    let chunks ← (List.range (numHeads * headDim / Nat.max headDim 1)).mapM fun h =>
      head h (List.replicate headDim e.zero)
    pure (chunks.flatten ++ List.replicate (hiddenDim - numHeads * headDim) e.zero)
  else none

/-- `compute_attention_with_cache` around a given head: the branch for an empty cache (`first`,
unchanged) and the loop over the query heads with the GQA mapping to a key/value head. -/
def attention (e : Env α)
    (head : (base kvSize headDim cacheLen position : Nat) → Nat → List α → Option (List α))
    (first : Option (List α)) (cacheLen position numHeads numKvHeads headDim hiddenDim : Nat) :
    Option (List α) :=
  if cacheLen = 0 then first
  else e.eachHead (fun h => head (h * numKvHeads / numHeads * headDim) (numKvHeads * headDim) headDim
    cacheLen position (h * headDim)) numHeads headDim hiddenDim

/-! ### Proof -/

-- Status: proved
/-- The in-place loop over the positions is a `map`. -/
theorem each_updated_eq_map (f : α → α) (s : List α) : updateEach f s = s.map f := by
  have key : ∀ k, k ≤ s.length →
      (List.range k).foldl (fun s i => match s[i]? with
        | some x => s.set i (f x)
        | none => s) s = (s.take k).map f ++ s.drop k := by
    intro k
    induction k with
    | zero => intro _; simp
    | succ k ih =>
      intro hk
      have hk' : k < s.length := by omega
      have hl : ((s.take k).map f).length = k := by simp; omega
      rw [List.range_succ, List.foldl_append, ih (by omega), List.drop_eq_getElem_cons hk']
      simp only [List.foldl_cons, List.foldl_nil]
      rw [List.getElem?_append_right (by omega), hl, Nat.sub_self, List.getElem?_cons_zero]
      simp only
      rw [List.set_append_right _ _ (by omega), hl, Nat.sub_self, List.set_cons_zero,
        List.take_succ_eq_append_getElem hk', List.map_append, List.append_assoc]
      rfl
  have h := key s.length (Nat.le_refl _)
  simpa [updateEach] using h

-- Status: proved
/-- Softmax in place equals softmax into a second vector, whatever the sign of the sum. -/
theorem softmaxInPlace_eq (e : Env α) (scores : List α) :
    softmaxInPlace e scores = oldSoftmax e scores := by
  simp only [softmaxInPlace, oldSoftmax, each_updated_eq_map]

-- Status: proved
/-- A slice has the length that its bounds say. -/
theorem slice_length {s t : List α} {a b : Nat} (h : slice s a b = some t) :
    t.length = b - a := by
  unfold slice at h
  split at h
  · cases h
    simp only [List.length_take, List.length_drop]
    omega
  · cases h

-- Status: proved
/-- A slice of a tail is the slice of the whole at the shifted bounds, panics included. -/
theorem slice_drop (s : List α) (off a b : Nat) (h : off ≤ s.length) :
    slice (s.drop off) a b = slice s (off + a) (off + b) := by
  have e : off + b - (off + a) = b - a := by omega
  have hl : (a ≤ b ∧ b ≤ (s.drop off).length) ↔ (off + a ≤ off + b ∧ off + b ≤ s.length) := by
    rw [List.length_drop]; omega
  simp only [slice, hl, e, List.drop_drop]

-- Status: proved
/-- Pushing one result per step is `mapM`. -/
theorem push_eq_mapM (f : Nat → Option α) (l : List Nat) (acc : List α) :
    l.foldlM (fun s pos => (f pos).map fun y => s ++ [y]) acc = (l.mapM f).map (acc ++ ·) := by
  induction l generalizing acc with
  | nil => simp
  | cons a l ih =>
    simp only [List.foldlM_cons, List.mapM_cons]
    cases f a with
    | none => rfl
    | some y =>
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, ih]
      cases l.mapM f <;> simp

-- Status: proved
/-- A length that `mapM` keeps. -/
theorem mapM_length {β γ : Type _} (f : β → Option γ) {l : List β} {r : List γ}
    (h : l.mapM f = some r) : r.length = l.length := by
  induction l generalizing r with
  | nil => simp at h; simp [← h]
  | cons a l ih =>
    simp only [List.mapM_cons] at h
    cases hf : f a with
    | none => simp [hf] at h
    | some y =>
      cases hm : l.mapM f with
      | none => simp [hf, hm] at h
      | some ys => simp [hf, hm] at h; simp [← h, ih hm]

-- Status: proved
/-- The dot kernel chosen once per block of rows is the one `simd_dot_f32` chooses per row. -/
theorem dotRows_eq (e : Env α) (x rows : List α) (stride outLen : Nat) :
    dotRows e x rows stride outLen = (List.range outLen).mapM fun r =>
      (slice rows (r * stride) (r * stride + x.length)).map (e.dot x) := by
  have hk : (if e.allowed && decide (x.length ≥ 8) && (e.hasAvx2 && e.hasFma) then e.dotFused
      else e.dotOrdered) x = e.dot x := by
    funext b
    unfold dot allowed
    by_cases hn : x.length ≥ 8 <;> cases e.hasAvx2 <;> cases e.hasFma <;> cases e.gateAvx2 <;>
      cases e.gateFma <;> simp [hn]
  unfold dotRows
  simp only [hk]
  refine congrArg (fun f => (List.range outLen).mapM f) (funext fun r => ?_)
  cases slice rows (r * stride) (r * stride + x.length) <;> rfl

-- Status: proved
/-- The new weights of one head, on the offset slices, equal the old scores, masked and
normalised. -/
theorem weights_eq (e : Env α) (q kCache k kSlice : List α)
    (base kvSize headDim cacheLen position : Nat) (hq : q.length = headDim)
    (hb : base ≤ kCache.length) (hk : slice k base (base + headDim) = some kSlice) :
    weights e q (kCache.drop base) kSlice kvSize cacheLen position
      = (oldScores e q kCache k base kvSize headDim cacheLen).map
          fun s => oldSoftmax e (e.mask position s) := by
  have hs : ∀ r, slice (kCache.drop base) (r * kvSize) (r * kvSize + q.length)
      = slice kCache (r * kvSize + base) (r * kvSize + base + headDim) := fun r => by
    rw [slice_drop _ _ _ _ hb, hq, ← Nat.add_assoc, Nat.add_comm base]
  let rowOf := fun r => slice kCache (r * kvSize + base) (r * kvSize + base + headDim)
  have hpush : (List.range cacheLen).foldlM (fun scores pos => do
        let kSlice ← slice kCache (pos * kvSize + base) (pos * kvSize + base + headDim)
        pure (scores ++ [e.mul (e.dot q kSlice) (e.scaleOf headDim)])) ([] : List α)
      = ((List.range cacheLen).mapM fun r => (rowOf r).map (e.dot q)).map
          (List.map fun s => e.mul s (e.scaleOf headDim)) := by
    have h1 : (fun (scores : List α) pos => (do
        let kSlice ← slice kCache (pos * kvSize + base) (pos * kvSize + base + headDim)
        pure (scores ++ [e.mul (e.dot q kSlice) (e.scaleOf headDim)]) : Option (List α)))
        = fun s pos => (((rowOf pos).map (e.dot q)).map fun s => e.mul s (e.scaleOf headDim)).map
            fun y => s ++ [y] := by
      funext s pos
      dsimp only [rowOf]
      cases slice kCache (pos * kvSize + base) (pos * kvSize + base + headDim) <;> rfl
    rw [h1, push_eq_mapM]
    induction List.range cacheLen with
    | nil => rfl
    | cons a l ih =>
      simp only [List.mapM_cons]
      cases (rowOf a).map (e.dot q) with
      | none => rfl
      | some y =>
        revert ih
        cases l.mapM fun r => (rowOf r).map (e.dot q) <;>
          cases l.mapM fun r => ((rowOf r).map (e.dot q)).map fun s => e.mul s (e.scaleOf headDim) <;>
          simp
  unfold weights oldScores
  rw [hpush, hk, dotRows_eq]
  simp only [hs]
  dsimp only [rowOf]
  cases hm : (List.range cacheLen).mapM fun r =>
      (slice kCache (r * kvSize + base) (r * kvSize + base + headDim)).map (e.dot q) with
  | none => rfl
  | some front =>
    have hf : front.length = cacheLen := by simpa using mapM_length _ hm
    have hset : (front ++ (List.replicate (cacheLen + 1) e.zero).drop cacheLen).set cacheLen
        (e.dot q kSlice) = front ++ [e.dot q kSlice] := by
      rw [List.set_append_right _ _ (by omega), hf, Nat.sub_self]
      simp [List.drop_replicate]
    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some, hset, each_updated_eq_map,
      softmaxInPlace_eq, hq]
    simp

-- Status: proved
/-- The row loop with the kernel chosen once equals `simd_add_weighted` per remaining row. -/
theorem rowLoop_eq (e : Env α) (ws rows : List α) (stride n : Nat) (rest : List α) (r : Nat)
    (out : List α) (hn : out.length = n)
    (hw : ∀ i, i < rest.length → ws[r + i]? = rest[i]?) :
    rowLoop (if e.allowed && decide (n ≥ 8) && (e.hasAvx2 && e.hasFma) then e.addFused
        else e.addScalar) rows stride n r rest out
      = (List.range' r rest.length).foldlM (fun o r => do
          let row ← slice rows (r * stride) (r * stride + n)
          let w ← ws[r]?
          pure (e.addTo o row w)) out := by
  have hk : ∀ o row w, o.length = n →
      (if e.allowed && decide (n ≥ 8) && (e.hasAvx2 && e.hasFma) then e.addFused
        else e.addScalar).run o row w = e.addTo o row w := fun o row w ho => by
    unfold addTo allowed
    rw [ho]
    by_cases h8 : n ≥ 8 <;> cases e.hasAvx2 <;> cases e.hasFma <;> cases e.gateAvx2 <;>
      cases e.gateFma <;> simp [h8]
  induction rest generalizing r out with
  | nil => rfl
  | cons w rest ih =>
    have h0 : ws[r]? = some w := by simpa using hw 0 (by simp)
    have hs : ∀ i, i < rest.length → ws[r + 1 + i]? = rest[i]? := fun i hi => by
      have := hw (i + 1) (by simp [hi])
      simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
    simp only [rowLoop, List.length_cons, List.range'_succ, List.foldlM_cons, h0]
    cases slice rows (r * stride) (r * stride + n) with
    | none => rfl
    | some row =>
      have hl : (e.addTo out row w).length = n := by
        rw [← hk out row w hn]; simp [Kernel.run, hn]
      simp only [Option.bind_eq_bind, Option.bind_some, hk out row w hn]
      exact ih (r + 1) _ hl hs

-- Status: proved
/-- `simd_add_weighted_rows` on the tail of the value cache equals the old loop over it. -/
theorem addWeightedRows_eq (e : Env α) (ws vCache out : List α) (base kvSize cacheLen : Nat)
    (hb : base ≤ vCache.length) (hc : cacheLen ≤ ws.length) :
    addWeightedRows e out (ws.take cacheLen) (vCache.drop base) kvSize
      = (List.range cacheLen).foldlM (fun head pos => do
          let vSlice ← slice vCache (pos * kvSize + base) (pos * kvSize + base + out.length)
          let w ← ws[pos]?
          pure (e.addTo head vSlice w)) out := by
  have hl : (ws.take cacheLen).length = cacheLen := by simp [hc]
  have h := rowLoop_eq e ws (vCache.drop base) kvSize out.length (ws.take cacheLen) 0 out rfl
    (fun i hi => by rw [Nat.zero_add, List.getElem?_take_of_lt (by omega)])
  have hs : ∀ r, slice (vCache.drop base) (r * kvSize) (r * kvSize + out.length)
      = slice vCache (r * kvSize + base) (r * kvSize + base + out.length) := fun r => by
    rw [slice_drop _ _ _ _ hb, ← Nat.add_assoc, Nat.add_comm base]
  simp only [hl, hs] at h
  rw [List.range_eq_range', ← h]
  unfold addWeightedRows
  dsimp only
  split <;> rfl

-- Status: proved
/-- The mask keeps the number of scores. -/
theorem mask_length (e : Env α) (position : Nat) (s : List α) :
    (e.mask position s).length = s.length := by
  unfold mask
  generalize List.range' (position + 1) (s.length - (position + 1)) = l
  induction l generalizing s with
  | nil => rfl
  | cons a l ih => rw [List.foldl_cons, ih, List.length_set]

-- Status: proved
/-- Softmax keeps the number of scores. -/
theorem oldSoftmax_length (e : Env α) (s : List α) : (oldSoftmax e s).length = s.length := by
  unfold oldSoftmax
  dsimp only
  split <;> simp

-- Status: proved
/-- There is one score per cached position and one for the current position. -/
theorem oldScores_length (e : Env α) {q kCache k scores : List α} {base kvSize headDim n : Nat}
    (h : oldScores e q kCache k base kvSize headDim n = some scores) :
    scores.length = n + 1 := by
  have key : ∀ (l : List Nat) (acc r : List α), l.foldlM (fun scores pos => do
      let kSlice ← slice kCache (pos * kvSize + base) (pos * kvSize + base + headDim)
      pure (scores ++ [e.mul (e.dot q kSlice) (e.scaleOf headDim)])) acc = some r →
      r.length = acc.length + l.length := by
    intro l
    induction l with
    | nil => intro acc r h; cases h; rfl
    | cons a l ih =>
      intro acc r h
      rw [List.foldlM_cons] at h
      cases hs : slice kCache (a * kvSize + base) (a * kvSize + base + headDim) with
      | none => rw [hs] at h; cases h
      | some row =>
        rw [hs] at h
        have := ih _ _ h
        simp only [List.length_append, List.length_cons, List.length_nil] at this ⊢
        omega
  unfold oldScores at h
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨cached, hc, kSlice, _, hr⟩ := h
  have := key _ _ _ hc
  cases hr
  simpa using this

-- Status: proved
/-- One head: the new body equals the old body, panics included, when the cache is not empty. -/
theorem newHead_eq_oldHead (e : Env α) (q k v kCache vCache : List α)
    (base kvSize headDim cacheLen position qStart : Nat) (out : List α)
    (hc : cacheLen ≠ 0) (ho : out.length = headDim) :
    newHead e q k v kCache vCache base kvSize headDim cacheLen position qStart out
      = oldHead e q k v kCache vCache base kvSize headDim cacheLen position qStart out := by
  obtain ⟨m, rfl⟩ : ∃ m, cacheLen = m + 1 := ⟨cacheLen - 1, by omega⟩
  -- A head that starts after the end of a cache panics at the first cached position.
  have hout : ∀ s : List α, ¬ base ≤ s.length →
      slice s (0 * kvSize + base) (0 * kvSize + base + headDim) = none := fun s hs => by
    unfold slice
    rw [if_neg]
    omega
  unfold newHead oldHead
  cases hq : slice q qStart (qStart + headDim) with
  | none => rfl
  | some qSlice =>
    have hql : qSlice.length = headDim := by have := slice_length hq; omega
    simp only [Option.bind_eq_bind, Option.bind_some]
    unfold sliceFrom
    by_cases hkb : base ≤ kCache.length
    · rw [if_pos hkb]
      cases hk : slice k base (base + headDim) with
      | none =>
        unfold oldScores
        rw [hk]
        simp
      | some kSlice =>
        simp only [Option.bind_some]
        rw [weights_eq e qSlice kCache k kSlice base kvSize headDim (m + 1) position hql hkb hk]
        cases hs : oldScores e qSlice kCache k base kvSize headDim (m + 1) with
        | none => rfl
        | some scores =>
          have hlen := oldScores_length e hs
          simp only [Option.map_some, Option.bind_some]
          generalize hw : oldSoftmax e (e.mask position scores) = ws
          have hwl : ws.length = m + 2 := by
            rw [← hw, oldSoftmax_length, mask_length, hlen]
          have hfront : slice ws 0 (m + 1) = some (ws.take (m + 1)) := by
            unfold slice
            rw [if_pos (by omega)]
            rfl
          simp only [Option.bind_some, hfront]
          by_cases hvb : base ≤ vCache.length
          · rw [if_pos hvb]
            simp only [Option.bind_some]
            rw [addWeightedRows_eq e ws vCache out base kvSize (m + 1) hvb (by omega), ho]
            rfl
          · rw [if_neg hvb, List.range_succ_eq_map, List.foldlM_cons, hout vCache hvb]
            rfl
    · have hs : oldScores e qSlice kCache k base kvSize headDim (m + 1) = none := by
        unfold oldScores
        rw [List.range_succ_eq_map, List.foldlM_cons, hout kCache hkb]
        rfl
      rw [if_neg hkb, hs]
      rfl

-- Status: proved
/-- The new attention over the cache equals the old one, for all inputs. -/
theorem new_attention_eq_old (e : Env α) (q k v kCache vCache : List α) (first : Option (List α))
    (cacheLen position numHeads numKvHeads headDim hiddenDim : Nat) :
    attention e (newHead e q k v kCache vCache) first cacheLen position numHeads numKvHeads headDim
        hiddenDim
      = attention e (oldHead e q k v kCache vCache) first cacheLen position numHeads numKvHeads
          headDim hiddenDim := by
  unfold attention
  split
  · rfl
  case isFalse hc =>
    have hh : ∀ h, newHead e q k v kCache vCache (h * numKvHeads / numHeads * headDim)
          (numKvHeads * headDim) headDim cacheLen position (h * headDim)
          (List.replicate headDim e.zero)
        = oldHead e q k v kCache vCache (h * numKvHeads / numHeads * headDim)
          (numKvHeads * headDim) headDim cacheLen position (h * headDim)
          (List.replicate headDim e.zero) := fun h =>
      newHead_eq_oldHead e q k v kCache vCache _ _ _ _ _ _ _ hc (by simp)
    unfold eachHead
    simp only [hh]

#check @softmaxInPlace_eq
#check @weights_eq
#check @addWeightedRows_eq
#check @newHead_eq_oldHead
#check @new_attention_eq_old

end Env

end ProvableContracts.Refinement.CachedAttention
