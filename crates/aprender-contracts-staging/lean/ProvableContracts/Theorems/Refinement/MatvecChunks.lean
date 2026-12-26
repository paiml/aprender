/-!
# `f32_matvec_parallel` in chunks gives one `simd_dot_f32` per output

Models `realizar::apr_transformer::helpers::f32_matvec_parallel`, and `f32_matvec_sequential`,
old and new. The old closure computes each output of a chunk from a slice of the whole `weight`;
the new one hands the tail `weight[o_start * in_dim..]` to `simd_dot_rows`. The last chunk may be
short. The two dot products are arbitrary functions, so nothing is assumed about `f32`. `none`
stands for the panic of an index out of range, and both sides panic together.

The chunks are disjoint `&mut` slices and no closure reads the output, so the order in which rayon
runs them is not part of the model. Not covered: rayon itself, the bodies of the dot products and
the `wasm32` + `simd128` build.
-/

namespace ProvableContracts.Refinement.MatvecChunks

variable {α : Type _}

/-- `&s[a..b]`; `none` is the panic. -/
def slice (s : List α) (a b : Nat) : Option (List α) :=
  if a ≤ b ∧ b ≤ s.length then some ((s.drop a).take (b - a)) else none

/-- `&s[a..]`; `none` is the panic. -/
def sliceFrom (s : List α) (a : Nat) : Option (List α) :=
  if a ≤ s.length then some (s.drop a) else none

/-- What the CPU has, and what the feature gate of `crate::isa` lets through. -/
structure Cpu where
  hasAvx2 : Bool
  hasFma : Bool
  gateAvx2 : Bool
  gateFma : Bool

/-- `simd_dot_f32`: features, gate and length are asked on every call. -/
def simdDot (c : Cpu) (fused ordered : List α → List α → α) (a b : List α) : α :=
  if (c.hasAvx2 && c.gateAvx2) && (c.hasFma && c.gateFma) && decide (a.length ≥ 8) then
    fused a b
  else ordered a b

/-- `simd_dot_rows(x, rows, stride, out)`: the kernel is chosen once, then one loop runs. -/
def simdDotRows (c : Cpu) (fused ordered : List α → List α → α) (x rows : List α)
    (stride outLen : Nat) : Option (List α) :=
  let allow := (c.hasAvx2 && c.gateAvx2) && (c.hasFma && c.gateFma)
  let kernel := if allow && decide (x.length ≥ 8) && (c.hasAvx2 && c.hasFma) then fused else ordered
  (List.range outLen).mapM fun r =>
    (slice rows (r * stride) (r * stride + x.length)).map (kernel x)

/-- Number of chunks of `par_chunks_mut(size)` on a slice of `n` values. -/
def chunkCount (size n : Nat) : Nat := (n + size - 1) / size

/-- Length of chunk `i`: `size`, or what is left for the last one. -/
def chunkLen (size n i : Nat) : Nat := min size (n - i * size)

/-- Fill every chunk and read the output back in order. -/
def parChunks (size n : Nat) (chunk : Nat → Nat → Option (List α)) : Option (List α) :=
  ((List.range (chunkCount size n)).mapM fun i => chunk i (chunkLen size n i)).map List.flatten

/-- The old closure body: `simd_dot_f32(input, &weight[o * in_dim..(o + 1) * in_dim])`. -/
def oldParallel (c : Cpu) (fused ordered : List α → List α → α) (input weight : List α)
    (inDim size n : Nat) : Option (List α) :=
  parChunks size n fun i len => (List.range len).mapM fun lo =>
    let o := i * size + lo
    (slice weight (o * inDim) ((o + 1) * inDim)).map (simdDot c fused ordered input)

/-- The new closure body: `simd_dot_rows(input, &weight[o_start * in_dim..], in_dim, chunk)`. -/
def newParallel (c : Cpu) (fused ordered : List α → List α → α) (input weight : List α)
    (inDim size n : Nat) : Option (List α) :=
  parChunks size n fun i len => do
    let rows ← sliceFrom weight (i * size * inDim)
    simdDotRows c fused ordered input rows inDim len

/-- The rule: one dot product per output, in output order (also the old sequential loop). -/
def perOutput (c : Cpu) (fused ordered : List α → List α → α) (input weight : List α)
    (inDim n : Nat) : Option (List α) :=
  (List.range n).mapM fun o =>
    (slice weight (o * inDim) ((o + 1) * inDim)).map (simdDot c fused ordered input)

-- Status: proved
/-- The kernel chosen once per block is the kernel that `simd_dot_f32` chooses per row. -/
theorem simdDotRows_eq (c : Cpu) (fused ordered : List α → List α → α) (x rows : List α)
    (stride outLen : Nat) :
    simdDotRows c fused ordered x rows stride outLen
      = (List.range outLen).mapM fun r =>
          (slice rows (r * stride) (r * stride + x.length)).map (simdDot c fused ordered x) := by
  unfold simdDotRows
  refine congrArg (fun g => (List.range outLen).mapM fun r =>
    (slice rows (r * stride) (r * stride + x.length)).map g) (funext fun b => ?_)
  rcases c with ⟨ha, hf, ga, gf⟩
  by_cases hn : x.length ≥ 8 <;> cases ha <;> cases hf <;> cases ga <;> cases gf <;>
    simp [simdDot, hn]

-- Status: proved
/-- A slice of a tail is the slice of the whole at the shifted bounds, panics included. -/
theorem slice_sliceFrom (s : List α) (off a b : Nat) (h : off ≤ s.length) :
    slice (s.drop off) a b = slice s (off + a) (off + b) := by
  have e : off + b - (off + a) = b - a := by omega
  have hl : (a ≤ b ∧ b ≤ (s.drop off).length) ↔ (off + a ≤ off + b ∧ off + b ≤ s.length) := by
    rw [List.length_drop]; omega
  simp only [slice, hl, e, List.drop_drop]

-- Status: proved
/-- A chunk that the program visits is not empty. -/
theorem chunkLen_pos {size n i : Nat} (h : i < chunkCount size n) : 0 < chunkLen size n i := by
  unfold chunkCount at h
  unfold chunkLen
  rcases Nat.eq_zero_or_pos size with hs | hs
  · subst hs; simp at h
  · have h1 : (i + 1) * size ≤ n + size - 1 := (Nat.le_div_iff_mul_le hs).mp h
    rw [Nat.add_mul] at h1
    omega

-- Status: proved
/-- Two lists of steps that agree on every element of the list give the same `mapM`. -/
theorem mapM_congr {β γ : Type _} {f g : β → Option γ} {l : List β} (h : ∀ x ∈ l, f x = g x) :
    l.mapM f = l.mapM g := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [List.mapM_cons, h a (by simp), ih fun x hx => h x (by simp [hx])]

-- Status: proved
/-- One chunk: the tail handed to `simd_dot_rows` gives what the old closure computed. -/
theorem chunk_eq (c : Cpu) (fused ordered : List α → List α → α) (input weight : List α)
    (inDim size i len : Nat) (hin : input.length = inDim) (hlen : 0 < len) :
    (do
      let rows ← sliceFrom weight (i * size * inDim)
      simdDotRows c fused ordered input rows inDim len)
      = (List.range len).mapM fun lo =>
          (slice weight ((i * size + lo) * inDim) ((i * size + lo + 1) * inDim)).map
            (simdDot c fused ordered input) := by
  unfold sliceFrom
  split
  case isTrue h =>
    simp only [Option.bind_eq_bind, Option.bind_some, simdDotRows_eq]
    refine mapM_congr fun lo _ => ?_
    rw [slice_sliceFrom _ _ _ _ h, hin]
    have e1 : i * size * inDim + lo * inDim = (i * size + lo) * inDim := by rw [Nat.add_mul]
    have e2 : i * size * inDim + (lo * inDim + inDim) = (i * size + lo + 1) * inDim := by
      rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.add_assoc]
    rw [e1, e2]
  case isFalse h =>
    -- The old closure panics at the first row of the chunk.
    obtain ⟨m, rfl⟩ : ∃ m, len = m + 1 := ⟨len - 1, by omega⟩
    have hs : slice weight ((i * size + 0) * inDim) ((i * size + 0 + 1) * inDim) = none := by
      unfold slice
      rw [if_neg]
      simp only [Nat.add_zero, Nat.add_mul]
      omega
    rw [List.range_succ_eq_map, List.mapM_cons, hs]
    rfl

-- Status: proved
/-- The new parallel product equals the old one, for every CPU, chunk size, weight length (short
weights panic on both sides) and output length. The caller slices `input` to `in_dim` values. -/
theorem newParallel_eq_oldParallel (c : Cpu) (fused ordered : List α → List α → α)
    (input weight : List α) (inDim size n : Nat) (hin : input.length = inDim) :
    newParallel c fused ordered input weight inDim size n
      = oldParallel c fused ordered input weight inDim size n := by
  unfold newParallel oldParallel parChunks
  refine congrArg _ (mapM_congr fun i hi => ?_)
  exact chunk_eq c fused ordered input weight inDim size i _ hin
    (chunkLen_pos (List.mem_range.mp hi))

-- Status: proved
/-- Filling the first `k` chunks computes the outputs `0..min(k * size, n)` in order. -/
theorem chunks_prefix (size n k : Nat) (f : Nat → Option α) :
    ((List.range k).mapM fun i =>
        (List.range (chunkLen size n i)).mapM fun lo => f (i * size + lo)).map List.flatten
      = (List.range (min (k * size) n)).mapM f := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hr : (List.range (min ((k + 1) * size) n)).mapM f
        = (do
            let a ← (List.range (min (k * size) n)).mapM f
            let b ← (List.range (chunkLen size n k)).mapM fun lo => f (k * size + lo)
            pure (a ++ b)) := by
      have hm : min ((k + 1) * size) n = min (k * size) n + chunkLen size n k := by
        unfold chunkLen; rw [Nat.add_mul]; omega
      rw [hm, List.range_add, List.mapM_append, List.mapM_map]
      by_cases hk : k * size ≤ n
      · rw [Nat.min_eq_left hk]
        rfl
      · have h0 : chunkLen size n k = 0 := by unfold chunkLen; omega
        rw [h0]
        rfl
    rw [hr, ← ih, List.range_succ, List.mapM_append]
    simp only [List.mapM_cons, List.mapM_nil]
    cases (List.range k).mapM fun i =>
        (List.range (chunkLen size n i)).mapM fun lo => f (i * size + lo) with
    | none => rfl
    | some a =>
      cases (List.range (chunkLen size n k)).mapM fun lo => f (k * size + lo) with
      | none => rfl
      | some b => simp

-- Status: proved
/-- The chunks, the short last one included, give one `simd_dot_f32` per output. -/
theorem newParallel_eq_perOutput (c : Cpu) (fused ordered : List α → List α → α)
    (input weight : List α) (inDim size n : Nat) (hin : input.length = inDim) (hs : 0 < size) :
    newParallel c fused ordered input weight inDim size n
      = perOutput c fused ordered input weight inDim n := by
  rw [newParallel_eq_oldParallel _ _ _ _ _ _ _ _ hin]
  have hc : min (chunkCount size n * size) n = n := by
    have h1 : n + size - 1 < (chunkCount size n + 1) * size := by
      unfold chunkCount
      have := Nat.lt_div_mul_add (a := n + size - 1) hs
      rw [Nat.add_mul, Nat.one_mul]
      exact this
    rw [Nat.add_mul] at h1
    omega
  have h := chunks_prefix size n (chunkCount size n) fun o =>
    (slice weight (o * inDim) ((o + 1) * inDim)).map (simdDot c fused ordered input)
  rw [hc] at h
  exact h

-- Status: proved
/-- The new `f32_matvec_sequential`, one `simd_dot_rows` on the whole weight, equals the old
output loop. -/
theorem sequential_eq_perOutput (c : Cpu) (fused ordered : List α → List α → α)
    (input weight : List α) (inDim n : Nat) (hin : input.length = inDim) :
    simdDotRows c fused ordered input weight inDim n
      = perOutput c fused ordered input weight inDim n := by
  rw [simdDotRows_eq, perOutput]
  refine mapM_congr fun o _ => ?_
  rw [hin, Nat.add_mul, Nat.one_mul]

#check @newParallel_eq_oldParallel
#check @newParallel_eq_perOutput
-- Status: proved
/-- REF-04: the chunked product, its old form, and the sequential one are all one dot product per output. -/
theorem all_eq_perOutput (c : Cpu) (fused ordered : List α → List α → α) (input weight : List α)
    (inDim size n : Nat) (hin : input.length = inDim) (hs : 0 < size) :
    newParallel c fused ordered input weight inDim size n = oldParallel c fused ordered input weight inDim size n ∧
    newParallel c fused ordered input weight inDim size n = perOutput c fused ordered input weight inDim n ∧
    simdDotRows c fused ordered input weight inDim n = perOutput c fused ordered input weight inDim n :=
  ⟨newParallel_eq_oldParallel c fused ordered input weight inDim size n hin,
   newParallel_eq_perOutput c fused ordered input weight inDim size n hin hs,
   sequential_eq_perOutput c fused ordered input weight inDim n hin⟩

#check @sequential_eq_perOutput

end ProvableContracts.Refinement.MatvecChunks
