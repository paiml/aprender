/-!
# `dot_rows` asks for the CPU features once and gives `simd_dot_f32` of every row

Models `trueno::scalar_kernels::dot_rows`, as called by `simd_dot_rows` in
`aprender-serve/src/apr_transformer/helpers.rs`, against the loop it replaced: one call of the old
`simd_dot_f32` per row, each asking for the CPU features again.

The two dot products are arbitrary functions, so nothing is assumed about `f32`. A slice is an
`Option`: `none` stands for the panic of an index out of range, and both sides panic together.

Not covered: the bodies of the two dot products (they were moved between crates; `tail_guard`
covers the one line that changed), and the `wasm32` + `simd128` build, which keeps the old loop.
-/

namespace ProvableContracts.Refinement.DotRows

variable {α : Type _}

/-- `&s[a..b]`; `none` is the panic. -/
def slice (s : List α) (a b : Nat) : Option (List α) :=
  if a ≤ b ∧ b ≤ s.length then some ((s.drop a).take (b - a)) else none

/-- What the CPU has, and what the feature gate of `crate::isa` lets through. -/
structure Cpu where
  hasAvx2 : Bool
  hasFma : Bool
  gateAvx2 : Bool
  gateFma : Bool

/-- `cpu_feature!("avx2") && cpu_feature!("fma")`, which is `avx2_fma_allowed()`. -/
def Cpu.allowed (c : Cpu) : Bool := (c.hasAvx2 && c.gateAvx2) && (c.hasFma && c.gateFma)

/-- `has_avx2_fma()` of `trueno`: detection alone, without the gate. -/
def Cpu.detected (c : Cpu) : Bool := c.hasAvx2 && c.hasFma

/-- The old `simd_dot_f32`: features, gate and length are asked on every call. -/
def simdDot (c : Cpu) (fused ordered : List α → List α → α) (a b : List α) : α :=
  if (c.hasAvx2 && c.gateAvx2) && (c.hasFma && c.gateFma) && decide (a.length ≥ 8) then
    fused a b
  else ordered a b

/-- The new `simd_dot_f32`: the fused path first asserts that `b` is long enough. -/
def simdDotChecked (c : Cpu) (fused ordered : List α → List α → α) (a b : List α) : Option α :=
  if (c.hasAvx2 && c.gateAvx2) && (c.hasFma && c.gateFma) && decide (a.length ≥ 8) then
    if b.length ≥ a.length then some (fused a b) else none
  else some (ordered a b)

/-- The old loop: `out[r] = simd_dot_f32(x, &rows[r * stride..r * stride + n])`. -/
def perRow (c : Cpu) (fused ordered : List α → List α → α) (x rows : List α)
    (stride outLen : Nat) : Option (List α) :=
  (List.range outLen).mapM fun r =>
    (slice rows (r * stride) (r * stride + x.length)).map (simdDot c fused ordered x)

/-- `dot_rows`: the kernel is chosen once, then one of two loops runs. -/
def dotRows (detected : Bool) (fused ordered : List α → List α → α) (x rows : List α)
    (stride : Nat) (allow : Bool) (outLen : Nat) : Option (List α) :=
  let n := x.length
  if allow && decide (n ≥ 8) && detected then
    (List.range outLen).mapM fun r => do
      let row ← slice rows (r * stride) (r * stride + n)
      pure (fused x row)
  else
    (List.range outLen).mapM fun r => do
      let row ← slice rows (r * stride) (r * stride + n)
      pure (ordered x row)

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
/-- `dot_rows` equals one old `simd_dot_f32` per row, for every CPU, gate, length and stride. -/
theorem dotRows_eq_perRow (c : Cpu) (fused ordered : List α → List α → α) (x rows : List α)
    (stride outLen : Nat) :
    dotRows c.detected fused ordered x rows stride c.allowed outLen
      = perRow c fused ordered x rows stride outLen := by
  rcases c with ⟨ha, hf, ga, gf⟩
  by_cases hn : x.length ≥ 8 <;> cases ha <;> cases hf <;> cases ga <;> cases gf <;>
    simp [dotRows, perRow, simdDot, Cpu.detected, Cpu.allowed, hn, Option.map_eq_bind,
      Function.comp_def]

-- Status: proved
/-- The new assertion never fires when both slices have one length: the result is the old one. -/
theorem simdDotChecked_eq (c : Cpu) (fused ordered : List α → List α → α) (a b : List α)
    (h : a.length ≤ b.length) :
    simdDotChecked c fused ordered a b = some (simdDot c fused ordered a b) := by
  unfold simdDotChecked simdDot
  split <;> rfl

-- Status: proved
/-- The old kernel ran its scalar tail only under `if n % 8 > 0`; without the test the tail loop
is empty in that case, so any loop body gives the same state. -/
theorem tail_guard {β : Type _} (step : β → Nat → β) (s : β) (n : Nat) :
    (if n % 8 > 0 then (List.range' (n / 8 * 8) (n - n / 8 * 8)).foldl step s else s)
      = (List.range' (n / 8 * 8) (n - n / 8 * 8)).foldl step s := by
  split
  · rfl
  · have h : n - n / 8 * 8 = 0 := by omega
    simp [h]

#check @dotRows_eq_perRow
#check @simdDotChecked_eq
#check @tail_guard

end ProvableContracts.Refinement.DotRows
