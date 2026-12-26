/-!
# `add_weighted_rows` is one `simd_add_weighted` per row, in row order

Models `trueno::scalar_kernels::add_weighted_rows`, as called by `simd_add_weighted_rows` in
`aprender-serve/src/apr_transformer/helpers.rs`, against the loop it replaced: an index loop that
calls the old `simd_add_weighted` for each row and asks for the CPU features each time.

A kernel may write any value at each position, computed from the whole old slice, the row and the
weight; it cannot change the length of the slice, as in Rust. Nothing is assumed about `f32`.
`none` stands for the panic of an index out of range.

Not covered: the bodies of the two kernels, which were moved between crates. The one line of them
that changed, the dropped `if remainder > 0`, is `DotRows.tail_guard`. Nor is the length assertion
that `simd_add_weighted` gained: `out` and every row slice here have the same length `n`.
-/

namespace ProvableContracts.Refinement.AddWeightedRows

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

/-- `avx2_fma_allowed()`. -/
def Cpu.allowed (c : Cpu) : Bool := (c.hasAvx2 && c.gateAvx2) && (c.hasFma && c.gateFma)

/-- `has_avx2_fma()` of `trueno`: detection alone, without the gate. -/
def Cpu.detected (c : Cpu) : Bool := c.hasAvx2 && c.hasFma

/-- The value a kernel writes at position `i`, from the old slice, the row and the weight. -/
abbrev Kernel (α : Type _) := List α → List α → α → Nat → α

/-- Run a kernel on `out: &mut [f32]`: every position gets a value, the length stays. -/
def Kernel.run (k : Kernel α) (out row : List α) (w : α) : List α :=
  (List.range out.length).map (k out row w)

/-- The old `simd_add_weighted`: features, gate and `out.len()` are asked on every call. -/
def simdAdd (c : Cpu) (fused scalar : Kernel α) (out row : List α) (w : α) : List α :=
  if (c.hasAvx2 && c.gateAvx2) && (c.hasFma && c.gateFma) && decide (out.length ≥ 8) then
    fused.run out row w
  else scalar.run out row w

/-- The old loop: `for r in 0..count { simd_add_weighted(out, &rows[..], weights[r]) }`,
where each row slice has the fixed length `n`. -/
def perRow (c : Cpu) (fused scalar : Kernel α) (weights rows : List α) (stride n count : Nat)
    (out : List α) : Option (List α) :=
  (List.range count).foldlM (fun o r => do
    let row ← slice rows (r * stride) (r * stride + n)
    let w ← weights[r]?
    pure (simdAdd c fused scalar o row w)) out

/-- The loop `for (r, &w) in weights.iter().enumerate()` with one fixed kernel. -/
def rowLoop (k : Kernel α) (rows : List α) (stride n : Nat) :
    Nat → List α → List α → Option (List α)
  | _, [], out => some out
  | r, w :: rest, out => do
    let row ← slice rows (r * stride) (r * stride + n)
    rowLoop k rows stride n (r + 1) rest (k.run out row w)

/-- `add_weighted_rows`: `n` and the kernel are fixed before the loop. -/
def addWeightedRows (detected : Bool) (fused scalar : Kernel α) (out weights rows : List α)
    (stride : Nat) (allow : Bool) : Option (List α) :=
  let n := out.length
  if allow && decide (n ≥ 8) && detected then rowLoop fused rows stride n 0 weights out
  else rowLoop scalar rows stride n 0 weights out

/-- The kernel that `add_weighted_rows` chooses for slices of length `n`. -/
def chosen (c : Cpu) (fused scalar : Kernel α) (n : Nat) : Kernel α :=
  if c.allowed && decide (n ≥ 8) && c.detected then fused else scalar

-- Status: proved
/-- A kernel keeps the length, so the kernel chosen once is the one every call would choose. -/
theorem simdAdd_eq_chosen (c : Cpu) (fused scalar : Kernel α) (out row : List α) (w : α) :
    simdAdd c fused scalar out row w = (chosen c fused scalar out.length).run out row w := by
  rcases c with ⟨ha, hf, ga, gf⟩
  by_cases hn : out.length ≥ 8 <;> cases ha <;> cases hf <;> cases ga <;> cases gf <;>
    simp [simdAdd, chosen, Cpu.detected, Cpu.allowed, hn]

-- Status: proved
/-- The index loop from row `r` on equals the loop over the remaining weights. -/
theorem rowLoop_eq (c : Cpu) (fused scalar : Kernel α) (weights rows : List α) (stride n : Nat)
    (rest : List α) (r : Nat) (out : List α) (hn : out.length = n)
    (hw : ∀ i, i < rest.length → weights[r + i]? = rest[i]?) :
    rowLoop (chosen c fused scalar n) rows stride n r rest out
      = (List.range' r rest.length).foldlM (fun o r => do
          let row ← slice rows (r * stride) (r * stride + n)
          let w ← weights[r]?
          pure (simdAdd c fused scalar o row w)) out := by
  induction rest generalizing r out with
  | nil => rfl
  | cons w rest ih =>
    have h0 : weights[r]? = some w := by simpa using hw 0 (by simp)
    have hs : ∀ i, i < rest.length → weights[r + 1 + i]? = rest[i]? := fun i hi => by
      have := hw (i + 1) (by simp [hi])
      simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
    simp only [rowLoop, List.length_cons, List.range'_succ, List.foldlM_cons, h0]
    cases slice rows (r * stride) (r * stride + n) with
    | none => rfl
    | some row =>
      have hl : ((chosen c fused scalar n).run out row w).length = n := by simp [Kernel.run, hn]
      simpa [simdAdd_eq_chosen, hn] using ih (r + 1) _ hl hs

-- Status: proved
/-- `add_weighted_rows` on the first `count` weights equals the old index loop over `count` rows,
as the call `simd_add_weighted_rows(out, &weights[..count], rows, stride)` needs. -/
theorem addWeightedRows_eq_perRow (c : Cpu) (fused scalar : Kernel α) (weights rows : List α)
    (stride count : Nat) (out : List α) (hc : count ≤ weights.length) :
    addWeightedRows c.detected fused scalar out (weights.take count) rows stride c.allowed
      = perRow c fused scalar weights rows stride out.length count out := by
  have hl : (weights.take count).length = count := by simp [hc]
  have h := rowLoop_eq c fused scalar weights rows stride out.length (weights.take count) 0 out rfl
    (fun i hi => by rw [Nat.zero_add, List.getElem?_take_of_lt (by omega)])
  rw [hl] at h
  rw [perRow, List.range_eq_range', ← h]
  unfold addWeightedRows chosen
  dsimp only
  split <;> rfl

#check @simdAdd_eq_chosen
#check @rowLoop_eq
#check @addWeightedRows_eq_perRow

end ProvableContracts.Refinement.AddWeightedRows
