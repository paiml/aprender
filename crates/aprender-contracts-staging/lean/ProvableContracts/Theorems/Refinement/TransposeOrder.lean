/-!
# Every transpose loop writes the same output

Models `entrenar::autograd::ops::matmul::transpose`. The old code ran a 32-block scalar loop, or a
simple loop for small shapes. The new code calls `trueno::blis::transpose`, which picks one of
several loops by size and CPU, or runs the 32-block loop when an x86 CPU has no AVX2.

A loop is modelled as the list of stores it makes: `(destination index, value read)`. A read outside
the source is `none`, and such a store, or one outside the destination, makes the run panic. The
proof shows that each loop stores only `dst[c * rows + r] = src[r * cols + c]` and reaches every
cell, and that any two such lists give the same buffer whatever their order. The AVX2 8x8 kernel is
modelled lane by lane from its unpack, shuffle and permute steps. Values are only moved, so `α` is
any type and nothing about `f32` is used.

Not covered: overflow of `rows * cols`, the prefetch hints, the memory model behind raw pointers
(the threads write disjoint cells; their stores are taken in some sequential order, and
`transpose_any_order` shows that the order does not matter), and the tracing calls.
-/

namespace ProvableContracts.Refinement.TransposeOrder

variable {α : Type _}

/-- One store: the index in the destination and the value read, `none` for a read out of bounds. -/
abbrev Store (α : Type _) := Nat × Option α

/-- Do the stores in order. `none` is a panic. -/
def run : List (Store α) → List α → Option (List α)
  | [], dst => some dst
  | (i, some v) :: rest, dst => if i < dst.length then run rest (dst.set i v) else none
  | (_, none) :: _, _ => none

/-- `(a..b).step_by(s)` for `s > 0`. -/
def stepBy (a b s : Nat) : List Nat := List.range' a ((b - a + s - 1) / s) s

/-- `a..b`. -/
def span (a b : Nat) : List Nat := List.range' a (b - a)

/-- Two nested scalar loops, `for r { for c { dst[c * dstRows + r] = src[r * srcCols + c] } }`
(`transpose_region`). `rd` reads the source. -/
def region (rd : Nat → Option α) (srcCols dstRows : Nat) (rs cs : List Nat) : List (Store α) :=
  rs.flatMap fun r => cs.map fun c => (c * dstRows + r, rd (r * srcCols + c))

/-! ## Old code -/

/-- `transpose_simple`. -/
def simpleStores (rd : Nat → Option α) (rows cols : Nat) : List (Store α) :=
  region rd cols rows (span 0 rows) (span 0 cols)

/-- `transpose_blocked` with block 32; the new `transpose_scalar` has the same loops. -/
def blockedStores (rd : Nat → Option α) (rows cols : Nat) : List (Store α) :=
  (stepBy 0 rows 32).flatMap fun rb => (stepBy 0 cols 32).flatMap fun cb =>
    region rd cols rows (span rb (min (rb + 32) rows)) (span cb (min (cb + 32) cols))

/-- The old `transpose`. The output buffer starts as zeros. -/
def oldTranspose (zero : α) (src : List α) (rows cols : Nat) : Option (List α) :=
  let dst := List.replicate (rows * cols) zero
  if 32 ≤ rows ∧ 32 ≤ cols then run (blockedStores (src[·]?) rows cols) dst
  else run (simpleStores (src[·]?) rows cols) dst

/-! ## The AVX2 8x8 kernel -/

/-- A 256-bit register: eight lanes, in memory order. -/
structure Reg (β : Type _) where
  (l0 l1 l2 l3 l4 l5 l6 l7 : β)

/-- `_mm256_unpacklo_ps`. -/
def unpackLo {β : Type _} (a b : Reg β) : Reg β :=
  ⟨a.l0, b.l0, a.l1, b.l1, a.l4, b.l4, a.l5, b.l5⟩

/-- `_mm256_unpackhi_ps`. -/
def unpackHi {β : Type _} (a b : Reg β) : Reg β :=
  ⟨a.l2, b.l2, a.l3, b.l3, a.l6, b.l6, a.l7, b.l7⟩

/-- `_mm256_shuffle_ps(a, b, 0x44)`. -/
def shuffle44 {β : Type _} (a b : Reg β) : Reg β :=
  ⟨a.l0, a.l1, b.l0, b.l1, a.l4, a.l5, b.l4, b.l5⟩

/-- `_mm256_shuffle_ps(a, b, 0xEE)`. -/
def shuffleEE {β : Type _} (a b : Reg β) : Reg β :=
  ⟨a.l2, a.l3, b.l2, b.l3, a.l6, a.l7, b.l6, b.l7⟩

/-- `_mm256_permute2f128_ps(a, b, 0x20)`: both low halves. -/
def permute20 {β : Type _} (a b : Reg β) : Reg β :=
  ⟨a.l0, a.l1, a.l2, a.l3, b.l0, b.l1, b.l2, b.l3⟩

/-- `_mm256_permute2f128_ps(a, b, 0x31)`: both high halves. -/
def permute31 {β : Type _} (a b : Reg β) : Reg β :=
  ⟨a.l4, a.l5, a.l6, a.l7, b.l4, b.l5, b.l6, b.l7⟩

/-- `_mm256_loadu_ps`. -/
def load {β : Type _} (rd : Nat → β) (p : Nat) : Reg β :=
  ⟨rd p, rd (p + 1), rd (p + 2), rd (p + 3), rd (p + 4), rd (p + 5), rd (p + 6), rd (p + 7)⟩

/-- `_mm256_storeu_ps`: eight stores in a row. -/
def store {β : Type _} (p : Nat) (r : Reg β) : List (Nat × β) :=
  [(p, r.l0), (p + 1, r.l1), (p + 2, r.l2), (p + 3, r.l3), (p + 4, r.l4), (p + 5, r.l5),
    (p + 6, r.l6), (p + 7, r.l7)]

/-- `transpose_8x8_avx2`, statement by statement. -/
def kernel {β : Type _} (rd : Nat → β) (src srcStride dst dstStride : Nat) : List (Nat × β) :=
  let r0 := load rd src
  let r1 := load rd (src + srcStride)
  let r2 := load rd (src + srcStride * 2)
  let r3 := load rd (src + srcStride * 3)
  let r4 := load rd (src + srcStride * 4)
  let r5 := load rd (src + srcStride * 5)
  let r6 := load rd (src + srcStride * 6)
  let r7 := load rd (src + srcStride * 7)
  let t0 := unpackLo r0 r1
  let t1 := unpackHi r0 r1
  let t2 := unpackLo r2 r3
  let t3 := unpackHi r2 r3
  let t4 := unpackLo r4 r5
  let t5 := unpackHi r4 r5
  let t6 := unpackLo r6 r7
  let t7 := unpackHi r6 r7
  let u0 := shuffle44 t0 t2
  let u1 := shuffleEE t0 t2
  let u2 := shuffle44 t1 t3
  let u3 := shuffleEE t1 t3
  let u4 := shuffle44 t4 t6
  let u5 := shuffleEE t4 t6
  let u6 := shuffle44 t5 t7
  let u7 := shuffleEE t5 t7
  store dst (permute20 u0 u4) ++
  store (dst + dstStride) (permute20 u1 u5) ++
  store (dst + dstStride * 2) (permute20 u2 u6) ++
  store (dst + dstStride * 3) (permute20 u3 u7) ++
  store (dst + dstStride * 4) (permute31 u0 u4) ++
  store (dst + dstStride * 5) (permute31 u1 u5) ++
  store (dst + dstStride * 6) (permute31 u2 u6) ++
  store (dst + dstStride * 7) (permute31 u3 u7)

/-! ## New code: `trueno::blis::transpose` -/

/-- The tiled part of `transpose_avx2_impl` and `transpose_strided_avx2`: 64x64 tiles of 8x8 kernels,
with the two inner loops swapped for tall and narrow input. -/
def tiledStores (rd : Nat → Option α) (srcCols dstRows rbEnd cbEnd : Nat) (tall : Bool) :
    List (Store α) :=
  (stepBy 0 rbEnd 64).flatMap fun rt => (stepBy 0 cbEnd 64).flatMap fun ct =>
    let rs := stepBy rt (min (rt + 64) rbEnd) 8
    let cs := stepBy ct (min (ct + 64) cbEnd) 8
    let block := fun r0 c0 => kernel rd (r0 * srcCols + c0) srcCols (c0 * dstRows + r0) dstRows
    if tall then cs.flatMap fun c0 => rs.flatMap fun r0 => block r0 c0
    else rs.flatMap fun r0 => cs.flatMap fun c0 => block r0 c0

/-- `transpose_avx2_impl`: tiles, right edge, bottom edge. -/
def avx2Stores (rd : Nat → Option α) (rows cols : Nat) : List (Store α) :=
  let rbEnd := rows / 8 * 8
  let cbEnd := cols / 8 * 8
  tiledStores rd cols rows rbEnd cbEnd (decide (4 * cols ≤ rows)) ++
  (if cbEnd < cols then region rd cols rows (span 0 rbEnd) (span cbEnd cols) else []) ++
  (if rbEnd < rows then region rd cols rows (span rbEnd rows) (span 0 cols) else [])

/-- `transpose_strided_avx2` on x86: tiles, bottom edge, right edge. -/
def stridedStores (rd : Nat → Option α) (subRows cols stride : Nat) : List (Store α) :=
  let rbEnd := subRows / 8 * 8
  let cbEnd := cols / 8 * 8
  tiledStores rd cols stride rbEnd cbEnd false ++
  (if rbEnd < subRows then region rd cols stride (span rbEnd subRows) (span 0 cols) else []) ++
  (if cbEnd < cols then region rd cols stride (span 0 rbEnd) (span cbEnd cols) else [])

/-- The strip of thread `t` in `transpose_parallel`. It reads through the slice
`a[r_start * cols .. r_end * cols]` and writes from `b + r_start`. Off x86 the strip is two plain
loops. -/
def stripStores (x86 : Bool) (src : List α) (rows cols rowsPer t : Nat) : List (Store α) :=
  let rStart := t * rowsPer
  let rEnd := min (rStart + rowsPer) rows
  if rEnd ≤ rStart then []
  else
    let sub := rEnd - rStart
    let rd := fun i => ((src.drop (rStart * cols)).take (sub * cols))[i]?
    let stores := if x86 then stridedStores rd sub cols rows
      else region rd cols rows (span 0 sub) (span 0 cols)
    stores.map fun s => (rStart + s.1, s.2)

/-- `transpose_parallel`, the threads' stores one strip after another. -/
def parallelStores (x86 : Bool) (threads : Nat) (src : List α) (rows cols : Nat) :
    List (Store α) :=
  (List.range threads).flatMap
    (stripStores x86 src rows cols ((rows + threads - 1) / threads))

/-- `transpose_scalar_impl`: 8x8 blocks, right edge, bottom edge. -/
def scalar8Stores (rd : Nat → Option α) (rows cols : Nat) : List (Store α) :=
  ((List.range (rows / 8)).flatMap fun rb => (List.range (cols / 8)).flatMap fun cb =>
    region rd cols rows (span (rb * 8) (rb * 8 + 8)) (span (cb * 8) (cb * 8 + 8))) ++
  (if cols / 8 * 8 < cols then
    region rd cols rows (span 0 (rows / 8 * 8)) (span (cols / 8 * 8) cols) else []) ++
  (if rows / 8 * 8 < rows then
    region rd cols rows (span (rows / 8 * 8) rows) (span 0 cols) else [])

/-- What the build and the machine decide. -/
structure Machine where
  x86 : Bool
  avx2 : Bool
  /-- The `parallel` feature of trueno. -/
  parallel : Bool
  /-- `rayon::current_num_threads().min(8)`. -/
  threads : Nat

/-- The stores of `trueno::blis::transpose` after its length checks. -/
def truenoStores (mc : Machine) (src : List α) (rows cols : Nat) : List (Store α) :=
  if rows * cols < 64 then region (src[·]?) cols rows (span 0 rows) (span 0 cols)
  else if mc.parallel ∧ 1000000 ≤ rows * cols then parallelStores mc.x86 mc.threads src rows cols
  else if mc.x86 ∧ mc.avx2 then avx2Stores (src[·]?) rows cols
  else scalar8Stores (src[·]?) rows cols

/-- The new `transpose`. `data[..len]` panics when `data` is too short. -/
def newTranspose (mc : Machine) (zero : α) (src : List α) (rows cols : Nat) : Option (List α) :=
  let dst := List.replicate (rows * cols) zero
  if 0 < rows * cols then
    if !mc.x86 || mc.avx2 then
      if rows * cols ≤ src.length then
        run (truenoStores mc (src.take (rows * cols)) rows cols) dst
      else none
    else run (blockedStores (src[·]?) rows cols) dst
  else some dst

/-! ## The order of the stores does not matter -/

/-- `s` is the store that moves cell `(r, c)` for some `r < rows`, `c < cols`. -/
def IsCell (rd : Nat → Option α) (srcCols dstRows rows cols : Nat) (s : Store α) : Prop :=
  ∃ r c, r < rows ∧ c < cols ∧ s = (c * dstRows + r, rd (r * srcCols + c))

/-- The list makes exactly the stores of the `rows x cols` grid, in any order, repeats allowed. -/
def Covers (rd : Nat → Option α) (srcCols dstRows rows cols : Nat) (l : List (Store α)) : Prop :=
  ∀ s, s ∈ l ↔ IsCell rd srcCols dstRows rows cols s

theorem run_spec (f : Nat → Option α) (l : List (Store α)) (dst : List α)
    (h : ∀ s ∈ l, s.2 = f s.1 ∧ s.2.isSome ∧ s.1 < dst.length) :
    ∃ out, run l dst = some out ∧ out.length = dst.length ∧
      ∀ k, k < dst.length → out[k]? = if k ∈ l.map Prod.fst then f k else dst[k]? := by
  induction l generalizing dst with
  | nil => exact ⟨dst, rfl, rfl, by simp⟩
  | cons s l ih =>
    obtain ⟨i, v⟩ := s
    obtain ⟨hf, hs, hi⟩ := h (i, v) (by simp)
    cases v with
    | none => simp at hs
    | some v =>
      simp only at hf hi
      obtain ⟨out, h1, h2, h3⟩ := ih (dst.set i v)
        (fun q hq => by simpa using h q (by simp [hq]))
      refine ⟨out, by simp [run, hi, h1], by simpa using h2, fun k hk => ?_⟩
      rw [h3 k (by simpa using hk)]
      by_cases hm : k ∈ l.map Prod.fst
      · rw [if_pos hm, if_pos (by simp only [List.map_cons, List.mem_cons, hm, or_true])]
      · rw [if_neg hm]
        by_cases hki : k = i
        · subst hki; simp [hf.symm, hk]
        · rw [if_neg (by simp only [List.map_cons, List.mem_cons, hm, hki, or_false,
            not_false_eq_true]), List.getElem?_set_ne (by omega)]

theorem run_none (l : List (Store α)) (dst : List α) (s : Store α) (hs : s ∈ l)
    (hn : s.2 = none) : run l dst = none := by
  induction l generalizing dst with
  | nil => simp at hs
  | cons t l ih =>
    obtain ⟨i, v⟩ := t
    cases v with
    | none => rfl
    | some v =>
      have : s ∈ l := by
        rcases List.mem_cons.mp hs with h | h
        · subst h; simp at hn
        · exact h
      simp only [run]
      split
      · exact ih _ this
      · rfl

theorem cell_lt {r c rows cols : Nat} (hr : r < rows) (hc : c < cols) :
    c * rows + r < cols * rows := by
  have : (c + 1) * rows ≤ cols * rows := Nat.mul_le_mul_right _ hc
  rw [Nat.succ_mul] at this
  omega

-- Status: proved
/-- The transpose rule. Any list of stores that covers the grid, in any order, gives a buffer with
`out[c * rows + r] = src[r * cols + c]`, and nothing else is in it. -/
theorem run_cells (src : List α) (rows cols : Nat) (hlen : rows * cols ≤ src.length)
    (l : List (Store α)) (hl : Covers (src[·]?) cols rows rows cols l) (dst : List α)
    (hd : dst.length = rows * cols) :
    ∃ out, run l dst = some out ∧ out.length = rows * cols ∧
      ∀ r c, r < rows → c < cols → out[c * rows + r]? = src[r * cols + c]? := by
  have hcell : ∀ r c, r < rows →
      src[(c * rows + r) % rows * cols + (c * rows + r) / rows]? = src[r * cols + c]? := by
    intro r c hr
    have e1 : (c * rows + r) % rows = r := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
    have e2 : (c * rows + r) / rows = c := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hr, Nat.add_zero]
    rw [e1, e2]
  obtain ⟨out, h1, h2, h3⟩ := run_spec (fun k => src[k % rows * cols + k / rows]?) l dst (by
    intro s hs
    obtain ⟨r, c, hr, hc, rfl⟩ := (hl s).mp hs
    refine ⟨(hcell r c hr).symm, ?_, ?_⟩
    · have := cell_lt hc hr
      simp; omega
    · have := cell_lt hr hc
      rw [hd, Nat.mul_comm rows]; exact this)
  refine ⟨out, h1, by omega, fun r c hr hc => ?_⟩
  have hk := cell_lt hr hc
  rw [h3 _ (by rw [hd, Nat.mul_comm rows]; exact hk), if_pos, hcell r c hr]
  exact List.mem_map.mpr ⟨_, (hl _).mpr ⟨r, c, hr, hc, rfl⟩, rfl⟩

-- Status: proved
/-- Any two orders that cover the grid give the same result: the same buffer, or a panic when the
source is too short. This includes every way the threads of `transpose_parallel` can interleave. -/
theorem transpose_any_order (src : List α) (rows cols : Nat) (l₁ l₂ : List (Store α))
    (h₁ : Covers (src[·]?) cols rows rows cols l₁) (h₂ : Covers (src[·]?) cols rows rows cols l₂)
    (dst : List α) (hd : dst.length = rows * cols) : run l₁ dst = run l₂ dst := by
  by_cases hlen : rows * cols ≤ src.length
  · obtain ⟨o₁, e₁, n₁, v₁⟩ := run_cells src rows cols hlen l₁ h₁ dst hd
    obtain ⟨o₂, e₂, n₂, v₂⟩ := run_cells src rows cols hlen l₂ h₂ dst hd
    rw [e₁, e₂]
    congr 1
    apply List.ext_getElem? fun k => ?_
    by_cases hk : k < rows * cols
    · have hr : 0 < rows := Nat.pos_of_mul_pos_right (Nat.lt_of_le_of_lt (Nat.zero_le _) hk)
      have hm := Nat.mod_lt k hr
      have hc : k / rows < cols := Nat.div_lt_of_lt_mul hk
      have := (v₁ _ _ hm hc).trans (v₂ _ _ hm hc).symm
      rwa [Nat.mul_comm, Nat.div_add_mod] at this
    · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]
  · have hr : 0 < rows := by
      cases rows with
      | zero => simp at hlen
      | succ n => omega
    have hc : 0 < cols := by
      cases cols with
      | zero => simp at hlen
      | succ n => omega
    have hbad : src[(rows - 1) * cols + (cols - 1)]? = none := by
      apply List.getElem?_eq_none
      have : (rows - 1 + 1) * cols = (rows - 1) * cols + cols := Nat.succ_mul _ _
      rw [Nat.sub_add_cancel hr] at this
      omega
    have hcell : IsCell (src[·]?) cols rows rows cols
        ((cols - 1) * rows + (rows - 1), src[(rows - 1) * cols + (cols - 1)]?) :=
      ⟨rows - 1, cols - 1, by omega, by omega, rfl⟩
    rw [run_none l₁ dst _ ((h₁ _).mpr hcell) hbad, run_none l₂ dst _ ((h₂ _).mpr hcell) hbad]

/-! ## Each loop covers the grid -/

theorem mem_span (a b x : Nat) : x ∈ span a b ↔ a ≤ x ∧ x < b := by
  simp only [span, List.mem_range'_1]; omega

theorem mem_stepBy (a b s x : Nat) (hs : 0 < s) :
    x ∈ stepBy a b s ↔ ∃ k, x = a + s * k ∧ x < b := by
  simp only [stepBy, List.mem_range']
  constructor
  · rintro ⟨k, hk, rfl⟩
    refine ⟨k, rfl, ?_⟩
    have := (Nat.le_div_iff_mul_le hs).mp hk
    rw [Nat.succ_mul, Nat.mul_comm] at this
    omega
  · rintro ⟨k, rfl, hx⟩
    refine ⟨k, (Nat.le_div_iff_mul_le hs).mpr ?_, rfl⟩
    rw [Nat.succ_mul, Nat.mul_comm]
    omega

theorem mem_region (rd : Nat → Option α) (sc dr : Nat) (rs cs : List Nat) (s : Store α) :
    s ∈ region rd sc dr rs cs ↔ ∃ r c, r ∈ rs ∧ c ∈ cs ∧ s = (c * dr + r, rd (r * sc + c)) := by
  simp only [region, List.mem_flatMap, List.mem_map]
  constructor
  · rintro ⟨r, hr, c, hc, rfl⟩; exact ⟨r, c, hr, hc, rfl⟩
  · rintro ⟨r, c, hr, hc, rfl⟩; exact ⟨r, hr, c, hc, rfl⟩

-- Status: proved
/-- The 8x8 kernel makes the 64 stores of its block, column of the source by column: the unpack,
shuffle and permute steps put every value in its transposed place. -/
theorem kernel_eq_region (rd : Nat → Option α) (sc dr r0 c0 : Nat) :
    kernel rd (r0 * sc + c0) sc (c0 * dr + r0) dr =
      (List.range 8).flatMap fun i => (List.range 8).map fun j =>
        ((c0 + i) * dr + (r0 + j), rd ((r0 + j) * sc + (c0 + i))) := by
  have e : ∀ a b n k m : Nat, (a + n) * m + (b + k) = a * m + b + m * n + k := by
    intro a b n k m; rw [Nat.add_mul, Nat.mul_comm n]; omega
  have h8 : List.range 8 = [0, 1, 2, 3, 4, 5, 6, 7] := rfl
  simp only [e, h8]
  simp [kernel, store, load, unpackLo, unpackHi, shuffle44, shuffleEE, permute20, permute31]

theorem mem_kernel (rd : Nat → Option α) (sc dr r0 c0 : Nat) (s : Store α) :
    s ∈ kernel rd (r0 * sc + c0) sc (c0 * dr + r0) dr ↔
      ∃ r c, (r0 ≤ r ∧ r < r0 + 8) ∧ (c0 ≤ c ∧ c < c0 + 8) ∧ s = (c * dr + r, rd (r * sc + c)) := by
  rw [kernel_eq_region]
  simp only [List.mem_flatMap, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨i, hi, j, hj, rfl⟩
    exact ⟨r0 + j, c0 + i, by omega, by omega, rfl⟩
  · rintro ⟨r, c, hr, hc, rfl⟩
    refine ⟨c - c0, by omega, r - r0, by omega, ?_⟩
    rw [Nat.add_sub_cancel' hr.1, Nat.add_sub_cancel' hc.1]

theorem simple_covers (rd : Nat → Option α) (sc dr rows cols : Nat) :
    Covers rd sc dr rows cols (region rd sc dr (span 0 rows) (span 0 cols)) := by
  intro s
  simp only [mem_region, mem_span, IsCell, Nat.zero_le, true_and]

theorem blocked_covers (rd : Nat → Option α) (rows cols : Nat) :
    Covers rd cols rows rows cols (blockedStores rd rows cols) := by
  intro s
  simp only [blockedStores, List.mem_flatMap, mem_region, mem_span,
    mem_stepBy _ _ 32 _ (by omega), IsCell]
  constructor
  · rintro ⟨rb, _, cb, _, r, c, hr, hc, rfl⟩
    exact ⟨r, c, by omega, by omega, rfl⟩
  · rintro ⟨r, c, hr, hc, rfl⟩
    exact ⟨32 * (r / 32), ⟨r / 32, by omega, by omega⟩, 32 * (c / 32), ⟨c / 32, by omega, by omega⟩,
      r, c, by omega, by omega, rfl⟩

theorem tiled_covers (rd : Nat → Option α) (sc dr m n : Nat) (tall : Bool) :
    Covers rd sc dr (m * 8) (n * 8) (tiledStores rd sc dr (m * 8) (n * 8) tall) := by
  intro s
  have hin : ∀ rt ct : Nat, (s ∈ (if tall then
        (stepBy ct (min (ct + 64) (n * 8)) 8).flatMap fun c0 =>
          (stepBy rt (min (rt + 64) (m * 8)) 8).flatMap fun r0 =>
            kernel rd (r0 * sc + c0) sc (c0 * dr + r0) dr
      else (stepBy rt (min (rt + 64) (m * 8)) 8).flatMap fun r0 =>
        (stepBy ct (min (ct + 64) (n * 8)) 8).flatMap fun c0 =>
          kernel rd (r0 * sc + c0) sc (c0 * dr + r0) dr)) ↔
      ∃ r0 ∈ stepBy rt (min (rt + 64) (m * 8)) 8, ∃ c0 ∈ stepBy ct (min (ct + 64) (n * 8)) 8,
        s ∈ kernel rd (r0 * sc + c0) sc (c0 * dr + r0) dr := by
    intro rt ct
    cases tall
    · simp only [Bool.false_eq_true, if_false, List.mem_flatMap]
    · simp only [if_true, List.mem_flatMap]
      constructor
      · rintro ⟨c0, h1, r0, h2, h3⟩; exact ⟨r0, h2, c0, h1, h3⟩
      · rintro ⟨r0, h2, c0, h1, h3⟩; exact ⟨c0, h1, r0, h2, h3⟩
  simp only [tiledStores, List.mem_flatMap, hin, mem_kernel, mem_stepBy _ _ 64 _ (by omega : 0 < 64),
    mem_stepBy _ _ 8 _ (by omega : 0 < 8), IsCell]
  constructor
  · rintro ⟨rt, ⟨i, _, _⟩, ct, ⟨j, _, _⟩, r0, ⟨k, _, _⟩, c0, ⟨l, _, _⟩, r, c, hr, hc, rfl⟩
    exact ⟨r, c, by omega, by omega, rfl⟩
  · rintro ⟨r, c, hr, hc, rfl⟩
    exact ⟨64 * (r / 64), ⟨r / 64, by omega, by omega⟩, 64 * (c / 64),
      ⟨c / 64, by omega, by omega⟩, 8 * (r / 8), ⟨r / 8 - 8 * (r / 64), by omega, by omega⟩,
      8 * (c / 8), ⟨c / 8 - 8 * (c / 64), by omega, by omega⟩, r, c, by omega, by omega, rfl⟩

/-- A block-aligned part plus the two edges is the whole grid. -/
theorem edges_cover (rd : Nat → Option α) (sc dr rows cols : Nat) (l : List (Store α))
    (hl : Covers rd sc dr (rows / 8 * 8) (cols / 8 * 8) l) (s : Store α) :
    (s ∈ l ∨
      s ∈ (if cols / 8 * 8 < cols then
        region rd sc dr (span 0 (rows / 8 * 8)) (span (cols / 8 * 8) cols) else []) ∨
      s ∈ (if rows / 8 * 8 < rows then
        region rd sc dr (span (rows / 8 * 8) rows) (span 0 cols) else [])) ↔
      IsCell rd sc dr rows cols s := by
  have h1 : s ∈ (if cols / 8 * 8 < cols then
      region rd sc dr (span 0 (rows / 8 * 8)) (span (cols / 8 * 8) cols) else []) ↔
      ∃ r c, r < rows / 8 * 8 ∧ (cols / 8 * 8 ≤ c ∧ c < cols) ∧
        s = (c * dr + r, rd (r * sc + c)) := by
    split
    · simp [mem_region, mem_span]
    · constructor
      · simp
      · rintro ⟨r, c, _, _, _⟩; omega
  have h2 : s ∈ (if rows / 8 * 8 < rows then
      region rd sc dr (span (rows / 8 * 8) rows) (span 0 cols) else []) ↔
      ∃ r c, (rows / 8 * 8 ≤ r ∧ r < rows) ∧ c < cols ∧
        s = (c * dr + r, rd (r * sc + c)) := by
    split
    · simp [mem_region, mem_span]
    · constructor
      · simp
      · rintro ⟨r, c, _, _, _⟩; omega
  rw [h1, h2, hl s]
  constructor
  · rintro (⟨r, c, hr, hc, e⟩ | ⟨r, c, hr, hc, e⟩ | ⟨r, c, hr, hc, e⟩) <;>
      exact ⟨r, c, by omega, by omega, e⟩
  · rintro ⟨r, c, hr, hc, e⟩
    by_cases hr' : r < rows / 8 * 8
    · by_cases hc' : c < cols / 8 * 8
      · exact .inl ⟨r, c, hr', hc', e⟩
      · exact .inr (.inl ⟨r, c, hr', ⟨by omega, hc⟩, e⟩)
    · exact .inr (.inr ⟨r, c, ⟨by omega, hr⟩, hc, e⟩)

theorem avx2_covers (rd : Nat → Option α) (rows cols : Nat) :
    Covers rd cols rows rows cols (avx2Stores rd rows cols) := by
  intro s
  simp only [avx2Stores, List.mem_append, or_assoc]
  exact edges_cover rd cols rows rows cols _ (tiled_covers rd cols rows _ _ _) s

theorem strided_covers (rd : Nat → Option α) (sub cols stride : Nat) :
    Covers rd cols stride sub cols (stridedStores rd sub cols stride) := by
  intro s
  rw [← edges_cover rd cols stride sub cols _ (tiled_covers rd cols stride _ _ false) s]
  simp only [stridedStores, List.mem_append, or_assoc]
  constructor
  · rintro (h | h | h)
    · exact .inl h
    · exact .inr (.inr h)
    · exact .inr (.inl h)
  · rintro (h | h | h)
    · exact .inl h
    · exact .inr (.inr h)
    · exact .inr (.inl h)

theorem scalar8_covers (rd : Nat → Option α) (rows cols : Nat) :
    Covers rd cols rows rows cols (scalar8Stores rd rows cols) := by
  intro s
  simp only [scalar8Stores, List.mem_append, or_assoc]
  refine edges_cover rd cols rows rows cols _ (fun s => ?_) s
  simp only [List.mem_flatMap, List.mem_range, mem_region, mem_span, IsCell]
  constructor
  · rintro ⟨rb, _, cb, _, r, c, hr, hc, rfl⟩
    exact ⟨r, c, by omega, by omega, rfl⟩
  · rintro ⟨r, c, hr, hc, rfl⟩
    exact ⟨r / 8, by omega, c / 8, by omega, r, c, by omega, by omega, rfl⟩

/-- The threads' strips together cover the grid, for any number of threads above zero. -/
theorem parallel_covers (x86 : Bool) (threads : Nat) (ht : 0 < threads) (src : List α)
    (rows cols : Nat) :
    Covers (src[·]?) cols rows rows cols (parallelStores x86 threads src rows cols) := by
  -- One strip holds the cells of its own rows, read from the whole source.
  have strip : ∀ rp t s, s ∈ stripStores x86 src rows cols rp t ↔
      ∃ r c, (t * rp ≤ r ∧ r < min (t * rp + rp) rows) ∧ c < cols ∧
        s = (c * rows + r, src[r * cols + c]?) := by
    intro rp t s
    unfold stripStores
    simp only
    generalize t * rp = b
    generalize he : min (b + rp) rows = e
    split
    · constructor
      · simp
      · rintro ⟨r, c, _, _, _⟩; omega
    · have hcov : ∀ rd : Nat → Option α, Covers rd cols rows (e - b) cols
          (if x86 then stridedStores rd (e - b) cols rows
            else region rd cols rows (span 0 (e - b)) (span 0 cols)) := by
        intro rd
        cases x86
        · exact simple_covers rd cols rows (e - b) cols
        · exact strided_covers rd (e - b) cols rows
      have read : ∀ r c, r < e - b → c < cols →
          ((src.drop (b * cols)).take ((e - b) * cols))[r * cols + c]? =
            src[(b + r) * cols + c]? := by
        intro r c hr hc
        rw [List.getElem?_take_of_lt (cell_lt hc hr), List.getElem?_drop, Nat.add_mul,
          Nat.add_assoc]
      have hc' := hcov fun i => ((src.drop (b * cols)).take ((e - b) * cols))[i]?
      generalize (if x86 then stridedStores _ (e - b) cols rows
        else region _ cols rows (span 0 (e - b)) (span 0 cols)) = stores at hc' ⊢
      rw [List.mem_map]
      constructor
      · rintro ⟨q, hq, rfl⟩
        obtain ⟨r, c, hr, hc, rfl⟩ := (hc' q).mp hq
        exact ⟨b + r, c, by omega, hc, Prod.ext (Nat.add_left_comm _ _ _) (read r c hr hc)⟩
      · rintro ⟨r, c, hr, hc, rfl⟩
        have hb' := Nat.add_sub_cancel' hr.1
        refine ⟨_, (hc' _).mpr ⟨r - b, c, by omega, hc, rfl⟩, Prod.ext ?_ ?_⟩
        · exact (Nat.add_left_comm _ _ _).trans (by rw [hb'])
        · exact (read (r - b) c (by omega) hc).trans (by rw [hb'])
  intro s
  simp only [parallelStores, List.mem_flatMap, List.mem_range, strip, IsCell]
  constructor
  · rintro ⟨t, _, r, c, hr, hc, rfl⟩
    exact ⟨r, c, by omega, hc, rfl⟩
  · rintro ⟨r, c, hr, hc, rfl⟩
    -- `rowsPer` is rounded up, so `threads` strips reach the last row.
    have hall : rows ≤ (rows + threads - 1) / threads * threads := by
      have h1 := Nat.div_add_mod (rows + threads - 1) threads
      have h2 := Nat.mod_lt (rows + threads - 1) ht
      rw [Nat.mul_comm] at h1
      omega
    generalize (rows + threads - 1) / threads = rp at hall ⊢
    have hrp : 0 < rp := by
      cases rp with
      | zero => omega
      | succ n => omega
    have hd := Nat.div_add_mod r rp
    have hm := Nat.mod_lt r hrp
    rw [Nat.mul_comm] at hd
    exact ⟨r / rp, Nat.div_lt_of_lt_mul (by omega), r, c, by omega, hc, rfl⟩

theorem trueno_covers (mc : Machine) (ht : 0 < mc.threads) (src : List α) (rows cols : Nat) :
    Covers (src[·]?) cols rows rows cols (truenoStores mc src rows cols) := by
  unfold truenoStores
  split
  · exact simple_covers _ _ _ _ _
  · split
    · exact parallel_covers _ _ ht _ _ _
    · split
      · exact avx2_covers _ _ _
      · exact scalar8_covers _ _ _

theorem old_eq_simple (zero : α) (src : List α) (rows cols : Nat) :
    oldTranspose zero src rows cols =
      run (simpleStores (src[·]?) rows cols) (List.replicate (rows * cols) zero) := by
  simp only [oldTranspose]
  split
  · exact transpose_any_order src rows cols _ _ (blocked_covers _ _ _) (simple_covers _ _ _ _ _) _
      (by simp)
  · rfl

/-- Reading the slice `data[..rows * cols]` gives the same stores as reading `data`. -/
theorem covers_take (src : List α) (rows cols : Nat) (l : List (Store α))
    (h : Covers ((src.take (rows * cols))[·]?) cols rows rows cols l) :
    Covers (src[·]?) cols rows rows cols l := by
  have e : ∀ r c, r < rows → c < cols →
      (src.take (rows * cols))[r * cols + c]? = src[r * cols + c]? := fun r c hr hc =>
    List.getElem?_take_of_lt (cell_lt hc hr)
  intro s
  rw [h s]
  constructor
  · rintro ⟨r, c, hr, hc, rfl⟩; exact ⟨r, c, hr, hc, by simp only [e r c hr hc]⟩
  · rintro ⟨r, c, hr, hc, rfl⟩; exact ⟨r, c, hr, hc, by simp only [e r c hr hc]⟩

-- Status: proved
/-- The new `transpose` returns what the old one did for every shape and input, on every machine,
for any number of threads above zero. A source that is too short makes both panic. -/
theorem newTranspose_eq_old (mc : Machine) (ht : 0 < mc.threads) (zero : α) (src : List α)
    (rows cols : Nat) :
    newTranspose mc zero src rows cols = oldTranspose zero src rows cols := by
  rw [old_eq_simple]
  have hs := simple_covers (src[·]?) cols rows rows cols
  have hd : (List.replicate (rows * cols) zero).length = rows * cols := by simp
  simp only [newTranspose]
  split
  · split
    · split
      · exact transpose_any_order src rows cols _ _
          (covers_take src rows cols _ (trueno_covers mc ht _ rows cols)) hs _ hd
      · -- The old loop reads past the end of the source.
        rename_i hpos _ hshort
        have hr : 0 < rows := Nat.pos_of_mul_pos_right hpos
        have hc : 0 < cols := Nat.pos_of_mul_pos_left hpos
        refine (run_none _ _ ((cols - 1) * rows + (rows - 1),
          src[(rows - 1) * cols + (cols - 1)]?)
          ((hs _).mpr ⟨rows - 1, cols - 1, by omega, by omega, rfl⟩) ?_).symm
        apply List.getElem?_eq_none
        have : (rows - 1 + 1) * cols = (rows - 1) * cols + cols := Nat.succ_mul _ _
        rw [Nat.sub_add_cancel hr] at this
        omega
    · exact transpose_any_order src rows cols _ _ (blocked_covers _ _ _) hs _ hd
  · -- An empty matrix: the old loop makes no store.
    rename_i h0
    have : simpleStores (src[·]?) rows cols = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro s hmem
      obtain ⟨r, c, hr, hc, _⟩ := (hs s).mp hmem
      exact h0 (Nat.mul_pos (by omega) (by omega))
    rw [this]; rfl

#check @run_cells
#check @transpose_any_order
#check @kernel_eq_region
#check @newTranspose_eq_old

end ProvableContracts.Refinement.TransposeOrder
