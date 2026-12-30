import Mathlib.Logic.ExistsUnique
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Ring

/-!
# The AVX2 transpose writes what the scalar transpose writes

Models two pairs of functions.

* `transpose_scalar`, `transpose_8x8_avx2` and `transpose_avx2` in
  `crates/aprender-contracts/src/kernels/transpose.rs`: 8 × 8 blocks, then the right edge, then the
  bottom edge.
* `transpose_scalar_impl` and `transpose_avx2_impl` in `crates/aprender-compute/src/blis/transpose.rs`:
  the same kernel, with the blocks visited in 64 × 64 tiles and, for a tall matrix, column first.

A buffer is a function from positions to values, so a write outside `rows * cols` would be seen. The
values are of any type: a transpose moves them and never computes with them, so the equality is
bitwise, NaN included. The kernel is written register by register, with the lane rules of
`_mm256_unpacklo_ps`, `_mm256_unpackhi_ps`, `_mm256_shuffle_ps` and `_mm256_permute2f128_ps`.

Not covered: that the CPU follows these lane rules, the prefetch hints, the length checks, and
`transpose_parallel`.
-/

namespace ProvableContracts.Transpose.BlockedKernel

variable {α : Type*}

/-- `buf[i] = v`. -/
def put (buf : ℕ → α) (i : ℕ) (v : α) : ℕ → α := fun j => if j = i then v else buf j

/-- `(lo..hi).step_by(s)`. -/
def stepBy (lo hi s : ℕ) : List ℕ := (List.range ((hi - lo + s - 1) / s)).map fun k => lo + s * k

/-- `b[c * rows + r] = a[r * cols + c]` for the cells `(r, c)` of a list, in order. -/
def copyCells (rows cols : ℕ) (a : ℕ → α) (cells : List (ℕ × ℕ)) (b : ℕ → α) : ℕ → α :=
  cells.foldl (fun b p => put b (p.2 * rows + p.1) (a (p.1 * cols + p.2))) b

/-- `for r in rs { for c in cs { … } }`. -/
def grid (rs cs : List ℕ) : List (ℕ × ℕ) := rs.flatMap fun r => cs.map fun c => (r, c)

/-! ## The registers -/

/-- A register: 8 lanes. -/
def reg (x0 x1 x2 x3 x4 x5 x6 x7 : α) : ℕ → α
  | 0 => x0 | 1 => x1 | 2 => x2 | 3 => x3 | 4 => x4 | 5 => x5 | 6 => x6 | _ => x7

/-- `_mm256_loadu_ps`. -/
def load (a : ℕ → α) (p : ℕ) : ℕ → α := fun l => a (p + l)

/-- `_mm256_unpacklo_ps`. -/
def unpacklo (x y : ℕ → α) : ℕ → α := reg (x 0) (y 0) (x 1) (y 1) (x 4) (y 4) (x 5) (y 5)

/-- `_mm256_unpackhi_ps`. -/
def unpackhi (x y : ℕ → α) : ℕ → α := reg (x 2) (y 2) (x 3) (y 3) (x 6) (y 6) (x 7) (y 7)

/-- `_mm256_shuffle_ps`: two lanes of `x`, two of `y`, in each half, picked by the bit pairs. -/
def shuffle (x y : ℕ → α) (imm : ℕ) : ℕ → α :=
  let s (k : ℕ) := imm / 4 ^ k % 4
  reg (x (s 0)) (x (s 1)) (y (s 2)) (y (s 3))
    (x (4 + s 0)) (x (4 + s 1)) (y (4 + s 2)) (y (4 + s 3))

/-- One half of `x` or `y`, as `_mm256_permute2f128_ps` picks it with two bits. -/
def half (x y : ℕ → α) (sel l : ℕ) : α :=
  match sel % 4 with
  | 0 => x l
  | 1 => x (4 + l)
  | 2 => y l
  | _ => y (4 + l)

/-- `_mm256_permute2f128_ps`, for selectors that do not set the zeroing bits (`0x20`, `0x31`). -/
def permute2 (x y : ℕ → α) (imm : ℕ) : ℕ → α :=
  let lo := half x y imm
  let hi := half x y (imm / 16)
  reg (lo 0) (lo 1) (lo 2) (lo 3) (hi 0) (hi 1) (hi 2) (hi 3)

/-- The three phases of `transpose_8x8_avx2`: from the rows `r 0 … r 7` to `v 0 … v 7`. -/
def phases (r : ℕ → ℕ → α) : ℕ → ℕ → α :=
  let t0 := unpacklo (r 0) (r 1)
  let t1 := unpackhi (r 0) (r 1)
  let t2 := unpacklo (r 2) (r 3)
  let t3 := unpackhi (r 2) (r 3)
  let t4 := unpacklo (r 4) (r 5)
  let t5 := unpackhi (r 4) (r 5)
  let t6 := unpacklo (r 6) (r 7)
  let t7 := unpackhi (r 6) (r 7)
  let u0 := shuffle t0 t2 0x44
  let u1 := shuffle t0 t2 0xEE
  let u2 := shuffle t1 t3 0x44
  let u3 := shuffle t1 t3 0xEE
  let u4 := shuffle t4 t6 0x44
  let u5 := shuffle t4 t6 0xEE
  let u6 := shuffle t5 t7 0x44
  let u7 := shuffle t5 t7 0xEE
  fun
  | 0 => permute2 u0 u4 0x20
  | 1 => permute2 u1 u5 0x20
  | 2 => permute2 u2 u6 0x20
  | 3 => permute2 u3 u7 0x20
  | 4 => permute2 u0 u4 0x31
  | 5 => permute2 u1 u5 0x31
  | 6 => permute2 u2 u6 0x31
  | _ => permute2 u3 u7 0x31

/-- `_mm256_storeu_ps`. -/
def store (b : ℕ → α) (p : ℕ) (v : ℕ → α) : ℕ → α :=
  (List.range 8).foldl (fun b l => put b (p + l) (v l)) b

/-- `transpose_8x8_avx2`: load 8 rows, three phases, store 8 rows. -/
def kernel (a : ℕ → α) (src srcStride : ℕ) (b : ℕ → α) (dst dstStride : ℕ) : ℕ → α :=
  (List.range 8).foldl
    (fun b i => store b (dst + dstStride * i) (phases (fun k => load a (src + srcStride * k)) i)) b

/-! ## The functions -/

/-- The right edge, then the bottom edge. The Rust tests `cb_end < cols` and `rb_end < rows` first;
without them the loops are empty. -/
def edges (rows cols : ℕ) (a : ℕ → α) (b : ℕ → α) : ℕ → α :=
  let rbEnd := rows / 8 * 8
  let cbEnd := cols / 8 * 8
  let b := if cbEnd < cols then
    copyCells rows cols a (grid (List.range rbEnd) (List.range' cbEnd (cols - cbEnd))) b else b
  if rbEnd < rows then
    copyCells rows cols a (grid (List.range' rbEnd (rows - rbEnd)) (List.range cols)) b else b

/-- The corners `(r0, c0)` of the blocks, row by row. -/
def blocks (rows cols : ℕ) : List (ℕ × ℕ) :=
  grid (stepBy 0 (rows / 8 * 8) 8) (stepBy 0 (cols / 8 * 8) 8)

/-- The corners as `transpose_avx2_impl` visits them: by tiles of 64 × 64, and inside a tile column
first if `rows ≥ 4 * cols`. -/
def tiledBlocks (rows cols : ℕ) : List (ℕ × ℕ) :=
  let rbEnd := rows / 8 * 8
  let cbEnd := cols / 8 * 8
  (grid (stepBy 0 rbEnd 64) (stepBy 0 cbEnd 64)).flatMap fun t =>
    let r0s := stepBy t.1 (min (t.1 + 64) rbEnd) 8
    let c0s := stepBy t.2 (min (t.2 + 64) cbEnd) 8
    if rows ≥ 4 * cols then (grid c0s r0s).map fun p => (p.2, p.1) else grid r0s c0s

/-- `transpose_scalar` and `transpose_scalar_impl`: every block cell by cell, then the edges. -/
def scalarPath (rows cols : ℕ) (a b : ℕ → α) : ℕ → α :=
  edges rows cols a ((blocks rows cols).foldl
    (fun b t => copyCells rows cols a (grid (List.range' t.1 8) (List.range' t.2 8)) b) b)

/-- The AVX2 functions, for the corners in the order `order`: every block by the kernel, then the
edges. -/
def simdPath (order : List (ℕ × ℕ)) (rows cols : ℕ) (a b : ℕ → α) : ℕ → α :=
  edges rows cols a (order.foldl
    (fun b t => kernel a (t.1 * cols + t.2) cols b (t.2 * rows + t.1) rows) b)

/-! ## Proofs -/

-- Status: proved
/-- **The three phases transpose.** Lane `l` of output row `i` is lane `i` of input row `l`. -/
theorem phases_transpose (r : ℕ → ℕ → α) {i l : ℕ} (hi : i < 8) (hl : l < 8) :
    phases r i l = r l i := by
  interval_cases i <;> interval_cases l <;> rfl

/-- The cells of the block at `(r0, c0)` in the order the kernel stores them. -/
def stored (r0 c0 : ℕ) : List (ℕ × ℕ) :=
  (List.range 8).flatMap fun i => (List.range 8).map fun l => (r0 + l, c0 + i)

theorem foldl_ext {β γ : Type*} {f g : β → γ → β} (l : List γ) (b : β)
    (h : ∀ b, ∀ x ∈ l, f b x = g b x) : l.foldl f b = l.foldl g b := by
  induction l generalizing b with
  | nil => rfl
  | cons x l ih =>
    rw [List.foldl_cons, List.foldl_cons, h b x (by simp)]
    exact ih _ fun b y hy => h b y (by simp [hy])

/-- The kernel copies the cells of its block. -/
theorem kernel_eq (rows cols r0 c0 : ℕ) (a b : ℕ → α) :
    kernel a (r0 * cols + c0) cols b (c0 * rows + r0) rows
      = copyCells rows cols a (stored r0 c0) b := by
  unfold kernel copyCells stored
  rw [List.foldl_flatMap]
  refine foldl_ext _ _ fun b i hi => ?_
  rw [List.foldl_map]
  refine foldl_ext _ _ fun b l hl => ?_
  rw [phases_transpose _ (List.mem_range.mp hi) (List.mem_range.mp hl)]
  unfold load
  congr 1
  · ring
  · congr 1; ring

theorem copyCells_flatMap {β : Type*} (rows cols : ℕ) (a : ℕ → α) (l : List β)
    (f : β → List (ℕ × ℕ)) (b : ℕ → α) :
    l.foldl (fun b t => copyCells rows cols a (f t) b) b = copyCells rows cols a (l.flatMap f) b := by
  unfold copyCells
  rw [List.foldl_flatMap]

theorem copyCells_append (rows cols : ℕ) (a : ℕ → α) (l₁ l₂ : List (ℕ × ℕ)) (b : ℕ → α) :
    copyCells rows cols a l₂ (copyCells rows cols a l₁ b) = copyCells rows cols a (l₁ ++ l₂) b := by
  unfold copyCells
  rw [List.foldl_append]

/-- What a list of copies leaves at position `i`: the value of its cell if the cell is in the list,
and the old value if not. The order of the cells plays no role. -/
theorem copyCells_apply (rows cols : ℕ) (a : ℕ → α) (cells : List (ℕ × ℕ))
    (h : ∀ p ∈ cells, p.1 < rows) (b : ℕ → α) (i : ℕ) :
    copyCells rows cols a cells b i =
      if (i % rows, i / rows) ∈ cells then a (i % rows * cols + i / rows) else b i := by
  induction cells generalizing b with
  | nil => simp [copyCells]
  | cons p cells ih =>
    have hp : p.1 < rows := h p (by simp)
    have key : i = p.2 * rows + p.1 ↔ (i % rows, i / rows) = p := by
      constructor
      · intro e
        have h1 : i % rows = p.1 := by
          rw [e, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp]
        have h2 : i / rows = p.2 := by
          rw [e, Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hp,
            Nat.zero_add]
        rw [h1, h2]
      · intro e
        have := Nat.div_add_mod i rows
        rw [← e, Nat.mul_comm]
        exact this.symm
    have := ih (fun q hq => h q (by simp [hq])) (put b (p.2 * rows + p.1) (a (p.1 * cols + p.2)))
    unfold copyCells at this ⊢
    rw [List.foldl_cons, this]
    by_cases hm : (i % rows, i / rows) ∈ cells
    · simp [hm]
    · by_cases he : (i % rows, i / rows) = p
      · have hi := key.mpr he
        rw [if_neg hm, put, if_pos hi, if_pos (List.mem_cons.mpr (Or.inl he)), ← he]
      · have hi : ¬ i = p.2 * rows + p.1 := fun e => he (key.mp e)
        simp [hm, he, put, hi]

theorem mem_grid {rs cs : List ℕ} {p : ℕ × ℕ} : p ∈ grid rs cs ↔ p.1 ∈ rs ∧ p.2 ∈ cs := by
  obtain ⟨r, c⟩ := p
  simp [grid]

theorem mem_stepBy {lo hi s x : ℕ} (hs : 0 < s) :
    x ∈ stepBy lo hi s ↔ lo ≤ x ∧ x < hi ∧ (x - lo) % s = 0 := by
  simp only [stepBy, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨k, hk, rfl⟩
    have h1 : (k + 1) * s ≤ hi - lo + s - 1 := (Nat.le_div_iff_mul_le hs).mp hk
    have h2 : (k + 1) * s = s * k + s := by ring
    refine ⟨by omega, by omega, ?_⟩
    rw [Nat.add_sub_cancel_left, Nat.mul_mod_right]
  · rintro ⟨h1, h2, h3⟩
    have h4 := Nat.div_add_mod (x - lo) s
    refine ⟨(x - lo) / s, ?_, by omega⟩
    have h5 : ((x - lo) / s + 1) * s = s * ((x - lo) / s) + s := by ring
    have h6 : ((x - lo) / s + 1) * s ≤ hi - lo + s - 1 := by omega
    exact (Nat.le_div_iff_mul_le hs).mpr h6

/-- The cells of the two edges. -/
def edgeCells (rows cols : ℕ) : List (ℕ × ℕ) :=
  grid (List.range (rows / 8 * 8)) (List.range' (cols / 8 * 8) (cols - cols / 8 * 8)) ++
    grid (List.range' (rows / 8 * 8) (rows - rows / 8 * 8)) (List.range cols)

theorem grid_nil_right (rs : List ℕ) : grid rs [] = [] := by
  simp [grid]

theorem edges_eq (rows cols : ℕ) (a b : ℕ → α) :
    edges rows cols a b = copyCells rows cols a (edgeCells rows cols) b := by
  unfold edges edgeCells
  rw [← copyCells_append]
  have hc : ¬ cols / 8 * 8 < cols → cols - cols / 8 * 8 = 0 := by omega
  have hr : ¬ rows / 8 * 8 < rows → rows - rows / 8 * 8 = 0 := by omega
  by_cases h1 : cols / 8 * 8 < cols <;> by_cases h2 : rows / 8 * 8 < rows <;>
    simp [h1, h2, hc, hr, copyCells, grid_nil_right, grid.eq_1 []]

theorem mem_edgeCells {rows cols : ℕ} {p : ℕ × ℕ} :
    p ∈ edgeCells rows cols ↔ p.1 < rows ∧ p.2 < cols ∧
      ¬ (p.1 < rows / 8 * 8 ∧ p.2 < cols / 8 * 8) := by
  simp only [edgeCells, List.mem_append, mem_grid, List.mem_range, List.mem_range'_1]
  omega

theorem mem_blocks {rows cols : ℕ} {t : ℕ × ℕ} :
    t ∈ blocks rows cols ↔
      (t.1 < rows / 8 * 8 ∧ t.1 % 8 = 0) ∧ (t.2 < cols / 8 * 8 ∧ t.2 % 8 = 0) := by
  simp [blocks, mem_grid, mem_stepBy]

-- Status: proved
/-- The tiles hold the same blocks, in either order. -/
theorem mem_tiledBlocks {rows cols : ℕ} {t : ℕ × ℕ} :
    t ∈ tiledBlocks rows cols ↔ t ∈ blocks rows cols := by
  rw [mem_blocks]
  obtain ⟨r, c⟩ := t
  have inner : ∀ s : ℕ × ℕ,
      ((r, c) ∈ (if rows ≥ 4 * cols then
          (grid (stepBy s.2 (min (s.2 + 64) (cols / 8 * 8)) 8)
            (stepBy s.1 (min (s.1 + 64) (rows / 8 * 8)) 8)).map fun p => (p.2, p.1)
        else grid (stepBy s.1 (min (s.1 + 64) (rows / 8 * 8)) 8)
          (stepBy s.2 (min (s.2 + 64) (cols / 8 * 8)) 8))) ↔
        r ∈ stepBy s.1 (min (s.1 + 64) (rows / 8 * 8)) 8 ∧
          c ∈ stepBy s.2 (min (s.2 + 64) (cols / 8 * 8)) 8 := by
    intro s
    split
    · simp only [List.mem_map, mem_grid, Prod.mk.injEq]
      constructor
      · rintro ⟨p, ⟨h1, h2⟩, rfl, rfl⟩
        exact ⟨h2, h1⟩
      · rintro ⟨h1, h2⟩
        exact ⟨(c, r), ⟨h2, h1⟩, rfl, rfl⟩
    · rw [mem_grid]
  simp only [tiledBlocks, List.mem_flatMap, inner, mem_grid,
    mem_stepBy (show 0 < 64 by omega), mem_stepBy (show 0 < 8 by omega)]
  constructor
  · rintro ⟨s, h⟩
    omega
  · intro h
    exact ⟨(r / 64 * 64, c / 64 * 64), by dsimp only; omega⟩

/-- Blocks and edges together: the cells of the matrix, and no other. -/
theorem covers {rows cols : ℕ} (order : List (ℕ × ℕ)) (cellsOf : ℕ × ℕ → List (ℕ × ℕ))
    (ho : ∀ t, t ∈ order ↔ t ∈ blocks rows cols)
    (hc : ∀ t p, p ∈ cellsOf t ↔ (t.1 ≤ p.1 ∧ p.1 < t.1 + 8) ∧ (t.2 ≤ p.2 ∧ p.2 < t.2 + 8))
    (p : ℕ × ℕ) :
    p ∈ order.flatMap cellsOf ++ edgeCells rows cols ↔ p.1 < rows ∧ p.2 < cols := by
  simp only [List.mem_append, List.mem_flatMap, mem_edgeCells, ho, mem_blocks, hc]
  constructor
  · rintro (⟨t, h1, h2⟩ | h)
    · omega
    · exact ⟨h.1, h.2.1⟩
  · intro h
    by_cases hb : p.1 < rows / 8 * 8 ∧ p.2 < cols / 8 * 8
    · exact Or.inl ⟨(p.1 / 8 * 8, p.2 / 8 * 8), by dsimp only; omega, by dsimp only; omega⟩
    · exact Or.inr ⟨h.1, h.2, hb⟩

/-- `B = Aᵀ`: position `i` of `B` holds `A[i % rows][i / rows]`; beyond the matrix nothing changes. -/
def transposed (rows cols : ℕ) (a b : ℕ → α) : ℕ → α := fun i =>
  if i % rows < rows ∧ i / rows < cols then a (i % rows * cols + i / rows) else b i

theorem copy_all (rows cols : ℕ) (a b : ℕ → α) (cells : List (ℕ × ℕ))
    (h : ∀ p, p ∈ cells ↔ p.1 < rows ∧ p.2 < cols) :
    copyCells rows cols a cells b = transposed rows cols a b := by
  funext i
  rw [copyCells_apply rows cols a cells (fun p hp => ((h p).mp hp).1), transposed]
  simp only [h]

-- Status: proved
/-- The scalar function writes the transpose. -/
theorem scalarPath_eq (rows cols : ℕ) (a b : ℕ → α) :
    scalarPath rows cols a b = transposed rows cols a b := by
  unfold scalarPath
  rw [edges_eq, copyCells_flatMap, copyCells_append]
  refine copy_all _ _ _ _ _ (covers _ _ (fun _ => Iff.rfl) fun t p => ?_)
  simp only [mem_grid, List.mem_range'_1]

-- Status: proved
/-- The AVX2 function writes the transpose, in whatever order it visits the blocks. -/
theorem simdPath_eq (order : List (ℕ × ℕ)) (rows cols : ℕ) (a b : ℕ → α)
    (ho : ∀ t, t ∈ order ↔ t ∈ blocks rows cols) :
    simdPath order rows cols a b = transposed rows cols a b := by
  unfold simdPath
  simp only [kernel_eq]
  rw [edges_eq, copyCells_flatMap rows cols a order (fun t => stored t.1 t.2), copyCells_append]
  refine copy_all _ _ _ _ _ (covers _ _ ho fun t p => ?_)
  obtain ⟨r, c⟩ := p
  simp only [stored, List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨i, hi, l, hl, rfl, rfl⟩
    omega
  · intro h
    exact ⟨c - t.2, by omega, r - t.1, by omega, by omega, by omega⟩

-- Status: proved
/-- **AVX2 and scalar give the same buffer**, at every position, for every shape, input and old
content of the output: for the plain order of the blocks and for the tiled one. -/
theorem simd_eq_scalar (rows cols : ℕ) (a b : ℕ → α) :
    simdPath (blocks rows cols) rows cols a b = scalarPath rows cols a b ∧
      simdPath (tiledBlocks rows cols) rows cols a b = scalarPath rows cols a b := by
  rw [scalarPath_eq, simdPath_eq _ _ _ _ _ fun _ => Iff.rfl,
    simdPath_eq _ _ _ _ _ fun _ => mem_tiledBlocks]
  exact ⟨rfl, rfl⟩

theorem pos_lt {m n i j : ℕ} (hi : i < m) (hj : j < n) : i * n + j < m * n := by
  have h1 : (i + 1) * n ≤ m * n := Nat.mul_le_mul_right n hi
  have h2 : (i + 1) * n = i * n + n := by ring
  omega

theorem pos_unique {m n s : ℕ} (hs : s < m * n) :
    ∃! p : ℕ × ℕ, (p.1 < m ∧ p.2 < n) ∧ p.1 * n + p.2 = s := by
  have hn : 0 < n := by
    rcases Nat.eq_zero_or_pos n with h | h
    · simp [h] at hs
    · exact h
  refine ⟨(s / n, s % n), ⟨⟨Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm]), Nat.mod_lt _ hn⟩, ?_⟩, ?_⟩
  · have := Nat.div_add_mod s n
    dsimp only
    rw [Nat.mul_comm]
    exact this
  · rintro ⟨i, j⟩ ⟨⟨_, hj⟩, rfl⟩
    dsimp only at hj ⊢
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hj, Nat.add_mul_mod_self_right,
      Nat.mod_eq_of_lt hj, Nat.zero_add]

-- Status: proved
/-- **Nothing is lost and nothing is doubled.** Every index pair `(r, c)` of the matrix has a place
in `A` and in `B`; every place of `A` belongs to exactly one pair, every place of `B` too; and the
AVX2 function puts the value of the pair from the one place into the other. -/
theorem every_element_once (rows cols : ℕ) (a b : ℕ → α) :
    (∀ r c, r < rows → c < cols →
      r * cols + c < rows * cols ∧ c * rows + r < rows * cols ∧
        simdPath (blocks rows cols) rows cols a b (c * rows + r) = a (r * cols + c)) ∧
      (∀ s, s < rows * cols →
        ∃! p : ℕ × ℕ, (p.1 < rows ∧ p.2 < cols) ∧ p.1 * cols + p.2 = s) ∧
      (∀ t, t < rows * cols →
        ∃! p : ℕ × ℕ, (p.2 < cols ∧ p.1 < rows) ∧ p.2 * rows + p.1 = t) := by
  refine ⟨fun r c hr hc => ⟨pos_lt hr hc, ?_, ?_⟩, fun s hs => pos_unique hs, fun t ht => ?_⟩
  · have := pos_lt hc hr
    rwa [Nat.mul_comm cols rows] at this
  · have h1 : (c * rows + r) % rows = r := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
    have h2 : (c * rows + r) / rows = c := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
    rw [simdPath_eq _ _ _ _ _ fun _ => Iff.rfl]
    simp [transposed, h1, h2, hr, hc]
  · obtain ⟨q, hq, hu⟩ := pos_unique (m := cols) (n := rows) (by rwa [Nat.mul_comm])
    refine ⟨(q.2, q.1), hq, ?_⟩
    rintro ⟨i, j⟩ h
    have := hu (j, i) h
    rw [← this]

end ProvableContracts.Transpose.BlockedKernel
