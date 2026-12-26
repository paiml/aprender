/-!
# `blocked_matmul` gives the bits of `naive_matmul`

Models `trueno::scalar_kernels::{naive_matmul, compute_block, blocked_matmul}`, which
`aprender-serve/src/gpu/allocator.rs` now calls. The text of the loops did not change when they
moved, so old = new needs no proof; what is proved is the claim of the doc comment, that walking
the product in tiles changes no result.

Both programs work on one flat row-major buffer, as in Rust. `add`, `mul` and `zero` are
arbitrary: associativity and commutativity are not assumed. They are not needed, because the tiles
visit the inner index in ascending order, so every output adds its terms in the same order.

`matA` and `matB` are functions from a flat index to a value. `blocked_eq_naive_checked` puts the
length checks back: a read out of range gives `none`, and the same outputs are `none` in both.

Not covered: the panic of `step_by` when the block size is zero (the hypothesis `0 < b`).
-/

namespace ProvableContracts.Refinement.BlockedMatmul

variable {α : Type _}

/-- The two inputs, by flat index, and the scalar operations. -/
structure Env (α : Type _) where
  add : α → α → α
  mul : α → α → α
  zero : α
  matA : Nat → α
  matB : Nat → α

namespace Env

/-- `sum += mat_a[row * inner + idx] * mat_b[idx * cols + col]`. -/
def step (e : Env α) (inner cols row col : Nat) (sum : α) (idx : Nat) : α :=
  e.add sum (e.mul (e.matA (row * inner + idx)) (e.matB (idx * cols + col)))

/-- `result[i]`. -/
def read (e : Env α) (result : List α) (i : Nat) : α := result.getD i e.zero

/-- `naive_matmul`. -/
def naive (e : Env α) (rows inner cols : Nat) : List α :=
  (List.range rows).foldl (fun result row =>
    (List.range cols).foldl (fun result col =>
      let sum := (List.range inner).foldl (e.step inner cols row col) e.zero
      result.set (row * cols + col) sum) result) (List.replicate (rows * cols) e.zero)

/-- `compute_block` on the rows `r0..r1`, the columns `c0..c1` and the inner indices `i0..i1`. -/
def computeBlock (e : Env α) (inner cols r0 r1 c0 c1 i0 i1 : Nat) (result : List α) : List α :=
  (List.range' r0 (r1 - r0)).foldl (fun result row =>
    (List.range' c0 (c1 - c0)).foldl (fun result col =>
      let sum := e.read result (row * cols + col)
      let sum := (List.range' i0 (i1 - i0)).foldl (e.step inner cols row col) sum
      result.set (row * cols + col) sum) result) result

/-- `(0..n).step_by(b)`. -/
def stepBy (n b : Nat) : List Nat := (List.range ((n + b - 1) / b)).map (· * b)

/-- `blocked_matmul`. -/
def blocked (e : Env α) (rows inner cols b : Nat) : List α :=
  (stepBy rows b).foldl (fun result rowBlk =>
    (stepBy cols b).foldl (fun result colBlk =>
      (stepBy inner b).foldl (fun result innerBlk =>
        computeBlock e inner cols rowBlk (min (rowBlk + b) rows) colBlk (min (colBlk + b) cols)
          innerBlk (min (innerBlk + b) inner) result) result) result)
    (List.replicate (rows * cols) e.zero)

/-! ### Proof: both programs, seen from one output -/

/-- One update of one output: `result[row * cols + col] += term`. -/
def atom (e : Env α) (inner cols : Nat) (result : List α) (p : Nat × Nat × Nat) : List α :=
  result.set (p.1 * cols + p.2.1) (e.step inner cols p.1 p.2.1
    (e.read result (p.1 * cols + p.2.1)) p.2.2)

-- Status: proved
/-- Writing back the value that was read changes nothing. -/
theorem set_read (e : Env α) (l : List α) (i : Nat) : l.set i (e.read l i) = l := by
  apply List.ext_getElem?
  intro j
  rw [List.getElem?_set]
  split
  case isTrue h =>
    subst h
    split
    · rename_i h; simp [read, h]
    · rename_i h; simp [Nat.not_lt.mp h]
  case isFalse h => rfl

-- Status: proved
/-- Summing in a local variable and writing once equals updating the output at every term. -/
theorem cell_eq_atoms (e : Env α) (inner cols row col : Nat) (is : List Nat) (result : List α) :
    result.set (row * cols + col)
        (is.foldl (e.step inner cols row col) (e.read result (row * cols + col)))
      = (is.map fun i => (row, col, i)).foldl (e.atom inner cols) result := by
  induction is generalizing result with
  | nil => exact set_read e _ _
  | cons i is ih =>
    rw [List.map_cons, List.foldl_cons, List.foldl_cons, ← ih]
    unfold atom
    dsimp only
    rw [List.set_set]
    by_cases h : row * cols + col < result.length
    · congr 2
      simp [read, h]
    · rw [List.set_eq_of_length_le (by omega), List.set_eq_of_length_le (by omega)]

/-- The updates of one block, in program order. -/
def blockAtoms (r0 r1 c0 c1 i0 i1 : Nat) : List (Nat × Nat × Nat) :=
  (List.range' r0 (r1 - r0)).flatMap fun row =>
    (List.range' c0 (c1 - c0)).flatMap fun col =>
      (List.range' i0 (i1 - i0)).map fun i => (row, col, i)

/-- The updates of `blocked_matmul`, in program order. -/
def blockedAtoms (rows inner cols b : Nat) : List (Nat × Nat × Nat) :=
  (stepBy rows b).flatMap fun rowBlk =>
    (stepBy cols b).flatMap fun colBlk =>
      (stepBy inner b).flatMap fun innerBlk =>
        blockAtoms rowBlk (min (rowBlk + b) rows) colBlk (min (colBlk + b) cols)
          innerBlk (min (innerBlk + b) inner)

-- Status: proved
/-- `blocked_matmul` is the run of its updates in program order. -/
theorem blocked_eq_atoms (e : Env α) (rows inner cols b : Nat) :
    blocked e rows inner cols b
      = (blockedAtoms rows inner cols b).foldl (e.atom inner cols)
          (List.replicate (rows * cols) e.zero) := by
  simp only [blocked, computeBlock, blockedAtoms, blockAtoms, List.foldl_flatMap, cell_eq_atoms]

-- Status: proved
/-- Two outputs share a place in the buffer only if they are the same output. -/
theorem flat_inj {cols r c r' c' : Nat} (hc : c < cols) (hc' : c' < cols)
    (h : r * cols + c = r' * cols + c') : r = r' ∧ c = c' := by
  have h1 : (r * cols + c) / cols = r := by
    rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc, Nat.add_zero]
  have h2 : (r' * cols + c') / cols = r' := by
    rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc', Nat.add_zero]
  have hr : r = r' := by rw [← h1, h, h2]
  subst hr
  exact ⟨rfl, by omega⟩

-- Status: proved
/-- An output of a list of updates is the ordered sum of the terms that belong to it. -/
theorem entry_of_atoms (e : Env α) (inner cols r c : Nat) (hc : c < cols)
    (ps : List (Nat × Nat × Nat)) (hp : ∀ p ∈ ps, p.2.1 < cols) (result : List α)
    (hr : r * cols + c < result.length) :
    e.read (ps.foldl (e.atom inner cols) result) (r * cols + c)
      = (ps.filterMap fun p => if p.1 = r ∧ p.2.1 = c then some p.2.2 else none).foldl
          (e.step inner cols r c) (e.read result (r * cols + c)) := by
  induction ps generalizing result with
  | nil => rfl
  | cons p ps ih =>
    have hl : (e.atom inner cols result p).length = result.length := by simp [atom]
    rw [List.foldl_cons, ih (fun q hq => hp q (by simp [hq])) _ (by rw [hl]; exact hr)]
    by_cases h : p.1 = r ∧ p.2.1 = c
    · rw [List.filterMap_cons_some (b := p.2.2) (by simp [h]), List.foldl_cons]
      congr 1
      simp [atom, read, h.1, h.2, hr]
    · rw [List.filterMap_cons_none (by simp only [h, if_false])]
      congr 1
      have hne : p.1 * cols + p.2.1 ≠ r * cols + c := fun he =>
        h (flat_inj (hp p (by simp)) hc he)
      simp [atom, read, List.getElem?_set_ne hne]

-- Status: proved
/-- The tiles `[k*b, min(k*b+b, n))` cover `0..n` once, in ascending order. -/
theorem tiles_cover {γ : Type _} (n b : Nat) (hb : 0 < b) (f : Nat → List γ) :
    ((stepBy n b).flatMap fun s => (List.range' s (min (s + b) n - s)).flatMap f)
      = (List.range n).flatMap f := by
  have key : ∀ k, ((List.range k).flatMap fun j =>
      (List.range' (j * b) (min (j * b + b) n - j * b)).flatMap f)
      = (List.range (min (k * b) n)).flatMap f := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ, List.flatMap_append, ih, List.flatMap_singleton]
      have hm : min ((k + 1) * b) n = min (k * b) n + (min (k * b + b) n - k * b) := by
        rw [Nat.add_mul]; omega
      rw [hm, List.range_add, List.flatMap_append]
      by_cases hk : k * b ≤ n
      · rw [Nat.min_eq_left hk, List.range'_eq_map_range]
      · have h0 : min (k * b + b) n - k * b = 0 := by omega
        simp [h0]
  have hc : min ((n + b - 1) / b * b) n = n := by
    have := Nat.lt_div_mul_add (a := n + b - 1) hb
    omega
  have h := key ((n + b - 1) / b)
  rw [hc] at h
  rw [← h, stepBy, List.flatMap_map]

-- Status: proved
/-- Of a range, only the one element `x` contributes. -/
theorem pick {γ : Type _} (x : Nat) (l : List γ) (a k : Nat) :
    ((List.range' a k).flatMap fun y => if y = x then l else [])
      = if a ≤ x ∧ x < a + k then l else [] := by
  induction k generalizing a with
  | zero => rw [if_neg (by omega)]; rfl
  | succ k ih =>
    rw [List.range'_succ, List.flatMap_cons, ih]
    by_cases h : a = x
    · subst h
      rw [if_pos rfl, if_neg (by omega), if_pos (by omega), List.append_nil]
    · rw [if_neg h, List.nil_append]
      by_cases h2 : a + 1 ≤ x ∧ x < a + 1 + k
      · rw [if_pos h2, if_pos (by omega)]
      · rw [if_neg h2, if_neg (by omega)]

-- Status: proved
/-- The terms that `blocked_matmul` adds to output `(r, c)` are `0..inner`, in ascending order. -/
theorem blocked_terms (rows inner cols b r c : Nat) (hb : 0 < b) (hr : r < rows) (hc : c < cols) :
    ((blockedAtoms rows inner cols b).filterMap fun p =>
        if p.1 = r ∧ p.2.1 = c then some p.2.2 else none) = List.range inner := by
  -- The terms of one block.
  have hblk : ∀ r0 r1 c0 c1 i0 i1, ((blockAtoms r0 r1 c0 c1 i0 i1).filterMap fun p =>
        if p.1 = r ∧ p.2.1 = c then some p.2.2 else none)
      = if r0 ≤ r ∧ r < r0 + (r1 - r0) then
          (if c0 ≤ c ∧ c < c0 + (c1 - c0) then List.range' i0 (i1 - i0) else []) else [] := by
    intro r0 r1 c0 c1 i0 i1
    rw [← pick r, ← pick c]
    unfold blockAtoms
    rw [List.filterMap_flatMap]
    refine congrArg (fun f => List.flatMap f _) (funext fun row => ?_)
    rw [List.filterMap_flatMap]
    by_cases h1 : row = r
    · rw [if_pos h1]
      refine congrArg (fun f => List.flatMap f _) (funext fun col => ?_)
      by_cases h2 : col = c <;> simp [h1, h2, List.filterMap_map, Function.comp_def]
    · simp [h1, List.filterMap_map, Function.comp_def]
  have hinner : ((stepBy inner b).flatMap fun s => List.range' s (min (s + b) inner - s))
      = List.range inner := by
    simpa using tiles_cover inner b hb fun i => [i]
  have hcols : ∀ l : List Nat, ((stepBy cols b).flatMap fun s =>
      if s ≤ c ∧ c < s + (min (s + b) cols - s) then l else []) = l := fun l => by
    have h := tiles_cover cols b hb fun y => if y = c then l else []
    simp only [pick] at h
    rw [h, List.range_eq_range', pick, if_pos (by omega)]
  have hrows : ∀ l : List Nat, ((stepBy rows b).flatMap fun s =>
      if s ≤ r ∧ r < s + (min (s + b) rows - s) then l else []) = l := fun l => by
    have h := tiles_cover rows b hb fun y => if y = r then l else []
    simp only [pick] at h
    rw [h, List.range_eq_range', pick, if_pos (by omega)]
  unfold blockedAtoms
  simp only [List.filterMap_flatMap, hblk]
  refine Eq.trans ?_ (hrows (List.range inner))
  refine congrArg (fun f => List.flatMap f _) (funext fun s => ?_)
  by_cases h1 : s ≤ r ∧ r < s + (min (s + b) rows - s)
  · simp only [if_pos h1]
    refine Eq.trans ?_ (hcols (List.range inner))
    refine congrArg (fun f => List.flatMap f _) (funext fun t => ?_)
    by_cases h2 : t ≤ c ∧ c < t + (min (t + b) cols - t)
    · simp only [if_pos h2, hinner]
    · simp [if_neg h2]
  · simp [if_neg h1]

-- Status: proved
/-- Every update of `blocked_matmul` is in a column of the product. -/
theorem blockedAtoms_col (rows inner cols b : Nat) :
    ∀ p ∈ blockedAtoms rows inner cols b, p.2.1 < cols := by
  intro p hp
  simp only [blockedAtoms, blockAtoms, List.mem_flatMap, List.mem_map, List.mem_range'_1] at hp
  obtain ⟨_, _, cb, _, _, _, _, _, col, hcol, _, _, rfl⟩ := hp
  dsimp only
  omega

-- Status: proved
/-- Output `(r, c)` of `blocked_matmul` is the sum of its terms from `zero`, `idx` ascending. -/
theorem entry_of_blocked (e : Env α) (rows inner cols b r c : Nat) (hb : 0 < b) (hr : r < rows)
    (hc : c < cols) :
    e.read (blocked e rows inner cols b) (r * cols + c)
      = (List.range inner).foldl (e.step inner cols r c) e.zero := by
  have hin : r * cols + c < rows * cols := by
    have := Nat.mul_le_mul_right cols (Nat.succ_le_of_lt hr)
    rw [Nat.succ_mul] at this
    omega
  rw [blocked_eq_atoms, entry_of_atoms e inner cols r c hc _ (blockedAtoms_col rows inner cols b) _
    (by simpa using hin), blocked_terms rows inner cols b r c hb hr hc]
  simp [read, hin]

-- Status: proved
/-- A loop that writes `v row col` once per output leaves `v r c` in output `(r, c)`. -/
theorem entry_of_writes (e : Env α) (cols r c : Nat) (hc : c < cols) (v : Nat → Nat → α)
    (ps : List (Nat × Nat)) (hp : ∀ p ∈ ps, p.2 < cols) (result : List α)
    (hr : r * cols + c < result.length) :
    e.read (ps.foldl (fun s p => s.set (p.1 * cols + p.2) (v p.1 p.2)) result) (r * cols + c)
      = if (r, c) ∈ ps then v r c else e.read result (r * cols + c) := by
  induction ps generalizing result with
  | nil => simp
  | cons p ps ih =>
    rw [List.foldl_cons, ih (fun q hq => hp q (by simp [hq])) _ (by simpa using hr)]
    by_cases hm : (r, c) ∈ ps
    · simp [hm]
    · by_cases h : (r, c) = p
      · subst h
        simp [hm, read, hr]
      · have hne : p.1 * cols + p.2 ≠ r * cols + c := fun he => by
          have := flat_inj (hp p (by simp)) hc he
          exact h (by rw [← this.1, ← this.2])
        simp [hm, h, read, List.getElem?_set_ne hne]

-- Status: proved
/-- `naive_matmul` writes its outputs in the order of the pairs `(row, col)`. -/
theorem naive_eq_writes (e : Env α) (rows inner cols : Nat) :
    naive e rows inner cols
      = ((List.range rows).flatMap fun row => (List.range cols).map fun col => (row, col)).foldl
          (fun s p => s.set (p.1 * cols + p.2)
            ((List.range inner).foldl (e.step inner cols p.1 p.2) e.zero))
          (List.replicate (rows * cols) e.zero) := by
  simp only [naive, List.foldl_flatMap, List.foldl_map]

-- Status: proved
/-- Output `(r, c)` of `naive_matmul` is the same sum. -/
theorem entry_of_naive (e : Env α) (rows inner cols r c : Nat) (hr : r < rows) (hc : c < cols) :
    e.read (naive e rows inner cols) (r * cols + c)
      = (List.range inner).foldl (e.step inner cols r c) e.zero := by
  have hin : r * cols + c < rows * cols := by
    have := Nat.mul_le_mul_right cols (Nat.succ_le_of_lt hr)
    rw [Nat.succ_mul] at this
    omega
  rw [naive_eq_writes, entry_of_writes e cols r c hc
    (fun row col => (List.range inner).foldl (e.step inner cols row col) e.zero) _
    (by simp only [List.mem_flatMap, List.mem_map, List.mem_range]
        rintro p ⟨_, _, _, h, rfl⟩; exact h) _ (by simpa using hin)]
  rw [if_pos (by simp [hr, hc])]

-- Status: proved
/-- Both programs return `rows * cols` values. -/
theorem lengths (e : Env α) (rows inner cols b : Nat) :
    (blocked e rows inner cols b).length = rows * cols
      ∧ (naive e rows inner cols).length = rows * cols := by
  constructor
  · rw [blocked_eq_atoms]
    generalize hl : List.replicate (rows * cols) e.zero = l
    have hn : l.length = rows * cols := by simp [← hl]
    rw [← hn]
    clear hn hl
    induction blockedAtoms rows inner cols b generalizing l with
    | nil => rfl
    | cons p ps ih => rw [List.foldl_cons, ih]; simp [atom]
  · rw [naive_eq_writes]
    generalize hl : List.replicate (rows * cols) e.zero = l
    have hn : l.length = rows * cols := by simp [← hl]
    rw [← hn]
    clear hn hl
    induction (List.range rows).flatMap fun row => (List.range cols).map fun col => (row, col)
      generalizing l with
    | nil => rfl
    | cons p ps ih => rw [List.foldl_cons, ih]; simp

-- Status: proved
/-- `blocked_matmul` equals `naive_matmul` for every shape and every block size above zero, with
no law assumed for `add` or `mul`. -/
theorem blocked_eq_naive (e : Env α) (rows inner cols b : Nat) (hb : 0 < b) :
    blocked e rows inner cols b = naive e rows inner cols := by
  obtain ⟨h1, h2⟩ := lengths e rows inner cols b
  apply List.ext_getElem (by rw [h1, h2])
  intro i hi hi'
  have hlt : i < rows * cols := by rw [← h1]; exact hi
  have hcols : 0 < cols := by
    rcases Nat.eq_zero_or_pos cols with h | h
    · subst h; simp at hlt
    · exact h
  have hc : i % cols < cols := Nat.mod_lt _ hcols
  have hr : i / cols < rows := (Nat.div_lt_iff_lt_mul hcols).mpr hlt
  have hd : i / cols * cols + i % cols = i := by rw [Nat.mul_comm]; exact Nat.div_add_mod i cols
  have h := (entry_of_blocked e rows inner cols b _ _ hb hr hc).trans
    (entry_of_naive e rows inner cols _ _ hr hc).symm
  rw [hd] at h
  simpa [read, hi, hi'] using h

/-- The same programs on slices: a read out of range gives `none`, and `none` spreads. -/
def checked (add mul : α → α → α) (zero : α) (matA matB : List α) : Env (Option α) where
  add x y := x.bind fun x => y.map (add x)
  mul x y := x.bind fun x => y.map (mul x)
  zero := some zero
  matA i := matA[i]?
  matB i := matB[i]?

-- Status: proved
/-- With length checks: the same outputs touch an index out of range, the others agree. -/
theorem blocked_eq_naive_checked (add mul : α → α → α) (zero : α) (matA matB : List α)
    (rows inner cols b : Nat) (hb : 0 < b) :
    blocked (checked add mul zero matA matB) rows inner cols b
      = naive (checked add mul zero matA matB) rows inner cols :=
  blocked_eq_naive _ rows inner cols b hb

#check @entry_of_blocked
#check @blocked_eq_naive
#check @blocked_eq_naive_checked

end Env

end ProvableContracts.Refinement.BlockedMatmul
