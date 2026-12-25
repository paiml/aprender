import Mathlib.Logic.Equiv.Defs
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.Real.Basic

/-!
# Tiled Matrix Flip (Flat Row-Major Layout)

Formalizes the flat-buffer transpose contract for
`crates/aprender-train/src/autograd/ops/matmul.rs` (`transpose`, commit `edbd8d2591`)
and its backing kernel `crates/aprender-compute/src/blis/transpose.rs`.

## What is proved

For all matrix dimensions `(rows cols : ℕ)`, any positive tile size `B > 0`
(including non-multiple edge tails), and any traversal order of tiles:

1. **Flat-index bijection (`flatFlipEquiv`, `flatFlipPerm`)**:
   `(i, j) ↦ j * rows + i` is a bijection `Fin rows × Fin cols ≃ Fin (rows * cols)`.
2. **Disjoint tile partitions (`gridTiles_isPartition`, `edgeRemTiles_isPartition`,
   `IsPartition.perm`, `partition_unique_tile`, `partition_disjoint_dst`,
   `partition_dst_perm_range`)**:
   Both clipped `B × B` grids (former `transpose_blocked`) and full `B × B` blocks
   plus right/bottom edge remainders (`trueno::blis::transpose`) partition
   `[0, rows) × [0, cols)` into pairwise-disjoint tiles in any permutation order,
   scattering to disjoint destination slots covering `[0, rows * cols)` bijectively.
3. **Entry correctness & order independence (`tiledFlip_entry`, `gridFlip_entry`,
   `edgeRemFlip_entry`, `tiledFlip_partition_indep`, `tiledFlip_involution`)**:
   Every `(i, j)` with `i < rows` and `j < cols` lands at `dst[j * rows + i]` with
   value `src[i * cols + j]`, bit-exact for any element type `α` and independent of
   tile decomposition or block traversal order.
4. **Tail ignorance (`tiledFlip_ignores_tail`, `tiledFlipBuf_ignores_tail`,
   `tiledFlip_preserves_beyond`)**:
   Source entries at indices `≥ rows * cols` are ignored, and destination slots
   `≥ rows * cols` are untouched.
5. **Planted-fault falsifications**:
   The main universal entry property is proved FALSE (`¬ ...`) under all three
   planted fault classes: swapped target coordinates (`i * cols + j` and
   `i * rows + j`), wrong stride (`j * cols + i`), and omitted last column,
   last row, or non-multiple remainder edge.

## Scope & boundary

Because transposition performs no floating-point arithmetic, the theorems hold
polymorphically over any element type `α` (including `ℝ` and raw 32-bit bit
patterns). That the Rust code implements the tiled index loop is test-witnessed
(`transpose_matches_scalar_blocks_bit_for_bit`,
`transpose_ignores_values_past_the_matrix`), not extracted.
-/

namespace ProvableContracts.MatMulTiledFlip

/-! ## Flat row-major index algebra -/

/-- Source flat index of entry `(i, j)` in a row-major `rows × cols` matrix. -/
def srcIdx (cols i j : ℕ) : ℕ := i * cols + j

/-- Destination flat index of entry `(i, j)` in the flipped `cols × rows` matrix. -/
def dstIdx (rows i j : ℕ) : ℕ := j * rows + i

theorem srcIdx_lt {rows cols i j : ℕ} (hi : i < rows) (hj : j < cols) :
    srcIdx cols i j < rows * cols := by
  unfold srcIdx
  calc i * cols + j < i * cols + cols := Nat.add_lt_add_left hj _
    _ = (i + 1) * cols := by rw [Nat.add_mul, Nat.one_mul]
    _ ≤ rows * cols := Nat.mul_le_mul_right cols hi

theorem dstIdx_lt {rows cols i j : ℕ} (hi : i < rows) (hj : j < cols) :
    dstIdx rows i j < rows * cols := by
  unfold dstIdx
  calc j * rows + i < j * rows + rows := Nat.add_lt_add_left hi _
    _ = (j + 1) * rows := by rw [Nat.add_mul, Nat.one_mul]
    _ ≤ cols * rows := Nat.mul_le_mul_right rows hj
    _ = rows * cols := Nat.mul_comm cols rows

theorem dstIdx_inj {rows i₁ j₁ i₂ j₂ : ℕ} (hi₁ : i₁ < rows) (hi₂ : i₂ < rows)
    (h : dstIdx rows i₁ j₁ = dstIdx rows i₂ j₂) : i₁ = i₂ ∧ j₁ = j₂ := by
  unfold dstIdx at h
  have hj : j₁ = j₂ := by
    rcases Nat.lt_trichotomy j₁ j₂ with hlt | heq | hgt
    · have h1 : j₁ * rows + i₁ < j₂ * rows := by
        calc j₁ * rows + i₁ < j₁ * rows + rows := Nat.add_lt_add_left hi₁ _
          _ = (j₁ + 1) * rows := by rw [Nat.add_mul, Nat.one_mul]
          _ ≤ j₂ * rows := Nat.mul_le_mul_right rows hlt
      omega
    · exact heq
    · have h2 : j₂ * rows + i₂ < j₁ * rows := by
        calc j₂ * rows + i₂ < j₂ * rows + rows := Nat.add_lt_add_left hi₂ _
          _ = (j₂ + 1) * rows := by rw [Nat.add_mul, Nat.one_mul]
          _ ≤ j₁ * rows := Nat.mul_le_mul_right rows hgt
      omega
  subst hj
  exact ⟨by omega, rfl⟩

theorem srcIdx_inj {cols i₁ j₁ i₂ j₂ : ℕ} (hj₁ : j₁ < cols) (hj₂ : j₂ < cols)
    (h : srcIdx cols i₁ j₁ = srcIdx cols i₂ j₂) : i₁ = i₂ ∧ j₁ = j₂ := by
  have h' : dstIdx cols j₁ i₁ = dstIdx cols j₂ i₂ := h
  have := dstIdx_inj hj₁ hj₂ h'
  exact ⟨this.2, this.1⟩

/-- Bijection between 2D coordinates `(i, j)` and flipped flat indices `j * rows + i`. -/
def flatFlipEquiv (rows cols : ℕ) : Fin rows × Fin cols ≃ Fin (rows * cols) where
  toFun p := ⟨dstIdx rows p.1.val p.2.val, dstIdx_lt p.1.isLt p.2.isLt⟩
  invFun d :=
    have hrows : 0 < rows := Nat.pos_of_ne_zero fun h => by
      have hd : d.val < rows * cols := d.isLt
      have hz : rows * cols = 0 := by rw [h, Nat.zero_mul]
      omega
    have hd' : d.val < cols * rows := by
      have h1 : d.val < rows * cols := d.isLt
      have h2 : rows * cols = cols * rows := Nat.mul_comm rows cols
      omega
    (⟨d.val % rows, Nat.mod_lt d.val hrows⟩,
     ⟨d.val / rows, (Nat.div_lt_iff_lt_mul hrows).mpr hd'⟩)
  left_inv p := by
    rcases p with ⟨⟨i, hi⟩, ⟨j, hj⟩⟩
    have hrows : 0 < rows := Nat.lt_of_le_of_lt (Nat.zero_le i) hi
    apply Prod.ext <;> apply Fin.ext <;> simp only [dstIdx]
    · rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
    · rw [Nat.mul_comm, Nat.mul_add_div hrows, Nat.div_eq_of_lt hi, Nat.add_zero]
  right_inv d := by
    apply Fin.ext
    simp only [dstIdx]
    rw [Nat.mul_comm]
    exact Nat.div_add_mod d.val rows

/-- Bijection between 2D coordinates `(i, j)` and row-major source indices `i * cols + j`. -/
def flatSrcEquiv (rows cols : ℕ) : Fin rows × Fin cols ≃ Fin (rows * cols) where
  toFun p := ⟨srcIdx cols p.1.val p.2.val, srcIdx_lt p.1.isLt p.2.isLt⟩
  invFun d :=
    have hcols : 0 < cols := Nat.pos_of_ne_zero fun h => by
      have hd : d.val < rows * cols := d.isLt
      have hz : rows * cols = 0 := by rw [h, Nat.mul_zero]
      omega
    (⟨d.val / cols, (Nat.div_lt_iff_lt_mul hcols).mpr d.isLt⟩,
     ⟨d.val % cols, Nat.mod_lt d.val hcols⟩)
  left_inv p := by
    rcases p with ⟨⟨i, hi⟩, ⟨j, hj⟩⟩
    have hcols : 0 < cols := Nat.lt_of_le_of_lt (Nat.zero_le j) hj
    apply Prod.ext <;> apply Fin.ext <;> simp only [srcIdx]
    · rw [Nat.mul_comm, Nat.mul_add_div hcols, Nat.div_eq_of_lt hj, Nat.add_zero]
    · rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  right_inv d := by
    apply Fin.ext
    simp only [srcIdx]
    rw [Nat.mul_comm]
    exact Nat.div_add_mod d.val cols

/-- The flat index permutation sending source index `i * cols + j` to `j * rows + i`. -/
def flatFlipPerm (rows cols : ℕ) : Equiv.Perm (Fin (rows * cols)) :=
  (flatSrcEquiv rows cols).symm.trans (flatFlipEquiv rows cols)

/-! ## Rectangular tiles and buffer execution -/

/-- A rectangular sub-region `[r0, r1) × [c0, c1)` of a matrix. -/
structure Tile where
  r0 : ℕ
  r1 : ℕ
  c0 : ℕ
  c1 : ℕ
deriving DecidableEq

/-- Cell `(i, j)` lies inside tile `t`. -/
def Tile.contains (t : Tile) (i j : ℕ) : Prop :=
  t.r0 ≤ i ∧ i < t.r1 ∧ t.c0 ≤ j ∧ j < t.c1

/-- Row-major enumeration of all `(r, c)` cells inside tile `t`. -/
def tileCells (t : Tile) : List (ℕ × ℕ) :=
  (List.range' t.r0 (t.r1 - t.r0)).flatMap fun r =>
    (List.range' t.c0 (t.c1 - t.c0)).map fun c => (r, c)

private lemma mem_tileCells {t : Tile} {p : ℕ × ℕ} :
    p ∈ tileCells t ↔ t.contains p.1 p.2 := by
  rcases p with ⟨r, c⟩
  simp only [tileCells, Tile.contains, List.mem_flatMap, List.mem_map, List.mem_range'_1,
    Prod.mk.injEq]
  constructor
  · rintro ⟨r', hr', c', hc', rfl, rfl⟩
    omega
  · rintro ⟨hr0, hr1, hc0, hc1⟩
    exact ⟨r, by omega, c, by omega, rfl, rfl⟩

private lemma nodup_map_on {α β : Type} {f : α → β} {l : List α} (hl : l.Nodup)
    (hinj : ∀ x ∈ l, ∀ y ∈ l, f x = f y → x = y) : (l.map f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a t ih =>
    rw [List.nodup_cons] at hl
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hl.2 fun x hx y hy =>
      hinj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy)⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨b, hb, hfab⟩
    have hba : b = a := hinj b (List.mem_cons_of_mem a hb) a (List.mem_cons_self ..) hfab
    exact hl.1 (hba ▸ hb)

private lemma nodup_tileCells (t : Tile) : (tileCells t).Nodup := by
  unfold tileCells
  rw [List.Nodup, List.pairwise_flatMap]
  refine ⟨fun r _ => ?_, ?_⟩
  · exact nodup_map_on (List.nodup_range' (s := t.c0) (n := t.c1 - t.c0))
      fun _ _ _ _ h => (Prod.mk.inj h).2
  · refine (List.nodup_range' (s := t.r0) (n := t.r1 - t.r0)).imp ?_
    intro r₁ r₂ hne p hp₁ q hp₂ heq
    subst heq
    simp only [List.mem_map] at hp₁ hp₂
    rcases hp₁ with ⟨_, _, rfl⟩
    rcases hp₂ with ⟨_, _, h⟩
    exact hne (Prod.mk.inj h).1.symm

/-- Single-cell flat-buffer scatter using target address function `addr`. -/
def applyCell {α : Type} (addr : ℕ → ℕ → ℕ) (cols : ℕ)
    (src : ℕ → α) (dst : ℕ → α) (p : ℕ × ℕ) : ℕ → α :=
  fun k => if k = addr p.1 p.2 then src (srcIdx cols p.1 p.2) else dst k

/-- Execute one rectangular tile on buffer `dst`. -/
def applyTile {α : Type} (addr : ℕ → ℕ → ℕ) (cols : ℕ)
    (src : ℕ → α) (dst : ℕ → α) (t : Tile) : ℕ → α :=
  (tileCells t).foldl (applyCell addr cols src) dst

/-- Execute a list of tiles in order on initial buffer `init`. -/
def runTiles {α : Type} (addr : ℕ → ℕ → ℕ) (cols : ℕ)
    (src init : ℕ → α) (tiles : List Tile) : ℕ → α :=
  tiles.foldl (applyTile addr cols src) init

/-- Tiled flat-buffer flip using destination index `dstIdx rows i j = j * rows + i`. -/
def tiledFlip {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (src init : ℕ → α) : ℕ → α :=
  runTiles (dstIdx rows) cols src init tiles

/-- Length-`rows * cols` list result of `tiledFlip` (models `&[T] -> Vec<T>`). -/
def tiledFlipBuf {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (src : List α) (dflt : α) : List α :=
  List.ofFn fun k : Fin (rows * cols) =>
    tiledFlip rows cols tiles (fun idx => src.getD idx dflt) (fun _ => dflt) k.val

private lemma runTiles_eq_flatMap {α : Type} (addr : ℕ → ℕ → ℕ) (cols : ℕ)
    (src init : ℕ → α) (tiles : List Tile) :
    runTiles addr cols src init tiles =
      (tiles.flatMap tileCells).foldl (applyCell addr cols src) init := by
  induction tiles generalizing init with
  | nil => rfl
  | cons t ts ih =>
    simp only [runTiles, List.foldl_cons, List.flatMap_cons, List.foldl_append]
    exact ih (applyTile addr cols src init t)

private lemma foldl_applyCell_unwritten {α : Type} (addr : ℕ → ℕ → ℕ) (cols : ℕ)
    (src init : ℕ → α) (cells : List (ℕ × ℕ)) (k : ℕ)
    (hmiss : ∀ p ∈ cells, addr p.1 p.2 ≠ k) :
    cells.foldl (applyCell addr cols src) init k = init k := by
  induction cells generalizing init with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun q hq => hmiss q (List.mem_cons_of_mem p hq))]
    unfold applyCell
    have hp : addr p.1 p.2 ≠ k := hmiss p (List.mem_cons_self ..)
    simp [Ne.symm hp]

private lemma foldl_applyCell_hit {α : Type} (addr : ℕ → ℕ → ℕ) (cols : ℕ)
    (src init : ℕ → α) (cells : List (ℕ × ℕ)) (p : ℕ × ℕ) (k : ℕ)
    (hmem : p ∈ cells) (haddr : addr p.1 p.2 = k)
    (huniq : ∀ q ∈ cells, addr q.1 q.2 = k →
      src (srcIdx cols q.1 q.2) = src (srcIdx cols p.1 p.2)) :
    cells.foldl (applyCell addr cols src) init k = src (srcIdx cols p.1 p.2) := by
  induction cells generalizing init p with
  | nil => cases hmem
  | cons a rest ih =>
    simp only [List.foldl_cons]
    by_cases hrest : ∃ q ∈ rest, addr q.1 q.2 = k
    · rcases hrest with ⟨q, hq_mem, hq_addr⟩
      have hval : src (srcIdx cols q.1 q.2) = src (srcIdx cols p.1 p.2) :=
        huniq q (List.mem_cons_of_mem a hq_mem) hq_addr
      rw [← hval]
      refine ih (applyCell addr cols src init a) q hq_mem hq_addr ?_
      intro r hr hrad
      exact (huniq r (List.mem_cons_of_mem a hr) hrad).trans hval.symm
    · have hmiss : ∀ q ∈ rest, addr q.1 q.2 ≠ k := fun q hq hqk => hrest ⟨q, hq, hqk⟩
      rw [foldl_applyCell_unwritten addr cols src _ rest k hmiss]
      rcases List.mem_cons.mp hmem with rfl | hp_rest
      · simp [applyCell, haddr]
      · exact absurd haddr (hmiss p hp_rest)

private lemma foldl_applyCell_ne {α : Type} (addr : ℕ → ℕ → ℕ) (cols : ℕ)
    (src init : ℕ → α) (cells : List (ℕ × ℕ)) (k : ℕ) (v : α)
    (hinit : init k ≠ v)
    (hcells : ∀ p ∈ cells, addr p.1 p.2 = k → src (srcIdx cols p.1 p.2) ≠ v) :
    cells.foldl (applyCell addr cols src) init k ≠ v := by
  induction cells generalizing init with
  | nil => exact hinit
  | cons a rest ih =>
    simp only [List.foldl_cons]
    refine ih (applyCell addr cols src init a) ?_ (fun p hp => hcells p (List.mem_cons_of_mem a hp))
    unfold applyCell
    by_cases h : k = addr a.1 a.2
    · simp only [if_pos h]
      exact hcells a (List.mem_cons_self ..) h.symm
    · simp only [if_neg h]
      exact hinit

/-! ## Valid tile partitions, clipped grids, and edge remainders -/

/-- `tiles` partitions `[0, rows) × [0, cols)` into pairwise-disjoint rectangles. -/
def IsPartition (rows cols : ℕ) (tiles : List Tile) : Prop :=
  (∀ t ∈ tiles, ∀ i j, t.contains i j → i < rows ∧ j < cols) ∧
  (∀ i j, i < rows → j < cols → ∃ t ∈ tiles, t.contains i j) ∧
  tiles.Pairwise (fun t₁ t₂ => ∀ i j, ¬ (t₁.contains i j ∧ t₂.contains i j))

/-- Any permutation (traversal order) of a partition is again a partition. -/
theorem IsPartition.perm {rows cols : ℕ} {tiles order : List Tile}
    (hp : IsPartition rows cols tiles) (hperm : tiles.Perm order) :
    IsPartition rows cols order := by
  refine ⟨?_, ?_, ?_⟩
  · intro t ht
    exact hp.1 t (hperm.mem_iff.mpr ht)
  · intro i j hi hj
    rcases hp.2.1 i j hi hj with ⟨t, ht, htc⟩
    exact ⟨t, hperm.mem_iff.mp ht, htc⟩
  · exact (hperm.pairwise_iff fun {_ _} h i j hc => h i j ⟨hc.2, hc.1⟩).mp hp.2.2

/-- Ceiling block count `⌈n / B⌉` for tile size `B > 0`. -/
def tileCount (n B : ℕ) : ℕ := (n + B - 1) / B

/-- Clipped `B × B` tile at block coordinates `(rb, cb)`. -/
def gridTile (rows cols B rb cb : ℕ) : Tile :=
  { r0 := rb * B
    r1 := min (rb * B + B) rows
    c0 := cb * B
    c1 := min (cb * B + B) cols }

/-- Clipped `B × B` grid of tiles covering `rows × cols` (including non-multiple tails). -/
def gridTiles (rows cols B : ℕ) : List Tile :=
  (List.range (tileCount rows B)).flatMap fun rb =>
    (List.range (tileCount cols B)).map fun cb =>
      gridTile rows cols B rb cb

private lemma div_lt_tileCount {i n B : ℕ} (hi : i < n) (hB : 0 < B) :
    i / B < tileCount n B := by
  unfold tileCount
  have hle : (i / B + 1) * B ≤ n + B - 1 := by
    have h1 : (i / B) * B ≤ i := Nat.div_mul_le_self i B
    have h2 : (i / B + 1) * B = (i / B) * B + B := by rw [Nat.add_mul, Nat.one_mul]
    omega
  have hdiv : i / B + 1 ≤ (n + B - 1) / B := by
    have := Nat.div_le_div_right (c := B) hle
    rwa [Nat.mul_div_cancel _ hB] at this
  omega

private lemma div_eq_of_bounds {i rb B : ℕ} (hB : 0 < B)
    (hlo : rb * B ≤ i) (hhi : i < rb * B + B) : i / B = rb := by
  have heq : i = B * rb + (i - rb * B) := by
    rw [Nat.mul_comm]
    omega
  rw [heq, Nat.mul_add_div hB, Nat.div_eq_of_lt (by omega), Nat.add_zero]

/-- For every size `(rows, cols)` and every `B > 0`, `gridTiles` is a disjoint partition. -/
theorem gridTiles_isPartition (rows cols B : ℕ) (hB : 0 < B) :
    IsPartition rows cols (gridTiles rows cols B) := by
  refine ⟨?_, ?_, ?_⟩
  · intro t ht i j hc
    simp only [gridTiles, List.mem_flatMap, List.mem_map, List.mem_range] at ht
    rcases ht with ⟨rb, _, cb, _, rfl⟩
    simp only [Tile.contains, gridTile] at hc
    omega
  · intro i j hi hj
    refine ⟨gridTile rows cols B (i / B) (j / B), ?_, ?_⟩
    · simp only [gridTiles, List.mem_flatMap, List.mem_map, List.mem_range]
      exact ⟨i / B, div_lt_tileCount hi hB, j / B, div_lt_tileCount hj hB, rfl⟩
    · simp only [Tile.contains, gridTile]
      have hri : (i / B) * B + i % B = i := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod i B
      have hci : (j / B) * B + j % B = j := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod j B
      have hrm : i % B < B := Nat.mod_lt i hB
      have hcm : j % B < B := Nat.mod_lt j hB
      omega
  · unfold gridTiles
    rw [List.pairwise_flatMap]
    refine ⟨fun rb _ => ?_, ?_⟩
    · rw [List.pairwise_map]
      refine List.pairwise_lt_range.imp ?_
      intro cb₁ cb₂ hlt i j ⟨hc₁, hc₂⟩
      simp only [Tile.contains, gridTile] at hc₁ hc₂
      have h1 : j / B = cb₁ := div_eq_of_bounds hB hc₁.2.2.1 (by omega)
      have h2 : j / B = cb₂ := div_eq_of_bounds hB hc₂.2.2.1 (by omega)
      omega
    · refine List.pairwise_lt_range.imp ?_
      intro rb₁ rb₂ hlt t₁ ht₁ t₂ ht₂ i j ⟨hc₁, hc₂⟩
      simp only [List.mem_map] at ht₁ ht₂
      rcases ht₁ with ⟨cb₁, _, rfl⟩
      rcases ht₂ with ⟨cb₂, _, rfl⟩
      simp only [Tile.contains, gridTile] at hc₁ hc₂
      have h1 : i / B = rb₁ := div_eq_of_bounds hB hc₁.1 (by omega)
      have h2 : i / B = rb₂ := div_eq_of_bounds hB hc₂.1 (by omega)
      omega

/-- Full interior `B × B` blocks (as used in `trueno::blis::transpose`). -/
def fullGridTiles (rows cols B : ℕ) : List Tile :=
  (List.range (rows / B)).flatMap fun rb =>
    (List.range (cols / B)).map fun cb =>
      { r0 := rb * B, r1 := rb * B + B, c0 := cb * B, c1 := cb * B + B }

/-- Right-edge remainder strip `[0, (rows / B) * B) × [(cols / B) * B, cols)`. -/
def rightRemTile (rows cols B : ℕ) : Tile :=
  { r0 := 0, r1 := (rows / B) * B, c0 := (cols / B) * B, c1 := cols }

/-- Bottom-edge remainder strip `[(rows / B) * B, rows) × [0, cols)`. -/
def bottomRemTile (rows cols B : ℕ) : Tile :=
  { r0 := (rows / B) * B, r1 := rows, c0 := 0, c1 := cols }

/-- Full `B × B` blocks plus right and bottom remainder strips (`trueno::blis::transpose`). -/
def edgeRemTiles (rows cols B : ℕ) : List Tile :=
  fullGridTiles rows cols B ++ [rightRemTile rows cols B, bottomRemTile rows cols B]

private lemma fullGridTiles_bounds {rows cols B : ℕ} {t : Tile}
    (ht : t ∈ fullGridTiles rows cols B) {i j : ℕ} (hc : t.contains i j) :
    i < (rows / B) * B ∧ j < (cols / B) * B := by
  simp only [fullGridTiles, List.mem_flatMap, List.mem_map, List.mem_range] at ht
  rcases ht with ⟨rb, hrb, cb, hcb, rfl⟩
  simp only [Tile.contains] at hc
  have hr : rb * B + B ≤ (rows / B) * B := by
    have : (rb + 1) * B ≤ (rows / B) * B := Nat.mul_le_mul_right B hrb
    rwa [Nat.add_mul, Nat.one_mul] at this
  have hcol : cb * B + B ≤ (cols / B) * B := by
    have : (cb + 1) * B ≤ (cols / B) * B := Nat.mul_le_mul_right B hcb
    rwa [Nat.add_mul, Nat.one_mul] at this
  omega

/-- For every size `(rows, cols)` and every `B > 0`, `edgeRemTiles` is a disjoint partition. -/
theorem edgeRemTiles_isPartition (rows cols B : ℕ) (hB : 0 < B) :
    IsPartition rows cols (edgeRemTiles rows cols B) := by
  have hrle : (rows / B) * B ≤ rows := Nat.div_mul_le_self rows B
  have hcle : (cols / B) * B ≤ cols := Nat.div_mul_le_self cols B
  refine ⟨?_, ?_, ?_⟩
  · intro t ht i j hc
    simp only [edgeRemTiles, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with hfull | rfl | rfl
    · have hb := fullGridTiles_bounds hfull hc
      omega
    · simp only [Tile.contains, rightRemTile] at hc; omega
    · simp only [Tile.contains, bottomRemTile] at hc; omega
  · intro i j hi hj
    by_cases hir : i < (rows / B) * B
    · by_cases hjc : j < (cols / B) * B
      · refine ⟨{ r0 := (i / B) * B, r1 := (i / B) * B + B,
                  c0 := (j / B) * B, c1 := (j / B) * B + B }, ?_, ?_⟩
        · simp only [edgeRemTiles, List.mem_append]
          left
          simp only [fullGridTiles, List.mem_flatMap, List.mem_map, List.mem_range]
          have hrb : i / B < rows / B := (Nat.div_lt_iff_lt_mul hB).mpr hir
          have hcb : j / B < cols / B := (Nat.div_lt_iff_lt_mul hB).mpr hjc
          exact ⟨i / B, hrb, j / B, hcb, rfl⟩
        · simp only [Tile.contains]
          have hri : (i / B) * B + i % B = i := by
            rw [Nat.mul_comm]; exact Nat.div_add_mod i B
          have hci : (j / B) * B + j % B = j := by
            rw [Nat.mul_comm]; exact Nat.div_add_mod j B
          have hrm : i % B < B := Nat.mod_lt i hB
          have hcm : j % B < B := Nat.mod_lt j hB
          omega
      · refine ⟨rightRemTile rows cols B, by simp [edgeRemTiles], ?_⟩
        simp only [Tile.contains, rightRemTile]; omega
    · refine ⟨bottomRemTile rows cols B, by simp [edgeRemTiles], ?_⟩
      simp only [Tile.contains, bottomRemTile]; omega
  · unfold edgeRemTiles
    rw [List.pairwise_append]
    refine ⟨?_, ?_, ?_⟩
    · unfold fullGridTiles
      rw [List.pairwise_flatMap]
      refine ⟨fun rb _ => ?_, ?_⟩
      · rw [List.pairwise_map]
        refine List.pairwise_lt_range.imp ?_
        intro cb₁ cb₂ hlt i j ⟨hc₁, hc₂⟩
        simp only [Tile.contains] at hc₁ hc₂
        have h1 : j / B = cb₁ := div_eq_of_bounds hB hc₁.2.2.1 hc₁.2.2.2
        have h2 : j / B = cb₂ := div_eq_of_bounds hB hc₂.2.2.1 hc₂.2.2.2
        omega
      · refine List.pairwise_lt_range.imp ?_
        intro rb₁ rb₂ hlt t₁ ht₁ t₂ ht₂ i j ⟨hc₁, hc₂⟩
        simp only [List.mem_map] at ht₁ ht₂
        rcases ht₁ with ⟨cb₁, _, rfl⟩
        rcases ht₂ with ⟨cb₂, _, rfl⟩
        simp only [Tile.contains] at hc₁ hc₂
        have h1 : i / B = rb₁ := div_eq_of_bounds hB hc₁.1 hc₁.2.1
        have h2 : i / B = rb₂ := div_eq_of_bounds hB hc₂.1 hc₂.2.1
        omega
    · simp only [List.pairwise_cons, List.mem_singleton, forall_eq, List.Pairwise.nil, and_true]
      refine ⟨fun i j ⟨hr, hb⟩ => ?_, by simp⟩
      simp only [Tile.contains, rightRemTile, bottomRemTile] at hr hb
      omega
    · intro t₁ ht₁ t₂ ht₂ i j ⟨hc₁, hc₂⟩
      have hb := fullGridTiles_bounds ht₁ hc₁
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ht₂
      rcases ht₂ with rfl | rfl
      · simp only [Tile.contains, rightRemTile] at hc₂; omega
      · simp only [Tile.contains, bottomRemTile] at hc₂; omega

/-! ## Bijective partition and disjoint destination slots -/

/-- Every valid coordinate `(i, j)` belongs to a unique tile in a partition. -/
theorem partition_unique_tile {rows cols : ℕ} {tiles : List Tile}
    (hp : IsPartition rows cols tiles) {i j : ℕ} (hi : i < rows) (hj : j < cols) :
    ∃! idx : Fin tiles.length, (tiles[idx.val]).contains i j := by
  rcases hp.2.1 i j hi hj with ⟨t, ht, htc⟩
  rcases List.mem_iff_getElem.mp ht with ⟨k, hk, rfl⟩
  refine ⟨⟨k, hk⟩, htc, ?_⟩
  intro ⟨m, hm⟩ hmc
  apply Fin.ext
  by_contra hne
  have hpw := List.pairwise_iff_getElem.mp hp.2.2
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · exact hpw m k hm hk hlt i j ⟨hmc, htc⟩
  · exact hpw k m hk hm hgt i j ⟨htc, hmc⟩

/-- Distinct tiles in a partition scatter to disjoint destination flat indices. -/
theorem partition_disjoint_dst {rows cols : ℕ} {tiles : List Tile}
    (hp : IsPartition rows cols tiles) (a b : Fin tiles.length) (hab : a ≠ b)
    {i₁ j₁ i₂ j₂ : ℕ} (h₁ : (tiles[a.val]).contains i₁ j₁)
    (h₂ : (tiles[b.val]).contains i₂ j₂) :
    dstIdx rows i₁ j₁ ≠ dstIdx rows i₂ j₂ := by
  intro heq
  have hb₁ := hp.1 tiles[a.val] (List.getElem_mem a.isLt) i₁ j₁ h₁
  have hb₂ := hp.1 tiles[b.val] (List.getElem_mem b.isLt) i₂ j₂ h₂
  rcases dstIdx_inj hb₁.1 hb₂.1 heq with ⟨rfl, rfl⟩
  have hpw := List.pairwise_iff_getElem.mp hp.2.2
  have hne : a.val ≠ b.val := fun h => hab (Fin.ext h)
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · exact hpw a.val b.val a.isLt b.isLt hlt i₁ j₁ ⟨h₁, h₂⟩
  · exact hpw b.val a.val b.isLt a.isLt hgt i₁ j₁ ⟨h₂, h₁⟩

private lemma partition_flatMap_nodup {rows cols : ℕ} {tiles : List Tile}
    (hp : IsPartition rows cols tiles) : (tiles.flatMap tileCells).Nodup := by
  rw [List.Nodup, List.pairwise_flatMap]
  refine ⟨fun t _ => nodup_tileCells t, ?_⟩
  refine hp.2.2.imp ?_
  intro t₁ t₂ hdisj p hp₁ q hp₂ heq
  subst heq
  exact hdisj p.1 p.2 ⟨mem_tileCells.mp hp₁, mem_tileCells.mp hp₂⟩

/-- Destination flat indices across all tiles form a permutation of `0 .. rows * cols - 1`. -/
theorem partition_dst_perm_range {rows cols : ℕ} {tiles : List Tile}
    (hp : IsPartition rows cols tiles) :
    ((tiles.flatMap tileCells).map fun p => dstIdx rows p.1 p.2).Perm
      (List.range (rows * cols)) := by
  have hnd₁ : ((tiles.flatMap tileCells).map fun p => dstIdx rows p.1 p.2).Nodup := by
    refine nodup_map_on (partition_flatMap_nodup hp) ?_
    intro p₁ hp₁ p₂ hp₂ heq
    rw [List.mem_flatMap] at hp₁ hp₂
    rcases hp₁ with ⟨t₁, ht₁, hc₁⟩
    rcases hp₂ with ⟨t₂, ht₂, hc₂⟩
    have hb₁ := hp.1 t₁ ht₁ p₁.1 p₁.2 (mem_tileCells.mp hc₁)
    have hb₂ := hp.1 t₂ ht₂ p₂.1 p₂.2 (mem_tileCells.mp hc₂)
    rcases dstIdx_inj hb₁.1 hb₂.1 heq with ⟨hi, hj⟩
    exact Prod.ext hi hj
  rw [List.perm_ext_iff_of_nodup hnd₁ List.nodup_range]
  intro k
  simp only [List.mem_map, List.mem_flatMap, List.mem_range]
  constructor
  · rintro ⟨p, ⟨t, ht, hc⟩, rfl⟩
    have hb := hp.1 t ht p.1 p.2 (mem_tileCells.mp hc)
    exact dstIdx_lt hb.1 hb.2
  · intro hk
    have heq := (flatFlipEquiv rows cols).apply_symm_apply ⟨k, hk⟩
    have hval : dstIdx rows ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.val
        ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.val = k :=
      congrArg Fin.val heq
    rcases hp.2.1 _ _ ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.isLt
        ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.isLt with ⟨t, ht, htc⟩
    exact ⟨(_, _), ⟨t, ht, mem_tileCells.mpr htc⟩, hval⟩

/-! ## Positive correctness, order independence, and tail ignorance -/

/-- **Main entry theorem**: under any disjoint tile partition of `rows × cols`,
    entry `(i, j)` lands at `j * rows + i` with value `src (i * cols + j)`. -/
theorem tiledFlip_entry {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (hp : IsPartition rows cols tiles) (src init : ℕ → α) (i j : ℕ)
    (hi : i < rows) (hj : j < cols) :
    tiledFlip rows cols tiles src init (j * rows + i) = src (i * cols + j) := by
  unfold tiledFlip
  rw [runTiles_eq_flatMap]
  rcases hp.2.1 i j hi hj with ⟨t, ht, htc⟩
  have hmem : (i, j) ∈ tiles.flatMap tileCells :=
    List.mem_flatMap.mpr ⟨t, ht, mem_tileCells.mpr htc⟩
  refine foldl_applyCell_hit (dstIdx rows) cols src init _ (i, j) (j * rows + i) hmem rfl ?_
  intro q hq hqaddr
  rw [List.mem_flatMap] at hq
  rcases hq with ⟨tq, htq, hqc⟩
  have hqb := hp.1 tq htq q.1 q.2 (mem_tileCells.mp hqc)
  rcases dstIdx_inj hqb.1 hi hqaddr with ⟨hqi, hqj⟩
  rw [hqi, hqj]

/-- Clipped `B × B` grid flip is correct for all sizes, all `B > 0`, and any block order. -/
theorem gridFlip_entry {α : Type} (rows cols B : ℕ) (hB : 0 < B) (order : List Tile)
    (hperm : (gridTiles rows cols B).Perm order) (src init : ℕ → α) (i j : ℕ)
    (hi : i < rows) (hj : j < cols) :
    tiledFlip rows cols order src init (j * rows + i) = src (i * cols + j) :=
  tiledFlip_entry rows cols order ((gridTiles_isPartition rows cols B hB).perm hperm)
    src init i j hi hj

/-- `trueno`-style full blocks + edge remainders is correct for all sizes, `B > 0`, any order. -/
theorem edgeRemFlip_entry {α : Type} (rows cols B : ℕ) (hB : 0 < B) (order : List Tile)
    (hperm : (edgeRemTiles rows cols B).Perm order) (src init : ℕ → α) (i j : ℕ)
    (hi : i < rows) (hj : j < cols) :
    tiledFlip rows cols order src init (j * rows + i) = src (i * cols + j) :=
  tiledFlip_entry rows cols order ((edgeRemTiles_isPartition rows cols B hB).perm hperm)
    src init i j hi hj

/-- Slots at or past `rows * cols` in the destination buffer are never modified. -/
theorem tiledFlip_preserves_beyond {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (hp : IsPartition rows cols tiles) (src init : ℕ → α) (k : ℕ)
    (hk : rows * cols ≤ k) :
    tiledFlip rows cols tiles src init k = init k := by
  unfold tiledFlip
  rw [runTiles_eq_flatMap]
  refine foldl_applyCell_unwritten (dstIdx rows) cols src init _ k ?_
  intro p hp_mem
  rw [List.mem_flatMap] at hp_mem
  rcases hp_mem with ⟨t, ht, hpc⟩
  have hb := hp.1 t ht p.1 p.2 (mem_tileCells.mp hpc)
  have hlt := dstIdx_lt hb.1 hb.2
  omega

/-- Any two tile partitions (different block sizes, edge splits, or traversal orders)
    produce bit-identical destination buffers at every index `k`. -/
theorem tiledFlip_partition_indep {α : Type} (rows cols : ℕ)
    (tiles₁ tiles₂ : List Tile) (hp₁ : IsPartition rows cols tiles₁)
    (hp₂ : IsPartition rows cols tiles₂) (src init : ℕ → α) (k : ℕ) :
    tiledFlip rows cols tiles₁ src init k = tiledFlip rows cols tiles₂ src init k := by
  by_cases hk : k < rows * cols
  · have heq := (flatFlipEquiv rows cols).apply_symm_apply ⟨k, hk⟩
    have hval : ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.val * rows +
        ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.val = k :=
      congrArg Fin.val heq
    rw [← hval]
    rw [tiledFlip_entry rows cols tiles₁ hp₁ src init _ _
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.isLt
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.isLt]
    rw [tiledFlip_entry rows cols tiles₂ hp₂ src init _ _
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.isLt
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.isLt]
  · rw [tiledFlip_preserves_beyond rows cols tiles₁ hp₁ src init k (by omega)]
    rw [tiledFlip_preserves_beyond rows cols tiles₂ hp₂ src init k (by omega)]

/-- Values past `rows * cols` in `src` are completely ignored by `tiledFlip`. -/
theorem tiledFlip_ignores_tail {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (hp : IsPartition rows cols tiles) (src₁ src₂ init : ℕ → α)
    (hagree : ∀ idx, idx < rows * cols → src₁ idx = src₂ idx) (k : ℕ) :
    tiledFlip rows cols tiles src₁ init k = tiledFlip rows cols tiles src₂ init k := by
  by_cases hk : k < rows * cols
  · have heq := (flatFlipEquiv rows cols).apply_symm_apply ⟨k, hk⟩
    have hval : ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.val * rows +
        ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.val = k :=
      congrArg Fin.val heq
    rw [← hval]
    rw [tiledFlip_entry rows cols tiles hp src₁ init _ _
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.isLt
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.isLt]
    rw [tiledFlip_entry rows cols tiles hp src₂ init _ _
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.isLt
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.isLt]
    exact hagree _ (srcIdx_lt ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).1.isLt
      ((flatFlipEquiv rows cols).symm ⟨k, hk⟩).2.isLt)
  · rw [tiledFlip_preserves_beyond rows cols tiles hp src₁ init k (by omega)]
    rw [tiledFlip_preserves_beyond rows cols tiles hp src₂ init k (by omega)]

/-- Involution: flipping `(rows, cols)` then `(cols, rows)` restores every matrix entry. -/
theorem tiledFlip_involution {α : Type} (rows cols : ℕ)
    (tiles₁ tiles₂ : List Tile) (hp₁ : IsPartition rows cols tiles₁)
    (hp₂ : IsPartition cols rows tiles₂) (src init₁ init₂ : ℕ → α) (i j : ℕ)
    (hi : i < rows) (hj : j < cols) :
    tiledFlip cols rows tiles₂ (tiledFlip rows cols tiles₁ src init₁) init₂ (i * cols + j) =
      src (i * cols + j) := by
  rw [tiledFlip_entry cols rows tiles₂ hp₂ _ init₂ j i hj hi]
  exact tiledFlip_entry rows cols tiles₁ hp₁ src init₁ i j hi hj

/-- Length of `tiledFlipBuf` is always `rows * cols`. -/
theorem tiledFlipBuf_length {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (src : List α) (dflt : α) :
    (tiledFlipBuf rows cols tiles src dflt).length = rows * cols := by
  simp [tiledFlipBuf]

/-- Entry correctness of the list-level buffer flip `tiledFlipBuf`. -/
theorem tiledFlipBuf_entry {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (hp : IsPartition rows cols tiles) (src : List α) (dflt : α) (i j : ℕ)
    (hi : i < rows) (hj : j < cols) :
    (tiledFlipBuf rows cols tiles src dflt).getD (j * rows + i) dflt =
      src.getD (i * cols + j) dflt := by
  have hlt : j * rows + i < rows * cols := dstIdx_lt hi hj
  unfold tiledFlipBuf
  rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn, dif_pos hlt, Option.getD_some]
  exact tiledFlip_entry rows cols tiles hp (fun idx => src.getD idx dflt) (fun _ => dflt) i j hi hj

/-- Appending any trailing values past `rows * cols` does not change `tiledFlipBuf`. -/
theorem tiledFlipBuf_ignores_tail {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (hp : IsPartition rows cols tiles) (src extra : List α) (dflt : α)
    (hlen : rows * cols ≤ src.length) :
    tiledFlipBuf rows cols tiles (src ++ extra) dflt =
      tiledFlipBuf rows cols tiles src dflt := by
  unfold tiledFlipBuf
  apply List.ext_getElem
  · simp
  · intro k hk₁ _
    simp only [List.length_ofFn] at hk₁
    simp only [List.getElem_ofFn]
    refine tiledFlip_ignores_tail rows cols tiles hp _ _ _ ?_ k
    intro idx hidx
    have hidx' : idx < src.length := Nat.lt_of_lt_of_le hidx hlen
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_append_left hidx']

/-! ## Concrete witnesses -/

/-- Concrete witness matching all 8 rows of `contracts/fixtures/matmul-tiled-flip-cases.tsv`
    across `gridTiles`, `gridTiles.reverse`, and `edgeRemTiles`, including empty boundaries,
    non-multiple row/column tails, and trailing values past `rows * cols` ignored. -/
example :
    tiledFlipBuf 0 3 (gridTiles 0 3 2) [7, 8, 9] 0 = [] ∧
    tiledFlipBuf 3 0 (gridTiles 3 0 2) [7, 8, 9] 0 = [] ∧
    tiledFlipBuf 1 1 (gridTiles 1 1 8) [42, 99] 0 = [42] ∧
    tiledFlipBuf 2 3 (gridTiles 2 3 2) [1, 2, 3, 4, 5, 6] 0 = [1, 4, 2, 5, 3, 6] ∧
    tiledFlipBuf 2 3 (gridTiles 2 3 2).reverse [1, 2, 3, 4, 5, 6] 0 = [1, 4, 2, 5, 3, 6] ∧
    tiledFlipBuf 2 3 (edgeRemTiles 2 3 2) [1, 2, 3, 4, 5, 6] 0 = [1, 4, 2, 5, 3, 6] ∧
    tiledFlipBuf 2 3 (edgeRemTiles 2 3 2).reverse [1, 2, 3, 4, 5, 6] 0 = [1, 4, 2, 5, 3, 6] ∧
    tiledFlipBuf 3 2 (gridTiles 3 2 2) [1, 2, 3, 4, 5, 6] 0 = [1, 3, 5, 2, 4, 6] ∧
    tiledFlipBuf 2 3 (gridTiles 2 3 2) [1, 2, 3, 4, 5, 6, 99] 0 = [1, 4, 2, 5, 3, 6] ∧
    tiledFlipBuf 3 5 (gridTiles 3 5 2)
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] 0 =
      [1, 6, 11, 2, 7, 12, 3, 8, 13, 4, 9, 14, 5, 10, 15] ∧
    tiledFlipBuf 3 5 (edgeRemTiles 3 5 2)
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] 0 =
      [1, 6, 11, 2, 7, 12, 3, 8, 13, 4, 9, 14, 5, 10, 15] ∧
    tiledFlipBuf 1 4 (gridTiles 1 4 2) [10, 20, 30, 40, 999] 0 = [10, 20, 30, 40] := by
  decide

/-- Real-valued concrete witness meeting all hypotheses of `gridFlip_entry` on a
    non-multiple `2 × 3` matrix with `B = 2` and reversed tile traversal order. -/
example :
    tiledFlip 2 3 (gridTiles 2 3 2).reverse (fun k : ℕ => (k : ℝ) + 1) (fun _ => (0 : ℝ))
      (2 * 2 + 1) = (5 : ℝ) + 1 := by
  have h := gridFlip_entry 2 3 2 (by decide) (gridTiles 2 3 2).reverse
    (List.reverse_perm _).symm (fun k : ℕ => (k : ℝ) + 1) (fun _ => (0 : ℝ))
    1 2 (by decide) (by decide)
  simpa using h

/-! ## Planted-fault falsifications

Each theorem below proves that the main universal entry statement is FALSE (`¬ ...`)
under the corresponding planted fault for every block size `B > 0` (or `B > 1` for
dropped non-multiple remainders).
-/

/-- Planted fault 1a: rows and columns swapped in target (`i * cols + j` instead of
    `j * rows + i`). -/
def faultSwappedTarget {α : Type} (cols : ℕ) (tiles : List Tile)
    (src init : ℕ → α) : ℕ → α :=
  runTiles (fun i j => i * cols + j) cols src init tiles

/-- Planted fault 1b: coordinates swapped with target stride `rows` (`i * rows + j`). -/
def faultSwappedCoords {α : Type} (rows cols : ℕ) (tiles : List Tile)
    (src init : ℕ → α) : ℕ → α :=
  runTiles (fun i j => i * rows + j) cols src init tiles

/-- Planted fault 2: wrong destination stride (`j * cols + i` instead of `j * rows + i`). -/
def faultWrongStride {α : Type} (cols : ℕ) (tiles : List Tile)
    (src init : ℕ → α) : ℕ → α :=
  runTiles (fun i j => j * cols + i) cols src init tiles

/-- Fault 1a falsifies the main entry statement for every tile size `B > 0`. -/
theorem fault_swapped_target_falsifies (B : ℕ) (hB : 0 < B) :
    ¬ (∀ (rows cols : ℕ) (order : List Tile),
        (gridTiles rows cols B).Perm order →
        ∀ (src init : ℕ → ℕ) (i j : ℕ), i < rows → j < cols →
          faultSwappedTarget cols order src init (j * rows + i) = src (i * cols + j)) := by
  intro h
  have hbad := h 2 3 (gridTiles 2 3 B) (List.Perm.refl _) (fun k => k) (fun _ => 0)
    0 1 (by decide) (by decide)
  have hne : faultSwappedTarget 3 (gridTiles 2 3 B) (fun k => k) (fun _ => 0) (1 * 2 + 0) ≠
      (0 * 3 + 1) := by
    unfold faultSwappedTarget
    rw [runTiles_eq_flatMap]
    refine foldl_applyCell_ne (fun i j => i * 3 + j) 3 (fun k => k) (fun _ => 0) _ 2 1
      (by decide) ?_
    intro p hp haddr
    rw [List.mem_flatMap] at hp
    rcases hp with ⟨t, ht, hpc⟩
    have hb := (gridTiles_isPartition 2 3 B hB).1 t ht p.1 p.2 (mem_tileCells.mp hpc)
    dsimp only [srcIdx] at haddr ⊢
    omega
  exact hne hbad

/-- Fault 1b (`i * rows + j`) also falsifies the main entry statement for every `B > 0`. -/
theorem fault_swapped_coords_falsifies (B : ℕ) (hB : 0 < B) :
    ¬ (∀ (rows cols : ℕ) (order : List Tile),
        (gridTiles rows cols B).Perm order →
        ∀ (src init : ℕ → ℕ) (i j : ℕ), i < rows → j < cols →
          faultSwappedCoords rows cols order src init (j * rows + i) = src (i * cols + j)) := by
  intro h
  have hbad := h 2 3 (gridTiles 2 3 B) (List.Perm.refl _) (fun k => k) (fun _ => 0)
    0 1 (by decide) (by decide)
  have hne : faultSwappedCoords 2 3 (gridTiles 2 3 B) (fun k => k) (fun _ => 0) (1 * 2 + 0) ≠
      (0 * 3 + 1) := by
    unfold faultSwappedCoords
    rw [runTiles_eq_flatMap]
    refine foldl_applyCell_ne (fun i j => i * 2 + j) 3 (fun k => k) (fun _ => 0) _ 2 1
      (by decide) ?_
    intro p hp haddr
    rw [List.mem_flatMap] at hp
    rcases hp with ⟨t, ht, hpc⟩
    have hb := (gridTiles_isPartition 2 3 B hB).1 t ht p.1 p.2 (mem_tileCells.mp hpc)
    dsimp only [srcIdx] at haddr ⊢
    omega
  exact hne hbad

/-- Fault 2 (wrong stride `j * cols + i`) falsifies the main statement for every `B > 0`. -/
theorem fault_wrong_stride_falsifies (B : ℕ) (hB : 0 < B) :
    ¬ (∀ (rows cols : ℕ) (order : List Tile),
        (gridTiles rows cols B).Perm order →
        ∀ (src init : ℕ → ℕ) (i j : ℕ), i < rows → j < cols →
          faultWrongStride cols order src init (j * rows + i) = src (i * cols + j)) := by
  intro h
  have hbad := h 2 3 (gridTiles 2 3 B) (List.Perm.refl _) (fun k => k) (fun _ => 0)
    1 1 (by decide) (by decide)
  have hne : faultWrongStride 3 (gridTiles 2 3 B) (fun k => k) (fun _ => 0) (1 * 2 + 1) ≠
      (1 * 3 + 1) := by
    unfold faultWrongStride
    rw [runTiles_eq_flatMap]
    refine foldl_applyCell_ne (fun i j => j * 3 + i) 3 (fun k => k) (fun _ => 0) _ 3 4
      (by decide) ?_
    intro p hp haddr
    rw [List.mem_flatMap] at hp
    rcases hp with ⟨t, ht, hpc⟩
    have hb := (gridTiles_isPartition 2 3 B hB).1 t ht p.1 p.2 (mem_tileCells.mp hpc)
    dsimp only [srcIdx] at haddr ⊢
    omega
  exact hne hbad

/-- Fault 3a (last column left out) falsifies the main entry statement for every `B > 0`. -/
theorem fault_drop_last_col_falsifies (B : ℕ) (hB : 0 < B) :
    ¬ (∀ (rows cols : ℕ) (order : List Tile),
        (gridTiles rows (cols - 1) B).Perm order →
        ∀ (src init : ℕ → ℕ) (i j : ℕ), i < rows → j < cols →
          tiledFlip rows cols order src init (j * rows + i) = src (i * cols + j)) := by
  intro h
  have hbad := h 2 3 (gridTiles 2 2 B) (List.Perm.refl _) (fun _ => 1) (fun _ => 0)
    0 2 (by decide) (by decide)
  have hne : tiledFlip 2 3 (gridTiles 2 2 B) (fun _ => 1) (fun _ => 0) (2 * 2 + 0) ≠ 1 := by
    unfold tiledFlip
    rw [runTiles_eq_flatMap]
    refine foldl_applyCell_ne (dstIdx 2) 3 (fun _ => 1) (fun _ => 0) _ 4 1 (by decide) ?_
    intro p hp haddr
    rw [List.mem_flatMap] at hp
    rcases hp with ⟨t, ht, hpc⟩
    have hb := (gridTiles_isPartition 2 2 B hB).1 t ht p.1 p.2 (mem_tileCells.mp hpc)
    simp only [dstIdx] at haddr
    omega
  exact hne hbad

/-- Fault 3b (last row left out) falsifies the main entry statement for every `B > 0`. -/
theorem fault_drop_last_row_falsifies (B : ℕ) (hB : 0 < B) :
    ¬ (∀ (rows cols : ℕ) (order : List Tile),
        (gridTiles (rows - 1) cols B).Perm order →
        ∀ (src init : ℕ → ℕ) (i j : ℕ), i < rows → j < cols →
          tiledFlip rows cols order src init (j * rows + i) = src (i * cols + j)) := by
  intro h
  have hbad := h 2 3 (gridTiles 1 3 B) (List.Perm.refl _) (fun _ => 1) (fun _ => 0)
    1 0 (by decide) (by decide)
  have hne : tiledFlip 2 3 (gridTiles 1 3 B) (fun _ => 1) (fun _ => 0) (0 * 2 + 1) ≠ 1 := by
    unfold tiledFlip
    rw [runTiles_eq_flatMap]
    refine foldl_applyCell_ne (dstIdx 2) 3 (fun _ => 1) (fun _ => 0) _ 1 1 (by decide) ?_
    intro p hp haddr
    rw [List.mem_flatMap] at hp
    rcases hp with ⟨t, ht, hpc⟩
    have hb := (gridTiles_isPartition 1 3 B hB).1 t ht p.1 p.2 (mem_tileCells.mp hpc)
    simp only [dstIdx] at haddr
    omega
  exact hne hbad

/-- Fault 3c (non-multiple edge remainder dropped) falsifies the main statement for `B > 1`. -/
theorem fault_drop_remainder_falsifies (B : ℕ) (hB : 1 < B) :
    ¬ (∀ (rows cols : ℕ) (order : List Tile),
        (fullGridTiles rows cols B).Perm order →
        ∀ (src init : ℕ → ℕ) (i j : ℕ), i < rows → j < cols →
          tiledFlip rows cols order src init (j * rows + i) = src (i * cols + j)) := by
  intro h
  have hpos : 0 < B := Nat.lt_trans Nat.zero_lt_one hB
  have hbad := h B (B + 1) (fullGridTiles B (B + 1) B) (List.Perm.refl _)
    (fun _ => 1) (fun _ => 0) 0 B hpos (Nat.lt_succ_self B)
  have hne : tiledFlip B (B + 1) (fullGridTiles B (B + 1) B) (fun _ => 1) (fun _ => 0)
      (B * B + 0) ≠ 1 := by
    unfold tiledFlip
    rw [runTiles_eq_flatMap]
    refine foldl_applyCell_ne (dstIdx B) (B + 1) (fun _ => 1) (fun _ => 0) _ (B * B) 1
      Nat.zero_ne_one ?_
    intro p hp haddr
    rw [List.mem_flatMap] at hp
    rcases hp with ⟨t, ht, hpc⟩
    have hb := fullGridTiles_bounds ht (mem_tileCells.mp hpc)
    have hdiv₁ : B / B = 1 := Nat.div_self hpos
    have hdiv₂ : (B + 1) / B = 1 := by
      have : (B + 1) / B = (B * 1 + 1) / B := by rw [Nat.mul_one]
      rw [this, Nat.mul_add_div hpos, Nat.div_eq_of_lt hB, Nat.add_zero]
    rw [hdiv₁, Nat.one_mul] at hb
    rw [hdiv₂, Nat.one_mul] at hb
    have hlt : dstIdx B p.1 p.2 < B * B := dstIdx_lt hb.1 hb.2
    omega
  exact hne hbad

end ProvableContracts.MatMulTiledFlip
