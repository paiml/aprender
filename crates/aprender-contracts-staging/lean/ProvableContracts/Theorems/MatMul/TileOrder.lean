import Mathlib.Data.List.Basic
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.List.Nodup

/-!
# Matrix product by tiles: the order of the tiles and the packed panel

`gemm_small_strided_avx2` (`crates/aprender-compute/src/blis/compute.rs`) updates `C` in tiles of
`8` rows by `6` columns. It used to walk the tile columns outside and the tile rows inside, and
gathered the 8 rows of `A` again for every tile. Now it walks the tile rows outside and gathers
each 8-row panel once.

Two things make that the same computation, bit for bit:

* a tile reads `A`, `B` and its own cells of `C` only, so the tiles may run in any order
  (`run_perm`), and
* the panel holds the value `A[ir + i, p]` where the kernel looks for it (`panel_read`).

Nothing is assumed about the numbers: `α` is any type and the update of a cell any function, so the
statements hold for rounded floats.
-/

namespace ProvableContracts.MatMul.TileOrder

variable {α : Type*}

/-- Run the tile in tile row `t.1` and tile column `t.2`: every cell of `C` that lies in it is
replaced by `f i j` of its old value. `f i j` is the whole loop over `p` for that cell. -/
def tile (mr nr : ℕ) (f : ℕ → ℕ → α → α) (c : ℕ → ℕ → α) (t : ℕ × ℕ) : ℕ → ℕ → α :=
  fun i j => if (i / mr, j / nr) = t then f i j (c i j) else c i j

/-- Run a list of tiles, the first one first. -/
def run (mr nr : ℕ) (f : ℕ → ℕ → α → α) (c : ℕ → ℕ → α) (ts : List (ℕ × ℕ)) : ℕ → ℕ → α :=
  ts.foldl (tile mr nr f) c

-- Status: proved
/-- **What a schedule computes.** If no tile runs twice, a cell is updated once when its tile is in
the list, and keeps its value otherwise. -/
theorem run_cell (mr nr : ℕ) (f : ℕ → ℕ → α → α) (ts : List (ℕ × ℕ)) (hd : ts.Nodup)
    (c : ℕ → ℕ → α) (i j : ℕ) :
    run mr nr f c ts i j = if (i / mr, j / nr) ∈ ts then f i j (c i j) else c i j := by
  induction ts generalizing c with
  | nil => simp [run]
  | cons t ts ih =>
    obtain ⟨hnot, hd'⟩ := List.nodup_cons.mp hd
    have hrun : run mr nr f c (t :: ts) = run mr nr f (tile mr nr f c t) ts := rfl
    rw [hrun, ih hd']
    by_cases ht : (i / mr, j / nr) = t
    · subst ht
      simp [tile, hnot]
    · simp [tile, ht]

-- Status: proved
/-- **The order does not matter.** Any two schedules with the same tiles give the same `C`. -/
theorem run_perm (mr nr : ℕ) (f : ℕ → ℕ → α → α) (c : ℕ → ℕ → α) {ts us : List (ℕ × ℕ)}
    (h : ts.Perm us) (hd : ts.Nodup) : run mr nr f c ts = run mr nr f c us := by
  funext i j
  rw [run_cell mr nr f ts hd, run_cell mr nr f us (h.nodup_iff.mp hd)]
  simp only [h.mem_iff]

/-- Tile rows outside, tile columns inside: the loops of today. -/
def rowsFirst (M N : ℕ) : List (ℕ × ℕ) :=
  (List.range M).flatMap fun ir => (List.range N).map fun jr => (ir, jr)

/-- Tile columns outside, tile rows inside: the loops of before. -/
def colsFirst (M N : ℕ) : List (ℕ × ℕ) :=
  (List.range N).flatMap fun jr => (List.range M).map fun ir => (ir, jr)

theorem mem_rowsFirst {M N : ℕ} {t : ℕ × ℕ} : t ∈ rowsFirst M N ↔ t.1 < M ∧ t.2 < N := by
  obtain ⟨a, b⟩ := t
  simp [rowsFirst]

theorem mem_colsFirst {M N : ℕ} {t : ℕ × ℕ} : t ∈ colsFirst M N ↔ t.1 < M ∧ t.2 < N := by
  obtain ⟨a, b⟩ := t
  simp [colsFirst, and_comm]

theorem nodup_rowsFirst (M N : ℕ) : (rowsFirst M N).Nodup := by
  refine List.nodup_flatMap.mpr ⟨fun ir _ => ?_, ?_⟩
  · exact List.nodup_range.map fun a b h => (Prod.mk.inj h).2
  · refine List.nodup_range.imp fun {a b} hab => ?_
    intro t h1 h2
    simp only [List.mem_map] at h1 h2
    obtain ⟨_, _, rfl⟩ := h1
    obtain ⟨_, _, h⟩ := h2
    exact hab (Prod.mk.inj h).1.symm

theorem nodup_colsFirst (M N : ℕ) : (colsFirst M N).Nodup := by
  refine List.nodup_flatMap.mpr ⟨fun jr _ => ?_, ?_⟩
  · exact List.nodup_range.map fun a b h => (Prod.mk.inj h).1
  · refine List.nodup_range.imp fun {a b} hab => ?_
    intro t h1 h2
    simp only [List.mem_map] at h1 h2
    obtain ⟨_, _, rfl⟩ := h1
    obtain ⟨_, _, h⟩ := h2
    exact hab (Prod.mk.inj h).2.symm

-- Status: proved
/-- **The loops may be swapped.** Both nestings compute the same `C`, and every cell of an
`m × n` matrix with `m ≤ M * mr` and `n ≤ N * nr` is updated exactly once. -/
theorem swap_loops (mr nr M N : ℕ) (f : ℕ → ℕ → α → α) (c : ℕ → ℕ → α) :
    run mr nr f c (rowsFirst M N) = run mr nr f c (colsFirst M N) := by
  refine run_perm mr nr f c ?_ (nodup_rowsFirst M N)
  exact (List.perm_ext_iff_of_nodup (nodup_rowsFirst M N) (nodup_colsFirst M N)).mpr fun t => by
    rw [mem_rowsFirst, mem_colsFirst]

theorem every_cell_once {mr nr M N : ℕ} (hmr : 0 < mr) (hnr : 0 < nr) (f : ℕ → ℕ → α → α)
    (c : ℕ → ℕ → α) {i j : ℕ} (hi : i < M * mr) (hj : j < N * nr) :
    run mr nr f c (rowsFirst M N) i j = f i j (c i j) := by
  rw [run_cell mr nr f _ (nodup_rowsFirst M N), if_pos]
  exact mem_rowsFirst.mpr
    ⟨(Nat.div_lt_iff_lt_mul hmr).mpr hi, (Nat.div_lt_iff_lt_mul hnr).mpr hj⟩

/-- The packed panel of the rows `ir … ir + mr - 1`: step `p` starts at `p * mr`, lane `i` holds row
`ir + i`, and a lane past the last row of `A` holds `zero`. -/
def panel (mr k m : ℕ) (zero : α) (a : ℕ → α) (ir q : ℕ) : α :=
  if ir + q % mr < m then a ((ir + q % mr) * k + q / mr) else zero

-- Status: proved
/-- **The panel holds what the kernel loads.** Lane `i` of step `p` is `A[(ir + i) * k + p]` for
every row of the matrix, so one gather per panel serves every tile column. -/
theorem panel_read {mr k m : ℕ} (zero : α) (a : ℕ → α) (ir p i : ℕ) (hi : i < mr)
    (hm : ir + i < m) : panel mr k m zero a ir (p * mr + i) = a ((ir + i) * k + p) := by
  have h1 : (p * mr + i) % mr = i := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
  have h2 : (p * mr + i) / mr = p := by
    rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hi, Nat.add_zero]
  simp only [panel, h1, h2, if_pos hm]

/-- Running a tile twice is not the same as once: without `Nodup` the claim is false. -/
theorem twice_differs :
    run 8 6 (fun _ _ x => x + 1) (fun _ _ => 0) [(0, 0), (0, 0)] 0 0 = 2 ∧
      run 8 6 (fun _ _ x => x + 1) (fun _ _ => 0) [(0, 0)] 0 0 = 1 := by
  decide

end ProvableContracts.MatMul.TileOrder
