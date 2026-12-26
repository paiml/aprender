import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Nat.ModEq
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The rows of a parallel matrix product, shared among threads

`HeijunkaScheduler::partition_m(m, mc)` (`crates/aprender-compute/src/blis/parallel.rs`) cuts `m`
rows into blocks of `mc` and gives each of `T` threads a run of whole blocks: `n / T` blocks, and
one more for the first `n % T` threads, where `n = ⌈m / mc⌉`. `gemm_blis_parallel` writes one part of
`C` per thread through a raw pointer, so the parts must not overlap; and it takes as long as its
longest part.

Proved: the parts cover every row exactly once (`one_part_per_row`), they start on multiples of
`mc`, and no other split into whole blocks has a shorter longest part (`longest_le`, `best`). The
change is the block: one tile of 8 rows instead of 128 rows. For 200 rows on 4 threads the longest
part falls from 128 to 56 (`two_hundred_rows`).
-/

namespace ProvableContracts.MatMul.RowPartition

/-- Number of blocks: `(m + mc - 1) / mc`. -/
def blocks (mc m : ℕ) : ℕ := (m + mc - 1) / mc

/-- Blocks of thread `t`. -/
def share (n T t : ℕ) : ℕ := n / T + if t < n % T then 1 else 0

/-- `start_block` when the loop reaches thread `t`. -/
def startBlock (n T : ℕ) : ℕ → ℕ
  | 0 => 0
  | t + 1 => startBlock n T t + share n T t

/-- First row of thread `t`, and the row after its last one. -/
def lo (mc m T t : ℕ) : ℕ := startBlock (blocks mc m) T t * mc
def hi (mc m T t : ℕ) : ℕ := min (startBlock (blocks mc m) T (t + 1) * mc) m

theorem startBlock_eq (n T t : ℕ) : startBlock n T t = t * (n / T) + min t (n % T) := by
  induction t with
  | zero => simp [startBlock]
  | succ t ih =>
    have h : (t + 1) * (n / T) = t * (n / T) + n / T := by ring
    rw [startBlock, ih, share, h]
    split_ifs <;> omega

theorem startBlock_mono (n T : ℕ) : Monotone (startBlock n T) :=
  monotone_nat_of_le_succ fun t => by rw [startBlock]; omega

/-- The threads together get all blocks. -/
theorem startBlock_last {T : ℕ} (hT : 0 < T) (n : ℕ) : startBlock n T T = n := by
  have h1 := Nat.mod_lt n hT
  have h2 := Nat.div_add_mod n T
  rw [startBlock_eq, min_eq_right h1.le]
  exact h2

theorem le_blocks_mul {mc : ℕ} (hmc : 0 < mc) (m : ℕ) : m ≤ blocks mc m * mc := by
  have h := Nat.div_add_mod (m + mc - 1) mc
  have hm := Nat.mod_lt (m + mc - 1) hmc
  have hc : blocks mc m * mc = mc * ((m + mc - 1) / mc) := Nat.mul_comm _ _
  omega

-- Status: proved
/-- **Every row is computed by exactly one thread.** -/
theorem one_part_per_row {mc T : ℕ} (hmc : 0 < mc) (hT : 0 < T) (m : ℕ) {i : ℕ} (hi' : i < m) :
    ∃! t, t < T ∧ lo mc m T t ≤ i ∧ i < hi mc m T t := by
  have hall : i < startBlock (blocks mc m) T T * mc := by
    rw [startBlock_last hT]; exact lt_of_lt_of_le hi' (le_blocks_mul hmc m)
  have hex : ∃ t, i < startBlock (blocks mc m) T (t + 1) * mc :=
    ⟨T - 1, by rwa [Nat.sub_add_cancel hT]⟩
  classical
  refine ⟨Nat.find hex, ⟨?_, ?_, ?_⟩, ?_⟩
  · have : Nat.find hex ≤ T - 1 := Nat.find_min' hex (by rwa [Nat.sub_add_cancel hT])
    omega
  · unfold lo
    rcases hf : Nat.find hex with _ | t
    · simp [startBlock]
    · exact not_lt.mp (Nat.find_min hex (by omega))
  · exact lt_min (Nat.find_spec hex) hi'
  · rintro t ⟨_, h1, h2⟩
    have h2' : i < startBlock (blocks mc m) T (t + 1) * mc := (lt_min_iff.mp h2).1
    refine le_antisymm (not_lt.mp fun hlt => ?_) (Nat.find_min' hex h2')
    have h3 : startBlock (blocks mc m) T (Nat.find hex + 1) * mc ≤ lo mc m T t :=
      Nat.mul_le_mul_right mc (startBlock_mono _ _ hlt)
    exact absurd (lt_of_lt_of_le (Nat.find_spec hex) (le_trans h3 h1)) (lt_irrefl _)

-- Status: proved
/-- **Parts start on a block.** With the block a multiple of the tile height `mr`, only the last
part of all can have a short tile, as in the product without threads. -/
theorem part_starts_on_tile {mr mc : ℕ} (h : mr ∣ mc) (m T t : ℕ) : mr ∣ lo mc m T t :=
  Dvd.dvd.mul_left h _

theorem share_le {T : ℕ} (hT : 0 < T) (n t : ℕ) : share n T t ≤ (n + T - 1) / T := by
  have h1 := Nat.div_add_mod n T
  rw [Nat.le_div_iff_mul_le hT, share, Nat.mul_comm]
  split_ifs with h
  · have : T * (n / T + 1) = T * (n / T) + T := by ring
    omega
  · rw [Nat.add_zero]
    omega

-- Status: proved
/-- **The longest part** has at most `⌈⌈m / mc⌉ / T⌉` blocks. -/
theorem longest_le {T : ℕ} (hT : 0 < T) (mc m t : ℕ) :
    hi mc m T t - lo mc m T t ≤ (blocks mc m + T - 1) / T * mc := by
  have h1 : hi mc m T t ≤ startBlock (blocks mc m) T (t + 1) * mc := min_le_left _ _
  have h2 : startBlock (blocks mc m) T (t + 1) * mc =
      lo mc m T t + share (blocks mc m) T t * mc := by rw [startBlock, Nat.add_mul, lo]
  have h3 := Nat.mul_le_mul_right mc (share_le hT (blocks mc m) t)
  omega

-- Status: proved
/-- **No split does better.** However `n` blocks are shared among `T` threads, one of them gets at
least `⌈n / T⌉`. -/
theorem best {T : ℕ} (hT : 0 < T) (n : ℕ) (other : ℕ → ℕ)
    (hall : n ≤ ∑ t ∈ Finset.range T, other t) : ∃ t < T, (n + T - 1) / T ≤ other t := by
  by_contra hno
  push_neg at hno
  have hle : ∑ t ∈ Finset.range T, (other t + 1) ≤ T * ((n + T - 1) / T) := by
    calc ∑ t ∈ Finset.range T, (other t + 1)
        ≤ ∑ _t ∈ Finset.range T, (n + T - 1) / T :=
          Finset.sum_le_sum fun t ht => hno t (Finset.mem_range.mp ht)
      _ = T * ((n + T - 1) / T) := by simp
  rw [Finset.sum_add_distrib, ← Finset.card_eq_sum_ones, Finset.card_range] at hle
  have := Nat.mul_div_le (n + T - 1) T
  omega

/-- 200 rows on 4 threads: 128 and 72 rows with blocks of 128, and two threads without work;
56, 48, 48 and 48 rows with blocks of 8. -/
theorem two_hundred_rows :
    (List.range 4).map (fun t => hi 128 200 4 t - lo 128 200 4 t) = [128, 72, 0, 0] ∧
      (List.range 4).map (fun t => hi 8 200 4 t - lo 8 200 4 t) = [56, 48, 48, 48] := by
  decide

end ProvableContracts.MatMul.RowPartition
