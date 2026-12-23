import Mathlib.Data.Finset.Range
import Mathlib.Data.Finset.Card

/-!
# SpecAugment mask start positions

Models the finite set of mask start positions in
`crates/aprender-core/src/regularization/specaugment.rs` (`draw_freq_mask` and `draw_time_mask`).

For an axis of `n` bins (or time steps) and a drawn mask width `f`, the repaired code draws the
start `s` from `0..=n - f`, whereas the old code drew `s` from `0..(n.saturating_sub(f)).max(1)`
(end excluded). A mask starting at `s` covers the bins `s ≤ bin < s + f`. Choosing the start
range and the half-open mask interval `[s, s + f)` is a design choice of the augmentation code,
not a derivative or analytic identity.

Everything here is pure finite counting over `ℕ`. Nothing is proved about PRNG uniformity, and
we do not claim that all bins are covered equally often: for `f > 1` interior bins have more
covering starts than boundary bins.
-/

namespace ProvableContracts.Autograd

/-- The new set of allowed mask start indices `0..=n - f` for `n` bins and mask width `f`.
Choosing the closed range up to `n - f` is a design choice of `draw_freq_mask` and
`draw_time_mask`, not a derivative. -/
def specAugmentStartsNew (n f : ℕ) : Finset ℕ :=
  Finset.range (n - f + 1)

/-- The old set of mask start indices `0..max(n - f, 1)` (end excluded) for `n` bins and width
`f`. Choosing this half-open range was a bug in the old code, not a derivative. -/
def specAugmentStartsOld (n f : ℕ) : Finset ℕ :=
  Finset.range (max (n - f) 1)

/-- The subset of `starts` whose mask `[s, s + f)` covers `bin` (that is, `s ≤ bin < s + f`).
Using a half-open interval of width `f` is a choice of the masking loop, not a derivative. -/
def specAugmentCovering (starts : Finset ℕ) (f bin : ℕ) : Finset ℕ :=
  starts.filter (fun s => s ≤ bin ∧ bin < s + f)

/-- Under the new start range, bin `0` is covered by exactly one start (`s = 0`).
`hf` says the mask has positive width (`0 < f`) and `hfn` says it fits inside the `n` bins
(`f ≤ n`). The start range and half-open mask coverage are choices of the code, not derivatives. -/
theorem specAugment_first_bin_one_start {n f : ℕ} (hf : 0 < f) (hfn : f ≤ n) :
    (specAugmentCovering (specAugmentStartsNew n f) f 0).card = 1 := by
  have _ := hfn
  have h : specAugmentCovering (specAugmentStartsNew n f) f 0 = {0} := by
    apply Finset.ext
    intro s
    simp only [specAugmentCovering, specAugmentStartsNew, Finset.mem_filter,
      Finset.mem_range, Finset.mem_singleton]
    constructor <;> (intro hs; omega)
  rw [h, Finset.card_singleton]

/-- Under the new start range, the last bin `n - 1` is covered by exactly one start (`s = n - f`).
`hf` says the mask width is positive (`0 < f`) and `hfn` says the mask fits in `n` bins
(`f ≤ n`). The start range and mask convention are choices of the code, not derivatives. -/
theorem specAugment_last_bin_one_start {n f : ℕ} (hf : 0 < f) (hfn : f ≤ n) :
    (specAugmentCovering (specAugmentStartsNew n f) f (n - 1)).card = 1 := by
  have _ := hfn
  have h : specAugmentCovering (specAugmentStartsNew n f) f (n - 1) = {n - f} := by
    apply Finset.ext
    intro s
    simp only [specAugmentCovering, specAugmentStartsNew, Finset.mem_filter,
      Finset.mem_range, Finset.mem_singleton]
    constructor <;> (intro hs; omega)
  rw [h, Finset.card_singleton]

/-- Under the old start range, no start covers the last bin `n - 1` whenever the mask is narrower
than the full axis. `hf` says the mask width is positive (`0 < f`) and `hfn` says the mask is
strictly shorter than `n` (`f < n`). The old range `0..max(n - f, 1)` was a choice of the old
code, not a derivative. -/
theorem specAugment_old_last_bin_no_start {n f : ℕ} (hf : 0 < f) (hfn : f < n) :
    (specAugmentCovering (specAugmentStartsOld n f) f (n - 1)).card = 0 := by
  have _ := hf
  cases Nat.eq_zero_or_pos (specAugmentCovering (specAugmentStartsOld n f) f (n - 1)).card with
  | inl h => exact h
  | inr hpos =>
    have ⟨s, hs⟩ := Finset.card_pos.mp hpos
    simp only [specAugmentCovering, specAugmentStartsOld, Finset.mem_filter,
      Finset.mem_range] at hs
    omega

/-- Under the new start range, every valid bin is covered by at least one start (for instance
`min bin (n - f)`). `hf` says `0 < f`, `hfn` says `f ≤ n`, and `hb` says `bin < n` is a valid bin
index. The start range and half-open mask are choices of the code, not derivatives. -/
theorem specAugment_every_bin_some_start {n f bin : ℕ}
    (hf : 0 < f) (hfn : f ≤ n) (hb : bin < n) :
    (specAugmentCovering (specAugmentStartsNew n f) f bin).Nonempty := by
  have _ := hfn
  refine ⟨min bin (n - f), ?_⟩
  simp only [specAugmentCovering, specAugmentStartsNew, Finset.mem_filter, Finset.mem_range]
  omega

/-- Every start in the new range keeps the entire mask `[s, s + f)` inside `0..n`.
`hfn` says the mask width fits (`f ≤ n`) and `hs` says `s` belongs to `specAugmentStartsNew n f`.
The start range is a choice of the code, not a derivative. -/
theorem specAugment_mask_inside {n f s : ℕ} (hfn : f ≤ n)
    (hs : s ∈ specAugmentStartsNew n f) :
    s + f ≤ n := by
  simp only [specAugmentStartsNew, Finset.mem_range] at hs
  omega

/-- Concrete witness that bin coverage is not uniform when `f > 1`: for `n = 3` and `f = 2`,
bins `0`, `1`, `2` are covered by `1`, `2`, `1` starts respectively. This is a counting property
of the code's start range, not a derivative. -/
theorem specAugment_bins_not_uniform :
    (specAugmentCovering (specAugmentStartsNew 3 2) 2 0).card = 1 ∧
    (specAugmentCovering (specAugmentStartsNew 3 2) 2 1).card = 2 ∧
    (specAugmentCovering (specAugmentStartsNew 3 2) 2 2).card = 1 := by
  decide

example :
    (specAugmentCovering (specAugmentStartsNew 4 2) 2 0).card = 1 ∧
    (specAugmentCovering (specAugmentStartsNew 4 2) 2 (4 - 1)).card = 1 ∧
    (specAugmentCovering (specAugmentStartsOld 4 2) 2 (4 - 1)).card = 0 ∧
    (specAugmentCovering (specAugmentStartsNew 4 2) 2 3).Nonempty ∧
    2 + 2 ≤ 4 :=
  ⟨specAugment_first_bin_one_start (by omega) (by omega),
   specAugment_last_bin_one_start (by omega) (by omega),
   specAugment_old_last_bin_no_start (by omega) (by omega),
   specAugment_every_bin_some_start (by omega) (by omega) (by omega),
   specAugment_mask_inside (by omega : 2 ≤ 4) (by decide : 2 ∈ specAugmentStartsNew 4 2)⟩

end ProvableContracts.Autograd
