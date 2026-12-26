import Mathlib.Order.Basic
import Mathlib.Order.Interval.Finset.Nat

/-!
# The bidirectional attention window

Models the bounds in `SlidingWindowAttention::forward_with_mask` of
`crates/aprender-serve/src/layers/sliding_window.rs`: query `i` sees the keys from `windowStart` up to,
but without, `windowEnd`, for `n` keys and half a window `h`. `a - b` on naturals is
`saturating_sub`. There may be more queries than keys.
-/

namespace ProvableContracts.Serving.BidirectionalWindow

/-- `window_end` -/
def windowEnd (h n i : ℕ) : ℕ := min (i + h + 1) n

/-- `window_start` -/
def windowStart (h n i : ℕ) : ℕ := min (i - h) (windowEnd h n i)

-- Status: proved
/-- **A query sees exactly the keys near it.** Key `j` is in the window of query `i` if and only if it
exists and lies at most `h` positions from `i`, for any number of queries and keys. -/
theorem window_is_the_near_keys (h n i j : ℕ) :
    (windowStart h n i ≤ j ∧ j < windowEnd h n i) ↔ (j < n ∧ j ≤ i + h ∧ i ≤ j + h) := by
  unfold windowStart windowEnd; omega

-- Status: proved
/-- **The bounds are in order.** The start is not past the end, and the end not past the keys. So the
length, a plain subtraction in the code, is not negative, and no key outside the sequence is read. -/
theorem window_bounds_ordered (h n i : ℕ) :
    windowStart h n i ≤ windowEnd h n i ∧ windowEnd h n i ≤ n := by
  unfold windowStart windowEnd; omega

-- Status: proved
/-- **The window is empty only past the last key.** This is the case in which the output is zero. -/
theorem window_empty_iff (h n i : ℕ) :
    windowEnd h n i - windowStart h n i = 0 ↔ n = 0 ∨ n + h ≤ i := by
  unfold windowStart windowEnd; omega

-- Status: proved
/-- **The cut of the start changes nothing where the old code worked.** The old start was `i - h`. It
is the new one unless `i` lies more than `h` past the end of the keys. There, as for query 5, two
keys and `h = 1`, the old start 4 was past the end 2, and the subtraction of the code failed. -/
theorem old_start_differs_only_past_the_keys (h n i : ℕ) :
    (windowStart h n i ≠ i - h ↔ n + h < i) ∧ windowEnd 1 2 5 < 5 - 1 := by
  refine ⟨?_, by decide⟩
  unfold windowStart windowEnd; omega

end ProvableContracts.Serving.BidirectionalWindow
