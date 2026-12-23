import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.Linarith

/-!
# CutMix Bounding Box Indexing and Area Fraction

Models `CutMixParams::apply` and `CutMix::sample` in
`crates/aprender-core/src/regularization/mod.rs`. Flat CHW images hold `C * H * W` values with
pixel `(c, y, x)` at `c * H * W + y * W + x`. `apply` asserts `x1 ≤ x2 ≤ W` and `y1 ≤ y2 ≤ H`;
before, `x2 > W` wrapped into the next row despite `if idx < result.len()`. Statements are over
`ℕ` (and `ℝ` for the area fraction `lambda`), not `f32` or fixed-width `usize`; overflow, `f32`
rounding, and code-to-formula match are tested, not proved.
-/

namespace ProvableContracts.Autograd

private lemma row_col_lt {H W y x : ℕ} (hy : y < H) (hx : x < W) : y * W + x < H * W :=
  calc y * W + x < y * W + W := by omega
    _ = (y + 1) * W := by rw [Nat.add_mul, Nat.one_mul]
    _ ≤ H * W := Nat.mul_le_mul (by omega) (Nat.le_refl W)

/-- Bounds check for `CutMixParams::apply` (`crates/aprender-core/src/regularization/mod.rs`):
every written index `c * H * W + y * W + x` is `< C * H * W`. Hypotheses: `hc` (`c < C`, valid
channel), `hy` (`y < y2`, loop row), `hy2` (`y2 ≤ H`, asserted box height), `hx` (`x < x2`, loop
column), `hx2` (`x2 ≤ W`, asserted box width); without `hy2` or `hx2`, writes wrap or go OOB. -/
theorem cutmixBox_index_lt (C H W c y y2 x x2 : ℕ)
    (hc : c < C) (hy : y < y2) (hy2 : y2 ≤ H) (hx : x < x2) (hx2 : x2 ≤ W) :
    c * H * W + y * W + x < C * H * W := by
  have hpx : y * W + x < H * W :=
    row_col_lt (Nat.lt_of_lt_of_le hy hy2) (Nat.lt_of_lt_of_le hx hx2)
  calc c * H * W + y * W + x
      = c * (H * W) + (y * W + x) := by rw [Nat.mul_assoc c H W, Nat.add_assoc]
    _ < c * (H * W) + H * W := by omega
    _ = (c + 1) * (H * W) := by rw [Nat.add_mul, Nat.one_mul]
    _ ≤ C * (H * W) := Nat.mul_le_mul (by omega) (Nat.le_refl (H * W))
    _ = C * H * W := (Nat.mul_assoc C H W).symm
example : 2 * 4 * 5 + 1 * 5 + 3 < 3 * 4 * 5 :=
  cutmixBox_index_lt 3 4 5 2 1 3 3 4 (by decide) (by decide) (by decide) (by decide) (by decide)

/-- Coordinate recovery for `CutMixParams::apply`
(`crates/aprender-core/src/regularization/mod.rs`): from `idx = c * H * W + y * W + x`,
`(idx % W, idx / W % H, idx / (H * W)) = (x, y, c)`, so a write lands on the intended pixel and
channel. Hypotheses: `hx` (`x < W`, in-row column; implies `0 < W`) and `hy` (`y < H`, in-channel
row; implies `0 < H`); violating either carries into the next row or channel. -/
theorem cutmixBox_index_coords (H W c y x : ℕ) (hx : x < W) (hy : y < H) :
    let idx := c * H * W + y * W + x
    idx % W = x ∧ idx / W % H = y ∧ idx / (H * W) = c := by
  have hW : 0 < W := Nat.lt_of_le_of_lt (Nat.zero_le x) hx
  have hpx : y * W + x < H * W := row_col_lt hy hx
  have hHW : 0 < H * W := Nat.mul_pos (Nat.lt_of_le_of_lt (Nat.zero_le y) hy) hW
  have hrow : c * H * W + y * W + x = W * (c * H + y) + x := by
    rw [← Nat.add_mul, Nat.mul_comm (c * H + y) W]
  have hch : c * H * W + y * W + x = H * W * c + (y * W + x) := by
    rw [Nat.mul_assoc c H W, Nat.mul_comm c (H * W), Nat.add_assoc]
  refine ⟨?_, ?_, ?_⟩
  · rw [hrow, Nat.mul_add_mod, Nat.mod_eq_of_lt hx]
  · rw [hrow, Nat.mul_add_div hW, Nat.div_eq_of_lt hx, Nat.add_zero,
      Nat.mul_comm c H, Nat.mul_add_mod, Nat.mod_eq_of_lt hy]
  · rw [hch, Nat.mul_add_div hHW, Nat.div_eq_of_lt hpx, Nat.add_zero]
example : let idx := 2 * 4 * 5 + 1 * 5 + 3
    idx % 5 = 3 ∧ idx / 5 % 4 = 1 ∧ idx / (4 * 5) = 2 :=
  cutmixBox_index_coords 4 5 2 1 3 (by decide) (by decide)

/-- Mixing-weight range for `CutMix::sample` (`crates/aprender-core/src/regularization/mod.rs`):
`lambda = 1 - ((x2 - x1) * (y2 - y1)) / (H * W)` lies in `[0, 1]`. Hypotheses: `hH` (`0 < H`) and
`hW` (`0 < W`) give positive image area; `hx1` (`x1 ≤ x2`) and `hy1` (`y1 ≤ y2`) avoid `usize`
underflow for exact box sides; `hx2` (`x2 ≤ W`) and `hy2` (`y2 ≤ H`) bound box area by `H * W`
(otherwise `lambda < 0`). -/
theorem cutmixBox_lambda_mem (H W x1 x2 y1 y2 : ℕ)
    (hH : 0 < H) (hW : 0 < W) (hx1 : x1 ≤ x2) (hx2 : x2 ≤ W) (hy1 : y1 ≤ y2) (hy2 : y2 ≤ H) :
    1 - (((x2 - x1) * (y2 - y1) : ℕ) : ℝ) / ((H * W : ℕ) : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by
  have hdx : x2 - x1 ≤ W := by
    rw [← Nat.sub_add_cancel hx1] at hx2; exact Nat.le_trans (Nat.le_add_right _ _) hx2
  have hdy : y2 - y1 ≤ H := by
    rw [← Nat.sub_add_cancel hy1] at hy2; exact Nat.le_trans (Nat.le_add_right _ _) hy2
  have hHW : (0 : ℝ) < ((H * W : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.mul_pos hH hW)
  have harea : (((x2 - x1) * (y2 - y1) : ℕ) : ℝ) ≤ ((H * W : ℕ) : ℝ) := by
    refine Nat.cast_le.mpr ?_; rw [Nat.mul_comm H W]; exact Nat.mul_le_mul hdx hdy
  exact Set.mem_Icc.mpr
    ⟨by linarith [(div_le_one hHW).mpr harea],
     by linarith [div_nonneg (Nat.cast_nonneg ((x2 - x1) * (y2 - y1))) hHW.le]⟩
example : 1 - (((3 - 1) * (4 - 2) : ℕ) : ℝ) / ((4 * 5 : ℕ) : ℝ) ∈ Set.Icc (0 : ℝ) 1 :=
  cutmixBox_lambda_mem 4 5 1 3 2 4
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)

/-- Concrete counterexample to the old unchecked `CutMixParams::apply`
(`crates/aprender-core/src/regularization/mod.rs`); has no hypotheses. With a box past the width
(`W < x2`), pixel `(y, W)` still passes the old `idx < C * H * W` check while landing on pixel
`(y + 1, 0)` of the next row. -/
theorem cutmixBox_wide_wraps :
    ∃ C H W c y x1 x2 : ℕ, c < C ∧ y + 1 < H ∧ x1 ≤ W ∧ W < x2 ∧
      c * H * W + y * W + W < C * H * W ∧
      c * H * W + y * W + W = c * H * W + (y + 1) * W + 0 :=
  ⟨3, 4, 5, 1, 2, 3, 6, by decide⟩

end ProvableContracts.Autograd
