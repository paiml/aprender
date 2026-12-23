import Mathlib.Tactic.NormNum

/-!
# Quantization Group Index Bounds

Models the group-index slice checks in `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`):
`step = group_size.max(1)` and `groups = values.len().div_ceil(step)`. The function asserts
`scales.len() >= groups` (and `zero_points.len() >= groups` in asymmetric mode), then for
every `i < values.len()` reads `scales[i / step]` and `zero_points[i / step]`. The old code
instead fell back silently via `.get(..).unwrap_or(1.0)` and `.get(..).unwrap_or(0)`.

In `ℕ`, `(n + step - 1) / step` equals `n.div_ceil(step)` for every `n : ℕ` (including `n = 0`)
whenever `0 < step`. All statements below are about mathematical natural numbers `ℕ`, not
IEEE 754 `f32` arithmetic or fixed-width `usize`.
-/

namespace ProvableContracts.Autograd

private lemma mul_le_mul_left_nat (k : ℕ) {a b : ℕ} (h : a ≤ b) : k * a ≤ k * b := by
  have hb : b = a + (b - a) := by omega
  rw [hb, Nat.mul_add]
  omega

/-- Every element index `i < n` maps to an in-bounds group index `i / step < len` (in `ℕ`, not
`f32`), modeling `scales[i / step]` and `zero_points[i / step]` in `quantize_with_params`
(`crates/aprender-train/src/quant/granularity/quantize.rs`), replacing the old
`.get(..).unwrap_or(1.0)` and `.get(..).unwrap_or(0)` fallbacks.
- `hstep : 0 < step`: enforced by `step = group_size.max(1)`.
- `hi : i < n`: element index within `values` (`n = values.len()`).
- `hlen : (n + step - 1) / step ≤ len`: enforced by asserting `scales.len() >= groups` (and
  `zero_points.len() >= groups` in asymmetric mode), where `groups = values.len().div_ceil(step)`
  equals `(n + step - 1) / step` in `ℕ`. -/
theorem quantGroup_index_lt (n step len i : ℕ)
    (hstep : 0 < step) (hi : i < n) (hlen : (n + step - 1) / step ≤ len) :
    i / step < len := by
  by_cases hge : (n + step - 1) / step ≤ i / step
  · have hmul : step * ((n + step - 1) / step) ≤ step * (i / step) :=
      mul_le_mul_left_nat step hge
    have h1 : i % step + step * (i / step) = i := Nat.mod_add_div i step
    have h2 : (n + step - 1) % step + step * ((n + step - 1) / step) = n + step - 1 :=
      Nat.mod_add_div (n + step - 1) step
    have hmod : (n + step - 1) % step < step := Nat.mod_lt (n + step - 1) hstep
    omega
  · omega

example : 9 / 4 < 3 :=
  quantGroup_index_lt 10 4 3 9 (by decide) (by decide) (by decide)

/-- Every group index `g < (n + step - 1) / step` is actually read by some `i < n` (namely
`i = step * g`, in `ℕ`, not `f32`), showing that the `len >= groups` check in
`quantize_with_params` (`crates/aprender-train/src/quant/granularity/quantize.rs`) is not too
strict: any shorter `scales` or `zero_points` array really is read past its end (which the old
`.get(..).unwrap_or(1.0)` / `.unwrap_or(0)` silently masked).
- `hstep : 0 < step`: enforced by `step = group_size.max(1)`.
- `hg : g < (n + step - 1) / step`: any group index below `groups = values.len().div_ceil(step)`
  (in particular `g = len` when `len < groups`). -/
theorem quantGroup_all_used (n step g : ℕ)
    (hstep : 0 < step) (hg : g < (n + step - 1) / step) :
    ∃ i < n, i / step = g := by
  refine ⟨step * g, ?_, ?_⟩
  · have hmul : step * (g + 1) ≤ step * ((n + step - 1) / step) :=
      mul_le_mul_left_nat step (by omega)
    rw [Nat.mul_add, Nat.mul_one] at hmul
    have hdm : (n + step - 1) % step + step * ((n + step - 1) / step) = n + step - 1 :=
      Nat.mod_add_div (n + step - 1) step
    omega
  · rw [← Nat.add_zero (step * g), Nat.mul_add_div hstep, Nat.div_eq_of_lt hstep, Nat.add_zero]

example : ∃ i < 10, i / 4 = 2 :=
  quantGroup_all_used 10 4 2 (by decide) (by decide)

end ProvableContracts.Autograd
