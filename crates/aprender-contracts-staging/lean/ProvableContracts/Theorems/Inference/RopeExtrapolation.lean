import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# RoPE Extrapolation (NTK & YaRN) Invariants (`contracts/rope-extrapolation-v1.yaml`)

Models `crates/aprender-serve/src/layers/scaled_rope.rs::ScaledRoPE::compute_frequencies`
and `ScaledRoPE::forward` for `REXT-INV-001`..`REXT-IDEM-008` and all 6 equations.

## Not Proved
- IEEE-754 `f32` rounding in `powf`/`sin`/`cos`, YaRN `mscale = sqrt(1 + ln(scale)/ln(L_orig))`
  attention-temperature rescaling in `ScaledRoPE::forward`, and non-even / zero `dim` checks.
-/

namespace ProvableContracts.Theorems.Inference.RopeExtrapolation

/-- Base RoPE inverse frequency `theta ^ (-2i / d)` (`scaled_rope.rs:119`). -/
noncomputable def baseFreq (theta d : ℝ) (i : Nat) : ℝ :=
  theta ^ (-(2 * (i : ℝ)) / d)

/-- NTK-scaled RoPE base `theta * (L_new / L_orig) ^ (d / (d - 2))` (`scaled_rope.rs:64-73`). -/
noncomputable def ntkBase (theta d lOrig lNew : ℝ) : ℝ :=
  theta * (lNew / lOrig) ^ (d / (d - 2))

/-- Linear position interpolation frequency `freq / scale`. -/
noncomputable def linearFreq (freq scale : ℝ) : ℝ := freq / scale

/-- YaRN clamp ramp `min 1 (max 0 ((r - lo) / (hi - lo)))` (`scaled_rope.rs:197-205`). -/
noncomputable def yarnRamp (lo hi r : ℝ) : ℝ :=
  min 1 (max 0 ((r - lo) / (hi - lo)))

/-- YaRN per-dimension mixed frequency `(1 - s) * (freq / scale) + s * freq`. -/
noncomputable def yarnMixedFreq (freq scale s : ℝ) : ℝ :=
  (1 - s) * (freq / scale) + s * freq

/-- 2D RoPE rotation applied to `(x0, x1)` at angle `pos * freq` (`scaled_rope.rs:245-246`). -/
noncomputable def rotApply (pos freq x0 x1 : ℝ) : ℝ × ℝ :=
  let θ := pos * freq
  (x0 * Real.cos θ - x1 * Real.sin θ, x0 * Real.sin θ + x1 * Real.cos θ)

/-- `REXT-INV-001` (`base_frequency`): for `theta > 1`, `d > 0`, `baseFreq 0 = 1`, all
    frequencies are positive, and `baseFreq` is strictly decreasing in `i`. -/
theorem rext_base_freq_pos_and_decreasing (theta d : ℝ) (i : Nat)
    (ht : 1 < theta) (hd : 0 < d) :
    baseFreq theta d 0 = 1 ∧ 0 < baseFreq theta d i ∧
    baseFreq theta d (i + 1) < baseFreq theta d i := by
  have htPos : 0 < theta := by linarith
  refine ⟨by unfold baseFreq; simp, by unfold baseFreq; exact Real.rpow_pos_of_pos htPos _, ?_⟩
  unfold baseFreq
  apply Real.rpow_lt_rpow_of_exponent_lt ht
  have hlt : -(2 * ((i + 1 : Nat) : ℝ)) < -(2 * (i : ℝ)) := by push_cast; linarith
  exact div_lt_div_of_pos_right hlt hd

/-- `REXT-INV-002`: NTK scaling is the exact identity when `L_new = L_orig > 0`. -/
theorem rext_ntk_identity_at_orig_len (theta d lOrig : ℝ) (hl : 0 < lOrig) :
    ntkBase theta d lOrig lOrig = theta := by
  unfold ntkBase; rw [div_self (ne_of_gt hl), Real.one_rpow, mul_one]

/-- `REXT-MON-003` (`ntk_scaled_base`): for `theta > 0`, `d > 2`, `0 < L_orig < L_new`,
    NTK-scaled base strictly exceeds `theta`. -/
theorem rext_ntk_base_grows_with_len (theta d lOrig lNew : ℝ)
    (ht : 0 < theta) (hd : 2 < d) (hl : 0 < lOrig) (hgrow : lOrig < lNew) :
    theta < ntkBase theta d lOrig lNew := by
  unfold ntkBase
  have hratio : 1 < lNew / lOrig := (one_lt_div hl).mpr hgrow
  have hexp : 0 < d / (d - 2) := div_pos (by linarith) (by linarith)
  have hpow : 1 < (lNew / lOrig) ^ (d / (d - 2)) := Real.one_lt_rpow hratio hexp
  nlinarith

/-- `REXT-INV-004` (`linear_interpolation`): linear scaling preserves pairwise frequency ratios
    and strictly decreases positive frequencies when `scale > 1`. -/
theorem rext_linear_interp_preserves_ratios (fi fj scale : ℝ) (hs : 0 < scale) (hfj : fj ≠ 0) :
    linearFreq fi scale / linearFreq fj scale = fi / fj ∧
    (1 < scale → 0 < fi → linearFreq fi scale < fi) := by
  unfold linearFreq
  constructor
  · have hsNe : scale ≠ 0 := ne_of_gt hs; field_simp
  · intro hs1 hfi; exact (div_lt_iff₀ hs).mpr (by nlinarith)

/-- `REXT-BND-005` (`yarn_ramp`, `yarn_mixed_frequency`): `yarnRamp` lies in `[0, 1]`,
    clamps to `0` for `r ≤ lo` and `1` for `r ≥ hi`, and keeps `yarnMixedFreq` positive. -/
theorem rext_yarn_ramp_bounded (lo hi r freq scale : ℝ) (hlh : lo < hi) :
    (0 ≤ yarnRamp lo hi r ∧ yarnRamp lo hi r ≤ 1) ∧
    (r ≤ lo → yarnRamp lo hi r = 0) ∧ (hi ≤ r → yarnRamp lo hi r = 1) ∧
    (0 < freq → 0 < scale → 0 < yarnMixedFreq freq scale (yarnRamp lo hi r)) := by
  have hdiff : 0 < hi - lo := by linarith
  have h0 : 0 ≤ yarnRamp lo hi r := by unfold yarnRamp; exact le_min (by norm_num) (le_max_left 0 _)
  have h1 : yarnRamp lo hi r ≤ 1 := min_le_left 1 _
  refine ⟨⟨h0, h1⟩, ?_, ?_, ?_⟩
  · intro hle; unfold yarnRamp
    have hq : (r - lo) / (hi - lo) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) (le_of_lt hdiff)
    rw [max_eq_left hq, min_eq_right (by norm_num)]
  · intro hge; unfold yarnRamp
    have hq : 1 ≤ (r - lo) / (hi - lo) := (le_div_iff₀ hdiff).mpr (by linarith)
    rw [max_eq_right (by linarith), min_eq_left hq]
  · intro hfreq hscale; unfold yarnMixedFreq
    have hfs : 0 < freq / scale := div_pos hfreq hscale
    by_cases hs0 : yarnRamp lo hi r = 0
    · rw [hs0]; simp [hfs]
    · have hsPos : 0 < yarnRamp lo hi r := lt_of_le_of_ne h0 (Ne.symm hs0)
      have hterm1 : 0 ≤ (1 - yarnRamp lo hi r) * (freq / scale) := mul_nonneg (by linarith) (le_of_lt hfs)
      have hterm2 : 0 < yarnRamp lo hi r * freq := mul_pos hsPos hfreq
      linarith

/-- `REXT-MON-006`: `yarnRamp` is monotonically non-decreasing in `r`. -/
theorem rext_yarn_ramp_monotone (lo hi r1 r2 : ℝ) (hlh : lo < hi) (hle : r1 ≤ r2) :
    yarnRamp lo hi r1 ≤ yarnRamp lo hi r2 := by
  unfold yarnRamp
  have hdiff : 0 < hi - lo := by linarith
  have hq : (r1 - lo) / (hi - lo) ≤ (r2 - lo) / (hi - lo) :=
    div_le_div_of_nonneg_right (by linarith) (le_of_lt hdiff)
  exact min_le_min_left 1 (max_le_max_left 0 hq)

/-- `REXT-INV-007` (`rotation_matrix`): the 2×2 RoPE rotation block is orthogonal (`R^T R = I`,
    `det R = 1`) and preserves Euclidean norm of `(x0, x1)`. -/
theorem rext_rotation_orthogonal (pos freq x0 x1 : ℝ) :
    let θ := pos * freq
    let c := Real.cos θ
    let s := Real.sin θ
    (c * c + s * s = 1 ∧ c * (-s) + s * c = 0 ∧ (-s) * c + c * s = 0) ∧
    (c * c - (-s) * s = 1) ∧
    ((rotApply pos freq x0 x1).1 ^ 2 + (rotApply pos freq x0 x1).2 ^ 2 = x0 ^ 2 + x1 ^ 2) := by
  have hcs : Real.cos (pos * freq) ^ 2 + Real.sin (pos * freq) ^ 2 = 1 :=
    Real.cos_sq_add_sin_sq (pos * freq)
  refine ⟨⟨by linarith, by ring, by ring⟩, by linarith, ?_⟩
  unfold rotApply; dsimp only
  calc (x0 * Real.cos (pos * freq) - x1 * Real.sin (pos * freq)) ^ 2 +
       (x0 * Real.sin (pos * freq) + x1 * Real.cos (pos * freq)) ^ 2
      = (x0 ^ 2 + x1 ^ 2) * (Real.cos (pos * freq) ^ 2 + Real.sin (pos * freq) ^ 2) := by ring
    _ = (x0 ^ 2 + x1 ^ 2) * 1 := by rw [hcs]
    _ = x0 ^ 2 + x1 ^ 2 := by ring

/-- `REXT-IDEM-008`: at position `0`, `cos(0 * freq) = 1`, `sin(0 * freq) = 0`, and
    `rotApply 0 freq x0 x1 = (x0, x1)` (exact identity). -/
theorem rext_rotation_pos_zero_id (freq x0 x1 : ℝ) :
    Real.cos (0 * freq) = 1 ∧ Real.sin (0 * freq) = 0 ∧ rotApply 0 freq x0 x1 = (x0, x1) := by
  unfold rotApply; simp [Real.cos_zero, Real.sin_zero]

end ProvableContracts.Theorems.Inference.RopeExtrapolation
