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
- IEEE-754 `f32` rounding (`powf`/`sin`/`cos`/`ln`/`sqrt`) and `ScaledRoPE::new` runtime zero/odd `dim` and shape checks.
- `dim = 2` (`ScaledRoPE::new` accepts `dim = 2`, while NTK divides by `dim - 2`, requiring `d ≠ 2` / `d > 2`) and `alpha ≠ 1` NTK variants (`ScaledRoPE` fixes `alpha = 1`).
- YaRN `mscale = sqrt(1 + ln(scale)/ln(L_orig)) > 1` scales rotated vectors by `mscale`, so norm preservation and `pos = 0` identity hold when `mscale = 1` (None/Linear/Ntk/DynamicNtk), while general `mscale` scales squared norm by `mscale^2`.
- Contract YAML drift: `equations.yarn_mixed_frequency` (`contracts/rope-extrapolation-v1.yaml:57-67`) uses rotation-count `s_i = 1 - ramp` (`s_i = 0` interp, `s_i = 1` extrap), whereas `yarnRamp`/`yarnMixedFreq` model `scaled_rope.rs:189-222` wavelength ramp (`ramp = 0` extrap `freq`, `ramp = 1` interp `freq / scale`).
-/

namespace ProvableContracts.Theorems.Inference.RopeExtrapolation

/-- Base RoPE inverse frequency `theta ^ (-2i / d)` (`scaled_rope.rs:119`). -/
noncomputable def baseFreq (theta d : ℝ) (i : Nat) : ℝ := theta ^ (-(2 * (i : ℝ)) / d)

/-- NTK-scaled RoPE base `theta * (L_new / L_orig) ^ (d / (d - 2))` (`scaled_rope.rs:64-73`). -/
noncomputable def ntkBase (theta d lOrig lNew : ℝ) : ℝ := theta * (lNew / lOrig) ^ (d / (d - 2))

/-- Linear position interpolation frequency `freq / scale`. -/
noncomputable def linearFreq (freq scale : ℝ) : ℝ := freq / scale

/-- YaRN wavelength clamp ramp (`scaled_rope.rs:197-205`): `0` = extrapolation, `1` = interpolation. -/
noncomputable def yarnRamp (highWavelen lowWavelen wavelen : ℝ) : ℝ :=
  min 1 (max 0 ((wavelen - highWavelen) / (lowWavelen - highWavelen)))

/-- YaRN mixed frequency `(1 - ramp) * freq + ramp * (freq / scale)` (`scaled_rope.rs:219`). -/
noncomputable def yarnMixedFreq (freq scale ramp : ℝ) : ℝ := (1 - ramp) * freq + ramp * (freq / scale)

/-- 2D RoPE rotation with `mscale` at `pos * freq` (`scaled_rope.rs:245-246`). -/
noncomputable def rotApply (mscale pos freq x0 x1 : ℝ) : ℝ × ℝ :=
  let θ := pos * freq
  ((x0 * Real.cos θ - x1 * Real.sin θ) * mscale, (x0 * Real.sin θ + x1 * Real.cos θ) * mscale)

/-- `REXT-INV-001` (`base_frequency`): `baseFreq 0 = 1`, positive, strictly decreasing in `i`. -/
theorem rext_base_freq_pos_and_decreasing (theta d : ℝ) (i : Nat) (ht : 1 < theta) (hd : 0 < d) :
    baseFreq theta d 0 = 1 ∧ 0 < baseFreq theta d i ∧ baseFreq theta d (i + 1) < baseFreq theta d i := by
  have htPos : 0 < theta := by linarith
  refine ⟨by unfold baseFreq; simp, by unfold baseFreq; exact Real.rpow_pos_of_pos htPos _, ?_⟩
  unfold baseFreq; apply Real.rpow_lt_rpow_of_exponent_lt ht
  have hlt : -(2 * ((i + 1 : Nat) : ℝ)) < -(2 * (i : ℝ)) := by push_cast; linarith
  exact div_lt_div_of_pos_right hlt hd

/-- `REXT-INV-002`: NTK scaling is the exact identity when `L_new = L_orig > 0` and `d ≠ 2`. -/
theorem rext_ntk_identity_at_orig_len (theta d lOrig : ℝ) (hl : 0 < lOrig) (_hd2 : d ≠ 2) :
    ntkBase theta d lOrig lOrig = theta := by
  unfold ntkBase; rw [div_self (ne_of_gt hl), Real.one_rpow, mul_one]

/-- `REXT-MON-003` (`ntk_scaled_base`): for `theta > 0`, `d > 2`, `0 < L_orig < L_new`, `theta < ntkBase`. -/
theorem rext_ntk_base_grows_with_len (theta d lOrig lNew : ℝ)
    (ht : 0 < theta) (hd : 2 < d) (hl : 0 < lOrig) (hgrow : lOrig < lNew) :
    theta < ntkBase theta d lOrig lNew := by
  unfold ntkBase
  have hratio : 1 < lNew / lOrig := (one_lt_div hl).mpr hgrow
  have hexp : 0 < d / (d - 2) := div_pos (by linarith) (by linarith)
  have hpow : 1 < (lNew / lOrig) ^ (d / (d - 2)) := Real.one_lt_rpow hratio hexp
  nlinarith

/-- `REXT-INV-004` (`linear_interpolation`): preserves ratios and strictly lowers positive freqs for `scale > 1`. -/
theorem rext_linear_interp_preserves_ratios (fi fj scale : ℝ) (hs : 0 < scale) (hfj : fj ≠ 0) :
    linearFreq fi scale / linearFreq fj scale = fi / fj ∧
    (1 < scale → 0 < fi → linearFreq fi scale < fi) := by
  unfold linearFreq
  constructor
  · have hsNe : scale ≠ 0 := ne_of_gt hs; field_simp
  · intro hs1 hfi; exact (div_lt_iff₀ hs).mpr (by nlinarith)

/-- `REXT-BND-005` (`yarn_ramp`, `yarn_mixed_frequency`): `yarnRamp ∈ [0, 1]`, clamps to `0`
    (full extrapolation `freq`) at `wavelen ≤ highWavelen` and `1` (full interpolation `freq / scale`)
    at `wavelen ≥ lowWavelen`, and preserves positivity of `yarnMixedFreq`. -/
theorem rext_yarn_ramp_bounded (highWavelen lowWavelen wavelen freq scale : ℝ)
    (hlh : highWavelen < lowWavelen) :
    (0 ≤ yarnRamp highWavelen lowWavelen wavelen ∧ yarnRamp highWavelen lowWavelen wavelen ≤ 1) ∧
    (wavelen ≤ highWavelen → yarnRamp highWavelen lowWavelen wavelen = 0 ∧
      yarnMixedFreq freq scale (yarnRamp highWavelen lowWavelen wavelen) = freq) ∧
    (lowWavelen ≤ wavelen → yarnRamp highWavelen lowWavelen wavelen = 1 ∧
      yarnMixedFreq freq scale (yarnRamp highWavelen lowWavelen wavelen) = freq / scale) ∧
    (0 < freq → 0 < scale → 0 < yarnMixedFreq freq scale (yarnRamp highWavelen lowWavelen wavelen)) := by
  have hdiff : 0 < lowWavelen - highWavelen := by linarith
  have h0 : 0 ≤ yarnRamp highWavelen lowWavelen wavelen := by
    unfold yarnRamp; exact le_min (by norm_num) (le_max_left 0 _)
  have h1 : yarnRamp highWavelen lowWavelen wavelen ≤ 1 := min_le_left 1 _
  refine ⟨⟨h0, h1⟩, ?_, ?_, ?_⟩
  · intro hle
    have hr : yarnRamp highWavelen lowWavelen wavelen = 0 := by
      unfold yarnRamp
      have hq : (wavelen - highWavelen) / (lowWavelen - highWavelen) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (by linarith) (le_of_lt hdiff)
      rw [max_eq_left hq, min_eq_right (by norm_num)]
    exact ⟨hr, by simp [yarnMixedFreq, hr]⟩
  · intro hge
    have hr : yarnRamp highWavelen lowWavelen wavelen = 1 := by
      unfold yarnRamp
      have hq : 1 ≤ (wavelen - highWavelen) / (lowWavelen - highWavelen) :=
        (le_div_iff₀ hdiff).mpr (by linarith)
      rw [max_eq_right (by linarith), min_eq_left hq]
    exact ⟨hr, by simp [yarnMixedFreq, hr]⟩
  · intro hfreq hscale; unfold yarnMixedFreq
    have hfs : 0 < freq / scale := div_pos hfreq hscale
    by_cases hs1 : yarnRamp highWavelen lowWavelen wavelen = 1
    · rw [hs1]; simp [hfs]
    · have hsLt : yarnRamp highWavelen lowWavelen wavelen < 1 := lt_of_le_of_ne h1 hs1
      have hterm1 : 0 < (1 - yarnRamp highWavelen lowWavelen wavelen) * freq := mul_pos (by linarith) hfreq
      have hterm2 : 0 ≤ yarnRamp highWavelen lowWavelen wavelen * (freq / scale) := mul_nonneg h0 (le_of_lt hfs)
      linarith

/-- `REXT-MON-006`: `yarnRamp` is monotonically non-decreasing in `wavelen`. -/
theorem rext_yarn_ramp_monotone (highWavelen lowWavelen r1 r2 : ℝ)
    (hlh : highWavelen < lowWavelen) (hle : r1 ≤ r2) :
    yarnRamp highWavelen lowWavelen r1 ≤ yarnRamp highWavelen lowWavelen r2 := by
  unfold yarnRamp; have hdiff : 0 < lowWavelen - highWavelen := by linarith
  have hq : (r1 - highWavelen) / (lowWavelen - highWavelen) ≤
      (r2 - highWavelen) / (lowWavelen - highWavelen) :=
    div_le_div_of_nonneg_right (by linarith) (le_of_lt hdiff)
  exact min_le_min_left 1 (max_le_max_left 0 hq)

/-- `REXT-INV-007` (`rotation_matrix`): 2×2 rotation is orthogonal (`R^T R = I`, `det R = 1`),
    scales squared norm by `mscale^2`, and preserves norm when `mscale = 1`. -/
theorem rext_rotation_orthogonal (mscale pos freq x0 x1 : ℝ) :
    let θ := pos * freq; let c := Real.cos θ; let s := Real.sin θ
    (c * c + s * s = 1 ∧ c * (-s) + s * c = 0 ∧ (-s) * c + c * s = 0) ∧ (c * c - (-s) * s = 1) ∧
    ((rotApply mscale pos freq x0 x1).1 ^ 2 + (rotApply mscale pos freq x0 x1).2 ^ 2 =
      mscale ^ 2 * (x0 ^ 2 + x1 ^ 2)) ∧
    (mscale = 1 → (rotApply mscale pos freq x0 x1).1 ^ 2 + (rotApply mscale pos freq x0 x1).2 ^ 2 =
      x0 ^ 2 + x1 ^ 2) := by
  have hcs : Real.cos (pos * freq) ^ 2 + Real.sin (pos * freq) ^ 2 = 1 :=
    Real.cos_sq_add_sin_sq (pos * freq)
  have hnorm : (rotApply mscale pos freq x0 x1).1 ^ 2 + (rotApply mscale pos freq x0 x1).2 ^ 2 =
      mscale ^ 2 * (x0 ^ 2 + x1 ^ 2) := by
    unfold rotApply; dsimp only
    calc ((x0 * Real.cos (pos * freq) - x1 * Real.sin (pos * freq)) * mscale) ^ 2 +
         ((x0 * Real.sin (pos * freq) + x1 * Real.cos (pos * freq)) * mscale) ^ 2
        = mscale ^ 2 * (x0 ^ 2 + x1 ^ 2) * (Real.cos (pos * freq) ^ 2 + Real.sin (pos * freq) ^ 2) := by ring
      _ = mscale ^ 2 * (x0 ^ 2 + x1 ^ 2) * 1 := by rw [hcs]
      _ = mscale ^ 2 * (x0 ^ 2 + x1 ^ 2) := by ring
  refine ⟨⟨by linarith, by ring, by ring⟩, by linarith, hnorm, fun hm => by rw [hnorm, hm]; ring⟩

/-- `REXT-IDEM-008`: at `pos = 0`, `rotApply` scales by `mscale`, and is identity when `mscale = 1`. -/
theorem rext_rotation_pos_zero_id (mscale freq x0 x1 : ℝ) :
    Real.cos (0 * freq) = 1 ∧ Real.sin (0 * freq) = 0 ∧
    rotApply mscale 0 freq x0 x1 = (x0 * mscale, x1 * mscale) ∧
    (mscale = 1 → rotApply mscale 0 freq x0 x1 = (x0, x1)) :=
  ⟨by simp, by simp, by simp [rotApply, Real.cos_zero, Real.sin_zero],
   fun hm => by simp [rotApply, Real.cos_zero, Real.sin_zero, hm]⟩

end ProvableContracts.Theorems.Inference.RopeExtrapolation
