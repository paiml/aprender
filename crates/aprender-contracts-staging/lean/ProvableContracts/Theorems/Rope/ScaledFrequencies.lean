import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Notation

/-!
# Frequencies and angles of scaled RoPE

Models `ScaledRoPE` of `crates/aprender-serve/src/layers/scaled_rope.rs` over the reals: `accepts` is
the check in `ScaledRoPE::new`, `scaledBase` and `invFreq` are `compute_frequencies`, `ramp` and `angle`
are the first loop of `forward`, and `rotation` is the block that its second loop applies to the pair
`(2 i, 2 i + 1)`. The factor `mscale` of YaRN comes on top of the rotation.
-/

namespace ProvableContracts.Rope.ScaledFrequencies

open Real Matrix

/-- `RopeScalingType`; the lengths and factors are the values after `as f32` -/
inductive Scaling where
  | plain
  | linear (scale : ℝ)
  | ntk (scale : ℝ)
  | dynamicNtk (original target : ℝ)
  | yarn (original target betaFast betaSlow : ℝ)

/-- The two scalings that change the base -/
def Scaling.isNtk : Scaling → Prop
  | .ntk _ => True
  | .dynamicNtk _ _ => True
  | _ => False

/-- `check_scaling` gives `Ok`: scales and lengths are positive, and the two wavelengths of the YaRN ramp
differ -/
def Scaling.checked : Scaling → Prop
  | .plain => True
  | .linear s => 0 < s
  | .ntk s => 0 < s
  | .dynamicNtk o t => 0 < o ∧ 0 < t
  | .yarn o t fast slow => 0 < o ∧ 0 < t ∧ o / fast ≠ o / slow

/-- `ScaledRoPE::new` gives `Ok`, up to its check of the attention factor -/
def accepts (dim : ℕ) (sc : Scaling) : Prop :=
  dim ≠ 0 ∧ dim % 2 = 0 ∧ ¬(sc.isNtk ∧ dim = 2) ∧ sc.checked

/-- The default attention factor `(1.0 + ln(target / original) / ln(original)).sqrt()` -/
noncomputable def defaultFactor (o t : ℕ) : ℝ := √(1 + Real.log ((t : ℝ) / o) / Real.log o)

/-- `base * scale.powf(dim_f / (dim_f - 2.0))` -/
noncomputable def ntkBase (dim : ℕ) (B s : ℝ) : ℝ := B * s ^ ((dim : ℝ) / ((dim : ℝ) - 2))

/-- The base that `compute_frequencies` returns -/
noncomputable def scaledBase (dim : ℕ) (B : ℝ) : Scaling → ℝ
  | .ntk s => ntkBase dim B s
  | .dynamicNtk o t => ntkBase dim B (t / o)
  | _ => B

/-- `scaled_base.powf(-2.0 * i / dim)` -/
noncomputable def invFreq (dim : ℕ) (B : ℝ) (i : ℕ) : ℝ := B ^ (-2 * (i : ℝ) / (dim : ℝ))

/-- The share of interpolation at wavelength `w`, with the bounds `high` and `low` of the code -/
noncomputable def ramp (high low w : ℝ) : ℝ :=
  if w < high then 0 else if low < w then 1 else (w - high) / (low - high)

/-- The ramp of dimension pair `i` -/
noncomputable def yarnRamp (dim : ℕ) (B o fast slow : ℝ) (i : ℕ) : ℝ :=
  ramp (o / fast) (o / slow) (2 * π * (1 / invFreq dim B i))

/-- The angle of dimension pair `i` at position `p` -/
noncomputable def angle (dim : ℕ) (B : ℝ) (sc : Scaling) (p : ℝ) (i : ℕ) : ℝ :=
  let f := invFreq dim (scaledBase dim B sc) i
  match sc with
  | .linear s => f * (p / s)
  | .yarn o t fast slow =>
    f * p * (1 - yarnRamp dim B o fast slow i) +
      invFreq dim B i * (p / (t / o)) * yarnRamp dim B o fast slow i
  | _ => f * p

/-- The block that `forward` applies -/
noncomputable def rotation (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

-- Status: proved
/-- **Frequencies fall from one.** For a base above 1 they start at 1, are positive and strictly fall.
For base 1 they are all 1, so the bound on the base is needed. -/
theorem frequencies_fall_from_one (dim : ℕ) (hd : 0 < dim) (B : ℝ) (hB : 1 < B) :
    invFreq dim B 0 = 1 ∧ (∀ i, 0 < invFreq dim B i) ∧
      (∀ i j, i < j → invFreq dim B j < invFreq dim B i) ∧ ∀ i, invFreq dim 1 i = 1 := by
  have hd' : (0 : ℝ) < dim := by exact_mod_cast hd
  refine ⟨by simp [invFreq], fun i => rpow_pos_of_pos (by linarith) _, fun i j hij => ?_,
    fun i => one_rpow _⟩
  have hij' : (i : ℝ) < j := by exact_mod_cast hij
  exact rpow_lt_rpow_of_exponent_lt hB (div_lt_div_of_pos_right (by linarith) hd')

-- Status: proved
/-- **NTK changes nothing at the trained length.** -/
theorem ntk_base_at_trained_length (dim : ℕ) (B L : ℝ) (hL : L ≠ 0) :
    scaledBase dim B (.dynamicNtk L L) = B ∧ scaledBase dim B (.ntk 1) = B := by
  simp [scaledBase, ntkBase, div_self hL]

-- Status: proved
/-- **The NTK base grows with the target length**, and is above the base past the trained length. -/
theorem ntk_base_grows (dim : ℕ) (hd : 2 < dim) (B L : ℝ) (hB : 0 < B) (hL : 0 < L) :
    (∀ t u, 0 < t → t < u →
      scaledBase dim B (.dynamicNtk L t) < scaledBase dim B (.dynamicNtk L u)) ∧
    ∀ t, L < t → B < scaledBase dim B (.dynamicNtk L t) := by
  have hd' : (2 : ℝ) < dim := by exact_mod_cast hd
  have he : 0 < (dim : ℝ) / ((dim : ℝ) - 2) := div_pos (by linarith) (by linarith)
  have key : ∀ t u, 0 < t → t < u →
      scaledBase dim B (.dynamicNtk L t) < scaledBase dim B (.dynamicNtk L u) := fun t u ht htu =>
    mul_lt_mul_of_pos_left
      (rpow_lt_rpow (div_pos ht hL).le (div_lt_div_of_pos_right htu hL) he) hB
  refine ⟨key, fun t ht => ?_⟩
  have h := key L t hL ht
  rwa [(ntk_base_at_trained_length dim B L hL.ne').1] at h

-- Status: proved
/-- **Linear scaling divides every frequency by the scale**, so it keeps their ratios. The angle at
position `p` is `p` times the angle at position 1. -/
theorem linear_scaling_keeps_ratios (dim : ℕ) (B s : ℝ) (hs : s ≠ 0) (i j : ℕ) (p : ℝ) :
    angle dim B (.linear s) p i = invFreq dim B i / s * p ∧
      angle dim B (.linear s) 1 i / angle dim B (.linear s) 1 j = invFreq dim B i / invFreq dim B j := by
  have h : ∀ (k : ℕ) (q : ℝ), angle dim B (.linear s) q k = invFreq dim B k / s * q := by
    intro k q; simp only [angle, scaledBase]; ring
  refine ⟨h i p, ?_⟩
  rw [h, h, mul_one, mul_one, div_div_div_cancel_right₀ hs]

-- Status: proved
/-- **The ramp stays in `[0, 1]`** for two different bounds. With the bounds in the wrong order it is a
step. -/
theorem ramp_in_unit_interval (high low w : ℝ) (h : high ≠ low) :
    0 ≤ ramp high low w ∧ ramp high low w ≤ 1 := by
  unfold ramp
  split_ifs with h1 h2
  · simp
  · simp
  · have hp : 0 < low - high := sub_pos.mpr (lt_of_le_of_ne (by linarith) h)
    exact ⟨div_nonneg (by linarith) hp.le, (div_le_one hp).mpr (by linarith)⟩

-- Status: proved
/-- **The ramp never falls** as the wavelength grows, for two different bounds. -/
theorem ramp_never_falls (high low : ℝ) (h : high ≠ low) : Monotone (ramp high low) := by
  intro v w hvw
  have hv := ramp_in_unit_interval high low v h
  have hw := ramp_in_unit_interval high low w h
  by_cases h1 : v < high
  · rw [show ramp high low v = 0 from if_pos h1]; exact hw.1
  by_cases h2 : low < w
  · rw [show ramp high low w = 1 by unfold ramp; rw [if_neg (by linarith), if_pos h2]]; exact hv.2
  have hp : 0 < low - high := sub_pos.mpr (lt_of_le_of_ne (by linarith) h)
  unfold ramp
  rw [if_neg h1, if_neg (by linarith), if_neg (by linarith), if_neg h2]
  exact div_le_div_of_nonneg_right (by linarith) hp.le

-- Status: proved
/-- **YaRN mixes the frequency with its scaled-down value.** With `r` the ramp of the pair, the angle is
`((1 - r) f + r f / scale) p`. For a target at least as long as the original it lies between `f / scale`
and `f`. A pair with a wavelength below `original / betaFast` keeps `f`, one above
`original / betaSlow` gets `f / scale`. -/
theorem yarn_mixes_two_frequencies (dim : ℕ) (B o t fast slow : ℝ) (i : ℕ) (hB : 0 < B)
    (ho : 0 < o) (hot : o ≤ t) (hs : 0 < slow) (hsf : slow < fast) :
    let f := invFreq dim B i
    let r := yarnRamp dim B o fast slow i
    let g := angle dim B (.yarn o t fast slow) 1 i
    (∀ p, angle dim B (.yarn o t fast slow) p i = ((1 - r) * f + r * (f / (t / o))) * p) ∧
      0 < f / (t / o) ∧ f / (t / o) ≤ g ∧ g ≤ f ∧
      (2 * π / f < o / fast → g = f) ∧ (o / slow < 2 * π / f → g = f / (t / o)) := by
  intro f r g
  have hf : 0 < f := rpow_pos_of_pos hB _
  have hscale : 1 ≤ t / o := (one_le_div ho).mpr hot
  have hlt : o / fast < o / slow := div_lt_div_of_pos_left ho hs hsf
  have hr : 0 ≤ r ∧ r ≤ 1 := ramp_in_unit_interval _ _ _ hlt.ne
  have form : ∀ p, angle dim B (.yarn o t fast slow) p i = ((1 - r) * f + r * (f / (t / o))) * p := by
    intro p
    change f * p * (1 - r) + f * (p / (t / o)) * r = _
    ring
  have hg : g = (1 - r) * f + r * (f / (t / o)) := by
    change angle dim B (.yarn o t fast slow) 1 i = _
    rw [form, mul_one]
  have hle : f / (t / o) ≤ f := div_le_self hf.le hscale
  refine ⟨form, div_pos hf (by linarith), ?_, ?_, fun h => ?_, fun h => ?_⟩
  · rw [hg]; nlinarith [mul_nonneg (sub_nonneg.mpr hr.2) (sub_nonneg.mpr hle)]
  · rw [hg]; nlinarith [mul_nonneg hr.1 (sub_nonneg.mpr hle)]
  · have : r = 0 := if_pos (by rw [mul_one_div]; exact h)
    rw [hg, this]; ring
  · have : r = 1 := by
      change ramp _ _ _ = 1
      unfold ramp
      rw [mul_one_div, if_neg (not_lt.mpr (hlt.trans h).le), if_pos h]
    rw [hg, this]; ring

-- Status: proved
/-- **Every block is a rotation**: `Rᵀ R = I` and `det R = 1`. -/
theorem blocks_are_rotations (dim : ℕ) (B : ℝ) (sc : Scaling) (p : ℝ) (i : ℕ) :
    (rotation (angle dim B sc p i))ᵀ * rotation (angle dim B sc p i) = 1 ∧
      (rotation (angle dim B sc p i)).det = 1 := by
  generalize angle dim B sc p i = θ
  have h := Real.sin_sq_add_cos_sq θ
  constructor
  · ext a b
    fin_cases a <;> fin_cases b <;>
      simp [rotation, Matrix.mul_apply, Fin.sum_univ_two] <;> nlinarith
  · rw [rotation, Matrix.det_fin_two_of]; nlinarith

-- Status: proved
/-- **Position 0 changes nothing**, whatever the scaling. -/
theorem position_zero_is_identity (dim : ℕ) (B : ℝ) (sc : Scaling) (i : ℕ) :
    rotation (angle dim B sc 0 i) = 1 := by
  have h : angle dim B sc 0 i = 0 := by cases sc <;> simp [angle]
  rw [h]
  ext a b
  fin_cases a <;> fin_cases b <;> simp [rotation]

-- Status: proved
/-- **NTK needs more than two dimensions.** `new` takes a checked NTK scaling exactly for the even
dimensions above 2, where the divisor `dim - 2` is positive. Dimension 2 has the divisor 0, and stays open to the
other scalings. -/
theorem ntk_refuses_dimension_two (dim : ℕ) (sc : Scaling) :
    (sc.isNtk → (accepts dim sc ↔ dim % 2 = 0 ∧ 2 < dim ∧ sc.checked)) ∧
      (sc.isNtk → accepts dim sc → 0 < (dim : ℝ) - 2) ∧ ((2 : ℕ) : ℝ) - 2 = 0 ∧
      (¬sc.isNtk → (accepts 2 sc ↔ sc.checked)) := by
  have h : sc.isNtk → (accepts dim sc ↔ dim % 2 = 0 ∧ 2 < dim ∧ sc.checked) := by
    intro hn; simp only [accepts, hn, true_and]
    exact ⟨fun ⟨_, a, b, c⟩ => ⟨a, by omega, c⟩, fun ⟨a, b, c⟩ => ⟨by omega, a, by omega, c⟩⟩
  refine ⟨h, fun hn ha => ?_, by norm_num, fun hn => by simp [accepts, hn]⟩
  have : (2 : ℝ) < dim := by exact_mod_cast ((h hn).mp ha).2.1
  linarith

-- Status: proved
/-- **What `new` takes has a value.** The base stays positive, so every frequency is; linear scaling
divides by a positive scale; the scale of YaRN is positive, its ramp lies in `[0, 1]`, and where the
ramp divides, the divisor is positive. -/
theorem accepted_scalings_have_a_value (dim : ℕ) (B : ℝ) (hB : 0 < B) (sc : Scaling)
    (h : accepts dim sc) :
    0 < scaledBase dim B sc ∧ (∀ i, 0 < invFreq dim (scaledBase dim B sc) i) ∧
      (∀ s, sc = .linear s → 0 < s) ∧
      ∀ o t fast slow, sc = .yarn o t fast slow →
        0 < t / o ∧ (∀ i, 0 ≤ yarnRamp dim B o fast slow i ∧ yarnRamp dim B o fast slow i ≤ 1) ∧
          ∀ w, ¬w < o / fast → ¬o / slow < w → 0 < o / slow - o / fast := by
  have hb : 0 < scaledBase dim B sc := by
    have hc := h.2.2.2
    cases sc with
    | plain => exact hB
    | linear s => exact hB
    | ntk s => exact mul_pos hB (rpow_pos_of_pos hc _)
    | dynamicNtk o t => exact mul_pos hB (rpow_pos_of_pos (div_pos hc.2 hc.1) _)
    | yarn o t fast slow => exact hB
  refine ⟨hb, fun i => rpow_pos_of_pos hb _, ?_, ?_⟩
  · rintro s rfl; exact h.2.2.2
  · rintro o t fast slow rfl
    obtain ⟨ho, ht, hne⟩ := h.2.2.2
    exact ⟨div_pos ht ho, fun i => ramp_in_unit_interval _ _ _ hne, fun w h1 h2 =>
      sub_pos.mpr (lt_of_le_of_ne (by linarith) hne)⟩

-- Status: proved
/-- **The default attention factor** is `sqrt (ln target / ln original)`, so it is positive whenever both
lengths are above 1. For a target of 1 it is 0, and for an original length of 1 its divisor is 0: `new`
refuses both. -/
theorem default_factor_is_positive (o t : ℕ) (ho : 2 ≤ o) (ht : 1 ≤ t) :
    defaultFactor o t = √(Real.log t / Real.log o) ∧ (0 < defaultFactor o t ↔ 2 ≤ t) ∧
      Real.log ((1 : ℕ) : ℝ) = 0 := by
  have hlo : 0 < Real.log o := Real.log_pos (by exact_mod_cast ho)
  have hto : (0 : ℝ) < t := by exact_mod_cast ht
  have e : defaultFactor o t = √(Real.log t / Real.log o) := by
    rw [defaultFactor, Real.log_div hto.ne' (by positivity)]
    congr 1; field_simp; ring
  refine ⟨e, ?_, by simp⟩
  rw [e, Real.sqrt_pos, div_pos_iff_of_pos_right hlo, Real.log_pos_iff hto.le]
  exact_mod_cast Iff.rfl

end ProvableContracts.Rope.ScaledFrequencies
