import ProvableContracts.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Tactic

/-!
# SLERP: `apr merge --strategy slerp` and `nuslerp`

Code: `aprender-core/src/format/converter/ties_merge.rs` (`slerp_t`, as repaired), `merge.rs`
(`slerp_vectors`, `lerp_vectors`, `vector_norm`), `advanced_merge.rs` (`nuslerp_vectors`,
`nlerp_vectors`). A tensor is one flat vector. Everything is over the real numbers; the code
computes in f64 and rounds the result to f32. One place where that matters is named: the sine of
the angle between opposite vectors is 0 here and `1.2e-16` in f64.
-/

namespace ProvableContracts.Models

open Real

/-! ## Which share belongs to which model -/

/-- `slerp_t`: the share of the SECOND model. No weights: one half. One weight `w`: `w` belongs to
the first model, so `1 - w`. Two weights: the second over the sum. Everything else, and a share
outside `0 .. 1`, is refused. -/
noncomputable def slerpShare : Option (List ℝ) → Option ℝ
  | none => some (1 / 2)
  | some [w] => if 0 ≤ 1 - w ∧ 1 - w ≤ 1 then some (1 - w) else none
  | some [a, b] => if 0 ≤ a ∧ 0 ≤ b ∧ a + b ≠ 0 then some (b / (a + b)) else none
  | some _ => none

/-- Before the repair: the first weight itself was the share of the second model. -/
noncomputable def oldSlerpShare : Option (List ℝ) → ℝ
  | some (w :: _) => w
  | _ => 1 / 2

/-- The share is always between 0 and 1. -/
theorem slerpShare_mem (ws : Option (List ℝ)) (t : ℝ) (h : slerpShare ws = some t) :
    0 ≤ t ∧ t ≤ 1 := by
  unfold slerpShare at h
  split at h
  · obtain rfl := Option.some.inj h; norm_num
  · split_ifs at h with hw
    obtain rfl := Option.some.inj h; exact hw
  · rename_i a b
    split_ifs at h with hw
    obtain rfl := Option.some.inj h
    have hp : 0 < a + b := lt_of_le_of_ne (add_nonneg hw.1 hw.2.1) (Ne.symm hw.2.2)
    exact ⟨div_nonneg hw.2.1 hp.le, (div_le_one hp).mpr (by linarith [hw.1])⟩
  · simp at h

/-! ## The formula -/

variable {n : ℕ}

/-- `vector_norm`. -/
noncomputable def vecNorm (v : Fin n → ℝ) : ℝ := √(∑ i, v i ^ 2)

/-- `lerp_vectors`. -/
def lerpVec (a b : Fin n → ℝ) (t : ℝ) (i : Fin n) : ℝ := a i * (1 - t) + b i * t

/-- `cos_omega`, with the clamp to `-1 .. 1`. -/
noncomputable def cosOmega (a b : Fin n → ℝ) : ℝ :=
  max (-1) (min 1 ((∑ i, a i * b i) / (vecNorm a * vecNorm b)))

/-- The arc from `a` to `b`, `w` being the angle between them. -/
noncomputable def slerpArc (w : ℝ) (a b : Fin n → ℝ) (t : ℝ) (i : Fin n) : ℝ :=
  sin ((1 - t) * w) / sin w * a i + sin (t * w) / sin w * b i

/-- `slerp_vectors`: a straight blend when one vector is (nearly) zero or the two are nearly
parallel, the arc otherwise. -/
noncomputable def slerp (a b : Fin n → ℝ) (t : ℝ) : Fin n → ℝ :=
  if vecNorm a < 1 / 10 ^ 12 ∨ vecNorm b < 1 / 10 ^ 12 then lerpVec a b t
  else if |arccos (cosOmega a b)| < 1 / 10 ^ 6 then lerpVec a b t
  else slerpArc (arccos (cosOmega a b)) a b t

private lemma sin_pos_of (w : ℝ) (h0 : 0 < w) (h1 : w ≤ π) (h2 : w ≠ π) : sin w ≠ 0 :=
  (sin_pos_of_pos_of_lt_pi h0 (lt_of_le_of_ne h1 h2)).ne'

private lemma angle_pos (c : ℝ) (h : ¬ |arccos c| < 1 / 10 ^ 6) : 0 < arccos c := by
  rw [abs_of_nonneg (arccos_nonneg c), not_lt] at h
  exact lt_of_lt_of_le (by positivity) h

/-- Share 0 gives the first model. `hopp`: the vectors do not point in exactly opposite directions;
there the sine is 0 (see the last section). -/
theorem slerp_first (a b : Fin n → ℝ) (hopp : arccos (cosOmega a b) ≠ π) : slerp a b 0 = a := by
  funext i
  unfold slerp
  split_ifs with h1 h2
  · simp [lerpVec]
  · simp [lerpVec]
  · simp [slerpArc, div_self (sin_pos_of _ (angle_pos _ h2) (arccos_le_pi _) hopp)]

private lemma cosOmega_comm (a b : Fin n → ℝ) : cosOmega b a = cosOmega a b := by
  simp only [cosOmega, mul_comm (vecNorm b), mul_comm (b _)]

/-- Exchanging the two models together with their shares gives the same result, always. -/
theorem slerp_swap (a b : Fin n → ℝ) (t : ℝ) : slerp b a (1 - t) = slerp a b t := by
  funext i
  simp only [slerp, cosOmega_comm a b, or_comm (a := vecNorm b < _)]
  split_ifs <;> simp only [lerpVec, slerpArc, sub_sub_cancel] <;> ring

/-- Share 1 gives the second model. -/
theorem slerp_second (a b : Fin n → ℝ) (hopp : arccos (cosOmega a b) ≠ π) : slerp a b 1 = b := by
  rw [← slerp_swap, sub_self, slerp_first]; rwa [cosOmega_comm]

/-- `apr merge --strategy slerp` for one tensor: the share from the weights, then the formula. -/
noncomputable def slerpMerge (ws : Option (List ℝ)) (a b : Fin n → ℝ) : Option (Fin n → ℝ) :=
  (slerpShare ws).map (slerp a b)

/-- The first weight belongs to the first model: weights `w, 0` (or the single weight 1) give the
first model back, weights `0, w` the second. -/
theorem slerpMerge_first_weight (a b : Fin n → ℝ) (w : ℝ) (hw : 0 < w)
    (hopp : arccos (cosOmega a b) ≠ π) :
    slerpMerge (some [w, 0]) a b = some a ∧ slerpMerge (some [1]) a b = some a ∧
      slerpMerge (some [0, w]) a b = some b := by
  refine ⟨?_, ?_, ?_⟩
  · simp [slerpMerge, slerpShare, hw.le, hw.ne', slerp_first a b hopp]
  · simp [slerpMerge, slerpShare, slerp_first a b hopp]
  · simp [slerpMerge, slerpShare, hw.le, hw.ne', slerp_second a b hopp]

/-- The order of the two models, each with its weight, does not matter; also not for what is
refused. -/
theorem slerpMerge_order (a b : Fin n → ℝ) (u v : ℝ) :
    slerpMerge (some [u, v]) a b = slerpMerge (some [v, u]) b a := by
  by_cases h : 0 ≤ u ∧ 0 ≤ v ∧ u + v ≠ 0
  · have h' : 0 ≤ v ∧ 0 ≤ u ∧ v + u ≠ 0 := ⟨h.2.1, h.1, by rw [add_comm]; exact h.2.2⟩
    have e : u / (v + u) = 1 - v / (u + v) := by
      have := h.2.2; rw [add_comm v u]; field_simp; ring
    simp only [slerpMerge, slerpShare, if_pos h, if_pos h', Option.map_some, e, slerp_swap]
  · have h' : ¬ (0 ≤ v ∧ 0 ≤ u ∧ v + u ≠ 0) := fun k =>
      h ⟨k.2.1, k.1, by rw [add_comm]; exact k.2.2⟩
    simp only [slerpMerge, slerpShare, if_neg h, if_neg h', Option.map_none]

/-! ## Length 1 stays length 1 -/

private lemma sum_blend (a b : Fin n → ℝ) (x y : ℝ) :
    ∑ i, (x * a i + y * b i) ^ 2 =
      x ^ 2 * ∑ i, a i ^ 2 + 2 * x * y * ∑ i, a i * b i + y ^ 2 * ∑ i, b i ^ 2 := by
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

private lemma unit_sum {a : Fin n → ℝ} (ha : vecNorm a = 1) : ∑ i, a i ^ 2 = 1 := by
  have := Real.sq_sqrt (Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => sq_nonneg (a i))
  rw [vecNorm] at ha; rw [← this, ha, one_pow]

private lemma unit_cos {a b : Fin n → ℝ} (ha : vecNorm a = 1) (hb : vecNorm b = 1) :
    cosOmega a b = ∑ i, a i * b i ∧ cos (arccos (cosOmega a b)) = ∑ i, a i * b i := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b
  rw [unit_sum ha, unit_sum hb, mul_one] at h
  obtain ⟨h1, h2⟩ := abs_le.mp ((sq_le_one_iff_abs_le_one _).mp h)
  have e : cosOmega a b = ∑ i, a i * b i := by
    rw [cosOmega, ha, hb, mul_one, div_one, min_eq_right h2, max_eq_right h1]
  exact ⟨e, by rw [e, cos_arccos h1 h2]⟩

private lemma arc_unit {a b : Fin n → ℝ} (ha : vecNorm a = 1) (hb : vecNorm b = 1) (t : ℝ)
    (hs : sin (arccos (cosOmega a b)) ≠ 0) :
    vecNorm (slerpArc (arccos (cosOmega a b)) a b t) = 1 := by
  set w := arccos (cosOmega a b)
  have hc : ∑ i, a i * b i = cos ((1 - t) * w + t * w) := by
    rw [← (unit_cos ha hb).2]; congr 1; ring
  have hw : sin w = sin ((1 - t) * w + t * w) := by congr 1; ring
  have e : ∑ i, slerpArc w a b t i ^ 2 = 1 := by
    simp only [slerpArc]
    rw [sum_blend, unit_sum ha, unit_sum hb, hc]
    have key : sin ((1 - t) * w) ^ 2 + 2 * sin ((1 - t) * w) * sin (t * w) *
        cos ((1 - t) * w + t * w) + sin (t * w) ^ 2 = sin w ^ 2 := by
      rw [hw, cos_add, sin_add]
      linear_combination (-sin ((1 - t) * w) ^ 2) * sin_sq_add_cos_sq (t * w) +
        (-sin (t * w) ^ 2) * sin_sq_add_cos_sq ((1 - t) * w)
    generalize cos ((1 - t) * w + t * w) = c at key ⊢
    generalize sin ((1 - t) * w) = p at key ⊢
    generalize sin (t * w) = q at key ⊢
    generalize sin w = s at key hs ⊢
    field_simp
    linear_combination key
  rw [vecNorm, e, sqrt_one]

/-- Two vectors of length 1 that are neither nearly parallel nor opposite: the result has length 1,
for every share. -/
theorem slerp_unit (a b : Fin n → ℝ) (t : ℝ) (ha : vecNorm a = 1) (hb : vecNorm b = 1)
    (hpar : ¬ |arccos (cosOmega a b)| < 1 / 10 ^ 6) (hopp : arccos (cosOmega a b) ≠ π) :
    vecNorm (slerp a b t) = 1 := by
  have h1 : ¬ (vecNorm a < 1 / 10 ^ 12 ∨ vecNorm b < 1 / 10 ^ 12) := by rw [ha, hb]; norm_num
  rw [slerp, if_neg h1, if_neg hpar]
  exact arc_unit ha hb t (sin_pos_of _ (angle_pos _ hpar) (arccos_le_pi _) hopp)

/-- Nearly parallel vectors of length 1 are blended in a straight line; the squared length is then
at most 1 and at least `1 - 1/10^12`, far below the rounding of f32. -/
theorem slerp_parallel (a b : Fin n → ℝ) (t : ℝ) (ha : vecNorm a = 1) (hb : vecNorm b = 1)
    (h0 : 0 ≤ t) (h1 : t ≤ 1) (hpar : |arccos (cosOmega a b)| < 1 / 10 ^ 6) :
    1 - 1 / 10 ^ 12 ≤ vecNorm (slerp a b t) ^ 2 ∧ vecNorm (slerp a b t) ^ 2 ≤ 1 := by
  have hn : ¬ (vecNorm a < 1 / 10 ^ 12 ∨ vecNorm b < 1 / 10 ^ 12) := by rw [ha, hb]; norm_num
  rw [slerp, if_neg hn, if_pos hpar]
  have e : vecNorm (lerpVec a b t) ^ 2 = 1 - 2 * (t * (1 - t)) * (1 - ∑ i, a i * b i) := by
    rw [vecNorm, Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg _)]
    have : ∀ i, lerpVec a b t i = (1 - t) * a i + t * b i := fun i => by unfold lerpVec; ring
    simp only [this]
    rw [sum_blend, unit_sum ha, unit_sum hb]; ring
  obtain ⟨-, hc⟩ := unit_cos ha hb
  have h2 := Real.one_sub_sq_div_two_le_cos (x := arccos (cosOmega a b))
  have h3 : arccos (cosOmega a b) ^ 2 ≤ (1 / 10 ^ 6) ^ 2 := sq_le_sq' (by
    linarith [(abs_lt.mp hpar).1]) (abs_lt.mp hpar).2.le
  have h4 := cos_le_one (arccos (cosOmega a b))
  rw [hc] at h2 h4
  have h5 : 0 ≤ t * (1 - t) := mul_nonneg h0 (by linarith)
  have h6 : t * (1 - t) ≤ 1 := by nlinarith
  rw [e]
  constructor
  · have : 2 * (t * (1 - t)) * (1 - ∑ i, a i * b i) ≤ 2 * 1 * (1 / 2 * (1 / 10 ^ 6) ^ 2) :=
      mul_le_mul (by linarith) (by linarith) (by linarith) (by norm_num)
    norm_num at this ⊢; linarith
  · have := mul_nonneg h5 (sub_nonneg.mpr h4); linarith

/-! ## NuSLERP -/

/-- `nlerp_vectors`: the straight blend, stretched to the blended length unless it is (nearly) 0. -/
noncomputable def nlerp (a b : Fin n → ℝ) (t : ℝ) : Fin n → ℝ :=
  if vecNorm (lerpVec a b t) < 1 / 10 ^ 12 then lerpVec a b t
  else fun i => lerpVec a b t i * (((1 - t) * vecNorm a + t * vecNorm b) / vecNorm (lerpVec a b t))

/-- Wherever the blend is not nearly 0, NuSLERP's straight case gives exactly the blended length:
1 for vectors of length 1. -/
theorem nlerp_length (a b : Fin n → ℝ) (t : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ 1)
    (h : ¬ vecNorm (lerpVec a b t) < 1 / 10 ^ 12) :
    vecNorm (nlerp a b t) = (1 - t) * vecNorm a + t * vecNorm b := by
  have hp : 0 < vecNorm (lerpVec a b t) := lt_of_lt_of_le (by positivity) (not_lt.mp h)
  have hT : 0 ≤ (1 - t) * vecNorm a + t * vecNorm b :=
    add_nonneg (mul_nonneg (by linarith) (sqrt_nonneg _)) (mul_nonneg h0 (sqrt_nonneg _))
  rw [nlerp, if_neg h]
  simp only [vecNorm, mul_pow, ← Finset.sum_mul] at *
  rw [Real.sqrt_mul (Finset.sum_nonneg fun i _ => sq_nonneg _), Real.sqrt_sq (div_nonneg hT hp.le),
    mul_div_cancel₀ _ hp.ne']

/-- Opposite vectors with equal shares: the blend is 0 and stays 0. NuSLERP writes an empty tensor
where a and its mirror image were merged. -/
theorem nlerp_opposite_half (a : Fin n → ℝ) : nlerp a (fun i => -a i) (1 / 2) = fun _ => 0 := by
  have h : lerpVec a (fun i => -a i) (1 / 2) = fun _ => 0 := by funext i; unfold lerpVec; ring
  rw [nlerp, h]; simp

/-! ## Exactly opposite vectors: what the code does -/

/-- For opposite directions the angle is `π`. Its sine is 0 on paper and some tiny `s ≠ 0` in f64,
so the code does not divide by zero and does not notice. Both coefficients are then
`sin (t π) / s`: the code writes the plain SUM of the two tensors times that. (The two sines above
the line are rounded too, which moves the result by about the size of the tensors. For shares 0
and 1 the code still gives the first and the second model, `s / s` being 1.) -/
theorem slerp_opposite (s x y t : ℝ) :
    sin ((1 - t) * π) / s * x + sin (t * π) / s * y = sin (t * π) / s * (x + y) := by
  have : sin ((1 - t) * π) = sin (t * π) := by
    rw [show (1 - t) * π = π - t * π by ring, sin_pi_sub]
  rw [this]; ring

/-- Numbers: the tensors `[1]` and `[-2]`, equal shares, and the f64 sine `1.2247e-16`, which is at
most `1.3e-16`. The merged weight is below `-7 * 10^15`. -/
theorem slerp_opposite_blows_up (s : ℝ) (h0 : 0 < s) (h1 : s ≤ 13 / 10 ^ 17) :
    sin ((1 - 1 / 2) * π) / s * 1 + sin (1 / 2 * π) / s * (-2) < -(7 * 10 ^ 15) := by
  rw [slerp_opposite s 1 (-2) (1 / 2), show (1 / 2 : ℝ) * π = π / 2 by ring, sin_pi_div_two]
  have : 7 * 10 ^ 15 < 1 / s := by rw [lt_div_iff₀ h0]; norm_num at h1 ⊢; linarith
  linarith

/-! ## Numbers -/

/-- The vector `[1, 0]`. -/
noncomputable def unitX : Fin 2 → ℝ := ![1, 0]
/-- The vector `[0, 1]`. -/
noncomputable def unitY : Fin 2 → ℝ := ![0, 1]

private lemma right_angle :
    vecNorm unitX = 1 ∧ vecNorm unitY = 1 ∧ arccos (cosOmega unitX unitY) = π / 2 := by
  have h1 : vecNorm unitX = 1 := by simp [vecNorm, unitX]
  have h2 : vecNorm unitY = 1 := by simp [vecNorm, unitY]
  refine ⟨h1, h2, ?_⟩
  rw [(unit_cos h1 h2).1]; simp [unitX, unitY]

/-- `[1, 0]` and `[0, 1]` meet every condition above. -/
example : slerpMerge (some [3, 0]) unitX unitY = some unitX ∧
    vecNorm (slerp unitX unitY (1 / 3)) = 1 := by
  obtain ⟨h1, h2, h3⟩ := right_angle
  have hp := Real.two_le_pi
  refine ⟨(slerpMerge_first_weight unitX unitY 3 (by norm_num) ?_).1,
    slerp_unit unitX unitY _ h1 h2 ?_ ?_⟩
  · rw [h3]; linarith
  · rw [h3, abs_of_pos (by positivity)]; norm_num; linarith
  · rw [h3]; linarith

/-- The old code swapped the models: `--weights 1,0` gave the second one, not the first. -/
theorem old_slerp_swapped :
    slerp unitX unitY (oldSlerpShare (some [1, 0])) = unitY ∧
      slerpMerge (some [1, 0]) unitX unitY = some unitX ∧ unitX ≠ unitY := by
  obtain ⟨-, -, h3⟩ := right_angle
  have hopp : arccos (cosOmega unitX unitY) ≠ π := by rw [h3]; linarith [pi_pos]
  refine ⟨slerp_second unitX unitY hopp,
    (slerpMerge_first_weight unitX unitY 1 one_pos hopp).1, fun h => ?_⟩
  have := congrFun h 0; simp [unitX, unitY] at this

end ProvableContracts.Models
