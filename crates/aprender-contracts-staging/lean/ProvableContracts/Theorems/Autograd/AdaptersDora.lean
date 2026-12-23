import ProvableContracts.Theorems.Autograd.Adapters
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Autograd and Structural Theorems for DoRA Adapters

Proves `RightBackward`, merge equivalence, initialization, and refutations of wrong backward
rules for `DoRALayer` (`crates/aprender-train/src/lora/dora.rs`: `normalize_rows`,
`DoRALayer::new`, `DoRALayer::forward`, `DoRALayer::merge_to_f32`).

Matrix indexing: a row-major `[rows, cols]` flat `Vec<f32>` is indexed by
`(i, j) : Fin rows × Fin cols`, corresponding to flat index `i.val * cols + j.val`.
-/

namespace ProvableContracts.Autograd

open Finset

section DoraDefs

/-- Effective weight `E = W + s B A` (`DoRALayer::forward`, `::merge_to_f32`, `lora/dora.rs`).
    `(i, j)` = flat `i * d_in + j`. -/
def doraEff {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) : Fin d_out × Fin d_in → ℝ :=
  loraMerge W A B s

/-- Row Euclidean norm `‖E[i, :]‖₂` (`normalize_rows`, `compute_effective_row_norms`,
    `lora/dora.rs`). -/
noncomputable def rowNorm {d_out d_in : ℕ}
    (E : Fin d_out × Fin d_in → ℝ) (i : Fin d_out) : ℝ :=
  Real.sqrt (∑ j : Fin d_in, E (i, j) ^ 2)

/-- Floored row norm `n_i = max(‖E[i, :]‖₂, eps)` (`norms[i].max(1e-8)` in `lora/dora.rs`). -/
noncomputable def flooredRowNorm {d_out d_in : ℕ}
    (E : Fin d_out × Fin d_in → ℝ) (eps : ℝ) (i : Fin d_out) : ℝ :=
  max (rowNorm E i) eps

/-- Underlying LoRA output `y = self.lora.forward(x)` (`DoRALayer::forward`, `lora/dora.rs`;
    dropout is `0` in `DoRALayer::new`). -/
def doraY {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s : ℝ) (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  loraForward W A B s (fun _ => 1) x

/-- `DoRALayer::forward` + `normalize_rows` (`lora/dora.rs`): `out_i = m_i * (y_i / n_i)`. -/
noncomputable def doraForward {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ)
    (s eps : ℝ) (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  fun i => m i * (doraY W A B s x i / flooredRowNorm (doraEff W A B s) eps i)

/-- Merged weight `m_i * E(i, j) / n_i` (`DoRALayer::merge_to_f32`, `lora/dora.rs`). -/
noncomputable def doraMerged {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ)
    (s eps : ℝ) : Fin d_out × Fin d_in → ℝ :=
  fun (i, j) => m i * doraEff W A B s (i, j) / flooredRowNorm (doraEff W A B s) eps i

/-- Gradient `ge` w.r.t. `E` in `normalize_rows` (`lora/dora.rs`): differentiates through the row
    norm when `‖E[i, :]‖₂ > eps`, and is `0` otherwise. -/
noncomputable def doraGe {d_out d_in : ℕ}
    (m y : Fin d_out → ℝ) (E : Fin d_out × Fin d_in → ℝ) (eps : ℝ)
    (g : Fin d_out → ℝ) : Fin d_out × Fin d_in → ℝ :=
  fun (i, j) =>
    let n := flooredRowNorm E eps i
    let dn := if rowNorm E i > eps then E (i, j) / n else 0
    (-g i) * m i * y i / (n * n) * dn

/-- Backward for `m` (`gm` in `normalize_rows`, `lora/dora.rs`): `g_i * y_i / n_i`. -/
noncomputable def doraBwdM {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin d_out → ℝ :=
  fun i => g i * doraY W A B s x i / flooredRowNorm (doraEff W A B s) eps i

/-- Backward for `x` (`DoRALayer::forward` + `normalize_rows`, `lora/dora.rs`). -/
noncomputable def doraBwdX {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ)
    (g : Fin d_out → ℝ) : Fin d_in → ℝ :=
  loraBwdX W A B s (fun _ => 1)
    (fun i => g i * m i / flooredRowNorm (doraEff W A B s) eps i)

/-- Backward for `A` (`DoRALayer::forward` + `normalize_rows`, `lora/dora.rs`): sums `gy` and
    `ge` branches. `(k, j)` = flat `k * d_in + j`. -/
noncomputable def doraBwdA {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin r × Fin d_in → ℝ :=
  fun (k, j) =>
    let E := doraEff W A B s
    let gy := fun i => g i * m i / flooredRowNorm E eps i
    let ge := doraGe m (doraY W A B s x) E eps g
    (∑ i : Fin d_out, B (i, k) * (s * gy i)) * x j +
      ∑ i : Fin d_out, B (i, k) * (s * ge (i, j))

/-- Backward for `B` (`DoRALayer::forward` + `normalize_rows`, `lora/dora.rs`): sums `gy` and
    `ge` branches. `(i, k)` = flat `i * r + k`. -/
noncomputable def doraBwdB {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin d_out × Fin r → ℝ :=
  fun (i, k) =>
    let E := doraEff W A B s
    let gy := fun i => g i * m i / flooredRowNorm E eps i
    let ge := doraGe m (doraY W A B s x) E eps g
    (s * gy i) * (∑ j : Fin d_in, A (k, j) * x j) +
      ∑ j : Fin d_in, (s * ge (i, j)) * A (k, j)

/-- Wrong DoRA backward for `A` treating `n` as constant (drops `ge`, `lora/dora.rs`). -/
noncomputable def doraConstNormBwdA {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin r × Fin d_in → ℝ :=
  fun (k, j) =>
    let gy := fun i => g i * m i / flooredRowNorm (doraEff W A B s) eps i
    (∑ i : Fin d_out, B (i, k) * (s * gy i)) * x j

/-- Wrong DoRA backward for `B` treating `n` as constant (drops `ge`, `lora/dora.rs`). -/
noncomputable def doraConstNormBwdB {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (g : Fin d_out → ℝ) : Fin d_out × Fin r → ℝ :=
  fun (i, k) =>
    let gy := fun i => g i * m i / flooredRowNorm (doraEff W A B s) eps i
    (s * gy i) * (∑ j : Fin d_in, A (k, j) * x j)

end DoraDefs

section DoraCalculusHelpers

private lemma hasFDerivAt_finset_sum {α ι : Type*} [Fintype ι] (s : Finset α)
    (f : α → (ι → ℝ) → ℝ) (f' : α → (ι → ℝ) →L[ℝ] ℝ) (x : ι → ℝ)
    (hf : ∀ a ∈ s, HasFDerivAt (f a) (f' a) x) :
    HasFDerivAt (fun y => ∑ a ∈ s, f a y) (∑ a ∈ s, f' a) x := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact hasFDerivAt_const (0 : ℝ) x
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hf a (Finset.mem_insert_self a s)).add
      (ih (fun b hb => hf b (Finset.mem_insert_of_mem hb)))

private lemma hasFDerivAt_mul_div {ι : Type*} [Fintype ι]
    {y n : (ι → ℝ) → ℝ} {y' n' : (ι → ℝ) →L[ℝ] ℝ} {x : ι → ℝ}
    (c : ℝ) (hy : HasFDerivAt y y' x) (hn : HasFDerivAt n n' x) (hn0 : n x ≠ 0) :
    HasFDerivAt (fun q => c * (y q / n q))
      ((c / n x) • y' + (-c * y x / (n x * n x)) • n') x := by
  have hinv : HasFDerivAt (fun q => (n q)⁻¹) (_ : (ι → ℝ) →L[ℝ] ℝ) x :=
    HasDerivAt.comp_hasFDerivAt x (hasDerivAt_inv hn0) hn
  have hsc := HasFDerivAt.const_smul (hy.smul hinv) c
  have hfun : (fun q => c * (y q / n q)) = fun q => c • (y q • (n q)⁻¹) := by
    funext q; simp only [smul_eq_mul, div_eq_mul_inv]
  rw [hfun]
  convert hsc using 1
  ext v
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.smulRight_apply, smul_eq_mul]
  rw [← pow_two (n x), div_eq_mul_inv, div_eq_mul_inv]
  ring

private lemma hasFDerivAt_max_sqrt {ι : Type*} [Fintype ι]
    {S : (ι → ℝ) → ℝ} {S' : (ι → ℝ) →L[ℝ] ℝ} {x : ι → ℝ} {eps : ℝ}
    (heps : 0 < eps) (hS : HasFDerivAt S S' x) (hne : Real.sqrt (S x) ≠ eps) :
    HasFDerivAt (fun q => max (Real.sqrt (S q)) eps)
      (if Real.sqrt (S x) > eps then (2 * Real.sqrt (S x))⁻¹ • S' else 0) x := by
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · rw [if_neg (not_lt.mpr (le_of_lt hlt))]
    have hcont : ContinuousAt (fun q => Real.sqrt (S q)) x :=
      Real.continuous_sqrt.continuousAt.comp hS.continuousAt
    have heq : (fun q => max (Real.sqrt (S q)) eps) =ᶠ[nhds x] fun _ => eps :=
      (hcont.eventually (Iio_mem_nhds hlt)).mono (fun _ h => max_eq_right (le_of_lt h))
    have hc : HasFDerivAt (fun _ : ι → ℝ => eps) (0 : (ι → ℝ) →L[ℝ] ℝ) x :=
      hasFDerivAt_const eps x
    exact hc.congr_of_eventuallyEq heq
  · rw [if_pos hgt]
    have hpos : 0 < S x := Real.sqrt_pos.mp (lt_trans heps hgt)
    have hsqrt : HasFDerivAt (fun q => Real.sqrt (S q)) (_ : (ι → ℝ) →L[ℝ] ℝ) x :=
      HasDerivAt.comp_hasFDerivAt x (Real.hasDerivAt_sqrt (ne_of_gt hpos)) hS
    have hN : HasFDerivAt (fun q => Real.sqrt (S q)) ((2 * Real.sqrt (S x))⁻¹ • S') x := by
      convert hsqrt using 1
      ext v
      simp only [ContinuousLinearMap.smul_apply, smul_eq_mul]
      ring
    have heq : (fun q => max (Real.sqrt (S q)) eps) =ᶠ[nhds x] fun q => Real.sqrt (S q) :=
      (hN.continuousAt.eventually (Ioi_mem_nhds hgt)).mono (fun _ h => max_eq_left (le_of_lt h))
    exact hN.congr_of_eventuallyEq heq

private lemma inv_two_mul_cancel (n e : ℝ) (hn : n ≠ 0) :
    (2 * n)⁻¹ * (2 * e) = e / n := by
  rw [div_eq_mul_inv]
  have h2n : 2 * n ≠ 0 := mul_ne_zero two_ne_zero hn
  apply mul_left_cancel₀ h2n
  calc 2 * n * ((2 * n)⁻¹ * (2 * e))
      = (2 * n * (2 * n)⁻¹) * (2 * e) := by ring
    _ = 1 * (2 * e) := by rw [mul_inv_cancel₀ h2n]
    _ = 2 * (n * n⁻¹) * e := by rw [mul_inv_cancel₀ hn]; ring
    _ = 2 * n * (e * n⁻¹) := by ring

private lemma hasFDerivAt_normalize_rows {ι : Type*} [Fintype ι] {d_out d_in : ℕ}
    {E : (ι → ℝ) → Fin d_out × Fin d_in → ℝ}
    {E' : Fin d_out → Fin d_in → (ι → ℝ) →L[ℝ] ℝ}
    {y : (ι → ℝ) → Fin d_out → ℝ}
    {y' : Fin d_out → (ι → ℝ) →L[ℝ] ℝ}
    {q₀ : ι → ℝ} (m g : Fin d_out → ℝ) {eps : ℝ}
    (heps : 0 < eps) (hfloor : ∀ i : Fin d_out, rowNorm (E q₀) i ≠ eps)
    (hE : ∀ i j, HasFDerivAt (fun q => E q (i, j)) (E' i j) q₀)
    (hy : ∀ i, HasFDerivAt (fun q => y q i) (y' i) q₀) :
    HasFDerivAt
      (fun q => ∑ i : Fin d_out, g i * (m i * (y q i / flooredRowNorm (E q) eps i)))
      (∑ i : Fin d_out,
        ((g i * m i / flooredRowNorm (E q₀) eps i) • y' i +
          ∑ j : Fin d_in, doraGe m (y q₀) (E q₀) eps g (i, j) • E' i j))
      q₀ := by
  refine hasFDerivAt_finset_sum Finset.univ _ _ q₀ fun i _ => ?_
  have hsq : ∀ j ∈ (Finset.univ : Finset (Fin d_in)),
      HasFDerivAt (fun q => E q (i, j) ^ 2) ((2 * E q₀ (i, j)) • E' i j) q₀ := by
    intro j _
    have hf : (fun q => E q (i, j) ^ 2) = fun q => E q (i, j) • E q (i, j) := by
      funext q; rw [pow_two, smul_eq_mul]
    rw [hf]
    convert (hE i j).smul (hE i j) using 1
    ext v
    simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
      ContinuousLinearMap.smulRight_apply, smul_eq_mul]
    ring
  have hS := hasFDerivAt_finset_sum Finset.univ
    (fun j q => E q (i, j) ^ 2) (fun j => (2 * E q₀ (i, j)) • E' i j) q₀ hsq
  have hn : HasFDerivAt (fun q => flooredRowNorm (E q) eps i)
      (if rowNorm (E q₀) i > eps then
        (2 * rowNorm (E q₀) i)⁻¹ • ∑ j : Fin d_in, (2 * E q₀ (i, j)) • E' i j
      else 0) q₀ :=
    hasFDerivAt_max_sqrt heps hS (hfloor i)
  have hn0 : flooredRowNorm (E q₀) eps i ≠ 0 :=
    ne_of_gt (lt_of_lt_of_le heps (le_max_right _ _))
  have hdiv := hasFDerivAt_mul_div (g i * m i) (hy i) hn hn0
  have hfun : (fun q => g i * (m i * (y q i / flooredRowNorm (E q) eps i))) =
      fun q => (g i * m i) * (y q i / flooredRowNorm (E q) eps i) := by
    funext q; ring
  rw [hfun]
  convert hdiv using 1
  congr 1
  ext v
  by_cases hgt : rowNorm (E q₀) i > eps
  · have hmax : flooredRowNorm (E q₀) eps i = rowNorm (E q₀) i := max_eq_left (le_of_lt hgt)
    have hrne : rowNorm (E q₀) i ≠ 0 := ne_of_gt (lt_trans heps hgt)
    rw [if_pos hgt, clm_sum_apply, ContinuousLinearMap.smul_apply,
      ContinuousLinearMap.smul_apply, clm_sum_apply]
    simp only [ContinuousLinearMap.smul_apply, smul_eq_mul]
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [doraGe, if_pos hgt, hmax]
    rw [← inv_two_mul_cancel (rowNorm (E q₀) i) (E q₀ (i, j)) hrne]
    ring
  · rw [if_neg hgt, ContinuousLinearMap.smul_apply, ContinuousLinearMap.zero_apply, smul_zero,
      clm_sum_apply]
    refine Finset.sum_eq_zero fun _ _ => ?_
    simp only [doraGe, if_neg hgt, ContinuousLinearMap.smul_apply, smul_eq_mul, mul_zero,
      zero_mul]

private lemma dora_ex_hfloor :
    ∀ i : Fin 2, rowNorm (doraEff (fun p : Fin 2 × Fin 1 => if p.1.val = 0 then (3 : ℝ) else 0)
      (fun _ : Fin 1 × Fin 1 => (1 : ℝ)) (0 : Fin 2 × Fin 1 → ℝ) 1) i ≠ 1 := by
  intro ⟨i, hi⟩
  match i, hi with
  | 0, _ =>
    simp only [rowNorm, doraEff, loraMerge, Fin.sum_univ_one, Pi.zero_apply, ite_true]
    rw [show (3 + 1 * (0 * 1) : ℝ) ^ 2 = (3 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    norm_num
  | 1, _ =>
    simp only [rowNorm, doraEff, loraMerge, Fin.sum_univ_one, Pi.zero_apply]
    rw [if_neg (by decide : (1 : ℕ) ≠ 0), show (0 + 1 * (0 * 1) : ℝ) ^ 2 = 0 by norm_num,
      Real.sqrt_zero]
    norm_num
  | _ + 2, h => exact absurd h (by omega)

private lemma dora_unit_rowNorm :
    rowNorm (doraEff unitMat1 unitMat1 unitMat1 1) 0 = 2 := by
  simp only [rowNorm, doraEff, loraMerge, unitMat1, Fin.sum_univ_one]
  rw [show (1 + 1 * (1 * 1) : ℝ) ^ 2 = (2 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

end DoraCalculusHelpers

/-! ## 7. DoRA Backward, Merge, Start, and Refutations (`lora/dora.rs`) -/

section DoraTheorems

/-- `DoRALayer::forward` + `normalize_rows` (`lora/dora.rs`): backward for `m` is
    `RightBackward` with no hypothesis. -/
theorem dora_backward_m {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ) :
    RightBackward (fun m' => doraForward W A B m' s eps x) (doraBwdM W A B s eps x) m := by
  intro g
  have hfun : (fun m' => ∑ i, g i * doraForward W A B m' s eps x i) =
      fun m' => ∑ i, doraBwdM W A B s eps x g i * m' i := by
    funext m'
    refine Finset.sum_congr rfl fun _ _ => ?_
    simp only [doraForward, doraBwdM]; ring
  rw [hfun]
  exact hasFDerivAt_sum_mul _ _

/-- `DoRALayer::forward` + `normalize_rows` (`lora/dora.rs`): backward for `x` is
    `RightBackward` with no hypothesis. -/
theorem dora_backward_x {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ) :
    RightBackward (fun x' => doraForward W A B m s eps x') (doraBwdX W A B m s eps) x := by
  intro g
  let gy : Fin d_out → ℝ := fun i => g i * m i / flooredRowNorm (doraEff W A B s) eps i
  have hfun : (fun x' => ∑ i, g i * doraForward W A B m s eps x' i) =
      fun x' => ∑ i, gy i * loraForward W A B s (fun _ => 1) x' i := by
    funext x'
    refine Finset.sum_congr rfl fun _ _ => ?_
    simp only [doraForward, doraY, gy]; ring
  rw [hfun]
  exact lora_backward_x W A B s (fun _ => 1) x gy

/-- `DoRALayer::forward` + `normalize_rows` (`lora/dora.rs`): backward for `A` through the row
    norm is `RightBackward` when `eps > 0` and no row norm sits on `eps`. -/
theorem dora_backward_A {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (heps : 0 < eps)
    (hfloor : ∀ i : Fin d_out, rowNorm (doraEff W A B s) i ≠ eps) :
    RightBackward (fun A' => doraForward W A' B m s eps x) (doraBwdA W A B m s eps x) A := by
  intro g
  let E' : Fin d_out → Fin d_in → (Fin r × Fin d_in → ℝ) →L[ℝ] ℝ :=
    fun i j => asMap (fun p => if p.2 = j then s * B (i, p.1) else 0)
  let y' : Fin d_out → (Fin r × Fin d_in → ℝ) →L[ℝ] ℝ :=
    fun i => asMap (fun p => s * B (i, p.1) * x p.2)
  have hE : ∀ i j, HasFDerivAt (fun A' => doraEff W A' B s (i, j)) (E' i j) A := by
    intro i j
    have hfun : (fun A' => doraEff W A' B s (i, j)) =
        fun A' => W (i, j) + ∑ p, (if p.2 = j then s * B (i, p.1) else 0) * A' p := by
      funext A'
      rw [doraEff, loraMerge, Fintype.sum_prod_type, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun _ _ => ?_
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]; ring
    rw [hfun]; exact hasFDerivAt_const_add_sum_mul _ _ _
  have hy : ∀ i, HasFDerivAt (fun A' => doraY W A' B s x i) (y' i) A := by
    intro i
    have hfun : (fun A' => doraY W A' B s x i) =
        fun A' => (∑ j, W (i, j) * x j) + ∑ p, (s * B (i, p.1) * x p.2) * A' p := by
      funext A'
      rw [doraY, loraForward, Fintype.sum_prod_type]
      congr 1
      simp only [Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    rw [hfun]; exact hasFDerivAt_const_add_sum_mul _ _ _
  have hnorm := hasFDerivAt_normalize_rows m g heps hfloor hE hy
  convert hnorm using 1
  ext dA
  rw [asMap_apply, clm_sum_apply, Fintype.sum_prod_type]
  simp only [doraBwdA, add_mul, Finset.sum_add_distrib, ContinuousLinearMap.add_apply,
    ContinuousLinearMap.smul_apply, smul_eq_mul, clm_sum_apply]
  congr 1
  · simp_rw [y', asMap_apply, Fintype.sum_prod_type]
    simp only [Finset.mul_sum, Finset.sum_mul]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => by ring
  · have hEa : ∀ i j, E' i j dA = ∑ k : Fin r, s * B (i, k) * dA (k, j) := by
      intro i j
      dsimp only [E']
      rw [asMap_apply, Fintype.sum_prod_type]
      exact Finset.sum_congr rfl fun _ _ => by
        simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    simp_rw [hEa]
    simp only [Finset.mul_sum, Finset.sum_mul]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    rw [Finset.sum_comm]
    refine (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans ?_
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => by ring

example :
    let W : Fin 2 × Fin 1 → ℝ := fun p => if p.1.val = 0 then 3 else 0
    let A : Fin 1 × Fin 1 → ℝ := fun _ => 1
    let B : Fin 2 × Fin 1 → ℝ := 0
    let m : Fin 2 → ℝ := fun _ => 1
    let x : Fin 1 → ℝ := fun _ => 2
    RightBackward (fun A' => doraForward W A' B m 1 1 x) (doraBwdA W A B m 1 1 x) A :=
  dora_backward_A _ _ _ _ 1 1 _ (by norm_num) dora_ex_hfloor

/-- `DoRALayer::forward` + `normalize_rows` (`lora/dora.rs`): backward for `B` through the row
    norm is `RightBackward` when `eps > 0` and no row norm sits on `eps`. -/
theorem dora_backward_B {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (heps : 0 < eps)
    (hfloor : ∀ i : Fin d_out, rowNorm (doraEff W A B s) i ≠ eps) :
    RightBackward (fun B' => doraForward W A B' m s eps x) (doraBwdB W A B m s eps x) B := by
  intro g
  let E' : Fin d_out → Fin d_in → (Fin d_out × Fin r → ℝ) →L[ℝ] ℝ :=
    fun i j => asMap (fun p => if p.1 = i then s * A (p.2, j) else 0)
  let y' : Fin d_out → (Fin d_out × Fin r → ℝ) →L[ℝ] ℝ :=
    fun i => asMap (fun p => if p.1 = i then s * ∑ j : Fin d_in, A (p.2, j) * x j else 0)
  have hE : ∀ i j, HasFDerivAt (fun B' => doraEff W A B' s (i, j)) (E' i j) B := by
    intro i j
    have hfun : (fun B' => doraEff W A B' s (i, j)) =
        fun B' => W (i, j) + ∑ p, (if p.1 = i then s * A (p.2, j) else 0) * B' p := by
      funext B'
      rw [doraEff, loraMerge, Fintype.sum_prod_type_right, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun _ _ => ?_
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]; ring
    rw [hfun]; exact hasFDerivAt_const_add_sum_mul _ _ _
  have hy : ∀ i, HasFDerivAt (fun B' => doraY W A B' s x i) (y' i) B := by
    intro i
    have hfun : (fun B' => doraY W A B' s x i) =
        fun B' => (∑ j, W (i, j) * x j) +
          ∑ p, (if p.1 = i then s * ∑ j, A (p.2, j) * x j else 0) * B' p := by
      funext B'
      rw [doraY, loraForward, Fintype.sum_prod_type_right, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun _ _ => ?_
      simp only [one_mul, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      ring
    rw [hfun]; exact hasFDerivAt_const_add_sum_mul _ _ _
  have hnorm := hasFDerivAt_normalize_rows m g heps hfloor hE hy
  convert hnorm using 1
  ext dB
  rw [asMap_apply, clm_sum_apply, Fintype.sum_prod_type]
  simp only [doraBwdB, add_mul, Finset.sum_add_distrib, ContinuousLinearMap.add_apply,
    ContinuousLinearMap.smul_apply, smul_eq_mul, clm_sum_apply]
  congr 1
  · refine Finset.sum_congr rfl fun _ _ => ?_
    dsimp only [y']
    rw [asMap_apply, Fintype.sum_prod_type_right, Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => ?_
    simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]; ring
  · refine Finset.sum_congr rfl fun i _ => ?_
    have hEb : ∀ j, E' i j dB = ∑ k : Fin r, s * A (k, j) * dB (i, k) := by
      intro j
      dsimp only [E']
      rw [asMap_apply, Fintype.sum_prod_type_right]
      exact Finset.sum_congr rfl fun _ _ => by
        simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    simp_rw [hEb]
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

example :
    let W : Fin 2 × Fin 1 → ℝ := fun p => if p.1.val = 0 then 3 else 0
    let A : Fin 1 × Fin 1 → ℝ := fun _ => 1
    let B : Fin 2 × Fin 1 → ℝ := 0
    let m : Fin 2 → ℝ := fun _ => 1
    let x : Fin 1 → ℝ := fun _ => 2
    RightBackward (fun B' => doraForward W A B' m 1 1 x) (doraBwdB W A B m 1 1 x) B :=
  dora_backward_B _ _ _ _ 1 1 _ (by norm_num) dora_ex_hfloor

/-- `DoRALayer::merge_to_f32` (`lora/dora.rs`): merged row times `x` equals `DoRALayer::forward`
    for every `x`. -/
theorem dora_merge_forward_eq {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ) :
    (fun i => ∑ j : Fin d_in, doraMerged W A B m s eps (i, j) * x j) =
      doraForward W A B m s eps x := by
  funext i
  have hmerge := congr_fun (lora_merge_forward_eq W A B s x) i
  simp only [doraMerged, doraForward, doraY, doraEff]
  rw [← hmerge]
  calc ∑ j : Fin d_in,
          m i * loraMerge W A B s (i, j) / flooredRowNorm (loraMerge W A B s) eps i * x j
      = ∑ j : Fin d_in, (m i / flooredRowNorm (loraMerge W A B s) eps i) *
          (loraMerge W A B s (i, j) * x j) :=
        Finset.sum_congr rfl fun _ _ => by ring
    _ = (m i / flooredRowNorm (loraMerge W A B s) eps i) *
          ∑ j : Fin d_in, loraMerge W A B s (i, j) * x j := (Finset.mul_sum _ _ _).symm
    _ = _ := by ring

/-- `DoRALayer::new` + `DoRALayer::forward` (`lora/dora.rs`): at `B = 0`,
    `m_i = max(‖W[i, :]‖₂, eps)` (`eps > 0`), output equals `W x`. -/
theorem dora_start_output {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ) (x : Fin d_in → ℝ)
    (heps : 0 < eps) (hB : B = 0) (hm : m = fun i => flooredRowNorm W eps i) :
    doraForward W A B m s eps x = fun i => ∑ j : Fin d_in, W (i, j) * x j := by
  subst hB; subst hm
  funext i
  have hE : doraEff W A 0 s = W := by funext ⟨_, _⟩; simp [doraEff, loraMerge]
  have hy : doraY W A 0 s x i = ∑ j : Fin d_in, W (i, j) * x j := by simp [doraY, loraForward]
  have hn0 : flooredRowNorm W eps i ≠ 0 := ne_of_gt (lt_of_lt_of_le heps (le_max_right _ _))
  simp only [doraForward, hE, hy]
  exact mul_div_cancel₀ _ hn0

example :
    let W : Fin 1 × Fin 1 → ℝ := fun _ => 3
    let A : Fin 1 × Fin 1 → ℝ := fun _ => 2
    let x : Fin 1 → ℝ := fun _ => 4
    doraForward W A (0 : Fin 1 × Fin 1 → ℝ) (fun i => flooredRowNorm W 1 i) 1 1 x =
      fun i => ∑ j : Fin 1, W (i, j) * x j :=
  dora_start_output _ _ 0 _ 1 1 _ (by norm_num) rfl rfl

/-- `DoRALayer::new` + `DoRALayer::forward` (`lora/dora.rs`): at `B = 0`, backward for `A` is
    zero. -/
theorem dora_start_backward_A_zero {d_out d_in r : ℕ}
    (W : Fin d_out × Fin d_in → ℝ) (A : Fin r × Fin d_in → ℝ)
    (B : Fin d_out × Fin r → ℝ) (m : Fin d_out → ℝ) (s eps : ℝ)
    (x : Fin d_in → ℝ) (g : Fin d_out → ℝ) (hB : B = 0) :
    doraBwdA W A B m s eps x g = 0 := by
  subst hB; funext ⟨_, _⟩; simp [doraBwdA]

example :
    doraBwdA (fun _ : Fin 1 × Fin 1 => (3 : ℝ)) (fun _ : Fin 1 × Fin 1 => (2 : ℝ))
      (0 : Fin 1 × Fin 1 → ℝ) (fun _ => 3) 1 1 (fun _ => 4) (fun _ => 5) = 0 :=
  dora_start_backward_A_zero _ _ 0 _ 1 1 _ _ rfl

/-- Refutation (`lora/dora.rs`): treating `n` as constant for `B` is not `RightBackward`
    (`d_in = 1`, true gradient `0` vs `1 / 2`). -/
theorem dora_const_norm_backward_B_not_right :
    ¬ RightBackward (fun B' => doraForward unitMat1 unitMat1 B' unitVec1 1 (1 / 2) unitVec1)
        (doraConstNormBwdB unitMat1 unitMat1 unitMat1 unitVec1 1 (1 / 2) unitVec1) unitMat1 := by
  have hfloor : ∀ i : Fin 1, rowNorm (doraEff unitMat1 unitMat1 unitMat1 1) i ≠ 1 / 2 := by
    intro i; rw [Fin.eq_zero i, dora_unit_rowNorm]; norm_num
  refine not_rightBackward_of_ne (dora_backward_B _ _ _ _ 1 (1 / 2) _ (by norm_num) hfloor)
    (fun _ => 1) (0, 0) ?_
  simp only [doraBwdB, doraConstNormBwdB, doraGe, doraY, loraForward, flooredRowNorm,
    dora_unit_rowNorm, Fin.sum_univ_one]
  rw [if_pos (by norm_num : (2 : ℝ) > 1 / 2), max_eq_left (by norm_num : (1 / 2 : ℝ) ≤ 2)]
  simp only [doraEff, loraMerge, unitMat1, unitVec1, Fin.sum_univ_one]; norm_num

/-- Refutation (`lora/dora.rs`): treating `n` as constant for `A` is not `RightBackward`
    (`d_in = 1`, true gradient `0` vs `1 / 2`). -/
theorem dora_const_norm_backward_A_not_right :
    ¬ RightBackward (fun A' => doraForward unitMat1 A' unitMat1 unitVec1 1 (1 / 2) unitVec1)
        (doraConstNormBwdA unitMat1 unitMat1 unitMat1 unitVec1 1 (1 / 2) unitVec1) unitMat1 := by
  have hfloor : ∀ i : Fin 1, rowNorm (doraEff unitMat1 unitMat1 unitMat1 1) i ≠ 1 / 2 := by
    intro i; rw [Fin.eq_zero i, dora_unit_rowNorm]; norm_num
  refine not_rightBackward_of_ne (dora_backward_A _ _ _ _ 1 (1 / 2) _ (by norm_num) hfloor)
    (fun _ => 1) (0, 0) ?_
  simp only [doraBwdA, doraConstNormBwdA, doraGe, doraY, loraForward, flooredRowNorm,
    dora_unit_rowNorm, Fin.sum_univ_one]
  rw [if_pos (by norm_num : (2 : ℝ) > 1 / 2), max_eq_left (by norm_num : (1 / 2 : ℝ) ≤ 2)]
  simp only [doraEff, loraMerge, unitMat1, unitVec1, Fin.sum_univ_one]; norm_num

/-- Witness base weight `W = [[3, 0]]` for DoRA zero-backward refutation (`lora/dora.rs`). -/
def doraZeroWitnessW : Fin 1 × Fin 2 → ℝ := fun p => if p.2.val = 0 then 3 else 0

/-- Witness `A = [[0, 1]]` for DoRA zero-backward refutation (`lora/dora.rs`). -/
def doraZeroWitnessA : Fin 1 × Fin 2 → ℝ := fun p => if p.2.val = 0 then 0 else 1

/-- Witness input `x = [0, 1]` for DoRA zero-backward refutation (`lora/dora.rs`). -/
def doraZeroWitnessX : Fin 2 → ℝ := fun j => if j.val = 0 then 0 else 1

/-- Old code refutation (`lora/dora.rs` before repair): zero backward for `B` is not
    `RightBackward` (`d_in = 2`, at DoRA init, true gradient `1`). -/
theorem dora_zero_backward_B_not_right :
    ¬ RightBackward
        (fun B' : Fin 1 × Fin 1 → ℝ =>
          doraForward doraZeroWitnessW doraZeroWitnessA B' (fun _ : Fin 1 => (3 : ℝ)) 1 1
            doraZeroWitnessX)
        (fun _ _ => 0) (0 : Fin 1 × Fin 1 → ℝ) := by
  have h0 : ∀ a b : ℝ, (if (0 : Fin 2).val = 0 then a else b) = a := fun _ _ => rfl
  have h1 : ∀ a b : ℝ, (if (1 : Fin 2).val = 0 then a else b) = b := fun _ _ => rfl
  have hr : rowNorm (doraEff doraZeroWitnessW doraZeroWitnessA (0 : Fin 1 × Fin 1 → ℝ) 1) 0 =
      3 := by
    simp only [doraZeroWitnessW, doraZeroWitnessA, rowNorm, doraEff, loraMerge, Fin.sum_univ_two,
      Fin.sum_univ_one, Pi.zero_apply, h0, h1]
    rw [show (3 + 1 * (0 * 0) : ℝ) ^ 2 + (0 + 1 * (0 * 1)) ^ 2 = (3 : ℝ) ^ 2 by norm_num,
      Real.sqrt_sq (by norm_num)]
  have hfloor : ∀ i : Fin 1,
      rowNorm (doraEff doraZeroWitnessW doraZeroWitnessA (0 : Fin 1 × Fin 1 → ℝ) 1) i ≠ 1 := by
    intro i; rw [Fin.eq_zero i, hr]; norm_num
  refine not_rightBackward_of_ne
    (dora_backward_B doraZeroWitnessW doraZeroWitnessA (0 : Fin 1 × Fin 1 → ℝ)
      (fun _ => 3) 1 1 doraZeroWitnessX (by norm_num) hfloor)
    (fun _ => 1) (0, 0) ?_
  simp only [doraBwdB, doraGe, flooredRowNorm, hr]
  simp only [if_pos (by norm_num : (3 : ℝ) > 1), max_eq_left (by norm_num : (1 : ℝ) ≤ 3),
    doraY, loraForward, doraEff, loraMerge, doraZeroWitnessW, doraZeroWitnessA, doraZeroWitnessX,
    Fin.sum_univ_two, Fin.sum_univ_one, Pi.zero_apply, h0, h1]
  norm_num

/-- Old code refutation (`lora/dora.rs` before repair): zero backward for `m` is not
    `RightBackward`. -/
theorem dora_zero_backward_m_not_right :
    ¬ RightBackward
        (fun m' => doraForward unitMat1 (0 : Fin 1 × Fin 1 → ℝ) (0 : Fin 1 × Fin 1 → ℝ)
          m' 1 (1 / 2) unitVec1)
        (fun _ _ => 0) unitVec1 := by
  refine not_rightBackward_of_ne
    (dora_backward_m unitMat1 (0 : Fin 1 × Fin 1 → ℝ) (0 : Fin 1 × Fin 1 → ℝ)
      unitVec1 1 (1 / 2) unitVec1)
    (fun _ => 1) 0 ?_
  have hr : rowNorm (doraEff unitMat1 (0 : Fin 1 × Fin 1 → ℝ) (0 : Fin 1 × Fin 1 → ℝ) 1) 0 =
      1 := by
    simp only [unitMat1, rowNorm, doraEff, loraMerge, Fin.sum_univ_one, Pi.zero_apply]
    rw [show (1 + 1 * (0 * 0) : ℝ) ^ 2 = (1 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  simp only [doraBwdM, flooredRowNorm, hr]
  simp only [max_eq_left (by norm_num : (1 / 2 : ℝ) ≤ 1), doraY, loraForward, unitMat1, unitVec1,
    Fin.sum_univ_one, Pi.zero_apply]
  norm_num

end DoraTheorems

end ProvableContracts.Autograd
