import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Softmax Backward Row Sum Hoisting and Exact VJP

Models and proves the real-number (`ℝ`) specification of `softmax_backward_row` in `crates/aprender-train/src/autograd/ops/attention.rs`
(commit `1dfa82f5cd`, aprender#9879 Row 12).

## What is proved (over exact real numbers `ℝ`, for all row lengths `n : ℕ`)
1. **Row-sum hoisting equivalence**: computing `dot = ∑ k, p k * g k` once in ascending index
   order starting from `0` (`rowDotLoop`) and then evaluating `p j * (g j - dot)` per column `j`
   (`hoistedBackwardRow`) equals recomputing the row sum per column (`perColumnBackwardRow`),
   and equals the explicit Jacobian-vector product `∑ k, g k * (p k * (δ_{k,j} - p j))`.
2. **Exact derivative of softmax**: for all `n : ℕ`, score rows `z`, upstream gradients `g`,
   and directions `v`, the directional derivative of `t ↦ ∑ k, g k * softmaxRow (z + t • v) k`
   at `t = 0` is `∑ j, v j * hoistedBackwardRow (softmaxRow z) g j`; taking `v = e_j` gives
   `HasDerivAt` and `deriv` equal to `hoistedBackwardRow (softmaxRow z) g j`.
   We also prove the same derivative identity for masked softmax rows (`maskedSoftmaxRow`),
   covering causal masking where future weights are zero.
3. **Concrete witnesses and planted-fault falsifications**: explicit real-number witnesses
   and negative theorems proving that the universal softmax-derivative statement (and hence
   per-column equivalence) is FALSE under each planted fault:
   - sum left out (`p j * g j`),
   - wrong index (on `g`, on `p`, and inside the dot sum),
   - wrong sign (`p j * (g j + dot)` and `p j * (dot - g j)`).

## Scope (honest boundary)
All theorems are proved over exact real numbers `ℝ`. IEEE-754 `f32` rounding (including signed
zeros) and the link from this model to the Rust implementation are `test_witnessed`, not proved.
-/

namespace ProvableContracts.RowSumGrad

open Real Finset

/-! ## Core definitions -/

/-- Softmax probability row: `softmaxRow z k = exp (z k) / ∑ i, exp (z i)`. -/
noncomputable def softmaxRow {n : ℕ} (z : Fin n → ℝ) (k : Fin n) : ℝ :=
  Real.exp (z k) / ∑ i : Fin n, Real.exp (z i)

/-- Masked softmax probability row over an active subset `active` of positions:
    active entries normalize `exp (z k)` over `active`; masked entries are `0`. -/
noncomputable def maskedSoftmaxRow {n : ℕ} (active : Finset (Fin n))
    (z : Fin n → ℝ) (k : Fin n) : ℝ :=
  if k ∈ active then Real.exp (z k) / ∑ i ∈ active, Real.exp (z i) else 0

/-- Sequential index-order row dot product starting from `0`, modeling the first loop
    `for (&p_k, &g_k) in p.iter().zip(grad) { sum_pk_gradk += p_k * g_k; }`. -/
def rowDotLoop {n : ℕ} (p g : Fin n → ℝ) : ℝ :=
  Fin.foldl n (fun acc k => acc + p k * g k) 0

/-- Second pass of `softmax_backward_row`: combines `(p j, g j)` with the precomputed
    row dot product `dot`. -/
def applyRowDot {n : ℕ} (p g : Fin n → ℝ) (dot : ℝ) (j : Fin n) : ℝ :=
  p j * (g j - dot)

/-- Hoisted softmax row backward pass (`softmax_backward_row`):
    takes `rowDotLoop p g` once for the row, then evaluates `applyRowDot` at each column. -/
def hoistedBackwardRow {n : ℕ} (p g : Fin n → ℝ) : Fin n → ℝ :=
  applyRowDot p g (rowDotLoop p g)

/-- Per-column reference backward pass (`softmax_backward_row_reference`):
    recomputes `∑ k, p k * g k` independently for each column `j`. -/
def perColumnBackwardRow {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  p j * (g j - ∑ k : Fin n, p k * g k)

/-- Entry `(k, j)` of the softmax Jacobian `∂p_k / ∂z_j = p_k * (δ_{k,j} - p_j)`. -/
def softmaxJacobian {n : ℕ} (p : Fin n → ℝ) (k j : Fin n) : ℝ :=
  p k * ((if k = j then (1 : ℝ) else 0) - p j)

/-- Explicit Jacobian-vector product `∑ k, g k * (∂p_k / ∂z_j)`. -/
def jacobianVjp {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  ∑ k : Fin n, g k * softmaxJacobian p k j

/-- Directional perturbation `z + t • v` of a score row. -/
def dirPerturb {n : ℕ} (z v : Fin n → ℝ) (t : ℝ) (i : Fin n) : ℝ :=
  z i + t * v i

/-- Coordinate perturbation `z + t • e_j` of a score row along column `j`. -/
def perturbCoord {n : ℕ} (z : Fin n → ℝ) (j : Fin n) (t : ℝ) (i : Fin n) : ℝ :=
  z i + if i = j then t else 0

/-! ## Hoisting equivalence and algebraic properties (all `n : ℕ`) -/

/-- The index-order left fold `rowDotLoop` equals the finite sum `∑ k, p k * g k` for all `n`. -/
theorem rowDotLoop_eq_sum {n : ℕ} (p g : Fin n → ℝ) :
    rowDotLoop p g = ∑ k : Fin n, p k * g k := by
  induction n with
  | zero => simp [rowDotLoop]
  | succ m ih =>
    unfold rowDotLoop
    rw [Fin.foldl_succ_last, Fin.sum_univ_castSucc]
    exact congrArg (· + p (Fin.last m) * g (Fin.last m))
      (ih (fun k => p k.castSucc) (fun k => g k.castSucc))

/-- Hoisting the row sum once gives the exact same entry at every column `j` as recomputing
    the sum per column, for every row length `n : ℕ`. -/
theorem hoisted_eq_per_column {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) :
    hoistedBackwardRow p g j = perColumnBackwardRow p g j := by
  simp only [hoistedBackwardRow, applyRowDot, perColumnBackwardRow, rowDotLoop_eq_sum]

/-- Vector-level equivalence of the hoisted and per-column row backward passes for all `n : ℕ`. -/
theorem hoisted_eq_per_column_vec {n : ℕ} (p g : Fin n → ℝ) :
    hoistedBackwardRow p g = perColumnBackwardRow p g :=
  funext (hoisted_eq_per_column p g)

/-- The hoisted row formula equals the explicit softmax Jacobian-vector product for all `n : ℕ`. -/
theorem hoisted_eq_jacobian_vjp {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) :
    hoistedBackwardRow p g j = jacobianVjp p g j := by
  rw [hoisted_eq_per_column]
  unfold perColumnBackwardRow jacobianVjp softmaxJacobian
  have hterm :
      (∑ k : Fin n, g k * (p k * ((if k = j then (1 : ℝ) else 0) - p j))) =
      (∑ k : Fin n, if k = j then g k * p k else 0) -
      (∑ k : Fin n, g k * p k * p j) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    by_cases hk : k = j <;> simp [hk] <;> ring
  rw [hterm, Finset.sum_ite_eq' Finset.univ j (fun k => g k * p k)]
  simp only [Finset.mem_univ, ↓reduceIte]
  rw [← Finset.sum_mul]
  have hcomm : (∑ k : Fin n, g k * p k) = ∑ k : Fin n, p k * g k :=
    Finset.sum_congr rfl (fun k _ => mul_comm (g k) (p k))
  rw [hcomm]
  ring

/-- A masked entry with zero probability receives zero backward gradient. -/
theorem hoisted_zero_of_masked {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) (hp : p j = 0) :
    hoistedBackwardRow p g j = 0 := by
  simp [hoistedBackwardRow, applyRowDot, hp]

/-- When the row probabilities sum to `1`, the backward gradients across the row sum to `0`
    (dual of softmax shift invariance). -/
theorem hoisted_sum_zero {n : ℕ} (p g : Fin n → ℝ) (hsum : ∑ k : Fin n, p k = 1) :
    ∑ j : Fin n, hoistedBackwardRow p g j = 0 := by
  simp only [hoisted_eq_per_column, perColumnBackwardRow, mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul, sub_self]

/-- Subtracting a row constant `m` (such as `max_val` in `attention_impl`) leaves `softmaxRow`
    unchanged. -/
theorem rowProb_shift_invariant {n : ℕ} (z : Fin n → ℝ) (m : ℝ) (k : Fin n) :
    softmaxRow (fun i => z i - m) k = softmaxRow z k := by
  simp only [softmaxRow, Real.exp_sub]
  rw [← Finset.sum_div, div_div_div_cancel_right₀ (ne_of_gt (Real.exp_pos m))]

/-! ## Exact calculus derivative of softmax (all `n : ℕ`) -/

/-- Any non-empty sum of exponentials over a subset `s` is strictly positive. -/
theorem sum_exp_pos_of_mem {n : ℕ} {s : Finset (Fin n)} {j : Fin n}
    (hj : j ∈ s) (z : Fin n → ℝ) :
    0 < ∑ i ∈ s, Real.exp (z i) :=
  lt_of_lt_of_le (Real.exp_pos (z j))
    (Finset.single_le_sum (fun i _ => le_of_lt (Real.exp_pos (z i))) hj)

private lemma hasDerivAt_exp_dirPerturb {n : ℕ} (z v : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t => Real.exp (dirPerturb z v t i)) (Real.exp (z i) * v i) 0 := by
  have hlin : HasDerivAt (fun t => dirPerturb z v t i) (v i) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => t * v i) (1 * v i) 0 :=
      (hasDerivAt_id (0 : ℝ)).mul_const (v i)
    simpa [dirPerturb] using h1.const_add (z i)
  have hexp : HasDerivAt Real.exp (Real.exp (dirPerturb z v 0 i)) (dirPerturb z v 0 i) :=
    Real.hasDerivAt_exp (dirPerturb z v 0 i)
  simpa [Function.comp_def, dirPerturb] using hexp.comp (0 : ℝ) hlin

private lemma ratio_dir_hasDerivAt {n : ℕ} (s : Finset (Fin n)) (z v : Fin n → ℝ)
    (hpos : 0 < ∑ i ∈ s, Real.exp (z i)) (k : Fin n) :
    HasDerivAt
      (fun t => Real.exp (dirPerturb z v t k) / ∑ i ∈ s, Real.exp (dirPerturb z v t i))
      ((Real.exp (z k) / ∑ i ∈ s, Real.exp (z i)) *
        (v k - ∑ i ∈ s, (Real.exp (z i) / ∑ r ∈ s, Real.exp (z r)) * v i)) 0 := by
  have hu := hasDerivAt_exp_dirPerturb z v k
  have hw : HasDerivAt (fun t => ∑ i ∈ s, Real.exp (dirPerturb z v t i))
      (∑ i ∈ s, Real.exp (z i) * v i) 0 :=
    HasDerivAt.fun_sum (fun i _ => hasDerivAt_exp_dirPerturb z v i)
  have hZ0 : (∑ i ∈ s, Real.exp (dirPerturb z v 0 i)) ≠ 0 := by
    simpa [dirPerturb] using ne_of_gt hpos
  have hdiv := hu.div hw hZ0
  have hval :
      ((Real.exp (z k) * v k) * (∑ i ∈ s, Real.exp (dirPerturb z v 0 i)) -
        Real.exp (dirPerturb z v 0 k) * (∑ i ∈ s, Real.exp (z i) * v i)) /
        (∑ i ∈ s, Real.exp (dirPerturb z v 0 i)) ^ 2 =
      (Real.exp (z k) / ∑ i ∈ s, Real.exp (z i)) *
        (v k - ∑ i ∈ s, (Real.exp (z i) / ∑ r ∈ s, Real.exp (z r)) * v i) := by
    simp only [dirPerturb, zero_mul, add_zero]
    have hsum_div :
        (∑ i ∈ s, (Real.exp (z i) / ∑ r ∈ s, Real.exp (z r)) * v i) =
        (∑ i ∈ s, Real.exp (z i) * v i) / ∑ r ∈ s, Real.exp (z r) := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      ring
    rw [hsum_div]
    have hZ : (∑ i ∈ s, Real.exp (z i)) ≠ 0 := ne_of_gt hpos
    field_simp [hZ]
  rwa [hval] at hdiv

/-- Directional derivative of component `k` of `softmaxRow` along `v` at `t = 0`. -/
theorem rowProb_dir_hasDerivAt {n : ℕ} (z v : Fin n → ℝ) (k : Fin n) :
    HasDerivAt (fun t => softmaxRow (dirPerturb z v t) k)
      (softmaxRow z k * (v k - ∑ i : Fin n, softmaxRow z i * v i)) 0 :=
  ratio_dir_hasDerivAt Finset.univ z v (sum_exp_pos_of_mem (Finset.mem_univ k) z) k

/-- Exact partial derivative `∂(softmax z)_k / ∂z_j = softmaxJacobian (softmaxRow z) k j`. -/
theorem rowProb_partial_hasDerivAt {n : ℕ} (z : Fin n → ℝ) (k j : Fin n) :
    HasDerivAt (fun t => softmaxRow (perturbCoord z j t) k)
      (softmaxJacobian (softmaxRow z) k j) 0 := by
  have hfun :
      (fun t => softmaxRow (perturbCoord z j t) k) =
      (fun t => softmaxRow (dirPerturb z (fun i => if i = j then (1 : ℝ) else 0) t) k) := by
    funext t
    congr 1
    funext i
    by_cases hi : i = j <;> simp [perturbCoord, dirPerturb, hi]
  rw [hfun]
  have h := rowProb_dir_hasDerivAt z (fun i => if i = j then (1 : ℝ) else 0) k
  have hsum :
      (∑ i : Fin n, softmaxRow z i * (if i = j then (1 : ℝ) else 0)) = softmaxRow z j := by
    have hite :
        (∑ i : Fin n, softmaxRow z i * (if i = j then (1 : ℝ) else 0)) =
        ∑ i : Fin n, if i = j then softmaxRow z i else 0 :=
      Finset.sum_congr rfl (fun i _ => by by_cases hi : i = j <;> simp [hi])
    rw [hite, Finset.sum_ite_eq' Finset.univ j (fun i => softmaxRow z i)]
    simp
  simpa [softmaxJacobian, hsum] using h

/-- Exact directional derivative (reverse-mode VJP / pullback) of `z ↦ ∑ k, g k * softmax(z)_k`
    for ALL row lengths `n : ℕ` (including `n = 0`), with no extra hypotheses. -/
theorem rowProb_vjp_directional_hasDerivAt {n : ℕ} (z v g : Fin n → ℝ) :
    HasDerivAt
      (fun t => ∑ k : Fin n, g k * softmaxRow (dirPerturb z v t) k)
      (∑ j : Fin n, v j * hoistedBackwardRow (softmaxRow z) g j) 0 := by
  cases n with
  | zero =>
    simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)
  | succ m =>
    have hsum :
        HasDerivAt
          (fun t => ∑ k : Fin (m + 1), g k * softmaxRow (dirPerturb z v t) k)
          (∑ k : Fin (m + 1),
            g k * (softmaxRow z k * (v k - ∑ i : Fin (m + 1), softmaxRow z i * v i))) 0 :=
      HasDerivAt.fun_sum (fun k _ => (rowProb_dir_hasDerivAt z v k).const_mul (g k))
    have halg :
        (∑ k : Fin (m + 1),
          g k * (softmaxRow z k * (v k - ∑ i : Fin (m + 1), softmaxRow z i * v i))) =
        ∑ j : Fin (m + 1), v j * hoistedBackwardRow (softmaxRow z) g j := by
      simp only [hoisted_eq_per_column, perColumnBackwardRow]
      have hlhs :
          (∑ k : Fin (m + 1),
            g k * (softmaxRow z k * (v k - ∑ i : Fin (m + 1), softmaxRow z i * v i))) =
          (∑ k : Fin (m + 1), g k * softmaxRow z k * v k) -
          (∑ k : Fin (m + 1), softmaxRow z k * g k) *
            (∑ i : Fin (m + 1), softmaxRow z i * v i) := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun k _ => ?_)
        ring
      have hrhs :
          (∑ j : Fin (m + 1),
            v j * (softmaxRow z j * (g j - ∑ k : Fin (m + 1), softmaxRow z k * g k))) =
          (∑ j : Fin (m + 1), g j * softmaxRow z j * v j) -
          (∑ j : Fin (m + 1), softmaxRow z j * v j) *
            (∑ k : Fin (m + 1), softmaxRow z k * g k) := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        ring
      rw [hlhs, hrhs, mul_comm (∑ k : Fin (m + 1), softmaxRow z k * g k)]
    rwa [halg] at hsum

/-- Exact coordinate partial derivative (`HasDerivAt`) of `t ↦ ∑ k, g k * softmax(z + t • e_j)_k`
    at `t = 0` equals `hoistedBackwardRow (softmaxRow z) g j` for all `n : ℕ`. -/
theorem rowProb_vjp_partial_hasDerivAt {n : ℕ} (z g : Fin n → ℝ) (j : Fin n) :
    HasDerivAt
      (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k)
      (hoistedBackwardRow (softmaxRow z) g j) 0 := by
  have hfun :
      (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k) =
      (fun t => ∑ k : Fin n,
        g k * softmaxRow (dirPerturb z (fun i => if i = j then (1 : ℝ) else 0) t) k) := by
    funext t
    refine Finset.sum_congr rfl (fun k _ => ?_)
    congr 2
    funext i
    by_cases hi : i = j <;> simp [perturbCoord, dirPerturb, hi]
  rw [hfun]
  have h := rowProb_vjp_directional_hasDerivAt z (fun i => if i = j then (1 : ℝ) else 0) g
  have hval :
      (∑ i : Fin n, (if i = j then (1 : ℝ) else 0) * hoistedBackwardRow (softmaxRow z) g i) =
      hoistedBackwardRow (softmaxRow z) g j := by
    have hite :
        (∑ i : Fin n, (if i = j then (1 : ℝ) else 0) * hoistedBackwardRow (softmaxRow z) g i) =
        ∑ i : Fin n, if i = j then hoistedBackwardRow (softmaxRow z) g i else 0 :=
      Finset.sum_congr rfl (fun i _ => by by_cases hi : i = j <;> simp [hi])
    rw [hite, Finset.sum_ite_eq' Finset.univ j (fun i => hoistedBackwardRow (softmaxRow z) g i)]
    simp
  rwa [hval] at h

/-- Exact `deriv` form: the partial derivative of `t ↦ ∑ k, g k * softmax(z + t • e_j)_k`
    at `t = 0` equals `hoistedBackwardRow (softmaxRow z) g j` for all `n : ℕ`. -/
theorem rowProb_vjp_partial_deriv {n : ℕ} (z g : Fin n → ℝ) (j : Fin n) :
    deriv (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k) 0 =
      hoistedBackwardRow (softmaxRow z) g j :=
  (rowProb_vjp_partial_hasDerivAt z g j).deriv

/-- Masked softmax partial derivative (covers causal masking where `active = {k | k ≤ row}`):
    `hoistedBackwardRow (maskedSoftmaxRow active z) g j` is the exact derivative for BOTH
    active (`j ∈ active`) and masked (`j ∉ active`) coordinates. -/
theorem masked_rowProb_vjp_partial_hasDerivAt {n : ℕ} (active : Finset (Fin n))
    (z g : Fin n → ℝ) (j : Fin n) :
    HasDerivAt
      (fun t => ∑ k : Fin n, g k * maskedSoftmaxRow active (perturbCoord z j t) k)
      (hoistedBackwardRow (maskedSoftmaxRow active z) g j) 0 := by
  by_cases hj : j ∈ active
  · have hpos := sum_exp_pos_of_mem hj z
    have hcomp : ∀ k : Fin n,
        HasDerivAt (fun t => g k * maskedSoftmaxRow active (perturbCoord z j t) k)
          (g k * softmaxJacobian (maskedSoftmaxRow active z) k j) 0 := by
      intro k
      by_cases hk : k ∈ active
      · have hfun :
            (fun t => g k * maskedSoftmaxRow active (perturbCoord z j t) k) =
            (fun t => g k *
              (Real.exp (dirPerturb z (fun i => if i = j then (1 : ℝ) else 0) t k) /
                ∑ i ∈ active,
                  Real.exp (dirPerturb z (fun i => if i = j then (1 : ℝ) else 0) t i))) := by
          funext t
          simp only [maskedSoftmaxRow, hk, ↓reduceIte]
          have hp : ∀ r : Fin n,
              perturbCoord z j t r =
              dirPerturb z (fun i => if i = j then (1 : ℝ) else 0) t r := by
            intro r; by_cases hr : r = j <;> simp [perturbCoord, dirPerturb, hr]
          simp [hp]
        have hr := ratio_dir_hasDerivAt active z (fun i => if i = j then (1 : ℝ) else 0) hpos k
        have hsum_active :
            (∑ i ∈ active,
              (Real.exp (z i) / ∑ r ∈ active, Real.exp (z r)) *
                (if i = j then (1 : ℝ) else 0)) =
            Real.exp (z j) / ∑ r ∈ active, Real.exp (z r) := by
          have hite :
              (∑ i ∈ active,
                (Real.exp (z i) / ∑ r ∈ active, Real.exp (z r)) *
                  (if i = j then (1 : ℝ) else 0)) =
              ∑ i ∈ active,
                if i = j then Real.exp (z i) / ∑ r ∈ active, Real.exp (z r) else 0 :=
            Finset.sum_congr rfl (fun i _ => by by_cases hi : i = j <;> simp [hi])
          rw [hite, Finset.sum_ite_eq' active j
            (fun i => Real.exp (z i) / ∑ r ∈ active, Real.exp (z r))]
          simp [hj]
        rw [hsum_active] at hr
        rw [hfun]
        have hr' : HasDerivAt
            (fun t => Real.exp (dirPerturb z (fun i => if i = j then (1 : ℝ) else 0) t k) /
              ∑ i ∈ active,
                Real.exp (dirPerturb z (fun i => if i = j then (1 : ℝ) else 0) t i))
            (softmaxJacobian (maskedSoftmaxRow active z) k j) 0 := by
          simpa [softmaxJacobian, maskedSoftmaxRow, hk, hj] using hr
        exact hr'.const_mul (g k)
      · have hzero : (fun t => g k * maskedSoftmaxRow active (perturbCoord z j t) k) =
            (fun _ => (0 : ℝ)) := by
          funext t; simp [maskedSoftmaxRow, hk]
        rw [hzero]
        simpa [softmaxJacobian, maskedSoftmaxRow, hk] using hasDerivAt_const (0 : ℝ) (0 : ℝ)
    have hsum := HasDerivAt.fun_sum (fun k (_ : k ∈ Finset.univ) => hcomp k)
    rwa [← jacobianVjp, ← hoisted_eq_jacobian_vjp] at hsum
  · have hconst :
        (fun t => ∑ k : Fin n, g k * maskedSoftmaxRow active (perturbCoord z j t) k) =
        (fun _ => ∑ k : Fin n, g k * maskedSoftmaxRow active z k) := by
      funext t
      refine Finset.sum_congr rfl (fun k _ => ?_)
      by_cases hk : k ∈ active
      · have hkj : k ≠ j := fun h => hj (h ▸ hk)
        have hden :
            (∑ i ∈ active, Real.exp (perturbCoord z j t i)) =
            ∑ i ∈ active, Real.exp (z i) :=
          Finset.sum_congr rfl (fun i hi => by
            have hij : i ≠ j := fun h => hj (h ▸ hi)
            simp [perturbCoord, hij])
        simp only [maskedSoftmaxRow, hk, ↓reduceIte]
        rw [hden]
        simp [perturbCoord, hkj]
      · simp [maskedSoftmaxRow, hk]
    rw [hconst, hoisted_zero_of_masked _ _ j (by simp [maskedSoftmaxRow, hj])]
    exact hasDerivAt_const (0 : ℝ) _

/-! ## Concrete real-number witnesses (shared test-table anchors) -/

/-- Exact 2-element score vector whose softmax probabilities are `[1/4, 3/4]`. -/
noncomputable def witnessZ2 : Fin 2 → ℝ := ![0, Real.log 3]

/-- Upstream gradient vector `[1, 5]`; with `p = [1/4, 3/4]`, `dot = 4` and `out = [-3/4, 3/4]`. -/
def witnessG2 : Fin 2 → ℝ := ![1, 5]

theorem witnessG2_0 : witnessG2 0 = 1 := rfl

theorem witnessG2_1 : witnessG2 1 = 5 := rfl

theorem witnessZ2_softmax_0 : softmaxRow witnessZ2 0 = 1 / 4 := by
  simp only [softmaxRow, witnessZ2, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Real.exp_zero, Real.exp_log (by norm_num : (0 : ℝ) < 3)]
  norm_num

theorem witnessZ2_softmax_1 : softmaxRow witnessZ2 1 = 3 / 4 := by
  simp only [softmaxRow, witnessZ2, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Real.exp_zero, Real.exp_log (by norm_num : (0 : ℝ) < 3)]
  norm_num

theorem witnessZ2_dot : rowDotLoop (softmaxRow witnessZ2) witnessG2 = 4 := by
  rw [rowDotLoop_eq_sum, Fin.sum_univ_two, witnessZ2_softmax_0, witnessZ2_softmax_1,
    witnessG2_0, witnessG2_1]
  norm_num

theorem witnessZ2_bwd_0 : hoistedBackwardRow (softmaxRow witnessZ2) witnessG2 0 = -3 / 4 := by
  rw [hoistedBackwardRow, applyRowDot, witnessZ2_softmax_0, witnessZ2_dot, witnessG2_0]
  norm_num

theorem witnessZ2_bwd_1 : hoistedBackwardRow (softmaxRow witnessZ2) witnessG2 1 = 3 / 4 := by
  rw [hoistedBackwardRow, applyRowDot, witnessZ2_softmax_1, witnessZ2_dot, witnessG2_1]
  norm_num

-- Concrete example 1: exact partial derivatives on the 2-element dyadic witness.
example :
    deriv (fun t => ∑ k : Fin 2, witnessG2 k * softmaxRow (perturbCoord witnessZ2 0 t) k) 0 =
      -3 / 4 ∧
    deriv (fun t => ∑ k : Fin 2, witnessG2 k * softmaxRow (perturbCoord witnessZ2 1 t) k) 0 =
      3 / 4 := by
  constructor
  · rw [rowProb_vjp_partial_deriv, witnessZ2_bwd_0]
  · rw [rowProb_vjp_partial_deriv, witnessZ2_bwd_1]

-- Concrete example 2: sum-to-zero property on the 2-element witness (satisfies `hoisted_sum_zero`).
example : ∑ j : Fin 2, hoistedBackwardRow (softmaxRow witnessZ2) witnessG2 j = 0 := by
  apply hoisted_sum_zero
  rw [Fin.sum_univ_two, witnessZ2_softmax_0, witnessZ2_softmax_1]
  norm_num

-- Concrete example 3: 3-element dyadic witness `z = [0, log 3, log 4]`, `p = [1/8, 3/8, 1/2]`,
-- `g = [2, 6, 4]`, `dot = 9/2`, `out = [-5/16, 9/16, -1/4]`.
example :
    hoistedBackwardRow (softmaxRow ![0, Real.log 3, Real.log 4]) ![2, 6, 4] 0 = -5 / 16 ∧
    hoistedBackwardRow (softmaxRow ![0, Real.log 3, Real.log 4]) ![2, 6, 4] 1 = 9 / 16 ∧
    hoistedBackwardRow (softmaxRow ![0, Real.log 3, Real.log 4]) ![2, 6, 4] 2 = -1 / 4 := by
  simp only [hoisted_eq_per_column, perColumnBackwardRow, softmaxRow, Fin.sum_univ_three,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
    Matrix.tail_cons, Real.exp_zero,
    Real.exp_log (by norm_num : (0 : ℝ) < 3),
    Real.exp_log (by norm_num : (0 : ℝ) < 4)]
  norm_num

-- Concrete example 4: 3-element causal-masked row `p = [1/4, 3/4, 0]`, `g = [1, 5, 99]`.
example :
    hoistedBackwardRow ![1 / 4, 3 / 4, (0 : ℝ)] ![1, 5, 99] 0 = -3 / 4 ∧
    hoistedBackwardRow ![1 / 4, 3 / 4, (0 : ℝ)] ![1, 5, 99] 1 = 3 / 4 ∧
    hoistedBackwardRow ![1 / 4, 3 / 4, (0 : ℝ)] ![1, 5, 99] 2 = 0 := by
  simp only [hoisted_eq_per_column, perColumnBackwardRow, Fin.sum_univ_three,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
    Matrix.tail_cons]
  norm_num

/-! ## Planted-fault falsification theorems -/

/-- Planted fault 1: row sum left out (`p j * g j`). -/
def faultNoSum {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  p j * g j

/-- Planted fault 2a: wrong index on `g` (`g (Fin.rev j)` instead of `g j`). -/
def faultWrongGradIndex {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  p j * (g (Fin.rev j) - rowDotLoop p g)

/-- Planted fault 2b: wrong index on `p` (`p (Fin.rev j)` instead of `p j`). -/
def faultWrongProbIndex {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  p (Fin.rev j) * (g j - rowDotLoop p g)

/-- Planted fault 2c: wrong index inside the dot sum (`∑ k, p j * g k` instead of
    `∑ k, p k * g k`). -/
def faultWrongDotIndex {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  p j * (g j - ∑ k : Fin n, p j * g k)

/-- Planted fault 3a: wrong sign before the row sum (`p j * (g j + dot)`). -/
def faultAddSum {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  p j * (g j + rowDotLoop p g)

/-- Planted fault 3b: flipped subtraction sign (`p j * (dot - g j)`). -/
def faultFlippedDiff {n : ℕ} (p g : Fin n → ℝ) (j : Fin n) : ℝ :=
  p j * (rowDotLoop p g - g j)

/-- Any candidate backward kernel that disagrees with `hoistedBackwardRow` at one softmax point
    falsifies the universal softmax-derivative statement. -/
theorem not_softmax_deriv_of_ne
    (bwd : ∀ {n : ℕ}, (Fin n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    {n : ℕ} (z g : Fin n → ℝ) (j : Fin n)
    (hne : bwd (softmaxRow z) g j ≠ hoistedBackwardRow (softmaxRow z) g j) :
    ¬ (∀ (m : ℕ) (z' g' : Fin m → ℝ) (j' : Fin m),
      HasDerivAt
        (fun t => ∑ k : Fin m, g' k * softmaxRow (perturbCoord z' j' t) k)
        (bwd (softmaxRow z') g' j') 0) := by
  intro h
  exact hne ((h n z g j).unique (rowProb_vjp_partial_hasDerivAt z g j))

/-- Any candidate backward kernel that fails the universal softmax-derivative statement also
    fails universal equivalence to `perColumnBackwardRow`. -/
theorem not_per_column_of_not_deriv
    (bwd : ∀ {n : ℕ}, (Fin n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (hnd : ¬ (∀ (m : ℕ) (z' g' : Fin m → ℝ) (j' : Fin m),
      HasDerivAt
        (fun t => ∑ k : Fin m, g' k * softmaxRow (perturbCoord z' j' t) k)
        (bwd (softmaxRow z') g' j') 0)) :
    ¬ (∀ (m : ℕ) (p g : Fin m → ℝ) (j : Fin m),
      bwd p g j = perColumnBackwardRow p g j) := by
  intro hEq
  apply hnd
  intro m z' g' j'
  rw [hEq m (softmaxRow z') g' j', ← hoisted_eq_per_column]
  exact rowProb_vjp_partial_hasDerivAt z' g' j'

/-- Fault 1 (sum left out) makes the universal softmax-derivative statement FALSE. -/
theorem fault_no_sum_falsifies_deriv :
    ¬ (∀ (n : ℕ) (z g : Fin n → ℝ) (j : Fin n),
      HasDerivAt
        (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k)
        (faultNoSum (softmaxRow z) g j) 0) := by
  refine not_softmax_deriv_of_ne (@faultNoSum) witnessZ2 witnessG2 0 ?_
  rw [faultNoSum, witnessZ2_softmax_0, witnessG2_0, witnessZ2_bwd_0]
  norm_num

/-- Fault 2a (wrong index on `g`) makes the universal softmax-derivative statement FALSE. -/
theorem fault_wrong_grad_index_falsifies_deriv :
    ¬ (∀ (n : ℕ) (z g : Fin n → ℝ) (j : Fin n),
      HasDerivAt
        (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k)
        (faultWrongGradIndex (softmaxRow z) g j) 0) := by
  refine not_softmax_deriv_of_ne (@faultWrongGradIndex) witnessZ2 witnessG2 0 ?_
  rw [faultWrongGradIndex, witnessZ2_softmax_0, witnessZ2_dot, witnessZ2_bwd_0]
  have hrev : Fin.rev (0 : Fin 2) = 1 := rfl
  rw [hrev, witnessG2_1]
  norm_num

/-- Fault 2b (wrong index on `p`) makes the universal softmax-derivative statement FALSE. -/
theorem fault_wrong_prob_index_falsifies_deriv :
    ¬ (∀ (n : ℕ) (z g : Fin n → ℝ) (j : Fin n),
      HasDerivAt
        (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k)
        (faultWrongProbIndex (softmaxRow z) g j) 0) := by
  refine not_softmax_deriv_of_ne (@faultWrongProbIndex) witnessZ2 witnessG2 0 ?_
  rw [faultWrongProbIndex, witnessZ2_dot, witnessZ2_bwd_0]
  have hrev : Fin.rev (0 : Fin 2) = 1 := rfl
  rw [hrev, witnessZ2_softmax_1, witnessG2_0]
  norm_num

/-- Fault 2c (wrong index inside the dot sum) makes the universal softmax-derivative statement
    FALSE. -/
theorem fault_wrong_dot_index_falsifies_deriv :
    ¬ (∀ (n : ℕ) (z g : Fin n → ℝ) (j : Fin n),
      HasDerivAt
        (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k)
        (faultWrongDotIndex (softmaxRow z) g j) 0) := by
  refine not_softmax_deriv_of_ne (@faultWrongDotIndex) witnessZ2 witnessG2 0 ?_
  rw [faultWrongDotIndex, Fin.sum_univ_two, witnessZ2_softmax_0, witnessG2_0, witnessG2_1,
    witnessZ2_bwd_0]
  norm_num

/-- Fault 3a (`+ dot` instead of `- dot`) makes the universal softmax-derivative statement
    FALSE. -/
theorem fault_add_sum_falsifies_deriv :
    ¬ (∀ (n : ℕ) (z g : Fin n → ℝ) (j : Fin n),
      HasDerivAt
        (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k)
        (faultAddSum (softmaxRow z) g j) 0) := by
  refine not_softmax_deriv_of_ne (@faultAddSum) witnessZ2 witnessG2 0 ?_
  rw [faultAddSum, witnessZ2_softmax_0, witnessZ2_dot, witnessG2_0, witnessZ2_bwd_0]
  norm_num

/-- Fault 3b (`dot - g j` instead of `g j - dot`) makes the universal softmax-derivative
    statement FALSE. -/
theorem fault_flipped_diff_falsifies_deriv :
    ¬ (∀ (n : ℕ) (z g : Fin n → ℝ) (j : Fin n),
      HasDerivAt
        (fun t => ∑ k : Fin n, g k * softmaxRow (perturbCoord z j t) k)
        (faultFlippedDiff (softmaxRow z) g j) 0) := by
  refine not_softmax_deriv_of_ne (@faultFlippedDiff) witnessZ2 witnessG2 0 ?_
  rw [faultFlippedDiff, witnessZ2_softmax_0, witnessZ2_dot, witnessG2_0, witnessZ2_bwd_0]
  norm_num

-- Corollaries: every planted fault also falsifies universal per-column equivalence.
example :
    ¬ (∀ (n : ℕ) (p g : Fin n → ℝ) (j : Fin n),
      faultNoSum p g j = perColumnBackwardRow p g j) :=
  not_per_column_of_not_deriv (@faultNoSum) fault_no_sum_falsifies_deriv

example :
    ¬ (∀ (n : ℕ) (p g : Fin n → ℝ) (j : Fin n),
      faultWrongGradIndex p g j = perColumnBackwardRow p g j) :=
  not_per_column_of_not_deriv (@faultWrongGradIndex) fault_wrong_grad_index_falsifies_deriv

example :
    ¬ (∀ (n : ℕ) (p g : Fin n → ℝ) (j : Fin n),
      faultWrongProbIndex p g j = perColumnBackwardRow p g j) :=
  not_per_column_of_not_deriv (@faultWrongProbIndex) fault_wrong_prob_index_falsifies_deriv

example :
    ¬ (∀ (n : ℕ) (p g : Fin n → ℝ) (j : Fin n),
      faultWrongDotIndex p g j = perColumnBackwardRow p g j) :=
  not_per_column_of_not_deriv (@faultWrongDotIndex) fault_wrong_dot_index_falsifies_deriv

example :
    ¬ (∀ (n : ℕ) (p g : Fin n → ℝ) (j : Fin n),
      faultAddSum p g j = perColumnBackwardRow p g j) :=
  not_per_column_of_not_deriv (@faultAddSum) fault_add_sum_falsifies_deriv

example :
    ¬ (∀ (n : ℕ) (p g : Fin n → ℝ) (j : Fin n),
      faultFlippedDiff p g j = perColumnBackwardRow p g j) :=
  not_per_column_of_not_deriv (@faultFlippedDiff) fault_flipped_diff_falsifies_deriv

end ProvableContracts.RowSumGrad
