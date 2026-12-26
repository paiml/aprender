import ProvableContracts.Theorems.Attention.Scaling
import ProvableContracts.Theorems.RMSNorm.DenominatorPositive
import Mathlib.Probability.Moments.Variance
import Mathlib.Probability.Independence.Integration

/-!
# Scaled attention scores: shape, variance, bound after QK-norm, entropy

`scaled_dot_product_attention_seeded` (`crates/aprender-core/src/nn/transformer/mod.rs`) computes
`scores = (Q @ Kᵀ) * (1 / √d_k)` and then takes the softmax of every row. This file holds the four
promises of `attention-scaling-v1` that `Scaling.lean` states only in part:

* the output has `n` rows of `m` values, and value `(i, j)` is `(q_i · k_j) / √d_k`;
* independent entries of mean 0 and variance 1 give a score of variance 1. `Scaling.lean` assumes
  that the unscaled score has variance `d_k`; here it is derived from the entries;
* after RMSNorm the score is at most `√d_k`. RMSNorm makes the *root mean square* of a head 1, so
  its Euclidean norm is up to `√d_k`, not 1;
* dividing the scores by `√d_k > 1` raises the entropy of the softmax strictly.

Everything is over the reals. Float rounding is not covered.
-/

namespace ProvableContracts.Attention.ScaledScoreGuarantees

open Finset MeasureTheory ProbabilityTheory
open ProvableContracts ProvableContracts.Softmax ProvableContracts.AttentionScaling

/-! ## Shape -/

/-- The rows the matrix product and the scaling write: for each query, one value per key. -/
noncomputable def scoreRows (n m d : ℕ) (Q K : ℕ → ℕ → ℝ) : List (List ℝ) :=
  (List.range n).map fun i => (List.range m).map fun j =>
    (∑ l ∈ Finset.range d, Q i l * K j l) * (1 / Real.sqrt d)

-- Status: proved
/-- **The score has shape `[n, m]`.** There are `n` rows, each of `m` values, `n * m` values in
all, and value `(i, j)` is the scaled product of query `i` and key `j`, not of `j` and `i`. -/
theorem scaled_scores_shape (n m d : ℕ) (Q K : ℕ → ℕ → ℝ) :
    (scoreRows n m d Q K).length = n ∧
    (∀ row ∈ scoreRows n m d Q K, row.length = m) ∧
    (scoreRows n m d Q K).flatten.length = n * m ∧
    ∀ i < n, ∀ j < m, ((scoreRows n m d Q K)[i]?.bind fun row => row[j]?) =
      some ((∑ l ∈ Finset.range d, Q i l * K j l) / Real.sqrt d) := by
  refine ⟨by simp [scoreRows], ?_, ?_, ?_⟩
  · intro row h
    simp only [scoreRows, List.mem_map] at h
    obtain ⟨i, _, rfl⟩ := h
    simp
  · simp [scoreRows, List.length_flatten, Function.comp_def]
  · intro i hi j hj
    simp [scoreRows, hi, hj, div_eq_mul_inv]

/-! ## Variance -/

section Variance

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

omit [IsProbabilityMeasure μ] in
/-- A product of two independent square-integrable variables is square-integrable. -/
theorem memLp_two_mul_of_indep {X Y : Ω → ℝ} (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ)
    (h : IndepFun X Y μ) : MemLp (X * Y) 2 μ := by
  rw [memLp_two_iff_integrable_sq (hX.1.mul hY.1)]
  have hsq : IndepFun (fun ω => X ω ^ 2) (fun ω => Y ω ^ 2) μ :=
    h.comp (φ := fun t : ℝ => t ^ 2) (ψ := fun t : ℝ => t ^ 2) (by fun_prop) (by fun_prop)
  have := hsq.integrable_mul hX.integrable_sq hY.integrable_sq
  refine this.congr (Filter.Eventually.of_forall fun ω => ?_)
  simp [mul_pow]

/-- A product of two independent variables of mean 0 and variance 1 has variance 1. -/
theorem variance_mul_of_indep {X Y : Ω → ℝ} (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ)
    (h : IndepFun X Y μ) (hX0 : μ[X] = 0) (hY0 : μ[Y] = 0)
    (hX1 : Var[X; μ] = 1) (hY1 : Var[Y; μ] = 1) : Var[X * Y; μ] = 1 := by
  rw [variance_eq_sub hX, hX0] at hX1
  rw [variance_eq_sub hY, hY0] at hY1
  have hsq : IndepFun (X ^ 2) (Y ^ 2) μ := by
    have := h.comp (φ := fun t : ℝ => t ^ 2) (ψ := fun t : ℝ => t ^ 2) (by fun_prop) (by fun_prop)
    exact this
  rw [variance_eq_sub (memLp_two_mul_of_indep hX hY h), mul_pow,
    hsq.integral_mul_eq_mul_integral (hX.1.pow 2) (hY.1.pow 2),
    h.integral_mul_eq_mul_integral hX.1 hY.1, hX0, hY0]
  norm_num at hX1 hY1 ⊢
  rw [hX1, hY1, one_mul]

-- Status: proved
/-- **Scaling keeps the variance at 1.** If the `2 d` entries of a query and a key are independent,
with mean 0 and variance 1 (standard normal entries are one case), then the unscaled score has
variance `d` and the scaled score has variance 1. -/
theorem unit_variance_score {d : ℕ} (hd : 0 < d) (q k : Fin d → Ω → ℝ)
    (hind : iIndepFun (Sum.elim q k) μ)
    (hq : ∀ l, MemLp (q l) 2 μ) (hk : ∀ l, MemLp (k l) 2 μ)
    (hq0 : ∀ l, μ[q l] = 0) (hk0 : ∀ l, μ[k l] = 0)
    (hq1 : ∀ l, Var[q l; μ] = 1) (hk1 : ∀ l, Var[k l; μ] = 1) :
    Var[fun ω => ∑ l, q l ω * k l ω; μ] = d ∧
    Var[fun ω => (∑ l, q l ω * k l ω) / Real.sqrt d; μ] = 1 := by
  have hqk : ∀ l, IndepFun (q l) (k l) μ := fun l =>
    hind.indepFun (i := Sum.inl l) (j := Sum.inr l) (by simp)
  have hmeas : ∀ i, AEMeasurable (Sum.elim q k i) μ := by
    rintro (l | l)
    · exact (hq l).aemeasurable
    · exact (hk l).aemeasurable
  have hraw : Var[fun ω => ∑ l, q l ω * k l ω; μ] = d := by
    have hfun : (fun ω => ∑ l, q l ω * k l ω) = ∑ l, q l * k l := by
      funext ω; simp [Finset.sum_apply]
    rw [hfun, IndepFun.variance_sum
      (fun l _ => memLp_two_mul_of_indep (hq l) (hk l) (hqk l))
      (fun a _ b _ hab => hind.indepFun_mul_mul₀ hmeas (Sum.inl a) (Sum.inr a) (Sum.inl b)
        (Sum.inr b) (by simpa using hab) (by simp) (by simp) (by simpa using hab))]
    simp [variance_mul_of_indep (hq _) (hk _) (hqk _) (hq0 _) (hk0 _) (hq1 _) (hk1 _)]
  refine ⟨hraw, ?_⟩
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  simp only [div_eq_mul_inv]
  rw [variance_mul_const, hraw, inv_pow, Real.sq_sqrt hd'.le, mul_inv_cancel₀ hd'.ne']

end Variance

/-! ## Bound after QK-norm -/

/-- The squared Euclidean norm after RMSNorm is at most `A² d`, if the weights are at most `A`. -/
theorem sqNorm_rmsnorm_le {n : ℕ} (x γ : RVec (n + 1)) {ε A : ℝ} (hε : 0 < ε)
    (hγ : ∀ i, |γ i| ≤ A) :
    sqNorm (RMSNorm.rmsnorm x γ ε) ≤ A ^ 2 * (n + 1 : ℝ) := by
  have hm := RMSNorm.mean_sq_nonneg x
  have hpos : 0 < RMSNorm.mean_sq x + ε := by linarith
  have hn : (0 : ℝ) < n + 1 := by positivity
  have hterm : ∀ i, RMSNorm.rmsnorm x γ ε i ^ 2 ≤
      A ^ 2 * (x i ^ 2 / (RMSNorm.mean_sq x + ε)) := by
    intro i
    have h1 : γ i ^ 2 ≤ A ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hγ i) 2
    have h2 : 0 ≤ x i ^ 2 / (RMSNorm.mean_sq x + ε) := by positivity
    calc RMSNorm.rmsnorm x γ ε i ^ 2 = γ i ^ 2 * (x i ^ 2 / (RMSNorm.mean_sq x + ε)) := by
          simp only [RMSNorm.rmsnorm, RMSNorm.rms, mul_pow, div_pow, Real.sq_sqrt hpos.le]
          ring
      _ ≤ _ := mul_le_mul_of_nonneg_right h1 h2
  have hsum : ∑ i, x i ^ 2 = RMSNorm.mean_sq x * (n + 1 : ℝ) := by
    unfold RMSNorm.mean_sq; field_simp
  calc sqNorm (RMSNorm.rmsnorm x γ ε)
      ≤ ∑ i, A ^ 2 * (x i ^ 2 / (RMSNorm.mean_sq x + ε)) := Finset.sum_le_sum fun i _ => hterm i
    _ = A ^ 2 * ((n + 1 : ℝ) * (RMSNorm.mean_sq x / (RMSNorm.mean_sq x + ε))) := by
        rw [← Finset.mul_sum, ← Finset.sum_div, hsum]; ring
    _ ≤ A ^ 2 * ((n + 1 : ℝ) * 1) := by
        gcongr
        rw [div_le_one hpos]; linarith
    _ = _ := by ring

/-- With weights of at most `A` and `B` the scaled score is at most `A B √d_k`. -/
theorem weighted_score_bound {n : ℕ} (x y γq γk : RVec (n + 1)) {ε A B : ℝ} (hε : 0 < ε)
    (hq : ∀ i, |γq i| ≤ A) (hk : ∀ i, |γk i| ≤ B) :
    |dot (RMSNorm.rmsnorm x γq ε) (RMSNorm.rmsnorm y γk ε) / Real.sqrt (n + 1 : ℝ)| ≤
      A * B * Real.sqrt (n + 1 : ℝ) := by
  have hA : 0 ≤ A := (abs_nonneg _).trans (hq 0)
  have hB : 0 ≤ B := (abs_nonneg _).trans (hk 0)
  have hn : (0 : ℝ) < n + 1 := by positivity
  have hs : 0 < Real.sqrt (n + 1 : ℝ) := Real.sqrt_pos.mpr hn
  set u := RMSNorm.rmsnorm x γq ε
  set v := RMSNorm.rmsnorm y γk ε
  have hdot : dot u v ^ 2 ≤ (A * B * (n + 1 : ℝ)) ^ 2 :=
    calc dot u v ^ 2 ≤ sqNorm u * sqNorm v := dot_sq_le u v
      _ ≤ (A ^ 2 * (n + 1 : ℝ)) * (B ^ 2 * (n + 1 : ℝ)) :=
          mul_le_mul (sqNorm_rmsnorm_le x γq hε hq) (sqNorm_rmsnorm_le y γk hε hk)
            (Finset.sum_nonneg fun i _ => sq_nonneg _) (by positivity)
      _ = _ := by ring
  have habs := abs_le_of_sq_le_sq hdot (by positivity)
  rw [abs_div, abs_of_pos hs, div_le_iff₀ hs, mul_assoc, Real.mul_self_sqrt hn.le]
  exact habs

-- Status: proved
/-- **Score bound after QK-norm.** Normalize a query and a key head of width `d_k = n + 1` with
RMSNorm, with learned weights of absolute value at most 1. The scaled score is at most `√d_k`. -/
theorem qk_normed_score_bound {n : ℕ} (x y γq γk : RVec (n + 1)) {ε : ℝ} (hε : 0 < ε)
    (hq : ∀ i, |γq i| ≤ 1) (hk : ∀ i, |γk i| ≤ 1) :
    |dot (RMSNorm.rmsnorm x γq ε) (RMSNorm.rmsnorm y γk ε) / Real.sqrt (n + 1 : ℝ)| ≤
      Real.sqrt (n + 1 : ℝ) := by
  simpa using weighted_score_bound x y γq γk hε hq hk

/-! ## Scaling raises the entropy -/

/-- The logarithm of the softmax denominator. -/
noncomputable def logZ {n : ℕ} (x : RVec n) : ℝ := Real.log (∑ j, Real.exp (x j))

theorem log_softmax_eq {n : ℕ} (x : RVec (n + 1)) (j : Fin (n + 1)) :
    Real.log (softmax x j) = x j - logZ x := by
  rw [softmax, Real.log_div (Real.exp_pos _).ne' (sum_exp_pos x).ne', Real.log_exp, logZ]

/-- `H(softmax x) = log Z(x) - Σ softmax(x)_j x_j`. -/
theorem entropy_softmax_eq {n : ℕ} (x : RVec (n + 1)) :
    entropy (softmax x) = logZ x - ∑ j, softmax x j * x j := by
  have h : ∀ j, Real.negMulLog (softmax x j) = softmax x j * logZ x - softmax x j * x j := by
    intro j; rw [Real.negMulLog, log_softmax_eq]; ring
  simp only [entropy, h, Finset.sum_sub_distrib, ← Finset.sum_mul, partition_of_unity, one_mul]

/-- Gibbs' inequality for two softmax distributions that differ. -/
theorem gibbs_softmax {n : ℕ} (a b : RVec (n + 1)) (hne : ∃ j, softmax a j ≠ softmax b j) :
    (∑ j, softmax a j * b j) - logZ b < (∑ j, softmax a j * a j) - logZ a := by
  have hlt : ∑ j, softmax a j * (Real.log (softmax b j) - Real.log (softmax a j)) <
      ∑ j, (softmax b j - softmax a j) := by
    have key : ∀ j, softmax a j * (Real.log (softmax b j) - Real.log (softmax a j)) =
        softmax a j * Real.log (softmax b j / softmax a j) := fun j => by
      rw [Real.log_div (softmax_pos b j).ne' (softmax_pos a j).ne']
    have hr : ∀ j, softmax b j - softmax a j = softmax a j * (softmax b j / softmax a j - 1) :=
      fun j => by have := (softmax_pos a j).ne'; field_simp
    apply Finset.sum_lt_sum
    · intro j _
      rw [key, hr]
      exact mul_le_mul_of_nonneg_left
        (Real.log_le_sub_one_of_pos (div_pos (softmax_pos b j) (softmax_pos a j)))
        (softmax_pos a j).le
    · obtain ⟨j, hj⟩ := hne
      refine ⟨j, Finset.mem_univ j, ?_⟩
      rw [key, hr]
      refine mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos
        (div_pos (softmax_pos b j) (softmax_pos a j)) ?_) (softmax_pos a j)
      intro h
      exact hj ((div_eq_one_iff_eq (softmax_pos a j).ne').mp h).symm
  rw [Finset.sum_sub_distrib, partition_of_unity, partition_of_unity, sub_self] at hlt
  have hexp : ∑ j, softmax a j * (Real.log (softmax b j) - Real.log (softmax a j)) =
      (∑ j, softmax a j * b j) - logZ b - ((∑ j, softmax a j * a j) - logZ a) := by
    simp only [log_softmax_eq, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
      partition_of_unity, one_mul]
  linarith

/-- Two different scores stay different under a scaling below 1, relative to no scaling. -/
theorem softmax_scaled_ne {n : ℕ} (s : RVec (n + 1)) {β : ℝ} (hβ : β < 1) {i j : Fin (n + 1)}
    (hij : s i ≠ s j) : ∃ l, softmax s l ≠ softmax (fun l => β * s l) l := by
  by_contra h
  push_neg at h
  have hi := congrArg Real.log (h i)
  have hj := congrArg Real.log (h j)
  rw [log_softmax_eq, log_softmax_eq] at hi hj
  have : (1 - β) * (s i - s j) = 0 := by linear_combination hi - hj
  rcases mul_eq_zero.mp this with h0 | h0
  · linarith
  · exact hij (sub_eq_zero.mp h0)

-- Status: proved
/-- **Scaling prevents saturation.** For every `d_k > 1` and every row of scores that are not all
equal, the softmax of the scores divided by `√d_k` has strictly larger entropy than the softmax of
the scores themselves. For equal scores both are uniform and the entropies are the same. -/
theorem scaling_raises_entropy {n : ℕ} (s : RVec (n + 1)) {d : ℝ} (hd : 1 < d)
    (hs : ∃ i j, s i ≠ s j) :
    entropy (softmax s) < entropy (softmax fun j => s j / Real.sqrt d) := by
  have hsd : 1 < Real.sqrt d := by rw [Real.lt_sqrt zero_le_one]; simpa using hd
  set β := (Real.sqrt d)⁻¹ with hβdef
  have hβ0 : 0 < β := by positivity
  have hβ1 : β < 1 := inv_lt_one_of_one_lt₀ hsd
  have hfun : (fun j => s j / Real.sqrt d) = fun j => β * s j := by
    funext j; rw [div_eq_mul_inv, mul_comm]
  rw [hfun]
  obtain ⟨i, j, hij⟩ := hs
  obtain ⟨l, hl⟩ := softmax_scaled_ne s hβ1 hij
  have h1 := gibbs_softmax s (fun l => β * s l) ⟨l, hl⟩
  have h2 := gibbs_softmax (fun l => β * s l) s ⟨l, hl.symm⟩
  have hpull : ∀ p : RVec (n + 1), ∑ j, p j * (β * s j) = β * ∑ j, p j * s j := fun p => by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
  rw [entropy_softmax_eq, entropy_softmax_eq]
  simp only [hpull] at h1 h2 ⊢
  set P := ∑ j, softmax s j * s j
  set R := ∑ j, softmax (fun l => β * s l) j * s j
  have hPR : 0 < (1 - β) * (P - R) := by nlinarith
  have hlt : R < P := by
    have := (mul_pos_iff_of_pos_left (by linarith : (0 : ℝ) < 1 - β)).mp hPR
    linarith
  nlinarith [mul_pos hβ0 (sub_pos.mpr hlt)]

end ProvableContracts.Attention.ScaledScoreGuarantees
