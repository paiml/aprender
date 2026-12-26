import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The soft-target term of the distillation loss

Models `softmax`, `SoftTargets`, `kd_loss` and `kd_logit_gradient`
(`crates/aprender-train-distill/src/kd_step.rs`) for a vocabulary of `V` tokens: `s` and `t` are the
logits of student and teacher, `T` is the temperature, which the code lifts to at least `10⁻⁶`, and
`ε = 10⁻⁹` is the value below which it does not take the logarithm of a probability.

`klExact` is the divergence of the contract, `klCode` the one the code computes. They are equal while no
probability is below `ε`, and `klCode` is flat in a student probability below it.

All over the reals: the rounding of `f32` is not covered.
-/

namespace ProvableContracts.Training.SoftTargetKl

open Finset Real

variable {V : ℕ}

/-- `softmax`; the code subtracts the largest logit `m` first. -/
noncomputable def softmaxShifted (m : ℝ) (z : Fin V → ℝ) (i : Fin V) : ℝ :=
  exp (z i - m) / ∑ j, exp (z j - m)

noncomputable def softmaxOf (z : Fin V → ℝ) (i : Fin V) : ℝ := exp (z i) / ∑ j, exp (z j)

/-- `temperature.max(1e-6)` -/
noncomputable def safeT (T : ℝ) : ℝ := max T (1 / 10 ^ 6)

/-- The distribution `softmax(z / T)` of `SoftTargets::new` -/
noncomputable def soft (T : ℝ) (z : Fin V → ℝ) : Fin V → ℝ := softmaxOf fun i => z i / safeT T

/-- The floor under a probability before its logarithm is taken. -/
noncomputable def floorP : ℝ := 1 / 10 ^ 9

/-- `KL(p ‖ q)` -/
noncomputable def klExact (p q : Fin V → ℝ) : ℝ := ∑ i, p i * (log (p i) - log (q i))

/-- `forward_kl` -/
noncomputable def klCode (p q : Fin V → ℝ) : ℝ :=
  ∑ i, if 0 < p i then p i * (log (max (p i) floorP) - log (max (q i) floorP)) else 0

/-- `T² · KL`, the part of `kd_loss` with the factor `1 - alpha` -/
noncomputable def softTerm (T : ℝ) (s t : Fin V → ℝ) : ℝ :=
  safeT T * safeT T * klCode (soft T t) (soft T s)

/-- The part of `kd_logit_gradient` with the factor `1 - alpha` -/
noncomputable def softGrad (T : ℝ) (s t : Fin V → ℝ) (j : Fin V) : ℝ :=
  safeT T * (soft T s j - soft T t j)

/-- A distribution that gives every token a positive probability, as a softmax does. -/
def IsDist (p : Fin V → ℝ) : Prop := (∀ i, 0 < p i) ∧ ∑ i, p i = 1

theorem floorP_pos : 0 < floorP := by unfold floorP; positivity

theorem safeT_pos (T : ℝ) : 0 < safeT T := lt_max_of_lt_right (by positivity)

theorem sum_exp_pos (z : Fin V → ℝ) (i : Fin V) : 0 < ∑ j, exp (z j) :=
  (exp_pos (z i)).trans_le (single_le_sum (fun j _ => (exp_pos (z j)).le) (mem_univ i))

/-- Subtracting the largest logit changes nothing. -/
theorem softmaxShifted_eq (m : ℝ) (z : Fin V → ℝ) : softmaxShifted m z = softmaxOf z := by
  funext i
  unfold softmaxShifted softmaxOf
  simp only [exp_sub, ← sum_div]
  exact div_div_div_cancel_right₀ (exp_pos m).ne' _ _

theorem softmax_isDist (hV : 0 < V) (z : Fin V → ℝ) : IsDist (softmaxOf z) := by
  have h := sum_exp_pos z ⟨0, hV⟩
  refine ⟨fun i => div_pos (exp_pos _) h, ?_⟩
  unfold softmaxOf
  rw [← sum_div, div_self h.ne']

/-! ## The divergence -/

/-- One term of the divergence is at least `p - q`, and equal only for `p = q`. -/
theorem term_ge {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p - q ≤ p * (log p - log q) ∧ (p * (log p - log q) = p - q → p = q) := by
  have h : log q - log p = log (q / p) := (log_div hq.ne' hp.ne').symm
  have hx : 0 < q / p := div_pos hq hp
  have hpq : p * (q / p) = q := by field_simp
  constructor
  · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos hx) hp.le
    rw [← h, mul_sub, mul_sub, hpq] at this
    rw [mul_sub]
    linarith
  · intro he
    by_contra hne
    have hx1 : q / p ≠ 1 := fun h1 => hne (by rw [h1, mul_one] at hpq; exact hpq)
    have := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos hx hx1) hp
    rw [← h, mul_sub, mul_sub, hpq] at this
    rw [mul_sub] at he
    linarith

-- Status: proved
/-- **Gibbs' inequality**: the forward divergence of two distributions is not negative. -/
theorem forward_kl_not_negative {p q : Fin V → ℝ} (hp : IsDist p) (hq : IsDist q) : 0 ≤ klExact p q := by
  have h := sum_le_sum fun i (_ : i ∈ univ) => (term_ge (hp.1 i) (hq.1 i)).1
  rw [sum_sub_distrib, hp.2, hq.2, sub_self] at h
  exact h

theorem klCode_self (p : Fin V → ℝ) : klCode p p = 0 := by simp [klCode]

-- Status: proved
/-- **The divergence is 0 exactly for equal distributions**, and what the code computes is 0 for equal
distributions, whatever the floor does. -/
theorem forward_kl_zero_iff {p q : Fin V → ℝ} (hp : IsDist p) (hq : IsDist q) :
    (klExact p q = 0 ↔ p = q) ∧ (p = q → klCode p q = 0) := by
  refine ⟨⟨fun h => ?_, fun h => by simp [h, klExact]⟩, fun h => by rw [h, klCode_self]⟩
  have hs : ∑ i, (p i * (log (p i) - log (q i)) - (p i - q i)) = 0 := by
    rw [sum_sub_distrib, sum_sub_distrib, hp.2, hq.2, sub_self, sub_zero]
    exact h
  rw [sum_eq_zero_iff_of_nonneg fun i _ => sub_nonneg.2 (term_ge (hp.1 i) (hq.1 i)).1] at hs
  funext i
  exact (term_ge (hp.1 i) (hq.1 i)).2 (sub_eq_zero.1 (hs i (mem_univ i)))

theorem klCode_eq {p q : Fin V → ℝ} (hp : ∀ i, floorP ≤ p i) (hq : ∀ i, floorP ≤ q i) :
    klCode p q = klExact p q :=
  sum_congr rfl fun i _ => by
    rw [if_pos (floorP_pos.trans_le (hp i)), max_eq_left (hp i), max_eq_left (hq i)]

-- Status: proved
/-- **What the code computes for the soft targets.** While no probability is below `10⁻⁹` it is the
forward divergence `Σ p_t (ln p_t - ln p_s)`, and not negative. In every case it is at least `-V · 10⁻⁹`
and at most the divergence plus `V · 10⁻⁹`. -/
theorem code_kl_is_forward_kl (hV : 0 < V) (T : ℝ) (s t : Fin V → ℝ) :
    ((∀ i, floorP ≤ soft T t i) → (∀ i, floorP ≤ soft T s i) →
        klCode (soft T t) (soft T s) = klExact (soft T t) (soft T s) ∧
          0 ≤ klCode (soft T t) (soft T s)) ∧
      -(V * floorP) ≤ klCode (soft T t) (soft T s) ∧
      klCode (soft T t) (soft T s) ≤ klExact (soft T t) (soft T s) + V * floorP := by
  have hp : IsDist (soft T t) := softmax_isDist hV _
  have hq : IsDist (soft T s) := softmax_isDist hV _
  generalize soft T t = p at *
  generalize soft T s = q at *
  have hcard : ∑ _i : Fin V, floorP = V * floorP := by simp
  have hε := floorP_pos
  refine ⟨fun h1 h2 => ⟨klCode_eq h1 h2, klCode_eq h1 h2 ▸ forward_kl_not_negative hp hq⟩, ?_, ?_⟩
  · have hterm : ∀ i ∈ univ, p i - q i - floorP ≤
        if 0 < p i then p i * (log (max (p i) floorP) - log (max (q i) floorP)) else 0 := by
      intro i _
      rw [if_pos (hp.1 i)]
      have hm : max (q i) floorP ≤ q i + floorP := max_le (by linarith) (by linarith [hq.1 i])
      have hmpos : 0 < max (q i) floorP := lt_max_of_lt_right hε
      have h1 := (term_ge (hp.1 i) hmpos).1
      have h2 : p i * log (p i) ≤ p i * log (max (p i) floorP) :=
        mul_le_mul_of_nonneg_left (log_le_log (hp.1 i) (le_max_left _ _)) (hp.1 i).le
      rw [mul_sub] at h1 ⊢
      linarith
    have h := sum_le_sum hterm
    rw [sum_sub_distrib, sum_sub_distrib, hp.2, hq.2, hcard] at h
    unfold klCode
    linarith
  · unfold klCode klExact
    rw [← hcard, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [if_pos (hp.1 i)]
    have h1 : p i * log (q i) ≤ p i * log (max (q i) floorP) :=
      mul_le_mul_of_nonneg_left (log_le_log (hq.1 i) (le_max_left _ _)) (hp.1 i).le
    have h2 : p i * log (max (p i) floorP) ≤ p i * log (p i) + floorP := by
      rcases le_total floorP (p i) with h | h
      · rw [max_eq_left h]; linarith
      · rw [max_eq_right h]
        have := (term_ge (hp.1 i) hε).1
        rw [mul_sub] at this
        linarith [hp.1 i]
    rw [mul_sub, mul_sub]
    linarith

/-! ## The gradient -/

/-- The derivative of `log softmax(s / T)_i` in the logit `s_j`. -/
theorem hasDerivAt_log_soft (T : ℝ) (s : Fin V → ℝ) (i j : Fin V) :
    HasDerivAt (fun x => log (soft T (Function.update s j x) i))
      (((if i = j then 1 else 0) - soft T s j) / safeT T) (s j) := by
  have hT := (safeT_pos T).ne'
  have hz : ∀ k, HasDerivAt (fun x => Function.update s j x k / safeT T)
      ((if k = j then 1 else 0) / safeT T) (s j) := by
    intro k
    by_cases h : k = j
    · subst h
      simpa using (hasDerivAt_id (s k)).div_const (safeT T)
    · simpa [h, Function.update_of_ne h] using hasDerivAt_const (s j) (s k / safeT T)
  have hS : HasDerivAt (fun x => ∑ k, exp (Function.update s j x k / safeT T))
      (exp (s j / safeT T) / safeT T) (s j) := by
    have h := HasDerivAt.fun_sum fun k (_ : k ∈ univ) => (hz k).exp
    refine h.congr_deriv ?_
    simp [mul_ite, Finset.sum_ite_eq', div_eq_mul_inv]
  have hpos : ∀ x, 0 < ∑ k, exp (Function.update s j x k / safeT T) := fun x =>
    sum_exp_pos (fun k => Function.update s j x k / safeT T) i
  have hf : (fun x => log (soft T (Function.update s j x) i)) = fun x =>
      Function.update s j x i / safeT T - log (∑ k, exp (Function.update s j x k / safeT T)) := by
    funext x
    unfold soft softmaxOf
    rw [log_div (exp_pos _).ne' (hpos x).ne', log_exp]
  rw [hf]
  refine ((hz i).sub (hS.log (hpos (s j)).ne')).congr_deriv ?_
  have hu : Function.update s j (s j) = s := Function.update_eq_self j s
  rw [hu]
  unfold soft softmaxOf
  rw [sub_div]
  congr 1
  rw [div_right_comm]

/-- A weighted sum of functions with the derivatives of `log softmax` has the derivative `p_t - p_s`. -/
theorem hasDerivAt_scaled_kl (hV : 0 < V) (T : ℝ) (s t : Fin V → ℝ) (j : Fin V) (c : Fin V → ℝ)
    (g : Fin V → ℝ → ℝ)
    (hg : ∀ i, HasDerivAt (g i) (((if i = j then 1 else 0) - soft T s j) / safeT T) (s j)) :
    HasDerivAt (fun x => safeT T * safeT T * ∑ i, soft T t i * (c i - g i x)) (softGrad T s t j) (s j) := by
  have h := (HasDerivAt.fun_sum fun i (_ : i ∈ univ) =>
    ((hg i).const_sub (c i)).const_mul (soft T t i)).const_mul (safeT T * safeT T)
  refine h.congr_deriv ?_
  have hsum : ∑ i, soft T t i = 1 := (softmax_isDist hV _).2
  have h1 : ∀ i, soft T t i * -(((if i = j then 1 else 0) - soft T s j) / safeT T) =
      (soft T t i * soft T s j - if i = j then soft T t i else 0) / safeT T := by
    intro i
    split_ifs <;> ring
  rw [sum_congr rfl fun i _ => h1 i, ← sum_div, sum_sub_distrib, ← sum_mul, hsum, sum_ite_eq' univ j]
  have hT := (safeT_pos T).ne'
  simp only [mem_univ, if_true, softGrad]
  field_simp

-- Status: proved
/-- **Loss and gradient belong together.** The derivative of `T² · KL(p_t ‖ p_s)` in the logit `s_j` is
`T (p_s_j - p_t_j)`, the term of `kd_logit_gradient`, for all logits. The logged loss has that derivative
wherever every student probability is above `10⁻⁹`. `T` is the temperature after the code has lifted it
to at least `10⁻⁶`. -/
theorem gradient_of_soft_term (hV : 0 < V) (T : ℝ) (s t : Fin V → ℝ) (j : Fin V) :
    HasDerivAt (fun x => safeT T * safeT T * klExact (soft T t) (soft T (Function.update s j x)))
        (softGrad T s t j) (s j) ∧
      ((∀ i, floorP < soft T s i) →
        HasDerivAt (fun x => softTerm T (Function.update s j x) t) (softGrad T s t j) (s j)) := by
  refine ⟨hasDerivAt_scaled_kl hV T s t j _ _ fun i => hasDerivAt_log_soft T s i j, fun hfl => ?_⟩
  have hfun : (fun x => softTerm T (Function.update s j x) t) = fun x => safeT T * safeT T *
      ∑ i, soft T t i * (log (max (soft T t i) floorP) -
        log (max (soft T (Function.update s j x) i) floorP)) := by
    funext x
    unfold softTerm klCode
    refine congrArg _ (sum_congr rfl fun i _ => if_pos ((softmax_isDist hV _).1 i))
  rw [hfun]
  refine hasDerivAt_scaled_kl hV T s t j _ _ fun i => ?_
  have hd := hasDerivAt_log_soft T s i j
  refine hd.congr_of_eventuallyEq ?_
  have hcont : ContinuousAt (fun x => soft T (Function.update s j x) i) (s j) := by
    have h := hd.continuousAt.rexp
    refine h.congr (Filter.Eventually.of_forall fun x => ?_)
    exact exp_log ((softmax_isDist hV _).1 i)
  have hev := hcont.eventually_const_lt (u := floorP) (by
    simpa only [Function.update_eq_self] using hfl i)
  filter_upwards [hev] with x hx
  rw [max_eq_left hx.le]

end ProvableContracts.Training.SoftTargetKl
