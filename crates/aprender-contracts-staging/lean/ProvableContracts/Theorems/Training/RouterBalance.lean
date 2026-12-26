import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The load-balance loss of a mixture of experts

Models `MixtureOfExperts::compute_load_balance_loss` (`crates/aprender-core/src/ensemble/moe.rs`) for `n`
tokens and `N` experts. `p t i` is the probability that the router's softmax gives expert `i` for token
`t`, and `top t` the set of the experts the token goes to, `k` with the largest probabilities; how the
code breaks ties does not matter.

All over the reals: the rounding of `f32` is not covered.
-/

namespace ProvableContracts.Training.RouterBalance

open Finset

variable {n N : ℕ}

/-- What the router did with a batch. -/
structure Routing (n N k : ℕ) where
  p : Fin n → Fin N → ℝ
  top : Fin n → Finset (Fin N)
  p_nonneg : ∀ t i, 0 ≤ p t i
  p_sum : ∀ t, ∑ i, p t i = 1
  top_card : ∀ t, (top t).card = k
  top_largest : ∀ t, ∀ i ∈ top t, ∀ j ∉ top t, p t j ≤ p t i

variable {k : ℕ} (r : Routing n N k)

/-- `expert_counts` -/
def count (i : Fin N) : ℕ := ∑ t, if i ∈ r.top t then 1 else 0

/-- `f_i`; the code divides by at least 1. -/
noncomputable def share (i : Fin N) : ℝ := (count r i : ℝ) / max ((n * k : ℕ) : ℝ) 1

/-- `P_i` -/
noncomputable def meanProb (i : Fin N) : ℝ := (∑ t, r.p t i) / n

/-- `P_i` as it was summed before the fix: only over the tokens that go to expert `i` -/
noncomputable def meanProbTopOnly (i : Fin N) : ℝ := (∑ t, if i ∈ r.top t then r.p t i else 0) / n

/-- The loss for given `P` -/
noncomputable def lossWith (α : ℝ) (P : Fin N → ℝ) : ℝ := (∑ i, share r i * P i) * N * α

/-- `compute_load_balance_loss` -/
noncomputable def balanceLoss (α : ℝ) : ℝ := lossWith r α (meanProb r)

theorem share_nonneg (i : Fin N) : 0 ≤ share r i := by unfold share; positivity

theorem meanProb_nonneg (i : Fin N) : 0 ≤ meanProb r i :=
  div_nonneg (sum_nonneg fun t _ => r.p_nonneg t i) (Nat.cast_nonneg n)

theorem share_eq (hn : 0 < n) (hk : 0 < k) (i : Fin N) : share r i = (count r i : ℝ) / (n * k) := by
  have h : (1 : ℝ) ≤ ((n * k : ℕ) : ℝ) := by exact_mod_cast Nat.mul_pos hn hk
  rw [share, max_eq_left h, Nat.cast_mul]

theorem count_sum : ∑ i, count r i = n * k := by
  unfold count
  rw [sum_comm]
  simp [r.top_card]

-- Status: proved
/-- **`P` counts every expert on every token.** `P_i` is the mean of the whole softmax, so the `P_i`
sum to 1, and so do the shares `f_i` of the routed tokens. -/
theorem probabilities_and_shares_sum_to_one (hn : 0 < n) (hk : 0 < k) :
    (∀ i, meanProb r i = 1 / n * ∑ t, r.p t i) ∧ ∑ i, meanProb r i = 1 ∧ ∑ i, share r i = 1 := by
  have h1 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have h2 : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  refine ⟨fun i => by unfold meanProb; ring, ?_, ?_⟩
  · unfold meanProb
    rw [← sum_div, sum_comm, sum_congr rfl fun t _ => r.p_sum t]
    simp [h1]
  · rw [sum_congr rfl fun i _ => share_eq r hn hk i, ← sum_div, ← Nat.cast_sum, count_sum, Nat.cast_mul]
    exact div_self (mul_ne_zero h1 h2)

-- Status: proved
/-- **The code computes the Switch loss** `α N Σ f_i P_i`, with `f_i = count_i / (n k)`. -/
theorem code_computes_switch_loss (hn : 0 < n) (hk : 0 < k) (α : ℝ) :
    balanceLoss r α = α * N * ∑ i, (count r i : ℝ) / (n * k) * (1 / n * ∑ t, r.p t i) := by
  unfold balanceLoss lossWith
  rw [sum_congr rfl fun i _ => by
    rw [share_eq r hn hk i, (probabilities_and_shares_sum_to_one r hn hk).1 i]]
  ring

/-- The `k` largest of `N` numbers have at least the share `k / N` of the sum. -/
theorem top_share (t : Fin n) : (k : ℝ) ≤ N * ∑ i ∈ r.top t, r.p t i := by
  have hswap : ((r.top t)ᶜ.card : ℝ) * ∑ i ∈ r.top t, r.p t i ≥ (k : ℝ) * ∑ j ∈ (r.top t)ᶜ, r.p t j := by
    have h : ∑ i ∈ r.top t, ∑ j ∈ (r.top t)ᶜ, r.p t j ≤ ∑ i ∈ r.top t, ∑ j ∈ (r.top t)ᶜ, r.p t i :=
      sum_le_sum fun i hi => sum_le_sum fun j hj => r.top_largest t i hi j (mem_compl.1 hj)
    simp only [sum_const, nsmul_eq_mul, r.top_card, ← mul_sum] at h
    exact h
  have hsum : ∑ i ∈ r.top t, r.p t i + ∑ j ∈ (r.top t)ᶜ, r.p t j = 1 := by
    rw [sum_add_sum_compl, r.p_sum]
  have hc : (k : ℝ) + ((r.top t)ᶜ.card : ℝ) = N := by
    have h := card_add_card_compl (r.top t)
    rw [r.top_card, Fintype.card_fin] at h
    exact_mod_cast h
  have h3 : ∑ j ∈ (r.top t)ᶜ, r.p t j = 1 - ∑ i ∈ r.top t, r.p t i := by linarith
  rw [h3] at hswap
  rw [← hc]
  linarith

theorem share_le (hn : 0 < n) (hk : 0 < k) (i : Fin N) : share r i ≤ 1 / k := by
  have h1 : (0 : ℝ) < n := by exact_mod_cast hn
  have h2 : (0 : ℝ) < k := by exact_mod_cast hk
  have hc : (count r i : ℝ) ≤ n := by
    have : count r i ≤ ∑ _t : Fin n, 1 := sum_le_sum fun t _ => by split_ifs <;> omega
    exact_mod_cast this.trans (by simp)
  rw [share_eq r hn hk, div_le_div_iff₀ (mul_pos h1 h2) h2]
  nlinarith

/-- Every token has at least its own share in the sum of `f_i P_i`. -/
theorem share_mul_ge (hn : 0 < n) (hk : 0 < k) : 1 / (n : ℝ) ≤ N * ∑ i, share r i * meanProb r i := by
  have h1 : (0 : ℝ) < n := by exact_mod_cast hn
  have h2 : (0 : ℝ) < k := by exact_mod_cast hk
  have hown : ∀ i, (∑ t, if i ∈ r.top t then r.p t i else 0) ≤ (count r i : ℝ) * ∑ t, r.p t i := by
    intro i
    unfold count
    push_cast
    rw [sum_mul]
    refine sum_le_sum fun t _ => ?_
    split_ifs
    · rw [one_mul]; exact single_le_sum (fun s _ => r.p_nonneg s i) (mem_univ t)
    · rw [zero_mul]
  have hall : (n : ℝ) * k ≤ N * ∑ i, (count r i : ℝ) * ∑ t, r.p t i := by
    calc (n : ℝ) * k = ∑ _t : Fin n, (k : ℝ) := by simp
      _ ≤ ∑ t, N * ∑ i ∈ r.top t, r.p t i := sum_le_sum fun t _ => top_share r t
      _ = N * ∑ i, ∑ t, if i ∈ r.top t then r.p t i else 0 := by
        rw [← mul_sum, sum_comm]
        simp
      _ ≤ _ := mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => hown i) (Nat.cast_nonneg N)
  have he : N * ∑ i, share r i * meanProb r i =
      (N * ∑ i, (count r i : ℝ) * ∑ t, r.p t i) / (n * k * n) := by
    rw [mul_div_assoc, sum_div]
    refine congrArg _ (sum_congr rfl fun i _ => ?_)
    rw [share_eq r hn hk, meanProb, div_mul_div_comm]
  rw [he, div_le_div_iff₀ h1 (by positivity)]
  nlinarith

-- Status: proved
/-- **Balance gives the loss `α`, and the loss has these bounds.** If the shares `f_i` are all `1 / N`, or
the mean probabilities `P_i` are, the loss is `α`. That is not the least value: for `n` tokens the loss
lies between `α / n` and `α N / k`. If the shares agree with the mean probabilities it is at least `α`. -/
theorem balanced_loss_and_bounds (hn : 0 < n) (hk : 0 < k) (hN : 0 < N) {α : ℝ} (hα : 0 ≤ α) :
    (((∀ i, share r i = 1 / N) ∨ ∀ i, meanProb r i = 1 / N) → balanceLoss r α = α) ∧
      α / n ≤ balanceLoss r α ∧ balanceLoss r α ≤ α * N / k ∧
      ((∀ i, share r i = meanProb r i) → α ≤ balanceLoss r α) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨-, hP, hf⟩ := probabilities_and_shares_sum_to_one r hn hk
  unfold balanceLoss lossWith
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro (h | h)
    · rw [sum_congr rfl fun i _ => by rw [h i], ← mul_sum, hP]
      field_simp
    · rw [sum_congr rfl fun i _ => by rw [h i], ← sum_mul, hf]
      field_simp
  · have := mul_le_mul_of_nonneg_right (share_mul_ge r hn hk) hα
    calc α / n = 1 / (n : ℝ) * α := by ring
      _ ≤ _ := this
      _ = _ := by ring
  · have h : ∑ i, share r i * meanProb r i ≤ 1 / k := by
      calc _ ≤ ∑ i, 1 / (k : ℝ) * meanProb r i := sum_le_sum fun i _ =>
            mul_le_mul_of_nonneg_right (share_le r hn hk i) (meanProb_nonneg r i)
        _ = 1 / k := by rw [← mul_sum, hP, mul_one]
    calc _ ≤ 1 / (k : ℝ) * N * α :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h hN'.le) hα
      _ = _ := by ring
  · intro h
    have hsq := sq_sum_le_card_mul_sum_sq (s := univ) (f := meanProb r)
    rw [hP, card_univ, Fintype.card_fin, one_pow] at hsq
    have he : ∑ i, share r i * meanProb r i = ∑ i, meanProb r i ^ 2 :=
      sum_congr rfl fun i _ => by rw [h i, sq]
    rw [he]
    calc α = 1 * α := (one_mul α).symm
      _ ≤ (N * ∑ i, meanProb r i ^ 2) * α := mul_le_mul_of_nonneg_right hsq hα
      _ = _ := by ring

theorem sum_lt_iff {ι : Type*} [Fintype ι] {f g : ι → ℝ} (h : ∀ i, f i ≤ g i) :
    ∑ i, f i < ∑ i, g i ↔ ∃ i, f i < g i := by
  constructor
  · intro hlt
    by_contra hn
    push_neg at hn
    exact absurd (sum_le_sum fun i (_ : i ∈ univ) => hn i) (not_le.2 hlt)
  · rintro ⟨i, hi⟩
    exact sum_lt_sum (fun j _ => h j) ⟨i, mem_univ i, hi⟩

-- Status: proved
/-- **What the old sum left out.** Summing `P_i` only over the tokens that go to expert `i` never gives a
larger loss, and gives a smaller one exactly if some expert that gets a token has a positive probability
on a token that does not go to it. -/
theorem top_only_loss_is_too_small (hn : 0 < n) (hk : 0 < k) (hN : 0 < N) {α : ℝ} (hα : 0 < α) :
    lossWith r α (meanProbTopOnly r) ≤ balanceLoss r α ∧
      (lossWith r α (meanProbTopOnly r) < balanceLoss r α ↔
        ∃ i t, 0 < count r i ∧ i ∉ r.top t ∧ 0 < r.p t i) := by
  have h1 : (0 : ℝ) < n := by exact_mod_cast hn
  have h2 : (0 : ℝ) < k := by exact_mod_cast hk
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hle : ∀ i t, (if i ∈ r.top t then r.p t i else 0) ≤ r.p t i := by
    intro i t
    split_ifs
    · exact le_rfl
    · exact r.p_nonneg t i
  have hP : ∀ i, meanProbTopOnly r i ≤ meanProb r i := fun i =>
    div_le_div_of_nonneg_right (sum_le_sum fun t _ => hle i t) h1.le
  have hterm : ∀ i, share r i * meanProbTopOnly r i ≤ share r i * meanProb r i := fun i =>
    mul_le_mul_of_nonneg_left (hP i) (share_nonneg r i)
  have hscale : (0 : ℝ) < N * α := mul_pos hN' hα
  unfold balanceLoss lossWith
  simp only [mul_assoc _ (N : ℝ) α]
  refine ⟨mul_le_mul_of_nonneg_right (sum_le_sum fun i _ => hterm i) hscale.le, ?_⟩
  rw [mul_lt_mul_iff_left₀ hscale, sum_lt_iff hterm]
  constructor
  · rintro ⟨i, hi⟩
    have hs : 0 < share r i := (share_nonneg r i).lt_of_ne fun h => by simp [← h] at hi
    have hm := (mul_lt_mul_iff_right₀ hs).1 hi
    unfold meanProbTopOnly meanProb at hm
    rw [div_lt_div_iff_of_pos_right h1, sum_lt_iff (hle i)] at hm
    obtain ⟨t, ht⟩ := hm
    refine ⟨i, t, ?_, ?_, ?_⟩
    · rw [share_eq r hn hk] at hs
      by_contra h0
      rw [Nat.eq_zero_of_not_pos h0] at hs
      simp at hs
    · intro hmem
      simp [hmem] at ht
    · by_contra h0
      split_ifs at ht with hmem
      · exact lt_irrefl _ ht
      · exact h0 ht
  · rintro ⟨i, t, hc, hmem, hpos⟩
    have hs : 0 < share r i := by
      rw [share_eq r hn hk]
      have : (0 : ℝ) < count r i := by exact_mod_cast hc
      positivity
    refine ⟨i, mul_lt_mul_of_pos_left ?_ hs⟩
    unfold meanProbTopOnly meanProb
    exact div_lt_div_of_pos_right (sum_lt_sum (fun t _ => hle i t) ⟨t, mem_univ t, by simpa [hmem]⟩) h1

end ProvableContracts.Training.RouterBalance
