import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Supervised SimCSE Hard Negatives

Models `SimCSE::supervised_loss` in
`crates/aprender-core/src/nn/self_supervised_byol_simcse.rs`.

For anchor `i` in a batch of size `n`, `q j` is the temperature-scaled cosine similarity between
anchor `i` and positive `j`, and `h j` is the temperature-scaled cosine similarity between anchor
`i` and hard negative `j`. The repaired code includes every in-batch hard negative `h j` in the
softmax denominator (`simcseDenAll`), whereas the old code pushed only the anchor's own hard
negative `h i` (`simcseDenOwn`). Including all hard negatives, shifting by `M` for numerical
stability, and averaging over the batch are choices of the loss formula, not derivatives. With an
empty negatives slice nothing changed.
-/

namespace ProvableContracts.Autograd

/-- Shifting every score in a finite nonempty log-sum-exp by an arbitrary constant `M` and adding
`M` back leaves the exact real value unchanged. Choosing `M` (the maximum similarity in code) is a
numerical stability choice of the implementation, not a derivative.

- `ht`: `t` is nonempty, so the sum of exponentials is strictly positive. -/
theorem simcse_shifted_logSumExp {α : Type*} (t : Finset α) (ht : t.Nonempty)
    (v : α → ℝ) (M : ℝ) :
    Real.log (∑ a ∈ t, Real.exp (v a - M)) + M = Real.log (∑ a ∈ t, Real.exp (v a)) := by
  have hsum : 0 < ∑ a ∈ t, Real.exp (v a) :=
    Finset.sum_pos (fun a _ => Real.exp_pos (v a)) ht
  have hrew : ∑ a ∈ t, Real.exp (v a - M) = (∑ a ∈ t, Real.exp (v a)) * Real.exp (-M) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [sub_eq_add_neg, Real.exp_add]
  rw [hrew, Real.log_mul hsum.ne' (Real.exp_pos (-M)).ne', Real.log_exp,
    add_assoc, neg_add_cancel, add_zero]

/-- Repaired supervised SimCSE denominator for anchor `i`: sums `exp (q i)`, `exp (h j)` over all
in-batch hard negatives `j`, and `exp (q j)` over all other positives `j ≠ i`. This choice of
denominator defines the supervised contrastive objective rather than a derivative. -/
noncomputable def simcseDenAll {n : ℕ} (q h : Fin n → ℝ) (i : Fin n) : ℝ :=
  Real.exp (q i) + ∑ j, Real.exp (h j) + ∑ j ∈ Finset.univ.erase i, Real.exp (q j)

/-- Old supervised SimCSE denominator for anchor `i`: included only the single hard negative `h i`
instead of summing over all hard negatives `h j`. This models the pre-repair loss choice rather
than a derivative. -/
noncomputable def simcseDenOwn {n : ℕ} (q h : Fin n → ℝ) (i : Fin n) : ℝ :=
  Real.exp (q i) + Real.exp (h i) + ∑ j ∈ Finset.univ.erase i, Real.exp (q j)

/-- Per-anchor supervised SimCSE loss `-q i + log den` for positive score `q i` and denominator
`den`. This is the chosen cross-entropy contrastive loss formula, not a derivative. -/
noncomputable def simcseAnchorLoss {n : ℕ} (q : Fin n → ℝ) (i : Fin n) (den : ℝ) : ℝ :=
  -q i + Real.log den

private lemma simcseDenOwn_pos {n : ℕ} (q h : Fin n → ℝ) (i : Fin n) :
    0 < simcseDenOwn q h i := by
  unfold simcseDenOwn
  exact add_pos_of_pos_of_nonneg (add_pos (Real.exp_pos (q i)) (Real.exp_pos (h i)))
    (Finset.sum_nonneg fun j _ => (Real.exp_pos (q j)).le)

private lemma simcseDenAll_eq_add {n : ℕ} (q h : Fin n → ℝ) (i : Fin n) :
    simcseDenAll q h i = simcseDenOwn q h i + ∑ j ∈ Finset.univ.erase i, Real.exp (h j) := by
  unfold simcseDenAll simcseDenOwn
  rw [← Finset.add_sum_erase Finset.univ (fun j => Real.exp (h j)) (Finset.mem_univ i),
    ← add_assoc (Real.exp (q i)), add_right_comm]

private lemma simcseDenAll_pos {n : ℕ} (q h : Fin n → ℝ) (i : Fin n) :
    0 < simcseDenAll q h i := by
  rw [simcseDenAll_eq_add]
  exact add_pos_of_pos_of_nonneg (simcseDenOwn_pos q h i)
    (Finset.sum_nonneg fun j _ => (Real.exp_pos (h j)).le)

/-- For any anchor `i` and arbitrary real scores `q, h`, the repaired anchor loss minus the old
anchor loss equals the log ratio `log (simcseDenAll q h i / simcseDenOwn q h i)`. This compares
the two chosen loss definitions directly; no derivative is involved. -/
theorem simcse_allHardNegatives_loss_sub {n : ℕ} (q h : Fin n → ℝ) (i : Fin n) :
    simcseAnchorLoss q i (simcseDenAll q h i) - simcseAnchorLoss q i (simcseDenOwn q h i) =
      Real.log (simcseDenAll q h i / simcseDenOwn q h i) := by
  unfold simcseAnchorLoss
  rw [add_sub_add_left_eq_sub,
    Real.log_div (simcseDenAll_pos q h i).ne' (simcseDenOwn_pos q h i).ne']

/-- Whenever the batch has at least two samples, the repaired anchor loss strictly exceeds the old
anchor loss because at least one additional hard negative contributes a positive exponential term.
This is a property of the chosen loss definitions, not a derivative.

- `hn`: `2 ≤ n`, meaning the batch contains at least one other sample `j ≠ i`. -/
theorem simcse_allHardNegatives_loss_sub_pos {n : ℕ} (q h : Fin n → ℝ) (i : Fin n)
    (hn : 2 ≤ n) :
    0 < simcseAnchorLoss q i (simcseDenAll q h i) -
        simcseAnchorLoss q i (simcseDenOwn q h i) := by
  rw [simcse_allHardNegatives_loss_sub]
  refine Real.log_pos ((one_lt_div (simcseDenOwn_pos q h i)).mpr ?_)
  rw [simcseDenAll_eq_add]
  have hcard : 1 < Fintype.card (Fin n) := by rw [Fintype.card_fin]; omega
  have ⟨j, hj⟩ := Fintype.exists_ne_of_one_lt_card hcard i
  have hne : (Finset.univ.erase i).Nonempty := ⟨j, Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩⟩
  exact lt_add_of_pos_right _ (Finset.sum_pos (fun j _ => Real.exp_pos (h j)) hne)

/-- Averaged over a batch of size `n ≥ 2`, the repaired supervised SimCSE batch loss strictly
exceeds the old batch loss for all real similarity matrices `q` (anchor-positive) and `h`
(anchor-hard-negative). Both the denominator inclusion and the `1 / n` mean are loss choices, not
derivatives.

- `hn`: `2 ≤ n`, ensuring each anchor has at least one other hard negative in the batch. -/
theorem simcse_allHardNegatives_batch_loss_sub_pos {n : ℕ} (q h : Fin n → Fin n → ℝ)
    (hn : 2 ≤ n) :
    0 < (∑ i : Fin n, simcseAnchorLoss (q i) i (simcseDenAll (q i) (h i) i)) / (n : ℝ) -
        (∑ i : Fin n, simcseAnchorLoss (q i) i (simcseDenOwn (q i) (h i) i)) / (n : ℝ) := by
  rw [← sub_div, ← Finset.sum_sub_distrib]
  refine div_pos ?_ (Nat.cast_pos.mpr (by omega))
  refine Finset.sum_pos (fun i _ => simcse_allHardNegatives_loss_sub_pos (q i) (h i) i hn) ?_
  exact ⟨⟨0, by omega⟩, Finset.mem_univ _⟩

/-- For a single-sample batch (`n = 1`), there are no other hard negatives `j ≠ i`, so the repaired
and old denominators coincide. This is an algebraic property of the chosen denominators, not a
derivative. -/
theorem simcse_allHardNegatives_single_sample (q h : Fin 1 → ℝ) (i : Fin 1) :
    simcseDenAll q h i = simcseDenOwn q h i := by
  rw [simcseDenAll_eq_add]
  have hzero : ∑ j ∈ Finset.univ.erase i, Real.exp (h j) = 0 :=
    Finset.sum_eq_zero fun j hj => absurd (Subsingleton.elim j i) (Finset.mem_erase.mp hj).1
  rw [hzero, add_zero]

example :
    let q : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then 2 else 0
    let h : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then 1 else 0
    Real.log (∑ a ∈ (Finset.univ : Finset (Fin 2)), Real.exp (q 0 a - 2)) + 2 =
        Real.log (∑ a ∈ (Finset.univ : Finset (Fin 2)), Real.exp (q 0 a))
      ∧ 0 < simcseAnchorLoss (q 0) 0 (simcseDenAll (q 0) (h 0) 0) -
          simcseAnchorLoss (q 0) 0 (simcseDenOwn (q 0) (h 0) 0)
      ∧ 0 < (∑ i : Fin 2, simcseAnchorLoss (q i) i (simcseDenAll (q i) (h i) i)) /
              ((2 : ℕ) : ℝ) -
            (∑ i : Fin 2, simcseAnchorLoss (q i) i (simcseDenOwn (q i) (h i) i)) /
              ((2 : ℕ) : ℝ) := by
  intro q h
  have ht : (Finset.univ : Finset (Fin 2)).Nonempty := ⟨0, Finset.mem_univ 0⟩
  have hn : 2 ≤ 2 := le_rfl
  exact ⟨simcse_shifted_logSumExp Finset.univ ht (q 0) 2,
    simcse_allHardNegatives_loss_sub_pos (q 0) (h 0) 0 hn,
    simcse_allHardNegatives_batch_loss_sub_pos q h hn⟩

end ProvableContracts.Autograd
