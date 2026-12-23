import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.NormNum

/-!
# Linear Attention Key-Sum Normaliser

Models `LinearAttention::forward_linear` (one head, one batch) in
`crates/aprender-core/src/nn/transformer/attention_gqa.rs`. For feature maps `q` (`T x D`) and `k`
(`S x D`) given by `elu(x) + 1 > 0` and values `v` (`S x D`), the code computes
`out = q * (kᵀ * v)`, normaliser `N_t = ∑_j q_tj * (∑_s k_sj)` summing `k` over the sequence
dimension `S`, and `result_td = out_td / max(N_t, eps)` (`divide_with_eps`).

All statements are about real numbers; f32 rounding and that the Rust code follows these formulas
are tested, not proved.
-/

namespace ProvableContracts.Autograd

/-- Key-sum normaliser in `LinearAttention::forward_linear`
(`crates/aprender-core/src/nn/transformer/attention_gqa.rs`): `∑_j q_tj * (∑_s k_sj)`, summing
keys over the sequence axis `S`. -/
noncomputable def keySumNormaliser {T S D : ℕ}
    (q : Fin T → Fin D → ℝ) (k : Fin S → Fin D → ℝ) (t : Fin T) : ℝ :=
  ∑ j : Fin D, q t j * ∑ s : Fin S, k s j

/-- Output entry `(t, d)` of `LinearAttention::forward_linear`
(`crates/aprender-core/src/nn/transformer/attention_gqa.rs`): `(q * (kᵀ * v))_td / max(N_t, eps)`
using `divide_with_eps` (`max`, not `+ eps`). -/
noncomputable def keySumAttention {T S D : ℕ} (eps : ℝ)
    (q : Fin T → Fin D → ℝ) (k : Fin S → Fin D → ℝ) (v : Fin S → Fin D → ℝ)
    (t : Fin T) (d : Fin D) : ℝ :=
  (∑ j : Fin D, q t j * ∑ s : Fin S, k s j * v s d) / max (keySumNormaliser q k t) eps

/-- Models the normaliser in `LinearAttention::forward_linear`
(`crates/aprender-core/src/nn/transformer/attention_gqa.rs`). Holds unconditionally for all sizes
`T, S, D`: `keySumNormaliser` equals the sum over `s` of pairwise weights
`a_ts = ∑_j q_tj * k_sj`. -/
theorem keySumNormaliser_eq_weights {T S D : ℕ}
    (q : Fin T → Fin D → ℝ) (k : Fin S → Fin D → ℝ) (t : Fin T) :
    keySumNormaliser q k t = ∑ s : Fin S, ∑ j : Fin D, q t j * k s j := by
  unfold keySumNormaliser
  simp_rw [Finset.mul_sum]
  exact Finset.sum_comm

/-- Models `LinearAttention::forward_linear`
(`crates/aprender-core/src/nn/transformer/attention_gqa.rs`). Holds unconditionally for all sizes
`T, S, D` and all `eps, q, k, v`: the associative product `q * (kᵀ * v)` divided by
`max(N_t, eps)` equals the weighted sum of `v_sd` with weights `a_ts / max(N_t, eps)`. -/
theorem keySumAttention_weighted_sum {T S D : ℕ} (eps : ℝ)
    (q : Fin T → Fin D → ℝ) (k : Fin S → Fin D → ℝ) (v : Fin S → Fin D → ℝ)
    (t : Fin T) (d : Fin D) :
    keySumAttention eps q k v t d =
      ∑ s : Fin S,
        ((∑ j : Fin D, q t j * k s j) / max (keySumNormaliser q k t) eps) * v s d := by
  unfold keySumAttention
  have hnum : (∑ j : Fin D, q t j * ∑ s : Fin S, k s j * v s d) =
      ∑ s : Fin S, (∑ j : Fin D, q t j * k s j) * v s d := by
    calc (∑ j : Fin D, q t j * ∑ s : Fin S, k s j * v s d)
        = ∑ j : Fin D, ∑ s : Fin S, q t j * (k s j * v s d) := by simp_rw [Finset.mul_sum]
      _ = ∑ s : Fin S, ∑ j : Fin D, q t j * (k s j * v s d) := Finset.sum_comm
      _ = ∑ s : Fin S, ∑ j : Fin D, (q t j * k s j) * v s d := by simp_rw [mul_assoc]
      _ = ∑ s : Fin S, (∑ j : Fin D, q t j * k s j) * v s d := by simp_rw [← Finset.sum_mul]
  rw [hnum, Finset.sum_div]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [mul_div_right_comm]

/-- Models constant-value preservation of `LinearAttention::forward_linear`
(`crates/aprender-core/src/nn/transformer/attention_gqa.rs`). Hypotheses: `heps_le` (`eps ≤ N_t`,
not clamped; if `N_t < eps`, `divide_with_eps` divides by `eps` and shrinks the result),
`heps_pos` (`0 < eps`, preventing division by zero), and `hv` (`v_sd = c d` for all `s`;
otherwise the output is a weighted average). Under these, `keySumAttention` returns `c d`. -/
theorem keySumAttention_constant_value {T S D : ℕ} (eps : ℝ)
    (q : Fin T → Fin D → ℝ) (k : Fin S → Fin D → ℝ) (v : Fin S → Fin D → ℝ)
    (c : Fin D → ℝ) (t : Fin T) (d : Fin D)
    (heps_le : eps ≤ keySumNormaliser q k t) (heps_pos : 0 < eps)
    (hv : ∀ s : Fin S, v s d = c d) :
    keySumAttention eps q k v t d = c d := by
  rw [keySumAttention_weighted_sum]
  have hmax : max (keySumNormaliser q k t) eps = keySumNormaliser q k t := max_eq_left heps_le
  have hN_pos : 0 < keySumNormaliser q k t := lt_of_lt_of_le heps_pos heps_le
  simp_rw [hv, hmax]
  rw [← Finset.sum_mul, ← Finset.sum_div, ← keySumNormaliser_eq_weights,
    div_self (ne_of_gt hN_pos), one_mul]
example : keySumAttention 1 (fun (_ : Fin 1) (_ : Fin 1) => (2 : ℝ))
    (fun (_ : Fin 1) (_ : Fin 1) => (3 : ℝ)) (fun (_ : Fin 1) (_ : Fin 1) => (5 : ℝ)) 0 0 = 5 :=
  keySumAttention_constant_value (T := 1) (S := 1) (D := 1) 1
    (fun _ _ => 2) (fun _ _ => 3) (fun _ _ => 5) (fun _ => 5) 0 0
    (by unfold keySumNormaliser; simp only [Fin.sum_univ_one]; norm_num)
    (by norm_num) (fun _ => rfl)

/-- Models positivity of the normaliser in `LinearAttention::forward_linear`
(`crates/aprender-core/src/nn/transformer/attention_gqa.rs`). Hypotheses: `hq`, `hk` (all entries
positive, as for `elu(x) + 1`), `hS` (`0 < S`), `hD` (`0 < D`). If `S = 0` or `D = 0`, the sum
is `0` and `divide_with_eps` clamps to `eps`; if entries are nonpositive, `N_t` can be `≤ 0`. -/
theorem keySumNormaliser_pos {T S D : ℕ}
    (q : Fin T → Fin D → ℝ) (k : Fin S → Fin D → ℝ) (t : Fin T)
    (hq : ∀ j : Fin D, 0 < q t j) (hk : ∀ s : Fin S, ∀ j : Fin D, 0 < k s j)
    (hS : 0 < S) (hD : 0 < D) :
    0 < keySumNormaliser q k t := by
  unfold keySumNormaliser
  refine Finset.sum_pos (fun j _ => ?_) ⟨⟨0, hD⟩, Finset.mem_univ _⟩
  exact mul_pos (hq j) (Finset.sum_pos (fun s _ => hk s j) ⟨⟨0, hS⟩, Finset.mem_univ _⟩)
example : 0 < keySumNormaliser (fun (_ : Fin 1) (_ : Fin 2) => (1 : ℝ))
    (fun (_ : Fin 2) (_ : Fin 2) => (2 : ℝ)) 0 :=
  keySumNormaliser_pos (T := 1) (S := 2) (D := 2) (fun _ _ => 1) (fun _ _ => 2) 0
    (fun _ => by norm_num) (fun _ _ => by norm_num) (by norm_num) (by norm_num)

/-- Counterexample to the old buggy axis sum in `LinearAttention::forward_linear`
(`crates/aprender-core/src/nn/transformer/attention_gqa.rs`), which summed `k` over the head
dimension `D` instead of the sequence dimension `S` (and only ran when `S = D`). Gives a `2 x 2`
positive instance with constant `v = 1` where `keySumAttention` returns `1` but dividing by
`max(∑_j q_tj * ∑_d k_jd, eps)` gives `8 / 7 ≠ 1`. -/
theorem keySumNormaliser_old_wrong :
    ∃ (q k v : Fin 2 → Fin 2 → ℝ) (c : Fin 2 → ℝ) (eps : ℝ) (t d : Fin 2),
      (∀ i j, 0 < q i j) ∧ (∀ s j, 0 < k s j) ∧ 0 < eps ∧ (∀ s d', v s d' = c d') ∧
      keySumAttention eps q k v t d = c d ∧
      (∑ j : Fin 2, q t j * ∑ s : Fin 2, k s j * v s d) /
        max (∑ j : Fin 2, q t j * ∑ d' : Fin 2, k j d') eps ≠ c d := by
  refine ⟨fun _ j => match j.val with | 0 => 1 | _ => 2,
    fun s j => match s.val, j.val with | 0, 1 => 2 | _, _ => 1,
    fun _ _ => 1, fun _ => 1, 1, 0, 0, ?_, ?_, by norm_num, fun _ _ => rfl, ?_, ?_⟩
  · intro _ ⟨j, _⟩; cases j <;> norm_num
  · intro ⟨s, _⟩ ⟨j, _⟩; rcases s with _ | _ <;> rcases j with _ | _ | _ <;> norm_num
  · unfold keySumAttention keySumNormaliser
    simp only [Fin.sum_univ_two]
    rw [max_eq_left (by norm_num : (1 : ℝ) ≤ 1 * (1 + 1) + 2 * (2 + 1))]; norm_num
  · simp only [Fin.sum_univ_two]
    rw [max_eq_left (by norm_num : (1 : ℝ) ≤ 1 * (1 + 2) + 2 * (1 + 1))]; norm_num

end ProvableContracts.Autograd
