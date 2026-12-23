import ProvableContracts.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.List.Sort
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic

/-!
# What the scored pruning methods promise: rows, columns, N:M, width, Wanda, SparseGPT

`apr prune --method structured|width|wanda|sparsegpt` is refused by name (tested in Rust). The
methods themselves exist only in the library, `aprender-core/src/pruning/`: `mask/mask.rs`
(`generate_row_mask`, `generate_column_mask`, `generate_nm_mask`), `width.rs` (`top_k_indices`),
`wanda.rs`, `calibration.rs`, `sparsegpt.rs`. Real numbers throughout; the code computes in f32.
-/

namespace ProvableContracts.Models

/-! ## Picking the k lowest -/

/-- The first `k` places after a stable sort by score. This is how the rows, columns and blocks that
go are picked, and the layers of `DepthPruner`. -/
def lowestPlaces {α : Type*} [LinearOrder α] (score : ℕ → α) (n k : ℕ) : List ℕ :=
  ((List.range n).insertionSort fun i j => score i ≤ score j).take k

/-- Exactly `k` different places are picked, also when scores are equal, and no place that is left
has a lower score than one that was picked. -/
theorem lowestPlaces_spec {α : Type*} [LinearOrder α] (score : ℕ → α) (n k : ℕ) (hk : k ≤ n) :
    (lowestPlaces score n k).length = k ∧ (lowestPlaces score n k).Nodup ∧
      (∀ i ∈ lowestPlaces score n k, i < n) ∧
      ∀ i ∈ lowestPlaces score n k, ∀ j < n, j ∉ lowestPlaces score n k → score i ≤ score j := by
  let r : ℕ → ℕ → Prop := fun i j => score i ≤ score j
  haveI : Std.Total r := ⟨fun i j => le_total (score i) (score j)⟩
  haveI : IsTrans ℕ r := ⟨fun _ _ _ h1 h2 => le_trans h1 h2⟩
  have hp : ((List.range n).insertionSort r).Perm (List.range n) := List.perm_insertionSort _ _
  have hs : ((List.range n).insertionSort r).Pairwise r := List.pairwise_insertionSort _ _
  rw [← List.take_append_drop k ((List.range n).insertionSort r), List.pairwise_append] at hs
  refine ⟨?_, (hp.nodup_iff.mpr List.nodup_range).sublist (List.take_sublist _ _), fun i hi => ?_,
    fun i hi j hj hn => ?_⟩
  · rw [lowestPlaces, List.length_take, List.length_insertionSort, List.length_range]; omega
  · exact List.mem_range.mp (hp.mem_iff.mp (List.mem_of_mem_take hi))
  · have hm := hp.mem_iff.mpr (List.mem_range.mpr hj)
    rw [← List.take_append_drop k ((List.range n).insertionSort r), List.mem_append] at hm
    exact hs.2.2 i hi j (hm.resolve_left hn)

/-- The rule that keeps the promise of magnitude pruning for equal weights too: zero the `k` lowest
PLACES. (`prune_magnitude` compares with a limit instead, see `prune_all_equal`.) -/
def pruneLowest (w : ℕ → ℚ) (n k i : ℕ) : ℚ :=
  if i ∈ lowestPlaces (fun i => |w i|) n k then 0 else w i

/-- Equal weights or not: exactly `k` places are zeroed, every other weight is untouched, and none
that stays is smaller than one that went. -/
theorem prune_lowest_spec (w : ℕ → ℚ) (n k : ℕ) (hk : k ≤ n) :
    ∃ gone : Finset ℕ, gone.card = k ∧ gone ⊆ Finset.range n ∧
      (∀ i ∈ gone, pruneLowest w n k i = 0) ∧ (∀ i ∉ gone, pruneLowest w n k i = w i) ∧
      ∀ i ∈ gone, ∀ j ∈ Finset.range n, j ∉ gone → |w i| ≤ |w j| := by
  obtain ⟨h1, h2, h3, h4⟩ := lowestPlaces_spec (fun i => |w i|) n k hk
  refine ⟨(lowestPlaces (fun i => |w i|) n k).toFinset, ?_, ?_, ?_, ?_, ?_⟩
  · rw [List.toFinset_card_of_nodup h2, h1]
  · intro i hi; exact Finset.mem_range.mpr (h3 i (List.mem_toFinset.mp hi))
  · intro i hi; rw [pruneLowest, if_pos (List.mem_toFinset.mp hi)]
  · intro i hi; rw [pruneLowest, if_neg fun h => hi (List.mem_toFinset.mpr h)]
  · intro i hi j hj hn
    exact h4 i (List.mem_toFinset.mp hi) j (Finset.mem_range.mp hj)
      fun h => hn (List.mem_toFinset.mpr h)

/-- `5, 5, -5, 5` with two zeros asked for: two zeros are written. -/
example : (List.range 4).map (pruneLowest ([5, 5, -5, 5].getD · 0) 4 2) = [0, 0, -5, 5] := by
  decide +kernel

/-! ## Whole rows and whole columns -/

/-- `generate_row_mask`: a row's score is the sum over the row; the `k` lowest rows get 0. -/
noncomputable def rowMask (score : ℕ → ℕ → ℝ) (rows cols k r _c : ℕ) : ℝ :=
  if r ∈ lowestPlaces (fun r => ∑ c ∈ Finset.range cols, score r c) rows k then 0 else 1

/-- `generate_column_mask`: the same over the columns. -/
noncomputable def colMask (score : ℕ → ℕ → ℝ) (rows cols k _r c : ℕ) : ℝ :=
  if c ∈ lowestPlaces (fun c => ∑ r ∈ Finset.range rows, score r c) cols k then 0 else 1

/-- `SparsityMask::apply` on the weights: exactly `k` rows become zero from end to end, every other
row is untouched, and no row that stays has a lower score than one that went. -/
theorem row_mask_whole_rows (w score : ℕ → ℕ → ℝ) (rows cols k : ℕ) (hk : k ≤ rows) :
    ∃ gone : Finset ℕ, gone.card = k ∧ gone ⊆ Finset.range rows ∧
      (∀ r ∈ gone, ∀ c, w r c * rowMask score rows cols k r c = 0) ∧
      (∀ r ∉ gone, ∀ c, w r c * rowMask score rows cols k r c = w r c) ∧
      ∀ r ∈ gone, ∀ r' ∈ Finset.range rows, r' ∉ gone →
        ∑ c ∈ Finset.range cols, score r c ≤ ∑ c ∈ Finset.range cols, score r' c := by
  obtain ⟨h1, h2, h3, h4⟩ :=
    lowestPlaces_spec (fun r => ∑ c ∈ Finset.range cols, score r c) rows k hk
  refine ⟨(lowestPlaces (fun r => ∑ c ∈ Finset.range cols, score r c) rows k).toFinset,
    ?_, ?_, ?_, ?_, ?_⟩
  · rw [List.toFinset_card_of_nodup h2, h1]
  · intro r hr; exact Finset.mem_range.mpr (h3 r (List.mem_toFinset.mp hr))
  · intro r hr c; rw [rowMask, if_pos (List.mem_toFinset.mp hr), mul_zero]
  · intro r hr c; rw [rowMask, if_neg (fun h => hr (List.mem_toFinset.mpr h)), mul_one]
  · intro r hr r' hr' hn
    exact h4 r (List.mem_toFinset.mp hr) r' (Finset.mem_range.mp hr')
      fun h => hn (List.mem_toFinset.mpr h)

/-- The same for columns. -/
theorem col_mask_whole_columns (w score : ℕ → ℕ → ℝ) (rows cols k : ℕ) (hk : k ≤ cols) :
    ∃ gone : Finset ℕ, gone.card = k ∧ gone ⊆ Finset.range cols ∧
      (∀ c ∈ gone, ∀ r, w r c * colMask score rows cols k r c = 0) ∧
      (∀ c ∉ gone, ∀ r, w r c * colMask score rows cols k r c = w r c) ∧
      ∀ c ∈ gone, ∀ c' ∈ Finset.range cols, c' ∉ gone →
        ∑ r ∈ Finset.range rows, score r c ≤ ∑ r ∈ Finset.range rows, score r c' :=
  row_mask_whole_rows (fun c r => w r c) (fun c r => score r c) cols rows k hk

/-! ## N:M groups and width: keeping the k highest -/

/-- `top_k_indices` of `width.rs`: the `k` highest scores, given back in ascending order of place.
`generate_nm_mask` picks its `N` of every `M` in the same way. -/
noncomputable def topPlaces (score : ℕ → ℝ) (n k : ℕ) : List ℕ :=
  (lowestPlaces (fun i => -score i) n k).insertionSort (· ≤ ·)

/-- Exactly `k` channels stay (`N` of every `M`), in their old order, and none that went has a
higher score than one that stayed. -/
theorem top_places_spec (score : ℕ → ℝ) (n k : ℕ) (hk : k ≤ n) :
    (topPlaces score n k).length = k ∧ (topPlaces score n k).Pairwise (· < ·) ∧
      (∀ i ∈ topPlaces score n k, i < n) ∧
      ∀ i ∈ topPlaces score n k, ∀ j < n, j ∉ topPlaces score n k → score j ≤ score i := by
  obtain ⟨h1, h2, h3, h4⟩ := lowestPlaces_spec (fun i => -score i) n k hk
  have hm : ∀ i, i ∈ topPlaces score n k ↔ i ∈ lowestPlaces (fun i => -score i) n k :=
    fun i => List.mem_insertionSort _
  have hnd : (topPlaces score n k).Nodup := (List.perm_insertionSort _ _).nodup_iff.mpr h2
  refine ⟨by rw [topPlaces, List.length_insertionSort, h1], ?_, fun i hi => h3 i ((hm i).mp hi),
    fun i hi j hj hn => ?_⟩
  · exact ((List.pairwise_insertionSort (· ≤ ·) _).and hnd).imp fun h => lt_of_le_of_ne h.1 h.2
  · exact neg_le_neg_iff.mp (h4 i ((hm i).mp hi) j hj fun h => hn ((hm j).mpr h))

example : lowestPlaces ([3, 1, 2, 1].getD · 0) 4 2 = [1, 3] := by decide +kernel

/-! ## Wanda: the weight times the norm of its input -/

/-- `WandaImportance::compute_from_tensors` for one weight: `|w| * sqrt(norm)`, with `eps` where the
norm is not positive. -/
noncomputable def wandaScore (eps w norm : ℝ) : ℝ := |w| * if norm ≤ 0 then √eps else √norm

/-- Why `|w|` times the L2 norm of the input is the right score: it is how much the output of the
neuron moves over the calibration samples `x` when this weight alone is set to zero. -/
theorem wanda_effect {S : ℕ} (w : ℝ) (x : Fin S → ℝ) :
    √(∑ s, (w * x s) ^ 2) = |w| * √(∑ s, x s ^ 2) := by
  simp only [mul_pow, ← Finset.mul_sum]
  rw [Real.sqrt_mul (sq_nonneg w), Real.sqrt_sq_eq_abs]

/-- Fed with the MEAN SQUARE of the input (`squared_mean` of the calibration), the code's score is
that effect, up to the factor `sqrt S` that is the same for every weight. -/
theorem wanda_mean_square_right {S : ℕ} (eps w : ℝ) (x : Fin S → ℝ) (hS : 0 < S)
    (hx : 0 < ∑ s, x s ^ 2) :
    wandaScore eps w ((∑ s, x s ^ 2) / S) * √S = √(∑ s, (w * x s) ^ 2) := by
  have h : (0 : ℝ) < S := by exact_mod_cast hS
  rw [wandaScore, if_neg (not_le.mpr (div_pos hx h)), wanda_effect, mul_assoc,
    ← Real.sqrt_mul (div_pos hx h).le, div_mul_cancel₀ _ h.ne']

/-- But the code feeds it `input_norms`, which is the ROOT of the mean square already, and takes the
root once more. That reverses the order: the weight 1 on an input of norm 9 scores 3, the weight 4
on an input of norm 1 scores 4, so the first goes, although the output moves by 9 without it and
only by 4 without the second. -/
theorem wanda_extra_root_reverses (eps : ℝ) :
    wandaScore eps 1 9 = 3 ∧ wandaScore eps 4 1 = 4 ∧
      √(∑ _s : Fin 1, ((4 : ℝ) * 1) ^ 2) < √(∑ _s : Fin 1, ((1 : ℝ) * 9) ^ 2) := by
  refine ⟨?_, ?_, Real.sqrt_lt_sqrt (by norm_num) (by norm_num)⟩
  · rw [wandaScore, if_neg (by norm_num), show (9 : ℝ) = 3 ^ 2 by norm_num,
      Real.sqrt_sq (by norm_num)]; norm_num
  · rw [wandaScore, if_neg (by norm_num), Real.sqrt_one]; norm_num

/-! ## SparseGPT: the score is the least damage -/

section SparseGPT
open Matrix
variable {n S : ℕ}

/-- `compute_hessian`: `X^T X / S`, plus the damping on the diagonal. -/
noncomputable def sparsegptHessian (X : Fin S → Fin n → ℝ) (damp : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun j k => (∑ s, X s j * X s k) / S + if j = k then damp else 0

/-- What the matrix measures: for a change `d` of the weights of one neuron, the mean square change
of its output over the samples, plus the damping. So it is never negative. -/
theorem hessian_measures (X : Fin S → Fin n → ℝ) (damp : ℝ) (d : Fin n → ℝ) :
    d ⬝ᵥ sparsegptHessian X damp *ᵥ d =
      (∑ s, (∑ j, X s j * d j) ^ 2) / S + damp * ∑ j, d j ^ 2 := by
  have h : ∀ j, (sparsegptHessian X damp *ᵥ d) j =
      (∑ s, X s j * ∑ k, X s k * d k) / S + damp * d j := by
    intro j
    simp only [mulVec, dotProduct, sparsegptHessian, of_apply, add_mul, Finset.sum_add_distrib,
      ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, if_true, add_left_inj,
      div_mul_eq_mul_div, ← Finset.sum_div, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]; simp only [mul_assoc]
  simp only [dotProduct, h, mul_add, Finset.sum_add_distrib, mul_div_assoc', ← Finset.sum_div,
    Finset.mul_sum]
  congr 1
  · rw [Finset.sum_comm]
    congr 1; refine Finset.sum_congr rfl fun s _ => ?_
    rw [sq, Finset.sum_mul]; refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  · exact Finset.sum_congr rfl fun j _ => by ring

private lemma column (H G : Matrix (Fin n) (Fin n) ℝ) (hG : H * G = 1) (j : Fin n)
    (d : Fin n → ℝ) : d ⬝ᵥ H *ᵥ (fun i => G i j) = d j := by
  have : H *ᵥ (fun i => G i j) = Pi.single j 1 := by
    funext i
    have := congrFun (congrFun hG i) j
    rw [mul_apply, one_apply] at this
    rw [mulVec, dotProduct, this, Pi.single_apply]
  rw [this, dotProduct_single_one]

/-- `compute_saliency` is `w^2 / G[j,j]`, `G` being the inverse of the matrix `H`. Whatever the
other weights of the neuron do to make up for it, taking weight `j` out costs at least that much.
`H` is symmetric, and never negative by `hessian_measures`; the code itself checks `0 < G[j,j]`. -/
theorem sparsegpt_score_least (H G : Matrix (Fin n) (Fin n) ℝ) (hs : Hᵀ = H)
    (hp : ∀ x, 0 ≤ x ⬝ᵥ H *ᵥ x) (hG : H * G = 1) (j : Fin n) (hj : 0 < G j j) (w : ℝ)
    (d : Fin n → ℝ) (hd : d j = -w) : w ^ 2 / G j j ≤ d ⬝ᵥ H *ᵥ d := by
  set u : Fin n → ℝ := fun i => G i j
  have h1 := column H G hG j d
  have h2 : u ⬝ᵥ H *ᵥ d = d j := by
    rw [dotProduct_mulVec, ← hs, vecMul_transpose, dotProduct_comm]; exact h1
  have h3 := column H G hG j u
  have h := hp (d - (d j / G j j) • u)
  rw [mulVec_sub, mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct,
    smul_dotProduct, dotProduct_smul, dotProduct_smul, h1, h2, h3] at h
  simp only [smul_eq_mul, u] at h
  rw [hd] at h
  have e : -w / G j j * G j j = -w := div_mul_cancel₀ _ hj.ne'
  rw [e, sub_self, sub_zero] at h
  have e2 : w ^ 2 / G j j = -w / G j j * -w := by ring
  linarith

/-- And that least cost is reached, but only when the other weights ARE changed, by
`-(w / G[j,j])` times column `j` of `G`. The library computes the score and never applies this
change, although its first line says "with weight compensation". -/
theorem sparsegpt_score_reached (H G : Matrix (Fin n) (Fin n) ℝ) (hG : H * G = 1) (j : Fin n)
    (hj : 0 < G j j) (w : ℝ) :
    ((-w / G j j) • fun i => G i j) j = -w ∧
      ((-w / G j j) • fun i => G i j) ⬝ᵥ H *ᵥ ((-w / G j j) • fun i => G i j) = w ^ 2 / G j j := by
  constructor
  · simp only [Pi.smul_apply, smul_eq_mul]; exact div_mul_cancel₀ _ hj.ne'
  · rw [mulVec_smul, dotProduct_smul, smul_dotProduct, column H G hG]
    simp only [smul_eq_mul]; field_simp

/-- `SparseGPTImportance::compute` has no samples at hand and makes ONE up, `v`, the root of the
mean square of each input. This is the inverse of the matrix it then gets. -/
noncomputable def oneSampleInverse (v : Fin n → ℝ) (damp : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun j k => ((if j = k then 1 else 0) - v j * v k / (damp + ∑ i, v i ^ 2)) / damp

/-- The score `compute` gives, in closed form. The norm of the input stands only in
`v[j]^2 / (damp + sum v^2)`, which is small when there are many inputs: then the score is
`damp * w^2` for every weight, and the activations no longer count. -/
theorem one_sample_score (v : Fin n → ℝ) (damp : ℝ) (hd : 0 < damp) (j : Fin n) (w : ℝ) :
    sparsegptHessian (fun _ : Fin 1 => v) damp * oneSampleInverse v damp = 1 ∧
      w ^ 2 / oneSampleInverse v damp j j =
        damp * w ^ 2 / (1 - v j ^ 2 / (damp + ∑ i, v i ^ 2)) := by
  have hS : 0 < damp + ∑ i, v i ^ 2 := add_pos_of_pos_of_nonneg hd
    (Finset.sum_nonneg fun i _ => sq_nonneg _)
  constructor
  · ext a b
    have h : ∀ k, sparsegptHessian (fun _ : Fin 1 => v) damp a k * oneSampleInverse v damp k b =
        (if k = b then v a * v b / damp else 0) -
          v a * v b / (damp + ∑ i, v i ^ 2) / damp * v k ^ 2 +
          if a = k then (if a = b then 1 else 0) - v a * v b / (damp + ∑ i, v i ^ 2) else 0 := by
      intro k
      have hS' := hS.ne'
      simp only [sparsegptHessian, oneSampleInverse, of_apply, Finset.univ_unique,
        Finset.sum_singleton, Nat.cast_one, div_one]
      generalize damp + ∑ i, v i ^ 2 = T at hS' ⊢
      by_cases h1 : a = k
      · subst h1
        by_cases h2 : a = b
        · subst h2; simp only [if_true]; field_simp
        · simp only [h2, if_true, if_false]; field_simp; ring
      · by_cases h2 : k = b
        · subst h2; simp only [h1, if_true, if_false]; field_simp; ring
        · simp only [h1, h2, if_false]; field_simp; ring
    rw [mul_apply]; simp only [h]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_ite_eq',
      Finset.sum_ite_eq, one_apply]
    simp only [Finset.mem_univ, if_true]
    field_simp; ring
  · simp only [oneSampleInverse, of_apply, if_true]
    rw [div_div_eq_mul_div, ← sq]; ring_nf

/-- Numbers: 100 inputs, one of root mean square 3 and 99 of 1, so `sum v^2 = 108`, and the default
damping 0.0108. The weight 1 on the loud input scores 0.0118, the weight 1.5 on a quiet one 0.0245,
so the loud one goes. For inputs that are independent the cost is `w^2 * (v^2 + damp)`: 9.01 for the
loud one and 2.27 for the quiet one. -/
theorem one_sample_score_reverses :
    (0.0108 : ℝ) * 1 ^ 2 / (1 - 3 ^ 2 / (0.0108 + 108)) <
        0.0108 * 1.5 ^ 2 / (1 - 1 ^ 2 / (0.0108 + 108)) ∧
      (1.5 : ℝ) ^ 2 * (1 ^ 2 + 0.0108) < 1 ^ 2 * (3 ^ 2 + 0.0108) := by
  constructor <;> norm_num

end SparseGPT

end ProvableContracts.Models
