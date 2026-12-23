import ProvableContracts.Theorems.Models.PruneMergeLemmas

/-!
# Theorems on Model Pruning and Merging

Formal properties of finished-model merging and pruning across `aprender-core` and `apr-cli`.
Whole-number steps (counts, ranks, layer indices, tensor multiplicity) are proved exact over
`ℕ`/`Fin`/`Finset`/`List`; floating-point steps are proved over `ℝ` (rounding is tested, not
proved). Each doc comment names the Rust file/function and states **new code**, **old code**,
or **must-hold**.
-/

namespace ProvableContracts.Models

open Finset
open scoped Classical

/-! ## 1. Weighted merge -/

/-- **Weighted merge normalization, idempotence, permutation invariance, convex mean, unit pick.**
Rust: `aprender-core/src/format/converter/merge.rs` (`calculate_merge_weights`, `merge_tensors`)
and `apr-cli/src/commands/merge.rs:validate_weight_values` (new/old code, over `ℝ`).
Hypotheses: nonzero sum for normalization; sum `1` for equal models; nonneg weights (CLI-checked)
summing to `1` for convex mean bounds and weight-1 selection; none for permutation invariance. -/
theorem weightedMerge_props {k d : ℕ} (w : Fin k → ℝ) (models : Fin k → Fin d → ℝ) :
    ((∑ j : Fin k, w j) ≠ 0 → ∑ m : Fin k, normWeights w m = 1) ∧
    ((∑ m : Fin k, w m = 1) → ∀ x : Fin d → ℝ, weightedMerge w (fun _ => x) = x) ∧
    (∀ σ : Equiv.Perm (Fin k),
      weightedMerge (w ∘ σ) (models ∘ σ) = weightedMerge w models ∧
      weightedMerge (normWeights (w ∘ σ)) (models ∘ σ) =
        weightedMerge (normWeights w) models) ∧
    ((∀ m, 0 ≤ w m) → (∑ m : Fin k, w m = 1) →
      (∀ i lo hi, (∀ m, lo ≤ models m i) → (∀ m, models m i ≤ hi) →
        lo ≤ weightedMerge w models i ∧ weightedMerge w models i ≤ hi) ∧
      (∀ m₀, w m₀ = 1 → weightedMerge w models = models m₀)) := by
  refine ⟨fun hsum => by unfold normWeights; rw [← Finset.sum_div, div_self hsum],
    fun hsum x => by funext i; unfold weightedMerge; rw [← Finset.mul_sum, hsum, mul_one],
    fun σ => ?_, fun hw hsum => ⟨fun i lo hi hlo hhi => ?_, fun m₀ hm => ?_⟩⟩
  · have h1 : weightedMerge (w ∘ σ) (models ∘ σ) = weightedMerge w models := by
      funext i; unfold weightedMerge; exact Finset.sum_equiv σ (fun _ => by simp) (fun _ _ => rfl)
    have hsum : ∑ j : Fin k, (w ∘ σ) j = ∑ j : Fin k, w j :=
      Finset.sum_equiv σ (fun _ => by simp) (fun _ _ => rfl)
    have hnw : normWeights (w ∘ σ) = (normWeights w) ∘ σ := by
      funext m; unfold normWeights; rw [hsum]; rfl
    refine ⟨h1, ?_⟩
    rw [hnw]; funext i; unfold weightedMerge
    exact Finset.sum_equiv σ (fun _ => by simp) (fun _ _ => rfl)
  · unfold weightedMerge
    have h1 : ∑ m : Fin k, lo * w m = lo := by rw [← Finset.mul_sum, hsum, mul_one]
    have h2 : ∑ m : Fin k, hi * w m = hi := by rw [← Finset.mul_sum, hsum, mul_one]
    exact ⟨by
        rw [← h1]
        exact Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_right (hlo m) (hw m),
      by
        rw [← h2]
        exact Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_right (hhi m) (hw m)⟩
  · have hsplit := Finset.add_sum_erase Finset.univ w (Finset.mem_univ m₀)
    rw [hm, hsum] at hsplit
    have hzero : ∀ m ∈ Finset.univ.erase m₀, w m = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun m _ => hw m).mp (by linarith)
    funext i; unfold weightedMerge
    rw [← Finset.add_sum_erase Finset.univ (fun m => models m i * w m) (Finset.mem_univ m₀)]
    have hz : ∑ m ∈ Finset.univ.erase m₀, models m i * w m = 0 :=
      Finset.sum_eq_zero fun m hm' => by rw [hzero m hm', mul_zero]
    rw [hm, mul_one, hz, add_zero]

example :
    (2 : ℝ) ≤ weightedMerge (vec2 (1 / 4) (3 / 4)) (pair2 (vec2 2 6) (vec2 10 2)) 0 ∧
    weightedMerge (vec2 (1 / 4) (3 / 4)) (pair2 (vec2 2 6) (vec2 10 2)) 0 ≤ 10 :=
  ((weightedMerge_props (vec2 (1 / 4) (3 / 4)) (pair2 (vec2 2 6) (vec2 10 2))).2.2.2
    (fin2_forall (by simp only [pair2_zero]; norm_num) (by simp only [pair2_one]; norm_num))
    (by simp only [Fin.sum_univ_two, pair2_zero, pair2_one]; norm_num)).1 0 2 10
    (fin2_forall (by simp only [pair2_zero]; norm_num)
      (by simp only [pair2_one, pair2_zero]; norm_num))
    (fin2_forall (by simp only [pair2_zero]; norm_num)
      (by simp only [pair2_one, pair2_zero]; norm_num))

/-- **Code fault counterexample: library `calculate_merge_weights` accepts negative weights.**
Rust: `aprender-core/src/format/converter/merge.rs:351-374` (old and new code, over `ℝ`).
`w = [2, -1]` sums to `1 > 0` yet merges `[10]` and `[0]` to `20 ∉ [0, 10]`. -/
theorem weightedMerge_neg_weight_counterexample :
    (∑ m : Fin 2, vec2 2 (-1) m) = 1 ∧
    weightedMerge (vec2 2 (-1)) (pair2 (fun _ : Fin 1 => (10 : ℝ)) (fun _ => 0)) 0 = 20 := by
  refine ⟨by simp only [Fin.sum_univ_two, pair2_zero, pair2_one]; norm_num, ?_⟩
  unfold weightedMerge; simp only [Fin.sum_univ_two, pair2_zero, pair2_one]; norm_num

/-! ## 2. SLERP -/

/-- **SLERP first weight belongs to the first model: `(1, 0) ↦ a`, `(0, 1) ↦ b`.**
Rust: `aprender-core/src/format/converter/ties_merge.rs:slerp_t` and `merge.rs:slerp_vectors`
(new code, over `ℝ`). Hypothesis `hnotopp`: degenerate (`< 1e-12`) or not strictly opposite
(`-1 < cos ω`); opposite vectors hit `sin π = 0` (see `slerp_geometry`). -/
theorem slerp_endpoints {d : ℕ} (a b : Fin d → ℝ)
    (hnotopp : vecNorm a < (1 : ℝ) / 10 ^ 12 ∨ vecNorm b < (1 : ℝ) / 10 ^ 12 ∨
      -1 < vecDot a b / (vecNorm a * vecNorm b)) :
    slerpVec a b (slerpT 1 0) = a ∧ slerpVec a b (slerpT 0 1) = b ∧
    slerpVec a b (slerpTSingle 1) = a ∧ slerpVec a b (slerpTSingle 0) = b := by
  have ht0 : slerpT 1 0 = 0 := by unfold slerpT; norm_num
  have ht1 : slerpT 0 1 = 1 := by unfold slerpT; norm_num
  have hs0 : slerpTSingle 1 = 0 := by unfold slerpTSingle; norm_num
  have hs1 : slerpTSingle 0 = 1 := by unfold slerpTSingle; norm_num
  obtain ⟨hzero, hone⟩ := slerpVec_zero_and_one a b hnotopp
  rw [ht0, ht1, hs0, hs1]; exact ⟨hzero, hone, hzero, hone⟩

example : slerpVec (vec2 1 0) (vec2 0 1) (slerpT 1 0) = vec2 1 0 ∧
    slerpVec (vec2 1 0) (vec2 0 1) (slerpT 0 1) = vec2 0 1 :=
  let h := slerp_endpoints (vec2 1 0) (vec2 0 1)
    (Or.inr (Or.inr (by rw [vecNorm_e0, vecNorm_e1, vecDot_e0_e1]; norm_num)))
  ⟨h.1, h.2.1⟩

/-- **Counterexample (`MERGE-slerp-weights-inverted`): old SLERP swapped the two weights.**
Rust: `aprender-core/src/format/converter/ties_merge.rs:231` (old code, over `ℝ`).
With `a = [1, 0]`, `b = [0, 1]`, `weights = [1, 0]`, old code gives `[0, 1]`; new gives `[1, 0]`. -/
theorem slerp_old_swapped_counterexample :
    slerpVec (vec2 1 0) (vec2 0 1) (slerpTOld (vec2 1 0)) 0 = 0 ∧
    slerpVec (vec2 1 0) (vec2 0 1) (slerpTOld (vec2 1 0)) 1 = 1 ∧
    slerpVec (vec2 1 0) (vec2 0 1) (slerpT 1 0) 0 = 1 := by
  have hend := slerp_endpoints (vec2 1 0) (vec2 0 1)
    (Or.inr (Or.inr (by rw [vecNorm_e0, vecNorm_e1, vecDot_e0_e1]; norm_num)))
  have hold : slerpTOld (vec2 1 0) = slerpT 0 1 := by
    unfold slerpTOld slerpT; rw [pair2_zero]; norm_num
  rw [hold, hend.2.1, hend.1]; exact ⟨pair2_zero 0 1, pair2_one 0 1, pair2_zero 1 0⟩

/-- **SLERP unit norm on unit vectors, lerp on parallel (`c > 0`), and `sin π = 0` fault on `-a`.**
Rust: `aprender-core/src/format/converter/merge.rs:slerp_vectors` (new/old code, over `ℝ`).
Unit norm holds for equal vectors or `ω ≥ 1e-6` with `⟨a, b⟩ > -1` (distinct `ω < 1e-6` uses
unnormalized lerp); parallel `c · a` takes lerp; opposite `-a` (`‖a‖ ≥ 1e-12`) misses `|ω| < 1e-6`
and divides by `sin π = 0` (code fault; returns `0` over `ℝ`, explodes in `f64`). -/
theorem slerp_geometry {d : ℕ} (a b : Fin d → ℝ) (c t : ℝ) :
    (vecNorm a = 1 → vecNorm b = 1 →
      (a = b ∨ ((1 : ℝ) / 10 ^ 6 ≤ Real.arccos (vecDot a b) ∧ -1 < vecDot a b)) →
      vecNorm (slerpVec a b t) = 1) ∧
    (0 < c → slerpVec a (fun i => c * a i) t = lerpVec a (fun i => c * a i) t) ∧
    ((1 : ℝ) / 10 ^ 12 ≤ vecNorm a → slerpVec a (fun i => -a i) t = fun _ => 0) := by
  have hpar : ∀ {c' : ℝ}, 0 < c' →
      slerpVec a (fun i => c' * a i) t = lerpVec a (fun i => c' * a i) t := by
    intro c' hc'; unfold slerpVec; dsimp only
    by_cases hdeg :
        vecNorm a < (1 : ℝ) / 10 ^ 12 ∨ vecNorm (fun i => c' * a i) < (1 : ℝ) / 10 ^ 12
    · rw [if_pos hdeg]
    · rw [if_neg hdeg]
      have hna_pos : 0 < vecNorm a := by
        have : ¬ vecNorm a < (1 : ℝ) / 10 ^ 12 := fun h => hdeg (Or.inl h)
        linarith
      have hnsq : vecNormSq (fun i => c' * a i) = c' ^ 2 * vecNormSq a := by
        unfold vecNormSq; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
      have hnb : vecNorm (fun i => c' * a i) = c' * vecNorm a := by
        unfold vecNorm; rw [hnsq, Real.sqrt_mul (sq_nonneg c'), Real.sqrt_sq (le_of_lt hc')]
      have hdot : vecDot a (fun i => c' * a i) = c' * vecNormSq a := by
        unfold vecDot vecNormSq; rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by ring
      have hratio : vecDot a (fun i => c' * a i) /
          (vecNorm a * vecNorm (fun i => c' * a i)) = 1 := by
        rw [hdot, hnb, ← vecNorm_sq, sq]
        have hne1 : vecNorm a ≠ 0 := ne_of_gt hna_pos
        have hne2 : c' ≠ 0 := ne_of_gt hc'
        rw [show c' * (vecNorm a * vecNorm a) = vecNorm a * (c' * vecNorm a) by ring]
        exact div_self (mul_ne_zero hne1 (mul_ne_zero hne2 hne1))
      rw [hratio, clampUnit_eq_self (by norm_num) (le_refl 1), Real.arccos_one,
        if_pos (by norm_num)]
  refine ⟨fun hna hnb hbr => ?_, fun hc => hpar hc, fun hna => ?_⟩
  · rcases hbr with rfl | ⟨hge, hgt⟩
    · have h1 : (fun i => (1 : ℝ) * a i) = a := funext fun _ => one_mul _
      have hp := hpar one_pos; rw [h1] at hp
      have hl : lerpVec a a t = a := funext fun i => by unfold lerpVec; ring
      rw [hp, hl, hna]
    · have hbounds := vecDot_unit_bounds a b hna hnb
      have habs : |Real.arccos (vecDot a b)| = Real.arccos (vecDot a b) :=
        abs_of_nonneg (Real.arccos_nonneg _)
      have hnotpar : ¬ |Real.arccos (vecDot a b)| < (1 : ℝ) / 10 ^ 6 := by rw [habs]; linarith
      have hsin : Real.sin (Real.arccos (vecDot a b)) ≠ 0 :=
        ne_of_gt (slerp_sin_pos hgt hbounds.2 (by rw [habs]; exact hge))
      unfold slerpVec; dsimp only
      rw [hna, hnb, if_neg (by rintro (h | h) <;> norm_num at h), mul_one, div_one,
        clampUnit_eq_self hbounds.1 hbounds.2, if_neg hnotpar]
      set ω := Real.arccos (vecDot a b)
      have hsa : vecNormSq a = 1 := by rw [← vecNorm_sq, hna]; norm_num
      have hsb : vecNormSq b = 1 := by rw [← vecNorm_sq, hnb]; norm_num
      unfold vecNorm
      rw [vecNormSq_linear_comb, hsa, hsb, mul_one, mul_one,
        (Real.cos_arccos hbounds.1 hbounds.2).symm, slerp_trig_normSq ω t hsin, Real.sqrt_one]
  · have hnsq : vecNormSq (fun i => -a i) = vecNormSq a := by
      unfold vecNormSq; exact Finset.sum_congr rfl fun _ _ => by ring
    have hnb : vecNorm (fun i => -a i) = vecNorm a := by unfold vecNorm; rw [hnsq]
    have hdot : vecDot a (fun i => -a i) = -vecNormSq a := by
      unfold vecDot vecNormSq; rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    have hratio : vecDot a (fun i => -a i) / (vecNorm a * vecNorm a) = -1 := by
      rw [hdot, ← vecNorm_sq, sq]
      have hne : vecNorm a ≠ 0 := ne_of_gt (by linarith)
      rw [neg_div, div_self (mul_ne_zero hne hne)]
    have hpi : ¬ |Real.pi| < (1 : ℝ) / 10 ^ 6 := by
      rw [abs_of_pos Real.pi_pos]; linarith [Real.two_le_pi]
    unfold slerpVec; dsimp only
    rw [hnb, if_neg (by rintro (h | h) <;> linarith), hratio,
      clampUnit_eq_self (le_refl _) (by norm_num), Real.arccos_neg_one, if_neg hpi, Real.sin_pi]
    funext _; simp only [div_zero, zero_mul, add_zero]

example :
    vecNorm (slerpVec (vec2 1 0) (vec2 0 1) (1 / 2)) = 1 ∧
    slerpVec (vec2 1 0) (fun i => 2 * vec2 1 0 i) (1 / 2) =
      lerpVec (vec2 1 0) (fun i => 2 * vec2 1 0 i) (1 / 2) ∧
    slerpVec (vec2 1 0) (fun i => -vec2 1 0 i) (1 / 2) = fun _ => 0 := by
  have hg := slerp_geometry (vec2 1 0) (vec2 0 1) 2 (1 / 2)
  refine ⟨hg.1 vecNorm_e0 vecNorm_e1 (Or.inr ⟨?_, ?_⟩),
    hg.2.1 (by norm_num), hg.2.2 (by rw [vecNorm_e0]; norm_num)⟩
  · rw [vecDot_e0_e1, Real.arccos_zero]; linarith [Real.two_le_pi]
  · rw [vecDot_e0_e1]; norm_num

/-! ## 3. Magnitude pruning -/

/-- **Must-hold magnitude pruning: exact `⌊s * n⌋` zero count (with ties), kept unchanged & `≥`.**
Rust: `apr-cli/src/commands/prune_include_01.rs:prune_magnitude` (must-hold, exact `ℕ` count and
`ℝ` values). Hypotheses `hs0`, `hs1`: `s ∈ [0, 1]` (checked by `validate_prune_params`). -/
theorem pruneByRank_spec {n : ℕ} (v : Fin n → ℝ) (s : ℝ) (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    let k := pruneCount n s
    k ≤ n ∧
    (Finset.univ.filter (fun i : Fin n => pruneByRank v k i = 0)).card =
      max k (Finset.univ.filter (fun i : Fin n => v i = 0)).card ∧
    (∀ i j : Fin n, scoreRank (fun x => |v x|) i < k → k ≤ scoreRank (fun x => |v x|) j →
      pruneByRank v k i = 0 ∧ pruneByRank v k j = v j ∧ |v i| ≤ |v j|) := by
  have hk : pruneCount n s ≤ n := by
    unfold pruneCount
    have hle : s * (n : ℝ) ≤ (n : ℝ) := by nlinarith [Nat.cast_nonneg (α := ℝ) n]
    exact Nat.cast_le.mp ((Nat.floor_le (mul_nonneg hs0 (Nat.cast_nonneg n))).trans hle)
  refine ⟨hk, zero_card_pruneByRank v (pruneCount n s) hk, fun i j hi hj => ?_⟩
  unfold pruneByRank; rw [if_pos hi, if_neg (not_lt.mpr hj)]
  exact ⟨rfl, rfl, score_le_of_rank_lt (fun x => |v x|) (lt_of_lt_of_le hi hj)⟩

example :
    (Finset.univ.filter (fun i : Fin 4 =>
      pruneByRank (fun _ : Fin 4 => (2 : ℝ)) (pruneCount 4 (1 / 2)) i = 0)).card = 2 := by
  have h1 := (pruneByRank_spec (fun _ : Fin 4 => (2 : ℝ)) (1 / 2)
    (by norm_num) (by norm_num)).2.1
  dsimp only at h1
  have hc4 : pruneCount 4 (1 / 2) = 2 := by
    unfold pruneCount
    have h2 : (1 / 2 : ℝ) * (4 : ℕ) = ((2 : ℕ) : ℝ) := by norm_num
    rw [h2]; exact nat_floor_natCast 2
  have hz : (Finset.univ.filter (fun _ : Fin 4 => (2 : ℝ) = 0)).card = 0 := by
    have hne : (2 : ℝ) ≠ 0 := by norm_num
    simp [hne]
  rw [h1, hc4, hz]; decide

/-- **Code fault counterexamples: old `|v| < limit` (ties & `s = 1`), `v > limit`, `--sparsity 0`.**
Rust: `prune_include_01.rs:157-166`, `prune.rs:341-347`, `mask/mod.rs:278` (old and unfixed). -/
theorem prune_magnitude_old_counterexamples :
    (Finset.univ.filter (fun i : Fin 4 =>
      pruneThresholdLt (fun _ : Fin 4 => (2 : ℝ)) 2 i = 0)).card = 0 ∧
    (Finset.univ.filter (fun i : Fin 4 =>
      unstructuredMaskGt (fun _ : Fin 4 => (2 : ℝ)) 2 i = 0)).card = 4 ∧
    pruneThresholdLt (vec2 1 2) 2 1 = 2 ∧
    effectivePruneFraction (1 / 2) 0 = 1 / 2 := by
  refine ⟨?_, ?_, by unfold pruneThresholdLt; simp only [pair2_one]; rw [if_neg (by norm_num)],
    by unfold effectivePruneFraction; exact if_neg (lt_irrefl (0 : ℝ))⟩
  · have hemp : Finset.univ.filter (fun i : Fin 4 =>
        pruneThresholdLt (fun _ : Fin 4 => (2 : ℝ)) 2 i = 0) = ∅ := by
      ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, pruneThresholdLt]
      refine ⟨fun h => ?_, fun h => by simp at h⟩
      rw [if_neg (by norm_num)] at h; norm_num at h
    rw [hemp, Finset.card_empty]
  · have hall : Finset.univ.filter (fun i : Fin 4 =>
        unstructuredMaskGt (fun _ : Fin 4 => (2 : ℝ)) 2 i = 0) = Finset.univ := by
      ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true, unstructuredMaskGt]
      rw [if_neg (by norm_num)]
    rw [hall, Finset.card_univ, Fintype.card_fin]

/-! ## 4. Structured, width, Wanda, and SparseGPT -/

/-- **CLI refuses structured/width/Wanda/SparseGPT; old CLI broke structure on `[[1,10],[10,1]]`.**
Rust: `apr-cli/src/commands/prune.rs:validate_prune_params` (new code) and `:334` (old code). -/
theorem cli_prune_refuses_and_old_fault :
    (∀ m : CliPruneMethod, cliPruneAccepted m = true ↔ m = .magnitude ∨ m = .depth) ∧
    (let m : Fin 4 → ℝ := fun i => if i = 0 ∨ i = 3 then 1 else 10
     pruneThresholdLt m 10 0 = 0 ∧ pruneThresholdLt m 10 1 = 10 ∧
     pruneThresholdLt m 10 2 = 10 ∧ pruneThresholdLt m 10 3 = 0) := by
  refine ⟨fun m => by cases m <;> simp [cliPruneAccepted], ?_⟩
  dsimp only
  exact ⟨by unfold pruneThresholdLt; dsimp only; rw [if_pos (Or.inl rfl), if_pos (by norm_num)],
    by unfold pruneThresholdLt; dsimp only; rw [if_neg (by decide), if_neg (by norm_num)],
    by unfold pruneThresholdLt; dsimp only; rw [if_neg (by decide), if_neg (by norm_num)],
    by unfold pruneThresholdLt; dsimp only; rw [if_pos (Or.inr rfl), if_pos (by norm_num)]⟩

/-- **Library row and column pruning zero whole rows/columns, exact count `k`, lowest scores.**
Rust: `aprender-core/src/pruning/mask/mask.rs` (`generate_row_mask`, `generate_column_mask`,
library code, over `ℝ` and `ℕ`). Hypotheses: `k ≤ r` (rows) / `k ≤ c` (cols); non-empty other
axis avoids vacuous all-zero slices (`validate_row`/`validate_column` panic on 0). -/
theorem rowMask_and_colMask_spec :
    (∀ {r c : ℕ} (S : Fin r → Fin (c + 1) → ℝ) (k : ℕ), k ≤ r →
      (∀ i j₁ j₂, rowMask S k i j₁ = rowMask S k i j₂) ∧
      (Finset.univ.filter (fun i : Fin r => ∀ j, rowMask S k i j = 0)).card = k ∧
      (∀ i₁ i₂, scoreRank (rowScore S) i₁ < k → k ≤ scoreRank (rowScore S) i₂ →
        rowScore S i₁ ≤ rowScore S i₂)) ∧
    (∀ {r c : ℕ} (S : Fin (r + 1) → Fin c → ℝ) (k : ℕ), k ≤ c →
      (∀ i₁ i₂ j, colMask S k i₁ j = colMask S k i₂ j) ∧
      (Finset.univ.filter (fun j : Fin c => ∀ i, colMask S k i j = 0)).card = k ∧
      (∀ j₁ j₂, scoreRank (colScore S) j₁ < k → k ≤ scoreRank (colScore S) j₂ →
        colScore S j₁ ≤ colScore S j₂)) := by
  have hrow : ∀ {r c : ℕ} (S : Fin r → Fin (c + 1) → ℝ) (k : ℕ), k ≤ r →
      (∀ i j₁ j₂, rowMask S k i j₁ = rowMask S k i j₂) ∧
      (Finset.univ.filter (fun i : Fin r => ∀ j, rowMask S k i j = 0)).card = k ∧
      (∀ i₁ i₂, scoreRank (rowScore S) i₁ < k → k ≤ scoreRank (rowScore S) i₂ →
        rowScore S i₁ ≤ rowScore S i₂) := by
    intro r c S k hk
    refine ⟨fun _ _ _ => rfl, ?_, fun _ _ h1 h2 => score_le_of_rank_lt _ (lt_of_lt_of_le h1 h2)⟩
    have hset : Finset.univ.filter (fun i : Fin r => ∀ j : Fin (c + 1), rowMask S k i j = 0) =
        Finset.univ.filter (fun i : Fin r => scoreRank (rowScore S) i < k) := by
      ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, rowMask]
      by_cases hlt : scoreRank (rowScore S) i < k
      · rw [if_pos hlt]; exact ⟨fun _ => hlt, fun _ _ => rfl⟩
      · rw [if_neg hlt]; refine ⟨fun h => ?_, fun h => absurd h hlt⟩
        have h0 := h 0; norm_num at h0
    rw [hset, card_scoreRank_lt (rowScore S) k hk]
  exact ⟨hrow, fun S k hk =>
    let h := hrow (fun j i => S i j) k hk
    ⟨fun _ _ _ => rfl, h.2.1, h.2.2⟩⟩

example :
    (Finset.univ.filter (fun i : Fin 2 =>
      ∀ j : Fin 2, rowMask (pair2 (vec2 1 1) (vec2 5 5)) 1 i j = 0)).card = 1 ∧
    (Finset.univ.filter (fun j : Fin 2 =>
      ∀ i : Fin 2, colMask (pair2 (vec2 1 5) (vec2 1 5)) 1 i j = 0)).card = 1 :=
  ⟨(rowMask_and_colMask_spec.1 (pair2 (vec2 1 1) (vec2 5 5)) 1 (by omega)).2.1,
   (rowMask_and_colMask_spec.2 (pair2 (vec2 1 5) (vec2 1 5)) 1 (by omega)).2.1⟩

/-- **Wanda score `|w| · ‖x‖₂` properties and library double-sqrt fault (`W=[2,1], X=[4,9]`).**
Rust: `aprender-core/src/pruning/wanda.rs:compute_from_tensors` + `calibration.rs:101` (library
code vs spec, over `ℝ`; CLI refuses `--method wanda`). Hypotheses: `0 ≤ xNorm`, `|w₁| ≤ |w₂|`. -/
theorem wanda_score_and_fault (w₁ w₂ xNorm : ℝ) (hx : 0 ≤ xNorm) (hw : |w₁| ≤ |w₂|) :
    0 ≤ wandaSpecScore w₁ xNorm ∧
    wandaSpecScore (-w₁) xNorm = wandaSpecScore w₁ xNorm ∧
    wandaSpecScore w₁ xNorm ≤ wandaSpecScore w₂ xNorm ∧
    wandaSpecScore 2 4 < wandaSpecScore 1 9 ∧
    wandaCodeScore 1 9 (1 / 10 ^ 8) < wandaCodeScore 2 4 (1 / 10 ^ 8) := by
  unfold wandaSpecScore wandaCodeScore
  have hs4 : Real.sqrt 4 = 2 := by
    have h : (4 : ℝ) = 2 ^ 2 := by norm_num
    rw [h, Real.sqrt_sq (by norm_num)]
  have hs9 : Real.sqrt 9 = 3 := by
    have h : (9 : ℝ) = 3 ^ 2 := by norm_num
    rw [h, Real.sqrt_sq (by norm_num)]
  refine ⟨mul_nonneg (abs_nonneg w₁) hx, by rw [abs_neg], mul_le_mul_of_nonneg_right hw hx,
    by norm_num, ?_⟩
  rw [if_neg (by norm_num), if_neg (by norm_num), hs4, hs9]; norm_num

example : wandaSpecScore (-2) 4 ≤ wandaSpecScore 5 4 ∧
    wandaCodeScore 1 9 (1 / 10 ^ 8) < wandaCodeScore 2 4 (1 / 10 ^ 8) :=
  let h := wanda_score_and_fault (-2) 5 4 (by norm_num) (by norm_num)
  ⟨h.2.2.1, h.2.2.2.2⟩

/-! ## 5. Removing layers (depth pruning) -/

/-- **Depth pruning: refusal, order & no-gap renumbering, surviving tensors once, old fault.**
Rust: `apr-cli/src/commands/prune_include_01.rs` (`check_layers_present`, `prune_depth`, new vs
old code, exact `ℕ`/`List`). Valid removal requires nonempty `R ⊆ present` leaving `≥ 1` layer. -/
theorem depthPrune_spec {α β : Type*} [DecidableEq α] (n : ℕ) (R : Finset ℕ) :
    (∀ present : Finset ℕ,
      (R = ∅ ∨ (∃ r ∈ R, r ∉ present) ∨ present ⊆ R) → ¬ validLayerRemoval present R) ∧
    (validLayerRemoval (Finset.range n) R →
      let kept := (Finset.range n).filter (· ∉ R)
      kept.card = n - R.card ∧ 0 < kept.card ∧
      (∀ l₁ ∈ kept, ∀ l₂ ∈ kept, l₁ < l₂ → newLayerIndex R l₁ < newLayerIndex R l₂) ∧
      kept.image (newLayerIndex R) = Finset.range (n - R.card)) ∧
    (∀ (ref out : List (TensorKey α × β)),
      (ref.map Prod.fst).Nodup → out.Perm (depthPruneTensors R ref) →
      (out.map Prod.fst).Nodup ∧
      ∀ k' : TensorKey α, (out.map Prod.fst).count k' =
        if ∃ k ∈ ref.map Prod.fst, depthPruneKey R k = some k' then 1 else 0) ∧
    ((Finset.range 3).filter (· ∉ ({1} : Finset ℕ)) ≠ Finset.range 2 ∧
     (Finset.range 3).filter (· ∉ ({7, 8, 9} : Finset ℕ)) = Finset.range 3 ∧
     ¬ validLayerRemoval (Finset.range 3) ({7, 8, 9} : Finset ℕ)) := by
  have href : ∀ present R' : Finset ℕ,
      (R' = ∅ ∨ (∃ r ∈ R', r ∉ present) ∨ present ⊆ R') → ¬ validLayerRemoval present R' := by
    rintro present R' hbad ⟨hne, hsub, l, hl, hln⟩
    rcases hbad with rfl | ⟨r, hr, hrn⟩ | hall
    · exact hne.ne_empty rfl
    · exact hrn (hsub hr)
    · exact hln (hall hl)
  refine ⟨fun present hbad => href present R hbad, fun hval => ?_,
    fun ref out hnodup hperm => ?_, ?_, ?_,
    href (Finset.range 3) {7, 8, 9} (Or.inr (Or.inl ⟨7, by simp, by simp⟩))⟩
  · rcases hval with ⟨_, hR, l₀, hl₀, hl₀n⟩
    dsimp only
    have hcard : ((Finset.range n).filter (· ∉ R)).card = n - R.card := kept_card_eq n R hR
    have hinj : Set.InjOn (newLayerIndex R) ((Finset.range n).filter (· ∉ R)) := by
      intro a ha b hb hab
      have ha' := Finset.mem_filter.mp (Finset.mem_coe.mp ha)
      have hb' := Finset.mem_filter.mp (Finset.mem_coe.mp hb)
      rcases lt_trichotomy a b with h | h | h
      · exact absurd hab (ne_of_lt (newLayerIndex_strictMono R h ha'.2))
      · exact h
      · exact absurd hab.symm (ne_of_lt (newLayerIndex_strictMono R h hb'.2))
    refine ⟨hcard, Finset.card_pos.mpr ⟨l₀, Finset.mem_filter.mpr ⟨hl₀, hl₀n⟩⟩,
      fun _ h1 _ _ hlt => newLayerIndex_strictMono R hlt (Finset.mem_filter.mp h1).2, ?_⟩
    apply Finset.eq_of_subset_of_card_le
    · intro y hy; rcases Finset.mem_image.mp hy with ⟨l, hl, rfl⟩
      rcases Finset.mem_filter.mp hl with ⟨hln, hlR⟩
      rw [Finset.mem_range]
      calc newLayerIndex R l < newLayerIndex R n :=
            newLayerIndex_strictMono R (Finset.mem_range.mp hln) hlR
        _ = n - R.card := by rw [newLayerIndex_eq_kept_card, hcard]
    · rw [Finset.card_image_of_injOn hinj, hcard, Finset.card_range]
  · have hkeys : (depthPruneTensors R ref).map Prod.fst =
        (ref.map Prod.fst).filterMap (depthPruneKey R) := depthPruneTensors_keys R ref
    have hp : (out.map Prod.fst).Perm ((ref.map Prod.fst).filterMap (depthPruneKey R)) := by
      rw [← hkeys]; exact hperm.map Prod.fst
    have hnd : ((ref.map Prod.fst).filterMap (depthPruneKey R)).Nodup :=
      filterMap_nodup_of_inj (depthPruneKey R) (depthPruneKey_inj R) hnodup
    refine ⟨hp.nodup_iff.mpr hnd, fun k' => ?_⟩
    rw [perm_count_eq hp k', nodup_count_eq hnd k']
    simp only [List.mem_filterMap]
  · intro heq
    have h2 : 2 ∈ (Finset.range 3).filter (· ∉ ({1} : Finset ℕ)) := by simp
    rw [heq] at h2; simp at h2
  · ext x; simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_insert,
      Finset.mem_singleton, and_iff_left_iff_imp]; omega

example :
    (((Finset.range 3).filter (· ∉ ({1} : Finset ℕ))).image (newLayerIndex {1})) =
      Finset.range (3 - ({1} : Finset ℕ).card) ∧
    let ref : List (TensorKey ℕ × ℝ) :=
      [(.nonLayer 0, 1), (.layerTensor 1 0, 2), (.layerTensor 1 1, 3)]
    ((depthPruneTensors ({1} : Finset ℕ) ref).map Prod.fst).Nodup :=
  let h := depthPrune_spec (α := ℕ) (β := ℝ) 3 {1}
  ⟨(h.2.1 ⟨⟨1, by simp⟩, by intro x hx; simp at hx; subst hx; simp,
      ⟨0, by simp, by simp⟩⟩).2.2.2,
   (h.2.2.1 [(.nonLayer 0, (1 : ℝ)), (.layerTensor 1 0, 2), (.layerTensor 1 1, 3)] _
     (show ([.nonLayer 0, .layerTensor 1 0, .layerTensor 1 1] : List (TensorKey ℕ)).Nodup
       by decide)
     (List.Perm.refl _)).1⟩

/-! ## 6. Merged and pruned files keep every reference tensor exactly once -/

/-- **Merged and magnitude-pruned files check key-set equality and keep each ref tensor once.**
Rust: `merge.rs` (`verify_tensor_compatibility`, `merge_tensors`, `slerp_tensors`),
`prune_include_01.rs:prune_magnitude` (new/old code, exact `List`/`Finset`). -/
theorem merge_and_magPrune_keep_ref_once {α β γ : Type*} [DecidableEq α]
    (ref : List (α × β)) (f : α → β → γ) (out : List (α × γ))
    (hnodup : (ref.map Prod.fst).Nodup) (hperm : out.Perm (mapTensors f ref)) :
    (∀ other : Finset α, other.card = (ref.map Prod.fst).toFinset.card →
      (∀ k ∈ (ref.map Prod.fst).toFinset, k ∈ other) → other = (ref.map Prod.fst).toFinset) ∧
    (out.map Prod.fst).Nodup ∧
    ∀ k : α, (out.map Prod.fst).count k = if k ∈ ref.map Prod.fst then 1 else 0 := by
  have hmap : (mapTensors f ref).map Prod.fst = ref.map Prod.fst := by
    simp [mapTensors, List.map_map, Function.comp_def]
  have hp : (out.map Prod.fst).Perm (ref.map Prod.fst) := by rw [← hmap]; exact hperm.map Prod.fst
  refine ⟨fun other hc hsub =>
      (Finset.eq_of_subset_of_card_le (fun k hk => hsub k hk) (le_of_eq hc.symm)).symm,
    hp.nodup_iff.mpr hnodup, fun k => by rw [perm_count_eq hp k, nodup_count_eq hnodup k]⟩

example :
    let ref : List (ℕ × ℝ) := [(0, 1), (1, 2)]
    let out : List (ℕ × ℝ) := [(1, 2 * 2), (0, 1 * 2)]
    (out.map Prod.fst).Nodup ∧
    ∀ k : ℕ, (out.map Prod.fst).count k = if k ∈ ref.map Prod.fst then 1 else 0 :=
  (merge_and_magPrune_keep_ref_once [(0, (1 : ℝ)), (1, 2)] (fun _ x => x * 2)
    [(1, 2 * 2), (0, 1 * 2)] (show ([0, 1] : List ℕ).Nodup by decide)
    (List.Perm.swap (0, (1 : ℝ) * 2) (1, (2 : ℝ) * 2) [])).2

end ProvableContracts.Models
