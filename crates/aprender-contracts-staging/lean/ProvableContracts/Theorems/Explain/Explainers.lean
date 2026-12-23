import Mathlib.Tactic
import ProvableContracts.Theorems.Explain.Shapley

/-! What a user may rely on from the repaired explainers of `aprender-core` and `aprender-serve`:
Shapley values, permutation importance and the counterfactual search, over exact real numbers
(the code uses `f32` and `f64`), with the old rules and the numbers they gave. -/

namespace ProvableContracts.Explain
open Finset Equiv

variable {n m : ℕ}

section Shap

lemma shapleyExact_const (V : Finset (Fin n) → ℝ) (i : Fin n) (c : ℝ)
    (h : ∀ S, i ∉ S → V (insert i S) - V S = c) : shapleyExact V i = c := by
  have hf : (n.factorial : ℝ) ≠ 0 := by exact_mod_cast n.factorial_ne_zero
  rw [shapleyExact_eq_mean_orders, sum_congr rfl fun σ _ => h (before σ i) (by simp [before])]
  simp [Fintype.card_perm, hf]

lemma coalitionValue_univ (hm : 0 < m) (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ)
    (bg : Fin m → Fin n → ℝ) : coalitionValue f x bg univ = f x := by
  have : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  simp [coalitionValue, this]

lemma coalitionValue_empty (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) (bg : Fin m → Fin n → ℝ) :
    coalitionValue f x bg ∅ = expectedValue f bg := by
  simp [coalitionValue, expectedValue]

/-- Up to 10 features (`shapley_exact`): the shares add up to the prediction minus the base value,
for every model. `0 < m`: both crates refuse an empty background. -/
theorem shap_adds_up (hm : 0 < m) (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ)
    (bg : Fin m → Fin n → ℝ) :
    ∑ i, shapleyExact (coalitionValue f x bg) i = f x - expectedValue f bg := by
  set V := coalitionValue f x bg with hV
  have hf : (n.factorial : ℝ) ≠ 0 := by exact_mod_cast n.factorial_ne_zero
  have h : ∀ σ : Perm (Fin n), ∑ i, (V (insert i (before σ i)) - V (before σ i)) = V univ - V ∅ :=
    fun σ => by
      have h1 := pass_sum V (orderOf σ) ∅ 0
      have h2 : (orderOf σ).toFinset = univ := by
        ext j; simpa [orderOf, List.mem_ofFn] using ⟨σ j, by simp⟩
      simpa [pass_order, h2] using h1
  simp only [shapleyExact_eq_mean_orders]
  rw [← sum_div, sum_comm, sum_congr rfl fun σ _ => h σ, hV, coalitionValue_univ hm,
    coalitionValue_empty, sum_const, card_univ, Fintype.card_perm, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ hf]

/-- More than 10 features (`shapley_permutations`): they add up as well, whatever the generator
draws. `n_samples.max(1)` gives at least one order, and a shuffle keeps every feature. -/
theorem shap_sampled_adds_up (hm : 0 < m) (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ)
    (bg : Fin m → Fin n → ℝ) (orders : List (List (Fin n))) (h0 : orders ≠ [])
    (h : ∀ o ∈ orders, ∀ i, i ∈ o) :
    ∑ i, shapleySampled (coalitionValue f x bg) orders i = f x - expectedValue f bg := by
  set V := coalitionValue f x bg with hV
  have key : ∀ φ : Fin n → ℝ,
      ∑ i, (orders.foldl (fun φ (o : List (Fin n)) =>
        (o.foldl (orderStep V) (∅, V ∅, φ)).2.2) φ) i =
      ∑ i, φ i + orders.length * (V univ - V ∅) := by
    clear h0
    induction orders with
    | nil => simp
    | cons o os ih =>
      intro φ
      have hu : o.toFinset = univ := by ext j; simpa using h o (by simp) j
      rw [List.foldl_cons, ih fun o' ho' => h o' (by simp [ho']), pass_sum, hu]
      simp only [empty_union, List.length_cons, Nat.cast_add, Nat.cast_one]
      ring
  have hl : (orders.length : ℝ) ≠ 0 := by exact_mod_cast (List.length_pos_iff.mpr h0).ne'
  simp only [shapleySampled]
  rw [← sum_div, key, hV, coalitionValue_univ hm, coalitionValue_empty]
  simp [hl]

lemma coalitionValue_unused {i : Fin n} {f : (Fin n → ℝ) → ℝ}
    (h : ∀ y c, f (Function.update y i c) = f y) (x : Fin n → ℝ) (bg : Fin m → Fin n → ℝ)
    (S : Finset (Fin n)) : coalitionValue f x bg (insert i S) = coalitionValue f x bg S := by
  simp only [coalitionValue, piecewise_insert, h]

/-- A feature that the model does not use gets exactly 0, from both ways and for any orders. -/
theorem shap_unused_feature {i : Fin n} {f : (Fin n → ℝ) → ℝ}
    (h : ∀ y c, f (Function.update y i c) = f y) (x : Fin n → ℝ) (bg : Fin m → Fin n → ℝ)
    (orders : List (List (Fin n))) :
    shapleyExact (coalitionValue f x bg) i = 0 ∧
      shapleySampled (coalitionValue f x bg) orders i = 0 := by
  have hV := coalitionValue_unused h x bg
  set V := coalitionValue f x bg
  refine ⟨shapleyExact_const V i 0 fun S _ => by rw [hV, sub_self], ?_⟩
  have h1 : ∀ (o : List (Fin n)) (S : Finset (Fin n)) (φ : Fin n → ℝ),
      (o.foldl (orderStep V) (S, V S, φ)).2.2 i = φ i := by
    intro o
    induction o with
    | nil => intro S φ; rfl
    | cons k o ih =>
      intro S φ
      rw [List.foldl_cons, orderStep, ih]
      by_cases hk : k = i
      · simp [hk, hV]
      · simp [Pi.single_eq_of_ne' hk]
  have h2 : ∀ φ : Fin n → ℝ, (orders.foldl (fun φ (o : List (Fin n)) =>
      (o.foldl (orderStep V) (∅, V ∅, φ)).2.2) φ) i = φ i := by
    induction orders with
    | nil => intro φ; rfl
    | cons o os ih => intro φ; rw [List.foldl_cons, ih, h1]
  simp [shapleySampled, h2]

/-- The share of a feature does not depend on its column: when `e` moves the columns of the
sample, of the background and of the model's input, feature `i` keeps its share in column `e i`. -/
theorem shap_place_does_not_matter (e : Perm (Fin n)) (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ)
    (bg : Fin m → Fin n → ℝ) (i : Fin n) :
    shapleyExact (coalitionValue (fun y => f (y ∘ e)) (x ∘ e.symm) fun r => bg r ∘ e.symm) (e i) =
      shapleyExact (coalitionValue f x bg) i := by
  have hV : ∀ S, coalitionValue (fun y => f (y ∘ e)) (x ∘ e.symm) (fun r => bg r ∘ e.symm)
      (S.map e.toEmbedding) = coalitionValue f x bg S := fun S => by
    simp only [coalitionValue]
    refine congrArg (· / (m : ℝ)) (sum_congr rfl fun r _ => congrArg f (funext fun j => ?_))
    simp [Finset.piecewise]
  rw [shapleyExact_eq_mean_orders, shapleyExact_eq_mean_orders]
  refine congrArg (· / _) (Fintype.sum_equiv (Equiv.mulRight e) _ _ fun σ => ?_)
  have hb : before σ (e i) = (before (Equiv.mulRight e σ) i).map e.toEmbedding := by
    ext j; simp [before, mem_map_equiv]
  rw [← hV, ← hV, map_insert, ← hb]
  rfl

/-- Two features that the model treats alike and that have equal values get equal shares. -/
theorem shap_equal_features {i j : Fin n} {f : (Fin n → ℝ) → ℝ} {x : Fin n → ℝ}
    {bg : Fin m → Fin n → ℝ} (hf : ∀ y, f (y ∘ swap i j) = f y) (hx : x i = x j)
    (hb : ∀ r, bg r i = bg r j) :
    shapleyExact (coalitionValue f x bg) i = shapleyExact (coalitionValue f x bg) j := by
  have hs : ∀ v : Fin n → ℝ, v i = v j → v ∘ swap i j = v := fun v hv => funext fun k => by
    rcases eq_or_ne k i with rfl | hi
    · simp [hv]
    rcases eq_or_ne k j with rfl | hj
    · simp [hv]
    simp [swap_apply_of_ne_of_ne hi hj]
  have h := shap_place_does_not_matter (swap i j) f x bg i
  simp only [hf, symm_swap, hs x hx, hs _ (hb _), swap_apply_left] at h
  exact h.symm

/-- A linear model: feature `i` gets its weight times its distance from the background mean. -/
theorem shap_linear (w : Fin n → ℝ) (b : ℝ) (x : Fin n → ℝ) (hm : 0 < m)
    (bg : Fin m → Fin n → ℝ) (i : Fin n) :
    shapleyExact (coalitionValue (fun y => b + ∑ j, w j * y j) x bg) i =
      w i * (x i - (∑ r, bg r i) / m) := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  refine shapleyExact_const _ i _ fun S hS => ?_
  have h : ∀ r, (b + ∑ j, w j * (insert i S).piecewise x (bg r) j) -
      (b + ∑ j, w j * S.piecewise x (bg r) j) = w i * (x i - bg r i) := fun r => by
    rw [add_sub_add_left_eq_sub, ← sum_sub_distrib, sum_eq_single i]
    · simp [hS, mul_sub]
    · intro j _ hj
      simp [Finset.piecewise, hj]
    · simp
  rw [coalitionValue, coalitionValue, ← sub_div, ← sum_sub_distrib, sum_congr rfl fun r _ => h r,
    ← mul_sum, sum_sub_distrib]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Before the repair, `aprender-core`: each feature alone, never a coalition, then stretched so
that the sum fits, unless the sum is too small. -/
noncomputable def oldShap (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) (bg : Fin m → Fin n → ℝ)
    (i : Fin n) : ℝ :=
  let c := fun j => (∑ r, (f (Function.update (bg r) j (x j)) - f (bg r))) / m
  if |∑ j, c j| > 1e-8 then c i * ((f x - expectedValue f bg) / ∑ j, c j) else c i

/-- Before the repair, `aprender-serve` (`kernel_shap`, `N` samples): the "random" coalition was
the even columns each time, and its plain mean prediction counted as its members' share. -/
noncomputable def oldKernel (N : ℕ) (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ)
    (bg : Fin m → Fin n → ℝ) (i : Fin n) : ℝ :=
  let S : Finset (Fin n) := {j | (j : ℕ) % 2 = 0}
  let w := fun k : ℕ => (n : ℝ) / (n.choose k * k * (n - k))
  if S.card = 0 ∨ S.card = n then 0
  else (if i ∈ S then N * (coalitionValue f x bg S * w S.card) else 0) / ∑ k ∈ Ico 1 n, w k

/-- Before the repair, `aprender-serve` (`tree_shap`, one tree): the prediction minus the
prediction with this one feature at its background mean. -/
noncomputable def oldTree (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) (bg : Fin m → Fin n → ℝ)
    (i : Fin n) : ℝ :=
  f x - f (Function.update x i ((∑ r, bg r i) / m))

/-- Two features treated alike and moving the prediction from 0 to 1 share it equally. -/
lemma shap_halves {f : (Fin 2 → ℝ) → ℝ} (hs : ∀ y, f (y ∘ swap 0 1) = f y)
    (h1 : f (fun _ => 1) = 1) (h0 : f (fun _ => 0) = 0) (i : Fin 2) :
    shapleyExact (coalitionValue f (fun _ => 1) fun (_ : Fin 1) _ => 0) i = 1 / 2 := by
  have ha := shap_adds_up one_pos f (fun _ => 1) fun (_ : Fin 1) _ => 0
  have he := shap_equal_features (i := 0) (j := 1) (f := f) (x := fun _ => 1)
    (bg := fun (_ : Fin 1) _ => 0) hs rfl fun _ => rfl
  rw [Fin.sum_univ_two, he, h1, expectedValue, Fin.sum_univ_one, h0, zero_div, sub_zero] at ha
  have h2 := (eq_div_iff (two_ne_zero (α := ℝ))).mpr ((mul_two _).trans ha)
  fin_cases i
  exacts [he.trans h2, h2]

/-- `x0 * x1` at `[1, 1]` against `[0, 0]`: the old rule gave `[0, 0]`, the repaired `[1/2, 1/2]`,
which adds up to the prediction 1 minus the base value 0. -/
theorem shap_product_old_and_new :
    let f : (Fin 2 → ℝ) → ℝ := fun y => y 0 * y 1
    let bg : Fin 1 → Fin 2 → ℝ := fun _ _ => 0
    (∀ i, oldShap f (fun _ => 1) bg i = 0) ∧
      ∀ i, shapleyExact (coalitionValue f (fun _ => 1) bg) i = 1 / 2 := by
  intro f bg
  exact ⟨fun i => by fin_cases i <;> simp [oldShap, f, bg],
    shap_halves (fun y => by simp [f, mul_comm]) (by simp [f]) (by simp [f])⟩

/-- `x0 + x1 * x2` at `[1, 1, 1]` against zeros: stretched to fit the sum 2, the old rule gave
`[2, 0, 0]`; the repaired one gives `[1, 1/2, 1/2]`. -/
theorem shap_stretched_old_and_new :
    let f : (Fin 3 → ℝ) → ℝ := fun y => y 0 + y 1 * y 2
    let bg : Fin 1 → Fin 3 → ℝ := fun _ _ => 0
    oldShap f (fun _ => 1) bg = ![2, 0, 0] ∧
      shapleyExact (coalitionValue f (fun _ => 1) bg) = ![1, 1 / 2, 1 / 2] := by
  intro f bg
  constructor
  · have hc : ∀ j, (∑ r, (f (Function.update (bg r) j 1) - f (bg r))) / ((1 : ℕ) : ℝ) =
        ![1, 0, 0] j := fun j => by fin_cases j <;> simp [f, bg]
    ext i
    simp only [oldShap, hc]
    fin_cases i <;> simp [f, bg, expectedValue, Fin.sum_univ_three]
    norm_num
  · have ha := shap_adds_up one_pos f (fun _ => 1) bg
    have he := shap_equal_features (i := 1) (j := 2) (f := f) (x := fun _ => 1) (bg := bg)
      (fun y => by simp [f, mul_comm, swap_apply_of_ne_of_ne]) rfl fun _ => rfl
    have h0 : shapleyExact (coalitionValue f (fun _ => 1) bg) 0 = 1 :=
      shapleyExact_const _ _ _ fun S hS => by
        simp [coalitionValue, f, bg, Finset.piecewise, hS]
    have hd : f (fun _ => 1) - expectedValue f bg = 2 := by
      simp only [f, bg, expectedValue, Fin.sum_univ_one]
      norm_num
    rw [Fin.sum_univ_three, he, h0, hd] at ha
    have h2 : shapleyExact (coalitionValue f (fun _ => 1) bg) 2 = 1 / 2 := by linarith
    ext i
    fin_cases i
    exacts [h0, he.trans h2, h2]

/-- The old kernel rule gave every odd column 0, whatever the model says. -/
theorem oldKernel_odd (N : ℕ) (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) (bg : Fin m → Fin n → ℝ)
    {i : Fin n} (h : (i : ℕ) % 2 = 1) : oldKernel N f x bg i = 0 := by
  simp [oldKernel, h]

/-- `x0 + 2 x1 + 3 x2` at `[1, 1, 1]` against zeros: the old kernel rule with `N` samples gave
`[2N, 0, 2N]` (`N = 100`: 200, 0, 200); the repaired one gives `[1, 2, 3]`. -/
theorem shap_linear_old_and_new (N : ℕ) :
    let f : (Fin 3 → ℝ) → ℝ := fun y => 0 + ∑ j, ![1, 2, 3] j * y j
    let bg : Fin 1 → Fin 3 → ℝ := fun _ _ => 0
    oldKernel N f (fun _ => 1) bg = ![2 * (N : ℝ), 0, 2 * N] ∧
      shapleyExact (coalitionValue f (fun _ => 1) bg) = ![1, 2, 3] := by
  intro f bg
  constructor
  · have hS : ({j | (j : ℕ) % 2 = 0} : Finset (Fin 3)) = {0, 2} := by decide
    have hc : #({0, 2} : Finset (Fin 3)) = 2 := by decide
    have hI : Ico 1 3 = {1, 2} := by decide
    ext i
    simp only [oldKernel, hS, hc, hI, coalitionValue, f, bg, Finset.piecewise,
      Fin.sum_univ_three]
    fin_cases i <;> simp [Nat.choose] <;> ring
  · ext i
    rw [shap_linear ![1, 2, 3] 0 (fun _ => 1) one_pos bg i]
    simp [bg]

/-- The tree `x0 AND x1` at `[1, 1]` against `[0, 0]`: the old tree rule, called exact, gave
`[1, 1]`, twice what there is to share; the repaired one gives `[1/2, 1/2]`. -/
theorem shap_and_tree_old_and_new :
    let f : (Fin 2 → ℝ) → ℝ := fun y => if y 0 ≤ 1 / 2 then 0 else if y 1 ≤ 1 / 2 then 0 else 1
    let bg : Fin 1 → Fin 2 → ℝ := fun _ _ => 0
    (∀ i, oldTree f (fun _ => 1) bg i = 1) ∧
      ∀ i, shapleyExact (coalitionValue f (fun _ => 1) bg) i = 1 / 2 := by
  intro f bg
  refine ⟨fun i => by fin_cases i <;> simp [oldTree, f, bg] <;> norm_num,
    shap_halves (fun y => ?_) (by norm_num [f]) (by simp [f])⟩
  simp only [f, Function.comp, swap_apply_left, swap_apply_right]
  split_ifs <;> rfl

/-- One drawn order splits an interaction by the place in the order: with sampling the shares of
two equal features agree on average (`shapleySampled_mean`), not for each draw. -/
theorem shap_one_order_splits_by_place :
    let bg : Fin 1 → Fin 2 → ℝ := fun _ _ => 0
    let V := coalitionValue (fun y => y 0 * y 1) (fun _ => 1) bg
    shapleySampled V [[0, 1]] 0 = 0 ∧ shapleySampled V [[0, 1]] 1 = 1 := by
  simp [shapleySampled, orderStep, coalitionValue, Finset.piecewise]

example : ∑ i, shapleySampled (coalitionValue (fun y : Fin 2 → ℝ => y 0 * y 1) (fun _ => 1)
    fun (_ : Fin 1) _ => 0) [[0, 1], [1, 0]] i = 1 := by
  rw [shap_sampled_adds_up one_pos _ _ _ _ (by simp) (by decide)]
  simp [expectedValue]

example (x : Fin 2 → ℝ) (bg : Fin 3 → Fin 2 → ℝ) :
    shapleyExact (coalitionValue (fun y => y 0 ^ 2) x bg) 1 = 0 :=
  (shap_unused_feature (fun y c => by simp) x bg []).1

end Shap

section Importance

/-- The mean loss after column `j` took its value for row `i` from row `σ i`. -/
noncomputable def shuffledLoss (loss : ℝ → ℝ → ℝ) (f : (Fin n → ℝ) → ℝ) (x : Fin m → Fin n → ℝ)
    (y : Fin m → ℝ) (j : Fin n) (σ : Fin m → Fin m) : ℝ :=
  (∑ i, loss (f (Function.update (x i) j (x (σ i) j))) (y i)) / m

/-- `baseline_score`. -/
noncomputable def baselineLoss (loss : ℝ → ℝ → ℝ) (f : (Fin n → ℝ) → ℝ) (x : Fin m → Fin n → ℝ)
    (y : Fin m → ℝ) : ℝ :=
  (∑ i, loss (f (x i)) (y i)) / m

/-- `PermutationImportance::compute`: the mean over the drawn shuffles `σs` (10 in the code) of the
loss after the shuffle, minus the loss before. -/
noncomputable def importance (loss : ℝ → ℝ → ℝ) (f : (Fin n → ℝ) → ℝ) (x : Fin m → Fin n → ℝ)
    (y : Fin m → ℝ) (j : Fin n) (σs : List (Perm (Fin m))) : ℝ :=
  (σs.map fun σ : Perm (Fin m) => shuffledLoss loss f x y j σ).sum / σs.length -
    baselineLoss loss f x y

/-- Before the repair: one shift, row `i` takes the value of row `(i + 1) % m`. -/
noncomputable def oldImportance (loss : ℝ → ℝ → ℝ) (f : (Fin n → ℝ) → ℝ) (x : Fin m → Fin n → ℝ)
    (y : Fin m → ℝ) (j : Fin n) : ℝ :=
  shuffledLoss loss f x y j (fun i => ⟨(i + 1) % m, Nat.mod_lt _ (i.pos)⟩) - baselineLoss loss f x y

/-- A feature that the model does not use has importance 0, whatever the shuffles are. -/
theorem importance_unused_feature {j : Fin n} {f : (Fin n → ℝ) → ℝ}
    (h : ∀ v c, f (Function.update v j c) = f v) (loss : ℝ → ℝ → ℝ) (x : Fin m → Fin n → ℝ)
    (y : Fin m → ℝ) {σs : List (Perm (Fin m))} (h0 : σs ≠ []) :
    importance loss f x y j σs = 0 := by
  have hl : (σs.length : ℝ) ≠ 0 := by exact_mod_cast (List.length_pos_iff.mpr h0).ne'
  simp [importance, shuffledLoss, baselineLoss, h, hl]

/-- The importance does not depend on the column: `e` moves the columns of the data and of the
model's input, the shuffles stay. The code draws new shuffles for each column, so there it holds for
the mean over the draws. -/
theorem importance_place_does_not_matter (e : Perm (Fin n)) (loss : ℝ → ℝ → ℝ) (f : (Fin n → ℝ) → ℝ)
    (x : Fin m → Fin n → ℝ) (y : Fin m → ℝ) (j : Fin n) (σs : List (Perm (Fin m))) :
    importance loss (fun v => f (v ∘ e)) (fun i => x i ∘ e.symm) y (e j) σs =
      importance loss f x y j σs := by
  have h : ∀ (v : Fin n → ℝ) c, Function.update (v ∘ e.symm) (e j) c ∘ e = Function.update v j c :=
    fun v c => funext fun k => by simp [Function.update_apply]
  have h0 : ∀ v : Fin n → ℝ, (v ∘ e.symm) ∘ e = v := fun v => funext fun k => by simp
  simp [importance, shuffledLoss, baselineLoss, h, h0]

/-- What the shuffles estimate: averaged over all ways to draw `k` shuffles, the importance is the
mean loss over all pairs of a row and a value of the column, minus the loss before. -/
theorem importance_mean (loss : ℝ → ℝ → ℝ) (f : (Fin n → ℝ) → ℝ) (x : Fin m → Fin n → ℝ)
    (y : Fin m → ℝ) (j : Fin n) {k : ℕ} (hk : 0 < k) (hm : 0 < m) :
    (∑ d : Fin k → Perm (Fin m), importance loss f x y j (List.ofFn d)) /
        Fintype.card (Fin k → Perm (Fin m)) =
      (∑ i, ∑ r, loss (f (Function.update (x i) j (x r j))) (y i)) / m ^ 2 -
        baselineLoss loss f x y := by
  have hc : (Fintype.card (Fin k → Perm (Fin m)) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hp : (Fintype.card (Perm (Fin m)) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have h1 : ∀ d : Fin k → Perm (Fin m), importance loss f x y j (List.ofFn d) =
      (∑ r, shuffledLoss loss f x y j (d r)) / k - baselineLoss loss f x y := fun d => by
    simp [importance, List.map_ofFn, List.sum_ofFn]
  have h2 : ∀ i, ∑ σ : Perm (Fin m), loss (f (Function.update (x i) j (x (σ i) j))) (y i) =
      Fintype.card (Perm (Fin m)) *
        (∑ r, loss (f (Function.update (x i) j (x r j))) (y i)) / m := fun i => by
    have := sum_perm_apply (fun r => loss (f (Function.update (x i) j (x r j))) (y i)) i
    rw [Fintype.card_fin] at this
    rw [← this, mul_div_cancel_left₀ _ hm']
  rw [sum_congr rfl fun d _ => h1 d, sum_sub_distrib, sub_div,
    mean_of_draws (fun σ : Perm (Fin m) => shuffledLoss loss f x y j σ) hk]
  simp only [shuffledLoss, sum_const, card_univ, nsmul_eq_mul, mul_div_cancel_left₀ _ hc]
  rw [← sum_div, sum_comm, sum_congr rfl fun i _ => h2 i, ← sum_div, ← mul_sum]
  field_simp

/-- Squared loss, a model that returns column `j`, targets equal to it: on average over the draws
the importance is twice the variance of the column. -/
theorem importance_mean_squared (x : Fin m → Fin n → ℝ) (j : Fin n) {k : ℕ} (hk : 0 < k)
    (hm : 0 < m) :
    (∑ d : Fin k → Perm (Fin m), importance (fun p t => (p - t) ^ 2) (fun v => v j) x
        (fun i => x i j) j (List.ofFn d)) / Fintype.card (Fin k → Perm (Fin m)) =
      2 * ((∑ i, x i j ^ 2) / m - ((∑ i, x i j) / m) ^ 2) := by
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have h : ∀ i r, (x r j - x i j) ^ 2 = x r j ^ 2 - 2 * x i j * x r j + x i j ^ 2 := by
    intros; ring
  rw [importance_mean _ _ _ _ _ hk hm]
  simp only [baselineLoss, Function.update_self, sub_self, h, sum_add_distrib, sum_sub_distrib,
    ← mul_sum, ← sum_mul, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  simp
  ring

/-- Sorted data `0, 1, …, m - 1`, predicted exactly: the old shift gave `m - 1`, the shuffles give
`(m² - 1) / 6` on average. For 100 rows: 99 instead of 1666.5. -/
theorem importance_sorted_old_and_new (hm : 0 < m) {k : ℕ} (hk : 0 < k) :
    let x : Fin m → Fin 1 → ℝ := fun i _ => (i : ℕ)
    let loss : ℝ → ℝ → ℝ := fun p t => (p - t) ^ 2
    oldImportance loss (fun v => v 0) x (fun i => (i : ℕ)) 0 = m - 1 ∧
      (∑ d : Fin k → Perm (Fin m), importance loss (fun v => v 0) x (fun i => (i : ℕ)) 0
        (List.ofFn d)) / Fintype.card (Fin k → Perm (Fin m)) = ((m : ℝ) ^ 2 - 1) / 6 := by
  intro x loss
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  constructor
  · obtain ⟨p, rfl⟩ : ∃ p, m = p + 1 := ⟨m - 1, by omega⟩
    have h : ∑ i : Fin (p + 1), ((((i : ℕ) + 1) % (p + 1) : ℕ) - ((i : ℕ) : ℝ)) ^ 2 =
        p * (p + 1) := by
      rw [Fin.sum_univ_eq_sum_range (fun i => (((i + 1) % (p + 1) : ℕ) - (i : ℝ)) ^ 2) (p + 1),
        sum_range_succ, sum_congr rfl fun i hi => by
          rw [Nat.mod_eq_of_lt (Nat.succ_lt_succ (mem_range.mp hi))]]
      simp
      ring
    simp only [oldImportance, shuffledLoss, baselineLoss, loss, x, Function.update_self, sub_self,
      h]
    field_simp
    simp
    ring
  · rw [importance_mean_squared x 0 hk hm]
    have h1 : ∑ i : Fin m, ((i : ℕ) : ℝ) = m * (m - 1) / 2 := by
      rw [Fin.sum_univ_eq_sum_range (fun i => (i : ℝ)) m]
      clear hm hm'
      induction m with
      | zero => simp
      | succ p ih => rw [sum_range_succ, ih]; push_cast; ring
    have h2 : ∑ i : Fin m, ((i : ℕ) : ℝ) ^ 2 = m * (m - 1) * (2 * m - 1) / 6 := by
      rw [Fin.sum_univ_eq_sum_range (fun i => (i : ℝ) ^ 2) m]
      clear hm hm' h1
      induction m with
      | zero => simp
      | succ p ih => rw [sum_range_succ, ih]; push_cast; ring
    rw [h1, h2]
    field_simp
    ring

example : importance (fun p t => (p - t) ^ 2) (fun v : Fin 2 → ℝ => v 0) ![![1, 5], ![2, 7]]
    ![1, 3] 1 [swap 0 1] = 0 :=
  importance_unused_feature (fun v c => by simp) _ _ _ (by simp)

/-- `ranking`: a stable sort, largest first, of the signed importance (`total_cmp`; no NaN). -/
def ranking {K : Type*} [LinearOrder K] (key : Fin n → K) : List (Fin n) :=
  (List.finRange n).mergeSort fun a b => decide (key b ≤ key a)

/-- The ranking holds every feature once and never puts a less important one first. -/
theorem ranking_sorted {K : Type*} [LinearOrder K] (imp : Fin n → K) :
    (ranking imp).Perm (List.finRange n) ∧
      (ranking imp).Pairwise fun a b => imp b ≤ imp a := by
  refine ⟨List.mergeSort_perm _ _, ?_⟩
  have h := List.pairwise_mergeSort (le := fun a b : Fin n => decide (imp b ≤ imp a))
    (fun a b c h1 h2 => by simp only [decide_eq_true_eq] at *; exact h2.trans h1)
    (fun a b => by simpa using le_total (imp b) (imp a)) (List.finRange n)
  exact h.imp fun h => by simpa using h

/-- With all importances different there is one such order, and `ranking` returns it. -/
theorem ranking_unique {K : Type*} [LinearOrder K] {imp : Fin n → K} (hi : Function.Injective imp)
    {l : List (Fin n)} (hp : l.Perm (List.finRange n)) (hl : l.Pairwise fun a b => imp b ≤ imp a) :
    ranking imp = l :=
  ((ranking_sorted imp).1.trans hp.symm).eq_of_pairwise
    (fun _ _ _ _ h1 h2 => hi (le_antisymm h2 h1)) (ranking_sorted imp).2 hl

/-- Importance `[-0.9, 0.5, 0]`: sorted by size without the sign, as before the repair, the feature
that makes the model worse came first; now it comes last. -/
theorem ranking_old_and_new :
    let imp : Fin 3 → ℚ := ![-9 / 10, 1 / 2, 0]
    ranking (fun i => |imp i|) = [0, 1, 2] ∧ ranking imp = [1, 2, 0] :=
  ⟨ranking_unique (by decide +kernel) (by decide) (by decide +kernel),
    ranking_unique (by decide +kernel) (by decide) (by decide +kernel)⟩

end Importance
end ProvableContracts.Explain
