/-
  Classification Metrics (contracts/metrics-classification-v1.yaml)
  Models: crates/aprender-core/src/metrics/classification.rs
          (`accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix`,
           and `Average::{Micro, Macro, Weighted}`).
  Proves all 8 classification metric obligations (MC-BND-001..MC-INV-008).

  ## Not Proved
  - IEEE-754 `f32` rounding, NaN/Inf behavior, or empty-slice panic guards.
  - Rust `present_classes` deduplication loop and `Matrix` storage layout.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace ProvableContracts.Theorems.Metrics.Classification

open Finset

noncomputable section

/-- Number of samples where predicted label `yh i` equals true label `y i`. -/
def correctCount {n C : ℕ} (y yh : Fin n → Fin C) : ℕ :=
  (Finset.univ.filter (fun i => yh i = y i)).card

/-- Multi-class classification accuracy `|{i : yh i = y i}| / n` (0 when `n = 0`). -/
def accuracy {n C : ℕ} (y yh : Fin n → Fin C) : ℝ :=
  (correctCount y yh : ℝ) / (n : ℝ)

/-- Per-class true positives: `|{i : y i = c ∧ yh i = c}|`. -/
def tp {n C : ℕ} (y yh : Fin n → Fin C) (c : Fin C) : ℕ :=
  (Finset.univ.filter (fun i => y i = c ∧ yh i = c)).card

/-- Per-class false positives: `|{i : y i ≠ c ∧ yh i = c}|`. -/
def fp {n C : ℕ} (y yh : Fin n → Fin C) (c : Fin C) : ℕ :=
  (Finset.univ.filter (fun i => y i ≠ c ∧ yh i = c)).card

/-- Per-class false negatives: `|{i : y i = c ∧ yh i ≠ c}|`. -/
def fn {n C : ℕ} (y yh : Fin n → Fin C) (c : Fin C) : ℕ :=
  (Finset.univ.filter (fun i => y i = c ∧ yh i ≠ c)).card

/-- Per-class true support: `|{i : y i = c}|`. -/
def support {n C : ℕ} (y : Fin n → Fin C) (c : Fin C) : ℕ :=
  (Finset.univ.filter (fun i => y i = c)).card

/-- Per-class precision `TP_c / (TP_c + FP_c)` (0 when `TP_c + FP_c = 0`). -/
def precisionClass {n C : ℕ} (y yh : Fin n → Fin C) (c : Fin C) : ℝ :=
  (tp y yh c : ℝ) / ((tp y yh c + fp y yh c : ℕ) : ℝ)

/-- Per-class recall `TP_c / (TP_c + FN_c)` (0 when `TP_c + FN_c = 0`). -/
def recallClass {n C : ℕ} (y yh : Fin n → Fin C) (c : Fin C) : ℝ :=
  (tp y yh c : ℝ) / ((tp y yh c + fn y yh c : ℕ) : ℝ)

/-- Harmonic mean F1 score `2 * p * r / (p + r)` (0 when `p + r = 0`). -/
def f1Of (p r : ℝ) : ℝ :=
  2 * p * r / (p + r)

/-- Confusion matrix entry `CM[i, j] = |{k : y k = i ∧ yh k = j}|`. -/
def confusionMatrix {n C : ℕ} (y yh : Fin n → Fin C) (i j : Fin C) : ℕ :=
  (Finset.univ.filter (fun k => y k = i ∧ yh k = j)).card

/-- Micro-averaged precision `(∑ c, TP_c) / (∑ c, TP_c + ∑ c, FP_c)`. -/
def microPrecision {n C : ℕ} (y yh : Fin n → Fin C) : ℝ :=
  ((∑ c : Fin C, tp y yh c : ℕ) : ℝ) /
    (((∑ c : Fin C, tp y yh c) + (∑ c : Fin C, fp y yh c) : ℕ) : ℝ)

/-- Micro-averaged recall `(∑ c, TP_c) / (∑ c, TP_c + ∑ c, FN_c)`. -/
def microRecall {n C : ℕ} (y yh : Fin n → Fin C) : ℝ :=
  ((∑ c : Fin C, tp y yh c : ℕ) : ℝ) /
    (((∑ c : Fin C, tp y yh c) + (∑ c : Fin C, fn y yh c) : ℕ) : ℝ)

/-- Macro-averaged metric over a subset `present` of classes (0 when `present` is empty). -/
def macroAvg {C : ℕ} (present : Finset (Fin C)) (f : Fin C → ℝ) : ℝ :=
  (∑ c ∈ present, f c) / (present.card : ℝ)

/-- Support-weighted average over all classes (0 when total support is 0). -/
def weightedAvg {n C : ℕ} (y : Fin n → Fin C) (f : Fin C → ℝ) : ℝ :=
  (∑ c : Fin C, f c * (support y c : ℝ)) / ((∑ c : Fin C, support y c : ℕ) : ℝ)

/-! ## Elementary helper lemmas -/

private lemma nat_div_le_one {a b : ℕ} (h : a ≤ b) : (a : ℝ) / (b : ℝ) ≤ 1 := by
  by_cases hb : b = 0
  · simp [hb]
  · have hpos : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hb)
    rw [div_le_one hpos]
    exact_mod_cast h

private lemma sum_filter_eq_card {n C : ℕ} (f : Fin n → Fin C) (P : Fin n → Prop)
    [DecidablePred P] :
    (∑ c : Fin C, (Finset.univ.filter (fun i : Fin n => f i = c ∧ P i)).card) =
      (Finset.univ.filter P).card := by
  rw [← Finset.card_biUnion]
  · congr 1
    ext i
    simp only [Finset.mem_biUnion, Finset.mem_univ, true_and, Finset.mem_filter]
    exact ⟨fun ⟨_, _, hP⟩ => hP, fun hP => ⟨f i, rfl, hP⟩⟩
  · intro c₁ _ c₂ _ hne
    change Disjoint _ _
    rw [Finset.disjoint_left]
    intro i hi₁ hi₂
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi₁ hi₂
    exact hne (hi₁.1.symm.trans hi₂.1)

private lemma macroAvg_bounds {C : ℕ} (present : Finset (Fin C)) (f : Fin C → ℝ)
    (hf : ∀ c, 0 ≤ f c ∧ f c ≤ 1) :
    0 ≤ macroAvg present f ∧ macroAvg present f ≤ 1 := by
  refine ⟨div_nonneg (Finset.sum_nonneg fun c _ => (hf c).1) (Nat.cast_nonneg _), ?_⟩
  by_cases hc : present.card = 0
  · simp [macroAvg, hc]
  · have hpos : (0 : ℝ) < (present.card : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hc)
    rw [macroAvg, div_le_one hpos]
    calc
      ∑ c ∈ present, f c ≤ ∑ _c ∈ present, (1 : ℝ) :=
        Finset.sum_le_sum fun c _ => (hf c).2
      _ = (present.card : ℝ) := by simp

private lemma weightedAvg_bounds {n C : ℕ} (y : Fin n → Fin C) (f : Fin C → ℝ)
    (hf : ∀ c, 0 ≤ f c ∧ f c ≤ 1) :
    0 ≤ weightedAvg y f ∧ weightedAvg y f ≤ 1 := by
  refine ⟨div_nonneg (Finset.sum_nonneg fun c _ =>
      mul_nonneg (hf c).1 (Nat.cast_nonneg _)) (Nat.cast_nonneg _), ?_⟩
  by_cases hs : (∑ c : Fin C, support y c) = 0
  · simp [weightedAvg, hs]
  · have hpos : (0 : ℝ) < ((∑ c : Fin C, support y c : ℕ) : ℝ) :=
      Nat.cast_pos.mpr (Nat.pos_of_ne_zero hs)
    rw [weightedAvg, div_le_one hpos]
    calc
      ∑ c : Fin C, f c * (support y c : ℝ)
          ≤ ∑ c : Fin C, 1 * (support y c : ℝ) :=
        Finset.sum_le_sum fun c _ =>
          mul_le_mul_of_nonneg_right (hf c).2 (Nat.cast_nonneg _)
      _ = ((∑ c : Fin C, support y c : ℕ) : ℝ) := by
        simp only [one_mul]
        have hcast : ∀ s : Finset (Fin C), (∑ c ∈ s, (support y c : ℝ)) = ((∑ c ∈ s, support y c : ℕ) : ℝ) := by
          intro s
          induction s using Finset.induction_on with
          | empty => simp
          | insert a s ha ih => simp [Finset.sum_insert ha, ih]
        exact hcast Finset.univ

private lemma tp_add_fp_eq_pred {n C : ℕ} (y yh : Fin n → Fin C) (c : Fin C) :
    tp y yh c + fp y yh c = (Finset.univ.filter (fun i : Fin n => yh i = c)).card := by
  unfold tp fp
  rw [← Finset.card_union_of_disjoint]
  · congr 1
    ext i
    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
    tauto
  · rw [Finset.disjoint_left]
    intro i h₁ h₂
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at h₁ h₂
    exact h₂.1 h₁.1

private lemma tp_add_fn_eq_support {n C : ℕ} (y yh : Fin n → Fin C) (c : Fin C) :
    tp y yh c + fn y yh c = support y c := by
  unfold tp fn support
  rw [← Finset.card_union_of_disjoint]
  · congr 1
    ext i
    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
    tauto
  · rw [Finset.disjoint_left]
    intro i h₁ h₂
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at h₁ h₂
    exact h₂.2 h₁.2

private lemma sum_tp_eq_correctCount {n C : ℕ} (y yh : Fin n → Fin C) :
    (∑ c : Fin C, tp y yh c) = correctCount y yh := by
  unfold tp correctCount
  have hcongr : ∀ c : Fin C,
      (Finset.univ.filter (fun i : Fin n => y i = c ∧ yh i = c)) =
      (Finset.univ.filter (fun i : Fin n => y i = c ∧ yh i = y i)) := by
    intro c
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨h1, h2.trans h1.symm⟩
    · rintro ⟨h1, h2⟩; exact ⟨h1, h2.trans h1⟩
  simp_rw [hcongr]
  exact sum_filter_eq_card y (fun i => yh i = y i)

private lemma sum_pred_eq_n {n C : ℕ} (yh : Fin n → Fin C) :
    (∑ c : Fin C, (Finset.univ.filter (fun i : Fin n => yh i = c)).card) = n := by
  have h := sum_filter_eq_card yh (fun _ : Fin n => True)
  have hcongr : ∀ c : Fin C,
      (Finset.univ.filter (fun i : Fin n => yh i = c ∧ True)) =
      (Finset.univ.filter (fun i : Fin n => yh i = c)) := by
    intro c; ext i; simp
  simp_rw [hcongr] at h
  simpa using h

private lemma sum_support_eq_n {n C : ℕ} (y : Fin n → Fin C) :
    (∑ c : Fin C, support y c) = n := by
  unfold support
  exact sum_pred_eq_n y

/-! ## Contract-bound theorems (MC-BND-001 .. MC-INV-008) -/

/-- **MC-BND-001** (`equations.accuracy`): accuracy is in `[0, 1]`, equals `1` iff
    all predictions match (`n > 0`), and equals `0` iff no prediction matches (`n > 0`). -/
theorem mc_accuracy_bounded {n C : ℕ} (y yh : Fin n → Fin C) :
    (0 ≤ accuracy y yh ∧ accuracy y yh ≤ 1) ∧
    (0 < n → (accuracy y yh = 1 ↔ ∀ i : Fin n, yh i = y i)) ∧
    (0 < n → (accuracy y yh = 0 ↔ ∀ i : Fin n, yh i ≠ y i)) := by
  have hle : correctCount y yh ≤ n := by
    unfold correctCount
    calc
      (Finset.univ.filter (fun i : Fin n => yh i = y i)).card
          ≤ (Finset.univ : Finset (Fin n)).card := Finset.card_filter_le _ _
      _ = n := by simp
  refine ⟨⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _), nat_div_le_one hle⟩, ?_, ?_⟩
  · intro hn
    have hnpos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
    rw [accuracy, div_eq_one_iff_eq (ne_of_gt hnpos)]
    constructor
    · intro h
      have hcard : (Finset.univ.filter (fun i : Fin n => yh i = y i)).card =
          (Finset.univ : Finset (Fin n)).card := by
        simpa [correctCount] using (Nat.cast_injective (R := ℝ) h)
      have heq := Finset.eq_of_subset_of_card_le (Finset.filter_subset _ _) (le_of_eq hcard.symm)
      intro i
      have hi : i ∈ Finset.univ.filter (fun j : Fin n => yh j = y j) := by
        rw [heq]; exact Finset.mem_univ i
      exact (Finset.mem_filter.mp hi).2
    · intro hall
      have hfilt : Finset.univ.filter (fun i : Fin n => yh i = y i) = Finset.univ := by
        ext i; simp [hall i]
      simp [correctCount, hfilt]
  · intro hn
    have hnpos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
    rw [accuracy, div_eq_zero_iff]
    constructor
    · intro h
      rcases h with h0 | hn0
      · have hcard : (Finset.univ.filter (fun i : Fin n => yh i = y i)).card = 0 :=
          Nat.cast_eq_zero.mp h0
        have hempty := Finset.card_eq_zero.mp hcard
        intro i hi
        have : i ∈ (∅ : Finset (Fin n)) := by
          rw [← hempty]; exact Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩
        exact Finset.notMem_empty i this
      · exact absurd hn0 (ne_of_gt hnpos)
    · intro hnone
      left
      have hfilt : Finset.univ.filter (fun i : Fin n => yh i = y i) = ∅ := by
        ext i; simp [hnone i]
      simp [correctCount, hfilt]

/-- **MC-BND-002** (`equations.precision`): per-class, micro, macro, and weighted
    precision are in `[0, 1]`, and per-class precision equals `1` when `FP = 0, TP > 0`. -/
theorem mc_precision_bounded {n C : ℕ} (y yh : Fin n → Fin C) :
    (∀ c : Fin C, 0 ≤ precisionClass y yh c ∧ precisionClass y yh c ≤ 1) ∧
    (∀ c : Fin C, fp y yh c = 0 → 0 < tp y yh c → precisionClass y yh c = 1) ∧
    (0 ≤ microPrecision y yh ∧ microPrecision y yh ≤ 1) ∧
    (∀ present : Finset (Fin C),
      0 ≤ macroAvg present (precisionClass y yh) ∧ macroAvg present (precisionClass y yh) ≤ 1) ∧
    (0 ≤ weightedAvg y (precisionClass y yh) ∧ weightedAvg y (precisionClass y yh) ≤ 1) := by
  have hcls : ∀ c : Fin C, 0 ≤ precisionClass y yh c ∧ precisionClass y yh c ≤ 1 := fun c =>
    ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _), nat_div_le_one (Nat.le_add_right _ _)⟩
  refine ⟨hcls, ?_, ?_, fun p => macroAvg_bounds p _ hcls, weightedAvg_bounds y _ hcls⟩
  · intro c hfp htp
    have hpos : (0 : ℝ) < (tp y yh c : ℝ) := Nat.cast_pos.mpr htp
    simp [precisionClass, hfp, div_self (ne_of_gt hpos)]
  · exact ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _),
      nat_div_le_one (Nat.le_add_right _ _)⟩

/-- **MC-BND-003** (`equations.recall`): per-class, micro, macro, and weighted
    recall are in `[0, 1]`, and per-class recall equals `1` when `FN = 0, TP > 0`. -/
theorem mc_recall_bounded {n C : ℕ} (y yh : Fin n → Fin C) :
    (∀ c : Fin C, 0 ≤ recallClass y yh c ∧ recallClass y yh c ≤ 1) ∧
    (∀ c : Fin C, fn y yh c = 0 → 0 < tp y yh c → recallClass y yh c = 1) ∧
    (0 ≤ microRecall y yh ∧ microRecall y yh ≤ 1) ∧
    (∀ present : Finset (Fin C),
      0 ≤ macroAvg present (recallClass y yh) ∧ macroAvg present (recallClass y yh) ≤ 1) ∧
    (0 ≤ weightedAvg y (recallClass y yh) ∧ weightedAvg y (recallClass y yh) ≤ 1) := by
  have hcls : ∀ c : Fin C, 0 ≤ recallClass y yh c ∧ recallClass y yh c ≤ 1 := fun c =>
    ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _), nat_div_le_one (Nat.le_add_right _ _)⟩
  refine ⟨hcls, ?_, ?_, fun p => macroAvg_bounds p _ hcls, weightedAvg_bounds y _ hcls⟩
  · intro c hfn htp
    have hpos : (0 : ℝ) < (tp y yh c : ℝ) := Nat.cast_pos.mpr htp
    simp [recallClass, hfn, div_self (ne_of_gt hpos)]
  · exact ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _),
      nat_div_le_one (Nat.le_add_right _ _)⟩

/-- **MC-BND-004** (`equations.f1_score`): F1 is in `[0, 1]` for `p, r ∈ [0, 1]`,
    vanishes when `p = 0 ∨ r = 0`, and equals `p` when `p = r`. -/
theorem mc_f1_bounded (p r : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    (0 ≤ f1Of p r ∧ f1Of p r ≤ 1) ∧
    ((p = 0 ∨ r = 0) → f1Of p r = 0) ∧
    (p = r → f1Of p r = p) := by
  refine ⟨⟨by unfold f1Of; positivity, ?_⟩, ?_, ?_⟩
  · by_cases hsum : p + r = 0
    · simp [f1Of, hsum]
    · have hpos : 0 < p + r := lt_of_le_of_ne (by linarith) (Ne.symm hsum)
      rw [f1Of, div_le_one hpos]
      nlinarith
  · rintro (rfl | rfl) <;> simp [f1Of]
  · rintro rfl
    by_cases hp : p = 0
    · simp [f1Of, hp]
    · unfold f1Of
      field_simp
      ring

/-- **MC-INV-005**: harmonic mean F1 is bounded above by the arithmetic mean and
    `max p r`, and bounded below by `min p r` whenever `p + r > 0`. -/
theorem mc_f1_harmonic_le_max (p r : ℝ) (hp0 : 0 ≤ p) (hr0 : 0 ≤ r) :
    f1Of p r ≤ max p r ∧
    f1Of p r ≤ (p + r) / 2 ∧
    (0 < p + r → min p r ≤ f1Of p r) := by
  have ham : f1Of p r ≤ (p + r) / 2 := by
    by_cases hsum : p + r = 0
    · simp [f1Of, hsum]
    · have hpos : 0 < p + r := lt_of_le_of_ne (by linarith) (Ne.symm hsum)
      rw [f1Of, div_le_div_iff₀ hpos (by norm_num : (0 : ℝ) < 2)]
      nlinarith [sq_nonneg (p - r)]
  refine ⟨?_, ham, ?_⟩
  · have hmax : (p + r) / 2 ≤ max p r := by
      have h1 : p ≤ max p r := le_max_left p r
      have h2 : r ≤ max p r := le_max_right p r
      linarith
    exact le_trans ham hmax
  · intro hpos
    rw [f1Of, le_div_iff₀ hpos]
    rcases le_total p r with hpr | hrp
    · rw [min_eq_left hpr]; nlinarith
    · rw [min_eq_right hrp]; nlinarith

/-- **MC-INV-006** (`equations.confusion_matrix`): every confusion matrix entry is
    non-negative, row `i` sums to `support y i`, and the full matrix sums to `n`. -/
theorem mc_confusion_matrix_conservation {n C : ℕ} (y yh : Fin n → Fin C) :
    (∑ i : Fin C, ∑ j : Fin C, confusionMatrix y yh i j) = n ∧
    (∀ i : Fin C, (∑ j : Fin C, confusionMatrix y yh i j) = support y i) ∧
    (∀ i j : Fin C, 0 ≤ (confusionMatrix y yh i j : ℝ)) := by
  have hrow : ∀ i : Fin C, (∑ j : Fin C, confusionMatrix y yh i j) = support y i := by
    intro i
    unfold confusionMatrix support
    have hcongr : ∀ j : Fin C,
        (Finset.univ.filter (fun k : Fin n => y k = i ∧ yh k = j)) =
        (Finset.univ.filter (fun k : Fin n => yh k = j ∧ y k = i)) := by
      intro j; ext k; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; exact and_comm
    simp_rw [hcongr]
    exact sum_filter_eq_card yh (fun k => y k = i)
  refine ⟨?_, hrow, fun _ _ => Nat.cast_nonneg _⟩
  simp_rw [hrow]
  exact sum_support_eq_n y

/-- **MC-INV-008**: for multi-class single-label classification, total TP equals
    correct predictions, total `TP + FP = TP + FN = n`, and
    `microPrecision = microRecall = F1_micro = accuracy`. -/
theorem mc_micro_average_identity {n C : ℕ} (y yh : Fin n → Fin C) :
    (∑ c : Fin C, tp y yh c) = correctCount y yh ∧
    (∑ c : Fin C, tp y yh c) + (∑ c : Fin C, fp y yh c) = n ∧
    (∑ c : Fin C, tp y yh c) + (∑ c : Fin C, fn y yh c) = n ∧
    microPrecision y yh = accuracy y yh ∧
    microRecall y yh = accuracy y yh ∧
    f1Of (microPrecision y yh) (microRecall y yh) = accuracy y yh := by
  have htp : (∑ c : Fin C, tp y yh c) = correctCount y yh := sum_tp_eq_correctCount y yh
  have htpfp : (∑ c : Fin C, tp y yh c) + (∑ c : Fin C, fp y yh c) = n := by
    rw [← Finset.sum_add_distrib]
    simp_rw [tp_add_fp_eq_pred]
    exact sum_pred_eq_n yh
  have htpfn : (∑ c : Fin C, tp y yh c) + (∑ c : Fin C, fn y yh c) = n := by
    rw [← Finset.sum_add_distrib]
    simp_rw [tp_add_fn_eq_support]
    exact sum_support_eq_n y
  have hmp : microPrecision y yh = accuracy y yh := by
    unfold microPrecision accuracy
    rw [htpfp, htp]
  have hmr : microRecall y yh = accuracy y yh := by
    unfold microRecall accuracy
    rw [htpfn, htp]
  have hf1 : f1Of (microPrecision y yh) (microRecall y yh) = accuracy y yh := by
    rw [hmp, hmr]
    have hacc := (mc_accuracy_bounded y yh).1
    exact (mc_f1_bounded _ _ hacc.1 hacc.2 hacc.1 hacc.2).2.2 rfl
  exact ⟨htp, htpfp, htpfn, hmp, hmr, hf1⟩

/-- **MC-EQ-007**: when `yh = y` and `n > 0`, accuracy, micro-precision, micro-recall,
    micro-F1, and per-class precision/recall/F1 for every present class all equal `1`. -/
theorem mc_perfect_classification {n C : ℕ} (y : Fin n → Fin C) (hn : 0 < n) :
    accuracy y y = 1 ∧
    microPrecision y y = 1 ∧
    microRecall y y = 1 ∧
    f1Of (microPrecision y y) (microRecall y y) = 1 ∧
    (∀ c : Fin C, 0 < support y c →
      precisionClass y y c = 1 ∧
      recallClass y y c = 1 ∧
      f1Of (precisionClass y y c) (recallClass y y c) = 1) := by
  have hacc : accuracy y y = 1 := ((mc_accuracy_bounded y y).2.1 hn).mpr (fun _ => rfl)
  have hmicro := mc_micro_average_identity y y
  have hmp : microPrecision y y = 1 := by rw [hmicro.2.2.2.1, hacc]
  have hmr : microRecall y y = 1 := by rw [hmicro.2.2.2.2.1, hacc]
  have hmf1 : f1Of (microPrecision y y) (microRecall y y) = 1 := by
    rw [hmicro.2.2.2.2.2, hacc]
  refine ⟨hacc, hmp, hmr, hmf1, ?_⟩
  intro c hsup
  have htp_eq : tp y y c = support y c := by
    unfold tp support
    congr 1; ext i; simp
  have hfp0 : fp y y c = 0 := by
    unfold fp
    have hfilt : Finset.univ.filter (fun i : Fin n => y i ≠ c ∧ y i = c) = ∅ := by
      ext i; simp
    rw [hfilt]; rfl
  have hfn0 : fn y y c = 0 := by
    unfold fn
    have hfilt : Finset.univ.filter (fun i : Fin n => y i = c ∧ y i ≠ c) = ∅ := by
      ext i; simp
    rw [hfilt]; rfl
  have htp_pos : 0 < tp y y c := htp_eq ▸ hsup
  have hp1 : precisionClass y y c = 1 := (mc_precision_bounded y y).2.1 c hfp0 htp_pos
  have hr1 : recallClass y y c = 1 := (mc_recall_bounded y y).2.1 c hfn0 htp_pos
  have hf1 : f1Of (precisionClass y y c) (recallClass y y c) = 1 := by
    rw [hp1, hr1]
    unfold f1Of
    norm_num
  exact ⟨hp1, hr1, hf1⟩

end

end ProvableContracts.Theorems.Metrics.Classification
