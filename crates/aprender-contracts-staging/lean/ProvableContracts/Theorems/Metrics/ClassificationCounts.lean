import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Accuracy, precision, recall, F1 and the confusion matrix

Models `accuracy`, `precision`, `recall`, `f1_score` (`crates/aprender-core/src/metrics/classification.rs`)
and `compute_tp_fp_fn`, `present_classes`, `confusion_matrix` (`classification_include_01.rs`).

`n` samples have the label `y k` and the prediction `p k`, both below the number of classes `C`. The
counting loops of the code add 1 per sample, so a counter is the number of samples that reach it. The
three ways to average, the classes that `Macro` leaves out, and every early return of 0 are those of the
code.

The counts are exact, the fractions are real numbers. The rounding of `f32` is not covered.
-/

namespace ProvableContracts.Metrics.ClassificationCounts

open Finset

variable {n C : ℕ}

/-! ## The counters of `compute_tp_fp_fn` -/

/-- `support[c] += 1` for every sample of class `c` -/
def supportOf (y : Fin n → Fin C) (c : Fin C) : ℕ := #{k | y k = c}

def tpOf (y p : Fin n → Fin C) (c : Fin C) : ℕ := #{k | y k = p k ∧ y k = c}

def fpOf (y p : Fin n → Fin C) (c : Fin C) : ℕ := #{k | y k ≠ p k ∧ p k = c}

def fnOf (y p : Fin n → Fin C) (c : Fin C) : ℕ := #{k | y k ≠ p k ∧ y k = c}

/-- `present_classes`: a class that occurs as a label, or as a wrong prediction -/
def presentOf (y p : Fin n → Fin C) : Finset (Fin C) := {c | 0 < supportOf y c ∨ 0 < fpOf y p c}

/-- `confusion_matrix`: entry `(i, j)` counts the samples of class `i` predicted as `j` -/
def cmEntry (y p : Fin n → Fin C) (i j : Fin C) : ℕ := #{k | y k = i ∧ p k = j}

/-! ## The metrics -/

/-- `accuracy` -/
noncomputable def accuracyOf (y p : Fin n → Fin C) : ℝ := (#{k | p k = y k} : ℕ) / (n : ℝ)

/-- `class_precision` and `class_recall`: `tp / (tp + other)`, and 0 for an empty denominator -/
noncomputable def share (tp other : ℕ) : ℝ :=
  if tp + other = 0 then 0 else (tp : ℝ) / ((tp + other : ℕ) : ℝ)

/-- `f1_from_prec_rec` -/
noncomputable def f1Of (P R : ℝ) : ℝ := if P + R = 0 then 0 else 2 * P * R / (P + R)

/-- `Average` -/
inductive Avg
  | macroAvg
  | microAvg
  | weightedAvg

/-- The `match average` of the three functions: `f` is the metric of one class and `total` the one of
the summed counters. -/
noncomputable def averaged (y p : Fin n → Fin C) (total : ℝ) (f : Fin C → ℝ) : Avg → ℝ
  | .microAvg => total
  | .macroAvg => if presentOf y p = ∅ then 0 else (∑ c ∈ presentOf y p, f c) / (#(presentOf y p) : ℝ)
  | .weightedAvg =>
    if ∑ c, supportOf y c = 0 then 0
    else ∑ c, f c * (supportOf y c : ℝ) / ((∑ d, supportOf y d : ℕ) : ℝ)

/-- `precision` -/
noncomputable def precisionOf (y p : Fin n → Fin C) (a : Avg) : ℝ :=
  averaged y p (share (∑ c, tpOf y p c) (∑ c, fpOf y p c)) (fun c => share (tpOf y p c) (fpOf y p c)) a

/-- `recall` -/
noncomputable def recallOf (y p : Fin n → Fin C) (a : Avg) : ℝ :=
  averaged y p (share (∑ c, tpOf y p c) (∑ c, fnOf y p c)) (fun c => share (tpOf y p c) (fnOf y p c)) a

/-- `f1_score` -/
noncomputable def f1ScoreOf (y p : Fin n → Fin C) (a : Avg) : ℝ :=
  averaged y p
    (f1Of (share (∑ c, tpOf y p c) (∑ c, fpOf y p c)) (share (∑ c, tpOf y p c) (∑ c, fnOf y p c)))
    (fun c => f1Of (share (tpOf y p c) (fpOf y p c)) (share (tpOf y p c) (fnOf y p c))) a

/-! ## One fraction, one F1 -/

theorem share_mem (a b : ℕ) : 0 ≤ share a b ∧ share a b ≤ 1 := by
  unfold share
  split_ifs with h
  · simp
  · have h' : (0 : ℝ) < ((a + b : ℕ) : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero h
    refine ⟨by positivity, (div_le_one h').2 ?_⟩
    exact_mod_cast Nat.le_add_right a b

/-- The harmonic mean is at most the arithmetic mean. -/
theorem f1Of_le_mean {P R : ℝ} (hP : 0 ≤ P) (hR : 0 ≤ R) : f1Of P R ≤ (P + R) / 2 := by
  unfold f1Of
  split_ifs with h
  · linarith
  · have h' : 0 < P + R := lt_of_le_of_ne (by linarith) (Ne.symm h)
    rw [div_le_div_iff₀ h' two_pos]
    nlinarith [sq_nonneg (P - R)]

theorem f1Of_nonneg {P R : ℝ} (hP : 0 ≤ P) (hR : 0 ≤ R) : 0 ≤ f1Of P R := by
  unfold f1Of
  split_ifs <;> positivity

/-! ## The averages keep an order -/

theorem averaged_mono (y p : Fin n → Fin C) {s t : ℝ} {f g : Fin C → ℝ} (hst : s ≤ t)
    (hfg : ∀ c, f c ≤ g c) (a : Avg) : averaged y p s f a ≤ averaged y p t g a := by
  cases a with
  | microAvg => exact hst
  | macroAvg =>
    dsimp only [averaged]
    split_ifs
    · exact le_rfl
    · exact div_le_div_of_nonneg_right (sum_le_sum fun c _ => hfg c) (Nat.cast_nonneg _)
  | weightedAvg =>
    dsimp only [averaged]
    split_ifs
    · exact le_rfl
    · exact sum_le_sum fun c _ => div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_right (hfg c) (Nat.cast_nonneg _)) (Nat.cast_nonneg _)

theorem averaged_mean (y p : Fin n → Fin C) (s t : ℝ) (f g : Fin C → ℝ) (a : Avg) :
    averaged y p ((s + t) / 2) (fun c => (f c + g c) / 2) a
      = (averaged y p s f a + averaged y p t g a) / 2 := by
  cases a with
  | microAvg => rfl
  | macroAvg =>
    dsimp only [averaged]
    split_ifs
    · simp
    · rw [← sum_div, sum_add_distrib]; ring
  | weightedAvg =>
    dsimp only [averaged]
    split_ifs
    · simp
    · rw [← sum_add_distrib, sum_div]
      exact sum_congr rfl fun c _ => by ring

theorem averaged_zero (y p : Fin n → Fin C) (a : Avg) : averaged y p 0 (fun _ => 0) a = 0 := by
  cases a <;> simp [averaged]

/-- A constant is averaged to itself, once there is a sample. -/
theorem averaged_const (hn : 0 < n) (y p : Fin n → Fin C) {t : ℝ} {f : Fin C → ℝ} {v : ℝ} (ht : t = v)
    (hf : ∀ c, 0 < supportOf y c → f c = v) (hp : ∀ c ∈ presentOf y p, 0 < supportOf y c) (a : Avg) :
    averaged y p t f a = v := by
  have h0 : 0 < supportOf y (y ⟨0, hn⟩) := card_pos.2 ⟨⟨0, hn⟩, by simp⟩
  cases a with
  | microAvg => exact ht
  | macroAvg =>
    have hne : presentOf y p ≠ ∅ :=
      nonempty_iff_ne_empty.1 ⟨y ⟨0, hn⟩, mem_filter.2 ⟨mem_univ _, Or.inl h0⟩⟩
    have hc : (#(presentOf y p) : ℝ) ≠ 0 := by exact_mod_cast (card_pos.2 (nonempty_iff_ne_empty.2 hne)).ne'
    dsimp only [averaged]
    rw [if_neg hne, sum_congr rfl fun c h => hf c (hp c h), sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ hc]
  | weightedAvg =>
    have hs : ∑ c, supportOf y c ≠ 0 :=
      (lt_of_lt_of_le h0 (single_le_sum (f := supportOf y) (fun _ _ => Nat.zero_le _) (mem_univ _))).ne'
    have hc : ((∑ d, supportOf y d : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hs
    have : ∀ c, f c * (supportOf y c : ℝ) = v * (supportOf y c : ℝ) := by
      intro c
      rcases Nat.eq_zero_or_pos (supportOf y c) with h | h
      · simp [h]
      · rw [hf c h]
    dsimp only [averaged]
    rw [if_neg hs]
    simp only [this]
    rw [← sum_div, ← mul_sum, ← Nat.cast_sum, mul_div_assoc, div_self hc, mul_one]

theorem averaged_le_one (y p : Fin n → Fin C) (a : Avg) : averaged y p 1 (fun _ => 1) a ≤ 1 := by
  cases a with
  | microAvg => exact le_rfl
  | macroAvg =>
    dsimp only [averaged]
    split_ifs
    · exact zero_le_one
    · rw [sum_const, nsmul_eq_mul, mul_one]; exact div_self_le_one _
  | weightedAvg =>
    dsimp only [averaged]
    split_ifs
    · exact zero_le_one
    · simp only [one_mul]
      rw [← sum_div, ← Nat.cast_sum]; exact div_self_le_one _

theorem averaged_mem (y p : Fin n → Fin C) {t : ℝ} {f : Fin C → ℝ} (ht : 0 ≤ t ∧ t ≤ 1)
    (hf : ∀ c, 0 ≤ f c ∧ f c ≤ 1) (a : Avg) : 0 ≤ averaged y p t f a ∧ averaged y p t f a ≤ 1 :=
  ⟨(averaged_zero y p a).ge.trans (averaged_mono y p ht.1 (fun c => (hf c).1) a),
    (averaged_mono y p ht.2 (fun c => (hf c).2) a).trans (averaged_le_one y p a)⟩

/-! ## The promises -/

-- Status: proved
/-- **Accuracy lies in `[0, 1]`.** -/
theorem accuracy_in_unit (y p : Fin n → Fin C) : 0 ≤ accuracyOf y p ∧ accuracyOf y p ≤ 1 := by
  unfold accuracyOf
  refine ⟨by positivity, div_le_one_of_le₀ ?_ (Nat.cast_nonneg _)⟩
  exact_mod_cast (card_filter_le _ _).trans (by simp)

-- Status: proved
/-- **Precision lies in `[0, 1]`**, for each of the three averages. -/
theorem precision_in_unit (y p : Fin n → Fin C) (a : Avg) :
    0 ≤ precisionOf y p a ∧ precisionOf y p a ≤ 1 :=
  averaged_mem y p (share_mem _ _) (fun _ => share_mem _ _) a

-- Status: proved
/-- **Recall lies in `[0, 1]`**, for each of the three averages. -/
theorem recall_in_unit (y p : Fin n → Fin C) (a : Avg) : 0 ≤ recallOf y p a ∧ recallOf y p a ≤ 1 :=
  averaged_mem y p (share_mem _ _) (fun _ => share_mem _ _) a

theorem f1_le_mean (y p : Fin n → Fin C) (a : Avg) :
    f1ScoreOf y p a ≤ (precisionOf y p a + recallOf y p a) / 2 := by
  rw [precisionOf, recallOf, ← averaged_mean]
  exact averaged_mono y p (f1Of_le_mean (share_mem _ _).1 (share_mem _ _).1)
    (fun _ => f1Of_le_mean (share_mem _ _).1 (share_mem _ _).1) a

-- Status: proved
/-- **F1 is at most the larger of precision and recall**, for each of the three averages. -/
theorem f1_le_max_precision_recall (y p : Fin n → Fin C) (a : Avg) :
    f1ScoreOf y p a ≤ max (precisionOf y p a) (recallOf y p a) := by
  have := f1_le_mean y p a
  have := le_max_left (precisionOf y p a) (recallOf y p a)
  have := le_max_right (precisionOf y p a) (recallOf y p a)
  linarith

-- Status: proved
/-- **F1 lies in `[0, 1]`**, for each of the three averages. -/
theorem f1_in_unit (y p : Fin n → Fin C) (a : Avg) : 0 ≤ f1ScoreOf y p a ∧ f1ScoreOf y p a ≤ 1 :=
  ⟨(averaged_zero y p a).ge.trans (averaged_mono y p (f1Of_nonneg (share_mem _ _).1 (share_mem _ _).1)
      (fun _ => f1Of_nonneg (share_mem _ _).1 (share_mem _ _).1) a),
    (f1_le_max_precision_recall y p a).trans (max_le (precision_in_unit y p a).2 (recall_in_unit y p a).2)⟩

/-- Counting the samples of a set by the class `g` gives the size of the set. -/
theorem sum_card_class (s : Fin n → Prop) [DecidablePred s] (g : Fin n → Fin C) :
    ∑ c, #{k | s k ∧ g k = c} = #{k | s k} := by
  rw [card_eq_sum_card_fiberwise (f := g) (t := univ) (fun _ _ => mem_univ _)]
  exact sum_congr rfl fun c _ => by rw [filter_filter]

-- Status: proved
/-- **The confusion matrix loses no sample**: row `i` sums to the number of samples of class `i`, and all
entries to `n`. -/
theorem confusion_counts_every_sample (y p : Fin n → Fin C) :
    (∀ i, ∑ j, cmEntry y p i j = supportOf y i) ∧ ∑ i, ∑ j, cmEntry y p i j = n := by
  have h : ∀ i, ∑ j, cmEntry y p i j = supportOf y i := fun i => sum_card_class (fun k => y k = i) p
  refine ⟨h, ?_⟩
  simp only [h]
  have := sum_card_class (fun _ : Fin n => True) y
  simpa [supportOf] using this

theorem sum_tp (y p : Fin n → Fin C) : ∑ c, tpOf y p c = #{k | p k = y k} := by
  rw [show (∑ c, tpOf y p c) = _ from sum_card_class (fun k => y k = p k) y]
  exact congrArg card (filter_congr fun k _ => eq_comm)

theorem hits_add_misses (y p : Fin n → Fin C) : #{k | p k = y k} + #{k | y k ≠ p k} = n := by
  have h := card_filter_add_card_filter_not (s := (univ : Finset (Fin n))) (fun k => p k = y k)
  rw [card_univ, Fintype.card_fin] at h
  rwa [show (#{k | y k ≠ p k} : ℕ) = #{k | ¬p k = y k} from
    congrArg card (filter_congr fun k _ => ne_comm)]

-- Status: proved
/-- **Micro precision, micro recall and accuracy are one number.** Every wrong sample is one false
positive and one false negative, so both denominators are `n`. -/
theorem micro_precision_recall_accuracy (y p : Fin n → Fin C) :
    precisionOf y p .microAvg = accuracyOf y p ∧ recallOf y p .microAvg = accuracyOf y p := by
  have hfp : ∑ c, fpOf y p c = #{k | y k ≠ p k} := sum_card_class (fun k => y k ≠ p k) p
  have hfn : ∑ c, fnOf y p c = #{k | y k ≠ p k} := sum_card_class (fun k => y k ≠ p k) y
  have key : share #{k | p k = y k} #{k | y k ≠ p k} = accuracyOf y p := by
    unfold share accuracyOf
    rw [hits_add_misses]
    split_ifs with h
    · subst h; simp
    · rfl
  exact ⟨by simp only [precisionOf, averaged, sum_tp, hfp, key],
    by simp only [recallOf, averaged, sum_tp, hfn, key]⟩

-- Status: proved
/-- **Perfect predictions score 1**: accuracy, and precision, recall and F1 for each of the three
averages, are exactly 1 when every prediction is the label and there is a sample. -/
theorem perfect_predictions_score_one (hn : 0 < n) (y : Fin n → Fin C) (a : Avg) :
    accuracyOf y y = 1 ∧ precisionOf y y a = 1 ∧ recallOf y y a = 1 ∧ f1ScoreOf y y a = 1 := by
  have hfp : ∀ c, fpOf y y c = 0 := fun c => by simp [fpOf]
  have hfn : ∀ c, fnOf y y c = 0 := fun c => by simp [fnOf]
  have htp : ∀ c, tpOf y y c = supportOf y c := fun c => by simp [tpOf, supportOf]
  have hpr : ∀ c ∈ presentOf y y, 0 < supportOf y c := fun c h => by
    simpa [presentOf, hfp] using h
  have hall : ∑ c, supportOf y c = n := by
    simpa [supportOf] using sum_card_class (fun _ : Fin n => True) y
  have h1 : ∀ m : ℕ, 0 < m → share m 0 = 1 := fun m hm => by
    have : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    simp [share, hm.ne', this]
  have hf1 : f1Of 1 1 = 1 := by
    unfold f1Of
    rw [if_neg (by norm_num)]
    norm_num
  refine ⟨?_, ?_, ?_, ?_⟩
  · have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    simp only [accuracyOf, filter_true, card_univ, Fintype.card_fin]
    exact div_self this
  · refine averaged_const hn y y ?_ (fun c hc => ?_) hpr a
    · simp only [hfp, htp, hall, sum_const_zero, h1 n hn]
    · simp only [hfp, htp, h1 _ hc]
  · refine averaged_const hn y y ?_ (fun c hc => ?_) hpr a
    · simp only [hfn, htp, hall, sum_const_zero, h1 n hn]
    · simp only [hfn, htp, h1 _ hc]
  · refine averaged_const hn y y ?_ (fun c hc => ?_) hpr a
    · simp only [hfp, hfn, htp, hall, sum_const_zero, h1 n hn, hf1]
    · simp only [hfp, hfn, htp, h1 _ hc, hf1]

end ProvableContracts.Metrics.ClassificationCounts
