import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic
import ProvableContracts.Theorems.Sigmoid.SigmoidBounded

/-! The repaired label tools of `aprender-core`, over exact real numbers: confident learning
(`weak_supervision.rs`; its thresholds are summed in `f64`) and `PlattScaling::fit`
(`calibration.rs`). `N` examples, `K` classes, `lab r` the given label of example `r`, `p r k` the
probability that the model gives it for class `k`. -/

namespace ProvableContracts.Explain
open Finset

variable {N K : ℕ}

section ConfidentLearning

/-! The numbers are exact: `F` is ℝ or ℚ (where the examples can be computed). -/
variable {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

/-- `class_thresholds`: `sums[label] += probs[label]`, divided by the count; no example with this
given label: no threshold. -/
def threshold (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (k : Fin K) : Option F :=
  if #{r | lab r = k} = 0 then none
  else some ((∑ r with lab r = k, p r k) / #{r | lab r = k})

/-- `confident_class`: one pass over the classes; a class that reaches its threshold replaces the
best one so far only if its probability is higher. -/
def confidentClass (q : Fin K → F) (th : Fin K → Option F) : Option (Fin K) :=
  (List.finRange K).foldl (fun best k =>
    if (∃ t ∈ th k, t ≤ q k) ∧ ∀ b ∈ best, q b < q k then some k else best) none

/-- The table before it is made into shares: `joint[label][k] += 1`. -/
def confidentCount (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (i k : Fin K) : ℕ :=
  #{r | lab r = i ∧ confidentClass (p r) (threshold lab p) = some k}

/-- `compute_confident_joint`: divided by the total, if that is not 0. -/
def confidentJoint (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (i k : Fin K) : F :=
  let total : F := ∑ i, ∑ k, (confidentCount lab p i k : F)
  if total > 0 then confidentCount lab p i k / total else confidentCount lab p i k

/-- `estimate_noise_matrix`: every column divided by its sum, or the unit column if that is 0. -/
def noiseMatrix (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (i k : Fin K) : F :=
  let col := ∑ i, confidentJoint lab p i k
  if col > 0 then confidentJoint lab p i k / col else if i = k then 1 else 0

omit [Field F] [IsStrictOrderedRing F] in
lemma confidentClass_foldl (q : Fin K → F) (th : Fin K → Option F) (l : List (Fin K))
    (best : Option (Fin K)) :
    let r := l.foldl (fun best k =>
      if (∃ t ∈ th k, t ≤ q k) ∧ ∀ b ∈ best, q b < q k then some k else best) best
    (r = none ↔ best = none ∧ ∀ k ∈ l, ¬∃ t ∈ th k, t ≤ q k) ∧
      ∀ k ∈ r, (k ∈ best ∨ k ∈ l ∧ ∃ t ∈ th k, t ≤ q k) ∧ (∀ b ∈ best, q b ≤ q k) ∧
        ∀ j ∈ l, (∃ t ∈ th j, t ≤ q j) → q j ≤ q k := by
  classical
  induction l generalizing best with
  | nil =>
    refine ⟨by simp, fun k hk => ⟨.inl hk, fun b hb => ?_, by simp⟩⟩
    have hk' : best = some k := hk
    simp [Option.some.inj (hb.symm.trans hk')]
  | cons c l ih =>
    simp only [List.foldl_cons]
    by_cases h : (∃ t ∈ th c, t ≤ q c) ∧ ∀ b ∈ best, q b < q c
    · rw [if_pos h]
      obtain ⟨i1, i2⟩ := ih (some c)
      refine ⟨iff_of_false (by rw [i1]; simp) fun hn => hn.2 c (by simp) h.1, fun k hk => ?_⟩
      obtain ⟨j1, j2, j3⟩ := i2 k hk
      have hc := j2 c rfl
      refine ⟨?_, fun b hb => (h.2 b hb).le.trans hc, fun j hj hr => ?_⟩
      · rcases j1 with j1 | ⟨j1, hr⟩
        · obtain rfl : c = k := Option.some.inj j1
          exact .inr ⟨by simp, h.1⟩
        · exact .inr ⟨by simp [j1], hr⟩
      · rcases List.mem_cons.mp hj with rfl | hj
        exacts [hc, j3 j hj hr]
    · rw [if_neg h]
      obtain ⟨i1, i2⟩ := ih best
      refine ⟨?_, fun k hk => ?_⟩
      · rw [i1]
        refine and_congr_right fun h0 => ?_
        have : ¬∃ t ∈ th c, t ≤ q c := fun hc => h ⟨hc, by simp [h0]⟩
        simp only [List.forall_mem_cons, this, not_false_eq_true, true_and]
      · obtain ⟨j1, j2, j3⟩ := i2 k hk
        refine ⟨j1.imp_right fun j => ⟨by simp [j.1], j.2⟩, j2, fun j hj hr => ?_⟩
        rcases List.mem_cons.mp hj with rfl | hj
        · obtain ⟨b, hb1, hb2⟩ : ∃ b ∈ best, ¬q b < q j := by
            by_contra hn
            push_neg at hn
            exact h ⟨hr, hn⟩
          exact (not_lt.mp hb2).trans (j2 b hb1)
        · exact j3 j hj hr

omit [Field F] [IsStrictOrderedRing F] in
/-- The chosen class reaches its threshold, and no class that reaches its own is likelier; no class
is chosen only if none reaches its threshold. -/
theorem confidentClass_spec (q : Fin K → F) (th : Fin K → Option F) :
    (confidentClass q th = none ↔ ∀ k, ¬∃ t ∈ th k, t ≤ q k) ∧
      ∀ k, confidentClass q th = some k →
        (∃ t ∈ th k, t ≤ q k) ∧ ∀ j, (∃ t ∈ th j, t ≤ q j) → q j ≤ q k := by
  obtain ⟨h1, h2⟩ := confidentClass_foldl q th (List.finRange K) none
  refine ⟨by rw [confidentClass, h1]; simp, fun k hk => ?_⟩
  obtain ⟨j1, -, j3⟩ := h2 k hk
  exact ⟨by simpa using j1, fun j hj => j3 j (List.mem_finRange j) hj⟩

omit [IsStrictOrderedRing F] in
/-- Every example is counted at most once, in the row of its given label: row `i` adds up to the
examples with given label `i` for which some class reaches its threshold. -/
theorem confidentCount_row (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (i : Fin K) :
    ∑ k, confidentCount lab p i k =
      #{r | lab r = i ∧ ∃ k, ∃ t ∈ threshold lab p k, t ≤ p r k} := by
  classical
  have h : ∀ r, (∃ k, ∃ t ∈ threshold lab p k, t ≤ p r k) ↔
      ∃ k, confidentClass (p r) (threshold lab p) = some k := fun r => by
    rw [← Option.ne_none_iff_exists', ne_eq, (confidentClass_spec _ _).1]
    push_neg
    rfl
  simp only [confidentCount, h]
  rw [← card_biUnion fun a _ b _ hab => disjoint_filter.mpr fun r _ h1 h2 =>
    hab (Option.some.inj (h1.2.symm.trans h2.2))]
  congr 1
  ext r
  simp

/-- With at least one example at least one is counted: among the examples with one given label, the
likeliest reaches their mean. -/
lemma confidentCount_pos (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (r₀ : Fin N) :
    0 < ∑ i, ∑ k, confidentCount lab p i k := by
  set S : Finset (Fin N) := {r | lab r = lab r₀} with hS
  have hr₀ : r₀ ∈ S := by simp [hS]
  have hc : (#S : F) ≠ 0 := by exact_mod_cast (card_pos.mpr ⟨r₀, hr₀⟩).ne'
  obtain ⟨r, hr, hle⟩ : ∃ r ∈ S, (∑ r ∈ S, p r (lab r₀)) / #S ≤ p r (lab r₀) :=
    exists_le_of_sum_le ⟨r₀, hr₀⟩ (by rw [sum_const, nsmul_eq_mul, mul_div_cancel₀ _ hc])
  refine sum_pos_iff.mpr ⟨lab r₀, mem_univ _, ?_⟩
  rw [confidentCount_row, card_pos]
  refine ⟨r, mem_filter.mpr ⟨mem_univ _, (mem_filter.mp hr).2, lab r₀, _, ?_, hle⟩⟩
  rw [threshold, if_neg (by exact_mod_cast hc)]
  rfl

/-- The shares of the confident joint add up to 1 as soon as there is one example. -/
theorem confidentJoint_adds_up (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (hN : 0 < N) :
    ∑ i, ∑ k, confidentJoint lab p i k = 1 := by
  have h : (0 : F) < ∑ i, ∑ k, (confidentCount lab p i k : F) := by
    exact_mod_cast confidentCount_pos lab p ⟨0, hN⟩
  simp only [confidentJoint, gt_iff_lt, h, if_true, ← sum_div]
  exact div_self h.ne'

omit [IsStrictOrderedRing F] in
/-- Every column of the noise matrix, `P(given = i | true = k)`, adds up to 1: for no data and for a
class that nobody has as well. -/
theorem noiseMatrix_column_adds_up (lab : Fin N → Fin K) (p : Fin N → Fin K → F) (k : Fin K) :
    ∑ i, noiseMatrix lab p i k = 1 := by
  simp only [noiseMatrix]
  split_ifs with h
  · rw [← sum_div, div_self h.ne']
  · simp

omit [IsStrictOrderedRing F] in
/-- A class that no example has as its given label is never the confident class. -/
theorem confidentCount_unseen_class (lab : Fin N → Fin K) (p : Fin N → Fin K → F) {k : Fin K}
    (h : ∀ r, lab r ≠ k) (i : Fin K) : confidentCount lab p i k = 0 := by
  refine card_eq_zero.mpr (filter_eq_empty_iff.mpr fun r _ hr => ?_)
  obtain ⟨t, ht, -⟩ := ((confidentClass_spec _ _).2 k hr.2).1
  simp [threshold, h] at ht

/-- Before the repair: the class with the highest probability (`max_by`: the last one of equals). -/
def oldPredicted (q : Fin (K + 1) → F) : Fin (K + 1) :=
  (List.finRange (K + 1)).foldl (fun b k => if q b ≤ q k then k else b) 0

/-- Before the repair: the mean over the examples PREDICTED as `k`, or 1/2. -/
def oldThreshold (p : Fin N → Fin (K + 1) → F) (k : Fin (K + 1)) : F :=
  if #{r | oldPredicted (p r) = k} = 0 then 1 / 2
  else (∑ r with oldPredicted (p r) = k, p r k) / #{r | oldPredicted (p r) = k}

/-- Before the repair: counted if the predicted class reaches that threshold. -/
def oldCount (lab : Fin N → Fin (K + 1)) (p : Fin N → Fin (K + 1) → F) (i k : Fin (K + 1)) : ℕ :=
  #{r | lab r = i ∧ oldPredicted (p r) = k ∧ oldThreshold p k ≤ p r k}

/-- Given labels `0, 0, 1, 1`; the model says 0, 1, 1, 0. The old rule found no label error, the
repaired one finds that half of the examples have a wrong label. -/
theorem confident_old_and_new :
    let lab : Fin 4 → Fin 2 := ![0, 0, 1, 1]
    let p : Fin 4 → Fin 2 → ℚ := ![![0.9, 0.1], ![0.3, 0.7], ![0.1, 0.9], ![0.6, 0.4]]
    oldCount lab p 0 1 + oldCount lab p 1 0 = 0 ∧
      confidentJoint lab p 0 1 + confidentJoint lab p 1 0 = 1 / 2 := by
  decide +kernel

/-- What is left: between equal probabilities the first class wins, not the given label. A model
that gives 1/2 to both classes says nothing, and yet half of the examples `0, 1` count as wrong. -/
theorem confident_tie_counts_as_error :
    let lab : Fin 2 → Fin 2 := ![0, 1]
    let p : Fin 2 → Fin 2 → ℚ := fun _ _ => 1 / 2
    confidentJoint lab p 0 1 = 0 ∧ confidentJoint lab p 1 0 = 1 / 2 := by
  decide +kernel

example : ∑ i, ∑ k, confidentJoint ![0, 1] (fun _ _ => (1 / 2 : ℝ)) i (k : Fin 2) = 1 :=
  confidentJoint_adds_up _ _ (by norm_num)

example (p : Fin 2 → Fin 3 → ℝ) (i : Fin 3) : confidentCount ![0, 1] p i 2 = 0 :=
  confidentCount_unseen_class _ p (by decide) i

end ConfidentLearning

section Platt
open Sigmoid

/-- One of the 1000 steps of `PlattScaling::fit`: `zs` pairs each logit with its label (1 or 0), `n`
is `logits.len()`. Division by 0 is `0.0 / 0.0` in the code, not a number: `none`. -/
noncomputable def plattStep (zs : List (ℝ × ℝ)) (n : ℕ) (s : ℝ × ℝ) : Option (ℝ × ℝ) :=
  let gradA := (zs.map fun z => (sigmoid (s.1 * z.1 + s.2) - z.2) * z.1).sum
  let gradB := (zs.map fun z => sigmoid (s.1 * z.1 + s.2) - z.2).sum
  if n = 0 then none else some (s.1 - 0.01 * gradA / n, s.2 - 0.01 * gradB / n)

/-- The loop of `fit`, from `a = 1`, `b = 0`; what is not a number stays so. -/
noncomputable def plattLoop (logits : List ℝ) (labels : List Bool) (steps : ℕ) : Option (ℝ × ℝ) :=
  (fun s => s.bind (plattStep (logits.zip (labels.map fun y => if y then 1 else 0))
    logits.length))^[steps] (some (1, 0))

/-- What a caller of `fit` can meet. -/
inductive PlattResult
  | refused
  | notANumber
  | params (a b : ℝ)

def asResult : Option (ℝ × ℝ) → PlattResult
  | none => .notANumber
  | some (a, b) => .params a b

/-- `PlattScaling::fit` before the repair. -/
noncomputable def oldPlattFit (logits : List ℝ) (labels : List Bool) : PlattResult :=
  asResult (plattLoop logits labels 1000)

/-- `PlattScaling::fit` after the repair: the two checks (`assert!`) stand before the loop. The
third one, all logits finite, is part of using real numbers here. -/
noncomputable def plattFit (logits : List ℝ) (labels : List Bool) : PlattResult :=
  if logits = [] ∨ logits.length ≠ labels.length then .refused else oldPlattFit logits labels

lemma abs_sum_map_le {α : Type*} (l : List α) (g : α → ℝ) {c : ℝ} (h : ∀ a ∈ l, |g a| ≤ c) :
    |(l.map g).sum| ≤ l.length * c := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_succ, add_mul, one_mul, add_comm]
    exact (abs_add_le _ _).trans
      (add_le_add (ih fun b hb => h b (List.mem_cons_of_mem _ hb)) (h a List.mem_cons_self))

lemma plattLoop_bounded {logits : List ℝ} {labels : List Bool} (h0 : logits ≠ []) {M : ℝ}
    (hM : ∀ z ∈ logits, |z| ≤ M) (k : ℕ) : ∃ a b, plattLoop logits labels k = some (a, b) ∧
      |a - 1| ≤ k * (0.01 * M) ∧ |b| ≤ k * 0.01 := by
  have hn : 0 < logits.length := List.length_pos_iff.mpr h0
  have hn' : (0 : ℝ) < logits.length := by exact_mod_cast hn
  obtain ⟨z₀, hz₀⟩ := List.exists_mem_of_ne_nil _ h0
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM z₀ hz₀)
  induction k with
  | zero => exact ⟨1, 0, rfl, by simp, by simp⟩
  | succ k ih =>
    obtain ⟨a, b, hs, ha, hb⟩ := ih
    set zs := logits.zip (labels.map fun y => if y then (1 : ℝ) else 0) with hzs
    have hl : (zs.length : ℝ) ≤ logits.length := by
      rw [hzs, List.length_zip]; exact_mod_cast min_le_left _ _
    have hd : ∀ z ∈ zs, |sigmoid (a * z.1 + b) - z.2| ≤ 1 := fun z hz => by
      have hy : z.2 = 1 ∨ z.2 = 0 := by
        obtain ⟨y, -, hy⟩ := List.mem_map.mp (List.of_mem_zip (hzs ▸ hz)).2
        rw [← hy]; cases y <;> simp
      have h1 := sigmoid_bounded (a * z.1 + b)
      rcases hy with hy | hy <;> rw [hy, abs_le] <;> constructor <;> linarith [h1.1, h1.2]
    have hgb := abs_sum_map_le zs (fun z => sigmoid (a * z.1 + b) - z.2) hd
    have hga := abs_sum_map_le zs (fun z => (sigmoid (a * z.1 + b) - z.2) * z.1) (c := M)
      fun z hz => by
        rw [abs_mul]
        exact (mul_le_mul (hd z hz) (hM _ (List.of_mem_zip (hzs ▸ hz)).1) (abs_nonneg _)
          zero_le_one).trans_eq (one_mul M)
    have step : ∀ g c : ℝ, 0 ≤ c → |g| ≤ zs.length * c → |0.01 * g / logits.length| ≤ 0.01 * c :=
      fun g c hc hg => by
        rw [abs_div, abs_mul, abs_of_pos hn', div_le_iff₀ hn', abs_of_nonneg (by norm_num)]
        have := hg.trans (mul_le_mul_of_nonneg_right hl hc)
        linarith
    have sa := step _ M hM0 hga
    have sb := step _ 1 zero_le_one hgb
    refine ⟨_, _, by
      rw [plattLoop, Function.iterate_succ_apply', ← plattLoop, hs, Option.bind_some, plattStep,
        if_neg hn.ne'], ?_, ?_⟩
    · rw [sub_right_comm]
      refine (abs_sub _ _).trans ?_
      push_cast
      linarith
    · refine (abs_sub _ _).trans ?_
      push_cast
      linarith

/-- The repaired `fit` refuses exactly when there is no data or the lengths differ; otherwise it
ends with two numbers, also if all labels are the same: `b` within 10 of 0 and `a` within `10 M`
of 1, where `M` bounds the size of the logits. -/
theorem platt_refuses_or_ends_with_numbers (logits : List ℝ) (labels : List Bool) :
    (plattFit logits labels = .refused ↔ logits = [] ∨ logits.length ≠ labels.length) ∧
      (logits ≠ [] → logits.length = labels.length → ∀ M, (∀ z ∈ logits, |z| ≤ M) →
        ∃ a b, plattFit logits labels = .params a b ∧ |a - 1| ≤ 10 * M ∧ |b| ≤ 10) := by
  by_cases h : logits = [] ∨ logits.length ≠ labels.length
  · exact ⟨iff_of_true (if_pos h) h, fun h0 hl => (h.elim h0 fun h1 => h1 hl).elim⟩
  · have h' := not_or.mp h
    have hb : ∀ M, (∀ z ∈ logits, |z| ≤ M) → ∃ a b, plattFit logits labels = .params a b ∧
        |a - 1| ≤ 10 * M ∧ |b| ≤ 10 := fun M hM => by
      obtain ⟨a, b, hs, ha, hb⟩ := plattLoop_bounded (labels := labels) h'.1 hM 1000
      refine ⟨a, b, by rw [plattFit, if_neg h, oldPlattFit, hs, asResult], ha.trans_eq ?_,
        hb.trans_eq ?_⟩
      · push_cast; ring
      · norm_num
    refine ⟨iff_of_false ?_ h, fun _ _ => hb⟩
    obtain ⟨a, b, hs, -⟩ := hb (logits.map abs).sum fun z hz =>
      List.single_le_sum (by simp) _ (List.mem_map_of_mem hz)
    rw [hs]
    exact PlattResult.noConfusion

/-- No data: the old `fit` ended with parameters that are not numbers and said nothing. -/
theorem platt_old_no_data (labels : List Bool) : oldPlattFit [] labels = .notANumber := by
  have : ∀ k, 0 < k → plattLoop [] labels k = none := fun k hk => by
    induction k, hk using Nat.le_induction with
    | base => simp [plattLoop, plattStep]
    | succ k _ ih => rw [plattLoop, Function.iterate_succ_apply', ← plattLoop, ih]; rfl
  rw [oldPlattFit, this 1000 (by norm_num), asResult]

example : ∃ a b, plattFit [2, -1] [true, true] = .params a b ∧ |a - 1| ≤ 10 * 2 ∧ |b| ≤ 10 :=
  (platt_refuses_or_ends_with_numbers _ _).2 (by simp) rfl 2 (by simp)

end Platt
end ProvableContracts.Explain
