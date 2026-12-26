import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# The loss functions of `aprender-core`

Models `MSELoss`, `L1Loss`, `SmoothL1Loss`, `BCEWithLogitsLoss` (`crates/aprender-core/src/nn/loss.rs`)
and `NLLLoss` (`nn/ucbd.rs`) after `log_softmax` (`nn/functional.rs`), and `mse_loss`, `mae_loss` and
`huber_loss` (`crates/aprender-core/src/loss/mod.rs`), all with the default mean reduction.

The contract writes BCE and NLL on probabilities; the code takes logits, and shifts them by their
maximum. `bceLogits_eq_bce` and `nllCode_eq_nll` show that both are the same number.

All over the reals: the rounding of `f32`, and its overflow, are not covered.
-/

namespace ProvableContracts.Training.LossFunctions

open Finset Real

variable {n C : ℕ}

/-! ## The losses -/

/-- `Tensor::mean` -/
noncomputable def mean (f : Fin n → ℝ) : ℝ := (∑ i, f i) / n

/-- `mse_loss` and `MSELoss` -/
noncomputable def meanMse (y p : Fin n → ℝ) : ℝ := mean fun i => (p i - y i) * (p i - y i)

/-- `mae_loss` and `L1Loss` -/
noncomputable def meanL1 (y p : Fin n → ℝ) : ℝ := mean fun i => |p i - y i|

/-- One element of `huber_loss`; the code takes the absolute value first. -/
noncomputable def huberElem (δ a : ℝ) : ℝ :=
  if |a| ≤ δ then 0.5 * |a| * |a| else δ * (|a| - 0.5 * δ)

/-- `huber_loss` -/
noncomputable def meanHuber (δ : ℝ) (y p : Fin n → ℝ) : ℝ := mean fun i => huberElem δ (p i - y i)

/-- One element of `SmoothL1Loss`. -/
noncomputable def smoothL1Elem (β a : ℝ) : ℝ :=
  if |a| < β then 0.5 * a * a / β else |a| - 0.5 * β

/-- `SmoothL1Loss` -/
noncomputable def meanSmoothL1 (β : ℝ) (y p : Fin n → ℝ) : ℝ :=
  mean fun i => smoothL1Elem β (p i - y i)

/-- The BCE of the contract, on probabilities. -/
noncomputable def meanBce (y q : Fin n → ℝ) : ℝ :=
  -(mean fun i => y i * log (q i) + (1 - y i) * log (1 - q i))

noncomputable def sigmoid (x : ℝ) : ℝ := 1 / (1 + exp (-x))

/-- The `log_term` of `BCEWithLogitsLoss`: `log(1 + exp(-|x|)) + max(-x, 0)`. -/
noncomputable def logTerm (x : ℝ) : ℝ := log (1 + exp (-|x|)) + max (-x) 0

/-- One element of `BCEWithLogitsLoss` with `pos_weight = w`. -/
noncomputable def bceLogitsElem (w x y : ℝ) : ℝ := (1 - y) * x + (1 + (w - 1) * y) * logTerm x

/-- `BCEWithLogitsLoss`; no `pos_weight` is `w = 1`. -/
noncomputable def meanBceLogits (w : ℝ) (y x : Fin n → ℝ) : ℝ := mean fun i => bceLogitsElem w (x i) (y i)

/-- The NLL of the contract, on the predicted probabilities of each row. -/
noncomputable def meanNll (y : Fin n → Fin C) (P : Fin n → Fin C → ℝ) : ℝ := -(mean fun i => log (P i (y i)))

noncomputable def softmaxRow (z : Fin C → ℝ) (c : Fin C) : ℝ := exp (z c) / ∑ j, exp (z j)

/-- One row of `log_softmax`. The code takes the largest logit as the shift `m`. -/
noncomputable def logSoftmaxRow (m : ℝ) (z : Fin C → ℝ) (c : Fin C) : ℝ :=
  z c - m - log (∑ j, exp (z j - m))

/-- `NLLLoss` after `log_softmax`, with shift `m i` in row `i`. -/
noncomputable def meanNllLogits (m : Fin n → ℝ) (y : Fin n → Fin C) (z : Fin n → Fin C → ℝ) : ℝ :=
  mean fun i => -logSoftmaxRow (m i) (z i) (y i)

/-! ## The code computes the losses of the contract -/

theorem one_sub_sigmoid (x : ℝ) : 1 - sigmoid x = 1 / (1 + exp x) := by
  have h := exp_pos x
  have h' : (1 + (exp x)⁻¹) ≠ 0 := by positivity
  unfold sigmoid
  rw [exp_neg]
  field_simp
  ring

theorem sigmoid_mem (x : ℝ) : 0 < sigmoid x ∧ sigmoid x < 1 := by
  have h : 0 < 1 - sigmoid x := by rw [one_sub_sigmoid]; positivity
  exact ⟨by unfold sigmoid; positivity, by linarith⟩

theorem logTerm_eq (x : ℝ) : logTerm x = log (1 + exp (-x)) := by
  unfold logTerm
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h, max_eq_right (by linarith), add_zero]
  · rw [abs_of_nonpos h, max_eq_left (by linarith), neg_neg]
    have : 1 + exp (-x) = (1 + exp x) * exp (-x) := by
      rw [add_mul, one_mul, ← exp_add]; simp [add_comm]
    rw [this, log_mul (by positivity) (by positivity), log_exp]

theorem neg_log_sigmoid (x : ℝ) : -log (sigmoid x) = logTerm x := by
  rw [logTerm_eq, sigmoid, one_div, log_inv, neg_neg]

theorem neg_log_one_sub_sigmoid (x : ℝ) : -log (1 - sigmoid x) = x + logTerm x := by
  have : 1 + exp x = exp x * (1 + exp (-x)) := by
    rw [mul_add, mul_one, ← exp_add]; simp [add_comm]
  rw [one_sub_sigmoid, one_div, log_inv, neg_neg, this, log_mul (by positivity) (by positivity),
    log_exp, logTerm_eq]

-- Status: proved
/-- **`pos_weight` multiplies the positive term and nothing else**, for soft targets too: the element
is `-(w * y * log σ(x) + (1 - y) * log (1 - σ(x)))`, which is how PyTorch defines it. Scaling the whole
loss by `y * (w - 1) + 1`, as the code did before, differs by `(w - 1) * y * (1 - y) * x`. -/
theorem pos_weight_on_positive_term (w x y : ℝ) :
    bceLogitsElem w x y = -(w * y * log (sigmoid x) + (1 - y) * log (1 - sigmoid x)) ∧
      bceLogitsElem 1 x y * (y * (w - 1) + 1) - bceLogitsElem w x y = (w - 1) * y * (1 - y) * x := by
  have h1 := neg_log_sigmoid x
  have h2 := neg_log_one_sub_sigmoid x
  constructor
  · rw [show log (sigmoid x) = -logTerm x by linarith,
      show log (1 - sigmoid x) = -(x + logTerm x) by linarith]
    unfold bceLogitsElem
    ring
  · unfold bceLogitsElem
    ring

/-- `BCEWithLogitsLoss` is the BCE of the contract at `σ(x)`. -/
theorem bceLogits_eq_bce (y x : Fin n → ℝ) : meanBceLogits 1 y x = meanBce y fun i => sigmoid (x i) := by
  unfold meanBceLogits meanBce mean
  rw [← neg_div, ← sum_neg_distrib]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  beta_reduce
  rw [(pos_weight_on_positive_term 1 (x i) (y i)).1]
  ring

/-- `log_softmax` is the logarithm of the softmaxRow, whatever the shift is. -/
theorem logSoftmax_eq (m : ℝ) (z : Fin C → ℝ) (c : Fin C) :
    logSoftmaxRow m z c = log (softmaxRow z c) := by
  have hZ : 0 < ∑ j, exp (z j) := sum_pos (fun j _ => exp_pos _) ⟨c, mem_univ c⟩
  have : ∑ j, exp (z j - m) = (∑ j, exp (z j)) * exp (-m) := by
    rw [sum_mul]
    exact sum_congr rfl fun j _ => by rw [sub_eq_add_neg, exp_add]
  rw [logSoftmaxRow, this, log_mul hZ.ne' (exp_pos _).ne', log_exp, softmaxRow,
    log_div (exp_pos _).ne' hZ.ne', log_exp]
  ring

/-- `NLLLoss` after `log_softmax` is the NLL of the contract at the softmaxRow. -/
theorem nllCode_eq_nll (m : Fin n → ℝ) (y : Fin n → Fin C) (z : Fin n → Fin C → ℝ) :
    meanNllLogits m y z = meanNll y fun i => softmaxRow (z i) := by
  unfold meanNllLogits meanNll mean
  rw [← neg_div, ← sum_neg_distrib]
  simp only [logSoftmax_eq]

/-! ## Obligations -/

theorem mean_nonneg {f : Fin n → ℝ} (h : ∀ i, 0 ≤ f i) : 0 ≤ mean f :=
  div_nonneg (sum_nonneg fun i _ => h i) (Nat.cast_nonneg n)

theorem logTerm_nonneg (x : ℝ) : 0 ≤ logTerm x := by
  rw [logTerm_eq]
  exact log_nonneg (by linarith [exp_pos (-x)])

theorem softmax_mem (z : Fin C → ℝ) (c : Fin C) : 0 < softmaxRow z c ∧ softmaxRow z c ≤ 1 := by
  have hZ : 0 < ∑ j, exp (z j) := sum_pos (fun j _ => exp_pos _) ⟨c, mem_univ c⟩
  exact ⟨div_pos (exp_pos _) hZ, (div_le_one hZ).mpr
    (single_le_sum (f := fun j => exp (z j)) (fun j _ => (exp_pos _).le) (mem_univ c))⟩

-- Status: proved
/-- **NLL is not negative**: of the code, and of the formula of the contract, which are equal, for
all logits, all classes and every shift. -/
theorem nll_nonneg (m : Fin n → ℝ) (y : Fin n → Fin C) (z : Fin n → Fin C → ℝ) :
    0 ≤ meanNllLogits m y z ∧ meanNllLogits m y z = meanNll y fun i => softmaxRow (z i) := by
  refine ⟨mean_nonneg fun i => ?_, nllCode_eq_nll m y z⟩
  rw [logSoftmax_eq]
  have h := softmax_mem (z i) (y i)
  linarith [log_nonpos h.1.le h.2]

theorem bce_nonneg {y q : Fin n → ℝ} (hy : ∀ i, 0 ≤ y i ∧ y i ≤ 1)
    (hq : ∀ i, 0 < q i ∧ q i < 1) : 0 ≤ meanBce y q := by
  unfold meanBce mean
  rw [← neg_div, ← sum_neg_distrib]
  refine mean_nonneg fun i => ?_
  have h1 := log_nonpos (hq i).1.le (hq i).2.le
  have h2 := log_nonpos (x := 1 - q i) (by linarith [(hq i).2]) (by linarith [(hq i).1])
  nlinarith [mul_nonneg (hy i).1 (neg_nonneg.mpr h1),
    mul_nonneg (sub_nonneg.mpr (hy i).2) (neg_nonneg.mpr h2)]

-- Status: proved
/-- **No loss is negative.** The six losses of the contract, each on its domain, and
`BCEWithLogitsLoss` for every logit and every `pos_weight ≥ 0`. Targets of the BCE may be soft. -/
theorem all_losses_nonneg :
    (∀ y q : Fin n → ℝ, (∀ i, 0 ≤ y i ∧ y i ≤ 1) → (∀ i, 0 < q i ∧ q i < 1) → 0 ≤ meanBce y q) ∧
      (∀ (w : ℝ) (y x : Fin n → ℝ), 0 ≤ w → (∀ i, 0 ≤ y i ∧ y i ≤ 1) → 0 ≤ meanBceLogits w y x) ∧
      (∀ (m : Fin n → ℝ) (y : Fin n → Fin C) (z : Fin n → Fin C → ℝ), 0 ≤ meanNllLogits m y z) ∧
      (∀ (δ : ℝ) (y p : Fin n → ℝ), 0 < δ → 0 ≤ meanHuber δ y p) ∧
      (∀ (β : ℝ) (y p : Fin n → ℝ), 0 < β → 0 ≤ meanSmoothL1 β y p) ∧
      (∀ y p : Fin n → ℝ, 0 ≤ meanL1 y p) ∧ (∀ y p : Fin n → ℝ, 0 ≤ meanMse y p) := by
  refine ⟨fun y q => bce_nonneg, fun w y x hw hy => mean_nonneg fun i => ?_,
    fun m y z => (nll_nonneg m y z).1, fun δ y p hδ => mean_nonneg fun i => ?_,
    fun β y p hβ => mean_nonneg fun i => ?_, fun y p => mean_nonneg fun i => abs_nonneg _,
    fun y p => mean_nonneg fun i => mul_self_nonneg _⟩
  · rw [(pos_weight_on_positive_term w (x i) (y i)).1]
    have h := sigmoid_mem (x i)
    have h1 := log_nonpos h.1.le h.2.le
    have h2 := log_nonpos (x := 1 - sigmoid (x i)) (by linarith) (by linarith)
    have h3 := mul_nonneg (mul_nonneg hw (hy i).1) (neg_nonneg.mpr h1)
    have h4 := mul_nonneg (sub_nonneg.mpr (hy i).2) (neg_nonneg.mpr h2)
    linarith
  · unfold huberElem
    split
    · positivity
    · rename_i h
      exact mul_nonneg hδ.le (by linarith [not_le.mp h])
  · unfold smoothL1Elem
    split
    · have := mul_self_nonneg (p i - y i)
      exact div_nonneg (by linarith) hβ.le
    · rename_i h
      linarith [not_lt.mp h]

-- Status: proved
/-- **The loss of a perfect prediction is zero.** For Huber, smooth L1, L1 and MSE this is `L(y, y)`
for all `y`. A perfect prediction for BCE is `ŷ = y` with labels 0 and 1, and for NLL it is
probability 1 for the class of each row and 0 for the others; `0 * log 0` counts as 0 there. Finite
logits do not reach these two, so `BCEWithLogitsLoss` only tends to zero, and the last part says so. -/
theorem zero_loss_at_perfect_prediction :
    (∀ y : Fin n → ℝ, (∀ i, y i = 0 ∨ y i = 1) → meanBce y y = 0) ∧
      (∀ y : Fin n → Fin C, meanNll y (fun i c => if c = y i then 1 else 0) = 0) ∧
      (∀ (δ : ℝ) (y : Fin n → ℝ), 0 < δ → meanHuber δ y y = 0) ∧
      (∀ (β : ℝ) (y : Fin n → ℝ), 0 < β → meanSmoothL1 β y y = 0) ∧
      (∀ y : Fin n → ℝ, meanL1 y y = 0) ∧ (∀ y : Fin n → ℝ, meanMse y y = 0) ∧
      Filter.Tendsto (fun x => bceLogitsElem 1 x 1) Filter.atTop (nhds 0) ∧
      Filter.Tendsto (fun x => bceLogitsElem 1 x 0) Filter.atBot (nhds 0) := by
  have key : Filter.Tendsto (fun x : ℝ => log (1 + exp (-x))) Filter.atTop (nhds 0) := by
    have h := (tendsto_exp_neg_atTop_nhds_zero.const_add 1).log (by norm_num)
    simpa using h
  refine ⟨fun y hy => ?_, fun y => by simp [meanNll, mean], fun δ y hδ => ?_, fun β y hβ => ?_,
    fun y => by simp [meanL1, mean], fun y => by simp [meanMse, mean], ?_, ?_⟩
  · unfold meanBce mean
    rw [sum_eq_zero fun i _ => ?_, zero_div, neg_zero]
    rcases hy i with h | h <;> simp [h]
  · simp [meanHuber, huberElem, mean, hδ.le]
  · simp [meanSmoothL1, smoothL1Elem, mean, hβ]
  · refine key.congr fun x => ?_
    simp [bceLogitsElem, logTerm_eq]
  · refine (key.comp Filter.tendsto_neg_atBot_atTop).congr fun x => ?_
    have h := neg_log_one_sub_sigmoid x
    rw [one_sub_sigmoid, one_div, log_inv, neg_neg] at h
    simp [bceLogitsElem, h]

-- Status: proved
/-- **BCE grows as predictions move away from the labels.** If no element of `q` is closer to its
label than that of `p` and one is farther, the loss is larger. The second part says it for the code:
a logit that moves away from the side of its label raises the loss. -/
theorem bce_grows_with_distance (y : Fin n → ℝ) (hy : ∀ i, y i = 0 ∨ y i = 1) :
    (∀ p q : Fin n → ℝ, (∀ i, 0 < p i ∧ p i < 1) → (∀ i, 0 < q i ∧ q i < 1) →
        (∀ i, |p i - y i| ≤ |q i - y i|) → (∃ i, |p i - y i| < |q i - y i|) → meanBce y p < meanBce y q) ∧
      ∀ x x' : Fin n → ℝ, (∀ i, (2 * y i - 1) * x' i ≤ (2 * y i - 1) * x i) →
        (∃ i, (2 * y i - 1) * x' i < (2 * y i - 1) * x i) → meanBceLogits 1 y x < meanBceLogits 1 y x' := by
  have main : ∀ p q : Fin n → ℝ, (∀ i, 0 < p i ∧ p i < 1) → (∀ i, 0 < q i ∧ q i < 1) →
      (∀ i, |p i - y i| ≤ |q i - y i|) → (∃ i, |p i - y i| < |q i - y i|) → meanBce y p < meanBce y q := by
    intro p q hp hq hle ⟨k, hk⟩
    have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos k)
    unfold meanBce mean
    refine neg_lt_neg ((div_lt_div_iff_of_pos_right hn).mpr
      (sum_lt_sum (fun i _ => ?_) ⟨k, mem_univ k, ?_⟩))
    · have hp := hp i
      have hq := hq i
      have h := hle i
      rcases hy i with h0 | h0 <;> rw [h0] at h ⊢
      · rw [sub_zero, sub_zero, abs_of_pos hp.1, abs_of_pos hq.1] at h
        simpa using log_le_log (by linarith : 0 < 1 - q i) (by linarith : 1 - q i ≤ 1 - p i)
      · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)] at h
        simpa using log_le_log hq.1 (by linarith : q i ≤ p i)
    · have hp := hp k
      have hq := hq k
      rcases hy k with h0 | h0 <;> rw [h0] at hk ⊢
      · rw [sub_zero, sub_zero, abs_of_pos hp.1, abs_of_pos hq.1] at hk
        simpa using log_lt_log (by linarith : 0 < 1 - q k) (by linarith : 1 - q k < 1 - p k)
      · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)] at hk
        simpa using log_lt_log hq.1 (by linarith : q k < p k)
  have smono : StrictMono sigmoid := fun a b hab => by
    unfold sigmoid
    exact one_div_lt_one_div_of_lt (by positivity) (by linarith [exp_lt_exp.mpr (neg_lt_neg hab)])
  refine ⟨main, fun x x' hle hlt => ?_⟩
  rw [bceLogits_eq_bce, bceLogits_eq_bce]
  refine main _ _ (fun i => sigmoid_mem _) (fun i => sigmoid_mem _) (fun i => ?_) ?_
  · have ha := sigmoid_mem (x i)
    have hb := sigmoid_mem (x' i)
    have h := hle i
    rcases hy i with h0 | h0 <;> rw [h0] at h ⊢
    · rw [sub_zero, sub_zero, abs_of_pos ha.1, abs_of_pos hb.1]
      exact smono.monotone (by linarith)
    · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]
      linarith [smono.monotone (by linarith : x' i ≤ x i)]
  · obtain ⟨k, h⟩ := hlt
    refine ⟨k, ?_⟩
    have ha := sigmoid_mem (x k)
    have hb := sigmoid_mem (x' k)
    rcases hy k with h0 | h0 <;> rw [h0] at h ⊢
    · rw [sub_zero, sub_zero, abs_of_pos ha.1, abs_of_pos hb.1]
      exact smono (by linarith)
    · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]
      linarith [smono (by linarith : x' k < x k)]

/-- The slope of the Huber loss: `a`, cut off at `-δ` and `δ`. -/
noncomputable def huberSlope (δ a : ℝ) : ℝ := max (-δ) (min a δ)

theorem huber_quadratic_bound {δ : ℝ} (hδ : 0 < δ) (a b : ℝ) :
    |huberElem δ b - huberElem δ a - (b - a) * huberSlope δ a| ≤ (b - a) ^ 2 := by
  have form : ∀ t, (t < -δ ∧ huberElem δ t = δ * (-t - 0.5 * δ) ∧ huberSlope δ t = -δ) ∨
      ((-δ ≤ t ∧ t ≤ δ) ∧ huberElem δ t = 0.5 * t * t ∧ huberSlope δ t = t) ∨
      (δ < t ∧ huberElem δ t = δ * (t - 0.5 * δ) ∧ huberSlope δ t = δ) := by
    intro t
    unfold huberElem huberSlope
    rcases lt_or_ge t (-δ) with h | h
    · refine Or.inl ⟨h, ?_, by rw [min_eq_left (by linarith), max_eq_left h.le]⟩
      rw [abs_of_neg (by linarith), if_neg (by linarith)]
    · rcases le_or_gt t δ with h' | h'
      · refine Or.inr (Or.inl ⟨⟨h, h'⟩, ?_, by rw [min_eq_left h', max_eq_right h]⟩)
        rw [if_pos (abs_le.mpr ⟨h, h'⟩), mul_assoc, abs_mul_abs_self, mul_assoc]
      · refine Or.inr (Or.inr ⟨h', ?_, by rw [min_eq_right h'.le, max_eq_right (by linarith)]⟩)
        rw [abs_of_pos (by linarith), if_neg (by linarith)]
  rw [abs_le]
  rcases form a with ⟨ha, ea, sa⟩ | ⟨ha, ea, sa⟩ | ⟨ha, ea, sa⟩ <;>
    rcases form b with ⟨hb, eb, _⟩ | ⟨hb, eb, _⟩ | ⟨hb, eb, _⟩ <;>
    rw [ea, eb, sa] <;> constructor <;>
    nlinarith [sq_nonneg (b - a), sq_nonneg (b - δ), sq_nonneg (b + δ), sq_nonneg (a - δ),
      sq_nonneg (a + δ)]

-- Status: proved
/-- **The Huber loss is C¹**, also where the two pieces meet. Everywhere it has the slope `a`, cut
off at `-δ` and `δ`; that slope is continuous and is `±δ` at `a = ±δ`. -/
theorem huber_is_C1 {δ : ℝ} (hδ : 0 < δ) :
    (∀ a, HasDerivAt (huberElem δ) (huberSlope δ a) a) ∧ ContDiff ℝ 1 (huberElem δ) ∧
      HasDerivAt (huberElem δ) δ δ ∧ HasDerivAt (huberElem δ) (-δ) (-δ) := by
  have hd : ∀ a, HasDerivAt (huberElem δ) (huberSlope δ a) a := by
    intro a
    rw [hasDerivAt_iff_isLittleO]
    refine Asymptotics.IsBigO.trans_isLittleO (g := fun b => (b - a) ^ 2) ?_ ?_
    · refine Asymptotics.IsBigO.of_bound 1 (Filter.Eventually.of_forall fun b => ?_)
      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (b - a)), one_mul, smul_eq_mul]
      exact huber_quadratic_bound hδ a b
    · simpa only [Real.norm_eq_abs, sq_abs] using Asymptotics.isLittleO_pow_sub_sub a one_lt_two
  have hc : Continuous (huberSlope δ) := by unfold huberSlope; fun_prop
  refine ⟨hd, ?_, ?_, ?_⟩
  · rw [contDiff_one_iff_deriv]
    exact ⟨fun a => (hd a).differentiableAt, by rwa [funext fun a => (hd a).deriv]⟩
  · simpa [huberSlope, hδ.le] using hd δ
  · have h := hd (-δ)
    rwa [huberSlope, min_eq_left (by linarith), max_self] at h

-- Status: proved
/-- **L1 does not depend on the order of its arguments.** -/
theorem l1_symmetric (y p : Fin n → ℝ) : meanL1 y p = meanL1 p y := by
  simp only [meanL1, abs_sub_comm]

-- Status: proved
/-- Where a prediction differs from its target, the slope of the mean L1 loss in that prediction is
`sign(p i - y i) / n`: what `AbsBackward` followed by the mean writes. At equality L1 has no slope,
and the code writes 0. -/
theorem l1_slope (y p : Fin n → ℝ) (i : Fin n) (h : p i ≠ y i) :
    HasDerivAt (fun t => meanL1 y (Function.update p i t)) (SignType.sign (p i - y i) / n) (p i) := by
  have hs : ∀ t, meanL1 y (Function.update p i t) =
      (|t - y i| + ∑ j ∈ univ.erase i, |p j - y j|) / n := by
    intro t
    unfold meanL1 mean
    rw [← add_sum_erase _ _ (mem_univ i), Function.update_self]
    congr 2
    exact sum_congr rfl fun j hj => by rw [Function.update_of_ne (ne_of_mem_erase hj)]
  simp only [hs]
  have ha := (hasDerivAt_abs (sub_ne_zero.mpr h)).comp (p i) ((hasDerivAt_id (p i)).sub_const (y i))
  simpa using (ha.add_const _).div_const (n : ℝ)

end ProvableContracts.Training.LossFunctions
