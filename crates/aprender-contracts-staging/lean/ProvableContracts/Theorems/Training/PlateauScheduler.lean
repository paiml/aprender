import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# The plateau scheduler

Models `aprender::nn::ReduceLROnPlateau` (`crates/aprender-core/src/nn/scheduler/improvement.rs`):
`new` and `step_with_metric`, for both modes, with the optimizer whose learning rate it sets.

One step reads the rate of the optimizer on the first call, compares the metric with the best one,
sets the counter of bad epochs to `0` or adds one, and, if the counter is above `patience`, takes
`max (current * factor) min_lr` as the new rate. If that is not below the current rate, nothing
changes and the counter keeps its value.

`best_metric` starts at `+∞` for `Min` and at `-∞` for `Max`, so the first (finite) metric always
counts as better. Here that start value is `none`.

The model works for any number type with any operations. Only the size of a reduced rate needs the
rules of the reals.
-/

namespace ProvableContracts.Training.PlateauScheduler

/-- `PlateauMode` -/
inductive Mode
  | min
  | max

/-- The settings of `ReduceLROnPlateau`. -/
structure Config (α : Type*) where
  mode : Mode
  factor : α
  patience : ℕ
  minLr : α
  threshold : α

/-- The changing fields of `ReduceLROnPlateau`, and `optimizer.lr()`. -/
structure State (α : Type*) where
  currentLr : α
  best : Option α
  bad : ℕ
  lastEpoch : ℕ
  optLr : α

section Code

variable {α : Type*} [Zero α] [Add α] [Sub α] [Mul α] [Max α] [LT α] [DecidableLT α]
  [DecidableEq α]

/-- `ReduceLROnPlateau::new`, next to an optimizer with rate `lr`. -/
def fresh (lr : α) : State α :=
  { currentLr := 0, best := none, bad := 0, lastEpoch := 0, optLr := lr }

/-- `is_better`: the metric beats the best one by more than the threshold. -/
def better (c : Config α) : Option α → α → Bool
  | none, _ => true
  | some b, m =>
    match c.mode with
    | .min => decide (m < b - c.threshold)
    | .max => decide (b + c.threshold < m)

/-- The first `if` of `step_with_metric`: take the rate of the optimizer on the first call. -/
def adopt (s : State α) : State α :=
  if s.lastEpoch = 0 ∧ s.currentLr = 0 then { s with currentLr := s.optLr } else s

/-- The middle of `step_with_metric`: the best metric and the counter of bad epochs. -/
def count (c : Config α) (s : State α) (m : α) : State α :=
  if better c s.best m then
    { s with best := some m, bad := 0, lastEpoch := s.lastEpoch + 1 }
  else { s with bad := s.bad + 1, lastEpoch := s.lastEpoch + 1 }

/-- The end of `step_with_metric`: the reduction. -/
def reduce (c : Config α) (s : State α) : State α :=
  if c.patience < s.bad then
    if max (s.currentLr * c.factor) c.minLr < s.currentLr then
      { s with
        currentLr := max (s.currentLr * c.factor) c.minLr
        optLr := max (s.currentLr * c.factor) c.minLr
        bad := 0 }
    else s
  else s

/-- `ReduceLROnPlateau::step_with_metric` -/
def stepWithMetric (c : Config α) (s : State α) (m : α) : State α :=
  reduce c (count c (adopt s) m)

/-- One call of `step_with_metric` per metric. -/
def run (c : Config α) (s : State α) (ms : List α) : State α :=
  ms.foldl (stepWithMetric c) s

/-- Every metric is better than the best one at its time, which is the metric before it. -/
def Improving (c : Config α) : Option α → List α → Prop
  | _, [] => True
  | best, m :: ms => better c best m = true ∧ Improving c (some m) ms

/-- An improving epoch sets the counter to zero and changes no rate. -/
theorem improving_step (c : Config α) (s : State α) (m : α) (h : better c s.best m = true) :
    stepWithMetric c s m =
      { currentLr := (adopt s).currentLr, best := some m, bad := 0,
        lastEpoch := s.lastEpoch + 1, optLr := s.optLr } := by
  have hb : (adopt s).best = s.best := by unfold adopt; split <;> rfl
  have he : (adopt s).lastEpoch = s.lastEpoch := by unfold adopt; split <;> rfl
  have ho : (adopt s).optLr = s.optLr := by unfold adopt; split <;> rfl
  simp [stepWithMetric, count, hb, h, reduce, he, ho]

/-- Bad epochs up to the patience only count. -/
theorem tolerated_run (c : Config α) (ms : List α) (s : State α) (hs : s.lastEpoch ≠ 0)
    (hlen : s.bad + ms.length ≤ c.patience) (hbad : ∀ m ∈ ms, better c s.best m = false) :
    run c s ms =
      { s with bad := s.bad + ms.length, lastEpoch := s.lastEpoch + ms.length } := by
  induction ms generalizing s with
  | nil => rfl
  | cons m ms ih =>
    simp only [List.length_cons] at hlen
    have hm := hbad m List.mem_cons_self
    have h1 : stepWithMetric c s m =
        { s with bad := s.bad + 1, lastEpoch := s.lastEpoch + 1 } := by
      have : ¬ c.patience < s.bad + 1 := by omega
      simp [stepWithMetric, adopt, hs, count, hm, reduce, this]
    have := ih { s with bad := s.bad + 1, lastEpoch := s.lastEpoch + 1 } (by simp)
      (by simp only; omega) (fun x hx => hbad x (List.mem_cons_of_mem _ hx))
    simp only [run, List.foldl_cons, h1] at this ⊢
    rw [this]
    simp only [List.length_cons, State.mk.injEq, true_and, and_true]
    omega

/-- The state after the first metric. -/
theorem baseline_step (c : Config α) (lr m₀ : α) :
    stepWithMetric c (fresh lr) m₀ =
      { currentLr := lr, best := some m₀, bad := 0, lastEpoch := 1, optLr := lr } := by
  rw [improving_step c _ _ rfl]
  simp [fresh, adopt]

theorem fresh_run (c : Config α) (lr m₀ : α) (ms : List α) :
    run c (fresh lr) (m₀ :: ms) =
      run c { currentLr := lr, best := some m₀, bad := 0, lastEpoch := 1, optLr := lr } ms := by
  simp only [run, List.foldl_cons, baseline_step]

/-- The bad epoch after `patience` bad ones: the counter passes the patience. -/
theorem exceeding_run (c : Config α) (s : State α) (ms : List α) (m : α)
    (hs : s.lastEpoch ≠ 0) (h0 : s.bad = 0) (hlen : ms.length = c.patience)
    (hbad : ∀ x ∈ ms ++ [m], better c s.best x = false) :
    run c s (ms ++ [m]) =
      if max (s.currentLr * c.factor) c.minLr < s.currentLr then
        { currentLr := max (s.currentLr * c.factor) c.minLr, best := s.best, bad := 0,
          lastEpoch := s.lastEpoch + c.patience + 1,
          optLr := max (s.currentLr * c.factor) c.minLr }
      else
        { s with bad := c.patience + 1, lastEpoch := s.lastEpoch + c.patience + 1 } := by
  have hrun := tolerated_run c ms s hs (by omega)
    (fun x hx => hbad x (List.mem_append_left _ hx))
  have hm := hbad m (by simp)
  simp only [run] at hrun ⊢
  rw [List.foldl_append, hrun]
  simp [stepWithMetric, adopt, hs, count, hm, reduce, h0, hlen]

end Code

/-- The example of the contract: `Min`, factor 0.5, patience 1, and the limits that `new` sets. -/
noncomputable def example850 : Config ℝ :=
  { mode := .min, factor := 0.5, patience := 1, minLr := 1e-8, threshold := 1e-4 }

-- Status: proved
/-- **`patience` bad epochs are tolerated.** Take any state with a counter of zero after at least one
epoch, so after a first metric, an improvement or a reduction. Up to `patience` metrics that are
not better leave the rate of the scheduler and that of the optimizer as they are, for any number
type. The second part says the same for a new scheduler and its first metric. The third is the
example with rate 0.1, patience 1 and one bad epoch. -/
theorem patience_bad_epochs_keep_lr {α : Type*} [Zero α] [Add α] [Sub α] [Mul α] [Max α] [LT α]
    [DecidableLT α] [DecidableEq α] :
    (∀ (c : Config α) (s : State α) (ms : List α), s.lastEpoch ≠ 0 → s.bad = 0 →
      ms.length ≤ c.patience → (∀ m ∈ ms, better c s.best m = false) →
      (run c s ms).optLr = s.optLr ∧ (run c s ms).currentLr = s.currentLr ∧
        (run c s ms).bad = ms.length) ∧
    (∀ (c : Config α) (lr m₀ : α) (ms : List α), ms.length ≤ c.patience →
      (∀ m ∈ ms, better c (some m₀) m = false) →
      (run c (fresh lr) (m₀ :: ms)).optLr = lr ∧
        (run c (fresh lr) (m₀ :: ms)).currentLr = lr ∧
        (run c (fresh lr) (m₀ :: ms)).bad = ms.length) ∧
    ((run example850 (fresh 0.1) [1, 1]).optLr = 0.1 ∧
      (run example850 (fresh 0.1) [1, 1]).bad = 1) := by
  refine ⟨fun c s ms hs h0 hl hb => ?_, fun c lr m₀ ms hl hb => ?_, ?_⟩
  · rw [tolerated_run c ms s hs (by omega) hb]
    simp [h0]
  · rw [fresh_run, tolerated_run c ms _ (by simp) (by simpa using hl) hb]
    simp
  · have h := baseline_step example850 0.1 1
    have h2 := tolerated_run example850 [1]
      { currentLr := 0.1, best := some 1, bad := 0, lastEpoch := 1, optLr := 0.1 }
      (by simp) (by simp [example850]) (by simp [better, example850]; norm_num)
    simp only [run, List.foldl_cons, List.foldl_nil] at h2 ⊢
    rw [h, h2]
    simp

-- Status: proved
/-- **The bad epoch after that reduces the rate by the factor.** Take a state as above, `patience`
metrics that are not better, and one more. With a positive rate, a factor in `(0, 1)` and a new rate
that is not below `min_lr`, both rates become `rate * factor`, which is lower, and the counter is
zero again. Close to `min_lr`, but above it, they become `max (rate * factor) min_lr`, still lower.
At or below `min_lr` the rate stays. The last part is the example: 0.1 becomes 0.05 at the second
bad epoch. -/
theorem epoch_after_patience_reduces_lr :
    (∀ (c : Config ℝ) (s : State ℝ) (ms : List ℝ) (m : ℝ), s.lastEpoch ≠ 0 → s.bad = 0 →
      ms.length = c.patience → (∀ x ∈ ms ++ [m], better c s.best x = false) →
      0 < s.currentLr → 0 < c.factor → c.factor < 1 →
      (c.minLr ≤ s.currentLr * c.factor →
        (run c s (ms ++ [m])).optLr = s.currentLr * c.factor ∧
        (run c s (ms ++ [m])).currentLr = s.currentLr * c.factor ∧
        s.currentLr * c.factor < s.currentLr ∧ (run c s (ms ++ [m])).bad = 0) ∧
      (c.minLr < s.currentLr →
        (run c s (ms ++ [m])).optLr = max (s.currentLr * c.factor) c.minLr ∧
        (run c s (ms ++ [m])).currentLr = max (s.currentLr * c.factor) c.minLr ∧
        max (s.currentLr * c.factor) c.minLr < s.currentLr ∧
        (run c s (ms ++ [m])).bad = 0) ∧
      (s.currentLr ≤ c.minLr →
        (run c s (ms ++ [m])).optLr = s.optLr ∧
        (run c s (ms ++ [m])).currentLr = s.currentLr)) ∧
    ((run example850 (fresh 0.1) [1, 1, 1]).optLr = 0.05 ∧
      (run example850 (fresh 0.1) [1, 1, 1]).bad = 0) := by
  constructor
  · intro c s ms m hs h0 hl hb hpos hf0 hf1
    have hlt : s.currentLr * c.factor < s.currentLr := by nlinarith
    rw [exceeding_run c s ms m hs h0 hl hb]
    refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
    · simp [max_eq_left h, hlt]
    · simp [max_lt hlt h]
    · simp [not_lt.mpr (h.trans (le_max_right (s.currentLr * c.factor) c.minLr))]
  · have h := baseline_step example850 0.1 1
    have h2 := exceeding_run example850
      { currentLr := 0.1, best := some 1, bad := 0, lastEpoch := 1, optLr := 0.1 } [1] 1
      (by simp) rfl (by simp [example850]) (by simp [better, example850]; norm_num)
    have e : max ((0.1 : ℝ) * example850.factor) example850.minLr = 0.05 := by
      simp only [example850]; norm_num
    simp only [run, List.foldl_cons, List.foldl_nil, List.cons_append, List.nil_append,
      e] at h2 ⊢
    rw [h, h2, if_pos (by norm_num)]
    simp

-- Status: proved
/-- **While the metric improves, nothing is reduced.** A new scheduler that gets any number of
metrics, each better than the best one before it by more than the threshold, ends with the counter
at zero, so not above any patience, and with the rate it began with. And from any state at all, one
improving epoch sets the counter to zero and leaves the rate of the optimizer. For any number type
and both modes. -/
theorem improvement_never_reduces_lr {α : Type*} [Zero α] [Add α] [Sub α] [Mul α] [Max α] [LT α]
    [DecidableLT α] [DecidableEq α] (c : Config α) :
    (∀ (lr : α) (ms : List α), Improving c none ms →
      (run c (fresh lr) ms).bad = 0 ∧ ¬ c.patience < (run c (fresh lr) ms).bad ∧
        (run c (fresh lr) ms).optLr = lr ∧
        (ms ≠ [] → (run c (fresh lr) ms).currentLr = lr)) ∧
    (∀ (s : State α) (m : α), better c s.best m = true →
      (stepWithMetric c s m).bad = 0 ∧ (stepWithMetric c s m).optLr = s.optLr ∧
        (stepWithMetric c s m).currentLr = (adopt s).currentLr) := by
  have go : ∀ (ms : List α) (s : State α), s.lastEpoch ≠ 0 → s.bad = 0 →
      Improving c s.best ms →
      (run c s ms).bad = 0 ∧ (run c s ms).optLr = s.optLr ∧
        (run c s ms).currentLr = s.currentLr := by
    intro ms
    induction ms with
    | nil => intro s _ h0 _; exact ⟨h0, rfl, rfl⟩
    | cons m ms ih =>
      intro s hs _ hi
      have h1 := improving_step c s m hi.1
      have ha : adopt s = s := by simp [adopt, hs]
      rw [ha] at h1
      simp only [run, List.foldl_cons] at ih ⊢
      rw [h1]
      exact ih _ (by simp) rfl hi.2
  refine ⟨fun lr ms hi => ?_, fun s m h => ?_⟩
  · cases ms with
    | nil => simp [run, fresh]
    | cons m ms =>
      have h := go ms { currentLr := lr, best := some m, bad := 0, lastEpoch := 1, optLr := lr }
        (by simp) rfl hi.2
      rw [fresh_run]
      exact ⟨h.1, by omega, h.2.1, fun _ => h.2.2⟩
  · rw [improving_step c s m h]
    exact ⟨rfl, rfl, rfl⟩

end ProvableContracts.Training.PlateauScheduler
