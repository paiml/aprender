import Mathlib.Data.List.Range
import Mathlib.Data.List.Nodup
import Mathlib.Tactic.NormNum

/-!
# The fit modes of the logistic regression, and their shuffle

Models `aprender::classification::LogisticRegression` (`crates/aprender-core/src/classification/mod.rs`):
`new`, `fit`, `fit_batch`, `fit_stochastic`, `fit_minibatch` and `shuffle_partner`.

The numbers are of any type with any operations, so what is proved about the modes also holds for
`f32` with its rounding. `sigmoid`, `abs`, the maximum and the conversion of a count to a number are
arguments, and so are the sample weights, which `fit` computes before it looks at the mode.

`shuffle_partner` is modeled with `UInt64`, whose operations wrap as `wrapping_mul` and `wrapping_add`
do. `usize` has `w` bits, 32 or 64: its values are the numbers below `2 ^ w`, and `as usize` keeps the
lowest `w` bits.
-/

namespace ProvableContracts.Training.SgdFitModes

/-! ## The shuffle -/

/-- `LCG_MULTIPLIER` -/
def lcgMultiplier : ℕ := 6364136223846793005

/-- `LCG_INCREMENT` -/
def lcgIncrement : ℕ := 1442695040888963407

/-- `shuffle_partner` where `usize` has `w` bits. -/
def shufflePartner (w seed i : ℕ) : ℕ :=
  ((UInt64.ofNat seed * UInt64.ofNat lcgMultiplier + UInt64.ofNat i * UInt64.ofNat lcgIncrement) %
    (UInt64.ofNat i + 1)).toNat % 2 ^ w

/-- The Fisher-Yates pass: `for i in (1..n).rev() { indices.swap(i, shuffle_partner(seed, i)) }`.
`fisherYates w seed n` runs `i = n - 1, ..., 1`. Rust panics at an index outside of the vector, here
nothing would be swapped; `partner_in_prefix_and_pass_permutes` shows that this does not happen. -/
def fisherYates (w seed : ℕ) : ℕ → Array ℕ → Array ℕ
  | 0, a => a
  | 1, a => a
  | i + 2, a =>
    fisherYates w seed (i + 1) (a.swapIfInBounds (i + 1) (shufflePartner w seed (i + 1)))

/-- `(0..n_samples).collect()` -/
def startOrder (n : ℕ) : Array ℕ := (List.range n).toArray

/-- The order after the shuffles of the epochs `0, ..., e`. Each shuffles the order before it. -/
def epochOrder (w n : ℕ) : ℕ → Array ℕ
  | 0 => fisherYates w 0 n (startOrder n)
  | e + 1 => fisherYates w (e + 1) n (epochOrder w n e)

/-- `i as u64 + 1` does not wrap below the largest `u64`. -/
theorem succ_no_wrap {i : ℕ} (h1 : i + 1 < 2 ^ 64) : (UInt64.ofNat i + 1).toNat = i + 1 := by
  have h : (UInt64.ofNat i).toNat = i := by
    rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  rw [UInt64.toNat_add, h, UInt64.toNat_one, Nat.mod_eq_of_lt h1]

/-- The value of `shuffle_partner` as a plain number, the same for every width of `usize`. -/
theorem partner_value {w seed i : ℕ} (hi : i < 2 ^ w) (h1 : i + 1 < 2 ^ 64) :
    shufflePartner w seed i =
      (seed * lcgMultiplier + i * lcgIncrement) % 2 ^ 64 % (i + 1) := by
  have hi1 := succ_no_wrap h1
  have hv : ((UInt64.ofNat seed * UInt64.ofNat lcgMultiplier +
      UInt64.ofNat i * UInt64.ofNat lcgIncrement) % (UInt64.ofNat i + 1)).toNat =
      (seed * lcgMultiplier + i * lcgIncrement) % 2 ^ 64 % (i + 1) := by
    rw [UInt64.toNat_mod, hi1, UInt64.toNat_add, UInt64.toNat_mul, UInt64.toNat_mul]
    simp only [UInt64.toNat_ofNat']
    simp only [Nat.mul_mod_mod, Nat.mod_mul_mod, Nat.add_mod_mod, Nat.mod_add_mod]
  unfold shufflePartner
  rw [hv]
  refine Nat.mod_eq_of_lt (lt_of_le_of_lt ?_ hi)
  exact Nat.lt_succ_iff.mp (Nat.mod_lt _ (Nat.succ_pos i))

/-- The partner is not above `i`. The seed can be anything. -/
theorem partner_le (w seed : ℕ) {i : ℕ} (h1 : i + 1 < 2 ^ 64) : shufflePartner w seed i ≤ i := by
  have hi1 := succ_no_wrap h1
  unfold shufflePartner
  refine (Nat.mod_le _ _).trans ?_
  rw [UInt64.toNat_mod, hi1]
  exact Nat.lt_succ_iff.mp (Nat.mod_lt _ (Nat.succ_pos i))

theorem fisherYates_perm (w seed n : ℕ) (a : Array ℕ) : (fisherYates w seed n a).Perm a := by
  induction n using Nat.strong_induction_on generalizing a with
  | _ n ih =>
    match n with
    | 0 => exact Array.Perm.refl a
    | 1 => exact Array.Perm.refl a
    | i + 2 =>
      refine (ih (i + 1) (by omega) _).trans ?_
      unfold Array.swapIfInBounds
      split
      · split
        · exact Array.swap_perm _ _
        · exact Array.Perm.refl a
      · exact Array.Perm.refl a

theorem epochOrder_perm (w n e : ℕ) : (epochOrder w n e).toList.Perm (List.range n) := by
  induction e with
  | zero => simpa [epochOrder, startOrder] using (fisherYates_perm w 0 n (startOrder n)).toList
  | succ e ih => exact (fisherYates_perm w (e + 1) n _).toList.trans ih

/-! ## The fit -/

/-- `FitMode` -/
inductive FitMode
  | batch
  | stochastic
  | miniBatch (batchSize : ℕ)

section Code

variable {α : Type*} [LT α] [DecidableLT α]

/-- The operations that are not written with a sign. -/
structure Ops (α : Type*) where
  sigmoid : α → α
  abs : α → α
  max : α → α → α
  ofCount : ℕ → α

/-- The settings of `LogisticRegression`. The class weights are part of `Samples`. -/
structure Settings (α : Type*) where
  learningRate : α
  maxIter : ℕ
  tol : α
  l2Penalty : α
  fitMode : FitMode

/-- The rows, the labels as numbers and the sample weights. -/
structure Samples (α : Type*) where
  n : ℕ
  d : ℕ
  x : ℕ → ℕ → α
  y : ℕ → α
  weight : ℕ → α

/-- The model: `coefficients` and `intercept`. -/
structure Params (α : Type*) where
  coef : ℕ → α
  intercept : α

/-- The epochs of `fit_stochastic` and `fit_minibatch`: shuffle the order, let `visit` use it, stop at
a small gradient. The second result lists the orders that `visit` got. -/
def epochs (w : ℕ) (c : Settings α) (n : ℕ) (visit : Params α → List ℕ → Params α × α) :
    ℕ → ℕ → Array ℕ → Params α → Params α × List (Array ℕ)
  | 0, _, _, p => (p, [])
  | fuel + 1, epoch, order, p =>
    let order' := fisherYates w epoch n order
    let r := visit p order'.toList
    if r.2 < c.tol then (r.1, [order'])
    else
      let rest := epochs w c n visit fuel (epoch + 1) order' r.1
      (rest.1, order' :: rest.2)

/-- The orders that the epochs use are the shuffled ones, one after the other. -/
theorem epochs_orders (w : ℕ) (c : Settings α) (n : ℕ)
    (visit : Params α → List ℕ → Params α × α) (fuel epoch : ℕ) (order : Array ℕ) (p : Params α)
    (h : fisherYates w epoch n order = epochOrder w n epoch) :
    let orders := (epochs w c n visit fuel epoch order p).2
    orders.length ≤ fuel ∧ (0 < fuel → 0 < orders.length) ∧
      ∀ k < orders.length, orders[k]? = some (epochOrder w n (epoch + k)) := by
  induction fuel generalizing epoch order p with
  | zero => simp [epochs]
  | succ fuel ih =>
    simp only [epochs]
    split
    · refine ⟨by simp, by simp, fun k hk => ?_⟩
      have : k = 0 := by simpa using hk
      subst this
      simp [h]
    · have hr := ih (epoch + 1) (fisherYates w epoch n order)
        (visit p (fisherYates w epoch n order).toList).1 (by rw [h]; rfl)
      refine ⟨by simpa using hr.1, by simp, fun k hk => ?_⟩
      cases k with
      | zero => simp [h]
      | succ k =>
        have := hr.2.2 k (by simpa using hk)
        rw [List.getElem?_cons_succ, this]
        congr 2
        omega

/-- If the largest gradient lies below `t`, so did every gradient that went into it. -/
theorem foldl_max_lt {β : Type*} [LT β] (o : Ops β)
    (hmax : ∀ a b t : β, o.max a b < t → a < t ∧ b < t) (g : ℕ → β) (t : β) (l : List ℕ) (m : β) (h : l.foldl (fun m j => o.max m (o.abs (g j))) m < t) :
    m < t ∧ ∀ j ∈ l, o.abs (g j) < t := by
  induction l generalizing m with
  | nil => exact ⟨h, by simp⟩
  | cons a l ih =>
    have h1 := ih _ h
    have h2 := hmax _ _ _ h1.1
    exact ⟨h2.1, by simpa using ⟨h2.2, h1.2⟩⟩

/-- A fold that keeps a largest gradient. If it ends below `t`, `small` held at every step. -/
theorem small_at_every_step {β γ δ : Type*} [LT δ] (f : γ × δ → β → γ × δ) (t : δ)
    (small : γ → β → Prop) (hf : ∀ st b, (f st b).2 < t → st.2 < t ∧ small st.1 b)
    (l : List β) (st : γ × δ) (h : (l.foldl f st).2 < t) :
    st.2 < t ∧ ∀ pre b post, l = pre ++ b :: post → small (pre.foldl f st).1 b := by
  induction l generalizing st with
  | nil => exact ⟨h, by simp⟩
  | cons a l ih =>
    have h1 := ih _ h
    have h2 := hf _ _ h1.1
    refine ⟨h2.1, fun pre b post hl => ?_⟩
    cases pre with
    | nil =>
      obtain ⟨rfl, _⟩ := List.cons.inj hl
      exact h2.2
    | cons x pre =>
      obtain ⟨rfl, hl'⟩ := List.cons.inj hl
      exact h1.2 pre b post hl'

/-- Fewer epochs than `fuel` mean that the last one ended with a small gradient, and that the result
is the model after it. -/
theorem epochs_early_stop (w : ℕ) (c : Settings α) (n : ℕ)
    (visit : Params α → List ℕ → Params α × α) (fuel epoch : ℕ) (order : Array ℕ) (p : Params α)
    (h : (epochs w c n visit fuel epoch order p).2.length < fuel) :
    ∃ q last, (epochs w c n visit fuel epoch order p).2.getLast? = some last ∧
      (epochs w c n visit fuel epoch order p).1 = (visit q last.toList).1 ∧
      (visit q last.toList).2 < c.tol := by
  induction fuel generalizing epoch order p with
  | zero => simp at h
  | succ fuel ih =>
    simp only [epochs] at h ⊢
    split
    · next hs => exact ⟨p, _, rfl, rfl, hs⟩
    · next hs =>
      simp only [hs, if_false, List.length_cons, Nat.add_lt_add_iff_right] at h
      obtain ⟨q, last, h1, h2, h3⟩ := ih _ _ _ h
      exact ⟨q, last, by simp [List.getLast?_cons, h1], h2, h3⟩

variable [Zero α] [Add α] [Sub α] [Mul α]

/-- `sample_weights[i] * (predict_proba(row i) - y[i])` -/
def sampleError (o : Ops α) (s : Samples α) (p : Params α) (i : ℕ) : α :=
  s.weight i *
    (o.sigmoid ((List.range s.d).foldl (fun z j => z + p.coef j * s.x i j) p.intercept) - s.y i)

/-- One sample of `fit_stochastic`: the new model and `max_grad`. -/
def stochasticStep (o : Ops α) (c : Settings α) (s : Samples α) (st : Params α × α) (i : ℕ) :
    Params α × α :=
  let e := sampleError o s st.1 i
  let g := fun j => e * s.x i j + c.l2Penalty * st.1.coef j
  ({ coef := fun j => st.1.coef j - c.learningRate * g j
     intercept := st.1.intercept - c.learningRate * e },
    (List.range s.d).foldl (fun m j => o.max m (o.abs (g j))) (o.max st.2 (o.abs e)))

/-- `fit_stochastic`, with the order of each epoch. -/
def fitStochastic (w : ℕ) (o : Ops α) (c : Settings α) (s : Samples α) (p : Params α) :
    Params α × List (Array ℕ) :=
  epochs w c s.n (fun q l => l.foldl (stochasticStep o c s) (q, 0)) c.maxIter 0 (startOrder s.n) p

-- Status: proved
/-- **The stochastic mode shuffles in every epoch.** Epoch `e` of a run visits the samples in the
order `epochOrder e`: the order of the epoch before it, or `0, 1, ..., n - 1` at first, after one more
Fisher-Yates pass with seed `e`. Every such order has each sample exactly once. There is at least one
epoch if `max_iter` is not zero. The passes do change the order: with four samples the first two
epochs differ from the start and from each other. -/
theorem stochastic_shuffles_every_epoch (w : ℕ) (o : Ops α) (c : Settings α) (s : Samples α)
    (p : Params α) :
    (fitStochastic w o c s p).2.length ≤ c.maxIter ∧
      (0 < c.maxIter → 0 < (fitStochastic w o c s p).2.length) ∧
      (∀ e < (fitStochastic w o c s p).2.length,
        (fitStochastic w o c s p).2[e]? = some (epochOrder w s.n e)) ∧
      epochOrder w s.n 0 = fisherYates w 0 s.n (startOrder s.n) ∧
      (∀ e, epochOrder w s.n (e + 1) = fisherYates w (e + 1) s.n (epochOrder w s.n e)) ∧
      (∀ e, (epochOrder w s.n e).toList.Perm (List.range s.n) ∧
        (epochOrder w s.n e).toList.Nodup) ∧
      (epochOrder 64 4 0 ≠ startOrder 4 ∧ epochOrder 64 4 1 ≠ startOrder 4 ∧
        epochOrder 64 4 1 ≠ epochOrder 64 4 0) := by
  have h := epochs_orders w c s.n (fun q l => l.foldl (stochasticStep o c s) (q, 0)) c.maxIter 0
    (startOrder s.n) p rfl
  refine ⟨h.1, h.2.1, fun e he => ?_, rfl, fun _ => rfl, fun e => ?_, by decide⟩
  · simpa using h.2.2 e he
  · exact ⟨epochOrder_perm w s.n e,
      (epochOrder_perm w s.n e).nodup_iff.mpr List.nodup_range⟩

variable [Div α]

/-- The mean gradient of the intercept over the samples in `batch`. -/
def interceptGrad (o : Ops α) (s : Samples α) (p : Params α) (batch : List ℕ) : α :=
  batch.foldl (fun g i => g + sampleError o s p i) 0 / o.ofCount batch.length

/-- The mean gradient of coefficient `j` over the samples in `batch`. -/
def coefGrad (o : Ops α) (s : Samples α) (p : Params α) (batch : List ℕ) (j : ℕ) : α :=
  batch.foldl (fun g i => g + sampleError o s p i * s.x i j) 0 / o.ofCount batch.length

/-- The update of both batch modes. -/
def descend (c : Settings α) (p : Params α) (ig : α) (cg : ℕ → α) : Params α :=
  { coef := fun j => p.coef j - c.learningRate * (cg j + c.l2Penalty * p.coef j)
    intercept := p.intercept - c.learningRate * ig }

/-- `fit_batch` from `p`, with `fuel` iterations left. -/
def fitBatch (o : Ops α) (c : Settings α) (s : Samples α) : ℕ → Params α → Params α
  | 0, p => p
  | fuel + 1, p =>
    let ig := interceptGrad o s p (List.range s.n)
    let cg := coefGrad o s p (List.range s.n)
    if o.abs ig < c.tol ∧ ∀ j ∈ List.range s.d, o.abs (cg j) < c.tol then descend c p ig cg
    else fitBatch o c s fuel (descend c p ig cg)

/-- One batch of `fit_minibatch`: the new model and `max_grad`. -/
def miniBatchStep (o : Ops α) (c : Settings α) (s : Samples α) (st : Params α × α)
    (batch : List ℕ) : Params α × α :=
  let ig := interceptGrad o s st.1 batch
  let cg := coefGrad o s st.1 batch
  (descend c st.1 ig cg,
    (List.range s.d).foldl (fun m j => o.max m (o.abs (cg j + c.l2Penalty * st.1.coef j)))
      (o.max st.2 (o.abs ig)))

/-- `fit_minibatch`, with the order of each epoch. -/
def fitMiniBatch (w : ℕ) (o : Ops α) (c : Settings α) (s : Samples α) (size : ℕ) (p : Params α) :
    Params α × List (Array ℕ) :=
  epochs w c s.n (fun q l => (l.toChunks size).foldl (miniBatchStep o c s) (q, 0)) c.maxIter 0
    (startOrder s.n) p

/-- `LogisticRegression::fit` after its checks of the labels. `none` is the error for no samples. -/
def fit (w : ℕ) (o : Ops α) (c : Settings α) (s : Samples α) : Option (Params α) :=
  if s.n = 0 then none
  else
    let start : Params α := { coef := fun _ => 0, intercept := 0 }
    match c.fitMode with
    | .batch => some (fitBatch o c s c.maxIter start)
    | .stochastic => some (fitStochastic w o c s start).1
    | .miniBatch k =>
      let size := min (max k 1) s.n
      if size = s.n then some (fitBatch o c s c.maxIter start)
      else some (fitMiniBatch w o c s size start).1

/-- The fit before there were modes: full-batch gradient descent, written from its formula. The new
model is `θ - η * (mean over all samples of w * (σ(θ · x) - y) * x + λ * θ)`. -/
def modelessFit (o : Ops α) (rate tol l2 : α) (s : Samples α) : ℕ → Params α → Params α
  | 0, p => p
  | fuel + 1, p =>
    let all := List.range s.n
    let mean := fun f : ℕ → α => all.foldl (fun g i => g + f i) 0 / o.ofCount s.n
    let ig := mean (sampleError o s p)
    let cg := fun j => mean fun i => sampleError o s p i * s.x i j
    let next : Params α :=
      { coef := fun j => p.coef j - rate * (cg j + l2 * p.coef j)
        intercept := p.intercept - rate * ig }
    if o.abs ig < tol ∧ ∀ j < s.d, o.abs (cg j) < tol then next
    else modelessFit o rate tol l2 s fuel next

/-- `LogisticRegression::new`, with its rate `0.01` and its tolerance `1e-4` as arguments. -/
def new (rate tol : α) : Settings α :=
  { learningRate := rate, maxIter := 1000, tol := tol, l2Penalty := 0, fitMode := .batch }

theorem fitBatch_eq_modeless (o : Ops α) (c : Settings α) (s : Samples α) (fuel : ℕ)
    (p : Params α) :
    fitBatch o c s fuel p = modelessFit o c.learningRate c.tol c.l2Penalty s fuel p := by
  induction fuel generalizing p with
  | zero => rfl
  | succ fuel ih =>
    simp only [fitBatch, modelessFit, interceptGrad, coefGrad, descend, List.length_range,
      List.mem_range, ih]

-- Status: proved
/-- **The default fit is the fit without modes.** `new` sets the mode `Batch`, and with this mode
`fit` returns the model of plain full-batch gradient descent, for all samples, class weights, rates,
tolerances, penalties and numbers of iterations. -/
theorem default_fit_is_modeless (w : ℕ) (o : Ops α) (rate tol : α) (s : Samples α) :
    (new rate tol).fitMode = .batch ∧
      ∀ c : Settings α, c.fitMode = (new rate tol).fitMode →
        fit w o c s = if s.n = 0 then none else
          some (modelessFit o c.learningRate c.tol c.l2Penalty s c.maxIter
            { coef := fun _ => 0, intercept := 0 }) := by
  refine ⟨rfl, fun c hc => ?_⟩
  have hb : c.fitMode = .batch := hc
  simp only [fit, hb, fitBatch_eq_modeless]

-- Status: proved
/-- **A mini-batch of all samples is the full batch.** With a batch size of `n_samples` or more, `fit`
returns the same model as with the mode `Batch`. -/
theorem full_mini_batch_is_batch (w : ℕ) (o : Ops α) (c : Settings α) (s : Samples α) (k : ℕ)
    (hk : s.n ≤ k) :
    fit w o { c with fitMode := .miniBatch k } s = fit w o { c with fitMode := .batch } s := by
  unfold fit
  split
  · rfl
  · have hs : min (max k 1) s.n = s.n := min_eq_right (hk.trans (le_max_left k 1))
    simp only [hs, if_true]
    clear hs
    congr 1
    generalize c.maxIter = fuel
    generalize ({ coef := fun _ => 0, intercept := 0 } : Params α) = p
    simp only [fitBatch_eq_modeless]

/-! ## The early stop -/

/-- What the stop rule asks of one sample of `fit_stochastic`. -/
def SampleSmall (o : Ops α) (c : Settings α) (s : Samples α) (q : Params α) (i : ℕ) : Prop :=
  o.abs (sampleError o s q i) < c.tol ∧
    ∀ j < s.d, o.abs (sampleError o s q i * s.x i j + c.l2Penalty * q.coef j) < c.tol

/-- What the stop rule asks of one batch of `fit_minibatch`. -/
def BatchSmall (o : Ops α) (c : Settings α) (s : Samples α) (q : Params α) (batch : List ℕ) : Prop :=
  o.abs (interceptGrad o s q batch) < c.tol ∧
    ∀ j < s.d, o.abs (coefGrad o s q batch j + c.l2Penalty * q.coef j) < c.tol

-- Status: proved
/-- **No early stop before the intercept is trained.** If one of the two SGD modes stops before
`max_iter` epochs, then in its last epoch every update found a gradient below the tolerance, that of
the intercept and that of each coefficient, and the result is the model after this epoch. `max` may
be any function whose result is below a bound only if both arguments are; `f32::max` is one, except
for NaN. -/
theorem early_stop_needs_small_intercept (w : ℕ) (o : Ops α) (c : Settings α) (s : Samples α)
    (p : Params α) (hmax : ∀ a b t : α, o.max a b < t → a < t ∧ b < t) :
    ((fitStochastic w o c s p).2.length < c.maxIter →
      ∃ q last, (fitStochastic w o c s p).2.getLast? = some last ∧
        (fitStochastic w o c s p).1 = (last.toList.foldl (stochasticStep o c s) (q, 0)).1 ∧
        ∀ pre i post, last.toList = pre ++ i :: post →
          SampleSmall o c s (pre.foldl (stochasticStep o c s) (q, 0)).1 i) ∧
    (∀ size, (fitMiniBatch w o c s size p).2.length < c.maxIter →
      ∃ q last, (fitMiniBatch w o c s size p).2.getLast? = some last ∧
        (fitMiniBatch w o c s size p).1 =
          ((last.toList.toChunks size).foldl (miniBatchStep o c s) (q, 0)).1 ∧
        ∀ pre batch post, last.toList.toChunks size = pre ++ batch :: post →
          BatchSmall o c s (pre.foldl (miniBatchStep o c s) (q, 0)).1 batch) := by
  constructor
  · intro h
    obtain ⟨q, last, h1, h2, h3⟩ := epochs_early_stop _ _ _ _ _ _ _ _ h
    refine ⟨q, last, h1, h2, (small_at_every_step _ c.tol _ (fun st i hi => ?_) _ _ h3).2⟩
    have hj := foldl_max_lt o hmax _ _ _ _ hi
    have hm := hmax _ _ _ hj.1
    exact ⟨hm.1, hm.2, fun j hjd => hj.2 j (List.mem_range.mpr hjd)⟩
  · intro size h
    obtain ⟨q, last, h1, h2, h3⟩ := epochs_early_stop _ _ _ _ _ _ _ _ h
    refine ⟨q, last, h1, h2, (small_at_every_step _ c.tol _ (fun st batch hi => ?_) _ _ h3).2⟩
    have hj := foldl_max_lt o hmax _ _ _ _ hi
    have hm := hmax _ _ _ hj.1
    exact ⟨hm.1, hm.2, fun j hjd => hj.2 j (List.mem_range.mpr hjd)⟩

end Code

-- Status: proved
/-- **The shuffle is a permutation.** The partner of `i` lies in `[0, i]` for every seed, so the swap
stays inside of the part `0, ..., i`, and the pass only reorders any vector. `i` is a position in a
vector, so it is below the largest `u64`. -/
theorem partner_in_prefix_and_pass_permutes (w : ℕ) :
    (∀ seed i : ℕ, i + 1 < 2 ^ 64 → shufflePartner w seed i ≤ i) ∧
      (∀ (seed : ℕ) (a : Array ℕ), (fisherYates w seed a.size a).Perm a) ∧
      (∀ seed n : ℕ, (fisherYates w seed n (startOrder n)).toList.Perm (List.range n)) := by
  refine ⟨fun seed i h => partner_le w seed h,
    fun seed a => fisherYates_perm w seed a.size a, fun seed n => ?_⟩
  simpa [startOrder] using (fisherYates_perm w seed n (startOrder n)).toList

-- Status: proved
/-- **The partner does not depend on the width of `usize`.** For 32 and 64 bits it is the same number,
`(seed * MUL + i * INC) mod 2^64 mod (i + 1)`, and so is the shuffled order. Neither the cast back to
`usize` nor `i + 1` loses anything. The last part says why `usize` would not do: the constants need
more than 32 bits, and with 64 bits the products pass `2^64` from seed 3 and position 13 on, where
the plain product panics in a debug build and the wrapping one does not. -/
theorem partner_is_width_portable :
    (∀ w seed i : ℕ, w = 32 ∨ w = 64 → i < 2 ^ w → i + 1 < 2 ^ 64 →
      shufflePartner w seed i =
          (seed * lcgMultiplier + i * lcgIncrement) % 2 ^ 64 % (i + 1) ∧
        (UInt64.ofNat i + 1).toNat = i + 1 ∧ shufflePartner w seed i < 2 ^ w) ∧
      (∀ seed i : ℕ, i < 2 ^ 32 →
        shufflePartner 32 seed i = shufflePartner 64 seed i) ∧
      (∀ (seed n : ℕ) (a : Array ℕ), n ≤ 2 ^ 32 →
        fisherYates 32 seed n a = fisherYates 64 seed n a) ∧
      (2 ^ 32 ≤ lcgMultiplier ∧ lcgMultiplier < 2 ^ 64 ∧
        2 ^ 32 ≤ lcgIncrement ∧ lcgIncrement < 2 ^ 64 ∧
        2 ^ 64 ≤ 3 * lcgMultiplier ∧ 2 ^ 64 ≤ 13 * lcgIncrement) := by
  have same : ∀ seed i : ℕ, i < 2 ^ 32 →
      shufflePartner 32 seed i = shufflePartner 64 seed i := by
    intro seed i hi
    rw [partner_value hi (by omega), partner_value (by omega) (by omega)]
  refine ⟨fun w seed i _ hi h1 => ⟨partner_value hi h1, succ_no_wrap h1,
    lt_of_le_of_lt (partner_le w seed h1) hi⟩, same, fun seed n a hn => ?_, ?_⟩
  · induction n using Nat.strong_induction_on generalizing a with
    | _ n ih =>
      match n with
      | 0 => rfl
      | 1 => rfl
      | i + 2 =>
        simp only [fisherYates]
        rw [same seed (i + 1) (by omega)]
        exact ih (i + 1) (by omega) _ (by omega)
  · norm_num [lcgMultiplier, lcgIncrement]

end ProvableContracts.Training.SgdFitModes
