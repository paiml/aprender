import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.NormNum
import ProvableContracts.Defs.Autograd

/-! # Trainer settings: warm-up, accumulation windows, embedding backward, weight decay -/

namespace ProvableContracts.Autograd

/-! ## 1. Learning-rate warm-up -/

/-- `train/transformer_trainer/trainer.rs`, `TransformerTrainer::lr_for_step` (used by
`clip_and_step` at `step + 1`). Scales `lr` by `t / W` while `t < W`, else returns `lr`. -/
noncomputable def warmupLr (lr : ℝ) (W t : ℕ) : ℝ :=
  if t < W then lr * ((t : ℝ) / (W : ℝ)) else lr
/-- Hypothesis `0 ≤ lr`: non-negative base rate; if `lr < 0`, `lr_for_step` can be negative. -/
theorem warmupLr_nonneg (lr : ℝ) (W t : ℕ) : 0 ≤ lr → 0 ≤ warmupLr lr W t := by
  intro hlr; unfold warmupLr; split_ifs
  · exact mul_nonneg hlr (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  · exact hlr
example : 0 ≤ warmupLr (1 / 10) 4 1 := warmupLr_nonneg (1 / 10) 4 1 (by norm_num)
/-- Hypothesis `0 ≤ lr`: non-negative base rate; if `lr < 0`, warm-up values exceed `lr`. -/
theorem warmupLr_le (lr : ℝ) (W t : ℕ) : 0 ≤ lr → warmupLr lr W t ≤ lr := by
  intro hlr; unfold warmupLr; split_ifs with h
  · have hdiv : (t : ℝ) / W ≤ 1 :=
      (div_le_one (Nat.cast_pos.mpr (by omega))).mpr (Nat.cast_le.mpr (Nat.le_of_lt h))
    exact (mul_le_mul_of_nonneg_left hdiv hlr).trans_eq (mul_one lr)
  · exact le_rfl
example : warmupLr (1 / 10) 4 1 ≤ 1 / 10 := warmupLr_le (1 / 10) 4 1 (by norm_num)
/-- Hypothesis `0 ≤ lr`: non-negative base rate; if `lr < 0`, the rate falls during warm-up. -/
theorem warmupLr_mono (lr : ℝ) (W : ℕ) : 0 ≤ lr → Monotone (warmupLr lr W) := by
  intro hlr a b hab; by_cases hb : b < W
  · have ha : a < W := lt_of_le_of_lt hab hb; dsimp only [warmupLr]; rw [if_pos ha, if_pos hb]
    exact mul_le_mul_of_nonneg_left
      (div_le_div_of_nonneg_right (Nat.cast_le.mpr hab) (Nat.cast_nonneg W)) hlr
  · rw [show warmupLr lr W b = lr from if_neg hb]; exact warmupLr_le lr W a hlr
example : warmupLr 1 4 1 ≤ warmupLr 1 4 2 := warmupLr_mono 1 4 (by norm_num) (by decide : 1 ≤ 2)
/-- Hypothesis `W ≤ t`: past warm-up; when `t < W`, `lr_for_step` scales `lr` by `t / W`. -/
theorem warmupLr_full (lr : ℝ) (W t : ℕ) : W ≤ t → warmupLr lr W t = lr :=
  fun h => if_neg (Nat.not_lt.mpr h)
example : warmupLr (1 / 10) 4 5 = 1 / 10 := warmupLr_full (1 / 10) 4 5 (by decide)
/-- Hypothesis `0 < lr`: positive base rate; `clip_and_step` passes `step + 1` so no step has
rate zero, whereas `lr ≤ 0` yields a rate `≤ 0`. -/
theorem warmupLr_step_pos (lr : ℝ) (W t : ℕ) : 0 < lr → 0 < warmupLr lr W (t + 1) := by
  intro hlr; unfold warmupLr; split_ifs with h
  · exact mul_pos hlr (div_pos (Nat.cast_pos.mpr (Nat.succ_pos t)) (Nat.cast_pos.mpr (by omega)))
  · exact hlr
example : 0 < warmupLr (1 / 10) 4 1 := warmupLr_step_pos (1 / 10) 4 0 (by norm_num)
/-- Before the repair, `clip_and_step` always used the set rate (here `1`). -/
theorem warmup_old_rule_wrong : warmupLr 1 4 1 ≠ 1 := by unfold warmupLr; norm_num

/-! ## 2. Gradient accumulation windows -/

/-- `train/transformer_trainer/trainer.rs`, `TransformerTrainer::train_batch` (`clip_and_step`).
Epoch without `max_steps`: when `max_steps` is reached `train_epoch_with_callback` breaks and
the rest is not trained; batches with `batch_size = 0` are skipped and omitted here. -/
def winStep {α : Type*} (k : ℕ) (s : List α × List (List α)) (b : α) : List α × List (List α) :=
  let cur := s.1 ++ [b]; if k ≤ cur.length then ([], s.2 ++ [cur]) else (cur, s.2)
/-- `train/transformer_trainer/trainer.rs`, `train_batch` + flush in `train_epoch_with_callback`. -/
def windows {α : Type*} (k : ℕ) (bs : List α) : List (List α) :=
  let s := bs.foldl (winStep k) ([], []); if s.1.isEmpty then s.2 else s.2 ++ [s.1]
theorem winFold_inv {α : Type*} (k : ℕ) (bs : List α) :
    let s := bs.foldl (winStep k) ([], [])
    s.2.flatten ++ s.1 = bs ∧ s.1.length < max k 1 ∧ ∀ w ∈ s.2, w.length = max k 1 := by
  have go : ∀ (l : List α) (s : List α × List (List α)), s.1.length < max k 1 →
      (∀ w ∈ s.2, w.length = max k 1) → let r := l.foldl (winStep k) s
      r.2.flatten ++ r.1 = s.2.flatten ++ s.1 ++ l ∧
      r.1.length < max k 1 ∧ ∀ w ∈ r.2, w.length = max k 1 := by
    intro l; induction l with
    | nil => exact fun _ h1 h2 => ⟨by simp, h1, h2⟩
    | cons b _ ih =>
      intro s h1 h2; have hlen : (s.1 ++ [b]).length = s.1.length + 1 := by simp
      dsimp only [List.foldl, winStep]; rw [hlen]; split_ifs with hk
      · have ⟨hf, h1', h2'⟩ := ih ([], s.2 ++ [s.1 ++ [b]]) (by dsimp; omega) (fun w hw => by
          rcases List.mem_append.mp hw with hw | hw
          · exact h2 w hw
          · rw [List.mem_singleton.mp hw, hlen]; omega)
        exact ⟨by simpa using hf, h1', h2'⟩
      · have ⟨hf, h1', h2'⟩ := ih (s.1 ++ [b], s.2) (by rw [hlen]; omega) h2
        exact ⟨by simpa using hf, h1', h2'⟩
  have ⟨hf, h1, h2⟩ := go bs ([], []) (by dsimp; omega) (by simp)
  exact ⟨by simpa using hf, h1, h2⟩
theorem windows_flatten {α : Type*} (k : ℕ) (bs : List α) : (windows k bs).flatten = bs := by
  have h := (winFold_inv k bs).1; unfold windows; dsimp only
  cases h1 : (bs.foldl (winStep k) ([], [])).1 <;> (rw [h1] at h; simpa using h)
theorem windows_size {α : Type*} (k : ℕ) (bs : List α) :
    ∀ w ∈ windows k bs, 0 < w.length ∧ w.length ≤ max k 1 := by
  have ⟨_, h1, h2⟩ := winFold_inv k bs; unfold windows; dsimp only
  cases he : (bs.foldl (winStep k) ([], [])).1 with
  | nil => intro w hw; simp at hw; have := h2 w hw; omega
  | cons _ _ =>
    intro w hw; simp at hw; rcases hw with hw | rfl
    · have := h2 w hw; omega
    · rw [he] at h1; simp only [List.length_cons] at h1 ⊢; omega
theorem windows_full {α : Type*} (k : ℕ) (bs : List α) :
    ∀ w ∈ (windows k bs).dropLast, w.length = max k 1 := by
  have h2 := (winFold_inv k bs).2.2; unfold windows; dsimp only
  cases (bs.foldl (winStep k) ([], [])).1 with
  | nil => intro w hw; simp at hw; exact h2 w (List.mem_of_mem_dropLast hw)
  | cons _ _ => intro w hw; exact h2 w (by simpa using hw)

/-- `train/transformer_trainer/trainer.rs`, `TransformerTrainer`: gradient buffer, count, used. -/
structure AccState (ι : Type*) where
  sum : ι → ℝ
  count : ℕ
  used : List (ι → ℝ)
/-- `train/transformer_trainer/trainer.rs`, `train_batch`, `compute_batch_gradients`,
`clip_and_step`, `scale_clip_and_step`. Zeros when `count = 0`, adds `g`, scales by `1 / count'`
on reaching `k`. Note: `g` is what `compute_batch_gradients` leaves, the sum of the gradients of
the items in the batch; this file says nothing about a mean over items. -/
noncomputable def accStep {ι : Type*} (k : ℕ) (s : AccState ι) (g : ι → ℝ) : AccState ι :=
  let sum' := (if s.count = 0 then 0 else s.sum) + g; let count' := s.count + 1
  if k ≤ count' then ⟨sum', 0, s.used ++ [(count' : ℝ)⁻¹ • sum']⟩ else ⟨sum', count', s.used⟩
/-- `train/transformer_trainer/trainer.rs`, `train_epoch_with_callback` (without `max_steps`):
folds `accStep` from prior gradient buffer `left`, then flushes if `0 < count`. -/
noncomputable def accEpoch {ι : Type*} (k : ℕ) (left : ι → ℝ) (gs : List (ι → ℝ)) :
    List (ι → ℝ) :=
  let s := gs.foldl (accStep k) ⟨left, 0, []⟩
  if 0 < s.count then s.used ++ [(s.count : ℝ)⁻¹ • s.sum] else s.used
/-- `train/transformer_trainer/trainer.rs`, `scale_clip_and_step`: mean of a window's gradients. -/
noncomputable def windowMean {ι : Type*} (w : List (ι → ℝ)) : ι → ℝ := (w.length : ℝ)⁻¹ • w.sum
theorem accEpoch_eq_mean {ι : Type*} (k : ℕ) (left : ι → ℝ) (gs : List (ι → ℝ)) :
    accEpoch k left gs = (windows k gs).map windowMean := by
  have go : ∀ (l : List (ι → ℝ)) (a : AccState ι) (w : List (ι → ℝ) × List (List (ι → ℝ))),
      a.count = w.1.length → (if a.count = 0 then 0 else a.sum) = w.1.sum →
      a.used = w.2.map windowMean →
      let a' := l.foldl (accStep k) a; let w' := l.foldl (winStep k) w
      a'.count = w'.1.length ∧ (if a'.count = 0 then 0 else a'.sum) = w'.1.sum ∧
      a'.used = w'.2.map windowMean := by
    intro l; induction l with
    | nil => exact fun _ _ hc hs hu => ⟨hc, hs, hu⟩
    | cons g _ ih =>
      intro a w hc hs hu; have hlen : (w.1 ++ [g]).length = a.count + 1 := by simp [hc]
      dsimp only [List.foldl, accStep, winStep]; rw [hlen]; by_cases hk : k ≤ a.count + 1
      · rw [if_pos hk, if_pos hk]
        exact ih _ _ rfl (by simp) (by rw [hs, ← hlen]; simp [hu, windowMean])
      · rw [if_neg hk, if_neg hk]; exact ih _ _ hlen.symm (by simp [hs]) hu
  have ⟨hc, hs, hu⟩ := go gs ⟨left, 0, []⟩ ([], []) rfl (by simp) rfl
  unfold accEpoch windows; dsimp only
  cases h1 : (gs.foldl (winStep k) ([], [])).1 with
  | nil => rw [h1] at hc; simp [hc, hu]
  | cons _ _ =>
    rw [h1] at hc hs
    have hpos : 0 < (gs.foldl (accStep k) ⟨left, 0, []⟩).count := by rw [hc]; exact Nat.succ_pos _
    rw [if_neg (Nat.ne_of_gt hpos)] at hs; rw [if_pos hpos, hu, hc, hs]; simp [windowMean]
example : accEpoch 2 (fun _ : Unit => (99 : ℝ)) [fun _ => 1, fun _ => 3, fun _ => 5] =
    [fun _ => 2, fun _ => 5] := by
  rw [accEpoch_eq_mean]
  change [windowMean [fun _ : Unit => (1 : ℝ), fun _ => 3], windowMean [fun _ => 5]] = _
  congr 1
  · funext _; unfold windowMean; simp; norm_num
  · congr 1; funext _; unfold windowMean; simp
/-- Pre-repair `train/transformer_trainer/trainer.rs`, `clip_and_step`: unscaled window sum. -/
def oldWindowGrad {ι : Type*} (w : List (ι → ℝ)) : ι → ℝ := w.sum
theorem oldWindowGrad_wrong : oldWindowGrad [(fun _ : Unit => (1 : ℝ)), fun _ => 1] ≠
    windowMean [(fun _ : Unit => (1 : ℝ)), fun _ => 1] := by
  intro h; have h0 := congrFun h (); unfold oldWindowGrad windowMean at h0; simp at h0
/-- Pre-repair `train/transformer_trainer/trainer.rs`, `train_epoch_with_callback`: no flush. -/
def oldWindows {α : Type*} (k : ℕ) (bs : List α) : List (List α) :=
  (bs.foldl (winStep k) ([], [])).2
theorem oldWindows_drops : (oldWindows 2 [1, 2, 3]).flatten ≠ [1, 2, 3] := by decide

/-! ## 3. Embedding lookup backward -/

/-- `transformer/embedding.rs`, `Embedding::forward` (and `LearnedPositionEmbedding::forward`
with clamped positions as tokens): row `tok s` when `tok s < V`, else `0`. -/
def embedF (V h : ℕ) {n : ℕ} (tok : Fin n → ℕ) (W : Fin V × Fin h → ℝ) : Fin n × Fin h → ℝ :=
  fun p => if hv : tok p.1 < V then W (⟨tok p.1, hv⟩, p.2) else 0
/-- `transformer/embedding.rs`, `GatherBackward::backward`. Serves both `Embedding::forward` and
`LearnedPositionEmbedding::forward` (with clamped positions as tokens). -/
def embedBwd (V h : ℕ) {n : ℕ} (tok : Fin n → ℕ) (g : Fin n × Fin h → ℝ) : Fin V × Fin h → ℝ :=
  fun q => ∑ s : Fin n, if tok s = (q.1 : ℕ) then g (s, q.2) else 0
theorem embed_rightBackward (V h : ℕ) {n : ℕ} (tok : Fin n → ℕ) (x : Fin V × Fin h → ℝ) :
    RightBackward (embedF V h tok) (embedBwd V h tok) x := by
  intro g
  suffices (fun y => ∑ i : Fin n × Fin h, g i * embedF V h tok y i) =
      ⇑(asMap (embedBwd V h tok g)) by rw [this]; exact (asMap (embedBwd V h tok g)).hasFDerivAt
  funext y
  calc ∑ i : Fin n × Fin h, g i * embedF V h tok y i
      = ∑ d : Fin h, ∑ s : Fin n, g (s, d) * embedF V h tok y (s, d) :=
        Fintype.sum_prod_type_right _
    _ = ∑ d : Fin h, ∑ s : Fin n, ∑ r : Fin V, if tok s = r then g (s, d) * y (r, d) else 0 := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun s _ => ?_
        unfold embedF; dsimp only; split_ifs with hv
        · have heq : ∀ r : Fin V, (tok s = (r : ℕ)) ↔ (⟨tok s, hv⟩ = r) :=
            fun _ => ⟨fun hr => Fin.ext hr, fun hr => congrArg Fin.val hr⟩
          simp_rw [heq]; simp
        · rw [mul_zero]; symm
          exact Finset.sum_eq_zero fun r _ => if_neg (fun hr => hv (by rw [hr]; exact r.isLt))
    _ = ∑ d : Fin h, ∑ r : Fin V, ∑ s : Fin n, if tok s = r then g (s, d) * y (r, d) else 0 :=
        Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ d : Fin h, ∑ r : Fin V, embedBwd V h tok g (r, d) * y (r, d) := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_
        unfold embedBwd; dsimp only; rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun _ _ => by split_ifs <;> ring
    _ = ∑ q : Fin V × Fin h, embedBwd V h tok g q * y q :=
        (Fintype.sum_prod_type_right fun q => embedBwd V h tok g q * y q).symm
    _ = asMap (embedBwd V h tok g) y := by unfold asMap; simp
theorem embed_repeat_adds (V h n : ℕ) (r : Fin V) (d : Fin h) (g : Fin n × Fin h → ℝ) :
    embedBwd V h (fun _ : Fin n => (r : ℕ)) g (r, d) = ∑ s : Fin n, g (s, d) := by simp [embedBwd]
theorem embed_no_grad_wrong :
    ¬ RightBackward (embedF 2 1 (fun _ : Fin 1 => 0)) (fun _ _ => 0) (fun _ => 0) := by
  intro h; have hgood := embed_rightBackward 2 1 (fun _ : Fin 1 => 0) (fun _ => 0)
  have hval := congrArg (fun L => L (fun _ => 1)) ((h (fun _ => 1)).unique (hgood (fun _ => 1)))
  simp [asMap, embedBwd, Fintype.sum_prod_type, Fin.sum_univ_two] at hval

/-! ## 4. Decoupled weight decay -/

/-- `optim/adamw.rs`, `AdamW::step_refs`. One element update for a weight with gradient `g`
(weights without gradients are untouched), prior moments `m`, `v` (`0` initially), step `t`. -/
noncomputable def adamwStep (lr lam b1 b2 eps : ℝ) (t : ℕ) (θ g m v : ℝ) : ℝ :=
  (1 - lr * lam) * θ - (b1 * m + (1 - b1) * g) /
    (Real.sqrt (b2 * v + (1 - b2) * g * g) + eps) *
    (lr * (Real.sqrt (1 - b2 ^ (t + 1)) / (1 - b1 ^ (t + 1))))
theorem adamw_decay_diff (lr l1 l2 b1 b2 eps : ℝ) (t : ℕ) (θ g m v : ℝ) :
    adamwStep lr l1 b1 b2 eps t θ g m v - adamwStep lr l2 b1 b2 eps t θ g m v =
    lr * (l2 - l1) * θ := by unfold adamwStep; ring
/-- Hypotheses: `lr ≠ 0` (at `lr = 0` decay vanishes), `θ ≠ 0` (zero weights are unaffected by
decay), `l1 ≠ l2` (equal decay settings give identical updates). -/
theorem adamw_decay_matters (lr l1 l2 b1 b2 eps : ℝ) (t : ℕ) (θ g m v : ℝ) :
    lr ≠ 0 → θ ≠ 0 → l1 ≠ l2 →
    adamwStep lr l1 b1 b2 eps t θ g m v ≠ adamwStep lr l2 b1 b2 eps t θ g m v := by
  intro hlr hθ hlam heq; have hdiff := adamw_decay_diff lr l1 l2 b1 b2 eps t θ g m v
  rw [heq, sub_self] at hdiff
  exact mul_ne_zero (mul_ne_zero hlr (sub_ne_zero.mpr hlam.symm)) hθ hdiff.symm
example : adamwStep 1 0 0 0 1 0 2 1 0 0 ≠ adamwStep 1 1 0 0 1 0 2 1 0 0 :=
  adamw_decay_matters 1 0 1 0 0 1 0 2 1 0 0 (by norm_num) (by norm_num) (by norm_num)
/-- With `warmupLr lr W (n + 1)` from `clip_and_step`, no warm-up `W` hides weight decay.
Hypotheses: `0 < lr` (positive base rate; at `lr = 0` warm-up is `0` and decay vanishes;
`AdamW::new` checks `lr > 0` with `debug_assert` only, so default release builds and `with_lr`
do not check it), `θ ≠ 0` (zero weights are unaffected), `l1 ≠ l2` (distinct decay settings). -/
theorem trainer_decay_matters (lr l1 l2 b1 b2 eps : ℝ) (W n t : ℕ) (θ g m v : ℝ) :
    0 < lr → θ ≠ 0 → l1 ≠ l2 →
    adamwStep (warmupLr lr W (n + 1)) l1 b1 b2 eps t θ g m v ≠
    adamwStep (warmupLr lr W (n + 1)) l2 b1 b2 eps t θ g m v :=
  fun hlr hθ hlam => adamw_decay_matters _ l1 l2 b1 b2 eps t θ g m v
    (ne_of_gt (warmupLr_step_pos lr W n hlr)) hθ hlam
example : adamwStep (warmupLr 1 4 1) 0 0 0 1 0 2 1 0 0 ≠
    adamwStep (warmupLr 1 4 1) 1 0 0 1 0 2 1 0 0 :=
  trainer_decay_matters 1 0 1 0 0 1 4 0 0 2 1 0 0 (by norm_num) (by norm_num) (by norm_num)

end ProvableContracts.Autograd
