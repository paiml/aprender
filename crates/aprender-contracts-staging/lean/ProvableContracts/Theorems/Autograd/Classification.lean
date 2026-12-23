import ProvableContracts.Defs.Autograd
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

namespace ProvableContracts.Autograd
open Finset

private lemma rb_affine {ι κ : Type*} [Fintype ι] [Fintype κ]
    {F : (ι → ℝ) → κ → ℝ} {bwd : (κ → ℝ) → ι → ℝ} (x : ι → ℝ)
    (h : ∀ g : κ → ℝ, ∃ c : ℝ, ∀ y : ι → ℝ, ∑ i, g i * F y i = c + ∑ j, bwd g j * y j) :
    RightBackward F bwd x := by
  intro g; obtain ⟨c, hc⟩ := h g
  have hf : (fun y => ∑ i, g i * F y i) = fun y => c + asMap (bwd g) y := by
    funext y; simp [asMap, hc y]
  rw [hf]
  simpa only [zero_add] using HasFDerivAt.add (hasFDerivAt_const c x) (asMap (bwd g)).hasFDerivAt

private lemma rb_zero_ne {ι κ : Type*} [Fintype ι] [Fintype κ] {F : (ι → ℝ) → κ → ℝ}
    {bwd : (κ → ℝ) → ι → ℝ} {x : ι → ℝ} (hr : RightBackward F bwd x) (g : κ → ℝ) (v : ι → ℝ)
    (hne : ∑ j, bwd g j * v j ≠ 0) : ¬ RightBackward F (fun _ => 0) x := by
  intro h0; have hv := congrArg (fun f => f v) ((hr g).unique (h0 g))
  simp [asMap] at hv; exact hne hv

/-! ## (1) Pooling (`classification.rs`) -/
section Pooling
variable {T h : ℕ}
noncomputable def meanPool (L : ℕ) (x : Fin T × Fin h → ℝ) (j : Fin h) : ℝ :=
  (∑ p : Fin T, if p.val < L then x (p, j) else 0) * (1 / (L : ℝ))
noncomputable def meanPoolBwd (L : ℕ) (g : Fin h → ℝ) (pj : Fin T × Fin h) : ℝ :=
  if pj.1.val < L then g pj.2 * (1 / (L : ℝ)) else 0
/-- `classification.rs` (`ClassificationHead::mean_pool`, `PoolBackward::backward`).
    `0 < L`: nonempty mask; `L = 0` computes `0 * (1/0) = 0 * inf = NaN` in every pooled component
    and backward writes only zeros (excluded: `1/0 = 0` in `ℝ` hides NaN). `L ≤ T`: `L > T`
    panics on the Rust slice index. -/
theorem meanPool_rightBackward {L : ℕ} (_ : 0 < L) (_ : L ≤ T) (x : Fin T × Fin h → ℝ) :
    RightBackward (meanPool L) (meanPoolBwd L) x := by
  refine rb_affine x fun g => ⟨0, fun y => ?_⟩
  rw [zero_add, Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [meanPool, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun p _ => by simp only [meanPoolBwd]; split_ifs <;> ring
example : RightBackward (meanPool (T := 3) (h := 2) 2) (meanPoolBwd 2) (fun _ => 1) :=
  meanPool_rightBackward (T := 3) (L := 2) (by omega) (by omega) _

def tokenPool (k : Fin T) (x : Fin T × Fin h → ℝ) (j : Fin h) : ℝ := x (k, j)
def tokenPoolBwd (k : Fin T) (g : Fin h → ℝ) (pj : Fin T × Fin h) : ℝ :=
  if pj.1 = k then g pj.2 else 0
/-- `classification.rs` (`PoolBackward::backward`, `PoolKind::Token`).
    `k : Fin T`: position in bounds (`k < T`); out-of-bounds offset panics on slice indexing. -/
theorem tokenPool_rightBackward (k : Fin T) (x : Fin T × Fin h → ℝ) :
    RightBackward (tokenPool k) (tokenPoolBwd k) x := by
  refine rb_affine x fun g => ⟨0, fun y => ?_⟩
  rw [zero_add, Fintype.sum_prod_type, Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => by simp [tokenPool, tokenPoolBwd, ite_mul]
example : RightBackward (tokenPool (T := 3) (h := 2) 1) (tokenPoolBwd 1) (fun _ => 1) :=
  tokenPool_rightBackward 1 _

/-- `classification.rs` (`ClassificationHead::cls_pool`, `PoolBackward::backward`).
    Position `0`; `hT : 0 < T` nonempty buffer (`T = 0` panics in `slice[..h]`, `h > 0`). -/
theorem clsPool_rightBackward (hT : 0 < T) (x : Fin T × Fin h → ℝ) :
    RightBackward (tokenPool ⟨0, hT⟩) (tokenPoolBwd ⟨0, hT⟩) x := tokenPool_rightBackward ⟨0, hT⟩ x
example : RightBackward (tokenPool (T := 3) (h := 2) ⟨0, by omega⟩)
    (tokenPoolBwd ⟨0, by omega⟩) (fun _ => 1) := clsPool_rightBackward (T := 3) (by omega) _

/-- `classification.rs` (`ClassificationHead::last_token_pool`, `PoolBackward::backward`).
    Position `L - 1` (not `T - 1`, buffer may be padded). `hL : 0 < L` prevents `L - 1` underflow
    panic at `L = 0`; `hLT : L ≤ T` prevents slice out-of-bounds panic. -/
theorem lastTokenPool_rightBackward {L : ℕ} (hL : 0 < L) (hLT : L ≤ T) (x : Fin T × Fin h → ℝ) :
    RightBackward (tokenPool ⟨L - 1, Nat.sub_one_lt_of_le hL hLT⟩)
      (tokenPoolBwd ⟨L - 1, Nat.sub_one_lt_of_le hL hLT⟩) x :=
  tokenPool_rightBackward ⟨L - 1, Nat.sub_one_lt_of_le hL hLT⟩ x
example : RightBackward (tokenPool (T := 4) (h := 2) ⟨2 - 1, by omega⟩)
    (tokenPoolBwd ⟨2 - 1, by omega⟩) (fun _ => 1) :=
  lastTokenPool_rightBackward (T := 4) (L := 2) (by omega) (by omega) _

/-- `classification.rs` (`mean_pool`, pre-fix defect without `attach_pool_backward`):
    for all shapes and inputs with `hh : 0 < h`, `hL : 0 < L`, `hLT : L ≤ T`, zero backward is
    not `RightBackward`. (`h = 0` makes the space 0-dim so every backward is 0; `L = 0` gives
    NaN in f32; `L > T` panics on slice index.) -/
theorem meanPool_zeroBwd_not_rightBackward {L : ℕ} (hh : 0 < h) (hL : 0 < L) (hLT : L ≤ T)
    (x : Fin T × Fin h → ℝ) : ¬ RightBackward (meanPool L) (fun _ => 0) x := by
  let a : Fin T × Fin h := (⟨0, by omega⟩, ⟨0, hh⟩)
  refine rb_zero_ne (meanPool_rightBackward hL hLT x) (fun _ => 1)
    (fun pj => if pj = a then 1 else 0) ?_
  rw [Finset.sum_eq_single a]
  · unfold meanPoolBwd; dsimp only [a]; rw [if_pos hL, if_pos rfl, one_mul, mul_one]
    exact div_ne_zero one_ne_zero (Nat.cast_ne_zero.mpr (by omega))
  · intro b _ hba; simp [hba]
  · intro ha; exact absurd (Finset.mem_univ a) ha
example : ¬ RightBackward (meanPool (T := 3) (h := 2) 2) (fun _ => 0) (fun _ => 1) :=
  meanPool_zeroBwd_not_rightBackward (T := 3) (h := 2) (L := 2)
    (by omega) (by omega) (by omega) _

/-- `classification.rs` (`cls_pool`, `last_token_pool`, pre-fix defect without
    `attach_pool_backward`): for all shapes and inputs with `hh : 0 < h` and `k : Fin T`,
    zero backward is not `RightBackward`. (`h = 0` is 0-dim; out-of-bounds `k` panics.) -/
theorem tokenPool_zeroBwd_not_rightBackward (hh : 0 < h) (k : Fin T) (x : Fin T × Fin h → ℝ) :
    ¬ RightBackward (tokenPool k) (fun _ => 0) x := by
  let a : Fin T × Fin h := (k, ⟨0, hh⟩)
  refine rb_zero_ne (tokenPool_rightBackward k x) (fun _ => 1)
    (fun pj => if pj = a then 1 else 0) ?_
  rw [Finset.sum_eq_single a]
  · unfold tokenPoolBwd; dsimp only [a]; rw [if_pos rfl, if_pos rfl, mul_one]; exact one_ne_zero
  · intro b _ hba; simp [hba]
  · intro ha; exact absurd (Finset.mem_univ a) ha
example : ¬ RightBackward (tokenPool (T := 3) (h := 2) 1) (fun _ => 0) (fun _ => 1) :=
  tokenPool_zeroBwd_not_rightBackward (T := 3) (h := 2) (by omega) 1 _
end Pooling

/-! ## (2) Bias and Gradient Accumulation (`training.rs`) -/
section Bias
variable {B C : ℕ}
def clfBiasLogits (z : Fin B → Fin C → ℝ) (bias : Fin C → ℝ) (bc : Fin B × Fin C) : ℝ :=
  z bc.1 bc.2 + bias bc.2
def clfBiasBwd (g : Fin B × Fin C → ℝ) (c : Fin C) : ℝ := ∑ b : Fin B, g (b, c)
/-- `training.rs` (`forward_backward_single`, `train_batch`), `classification.rs`
    (`ClassificationHead::forward_with_pooling`, `add`, `B = 1`): `bias ↦ (b,c) ↦ z b c + bias c`
    has backward `g ↦ c ↦ ∑ b, g (b, c)`. (No hypotheses.) -/
theorem clfBias_rightBackward (z : Fin B → Fin C → ℝ) (bias : Fin C → ℝ) :
    RightBackward (clfBiasLogits z) clfBiasBwd bias := by
  refine rb_affine bias fun g => ⟨∑ bc, g bc * z bc.1 bc.2, fun y => ?_⟩
  simp only [clfBiasLogits, mul_add, Finset.sum_add_distrib]
  congr 1; rw [Fintype.sum_prod_type, Finset.sum_comm]
  exact Finset.sum_congr rfl fun c _ => by simp only [clfBiasBwd, Finset.sum_mul]

def clfAccumGrad (acc : Option (Fin C → ℝ)) (g : Fin C → ℝ) : Option (Fin C → ℝ) :=
  match acc with | none => some g | some e => some fun c => e c + g c
def clfScaleGrad (s : ℝ) (acc : Option (Fin C → ℝ)) : Option (Fin C → ℝ) :=
  acc.map fun e c => s * e c
def clfAccumBatch (gs : Fin B → Fin C → ℝ) : Option (Fin C → ℝ) :=
  ((List.finRange B).map gs).foldl clfAccumGrad none
private lemma clfAccum_foldl (e : Fin C → ℝ) (l : List (Fin C → ℝ)) :
    l.foldl clfAccumGrad (some e) = some fun c => e c + (l.map (· c)).sum := by
  induction l generalizing e with
  | nil => simp
  | cons _ _ ih => simp [clfAccumGrad, ih, add_assoc]

/-- `training.rs` (`forward_backward_single`, `bias.accumulate_grad`, `scale_all_gradients`).
    `hB : 0 < B` nonempty batch; at `B = 0`, folding from `none` yields `none` (not `some 0`),
    and `train_batch`/`apply_accumulated_gradients` return early (avoiding `1 / 0 = inf`). -/
theorem clfAccumBatch_sum_mean (hB : 0 < B) (gs : Fin B → Fin C → ℝ) :
    clfAccumBatch gs = some (fun c => ∑ b : Fin B, gs b c) ∧
    clfScaleGrad (1 / (B : ℝ)) (clfAccumBatch gs) =
      some (fun c => (∑ b : Fin B, gs b c) / (B : ℝ)) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : B ≠ 0)
  have hsum : clfAccumBatch gs = some fun c => ∑ b : Fin (n + 1), gs b c := by
    simp [clfAccumBatch, List.finRange_succ, clfAccumGrad, clfAccum_foldl, Fin.sum_univ_def,
      Function.comp_def]
  exact ⟨hsum, by rw [hsum]; simp only [clfScaleGrad, Option.map_some]; congr 1; funext c; ring⟩
example :
    let gs : Fin 2 → Fin 2 → ℝ := fun b c => (b.val + c.val : ℝ)
    clfAccumBatch gs = some (fun c => ∑ b : Fin 2, gs b c) ∧
    clfScaleGrad (1 / (2 : ℝ)) (clfAccumBatch gs) =
      some (fun c => (∑ b : Fin 2, gs b c) / (2 : ℝ)) :=
  clfAccumBatch_sum_mean (B := 2) (by omega) _
end Bias

/-! ## (3) Resume (`classify_trainer.rs`, `warmup_cosine_decay.rs`, `adamw.rs`) -/
noncomputable def cosineLR (peak lrMin : ℝ) (warm total step : ℕ) : ℝ :=
  if step < warm then if warm = 0 then peak else peak * ((step : ℝ) / (warm : ℝ))
  else if total - warm = 0 then lrMin else if total - warm ≤ step - warm then lrMin
  else lrMin + (peak - lrMin) *
    (1 / 2 * (1 + Real.cos (Real.pi * (((step - warm : ℕ) : ℝ) / ((total - warm : ℕ) : ℝ)))))

section Resume
variable {M α : Type*} (b : M → ℝ → List α → M) (ch : List α → List (List α))
  (sh : ℕ → List α → List α)
def clfRunBatches (lr : ℕ → ℝ) (m : M) (step : ℕ) (cs : List (List α)) : M × ℕ :=
  cs.foldl (fun ms c => (b ms.1 (lr ms.2) c, ms.2 + 1)) (m, step)
def clfRunEpochs (lr : ℕ → ℝ) : M × List α × ℕ → ℕ → ℕ → M × List α × ℕ
  | st, _, 0 => st
  | st, s, k + 1 =>
    let r := clfRunBatches b lr st.1 st.2.2 (ch (sh s st.2.1))
    clfRunEpochs lr (r.1, sh s st.2.1, r.2) (s + 1) k
def clfReplayShuffles : List α → ℕ → ℕ → List α
  | ord, _, 0 => ord
  | ord, s, k + 1 => clfReplayShuffles (sh s ord) (s + 1) k
private lemma clfRunBatches_snd (lr : ℕ → ℝ) (m : M) (step : ℕ) (cs : List (List α)) :
    (clfRunBatches b lr m step cs).2 = step + cs.length := by
  unfold clfRunBatches; induction cs generalizing m step with
  | nil => simp
  | cons _ _ ih => simp only [List.foldl_cons, List.length_cons, ih]; omega
private lemma clfRunEpochs_add (lr : ℕ → ℝ) : ∀ st s a c,
    clfRunEpochs b ch sh lr st s (a + c) =
      clfRunEpochs b ch sh lr (clfRunEpochs b ch sh lr st s a) (s + a) c
  | _, _, 0, _ => by simp [clfRunEpochs]
  | _, s, a + 1, c => by
    rw [Nat.succ_add]; simp only [clfRunEpochs]
    rw [clfRunEpochs_add lr _ (s + 1) a c, show s + 1 + a = s + (a + 1) by omega]
private lemma clfRunEpochs_inv (lr : ℕ → ℝ) (n L : ℕ)
    (hsh : ∀ k l, (sh k l).length = l.length) (hch : ∀ l, l.length = L → (ch l).length = n) :
    ∀ m ord step s k, ord.length = L →
      (clfRunEpochs b ch sh lr (m, ord, step) s k).2.1 = clfReplayShuffles sh ord s k ∧
      (clfRunEpochs b ch sh lr (m, ord, step) s k).2.2 = step + k * n
  | _, _, _, _, 0, _ => ⟨rfl, by simp [clfRunEpochs]⟩
  | m, ord, step, s, k + 1, hL => by
    have hL' : (sh s ord).length = L := by rw [hsh, hL]
    let r := clfRunBatches b lr m step (ch (sh s ord))
    have ⟨ho, hs⟩ := clfRunEpochs_inv lr n L hsh hch r.1 (sh s ord) r.2 (s + 1) k hL'
    dsimp only [r] at hs
    exact ⟨ho, by simp only [clfRunEpochs]; rw [hs, clfRunBatches_snd, hch _ hL']; ring⟩

/-- `classify_trainer.rs` (`train`, `prepare_schedule`, `remember_base_lr`,
    `replay_resume_shuffles`, `train_epoch`, `shuffle_training_data`,
    `resume_from_apr_checkpoint`), `warmup_cosine_decay.rs` (`get_lr`), `adamw.rs` (`AdamW`).
    Saves model+optimizer state and epoch `e - 1`; rebuilds order (`0..e-1` shuffles), step
    (`e * n`), and peak LR (not in `TrainingConfig`: read from the fresh optimizer's learning rate
    and cached by `remember_base_lr` on first use). Takes the restored model (weights and
    optimizer state) as exactly the saved one; section (3b) says when the moment restore loop
    gives that (at most 256 moment buffers, no gap, empty tail). `hpeak`: same peak LR (else §4);
    `he1 : 1 ≤ e` finished epoch (`e=0` has none); `heE : e ≤ E` (`e>E` runs 0); `hshuf`/`hchunks`:
    length/count (`chunks(0)` panics). NOT COVERED: `best_val_loss`, `best_epoch`,
    `epochs_without_improvement` (early stopping patience) restart from scratch, so early stopping
    must not fire; same config and corpus in same ORDER (`compute_data_hash` sorts, so reordered
    corpus passes check but splits differently); `restore_train_order`; GPU/NF4 optimizer paths;
    GPU transformer block weights and their optimizer; distributed coordinator; `f32` cast of step
    count and epoch. -/
theorem clfResume_eq_uninterrupted (m0 : M) (order0 : List α) (peak1 peak2 lrMin : ℝ)
    (warm total n E e : ℕ) (hpeak : peak1 = peak2) (he1 : 1 ≤ e) (heE : e ≤ E)
    (hshuf : ∀ k l, (sh k l).length = l.length)
    (hchunks : ∀ l, l.length = order0.length → (ch l).length = n) :
    clfRunEpochs b ch sh (cosineLR peak2 lrMin warm total)
      ((clfRunEpochs b ch sh (cosineLR peak1 lrMin warm total) (m0, order0, 0) 0 e).1,
       clfReplayShuffles sh order0 0 (e - 1 + 1), (e - 1 + 1) * n)
      (e - 1 + 1) (E - (e - 1 + 1)) =
    clfRunEpochs b ch sh (cosineLR peak1 lrMin warm total) (m0, order0, 0) 0 E := by
  subst hpeak; rw [show e - 1 + 1 = e by omega]
  set lr := cosineLR peak1 lrMin warm total
  obtain ⟨ho, hs⟩ := clfRunEpochs_inv b ch sh lr n order0.length hshuf hchunks m0 order0 0 0 e rfl
  rw [Nat.zero_add] at hs
  have hreb : ((clfRunEpochs b ch sh lr (m0, order0, 0) 0 e).1,
      clfReplayShuffles sh order0 0 e, e * n) = clfRunEpochs b ch sh lr (m0, order0, 0) 0 e :=
    Prod.ext rfl (Prod.ext ho.symm hs.symm)
  have hadd := clfRunEpochs_add b ch sh lr (m0, order0, 0) 0 e (E - e)
  rw [Nat.zero_add, show e + (E - e) = E by omega] at hadd; rw [hreb, ← hadd]
end Resume
example :
    let f : ℝ → ℝ → List ℕ → ℝ := fun m r _ => m + r
    let sv := (clfRunEpochs f (fun x => [x]) (fun _ x => x) (cosineLR 1 0 1 4) (0, [1], 0) 0 2).1
    clfRunEpochs f (fun x => [x]) (fun _ x => x) (cosineLR 1 0 1 4)
      (sv, clfReplayShuffles (fun _ x => x) [1] 0 2, 2 * 1) 2 2 =
    clfRunEpochs f (fun x => [x]) (fun _ x => x) (cosineLR 1 0 1 4) (0, [1], 0) 0 4 :=
  clfResume_eq_uninterrupted (fun m r _ => m + r) (fun x => [x]) (fun _ x => x) 0 [1]
    1 1 0 1 4 1 4 2 rfl (by omega) (by omega) (fun _ _ => rfl) (fun _ _ => rfl)

/-! ## (3b) Moment Restore Loop (`classify_trainer.rs`, `adamw.rs`) -/
def clfRestoreLoop {X : Type*} (init s : ℕ → Option X) : ℕ → ℕ → ℕ → Option X
  | _, 0, j => init j
  | i, r + 1, j => match s i with
    | none => init j
    | some x => if j = i then some x else clfRestoreLoop init s (i + 1) r j
def clfRestoreMoments {X : Type*} (init s : ℕ → Option X) : ℕ → Option X :=
  clfRestoreLoop init s 0 256
private lemma clfRestore_init {X : Type*} (init s : ℕ → Option X) :
    ∀ i r j, (i + r ≤ j ∨ ∃ g, i ≤ g ∧ g < i + r ∧ g ≤ j ∧ s g = none) →
      clfRestoreLoop init s i r j = init j
  | _, 0, _, _ => rfl
  | i, r + 1, j, h => by
    cases hi : s i with
    | none => simp [clfRestoreLoop, hi]
    | some _ =>
      simp only [clfRestoreLoop, hi]
      have hne : j ≠ i := by
        intro hji; rcases h with h | ⟨g, hg1, _, hg3, hsg⟩
        · omega
        · have hgi : g = i := by omega
          rw [hgi] at hsg; simp [hsg] at hi
      rw [if_neg hne]
      refine clfRestore_init init s (i + 1) r j (h.imp (fun h' => by omega) ?_)
      rintro ⟨g, hg1, hg2, hg3, hsg⟩
      have hgi : g ≠ i := by intro heq; rw [heq] at hsg; simp [hsg] at hi
      exact ⟨g, by omega, by omega, hg3, hsg⟩
private lemma clfRestore_eq {X : Type*} (init s : ℕ → Option X) :
    ∀ i r j, i ≤ j → j < i + r → (∀ m, i ≤ m → m ≤ j → (s m).isSome) →
      clfRestoreLoop init s i r j = s j
  | _, 0, _, h1, h2, _ => by omega
  | i, r + 1, j, h1, h2, hall => by
    have hsi := hall i le_rfl h1
    cases hi : s i with
    | none => simp [hi] at hsi
    | some _ =>
      simp only [clfRestoreLoop, hi]
      by_cases hji : j = i
      · subst hji; simp [hi]
      · rw [if_neg hji]
        exact clfRestore_eq init s (i + 1) r j (by omega) (by omega) fun m hm1 hm2 =>
          hall m (by omega) hm2

/-- `classify_trainer.rs` (`resume_from_apr_checkpoint`), `adamw.rs` (`set_first_moment`,
    `set_second_moment`). The loop does not clear `optimizer.m`/`v`; it overwrites indices until
    the first missing pair. `hk : k ≤ 256` bounds buffers; `hpre` requires prefix `0..k-1`;
    `hinit` requires `init j = none` for `k ≤ j` (a reused trainer keeps stale moments there). -/
theorem clfRestoreMoments_prefix {X : Type*} {init saved : ℕ → Option X} {k : ℕ}
    (hk : k ≤ 256) (hpre : ∀ i, (saved i).isSome ↔ i < k)
    (hinit : ∀ j, k ≤ j → init j = none) :
    clfRestoreMoments init saved = saved := by
  funext j; by_cases hjk : j < k
  · exact clfRestore_eq init saved 0 256 j (by omega) (by omega) fun m _ hm =>
      (hpre m).mpr (by omega)
  · have hsn : saved j = none := by
      cases h : saved j with
      | none => rfl
      | some _ => exact absurd ((hpre j).mp (by simp [h])) hjk
    by_cases hj256 : j < 256
    · rw [clfRestoreMoments,
        clfRestore_init init saved 0 256 j (Or.inr ⟨j, by omega, by omega, le_rfl, hsn⟩),
        hinit j (by omega), hsn]
    · rw [clfRestoreMoments, clfRestore_init init saved 0 256 j (Or.inl (by omega)),
        hinit j (by omega), hsn]
example : clfRestoreMoments (fun i : ℕ => if i < 2 then some (9 : ℕ) else none)
    (fun i : ℕ => if i < 3 then some i else none) =
    fun i => if i < 3 then some i else none :=
  clfRestoreMoments_prefix (k := 3) (by omega) (fun _ => by split_ifs with h <;> simp [h])
    (fun j hj => by rw [if_neg (by omega)])

/-- `classify_trainer.rs` (`resume_from_apr_checkpoint`). Gap loss: any `hgj : g < j` with
    `hg : g < 256` and `hnone : saved g = none` breaks before `j` (buffers before `g` irrelevant),
    leaving `init j` (stale on a reused trainer, or `none` on a fresh one), so `≠ saved j` when
    `hne : init j ≠ saved j`. -/
theorem clfRestoreMoments_gap_ne {X : Type*} {init saved : ℕ → Option X} {g j : ℕ}
    (hgj : g < j) (hg : g < 256) (hnone : saved g = none) (hne : init j ≠ saved j) :
    clfRestoreMoments init saved j = init j ∧
    clfRestoreMoments init saved j ≠ saved j ∧ clfRestoreMoments init saved ≠ saved := by
  have h := clfRestore_init init saved 0 256 j (Or.inr ⟨g, by omega, by omega, by omega, hnone⟩)
  exact ⟨h, fun hc => hne (h.symm.trans hc), fun heq => hne (h.symm.trans (congrFun heq j))⟩
example :
    let init : ℕ → Option ℕ := fun i => if i = 2 then some 9 else none
    let saved : ℕ → Option ℕ := fun i => if i = 0 then some 5 else if i = 2 then some 7 else none
    clfRestoreMoments init saved 2 = some 9 ∧
    clfRestoreMoments init saved 2 ≠ saved 2 ∧ clfRestoreMoments init saved ≠ saved :=
  clfRestoreMoments_gap_ne (g := 1) (j := 2) (by omega) (by omega) rfl (by simp)

/-- `classify_trainer.rs` (`resume_from_apr_checkpoint`). Cap loss: for any `hj : 256 ≤ j`,
    `for i in 0..256` never writes `j` (no prefix needed), leaving `init j` (stale on a reused
    trainer, or `none`), so `≠ saved j` when `hne : init j ≠ saved j`. The 64-layer count
    (2 adapters × 2 buffers/layer + 2 head) holds for host LoRA training only (NF4 QLoRA steps
    only the 2 head tensors in the host AdamW). -/
theorem clfRestoreMoments_over256_ne {X : Type*} {init saved : ℕ → Option X} {j : ℕ}
    (hj : 256 ≤ j) (hne : init j ≠ saved j) :
    clfRestoreMoments init saved j = init j ∧
    clfRestoreMoments init saved j ≠ saved j ∧ clfRestoreMoments init saved ≠ saved := by
  have h := clfRestore_init init saved 0 256 j (Or.inl (by omega))
  exact ⟨h, fun hc => hne (h.symm.trans hc), fun heq => hne (h.symm.trans (congrFun heq j))⟩
example :
    let init : ℕ → Option ℕ := fun _ => none
    let saved : ℕ → Option ℕ := fun i => if i < 257 then some i else none
    clfRestoreMoments init saved 256 = none ∧
    clfRestoreMoments init saved 256 ≠ saved 256 ∧ clfRestoreMoments init saved ≠ saved :=
  clfRestoreMoments_over256_ne (j := 256) (by omega) (by simp)

/-! ## (4) Counterpart: Decayed Peak (`warmup_cosine_decay.rs`, `classify_trainer.rs`) -/
private lemma cos_decay_bounds {w T k : ℕ} (hwk : w < k) (hkT : k < T) :
    0 < 1 / 2 * (1 + Real.cos (Real.pi * (((k - w : ℕ) : ℝ) / ((T - w : ℕ) : ℝ)))) ∧
    1 / 2 * (1 + Real.cos (Real.pi * (((k - w : ℕ) : ℝ) / ((T - w : ℕ) : ℝ)))) < 1 := by
  set r : ℝ := ((k - w : ℕ) : ℝ) / ((T - w : ℕ) : ℝ)
  have hd : (0 : ℝ) < ((T - w : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < T - w)
  have hsin : 0 < Real.sin (Real.pi * r) := Real.sin_pos_of_pos_of_lt_pi
    (mul_pos Real.pi_pos (div_pos (by exact_mod_cast (by omega : 0 < k - w)) hd))
    (mul_lt_of_lt_one_right Real.pi_pos
      ((div_lt_one hd).mpr (by exact_mod_cast (by omega : k - w < T - w))))
  have hsq := Real.sin_sq_add_cos_sq (Real.pi * r)
  exact ⟨by nlinarith, by nlinarith⟩

/-- `warmup_cosine_decay.rs` (`get_lr`), `classify_trainer.rs` (`prepare_schedule`). Any different
    peak `q ≠ p` changes the LR at every decay step `w ≤ k < T` (no hypothesis on `m`; at
    `k = w < T` the rate is the peak itself). `hqp : q ≠ p` distinct peaks (`q = p` matches);
    `hwk : w ≤ k` (`k < w` is warmup); `hkT : k < T` (`k ≥ T` clamps both to `m`). -/
theorem cosineLR_otherPeak_decay_ne {p q m : ℝ} {w T k : ℕ}
    (hqp : q ≠ p) (hwk : w ≤ k) (hkT : k < T) :
    cosineLR q m w T k ≠ cosineLR p m w T k := by
  set c := 1 / 2 * (1 + Real.cos (Real.pi * (((k - w : ℕ) : ℝ) / ((T - w : ℕ) : ℝ))))
  have hc0 : 0 < c := by
    rcases eq_or_lt_of_le hwk with rfl | hlt
    · dsimp only [c]; rw [Nat.sub_self, Nat.cast_zero, zero_div, mul_zero, Real.cos_zero]
      norm_num
    · exact (cos_decay_bounds hlt hkT).1
  have hev : ∀ u, cosineLR u m w T k = m + (u - m) * c := fun _ => by
    unfold cosineLR; rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
  rw [hev q, hev p]; intro h
  have hsub : q - m = p - m := mul_right_cancel₀ (ne_of_gt hc0) (add_left_cancel h)
  exact hqp (by linarith)
example : cosineLR (1 / 2) 0 1 4 1 ≠ cosineLR 1 0 1 4 1 :=
  cosineLR_otherPeak_decay_ne (by norm_num) (by omega) (by omega)

/-- `warmup_cosine_decay.rs` (`get_lr`), `classify_trainer.rs` (`prepare_schedule`). Any different
    peak `q ≠ p` changes the LR at every positive warmup step. `hqp : q ≠ p` distinct peaks
    (`q = p` matches); `hk0 : 0 < k` (`k = 0` gives `0` for any peak); `hkw : k < w` in warmup
    (`k ≥ w` exits warmup). -/
theorem cosineLR_otherPeak_warmup_ne {p q m : ℝ} {w T k : ℕ}
    (hqp : q ≠ p) (hk0 : 0 < k) (hkw : k < w) :
    cosineLR q m w T k ≠ cosineLR p m w T k := by
  have hev : ∀ u, cosineLR u m w T k = u * ((k : ℝ) / (w : ℝ)) := fun _ => by
    unfold cosineLR; rw [if_pos hkw, if_neg (by omega)]
  have hr0 : (0 : ℝ) < (k : ℝ) / (w : ℝ) :=
    div_pos (by exact_mod_cast hk0) (by exact_mod_cast (by omega : 0 < w))
  rw [hev q, hev p]; intro h; exact hqp (mul_right_cancel₀ (ne_of_gt hr0) h)
example : cosineLR (1 / 2) 0 4 10 2 ≠ cosineLR 1 0 4 10 2 :=
  cosineLR_otherPeak_warmup_ne (by norm_num) (by omega) (by omega)

/-- `warmup_cosine_decay.rs` (`get_lr`), `classify_trainer.rs` (`save_apr_checkpoint`). At any
    saved step `s > w`, the saved decayed rate is strictly below peak `p` (`s ≥ T` gives `m < p`).
    `hmp : m < p` decaying schedule (`m = p` is constant; `m > p` misconfigured); `hws : w < s`
    past warmup (`s = w` is still at peak `p` when `w < T`; `s < w` is in warmup). -/
theorem cosineLR_savedRate_lt_peak {p m : ℝ} {w T s : ℕ} (hmp : m < p) (hws : w < s) :
    cosineLR p m w T s < p := by
  unfold cosineLR; rw [if_neg (by omega)]
  by_cases h0 : T - w = 0
  · rw [if_pos h0]; exact hmp
  · rw [if_neg h0]
    by_cases hge : T - w ≤ s - w
    · rw [if_pos hge]; exact hmp
    · rw [if_neg hge]
      have ⟨_, hc1⟩ := cos_decay_bounds hws (by omega : s < T)
      have hlt := mul_lt_of_lt_one_right (sub_pos.mpr hmp) hc1
      linarith
example : cosineLR 1 0 0 2 1 < 1 := cosineLR_savedRate_lt_peak (by norm_num) (by omega)

/-- `warmup_cosine_decay.rs` (`get_lr`), `classify_trainer.rs` (`remember_base_lr`,
    `prepare_schedule`). Reading peak `p' = cosineLR p m w T s` from the already-decayed optimizer
    at saved step `s` changes the LR at every decay step `w ≤ k < T` of the resumed run (the old
    code also restarted epoch and step count at `0`, which this comparison does not need).
    `hmp : m < p` (`m = p` constant); `hws : w < s` (`s = w` still at peak `p` if `w < T`);
    `hwk : w ≤ k` (`k < w` is warmup); `hkT : k < T` (`k ≥ T` clamps both to `m`). -/
theorem cosineLR_decayedPeak_ne {p m : ℝ} {w T s k : ℕ}
    (hmp : m < p) (hws : w < s) (hwk : w ≤ k) (hkT : k < T) :
    cosineLR (cosineLR p m w T s) m w T k ≠ cosineLR p m w T k :=
  cosineLR_otherPeak_decay_ne (ne_of_lt (cosineLR_savedRate_lt_peak hmp hws)) hwk hkT
example : cosineLR (cosineLR 1 0 1 4 2) 0 1 4 1 ≠ cosineLR 1 0 1 4 1 :=
  cosineLR_decayedPeak_ne (by norm_num) (by omega) (by omega) (by omega)

/-- `warmup_cosine_decay.rs` (`get_lr`). Concrete witness `p=1, m=0, w=0, T=2, k=1`: right `1/2`,
    wrong `1/4`. (No hypotheses.) -/
theorem cosineLR_decayedPeak_concrete :
    cosineLR 1 0 0 2 1 = 1 / 2 ∧ cosineLR (cosineLR 1 0 0 2 1) 0 0 2 1 = 1 / 4 := by
  have h : ∀ q : ℝ, cosineLR q 0 0 2 1 = q / 2 := fun _ => by
    unfold cosineLR; rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
    rw [show ((1 - 0 : ℕ) : ℝ) / ((2 - 0 : ℕ) : ℝ) = 1 / 2 by norm_num]
    rw [show Real.pi * (1 / 2 : ℝ) = Real.pi / 2 by ring, Real.cos_pi_div_two]; ring
  rw [h 1, h (1 / 2)]; norm_num

end ProvableContracts.Autograd
