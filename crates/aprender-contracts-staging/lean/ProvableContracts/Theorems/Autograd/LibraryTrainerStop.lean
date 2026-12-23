import ProvableContracts.Theorems.Autograd.LibraryTrainer

namespace ProvableContracts.Autograd

/-- `early_stopping.rs: check_improvement`, `on_epoch_end` (`none` = `+∞` for `best`, `NaN` for
    `ol`; `on_train_begin` resets weights only, carrying `best_loss`/counter across runs unless
    `reset()` is called; `patience = 0` stops on epoch 0 even after an improvement). -/
noncomputable def esImp (md : ℝ) (best ol : Option ℝ) : Bool :=
  match ol, best with
  | none, _ => false
  | some _, none => true
  | some l, some b => if l < b - md then true else false
def getAt : List (Option ℝ) → ℕ → Option ℝ
  | a :: _, 0 => a
  | _ :: t, n + 1 => getAt t n
  | [], _ => none
noncomputable def esAt (md : ℝ) (ms : List (Option ℝ)) : ℕ → Option ℝ × ℕ
  | 0 => (none, 0)
  | n + 1 => let s := esAt md ms n; let ol := getAt ms n
    cond (esImp md s.1 ol) (ol, 0) (s.1, s.2 + 1)
noncomputable def esStepImp (md : ℝ) (ms : List (Option ℝ)) (i : ℕ) : Bool :=
  esImp md (esAt md ms i).1 (getAt ms i)

private lemma es_state_inv (md : ℝ) (ms : List (Option ℝ)) (n : ℕ) :
    (esAt md ms n).2 ≤ n ∧
    ((esAt md ms n).2 < n →
      esStepImp md ms (n - (esAt md ms n).2 - 1) = true ∧
      (esAt md ms n).1 = getAt ms (n - (esAt md ms n).2 - 1)) ∧
    ((esAt md ms n).2 = n → (esAt md ms n).1 = none) ∧
    (∀ j, n - (esAt md ms n).2 ≤ j → j < n → esStepImp md ms j = false ∧
      ∀ l, getAt ms j = some l → ∃ bv, (esAt md ms n).1 = some bv ∧ ¬ (l < bv - md)) := by
  induction n with
  | zero =>
    dsimp only [esAt]; exact ⟨le_rfl, fun h => by omega, fun _ => rfl, fun _ _ h => by omega⟩
  | succ n ih =>
    obtain ⟨hle, hlast, hnone, hstr⟩ := ih; dsimp only [esAt]
    cases h : esImp md (esAt md ms n).1 (getAt ms n)
    · dsimp only [cond]
      refine ⟨by omega, fun hlt => ?_, fun heq => hnone (by omega), fun j hlo hhi => ?_⟩
      · rw [show n + 1 - ((esAt md ms n).2 + 1) - 1 = n - (esAt md ms n).2 - 1 by omega]
        exact hlast (by omega)
      · by_cases hjn : j = n
        · rw [hjn]; refine ⟨h, fun l hl => ?_⟩; rw [hl] at h; revert h
          cases (esAt md ms n).1 with
          | none => intro h; dsimp only [esImp] at h; cases h
          | some bv =>
            intro h; refine ⟨bv, rfl, fun hlt => ?_⟩
            dsimp only [esImp] at h; rw [if_pos hlt] at h; cases h
        · exact hstr j (by omega) (by omega)
    · dsimp only [cond]
      refine ⟨Nat.zero_le _, fun _ => ?_, fun h0 => by omega, fun _ h1 h2 => by omega⟩
      rw [show n + 1 - 0 - 1 = n by omega]; exact ⟨h, rfl⟩
private lemma es_cnt_ge (md : ℝ) (ms : List (Option ℝ)) (n k : ℕ) :
    k ≤ (esAt md ms n).2 ↔ k ≤ n ∧ ∀ j, n - k ≤ j → j < n → esStepImp md ms j = false := by
  obtain ⟨hle, hlast, _, hstr⟩ := es_state_inv md ms n
  refine ⟨fun hk => ⟨by omega, fun j hlo hhi => (hstr j (by omega) hhi).1⟩, fun ⟨hk, hj⟩ => ?_⟩
  by_contra hgt; have h1 := hj (n - (esAt md ms n).2 - 1) (by omega) (by omega)
  rw [(hlast (by omega)).1] at h1; cases h1

/-- `early_stopping.rs: check_improvement`, `on_epoch_end`. For `p ≥ 1`: never stops at `0`;
    `counter` = epochs since last improvement, `best` = that loss (or `none`), every finite loss
    in the non-improving streak (and any stopping `p`-window) satisfies `¬ (l < bv - md)`; first
    `Stop` at `n` iff first `p`-window; `NaN` never improves. (Patience uses epoch avg/val loss;
    kept weights use loss at `params`; `patience = 0` stops on epoch 0 even on improvement.) -/
theorem es_patience_spec (md : ℝ) (p : ℕ) (hp : 1 ≤ p) (ms : List (Option ℝ)) (n : ℕ) :
    ¬ (p ≤ (esAt md ms 0).2) ∧
    ((esAt md ms n).2 ≤ n ∧
      ((esAt md ms n).2 < n →
        esStepImp md ms (n - (esAt md ms n).2 - 1) = true ∧
        (esAt md ms n).1 = getAt ms (n - (esAt md ms n).2 - 1)) ∧
      ((esAt md ms n).2 = n → (esAt md ms n).1 = none) ∧
      (∀ j, n - (esAt md ms n).2 ≤ j → j < n → esStepImp md ms j = false ∧
        ∀ l, getAt ms j = some l → ∃ bv, (esAt md ms n).1 = some bv ∧ ¬ (l < bv - md))) ∧
    ((p ≤ (esAt md ms n).2 ∧ ∀ m < n, ¬ (p ≤ (esAt md ms m).2)) ↔
      ((p ≤ n ∧ ∀ j, n - p ≤ j → j < n → esStepImp md ms j = false) ∧
        ∀ m < n, ¬ (p ≤ m ∧ ∀ j, m - p ≤ j → j < m → esStepImp md ms j = false))) ∧
    (∀ j, getAt ms j = none → esStepImp md ms j = false) :=
  ⟨by change ¬ (p ≤ 0); omega, es_state_inv md ms n, by simp only [es_cnt_ge],
    fun j hnan => by rw [esStepImp, hnan]; rfl⟩
example : let ms : List (Option ℝ) := [some 1, none, some 1]
    esAt (1 / 100) ms 3 = (some 1, 2) ∧ 2 ≤ (esAt (1 / 100) ms 3).2 ∧
    ∀ m < 3, ¬ (2 ≤ (esAt (1 / 100) ms m).2) := by
  dsimp only; have h3 : esAt (1 / 100) [some (1 : ℝ), none, some 1] 3 = (some 1, 2) := by
    dsimp only [esAt, esImp, getAt, cond]
    rw [if_neg (by norm_num : ¬ (1 : ℝ) < 1 - 1 / 100)]
  refine ⟨h3, by rw [h3], fun m hm => ?_⟩
  rcases (by omega : m = 0 ∨ m = 1 ∨ m = 2) with rfl | rfl | rfl
  · exact (es_patience_spec (1 / 100) 2 (by decide) [some 1, none, some 1] 3).1
  · change ¬ (2 ≤ 0); omega
  · change ¬ (2 ≤ 1); omega

/-- `early_stopping.rs: restore_weights` + `on_weights`: on stop with `restore_best`, returns
    the exact first minimum-loss weights kept by `keepBest`. -/
def restoreWeights {W : Type*} (restoreBest : Bool) (p counter : ℕ)
    (kept : Option (W × ℝ)) (cur : W) : W :=
  if restoreBest ∧ p ≤ counter then (kept.map Prod.fst).getD cur else cur
theorem es_restore_returns_kept_best {W : Type*} (md : ℝ) (p n : ℕ)
    (ms : List (Option ℝ)) (cs : List (W × Option ℝ)) (cur : W)
    (hstop : p ≤ (esAt md ms n).2) (hfin : ∃ c ∈ cs, c.2 ≠ none) :
    ∃ bl : ℝ, IsFirstMin cs (restoreWeights true p (esAt md ms n).2 (keepBest cs) cur) bl := by
  cases hk : keepBest cs with
  | none => obtain ⟨c, hm, hne⟩ := hfin; exact (hne ((keepBest_spec cs).1.mp hk c hm)).elim
  | some q =>
    refine ⟨q.2, ?_⟩
    dsimp only [restoreWeights]; rw [if_pos ⟨rfl, hstop⟩]; exact (keepBest_spec cs).2 _ _ hk
example : let ms : List (Option ℝ) := [some 1, none, some 1]
    let cs : List (ℝ × Option ℝ) := [(0, some 1), (3, some 4)]
    ∃ bl : ℝ, IsFirstMin cs
      (restoreWeights true 2 (esAt (1 / 100) ms 3).2 (keepBest cs) 3) bl := by
  dsimp only; have hst : 2 ≤ (esAt (1 / 100) [some (1 : ℝ), none, some 1] 3).2 := by
    dsimp only [esAt, esImp, getAt, cond]
    rw [if_neg (by norm_num : ¬ (1 : ℝ) < 1 - 1 / 100)]
  exact es_restore_returns_kept_best (1 / 100) 2 3 [some 1, none, some 1]
    [(0, some 1), (3, some 4)] 3 hst ⟨(0, some 1), by simp, by simp⟩

/-- `core.rs: save_due_checkpoint`, `checkpoint.rs: on_epoch_end` / `on_train_end`.
    Assumes a fresh trainer with no `SkipEpoch` (periodic index is `ctx.epoch`, train-end is
    `metrics.epoch`; a second run restarts `ctx.epoch` at `0` and overwrites same-named files). -/
def ckptAfter (n : ℕ) : ℕ → List ℕ
  | 0 => []
  | E + 1 => if n ≠ 0 ∧ (E + 1) % n = 0 then ckptAfter n E ++ [E] else ckptAfter n E
def ckptCallbackFiles (n E : ℕ) : List ℕ := ckptAfter n E ++ [E]
theorem ckpt_interval_zero (E : ℕ) : ckptAfter 0 E = [] := by
  induction E with
  | zero => rfl
  | succ _ ih => simp [ckptAfter, ih]

private lemma ckpt_mem_count (n E : ℕ) (hn : 0 < n) :
    (∀ e, e ∈ ckptAfter n E ↔ e < E ∧ (e + 1) % n = 0) ∧
    (ckptAfter n E).Nodup ∧ (ckptAfter n E).length = E / n := by
  induction E with
  | zero => exact ⟨fun _ => by simp [ckptAfter], List.Pairwise.nil, by simp [ckptAfter]⟩
  | succ E ih =>
    obtain ⟨hm, hnd, hlen⟩ := ih; dsimp only [ckptAfter]; by_cases h : (E + 1) % n = 0
    · rw [if_pos ⟨by omega, h⟩]; refine ⟨fun e => ?_, ?_, ?_⟩
      · rw [List.mem_append, List.mem_singleton, hm]
        exact ⟨by rintro (⟨h1, h2⟩ | rfl) <;> exact ⟨by omega, by assumption⟩,
          fun ⟨h1, h2⟩ => if he : e = E then Or.inr he else Or.inl ⟨by omega, h2⟩⟩
      · change (ckptAfter n E ++ [E]).Pairwise (· ≠ ·); rw [List.pairwise_append]
        exact ⟨hnd, by simp, fun a ha b hb => by
          rw [List.mem_singleton] at hb; subst hb; have := (hm a).mp ha; omega⟩
      · rw [List.length_append, List.length_singleton, hlen, ltDivSucc n E hn, if_pos h]
    · rw [if_neg fun hc => h hc.2]; refine ⟨fun e => ?_, hnd, ?_⟩
      · rw [hm]; refine ⟨fun ⟨h1, h2⟩ => ⟨by omega, h2⟩, fun ⟨h1, h2⟩ => ⟨?_, h2⟩⟩
        by_contra hlt
        have he : e = E := by omega
        rw [he] at h2; exact h h2
      · rw [hlen, ltDivSucc n E hn, if_neg h, Nat.add_zero]

/-- `core.rs: save_due_checkpoint`, `checkpoint.rs: on_epoch_end` / `on_train_end` (fresh trainer,
    no `SkipEpoch`): periodic membership, distinct count `E / n`, monotone (no deletion), grows
    past any cap `M` (NO retention limit exists), newest due when `n ≤ E`, train-end adds `E`. -/
theorem ckpt_periodic_spec (n E M : ℕ) (hn : 0 < n) :
    (∀ e, e ∈ ckptAfter n E ↔ e < E ∧ (e + 1) % n = 0) ∧
    (ckptAfter n E).Nodup ∧ (ckptAfter n E).length = E / n ∧
    (∀ E₂, E ≤ E₂ → ∀ e ∈ ckptAfter n E, e ∈ ckptAfter n E₂) ∧
    M < (ckptAfter n (n * (M + 1))).length ∧
    (n ≤ E → (E / n) * n - 1 ∈ ckptAfter n E ∧ ∀ e ∈ ckptAfter n E, e ≤ (E / n) * n - 1) ∧
    (E ∈ ckptCallbackFiles n E ∧ (ckptCallbackFiles n E).Nodup ∧
      (ckptCallbackFiles n E).length = E / n + 1) := by
  obtain ⟨hm, hnd, hlen⟩ := ckpt_mem_count n E hn
  refine ⟨hm, hnd, hlen, fun E₂ hle e he => ((ckpt_mem_count n E₂ hn).1 e).mpr
    ⟨by have := (hm e).mp he; omega, ((hm e).mp he).2⟩, ?_, ?_,
    by simp [ckptCallbackFiles], ?_, by simp [ckptCallbackFiles, hlen]⟩
  · rw [(ckpt_mem_count n (n * (M + 1)) hn).2.2]
    have : (n * (M + 1)) / n = M + 1 := by
      rw [← Nat.add_zero (n * (M + 1)), Nat.mul_add_div hn, Nat.zero_div, Nat.add_zero]
    omega
  · intro hle; have hdivE := Nat.div_add_mod E n; have := Nat.mod_lt E hn
    have hmul : (E / n) * n = n * (E / n) := Nat.mul_comm _ _
    have hq : 1 ≤ E / n := by
      by_contra h0; rw [show E / n = 0 by omega, Nat.mul_zero, Nat.zero_add] at hdivE; omega
    have hmp : 1 ≤ (E / n) * n := by have := Nat.mul_le_mul hq hn; omega
    refine ⟨(hm _).mpr ⟨by omega, by rw [show (E / n) * n - 1 + 1 = (E / n) * n by omega]; simp⟩,
      fun e he => ?_⟩
    obtain ⟨helt, hediv⟩ := (hm e).mp he
    have hd1 := Nat.div_add_mod (e + 1) n; rw [hediv, Nat.add_zero] at hd1
    have hqle : (e + 1) / n ≤ E / n := by
      by_contra hgt; have h2 := Nat.mul_le_mul_left n (by omega : E / n + 1 ≤ (e + 1) / n)
      rw [Nat.mul_succ, hd1] at h2; omega
    have := Nat.mul_le_mul_left n hqle; omega
  · change (ckptAfter n E ++ [E]).Pairwise (· ≠ ·); rw [List.pairwise_append]
    exact ⟨hnd, by simp, fun a ha b hb => by
      rw [List.mem_singleton] at hb; subst hb; have := (hm a).mp ha; omega⟩
example : (ckptAfter 2 5).length = 2 ∧ 1 ∈ ckptAfter 2 5 ∧ 4 ∉ ckptAfter 2 5 ∧
    10 < (ckptAfter 2 22).length ∧ 3 ∈ ckptAfter 2 5 ∧
    5 ∈ ckptCallbackFiles 2 5 ∧ (ckptCallbackFiles 2 5).length = 3 := by
  obtain ⟨h1, _, hlen, _, hunb, hnew, hcb1, _, hcbl⟩ := ckpt_periodic_spec 2 5 10 (by decide)
  exact ⟨hlen, (h1 1).mpr (by decide), fun hc => by have := (h1 4).mp hc; omega,
    hunb, (hnew (by decide)).1, hcb1, hcbl⟩

end ProvableContracts.Autograd
