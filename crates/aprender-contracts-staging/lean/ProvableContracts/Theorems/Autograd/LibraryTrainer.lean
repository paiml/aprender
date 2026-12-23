import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace ProvableContracts.Autograd

/-- `basic.rs: run_epoch_steps`, `step.rs: accumulate_gradients`, `maybe_clip_and_step`.
    Single weights `w` (Adam moments and grad clipping live inside abstract `W`/`opt`); `evals`
    logs weights read by `forward`; `ups` logs scaled gradients passed to `opt`. -/
structure RepState (W G : Type*) where
  w : W
  acc : G
  evals : List W
  ups : List G
def repStep {W B G : Type*} (add : G → G → G) (zero : G) (scale : ℕ → G → G)
    (grad : W → B → G) (opt : W → G → W) (n ak : ℕ) (s : RepState W G) (b : B) : RepState W G :=
  let i := s.evals.length; let a1 := add (if i % ak = 0 then zero else s.acc) (grad s.w b)
  let f := (i + 1) % ak = 0 ∨ i + 1 = n; let g := scale (i % ak + 1) a1
  ⟨if f then opt s.w g else s.w, a1, s.evals ++ [s.w], if f then s.ups ++ [g] else s.ups⟩

lemma ltDivSucc (d m : ℕ) (hd : 0 < d) :
    (m + 1) / d = m / d + if (m + 1) % d = 0 then 1 else 0 := by
  have := Nat.div_add_mod m d; have := Nat.mod_lt m hd; by_cases h : m % d + 1 = d
  · rw [show m + 1 = d * (m / d + 1) + 0 by rw [Nat.add_zero, Nat.mul_succ]; omega,
      Nat.mul_add_div hd, Nat.zero_div, Nat.add_zero, if_pos (by simp)]
  · have hlt1 : (m % d + 1) / d = 0 := Nat.div_eq_of_lt (by omega)
    have hmod1 : (d * (m / d) + (m % d + 1)) % d ≠ 0 := by
      rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]; omega
    rw [show m + 1 = d * (m / d) + (m % d + 1) by omega, Nat.mul_add_div hd, hlt1, if_neg hmod1]
private lemma div_mono {a b d : ℕ} (hd : 0 < d) (h : a ≤ b) : a / d ≤ b / d := by
  have := Nat.div_add_mod a d; have := Nat.div_add_mod b d; have := Nat.mod_lt b hd
  by_contra hgt; have h2 := Nat.mul_le_mul_left d (by omega : b / d + 1 ≤ a / d)
  rw [Nat.mul_succ] at h2; omega
private lemma take_app {α : Type*} : ∀ (l₁ l₂ : List α) {m : ℕ},
    m ≤ l₁.length → (l₁ ++ l₂).take m = l₁.take m
  | _, _, 0, _ => rfl
  | [], _, _ + 1, h => absurd h (Nat.not_succ_le_zero _)
  | a :: t, l₂, _ + 1, h => congrArg (a :: ·) (take_app t l₂ (Nat.le_of_succ_le_succ h))
private lemma gal {α : Type*} : ∀ (l₁ l₂ : List α) {j : ℕ},
    j < l₁.length → (l₁ ++ l₂)[j]? = l₁[j]?
  | [], _, _, h => absurd h (Nat.not_lt_zero _)
  | _ :: _, _, 0, _ => by simp
  | _ :: t, l, j + 1, h => by
    simp only [List.cons_append, List.getElem?_cons_succ]
    exact gal t l (Nat.lt_of_succ_lt_succ h)
private lemma gae {α : Type*} : ∀ (l : List α) (x : α), (l ++ [x])[l.length]? = some x
  | [], _ => by simp
  | _ :: t, x => by
    simp only [List.cons_append, List.length_cons, List.getElem?_cons_succ]; exact gae t x

/-- `basic.rs: run_epoch_steps`: fold `repStep` over batch list `bs` with `ak = max k 1`. -/
def repRun {W B G : Type*} (add : G → G → G) (zero : G) (scale : ℕ → G → G)
    (grad : W → B → G) (opt : W → G → W) (k : ℕ) (w0 : W) (bs : List B) : RepState W G :=
  bs.foldl (repStep add zero scale grad opt bs.length (max k 1)) ⟨w0, zero, [], []⟩

/-- `basic.rs: run_epoch_steps` / `maybe_clip_and_step`. For `n = bs.length`, `ak = max k 1`:
    micro-batch `j` reads the fold of the `j / ak` updates closed before `j`, final `w` is the
    full fold, and total optimizer steps = `⌈n / ak⌉`. -/
theorem repaired_weights_track_updates {W B G : Type*} (add : G → G → G) (zero : G)
    (scale : ℕ → G → G) (grad : W → B → G) (opt : W → G → W) (k : ℕ) (w0 : W) (bs : List B) :
    (repRun add zero scale grad opt k w0 bs).w =
      (repRun add zero scale grad opt k w0 bs).ups.foldl opt w0 ∧
    (repRun add zero scale grad opt k w0 bs).evals.length = bs.length ∧
    (∀ j < bs.length, (repRun add zero scale grad opt k w0 bs).evals[j]? =
      some (((repRun add zero scale grad opt k w0 bs).ups.take (j / max k 1)).foldl opt w0)) ∧
    (repRun add zero scale grad opt k w0 bs).ups.length =
      (bs.length + max k 1 - 1) / max k 1 := by
  dsimp only [repRun]; set n := bs.length; set ak := max k 1
  have hak : 0 < ak := Nat.lt_of_lt_of_le Nat.zero_lt_one (le_max_right k 1)
  let P (r : RepState W G) : Prop := r.w = r.ups.foldl opt w0 ∧
    (∀ j < r.evals.length, r.evals[j]? = some ((r.ups.take (j / ak)).foldl opt w0)) ∧
    r.ups.length = if r.evals.length = n then (n + ak - 1) / ak else r.evals.length / ak
  suffices go : ∀ (l : List B) (s : RepState W G), s.evals.length + l.length = n → P s →
      let r := l.foldl (repStep add zero scale grad opt n ak) s; r.evals.length = n ∧ P r by
    obtain ⟨hl, hw, hev, hu⟩ := go bs ⟨w0, zero, [], []⟩ (Nat.zero_add _)
      ⟨rfl, fun _ h => absurd h (Nat.not_lt_zero _), by
        change 0 = if 0 = n then _ else _; by_cases h0 : 0 = n
        · rw [if_pos h0, ← h0]; exact (Nat.div_eq_of_lt (by omega)).symm
        · rw [if_neg h0]; exact (Nat.zero_div ak).symm⟩
    rw [hl] at hev hu; rw [if_pos rfl] at hu; exact ⟨hw, hl, hev, hu⟩
  intro l; induction l with
  | nil => intro s hi hP; exact ⟨by simpa using hi, hP⟩
  | cons b l ih =>
    intro s hi ⟨hw, hev, hul⟩
    have hne : s.evals.length ≠ n := by simp only [List.length_cons] at hi; omega
    have hu : s.ups.length = s.evals.length / ak := by rwa [if_neg hne] at hul
    dsimp only; rw [List.foldl_cons]; set s' := repStep add zero scale grad opt n ak s b
    have hel : s'.evals.length = s.evals.length + 1 := by
      change (s.evals ++ [s.w]).length = _; rw [List.length_append, List.length_singleton]
    have hst : s'.w = s'.ups.foldl opt w0 ∧
        ∀ m ≤ s.evals.length / ak, s'.ups.take m = s.ups.take m := by
      dsimp only [s', repStep]
      by_cases hf : (s.evals.length + 1) % ak = 0 ∨ s.evals.length + 1 = n
      · rw [if_pos hf, if_pos hf]
        exact ⟨by rw [List.foldl_append, List.foldl_cons, List.foldl_nil, hw],
          fun m hm => take_app s.ups _ (by omega)⟩
      · rw [if_neg hf, if_neg hf]; exact ⟨hw, fun _ _ => rfl⟩
    refine ih s' (by rw [hel]; simp only [List.length_cons] at hi; omega) ⟨hst.1, ?_, ?_⟩
    · intro j hj; rw [hel] at hj; change (s.evals ++ [s.w])[j]? = _
      by_cases hlt : j < s.evals.length
      · rw [gal _ _ hlt, hev j hlt, hst.2 _ (div_mono hak (by omega))]
      · have heq : j = s.evals.length := by omega
        subst heq
        rw [hst.2 _ le_rfl, ← hu, (by simp : s.ups.take s.ups.length = s.ups), ← hw, gae]
    · rw [hel]; dsimp only [s', repStep]; by_cases hlast : s.evals.length + 1 = n
      · rw [if_pos (Or.inr hlast), if_pos hlast, List.length_append, List.length_singleton, hu,
          show n + ak - 1 = ak * 1 + s.evals.length by omega, Nat.mul_add_div hak]; omega
      · rw [if_neg hlast]; by_cases hm : (s.evals.length + 1) % ak = 0
        · rw [if_pos (Or.inl hm), List.length_append, List.length_singleton, hu,
            ltDivSucc ak s.evals.length hak, if_pos hm]
        · rw [if_neg (fun h => h.elim hm hlast), hu, ltDivSucc ak s.evals.length hak,
            if_neg hm, Nat.add_zero]

/-- Old `basic.rs: train` / `sgd.rs` / `mse_loss.rs`: frozen `forward` reads `0` (loss `100`)
    forever on `(w-10)^2`, `lr = 1/4`, while trainer weight moves `5 * t`. -/
def oldStep {W B G : Type*} (grad : W → B → G) (opt : W → G → W) (w0 w : W) (b : B) : W :=
  opt w (grad w0 b)
theorem old_sgd10_drifts (t : ℕ) :
    (List.replicate t ()).foldl
      (oldStep (fun (w : ℝ) (_ : Unit) => 2 * (w - 10)) (fun w x => w - (1 / 4) * x) 0) 0 =
      5 * (t : ℝ) ∧ ((0 : ℝ) - 10) ^ 2 = 100 := by
  suffices h : ∀ m (w : ℝ), (List.replicate m ()).foldl
      (oldStep (fun (x : ℝ) (_ : Unit) => 2 * (x - 10)) (fun x g => x - (1 / 4) * g) 0) w =
      w + 5 * (m : ℝ) from ⟨by rw [h t 0, zero_add], by norm_num⟩
  intro m; induction m with
  | zero => intro w; simp
  | succ m ih =>
    intro w; rw [List.replicate_succ, List.foldl_cons, ih]; dsimp only [oldStep]
    rw [Nat.cast_succ]; linarith
example : let g (w : ℝ) (_ : Unit) := 2 * (w - 10); let o (w x : ℝ) := w - (1 / 4) * x
    let sc (m : ℕ) (x : ℝ) := x / (m : ℝ); let bs := [(), (), ()]
    let run k := repRun (· + ·) 0 sc g o k 0 bs
    let old t := (List.replicate t ()).foldl (oldStep g o 0) 0
    (run 1).evals = [0, 5, 15 / 2] ∧ (run 1).ups.length = 3 ∧ (run 2).ups.length = 2 ∧
    ((15 / 2 : ℝ) - 10) ^ 2 < ((5 : ℝ) - 10) ^ 2 ∧ ((5 : ℝ) - 10) ^ 2 < ((0 : ℝ) - 10) ^ 2 ∧
    old 1 = 5 ∧ old 2 = 10 ∧ old 3 = 15 := by
  dsimp only
  have hr (k : ℕ) := (repaired_weights_track_updates (· + ·) 0 (fun m x => x / (m : ℝ))
    (fun w _ => 2 * (w - 10)) (fun w x => w - (1 / 4) * x) k 0 [(), (), ()]).2.2.2
  have ho (t : ℕ) := (old_sgd10_drifts t).1
  refine ⟨?_, by rw [hr 1]; decide, by rw [hr 2]; decide, by norm_num, by norm_num,
    by rw [ho 1]; norm_num, by rw [ho 2]; norm_num, by rw [ho 3]; norm_num⟩
  dsimp only [repRun]; rw [show max (1 : ℕ) 1 = 1 by decide]; simp [repStep]; constructor
  · norm_num
  · norm_num

/-- `early_stopping.rs` / `checkpoint.rs: on_weights`: `none` (`NaN`) allowed and never kept;
    strict `<` replacement; `IsFirstMin` = first minimum finite pair in `cs`. -/
noncomputable def keepBestStep {W : Type*} (b : Option (W × ℝ)) (c : W × Option ℝ) :
    Option (W × ℝ) :=
  match c.2, b with
  | none, _ => b
  | some l, none => some (c.1, l)
  | some l, some (_, bl) => if l < bl then some (c.1, l) else b
noncomputable def keepBest {W : Type*} (cs : List (W × Option ℝ)) : Option (W × ℝ) :=
  cs.foldl keepBestStep none
def IsFirstMin {W : Type*} (cs : List (W × Option ℝ)) (bw : W) (bl : ℝ) : Prop :=
  ∃ pre suf, cs = pre ++ (bw, some bl) :: suf ∧
    (∀ c ∈ pre, ∀ l, c.2 = some l → bl < l) ∧ (∀ c ∈ suf, ∀ l, c.2 = some l → bl ≤ l)
private lemma snoc_ind {α : Type*} {P : List α → Prop}
    (h0 : P []) (hs : ∀ l a, P l → P (l ++ [a])) (l : List α) : P l := by
  suffices ∀ t r, P r → P (r ++ t) by simpa using this l [] h0
  intro t; induction t with
  | nil => intro r hr; simpa using hr
  | cons a t ih =>
    intro r hr; rw [show r ++ a :: t = (r ++ [a]) ++ t by simp]; exact ih _ (hs _ _ hr)
/-- `early_stopping.rs` / `checkpoint.rs: on_weights`: none iff all `NaN`; else first min. -/
theorem keepBest_spec {W : Type*} (cs : List (W × Option ℝ)) :
    (keepBest cs = none ↔ ∀ c ∈ cs, c.2 = none) ∧
    (∀ bw bl, keepBest cs = some (bw, bl) → IsFirstMin cs bw bl) := by
  refine snoc_ind (P := fun l => (keepBest l = none ↔ ∀ c ∈ l, c.2 = none) ∧
    ∀ bw bl, keepBest l = some (bw, bl) → IsFirstMin l bw bl) ?_ ?_ cs
  · exact ⟨⟨fun _ _ hc => (by cases hc), fun _ => rfl⟩, fun _ _ h => by simp [keepBest] at h⟩
  intro cs c ih
  have hs : keepBest (cs ++ [c]) = keepBestStep (keepBest cs) c := by simp [keepBest]
  have keep {bw : W} {bl : ℝ} (hb : keepBest cs = some (bw, bl))
      (hc : ∀ l, c.2 = some l → bl ≤ l) : IsFirstMin (cs ++ [c]) bw bl := by
    obtain ⟨pre, suf, rfl, hp, hsf⟩ := ih.2 _ _ hb
    refine ⟨pre, suf ++ [c], by simp, hp, fun x hx l hl => ?_⟩
    rcases List.mem_append.mp hx with h1 | h2
    · exact hsf x h1 l hl
    · rw [List.mem_singleton] at h2; subst h2; exact hc l hl
  rw [hs]; rcases c with ⟨w, ol⟩; cases ol with
  | none =>
    dsimp only [keepBestStep]
    refine ⟨⟨fun h x hx => ?_, fun h => ih.1.mpr fun x hx =>
      h x (List.mem_append.mpr (Or.inl hx))⟩, fun _ _ h => keep h fun _ hc => (by cases hc)⟩
    rcases List.mem_append.mp hx with h1 | h2
    · exact ih.1.mp h x h1
    · rw [List.mem_singleton] at h2; rw [h2]
  | some l =>
    have hne : ¬ ∀ x ∈ cs ++ [(w, some l)], x.2 = none := fun h => by
      have h' := h (w, some l) (List.mem_append.mpr (Or.inr (List.mem_singleton.mpr rfl)))
      cases h'
    cases hb : keepBest cs with
    | none =>
      dsimp only [keepBestStep]
      refine ⟨⟨fun h => (by cases h), fun h => (hne h).elim⟩, fun _ _ h => ?_⟩
      cases h
      refine ⟨cs, [], rfl, fun x hx _ hl => ?_, fun _ hx => (by cases hx)⟩
      rw [ih.1.mp hb x hx] at hl; cases hl
    | some p =>
      rcases p with ⟨pw, pl⟩; dsimp only [keepBestStep]; by_cases hc : l < pl
      · rw [if_pos hc]
        refine ⟨⟨fun h => (by cases h), fun h => (hne h).elim⟩, fun _ _ h => ?_⟩
        cases h; obtain ⟨pre, suf, rfl, hp, hsf⟩ := ih.2 _ _ hb
        refine ⟨_, [], rfl, fun x hx l' hl' => ?_, fun _ hx => (by cases hx)⟩
        simp only [List.mem_append, List.mem_cons] at hx
        rcases hx with h1 | rfl | h2
        · exact lt_trans hc (hp x h1 l' hl')
        · cases hl'; exact hc
        · exact lt_of_lt_of_le hc (hsf x h2 l' hl')
      · rw [if_neg hc]
        refine ⟨⟨fun h => (by cases h), fun h => (hne h).elim⟩, fun _ _ h => ?_⟩
        cases h; exact keep hb fun _ hl => by cases hl; linarith

/-- `basic.rs: seed_initial_weights`, `fire_epoch_end`: evaluating `L` at `w0` and epoch weights
    `ws` keeps `(bw, bl)` with `L bw = some bl`, `bw ∈ w0 :: ws`, and `bl ≤` all finite losses. -/
theorem keepBest_loop_spec {W : Type*} (L : W → Option ℝ) (w0 : W) (ws : List W)
    {bw : W} {bl : ℝ} (h : keepBest ((w0 :: ws).map (fun w => (w, L w))) = some (bw, bl)) :
    L bw = some bl ∧ bw ∈ w0 :: ws ∧ ∀ w ∈ w0 :: ws, ∀ l, L w = some l → bl ≤ l := by
  obtain ⟨pre, suf, hcs, hp, hs⟩ := (keepBest_spec _).2 bw bl h
  obtain ⟨w', hw', heq⟩ := List.mem_map.mp (by rw [hcs]; simp : (bw, some bl) ∈ _)
  have hbw : w' = bw := congrArg Prod.fst heq; rw [hbw] at hw' heq
  refine ⟨congrArg Prod.snd heq, hw', fun w hw l hl => ?_⟩
  have hm : (w, some l) ∈ pre ++ (bw, some bl) :: suf := by
    rw [← hcs, List.mem_map]; exact ⟨w, hw, by rw [hl]⟩
  simp only [List.mem_append, List.mem_cons] at hm
  rcases hm with h1 | h2 | h3
  · exact le_of_lt (hp _ h1 l rfl)
  · have := congrArg Prod.snd h2; cases this; exact le_rfl
  · exact hs _ h3 l rfl
example : let L (w : ℝ) := some ((w - 1) ^ 2)
    L (1 / 2) = some (1 / 4) ∧ (1 / 2 : ℝ) ∈ [0, 1 / 2, 2] ∧
      ∀ w ∈ [(0 : ℝ), 1 / 2, 2], ∀ l, L w = some l → (1 / 4 : ℝ) ≤ l := by
  apply keepBest_loop_spec (fun w : ℝ => some ((w - 1) ^ 2)) 0 [1 / 2, 2]
  simp only [List.map_cons, List.map_nil, keepBest, List.foldl_cons, List.foldl_nil]
  rw [show ((0 : ℝ) - 1) ^ 2 = 1 by norm_num, show ((1 / 2 : ℝ) - 1) ^ 2 = 1 / 4 by norm_num,
    show ((2 : ℝ) - 1) ^ 2 = 1 by norm_num]; dsimp only [keepBestStep]
  rw [if_pos (by norm_num : (1 / 4 : ℝ) < 1)]; dsimp only
  rw [if_neg (by norm_num : ¬ (1 : ℝ) < 1 / 4)]

/-- Quadratic loss `(w - 1)^2` and one SGD step `w - lr * 2 * (w - 1)` for the mismatch witness. -/
def quadLoss (w : ℝ) : ℝ := (w - 1) ^ 2
def quadStep (lr w : ℝ) : ℝ := w - lr * (2 * (w - 1))

/-- First-repair mismatch (after "Trainer callbacks and checkpoint settings now act", before
    "keep the weights whose loss was measured"; shipped old code neither restored nor saved
    weights): judging post-step `w₁` by pre-step `L(w₀) = 1` keeps `w₁ = 2·lr` with loss `> 1`. -/
theorem first_repair_keeps_worse_weights (lr : ℝ) (hlr : 1 < lr) :
    keepBest [(quadStep lr 0, some (quadLoss 0)),
        (quadStep lr (quadStep lr 0), some (quadLoss (quadStep lr 0)))] =
      some (quadStep lr 0, 1) ∧ 1 < quadLoss (quadStep lr 0) := by
  have h1 : (1 : ℝ) < (2 * lr - 1) ^ 2 := by
    have hp := mul_pos (by linarith : (0 : ℝ) < lr - 1) (by linarith : (0 : ℝ) < lr)
    linarith [show (2 * lr - 1) ^ 2 - 1 = 4 * ((lr - 1) * lr) by ring]
  have hw : (0 - lr * (2 * (0 - 1)) - 1) ^ 2 = (2 * lr - 1) ^ 2 := by ring
  refine ⟨?_, by dsimp only [quadLoss, quadStep]; rw [hw]; exact h1⟩
  simp only [keepBest, List.foldl_cons, List.foldl_nil, keepBestStep, quadLoss, quadStep]
  rw [show ((0 : ℝ) - 1) ^ 2 = 1 by norm_num, hw, if_neg (not_lt.mpr (le_of_lt h1))]
example : let p lr := keepBest [(quadStep lr 0, some (quadLoss 0)),
      (quadStep lr (quadStep lr 0), some (quadLoss (quadStep lr 0)))]
    (p (3 / 2) = some (3, 1) ∧ quadLoss (quadStep (3 / 2) 0) = 4) ∧
    (p (6 / 5) = some (12 / 5, 1) ∧ quadLoss (quadStep (6 / 5) 0) = 49 / 25) ∧
    (p (21 / 20) = some (21 / 10, 1) ∧ quadLoss (quadStep (21 / 20) 0) = 121 / 100) := by
  dsimp only; have f (lr : ℝ) (h : 1 < lr) := (first_repair_keeps_worse_weights lr h).1
  exact ⟨⟨by rw [f (3 / 2) (by norm_num),
        show quadStep (3 / 2) 0 = 3 by dsimp only [quadStep]; norm_num],
      by dsimp only [quadLoss, quadStep]; norm_num⟩,
    ⟨by rw [f (6 / 5) (by norm_num),
        show quadStep (6 / 5) 0 = 12 / 5 by dsimp only [quadStep]; norm_num],
      by dsimp only [quadLoss, quadStep]; norm_num⟩,
    ⟨by rw [f (21 / 20) (by norm_num),
        show quadStep (21 / 20) 0 = 21 / 10 by dsimp only [quadStep]; norm_num],
      by dsimp only [quadLoss, quadStep]; norm_num⟩⟩

end ProvableContracts.Autograd
