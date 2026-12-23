import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic

/-! The repaired counterfactual search of `aprender-core` (`interpret/counterfactual.rs`), over
exact real numbers. `f` is the classifier, `t` the wanted class, `x` the start and `cands` the
points the seeded generator draws, in their order; every theorem holds for any such list. -/

namespace ProvableContracts.Explain
open Finset

variable {n : ℕ}

/-- `euclidean_distance`. -/
noncomputable def gap (a b : Fin n → ℝ) : ℝ := √(∑ j, (a j - b j) ^ 2)

/-- `sample_closest_target`: the first of the nearest drawn points that have the class. -/
noncomputable def closest (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ)
    (cands : List (Fin n → ℝ)) (best : Option (Fin n → ℝ)) : Option (Fin n → ℝ) :=
  open Classical in
  cands.foldl (fun best c => if f c = t ∧ ∀ b ∈ best, gap c x < gap b x then some c else best) best

/-- One step of `bisect_to_boundary`; the state is `(lo, hi)`. -/
noncomputable def halve (f : (Fin n → ℝ) → ℕ) (t : ℕ) (s : (Fin n → ℝ) × (Fin n → ℝ)) :
    (Fin n → ℝ) × (Fin n → ℝ) :=
  let mid := fun j => s.1 j + 0.5 * (s.2 j - s.1 j)
  if f mid = t then (s.1, mid) else (mid, s.2)

/-- `bisect_to_boundary`: 30 steps from `lo = x`; the answer is `hi`. -/
noncomputable def bisect (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x hi : Fin n → ℝ) : Fin n → ℝ :=
  ((halve f t)^[30] (x, hi)).2

/-- `undo_unneeded_changes`: column by column back to `x`, kept if the class stays. -/
def undo (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x p : Fin n → ℝ) (cols : List (Fin n)) : Fin n → ℝ :=
  cols.foldl (fun p j => let q := Function.update p j (x j); if f q = t then q else p) p

/-- `CounterfactualExplainer::find`. -/
noncomputable def findCounterfactual (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ)
    (cands : List (Fin n → ℝ)) : Option (Fin n → ℝ) :=
  if f x = t then some x
  else (closest f t x cands none).map fun b =>
    bisect f t x (undo f t x (bisect f t x b) (List.finRange n))

lemma gap_mono {a b x : Fin n → ℝ} (h : ∀ j, |a j - x j| ≤ |b j - x j|) : gap a x ≤ gap b x :=
  Real.sqrt_le_sqrt (sum_le_sum fun j _ => sq_le_sq.mpr (h j))

lemma closest_spec (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ) (cands : List (Fin n → ℝ))
    (best : Option (Fin n → ℝ)) (hb : ∀ b ∈ best, f b = t) :
    (closest f t x cands best = none ↔ best = none ∧ ∀ c ∈ cands, f c ≠ t) ∧
      ∀ r ∈ closest f t x cands best, f r = t ∧ (∀ b ∈ best, gap r x ≤ gap b x) ∧
        ∀ c ∈ cands, f c = t → gap r x ≤ gap c x := by
  classical
  induction cands generalizing best with
  | nil =>
    refine ⟨by simp [closest], fun r hr => ?_⟩
    have hr' : best = some r := hr
    exact ⟨hb r hr, fun b h => by simp [Option.some.inj (h.symm.trans hr')], by simp⟩
  | cons c cs ih =>
    by_cases h : f c = t ∧ ∀ b ∈ best, gap c x < gap b x
    · have e : closest f t x (c :: cs) best = closest f t x cs (some c) := by
        rw [closest, List.foldl_cons, if_pos h, closest]
      obtain ⟨i1, i2⟩ := ih (some c) (by simpa using h.1)
      rw [e]
      refine ⟨by rw [i1]; simp [h.1], fun r hr => ?_⟩
      obtain ⟨j1, j2, j3⟩ := i2 r hr
      have hc := j2 c rfl
      refine ⟨j1, fun b hb' => hc.trans (h.2 b hb').le, fun d hd hfd => ?_⟩
      rcases List.mem_cons.mp hd with rfl | hd
      exacts [hc, j3 d hd hfd]
    · have e : closest f t x (c :: cs) best = closest f t x cs best := by
        rw [closest, List.foldl_cons, if_neg h, closest]
      obtain ⟨i1, i2⟩ := ih best hb
      rw [e]
      constructor
      · rw [i1]
        refine and_congr_right fun h0 => ?_
        have : f c ≠ t := fun hc => h ⟨hc, by simp [h0]⟩
        simp [this]
      · intro r hr
        obtain ⟨j1, j2, j3⟩ := i2 r hr
        refine ⟨j1, j2, fun d hd hfd => ?_⟩
        rcases List.mem_cons.mp hd with rfl | hd
        · obtain ⟨b, hb1, hb2⟩ : ∃ b ∈ best, ¬gap d x < gap b x := by
            by_contra hn
            push_neg at hn
            exact h ⟨hfd, hn⟩
          exact (j2 b hb1).trans (not_lt.mp hb2)
        · exact j3 d hd hfd

/-- After `k` halvings `hi` has the class, `lo` has not, both lie on the way from `x` to the first
`hi`, and they are a `2^k`-th of that way apart. -/
lemma halve_spec {f : (Fin n → ℝ) → ℕ} {t : ℕ} {x hi : Fin n → ℝ} (hx : f x ≠ t) (hh : f hi = t)
    (k : ℕ) : f ((halve f t)^[k] (x, hi)).2 = t ∧ f ((halve f t)^[k] (x, hi)).1 ≠ t ∧
      ∃ a : ℝ, 1 / 2 ^ k ≤ a ∧ a ≤ 1 ∧
        (∀ j, ((halve f t)^[k] (x, hi)).2 j = x j + a * (hi j - x j)) ∧
        ∀ j, ((halve f t)^[k] (x, hi)).1 j = x j + (a - 1 / 2 ^ k) * (hi j - x j) := by
  induction k with
  | zero => exact ⟨hh, hx, 1, by simp, le_rfl, fun j => by simp, fun j => by simp⟩
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    set s := (halve f t)^[k] (x, hi)
    obtain ⟨h1, h2, a, ha, ha1, h3, h4⟩ := ih
    have hp : (1 : ℝ) / 2 ^ k = 2 * (1 / 2 ^ (k + 1)) := by rw [pow_succ]; field_simp
    have hq : (0 : ℝ) < 1 / 2 ^ (k + 1) := by positivity
    have hm : ∀ j, s.1 j + 0.5 * (s.2 j - s.1 j) =
        x j + (a - 1 / 2 ^ (k + 1)) * (hi j - x j) := fun j => by
      rw [h3, h4, hp]; ring
    rw [halve]
    split_ifs with h
    · exact ⟨h, h2, a - 1 / 2 ^ (k + 1), by linarith, by linarith, hm, fun j => by
        rw [h4, hp]; ring⟩
    · exact ⟨h1, h, a, by linarith, ha1, h3, hm⟩

lemma bisect_spec {f : (Fin n → ℝ) → ℕ} {t : ℕ} {x hi : Fin n → ℝ} (hx : f x ≠ t) (hh : f hi = t) :
    f (bisect f t x hi) = t ∧ (∀ j, |bisect f t x hi j - x j| ≤ |hi j - x j|) ∧
      ∃ p, f p ≠ t ∧ gap (bisect f t x hi) p = gap hi x / 2 ^ 30 := by
  obtain ⟨h1, h2, a, ha, ha1, h3, h4⟩ := halve_spec hx hh 30
  have ha0 : (0 : ℝ) ≤ a := le_trans (by positivity) ha
  refine ⟨h1, fun j => ?_, _, h2, ?_⟩
  · rw [bisect, h3, add_sub_cancel_left, abs_mul, abs_of_nonneg ha0]
    exact mul_le_of_le_one_left (abs_nonneg _) ha1
  · have : ∀ j, (bisect f t x hi j - ((halve f t)^[30] (x, hi)).1 j) ^ 2 =
        (1 / 2 ^ 30) ^ 2 * (hi j - x j) ^ 2 := fun j => by rw [bisect, h3, h4]; ring
    rw [gap, sum_congr rfl fun j _ => this j, ← mul_sum, Real.sqrt_mul (by positivity),
      Real.sqrt_sq (by positivity), gap]
    ring

lemma undo_spec {f : (Fin n → ℝ) → ℕ} {t : ℕ} (x : Fin n → ℝ) (cols : List (Fin n))
    {p : Fin n → ℝ} (hp : f p = t) : f (undo f t x p cols) = t ∧
      (∀ j, undo f t x p cols j = p j ∨ undo f t x p cols j = x j) ∧
      ∀ j ∈ cols, (∀ v c, f (Function.update v j c) = f v) → undo f t x p cols j = x j := by
  induction cols generalizing p with
  | nil => exact ⟨hp, fun j => .inl rfl, by simp⟩
  | cons k ks ih =>
    have e : undo f t x p (k :: ks) = undo f t x (if f (Function.update p k (x k)) = t then
        Function.update p k (x k) else p) ks := rfl
    rw [e]
    split_ifs with h
    · obtain ⟨i1, i2, i3⟩ := ih h
      have hk : ∀ j, undo f t x (Function.update p k (x k)) ks j = p j ∨
          undo f t x (Function.update p k (x k)) ks j = x j := fun j => by
        rcases i2 j with h' | h'
        · by_cases hj : j = k
          · subst hj; right; simpa using h'
          · left; simpa [hj] using h'
        · exact .inr h'
      refine ⟨i1, hk, fun j hj hu => ?_⟩
      rcases List.mem_cons.mp hj with rfl | hj
      · rcases i2 j with h' | h'
        · simpa using h'
        · exact h'
      · exact i3 j hj hu
    · obtain ⟨i1, i2, i3⟩ := ih hp
      refine ⟨i1, i2, fun j hj hu => ?_⟩
      rcases List.mem_cons.mp hj with rfl | hj
      · exact absurd ((hu _ _).trans hp) h
      · exact i3 j hj hu

/-- What the last three steps make of the nearest drawn point `b`. -/
lemma tighten_spec {f : (Fin n → ℝ) → ℕ} {t : ℕ} {x b : Fin n → ℝ} (hx : f x ≠ t) (hb : f b = t) :
    let c := bisect f t x (undo f t x (bisect f t x b) (List.finRange n))
    f c = t ∧ gap c x ≤ gap b x ∧ (∃ p, f p ≠ t ∧ gap c p ≤ gap b x / 2 ^ 30) ∧
      ∀ j, (∀ v c, f (Function.update v j c) = f v) → c j = x j := by
  obtain ⟨h1, h2, -⟩ := bisect_spec hx hb
  obtain ⟨u1, u2, u3⟩ := undo_spec x (List.finRange n) h1
  obtain ⟨c1, c2, p, hp, hg⟩ := bisect_spec hx u1
  have hu (j) : |undo f t x (bisect f t x b) (List.finRange n) j - x j| ≤ |b j - x j| := by
    rcases u2 j with h | h <;> rw [h]
    · exact h2 j
    · simp
  refine ⟨c1, gap_mono fun j => (c2 j).trans (hu j), ⟨p, hp, ?_⟩, fun j hj => ?_⟩
  · rw [hg]
    exact div_le_div_of_nonneg_right (gap_mono hu) (by positivity)
  · have := c2 j
    rw [u3 j (List.mem_finRange j) hj, sub_self, abs_zero] at this
    exact sub_eq_zero.mp (abs_nonpos_iff.mp this)

/-- What `find` returns really has the wanted class, for every classifier and every draw. -/
theorem counterfactual_has_the_class (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ)
    (cands : List (Fin n → ℝ)) {c : Fin n → ℝ} (h : findCounterfactual f t x cands = some c) :
    f c = t := by
  rw [findCounterfactual] at h
  split_ifs at h with hx
  · exact Option.some.inj h ▸ hx
  · obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (tighten_spec hx (((closest_spec f t x cands none (by simp)).2 b hb).1)).1

/-- `find` gives up only if neither the start nor a drawn point has the class. -/
theorem counterfactual_none_iff (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ)
    (cands : List (Fin n → ℝ)) :
    findCounterfactual f t x cands = none ↔ f x ≠ t ∧ ∀ c ∈ cands, f c ≠ t := by
  rw [findCounterfactual]
  split_ifs with hx
  · simp [hx]
  · rw [Option.map_eq_none_iff, (closest_spec f t x cands none (by simp)).1]
    simp [hx]

/-- The answer is never farther from the start than any drawn point of the class, and it lies at
the border: a point of another class is at most a `2^30`-th of that distance away from it. -/
theorem counterfactual_is_near (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ)
    (cands : List (Fin n → ℝ)) {c : Fin n → ℝ} (h : findCounterfactual f t x cands = some c)
    (hx : f x ≠ t) {b : Fin n → ℝ} (hb : b ∈ cands) (hfb : f b = t) :
    gap c x ≤ gap b x ∧ ∃ p, f p ≠ t ∧ gap c p ≤ gap b x / 2 ^ 30 := by
  rw [findCounterfactual, if_neg hx] at h
  obtain ⟨d, hd, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨h1, -, h3⟩ := (closest_spec f t x cands none (by simp)).2 d hd
  obtain ⟨-, g1, ⟨p, hp, g2⟩, -⟩ := tighten_spec hx h1
  have hdb := h3 b hb hfb
  exact ⟨g1.trans hdb, p, hp, g2.trans (div_le_div_of_nonneg_right hdb (by positivity))⟩

/-- A feature that the classifier does not use keeps exactly its value. -/
theorem counterfactual_unused_feature {f : (Fin n → ℝ) → ℕ} {j : Fin n}
    (hj : ∀ v c, f (Function.update v j c) = f v) (t : ℕ) (x : Fin n → ℝ)
    (cands : List (Fin n → ℝ)) {c : Fin n → ℝ} (h : findCounterfactual f t x cands = some c) :
    c j = x j := by
  rw [findCounterfactual] at h
  split_ifs at h with hx
  · rw [Option.some.inj h]
  · obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (tighten_spec hx (((closest_spec f t x cands none (by simp)).2 b hb).1)).2.2.2 j hj

/-- Before the repair, one step: the slope of "not the class" (0 or 1) over `± ε`, plus the pull
back to the start; `η` is `step_size`. -/
noncomputable def oldStep (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ) (ε η : ℝ)
    (cur : Fin n → ℝ) : Fin n → ℝ := fun i =>
  let wrong := fun p => if f p = t then (0 : ℝ) else 1
  cur i - η * ((wrong (Function.update cur i (cur i + ε)) -
    wrong (Function.update cur i (cur i - ε))) / (2 * ε) + 0.001 * (2 * (cur i - x i)))

/-- Before the repair: `k = max_iter` steps, stop when the class is reached. -/
noncomputable def oldFind (f : (Fin n → ℝ) → ℕ) (t : ℕ) (x : Fin n → ℝ) (ε η : ℝ) :
    ℕ → (Fin n → ℝ) → Option (Fin n → ℝ)
  | 0, cur => if f cur = t then some cur else none
  | k + 1, cur => if f cur = t then some cur else oldFind f t x ε η k (oldStep f t x ε η cur)

/-- The old search never left a start whose class does not change within `ε = 1e-4` along one
column: no slope, no step, `None` for every number of steps and every step size. -/
theorem oldFind_never_leaves {f : (Fin n → ℝ) → ℕ} {t : ℕ} {x : Fin n → ℝ} {ε : ℝ} (hx : f x ≠ t)
    (h : ∀ i, f (Function.update x i (x i + ε)) ≠ t ∧ f (Function.update x i (x i - ε)) ≠ t)
    (η : ℝ) (k : ℕ) : oldFind f t x ε η k x = none := by
  have hs : oldStep f t x ε η x = x := funext fun i => by simp [oldStep, h i]
  induction k with
  | zero => simp [oldFind, hx]
  | succ k ih => rw [oldFind, if_neg hx, hs, ih]

/-- Class 1 is `x0 + x1 > 2`, the start `[1/2, 1/2]`: the old search returned `None`, whatever its
settings; the repaired one returns a point of class 1 as soon as one was drawn. -/
theorem counterfactual_old_and_new :
    let f : (Fin 2 → ℝ) → ℕ := fun p => if p 0 + p 1 > 2 then 1 else 0
    let x : Fin 2 → ℝ := fun _ => 1 / 2
    (∀ η k, oldFind f 1 x 1e-4 η k x = none) ∧
      ∀ cands, (∃ b ∈ cands, f b = 1) → ∃ c, findCounterfactual f 1 x cands = some c ∧ f c = 1 := by
  intro f x
  constructor
  · refine fun η k => oldFind_never_leaves (by norm_num [f, x]) (fun i => ?_) η k
    fin_cases i <;> norm_num [f, x]
  · rintro cands ⟨b, hb, hf⟩
    cases h : findCounterfactual f 1 x cands with
    | none => exact absurd hf (((counterfactual_none_iff f 1 x cands).mp h).2 b hb)
    | some c => exact ⟨c, rfl, counterfactual_has_the_class f 1 x cands h⟩

example : let f : (Fin 2 → ℝ) → ℕ := fun p => if p 0 + p 1 > 2 then 1 else 0
    let x : Fin 2 → ℝ := fun _ => 1 / 2
    ∃ c, findCounterfactual f 1 x [![5, 5], ![2, 1]] = some c ∧ f c = 1 ∧
      gap c x ≤ gap ![2, 1] x := by
  intro f x
  have hb : f ![2, 1] = 1 := by norm_num [f]
  obtain ⟨c, hc, h1⟩ := counterfactual_old_and_new.2 [![5, 5], ![2, 1]] ⟨![2, 1], by simp, hb⟩
  exact ⟨c, hc, h1, (counterfactual_is_near f 1 x _ hc (by norm_num [f, x]) (by simp) hb).1⟩

example (x c : Fin 2 → ℝ) (cands : List (Fin 2 → ℝ))
    (h : findCounterfactual (fun p => if p 0 > 2 then 1 else 0) 1 x cands = some c) : c 1 = x 1 :=
  counterfactual_unused_feature (fun v c => by simp) 1 x cands h

end ProvableContracts.Explain
