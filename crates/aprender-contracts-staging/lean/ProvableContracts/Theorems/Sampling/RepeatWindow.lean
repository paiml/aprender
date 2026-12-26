import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import ProvableContracts.Theorems.Sampling.SeededDraw

/-!
# The repeat penalty over its window, and the settings that change nothing

`penalize` follows `apply_repeat_penalty` in `aprender-serve`: it returns at once where there is
nothing to do, else it walks through the last `n` tokens and lowers the logit of each one it has not
seen. The numbers are real numbers: rounding, NaN and infinite logits are left out.
-/

namespace ProvableContracts.Sampling.RepeatWindow

open ProvableContracts.Sampling.SeededDraw

/-- The penalty on one logit -/
noncomputable def lower (ρ x : ℝ) : ℝ := if x ≤ 0 then x * ρ else x / ρ

/-- The loop over the window: `v` logits, and the tokens seen so far -/
noncomputable def pass (ρ : ℝ) (v : ℕ) : List ℕ → List ℕ → (ℕ → ℝ) → ℕ → ℝ
  | [], _, l => l
  | t :: ts, seen, l =>
    if t < v ∧ t ∉ seen then pass ρ v ts (t :: seen) (Function.update l t (lower ρ (l t)))
    else pass ρ v ts seen l

/-- The last `n` tokens -/
def window (recent : List ℕ) (n : ℕ) : List ℕ := recent.drop (recent.length - n)

open Classical in
noncomputable def penalize (ρ : ℝ) (v : ℕ) (recent : List ℕ) (n : ℕ) (l : ℕ → ℝ) : ℕ → ℝ :=
  if ρ = 1 ∨ n = 0 ∨ recent = [] then l else pass ρ v (window recent n) [] l

theorem lower_one (x : ℝ) : lower 1 x = x := by unfold lower; split <;> simp

theorem pass_spec (ρ : ℝ) (v : ℕ) (ts : List ℕ) : ∀ (seen : List ℕ) (l : ℕ → ℝ) (i : ℕ),
    pass ρ v ts seen l i = if i < v ∧ i ∈ ts ∧ i ∉ seen then lower ρ (l i) else l i := by
  induction ts with
  | nil => intro seen l i; simp [pass]
  | cons t ts ih =>
    intro seen l i
    unfold pass
    by_cases ht : t < v ∧ t ∉ seen
    · rw [if_pos ht, ih]
      by_cases hi : i = t
      · subst hi; simp [ht.1, ht.2]
      · simp [hi]
    · rw [if_neg ht, ih]
      by_cases hi : i = t
      · subst hi
        have h1 : ¬(i < v ∧ i ∈ ts ∧ i ∉ seen) := fun h => ht ⟨h.1, h.2.2⟩
        have h2 : ¬(i < v ∧ i ∈ i :: ts ∧ i ∉ seen) := fun h => ht ⟨h.1, h.2.2⟩
        rw [if_neg h1, if_neg h2]
      · simp [hi]

/-- Each token of the window is lowered once, however often it stands there, and no other logit
changes. The early return is no exception. -/
theorem lowers_the_window_once (ρ : ℝ) (v : ℕ) (recent : List ℕ) (n : ℕ) (l : ℕ → ℝ) (i : ℕ) :
    penalize ρ v recent n l i =
      if i < v ∧ i ∈ window recent n then lower ρ (l i) else l i := by
  unfold penalize
  split
  · next h =>
    rcases h with rfl | rfl | rfl
    · simp [lower_one]
    · simp [window]
    · simp [window]
  · simp [pass_spec]

/-- A penalty of 1, an empty window and an empty text leave every logit as it is. -/
theorem no_penalty_changes_nothing (ρ : ℝ) (v : ℕ) (recent : List ℕ) (n : ℕ) (l : ℕ → ℝ)
    (h : ρ = 1 ∨ n = 0 ∨ recent = []) : penalize ρ v recent n l = l := by
  unfold penalize; rw [if_pos h]

/-- A repeated token with a positive logit falls behind a token `u` outside the window when the
penalty takes it below the logit of `u`: it is not the largest any more. -/
theorem repeated_token_falls_behind {ρ : ℝ} {v : ℕ} {recent : List ℕ} {n : ℕ} {l : ℕ → ℝ}
    {t u : ℕ} (ht : t < v) (hw : t ∈ window recent n) (hu : u ∉ window recent n) (h0 : 0 < l t)
    (h : l t / ρ < l u) : penalize ρ v recent n l t < penalize ρ v recent n l u := by
  rw [lowers_the_window_once, lowers_the_window_once, if_pos ⟨ht, hw⟩, if_neg (fun h => hu h.2),
    lower, if_neg (not_le.2 h0)]
  exact h

/-- With `u` in the window too this is false: at a penalty of 2 the logits 4 and 3 become 2 and
3/2. The contract had promised it. -/
theorem both_in_the_window_keep_their_order :
    ∃ (l : ℕ → ℝ), l 0 / 2 < l 1 ∧ penalize 2 2 [0, 1] 2 l 1 < penalize 2 2 [0, 1] 2 l 0 := by
  have h : (4 : ℝ) / 2 < 3 ∧ (3 : ℝ) / 2 < 4 / 2 ∧ ¬(3 : ℝ) ≤ 0 ∧ ¬(4 : ℝ) ≤ 0 := by norm_num
  refine ⟨fun i => if i = 0 then 4 else 3, h.1, ?_⟩
  rw [lowers_the_window_once, lowers_the_window_once]
  simpa [window, lower, h.2.2.1, h.2.2.2] using h.2.1

/-- Top-k off or not below the number of tokens, and top-p off: every token is kept, and the draw is
the one from the temperature alone. -/
theorem neutral_settings_keep_all {T p : ℝ} {k : ℕ} {xs : Tokens} (hk : k = 0 ∨ xs.length ≤ k)
    (hp : p ≤ 0 ∨ 1 ≤ p) : kept T k p xs = xs ∧ ∀ r, draw T k p r xs = draw T 0 1 r xs := by
  have h : ∀ {k : ℕ} {p : ℝ}, (k = 0 ∨ xs.length ≤ k) → (p ≤ 0 ∨ 1 ≤ p) → kept T k p xs = xs := by
    intro k p hk hp
    rw [top_k_alone hp]
    split
    · rfl
    · next h0 => exact List.take_of_length_le (hk.resolve_left h0)
  refine ⟨h hk hp, fun r => ?_⟩
  unfold draw
  rw [h hk hp, h (Or.inl rfl) (Or.inr le_rfl)]

/-- At temperature 1 the probabilities are the softmax of the logits themselves. -/
theorem temperature_one (xs : Tokens) :
    probs 1 xs = xs.map fun x => (x.1, Real.exp x.2 / (xs.map fun y => Real.exp y.2).sum) := by
  simp [probs]

end ProvableContracts.Sampling.RepeatWindow
