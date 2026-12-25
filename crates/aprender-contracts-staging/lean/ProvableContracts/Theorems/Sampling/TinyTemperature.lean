import ProvableContracts.Defs.Softmax
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Sampling at a Temperature Close to Zero

A sampled step draws from `softmax (x / T)`. In 32-bit floats `x / T` does not fit any more once `T`
is small enough (about 1e-37 for the logits of a language model). `scaled` in
`crates/aprender-serve/src/sampling.rs` then divides `x - m` instead, with `m` the largest logit.

Proved here, over the real numbers:

- the distribution is the same, for every `m` and every `T` (`same_distribution`),
- the shift does what it is for: the largest quotient becomes 0 and no other is above it
  (`shifted_quotients`),
- it is a distribution: every probability is above 0 and at most 1, the sum is 1 (`probabilities`),
- a token below the largest logit has at most the probability `exp (-(m - x i) / T)`
  (`weight_below_the_largest`), so writing 0 for it where the quotient does not fit loses no more
  than that,
- the likeliest token takes all but `n * exp (-d / T)` when it leads by `d`
  (`likeliest_takes_the_rest`), and equal logits have equal probabilities (`equal_logits_share`),
- setting a quotient that is too low for an f32 to the lowest f32 moves no probability by more than
  next to nothing (`clamp_moves_next_to_nothing`),
- so the values `scaled` gives have the softmax of `x / T` up to next to nothing
  (`program_moves_next_to_nothing`, `scaled_moves_next_to_nothing`).

`same_distribution` is true for every `m`, so it does not show which number is taken off, or that it
is taken off and not added. `shifted_quotients`, `program_moves_next_to_nothing` and the table do.

The exponential of a real number cannot be computed, so the table of cases (`cases`) covers what
comes before it: the shift, the division and the floor.

Not here: the roundings of 32-bit floats, logits that are not finite, and the filters top-k and
top-p.

## Obligation

`sampling-algorithms-v1 / SA-INV-010`.
-/

namespace ProvableContracts.TinyTemperature

open Finset ProvableContracts.Softmax

/-- The logits with `m` taken off, divided by the temperature. -/
noncomputable def shiftScale {n : ℕ} (x : RVec n) (m T : ℝ) : RVec n :=
  fun i => (x i - m) / T

/-- Taking the same number off every logit before the division changes no probability. -/
theorem same_distribution {n : ℕ} (x : RVec n) (m T : ℝ) (i : Fin n) :
    softmax (shiftScale x m T) i = softmax (fun j => x j / T) i := by
  simp only [softmax, shiftScale, sub_div, Real.exp_sub, ← sum_div]
  exact div_div_div_cancel_right₀ (Real.exp_ne_zero _) _ _

/-- What the shift is for: with the largest logit `x k` taken off, its quotient is 0 and no other is
    above it, so every quotient fits an f32 from above. `same_distribution` holds for any `m`, of
    either sign; this one needs the largest logit, and needs it taken off. -/
theorem shifted_quotients {n : ℕ} (x : RVec n) {T : ℝ} (hT : 0 < T) (k : Fin n)
    (hk : ∀ j, x j ≤ x k) :
    shiftScale x (x k) T k = 0 ∧ ∀ j, shiftScale x (x k) T j ≤ 0 :=
  ⟨by simp [shiftScale], fun j => div_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (hk j)) hT.le⟩

/-- What is drawn from is a distribution. -/
theorem probabilities {n : ℕ} (x : RVec (n + 1)) (m T : ℝ) :
    (∀ i, 0 < softmax (shiftScale x m T) i ∧ softmax (shiftScale x m T) i ≤ 1) ∧
      ∑ i, softmax (shiftScale x m T) i = 1 := by
  have hpos : 0 < ∑ j, Real.exp (shiftScale x m T j) :=
    sum_pos (fun j _ => Real.exp_pos _) univ_nonempty
  refine ⟨fun i => ⟨div_pos (Real.exp_pos _) hpos, (div_le_one hpos).mpr ?_⟩, ?_⟩
  · exact single_le_sum (f := fun j => Real.exp (shiftScale x m T j))
      (fun j _ => (Real.exp_pos _).le) (mem_univ i)
  · simp only [softmax]
    rw [← sum_div, div_self hpos.ne']

/-- A token has at most the probability `exp (-(x k - x i) / T)`, for any token `k`. With `k` the
    likeliest token this is what is lost where the program writes 0. -/
theorem weight_below_the_largest {n : ℕ} (x : RVec n) (T : ℝ) (k i : Fin n) :
    softmax (shiftScale x (x k) T) i ≤ Real.exp (-(x k - x i) / T) := by
  have hone : (1 : ℝ) ≤ ∑ j, Real.exp (shiftScale x (x k) T j) := by
    have h := single_le_sum (f := fun j => Real.exp (shiftScale x (x k) T j))
      (fun j _ => (Real.exp_pos _).le) (mem_univ k)
    simpa [shiftScale] using h
  have hexp : shiftScale x (x k) T i = -(x k - x i) / T := by
    simp only [shiftScale]
    ring
  rw [softmax, hexp]
  exact div_le_self (Real.exp_pos _).le hone

/-- The likeliest token `k`, ahead of every other by at least `d`, takes all but
    `n * exp (-d / T)`: at a temperature close to 0 the draw is the greedy choice. -/
theorem likeliest_takes_the_rest {n : ℕ} (x : RVec (n + 1)) {T d : ℝ} (hT : 0 < T)
    (k : Fin (n + 1)) (hd : ∀ j, j ≠ k → x j + d ≤ x k) :
    1 - n * Real.exp (-d / T) ≤ softmax (shiftScale x (x k) T) k := by
  have hrest : ∑ j ∈ univ.erase k, softmax (shiftScale x (x k) T) j ≤
      n * Real.exp (-d / T) := by
    have h := sum_le_card_nsmul (univ.erase k) (softmax (shiftScale x (x k) T))
      (Real.exp (-d / T)) (fun j hj => by
        refine (weight_below_the_largest x T k j).trans (Real.exp_le_exp.mpr ?_)
        have hlead := hd j (ne_of_mem_erase hj)
        exact div_le_div_of_nonneg_right (by linarith) hT.le)
    simpa [card_erase_of_mem] using h
  have hsum := (probabilities x (x k) T).2
  rw [← add_sum_erase _ _ (mem_univ k)] at hsum
  linarith

/-- Tokens with the same logit have the same probability, the largest ones included. -/
theorem equal_logits_share {n : ℕ} (x : RVec n) (m T : ℝ) {i j : Fin n} (h : x i = x j) :
    softmax (shiftScale x m T) i = softmax (shiftScale x m T) j := by
  simp only [softmax, shiftScale, h]

/-- A quotient below `-M` is set to `-M`, as `scaled` does with `M` the largest 32-bit float. No
    probability moves by more than `n * exp (-(M + q k))`, for any token `k`: next to nothing, as
    long as the largest quotient is not itself close to `-M`. -/
theorem clamp_moves_next_to_nothing {n : ℕ} (q : RVec n) (M : ℝ) (k i : Fin n) :
    |softmax (fun j => max (q j) (-M)) i - softmax q i| ≤ n * Real.exp (-(M + q k)) := by
  have hn : (1 : ℝ) ≤ n := by exact_mod_cast (Fin.pos i)
  set S := ∑ j, Real.exp (q j) with hS
  set S' := ∑ j, Real.exp (max (q j) (-M)) with hS'
  have hk : Real.exp (q k) ≤ S :=
    single_le_sum (f := fun j => Real.exp (q j)) (fun j _ => (Real.exp_pos _).le) (mem_univ k)
  have hpos : 0 < S := (Real.exp_pos _).trans_le hk
  have low : ∀ j, Real.exp (q j) ≤ Real.exp (max (q j) (-M)) :=
    fun j => Real.exp_le_exp.2 (le_max_left _ _)
  have high : ∀ j, Real.exp (max (q j) (-M)) ≤ Real.exp (q j) + Real.exp (-M) := by
    intro j
    rcases max_choice (q j) (-M) with h | h <;> rw [h]
    · linarith [Real.exp_pos (-M)]
    · linarith [Real.exp_pos (q j)]
  have hSS : S ≤ S' := sum_le_sum fun j _ => low j
  have hSn : S' ≤ S + n * Real.exp (-M) := by
    refine (sum_le_sum fun j _ => high j).trans_eq ?_
    simp [sum_add_distrib, hS]
  have hpos' : 0 < S' := hpos.trans_le hSS
  have hi : Real.exp (q i) ≤ S :=
    single_le_sum (f := fun j => Real.exp (q j)) (fun j _ => (Real.exp_pos _).le) (mem_univ i)
  have bound : Real.exp (-M) / S ≤ Real.exp (-(M + q k)) := by
    rw [div_le_iff₀ hpos]
    calc Real.exp (-M) = Real.exp (-(M + q k)) * Real.exp (q k) := by
          rw [← Real.exp_add]; congr 1; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hk (Real.exp_pos _).le
  have hE := Real.exp_pos (-M)
  have goal : |softmax (fun j => max (q j) (-M)) i - softmax q i| ≤
      n * (Real.exp (-M) / S) := by
    change |Real.exp (max (q i) (-M)) / S' - Real.exp (q i) / S| ≤ _
    rw [abs_le]
    constructor
    · have h1 : Real.exp (q i) / S' ≤ Real.exp (max (q i) (-M)) / S' :=
        div_le_div_of_nonneg_right (low i) hpos'.le
      have h2 : Real.exp (q i) / S - Real.exp (q i) / S' ≤ n * (Real.exp (-M) / S) := by
        have e : Real.exp (q i) / S - Real.exp (q i) / S' =
            Real.exp (q i) / S' * ((S' - S) / S) := by
          field_simp
        have h3 : Real.exp (q i) / S' ≤ 1 := (div_le_one hpos').2 (hi.trans hSS)
        have h4 : (S' - S) / S ≤ n * (Real.exp (-M) / S) := by
          rw [← mul_div_assoc]
          exact div_le_div_of_nonneg_right (by linarith) hpos.le
        have h5 : 0 ≤ (S' - S) / S := div_nonneg (by linarith) hpos.le
        rw [e]
        exact (mul_le_of_le_one_left h5 h3).trans h4
      linarith
    · have h1 : Real.exp (max (q i) (-M)) / S' ≤ (Real.exp (q i) + Real.exp (-M)) / S :=
        div_le_div₀ (by positivity) (high i) hpos hSS
      have h2 : Real.exp (-M) / S ≤ n * (Real.exp (-M) / S) :=
        le_mul_of_one_le_left (by positivity) hn
      rw [add_div] at h1
      linarith
  exact goal.trans (mul_le_mul_of_nonneg_left bound (by linarith))

/-- The assumptions of `likeliest_takes_the_rest` can be met: a lead of 7.5 at temperature 1/10
    leaves at most `2 * exp (-75)` for the two other tokens. -/
example : 1 - (2 : ℕ) * Real.exp (-7.5 / (1 / 10)) ≤
    softmax (shiftScale ![2, 9.5, -1] 9.5 (1 / 10)) (1 : Fin 3) := by
  refine likeliest_takes_the_rest ![2, 9.5, -1] (by norm_num) 1 fun j hj => ?_
  fin_cases j <;> simp_all <;> norm_num

/-! ### The program

`scaled` takes the largest logit off where its quotient does not fit, and sets every quotient into
the range from `-M` to `M`. It is written for any field, so that the table below can be computed
over the rational numbers. -/

section
variable {K : Type*} [Field K] [LinearOrder K]

/-- What is taken off: nothing, or the largest logit where its quotient does not fit -/
def shift (M T top : K) : K := if -M < top / T ∧ top / T ≤ M then 0 else top

/-- One logit `x`, with `m` taken off -/
def entry (M T m x : K) : K := max (min ((x - m) / T) M) (-M)

/-- `scaled` on a list of logits -/
def scaled (M T : K) (xs : List K) : List K :=
  xs.map (entry M T (shift M T (xs.tail.foldl max (xs.headD 0))))

omit [Field K] in
/-- The fold of `scaled` gives the largest value. -/
theorem foldl_max_is_largest {m : K} : ∀ (l : List K) (a : K), a ≤ m → (∀ b ∈ l, b ≤ m) →
    m = a ∨ m ∈ l → l.foldl max a = m
  | [], a, _, _, h => by simpa [eq_comm] using h
  | b :: l, a, ha, hl, h => by
    rw [List.foldl_cons]
    refine foldl_max_is_largest l _ (max_le ha (hl b (by simp)))
      (fun c hc => hl c (List.mem_cons_of_mem _ hc)) ?_
    rcases h with h | h
    · exact Or.inl (h ▸ (max_eq_left (h ▸ hl b (by simp))).symm)
    · rcases List.mem_cons.1 h with h | h
      · exact Or.inl (h ▸ (max_eq_right (h ▸ ha)).symm)
      · exact Or.inr h

/-- `scaled` shifts by the largest logit, wherever it stands. -/
theorem scaled_takes_the_largest {n : ℕ} (M T : K) (x : Fin (n + 1) → K) (k : Fin (n + 1))
    (hk : ∀ j, x j ≤ x k) :
    scaled M T (List.ofFn x) = List.ofFn fun j => entry M T (shift M T (x k)) (x j) := by
  have h : (List.ofFn x).tail.foldl max ((List.ofFn x).headD 0) = x k := by
    rw [List.ofFn_succ]
    refine foldl_max_is_largest _ _ (hk 0) (fun b hb => ?_) ?_
    · obtain ⟨j, rfl⟩ := List.mem_ofFn.1 hb
      exact hk _
    · refine Fin.cases (Or.inl rfl) (fun j => Or.inr (List.mem_ofFn.2 ⟨j, rfl⟩)) k
  rw [scaled, h, List.map_ofFn]
  rfl

end

/-- What the program draws from is the softmax of `x / T`: no probability is off by more than
`n * exp (-(M + q))`, with `q` the largest quotient after the shift. Where the shift is made `q` is
0. `k` is the likeliest token. -/
theorem program_moves_next_to_nothing {n : ℕ} (x : RVec n) {M T : ℝ} (hM : 0 ≤ M) (hT : 0 < T)
    (k : Fin n) (hk : ∀ j, x j ≤ x k) (i : Fin n) :
    |softmax (fun j => entry M T (shift M T (x k)) (x j)) i - softmax (fun j => x j / T) i| ≤
      n * Real.exp (-(M + (x k - shift M T (x k)) / T)) := by
  have fits : ∀ j, (x j - shift M T (x k)) / T ≤ M := by
    intro j
    unfold shift
    split_ifs with h
    · rw [sub_zero]
      exact (div_le_div_of_nonneg_right (hk j) hT.le).trans h.2
    · exact (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (hk j)) hT.le).trans hM
  have e : (fun j => entry M T (shift M T (x k)) (x j)) =
      fun j => max (shiftScale x (shift M T (x k)) T j) (-M) := by
    funext j
    rw [entry, min_eq_left (fits j), shiftScale]
  rw [e, ← same_distribution x (shift M T (x k)) T i]
  exact clamp_moves_next_to_nothing (shiftScale x (shift M T (x k)) T) M k i

/-- The same for the values `q` that `scaled` gives for the logits `x`. -/
theorem scaled_moves_next_to_nothing {n : ℕ} (x q : RVec (n + 1)) {M T : ℝ} (hM : 0 ≤ M)
    (hT : 0 < T) (k : Fin (n + 1)) (hk : ∀ j, x j ≤ x k)
    (hq : scaled M T (List.ofFn x) = List.ofFn q) (i : Fin (n + 1)) :
    |softmax q i - softmax (fun j => x j / T) i| ≤
      (n + 1 : ℕ) * Real.exp (-(M + (x k - shift M T (x k)) / T)) := by
  rw [scaled_takes_the_largest M T x k hk] at hq
  rw [← List.ofFn_injective hq]
  exact program_moves_next_to_nothing x hM hT k hk i

/-- The largest 32-bit float -/
def maxF32 : ℚ := (2 ^ 24 - 1) * 2 ^ 104

/-- The table of cases that the Rust test reads too: logits, `e` for the temperature `2 ^ (-e)`, and
`(a, b)` for each value `a * 2 ^ b` that `scaled` gives -/
def cases : List (List ℤ × ℕ × List (ℤ × ℕ)) :=
  [([2, 9, -1, 9], 0, [(2, 0), (9, 0), (-1, 0), (9, 0)]),
   ([2, 9, -1, 9], 124, [(2, 124), (9, 124), (-1, 124), (9, 124)]),
   ([2, 9, -1, 9], 125, [(-7, 125), (0, 0), (-16777215, 104), (0, 0)]),
   ([2, 9, -1, 9], 149, [(-16777215, 104), (0, 0), (-16777215, 104), (0, 0)]),
   ([-3, -1, -2], 126, [(-3, 126), (-1, 126), (-2, 126)]),
   ([-3, -1, -2], 127, [(-16777215, 104), (-1, 127), (-16777215, 104)]),
   ([-3, -1, -2], 128, [(-16777215, 104), (0, 0), (-16777215, 104)]),
   ([-5, 0, -7], 140, [(-16777215, 104), (0, 0), (-16777215, 104)]),
   ([1, -300], 120, [(1, 120), (-16777215, 104)]),
   ([1], 128, [(0, 0)]),
   ([-16777215, -16777216], 104, [(0, 0), (-1, 104)])]

theorem cases_hold : ∀ c ∈ cases, scaled maxF32 (1 / 2 ^ c.2.1) (c.1.map Int.cast) =
    c.2.2.map fun v => (v.1 : ℚ) * 2 ^ v.2 := by
  decide +kernel

end ProvableContracts.TinyTemperature
