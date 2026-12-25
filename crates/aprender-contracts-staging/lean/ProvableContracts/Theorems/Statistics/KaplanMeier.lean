import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# The median of a Kaplan-Meier curve

`kaplan_meier` multiplies `(n - d) / n` over the event times, `n` subjects at risk and `d` events,
and the median is the first time with a product of at most 1/2. The program rounds each product, so
a value that is 1/2 can come out a little above it. The rule is now "at most 1/2 + τ".
-/

namespace ProvableContracts.Statistics.KaplanMeier

/-- The product for a sample without censoring: after `d` events `n - d` subjects are at risk -/
noncomputable def curve : ℕ → List ℕ → ℝ
  | _, [] => 1
  | n, d :: ds => (n - d) / n * curve (n - d) ds

/-- Without censoring the curve is the share of the subjects that is left -/
theorem curve_is_share {n : ℕ} (hn : 0 < n) {ds : List ℕ} (h : ds.sum ≤ n) :
    curve n ds = (n - ds.sum : ℕ) / n := by
  induction ds generalizing n with
  | nil =>
    have : (n : ℝ) ≠ 0 := by positivity
    simp [curve, this]
  | cons d ds ih =>
    rw [List.sum_cons] at h
    have hn' : (n : ℝ) ≠ 0 := by positivity
    have hd : ((n - d : ℕ) : ℝ) = n - d := Nat.cast_sub (by omega)
    rcases Nat.eq_zero_or_pos (n - d) with h0 | h0
    · have h1 : n - (d + ds.sum) = 0 := by omega
      rw [curve, ← hd, h0, List.sum_cons, h1]
      simp
    · have h0' : ((n - d : ℕ) : ℝ) ≠ 0 := by positivity
      rw [curve, ih h0 (by omega), ← hd, List.sum_cons, Nat.sub_sub]
      field_simp

/-- A share above 1/2 is above it by at least `1 / (2 n)`: there is nothing just above 1/2 -/
theorem gap {k n : ℕ} (hn : 0 < n) (h : (1 : ℝ) / 2 < k / n) :
    (1 : ℝ) / 2 + 1 / (2 * n) ≤ k / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [lt_div_iff₀ hn'] at h
  have h1 : n + 1 ≤ 2 * k := by
    have : (n : ℝ) < 2 * k := by linarith
    exact_mod_cast this
  have h2 : (n : ℝ) + 1 ≤ 2 * k := by exact_mod_cast h1
  have e : (1 : ℝ) / 2 + 1 / (2 * n) = (n + 1) / 2 / n := by field_simp
  rw [e]
  exact div_le_div_of_nonneg_right (by linarith) hn'.le

/-- With or without censoring: a computed value `c` within `τ` of a curve at most 1/2 is found, and
what is found belongs to a curve of at most `1/2 + 2 τ` -/
theorem found {s c τ : ℝ} (h : |c - s| ≤ τ) :
    (s ≤ 1 / 2 → c ≤ 1 / 2 + τ) ∧ (c ≤ 1 / 2 + τ → s ≤ 1 / 2 + 2 * τ) := by
  obtain ⟨h1, h2⟩ := abs_le.1 h
  constructor <;> intro <;> linarith

/-- Without censoring the rule with `τ = 10⁻⁹` decides as exact numbers do, for up to 200 million
subjects, when rounding moved the product by at most `τ` -/
theorem rule_is_exact {n : ℕ} (hn : 0 < n) (hmax : n ≤ 200000000) {ds : List ℕ}
    (hd : ds.sum ≤ n) {c : ℝ} (hc : |c - curve n ds| ≤ 1 / 10 ^ 9) :
    c ≤ 1 / 2 + 1 / 10 ^ 9 ↔ curve n ds ≤ 1 / 2 := by
  refine ⟨fun h => ?_, (found hc).1⟩
  by_contra hs
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hm : (n : ℝ) ≤ 200000000 := by exact_mod_cast hmax
  rw [curve_is_share hn hd] at hs hc
  have h1 := gap hn (not_le.1 hs)
  have h2 : (1 : ℝ) / 400000000 ≤ 1 / (2 * n) :=
    one_div_le_one_div_of_le (by positivity) (by linarith)
  have h3 := (abs_le.1 hc).1
  norm_num at h h1 h2 h3
  linarith

/-! ### The table of cases that the Rust test reads too -/

/-- The place, counted from 1, of the first time with a curve of at most `1/2 + τ`, in exact
numbers. A time has `d` events and `c` censored; `n` subjects are at risk and `s` is the curve
before it. The censored ones of a time are still at risk there. -/
def firstFrom (τ : ℚ) : ℕ → ℚ → ℕ → List (ℕ × ℕ) → List ℕ
  | _, _, _, [] => []
  | i, s, n, (d, c) :: rest =>
    if s * ((n - d) / n) ≤ 1 / 2 + τ then [i]
    else firstFrom τ (i + 1) (s * ((n - d) / n)) (n - (d + c)) rest

/-- Subjects; the first times, each with its events and its censored; how many times with one event
follow; the place of the median, `[]` if there is none -/
def cases : List (ℕ × List (ℕ × ℕ) × ℕ × List ℕ) :=
  [(24, [], 24, [12]),
   (38, [], 38, [19]),
   (22, [(4, 0), (7, 0)], 11, [2]),
   (61, [], 61, [31]),
   (4, [], 4, [2]),
   (23, [], 23, [12]),
   (6, [(1, 1)], 4, [3]),
   (8, [(2, 3)], 3, [2]),
   (4, [(1, 3)], 0, [])]

/-- The place of the median in a row, by the rule "at most `1/2 + τ`" -/
def median (τ : ℚ) (c : ℕ × List (ℕ × ℕ) × ℕ × List ℕ) : List ℕ :=
  firstFrom τ 1 1 c.1 (c.2.1 ++ List.replicate c.2.2.1 (1, 0))

/-- Each row, for the exact rule and for the rule of the program: they agree there -/
theorem cases_hold :
    ∀ c ∈ cases, median 0 c = c.2.2.2 ∧ median (1 / 1000000000) c = c.2.2.2 := by
  decide +kernel

end ProvableContracts.Statistics.KaplanMeier
