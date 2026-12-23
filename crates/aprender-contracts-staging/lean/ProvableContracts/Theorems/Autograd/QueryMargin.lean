import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Margin Sampling Score

Models `MarginSampling::score` (`impl QueryStrategy for MarginSampling`) in
`crates/aprender-core/src/active_learning.rs` and equation `margin_score` in
`contracts/active-learning-v1.yaml`: sort `p` descending, `assert!(!sorted.is_empty())`,
`second = sorted.get(1).unwrap_or(0.0)`, return `1.0 - (sorted[0] - second)`.
The code does not check `[0, 1]` bounds or sum `1`; `NaN` breaks sorting and is outside these
theorems. All statements are over `ℝ`; `f32` rounding and code fidelity are tested, not proved.
-/

namespace ProvableContracts.Autograd

open scoped Classical

/-- Margin score on descending `p`: `1 - (p[0] - p[1])`, missing entries defaulting to `0`. -/
noncomputable def queryMargin (p : List ℝ) : ℝ := 1 - (p.getD 0 0 - p.getD 1 0)

private theorem list_sum_nonneg : ∀ {l : List ℝ}, (∀ x ∈ l, 0 ≤ x) → 0 ≤ l.sum
  | [], _ => le_refl 0
  | _ :: _, h => add_nonneg (h _ (by simp)) (list_sum_nonneg fun _ hy => h _ (by simp [hy]))

private theorem perm_sum_eq {l₁ l₂ : List ℝ} (h : List.Perm l₁ l₂) : l₁.sum = l₂.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.sum_cons, ih]
  | swap _ _ _ => simp only [List.sum_cons]; rw [add_left_comm]
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

private theorem head_eq_one_iff_mem_one :
    ∀ {p : List ℝ}, p ≠ [] → p.Pairwise (· ≥ ·) →
      (∀ x ∈ p, x ≤ 1) → (p.getD 0 0 = 1 ↔ (1 : ℝ) ∈ p)
  | [], hne, _, _ => absurd rfl hne
  | a :: t, _, hsort, hle =>
    ⟨fun ha => by have : a = 1 := (by simpa using ha); rw [this]; exact List.Mem.head t,
     fun hm => (List.mem_cons.mp hm).elim (fun h => by simpa using h.symm) fun h => by
       have : a = 1 := le_antisymm (hle a (by simp)) ((List.pairwise_cons.mp hsort).1 1 h)
       simpa using this⟩

/-- Models `MarginSampling::score` in `crates/aprender-core/src/active_learning.rs` after sorting.
`hne`: non-empty (code panics at `assert!(!sorted.is_empty())` if empty); `hsort`: sorted
descending (for non-`NaN`); `hbounds`, `hsum`: entries in `[0, 1]` summing to `1` (unchecked in
code, which can otherwise return values outside `[0, 1]`). -/
theorem queryMargin_mem_Icc (p : List ℝ) (hne : p ≠ []) (hsort : p.Pairwise (· ≥ ·))
    (hbounds : ∀ x ∈ p, 0 ≤ x ∧ x ≤ 1) (hsum : p.sum = 1) :
    0 ≤ queryMargin p ∧ queryMargin p ≤ 1 := by
  rcases p with _ | ⟨a, _ | ⟨b, t⟩⟩
  · exact absurd rfl hne
  · have : a = 1 := by simpa using hsum
    simp [queryMargin, this]
  · have hab : b ≤ a := (List.pairwise_cons.mp hsort).1 b (List.Mem.head t)
    have hb : 0 ≤ b := (hbounds b (by simp)).1
    have ht : 0 ≤ t.sum := list_sum_nonneg fun x hx => (hbounds x (by simp [hx])).1
    have hs : a + (b + t.sum) = 1 := by simpa only [List.sum_cons] using hsum
    have hm : queryMargin (a :: b :: t) = 1 - (a - b) := by simp [queryMargin]
    constructor <;> linarith
example : 0 ≤ queryMargin [3 / 4, 1 / 4] ∧ queryMargin [3 / 4, 1 / 4] ≤ 1 :=
  queryMargin_mem_Icc [3 / 4, 1 / 4] (by simp) (by simp; norm_num)
    (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> constructor <;> norm_num)
    (by simp only [List.sum_cons, List.sum_nil]; norm_num)

/-- Models the zero-score iff of `MarginSampling::score` in
`crates/aprender-core/src/active_learning.rs`. `hnonneg`, `hsum`: nonnegative entries summing to
`1` (unchecked in code; e.g. `[1, 0.5]` gives `0.5`, `[1.5, 0.5, -1]` gives `0`). Sorting is not
needed for `p.getD 0 0` (only for `1 ∈ p` in `queryMargin_of_unsorted`); `p ≠ []` follows. -/
theorem queryMargin_eq_zero_iff (p : List ℝ) (hnonneg : ∀ x ∈ p, 0 ≤ x) (hsum : p.sum = 1) :
    queryMargin p = 0 ↔ p.getD 0 0 = 1 := by
  rcases p with _ | ⟨a, _ | ⟨b, t⟩⟩
  · simp only [List.sum_nil] at hsum; norm_num at hsum
  · have hm : queryMargin [a] = 1 - a := by simp [queryMargin]
    have h0 : [a].getD 0 0 = a := by simp
    constructor <;> intro h <;> linarith
  · have hb : 0 ≤ b := hnonneg b (by simp)
    have ht : 0 ≤ t.sum := list_sum_nonneg fun x hx => hnonneg x (by simp [hx])
    have hs : a + (b + t.sum) = 1 := by simpa only [List.sum_cons] using hsum
    have hm : queryMargin (a :: b :: t) = 1 - (a - b) := by simp [queryMargin]
    have h0 : (a :: b :: t).getD 0 0 = a := by simp
    constructor <;> intro h <;> linarith
example : queryMargin [1, 0] = 0 ↔ ([1, 0] : List ℝ).getD 0 0 = 1 :=
  queryMargin_eq_zero_iff [1, 0]
    (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> norm_num)
    (by simp only [List.sum_cons, List.sum_nil]; norm_num)

/-- Models the equal-top-two case of `MarginSampling::score` in
`crates/aprender-core/src/active_learning.rs`. `h`: top two entries agree; when `h` fails, the
margin `p[0] - p[1]` is nonzero and the code returns a value other than `1`. -/
theorem queryMargin_eq_one_of_top_two_eq (p : List ℝ) (h : p.getD 0 0 = p.getD 1 0) :
    queryMargin p = 1 := by
  rw [queryMargin, h, sub_self, sub_zero]
example : queryMargin [1 / 2, 1 / 2] = 1 :=
  queryMargin_eq_one_of_top_two_eq [1 / 2, 1 / 2] (by simp)

/-- Models the single-class case of `MarginSampling::score` in
`crates/aprender-core/src/active_learning.rs` (`second` defaults to `0.0`). `hsum`: lone entry
sums to `1`; if `a ≠ 1` (unchecked in code), the code returns `1 - a ≠ 0`. -/
theorem queryMargin_single (a : ℝ) (hsum : [a].sum = 1) :
    queryMargin [a] = 1 - a ∧ queryMargin [a] = 0 := by
  have ha : a = 1 := by simpa using hsum
  exact ⟨by simp [queryMargin], by simp [queryMargin, ha]⟩
example : queryMargin [1] = 1 - 1 ∧ queryMargin [1] = 0 := queryMargin_single 1 (by simp)

/-- Previous `MarginSampling::score` formula returning constant `1` when `p.length < 2`. -/
noncomputable def queryMarginOld (p : List ℝ) : ℝ := if 2 ≤ p.length then queryMargin p else 1

/-- Witnesses that the old `MarginSampling::score` in `crates/aprender-core/src/active_learning.rs`
broke `margin_score` on `[1]`: it returned `1` while the top probability is `1` (required `0`). -/
theorem queryMarginOld_wrong : queryMarginOld [1] = 1 ∧ queryMargin [1] = 0 :=
  ⟨by simp [queryMarginOld], by simp [queryMargin]⟩

/-- Models the full `MarginSampling::score` in `crates/aprender-core/src/active_learning.rs`
(descending sort then score) for any `q`. `hne`: non-empty (panics if empty); `hbounds`, `hsum`:
entries in `[0, 1]` summing to `1` (unchecked in code). `NaN` breaks sorting and is excluded. -/
theorem queryMargin_of_unsorted (q : List ℝ)
    (hne : q ≠ []) (hbounds : ∀ x ∈ q, 0 ≤ x ∧ x ≤ 1) (hsum : q.sum = 1) :
    let p := q.mergeSort (fun a b => decide (a ≥ b))
    (0 ≤ queryMargin p ∧ queryMargin p ≤ 1) ∧ (queryMargin p = 0 ↔ (1 : ℝ) ∈ q) := by
  intro p
  have hperm : List.Perm p q := List.mergeSort_perm q _
  have hpne : p ≠ [] := by intro h; rw [h] at hperm; exact hne (by simpa using hperm)
  have hpbounds : ∀ x ∈ p, 0 ≤ x ∧ x ≤ 1 := fun x hx => hbounds x (hperm.mem_iff.mp hx)
  have hpsum : p.sum = 1 := (perm_sum_eq hperm).trans hsum
  have hsort_bool : p.Pairwise (fun a b => decide (a ≥ b) = true) := by
    dsimp only [p]; apply List.pairwise_mergeSort
    · exact fun _ _ _ hab hbc =>
        decide_eq_true (le_trans (of_decide_eq_true hbc) (of_decide_eq_true hab))
    · intro a b
      rcases le_total b a with h | h
      · have h' : decide (a ≥ b) = true := decide_eq_true h; simp [h']
      · have h' : decide (b ≥ a) = true := decide_eq_true h; simp [h']
  have hpsort : p.Pairwise (· ≥ ·) := hsort_bool.imp fun h => of_decide_eq_true h
  refine ⟨queryMargin_mem_Icc p hpne hpsort hpbounds hpsum, ?_⟩
  rw [queryMargin_eq_zero_iff p (fun x hx => (hpbounds x hx).1) hpsum,
      head_eq_one_iff_mem_one hpne hpsort (fun x hx => (hpbounds x hx).2), hperm.mem_iff]
example :
    let p := ([1 / 4, 3 / 4] : List ℝ).mergeSort (fun a b => decide (a ≥ b))
    (0 ≤ queryMargin p ∧ queryMargin p ≤ 1) ∧
      (queryMargin p = 0 ↔ (1 : ℝ) ∈ ([1 / 4, 3 / 4] : List ℝ)) :=
  queryMargin_of_unsorted [1 / 4, 3 / 4] (by simp)
    (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> constructor <;> norm_num)
    (by simp only [List.sum_cons, List.sum_nil]; norm_num)

end ProvableContracts.Autograd
