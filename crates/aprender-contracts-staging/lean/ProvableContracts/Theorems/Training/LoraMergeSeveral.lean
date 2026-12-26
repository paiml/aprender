import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Merging several LoRA adapters

Models `MergeEngine::merge`, `MergeEngine::merge_multiple` and `add_delta` of
`crates/aprender-train-lora/src/merge.rs`. All matrices are flat and row-major: `A` is `r × din`, `B` is
`dout × r`, and the weights are `dout × din`. An array is a function of the index together with its
length, and `add_delta` writes its entries one after the other, as the loops do.

Until December 2026 `merge_multiple` added `A[i % len] * B[i % len]` to entry `i`, which is no matrix
product. `elementwise_merge_is_wrong` keeps that code and an input that refutes it.
-/

open Finset

namespace ProvableContracts.Training.LoraMergeSeveral

section Code

variable {α : Type*} [Zero α] [Add α] [Mul α] [Div α]

/-- `AdapterWeights`, with the lengths of the two vectors. -/
structure Adapter (α : Type*) where
  a : ℕ → α
  b : ℕ → α
  lenA : ℕ
  lenB : ℕ
  alpha : α
  rank : ℕ
  scale : α

/-- The inner loop: `sum += lora_b[row * r + k] * lora_a[k * d_in + col]`. -/
def dotLoop (a b : ℕ → α) (r din row col : ℕ) : α :=
  (List.range r).foldl (fun acc k => acc + b (row * r + k) * a (k * din + col)) 0

/-- One write: `weights[row * d_in + col] += scale * sum`. -/
def writeEntry (a b : ℕ → α) (scale : α) (r din : ℕ) (w : ℕ → α) (p : ℕ × ℕ) : ℕ → α :=
  Function.update w (p.1 * din + p.2)
    (w (p.1 * din + p.2) + scale * dotLoop a b r din p.1 p.2)

/-- The entries in the order of the two outer loops. -/
def entries (dout din : ℕ) : List (ℕ × ℕ) :=
  (List.range dout).flatMap fun row => (List.range din).map fun col => (row, col)

/-- `add_delta` on weights of length `n`. If the shapes do not fit, it changes nothing. -/
def addDelta (n : ℕ) (w a b : ℕ → α) (lenA lenB : ℕ) (scale : α) (r : ℕ) : ℕ → α :=
  let din := lenA / r
  let dout := lenB / r
  if dout * din ≠ n then w
  else (entries dout din).foldl (writeEntry a b scale r din) w

/-- `MergeEngine::merge`. `cast` is `rank as f32`. -/
def merge (cast : ℕ → α) (engine : α) (n : ℕ) (w a b : ℕ → α) (lenA lenB : ℕ) (alpha : α) (r : ℕ) :
    ℕ → α :=
  addDelta n w a b lenA lenB (engine * alpha / cast r) r

/-- `MergeEngine::merge_multiple`. -/
def mergeMultiple (cast : ℕ → α) (engine : α) (n : ℕ) (w : ℕ → α) (l : List (Adapter α)) : ℕ → α :=
  l.foldl (fun w d =>
    addDelta n w d.a d.b d.lenA d.lenB (engine * d.scale * d.alpha / cast d.rank) d.rank) w

/-- `merge_multiple` before the fix. -/
def elementwiseMerge (cast : ℕ → α) (w : ℕ → α) (l : List (Adapter α)) : ℕ → α :=
  l.foldl (fun w d i =>
    w i + d.scale * d.alpha / cast d.rank * d.a (i % d.lenA) * d.b (i % d.lenB)) w

-- Status: proved
/-- **A list is merged as its adapters one after the other.** For numbers of any type, so for `f32`
bit for bit: no adapter leaves the weights as they are, and a longer list is the merge of its first
adapter, with the scale of the engine times that of the adapter, followed by the merge of the rest.
An adapter whose shape does not fit changes nothing. -/
theorem several_is_one_after_the_other (cast : ℕ → α) (engine : α) (n : ℕ) (w : ℕ → α) :
    mergeMultiple cast engine n w [] = w ∧
    (∀ d l, mergeMultiple cast engine n w (d :: l) =
      mergeMultiple cast engine n
        (merge cast (engine * d.scale) n w d.a d.b d.lenA d.lenB d.alpha d.rank) l) ∧
    (∀ d : Adapter α, d.lenB / d.rank * (d.lenA / d.rank) ≠ n →
      mergeMultiple cast engine n w [d] = w) := by
  refine ⟨rfl, fun _ _ => rfl, fun d h => ?_⟩
  simp only [mergeMultiple, List.foldl_cons, List.foldl_nil, addDelta]
  rw [if_pos h]

end Code

/-! ## The loops compute the matrix product -/

theorem address_injective {din row row' col col' : ℕ} (hc : col < din) (hc' : col' < din)
    (h : row * din + col = row' * din + col') : row = row' ∧ col = col' := by
  have hr : row = row' := by
    have h1 : (row * din + col) / din = row := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc, Nat.add_zero]
    have h2 : (row' * din + col') / din = row' := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc', Nat.add_zero]
    rw [← h1, ← h2, h]
  subst hr
  exact ⟨rfl, by omega⟩

theorem mem_entries {dout din : ℕ} {p : ℕ × ℕ} : p ∈ entries dout din ↔ p.1 < dout ∧ p.2 < din := by
  obtain ⟨i, j⟩ := p
  simp [entries]

theorem entries_nodup (dout din : ℕ) : (entries dout din).Nodup := by
  unfold entries
  rw [List.nodup_flatMap]
  refine ⟨fun i _ => List.nodup_range.map fun a b h => (Prod.mk.inj h).2, ?_⟩
  refine List.nodup_range.pairwise_of_forall_ne fun i _ j _ hij => ?_
  intro p hp hq
  simp only [List.mem_map] at hp hq
  obtain ⟨_, _, rfl⟩ := hp
  obtain ⟨_, _, h⟩ := hq
  exact hij (Prod.mk.inj h).1.symm

theorem dotLoop_eq_sum (a b : ℕ → ℝ) (r din row col : ℕ) :
    dotLoop a b r din row col = ∑ k ∈ range r, b (row * r + k) * a (k * din + col) := by
  unfold dotLoop
  induction r with
  | zero => simp
  | succ r _ =>
    generalize r + 1 = m
    have h : ∀ q, (List.range q).foldl
        (fun acc k => acc + b (row * m + k) * a (k * din + col)) 0 =
        ∑ k ∈ range q, b (row * m + k) * a (k * din + col) := by
      intro q
      induction q with
      | zero => simp
      | succ q ih => rw [List.range_succ, List.foldl_append, ih, Finset.sum_range_succ]; rfl
    exact h m

/-- After the writes of `l`, entry `(row, col)` has its product added if it was in `l`. -/
theorem writes_apply (a b : ℕ → ℝ) (scale : ℝ) (r din : ℕ) (l : List (ℕ × ℕ)) (hl : l.Nodup)
    (hcol : ∀ p ∈ l, p.2 < din) (w : ℕ → ℝ) {row col : ℕ} (hc : col < din) :
    l.foldl (writeEntry a b scale r din) w (row * din + col) =
      w (row * din + col) +
        if (row, col) ∈ l then scale * dotLoop a b r din row col else 0 := by
  induction l generalizing w with
  | nil => simp
  | cons p l ih =>
    obtain ⟨hp, hl⟩ := List.nodup_cons.mp hl
    rw [List.foldl_cons, ih hl fun q hq => hcol q (List.mem_cons_of_mem _ hq)]
    by_cases h : p = (row, col)
    · subst h
      simp [writeEntry, hp]
    · have hne : row * din + col ≠ p.1 * din + p.2 := fun he => by
        obtain ⟨h1, h2⟩ := address_injective hc (hcol p List.mem_cons_self) he
        exact h (Prod.ext h1.symm h2.symm)
      have hmem : (row, col) ∈ p :: l ↔ (row, col) ∈ l := by
        simp [Ne.symm h]
      simp only [writeEntry, Function.update_of_ne hne, hmem]

/-- The factors have the lengths of an `r × din` and a `dout × r` matrix. -/
def Fits (dout din : ℕ) (d : Adapter ℝ) : Prop :=
  0 < d.rank ∧ d.lenA = d.rank * din ∧ d.lenB = dout * d.rank

/-- The scale of an adapter: engine scale, times its own scale, times `alpha / rank`. -/
noncomputable def factor (engine : ℝ) (d : Adapter ℝ) : ℝ := engine * d.scale * d.alpha / d.rank

/-- Entry `(row, col)` of the matrix product `B A`. -/
def product (d : Adapter ℝ) (din row col : ℕ) : ℝ :=
  ∑ k ∈ range d.rank, d.b (row * d.rank + k) * d.a (k * din + col)

-- Status: proved
/-- **The merged weights are `W + Σ scale * (B A)`.** Every entry gets, for each adapter, its scale
times the entry of the matrix product, whatever the ranks. -/
theorem merged_entry_is_matrix_sum (engine : ℝ) (dout din : ℕ) (w : ℕ → ℝ) (l : List (Adapter ℝ))
    (hl : ∀ d ∈ l, Fits dout din d) {row col : ℕ} (hr : row < dout) (hc : col < din) :
    mergeMultiple (fun n => (n : ℝ)) engine (dout * din) w l (row * din + col) =
      w (row * din + col) + (l.map fun d => factor engine d * product d din row col).sum := by
  induction l generalizing w with
  | nil => simp [mergeMultiple]
  | cons d l ih =>
    obtain ⟨hpos, hA, hB⟩ := hl d List.mem_cons_self
    have hstep : addDelta (dout * din) w d.a d.b d.lenA d.lenB (factor engine d) d.rank
        (row * din + col) = w (row * din + col) + factor engine d * product d din row col := by
      have h1 : d.lenA / d.rank = din := by rw [hA, Nat.mul_div_cancel_left _ hpos]
      have h2 : d.lenB / d.rank = dout := by rw [hB, Nat.mul_div_cancel _ hpos]
      simp only [addDelta, h1, h2, ne_eq, not_true_eq_false, if_false]
      rw [writes_apply _ _ _ _ _ _ (entries_nodup _ _) (fun p hp => (mem_entries.mp hp).2) _ hc,
        if_pos (mem_entries.mpr ⟨hr, hc⟩), dotLoop_eq_sum]
      rfl
    have hrec := ih (addDelta (dout * din) w d.a d.b d.lenA d.lenB (factor engine d) d.rank)
      fun e he => hl e (List.mem_cons_of_mem _ he)
    rw [hstep] at hrec
    rw [List.map_cons, List.sum_cons, ← add_assoc]
    exact hrec

-- Status: proved
/-- **The order of the adapters does not matter**, over the reals. -/
theorem order_of_adapters_is_irrelevant (engine : ℝ) (dout din : ℕ) (w : ℕ → ℝ)
    {l l' : List (Adapter ℝ)} (hl : ∀ d ∈ l, Fits dout din d) (hp : l.Perm l') {row col : ℕ}
    (hr : row < dout) (hc : col < din) :
    mergeMultiple (fun n => (n : ℝ)) engine (dout * din) w l (row * din + col) =
      mergeMultiple (fun n => (n : ℝ)) engine (dout * din) w l' (row * din + col) := by
  rw [merged_entry_is_matrix_sum engine dout din w l hl hr hc,
    merged_entry_is_matrix_sum engine dout din w l' (fun d hd => hl d (hp.mem_iff.mpr hd)) hr hc,
    (hp.map _).sum_eq]

-- Status: proved
/-- **The merged weights act as the base with its adapters.** For every input `x`, the merged matrix
gives what the base gives plus, for each adapter, its scale times `B (A x)`. -/
theorem merged_forward_is_base_plus_adapters (engine : ℝ) (dout din : ℕ) (w : ℕ → ℝ)
    (l : List (Adapter ℝ)) (hl : ∀ d ∈ l, Fits dout din d) (x : ℕ → ℝ) {row : ℕ}
    (hr : row < dout) :
    ∑ col ∈ range din,
        mergeMultiple (fun n => (n : ℝ)) engine (dout * din) w l (row * din + col) * x col =
      ∑ col ∈ range din, w (row * din + col) * x col +
        (l.map fun d => factor engine d * ∑ k ∈ range d.rank, d.b (row * d.rank + k) *
          ∑ col ∈ range din, d.a (k * din + col) * x col).sum := by
  rw [Finset.sum_congr rfl fun col hcol => by
    rw [merged_entry_is_matrix_sum engine dout din w l hl hr (Finset.mem_range.mp hcol), add_mul],
    Finset.sum_add_distrib]
  congr 1
  clear hl
  induction l with
  | nil => simp
  | cons d l ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib, ih]
    congr 1
    simp only [product, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The adapter `A = [1, 2]`, `B = [3, 4]` of rank 1. -/
def small : Adapter ℚ :=
  { a := fun i => i + 1, b := fun i => i + 3, lenA := 2, lenB := 2, alpha := 1, rank := 1, scale := 1 }

-- Status: proved
/-- **The old code was wrong.** For `A = [1, 2]`, `B = [3, 4]` and zero weights the product is
`[3, 6, 4, 8]`, and `merge_multiple` gives it now. The old code gave `[3, 8, 3, 8]`. -/
theorem elementwise_merge_is_wrong :
    (List.range 4).map (mergeMultiple (fun n => (n : ℚ)) 1 4 (fun _ => 0) [small]) = [3, 6, 4, 8] ∧
    (List.range 4).map (elementwiseMerge (fun n => (n : ℚ)) (fun _ => 0) [small]) = [3, 8, 3, 8] := by
  constructor <;> decide +kernel

end ProvableContracts.Training.LoraMergeSeveral
