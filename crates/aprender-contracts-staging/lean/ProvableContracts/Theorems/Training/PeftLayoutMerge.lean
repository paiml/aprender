import ProvableContracts.Theorems.Training.LoraMergeSeveral

/-!
# Merging one LoRA adapter in the PEFT layout

Models `MergeEngine::merge` (`crates/aprender-train-lora/src/merge.rs`) with the loops of
`LoraMergeSeveral`, and its twin `QLoRALayer::merge_to_f32` (`crates/aprender-train/src/lora/qlora.rs`)
after the base weights are dequantized. All matrices are flat and row-major: `A` is `r × din`, `B` is
`dout × r`, the weights are `dout × din`.

Until June 2026 `merge` read both factors transposed. `transposedMerge` keeps that code.
-/

open Finset

namespace ProvableContracts.Training.PeftLayoutMerge

open LoraMergeSeveral

section Code

variable {α : Type*} [Zero α] [Add α] [Mul α] [Div α]

/-- `QLoRALayer::merge_to_f32`: the layer knows its shape and its scale. -/
def twinMerge (w a b : ℕ → α) (scale : α) (dout din r : ℕ) : ℕ → α :=
  (List.range dout).foldl (fun w row =>
    (List.range din).foldl (fun w col =>
      Function.update w (row * din + col) (w (row * din + col) +
        scale * (List.range r).foldl (fun acc k => acc + b (row * r + k) * a (k * din + col)) 0)) w) w

/-- `merge` before the fix: `sum += lora_b[k * d_out + row] * lora_a[col * r + k]`. -/
def transposedMerge (w a b : ℕ → α) (scale : α) (dout din r : ℕ) (row col : ℕ) : α :=
  w (row * din + col) +
    scale * (List.range r).foldl (fun acc k => acc + b (k * dout + row) * a (col * r + k)) 0

-- Status: proved
/-- **The two merges agree**, for numbers of any type, so for `f32` bit for bit: with factors of the
lengths `r * din` and `dout * r` and the same scale, `merge` writes the same values as
`QLoRALayer::merge_to_f32`. -/
theorem merge_is_the_qlora_merge (cast : ℕ → α) (engine alpha scale : α) (w a b : ℕ → α)
    {dout din r : ℕ} (hr : 0 < r) (hs : engine * alpha / cast r = scale) :
    merge cast engine (dout * din) w a b (r * din) (dout * r) alpha r =
      twinMerge w a b scale dout din r := by
  subst hs
  unfold merge addDelta twinMerge entries
  rw [Nat.mul_div_cancel_left _ hr, Nat.mul_div_cancel _ hr]
  simp only [ne_eq, not_true_eq_false, if_false, List.foldl_flatMap, List.foldl_map]
  rfl

end Code

/-- The adapter that `merge` gets, for the theorems about lists of adapters. -/
def single (a b : ℕ → ℝ) (alpha : ℝ) (dout din r : ℕ) : Adapter ℝ :=
  { a := a, b := b, lenA := r * din, lenB := dout * r, alpha := alpha, rank := r, scale := 1 }

theorem merge_eq_single (engine alpha : ℝ) (w a b : ℕ → ℝ) (dout din r : ℕ) :
    merge (fun n => (n : ℝ)) engine (dout * din) w a b (r * din) (dout * r) alpha r =
      mergeMultiple (fun n => (n : ℝ)) engine (dout * din) w [single a b alpha dout din r] := by
  simp [merge, mergeMultiple, single]

theorem single_fits (a b : ℕ → ℝ) (alpha : ℝ) (dout din : ℕ) {r : ℕ} (hr : 0 < r) :
    ∀ d ∈ [single a b alpha dout din r], Fits dout din d := by
  intro d hd
  rw [List.mem_singleton.1 hd]
  exact ⟨hr, rfl, rfl⟩

-- Status: proved
/-- **`merge` reads `A` as `r × din` and `B` as `dout × r`**: entry `(row, col)` gets the scale times
`Σ_k B[row, k] A[k, col]`. The example of the contract gives `[1, 0, 0, 0, 2, 0]`; the old code gave
`[1, 0, 2, 0, 0, 0]`. -/
theorem merge_reads_peft_layout :
    (∀ (engine alpha : ℝ) (w a b : ℕ → ℝ) (dout din r row col : ℕ), 0 < r → row < dout → col < din →
      merge (fun n => (n : ℝ)) engine (dout * din) w a b (r * din) (dout * r) alpha r (row * din + col) =
        w (row * din + col) +
          engine * alpha / r * ∑ k ∈ range r, b (row * r + k) * a (k * din + col)) ∧
    (let a : ℕ → ℚ := fun i => [1, 0, 0, 0, 2, 0].getD i 0
     let b : ℕ → ℚ := fun i => [1, 0, 0, 1].getD i 0
     (List.range 6).map (merge (fun n => (n : ℚ)) 1 6 (fun _ => 0) a b 6 4 2 2) = [1, 0, 0, 0, 2, 0] ∧
     (List.range 6).map (fun i => transposedMerge (fun _ => 0) a b 1 2 3 2 (i / 3) (i % 3)) =
       [1, 0, 2, 0, 0, 0]) := by
  refine ⟨fun engine alpha w a b dout din r row col hr hrow hcol => ?_, ?_⟩
  · rw [merge_eq_single, merged_entry_is_matrix_sum engine dout din w _
      (single_fits a b alpha dout din hr) hrow hcol]
    simp [factor, product, single]
  · constructor <;> decide +kernel

-- Status: proved
/-- **The merged weights act as the base with the unmerged factors**: for every input `x`,
`W_merged x = W x + scale * B (A x)`. -/
theorem merged_forward_is_factored_forward (engine alpha : ℝ) (w a b x : ℕ → ℝ) {dout din r row : ℕ}
    (hr : 0 < r) (hrow : row < dout) :
    ∑ col ∈ range din, merge (fun n => (n : ℝ)) engine (dout * din) w a b (r * din) (dout * r) alpha r
        (row * din + col) * x col =
      ∑ col ∈ range din, w (row * din + col) * x col +
        engine * alpha / r *
          ∑ k ∈ range r, b (row * r + k) * ∑ col ∈ range din, a (k * din + col) * x col := by
  rw [merge_eq_single, merged_forward_is_base_plus_adapters engine dout din w _
    (single_fits a b alpha dout din hr) x hrow]
  simp [factor, single]

end ProvableContracts.Training.PeftLayoutMerge
