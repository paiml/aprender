import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# Weights in blocks: a few rows at a time instead of the whole matrix

The quantized matrix products of `crates/aprender-serve` (`super_block_matvec_into`, the row-wise
paths of `matmul_fused.rs`) decode the blocks of one row and add its products while they go. Before,
the whole matrix was decoded first. The quantizers of the converter
(`crates/aprender-core/src/format/converter`) take a matrix in groups of rows, and a long row
in groups of blocks, instead of from end to end.

`dec` decodes one block to `q` values, `enc` makes the bytes of one block, `add` is what the sum
does with one weight and one input. Nothing else is assumed about them, so the theorems hold with
all roundings and with every value, NaN included.
-/

namespace ProvableContracts.BlockRows

variable {B F S : Type*}

theorem skip_blocks {dec : B → List F} {q : ℕ} (hq : ∀ b, (dec b).length = q) :
    ∀ (m : ℕ) (blocks : List B),
      (blocks.flatMap dec).drop (m * q) = (blocks.drop m).flatMap dec
  | 0, _ => by simp
  | _ + 1, [] => by simp
  | m + 1, b :: blocks => by
    rw [List.flatMap_cons, List.drop_succ_cons, ← skip_blocks hq m blocks,
      show (m + 1) * q = (dec b).length + m * q by rw [hq]; ring, ← List.drop_drop,
      List.drop_left]

theorem first_blocks {dec : B → List F} {q : ℕ} (hq : ∀ b, (dec b).length = q) :
    ∀ (m : ℕ) (blocks : List B),
      (blocks.flatMap dec).take (m * q) = (blocks.take m).flatMap dec
  | 0, _ => by simp
  | _ + 1, [] => by simp
  | m + 1, b :: blocks => by
    rw [List.flatMap_cons, List.take_succ_cons, List.flatMap_cons, ← first_blocks hq m blocks,
      show (m + 1) * q = (dec b).length + m * q by rw [hq]; ring, List.take_length_add_append]

/-- Row `r` of the decoded matrix is what its own `n` blocks decode to -/
theorem row_from_its_blocks {dec : B → List F} {q : ℕ} (hq : ∀ b, (dec b).length = q)
    (n r : ℕ) (blocks : List B) :
    ((blocks.flatMap dec).drop (r * (n * q))).take (n * q) =
      ((blocks.drop (r * n)).take n).flatMap dec := by
  rw [← mul_assoc, skip_blocks hq, first_blocks hq]

/-- The rows `first` to `first + n - 1` as before: cut out of the whole decoded matrix -/
def wholeRows (dec : B → List F) (width : ℕ) (blocks : List B) (first n : ℕ) : List F :=
  ((blocks.flatMap dec).drop (first * width)).take (n * width)

/-- As `decode_rows` gives them: only the blocks of those rows are decoded, `p` blocks to a row -/
def taskRows (dec : B → List F) (p : ℕ) (blocks : List B) (first n : ℕ) : List F :=
  ((blocks.drop (first * p)).take (n * p)).flatMap dec

/-- The rows one task decodes are those rows of the whole decoded matrix -/
theorem rows_of_a_task {dec : B → List F} {q : ℕ} (hq : ∀ b, (dec b).length = q)
    (p : ℕ) (blocks : List B) (first n : ℕ) :
    taskRows dec p blocks first n = wholeRows dec (p * q) blocks first n := by
  rw [taskRows, wholeRows, ← mul_assoc, ← mul_assoc, skip_blocks hq, first_blocks hq]

/-- The sum of a row, left to right, taken block by block: the same additions in the same order -/
theorem sum_block_by_block (add : S → F → F → S) {dec : B → List F} {q : ℕ}
    (hq : ∀ b, (dec b).length = q) :
    ∀ (blocks : List B) (inputs : List (List F)) (s : S), (∀ x ∈ inputs, x.length = q) →
      blocks.length = inputs.length →
      ((blocks.flatMap dec).zip inputs.flatten).foldl (fun s p => add s p.1 p.2) s =
        (blocks.zip inputs).foldl
          (fun s p => ((dec p.1).zip p.2).foldl (fun s p => add s p.1 p.2) s) s
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h
  | b :: blocks, x :: inputs, s, hx, h => by
    have hl : (dec b).length = x.length := by rw [hq, hx x (by simp)]
    rw [List.flatMap_cons, List.flatten_cons, List.zip_append hl, List.foldl_append,
      List.zip_cons_cons, List.foldl_cons]
    exact sum_block_by_block add hq blocks inputs _ (fun y hy => hx y (by simp [hy]))
      (by simpa using h)

/-- One entry of the product: the new kernel gives what the whole decoded matrix gave -/
theorem same_entry (add : S → F → F → S) {dec : B → List F} {q : ℕ}
    (hq : ∀ b, (dec b).length = q) (n r : ℕ) (blocks : List B) (inputs : List (List F)) (s : S)
    (hx : ∀ x ∈ inputs, x.length = q) (hn : inputs.length = n)
    (every : (r + 1) * n ≤ blocks.length) :
    ((((blocks.flatMap dec).drop (r * (n * q))).take (n * q)).zip inputs.flatten).foldl
        (fun s p => add s p.1 p.2) s =
      (((blocks.drop (r * n)).take n).zip inputs).foldl
        (fun s p => ((dec p.1).zip p.2).foldl (fun s p => add s p.1 p.2) s) s := by
  rw [row_from_its_blocks hq]
  refine sum_block_by_block add hq _ inputs s hx ?_
  have : (r + 1) * n = r * n + n := by ring
  simp only [List.length_take, List.length_drop, hn]
  omega

/-- The blocks of `q` values, the last one shorter if the data ends -/
def cut (q : ℕ) (hq : 0 < q) : List F → List (List F)
  | [] => []
  | x :: l => (x :: l).take q :: cut q hq ((x :: l).drop q)
termination_by l => l.length
decreasing_by
  simp only [List.length_drop, List.length_cons]
  omega

theorem cut_nil (q : ℕ) (hq : 0 < q) : cut q hq ([] : List F) = [] := by rw [cut]

theorem cut_more (q : ℕ) (hq : 0 < q) {l : List F} (h : l ≠ []) :
    cut q hq l = l.take q :: cut q hq (l.drop q) := by
  cases l with
  | nil => exact absurd rfl h
  | cons x l => rw [cut]

/-- The blocks laid side by side are the data again: no value is lost, none comes twice -/
theorem cut_flatten (q : ℕ) (hq : 0 < q) (l : List F) : (cut q hq l).flatten = l := by
  induction hn : l.length using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    by_cases h : l = []
    · simp [h, cut_nil]
    · have hl : 0 < l.length := List.length_pos_of_ne_nil h
      rw [cut_more q hq h, List.flatten_cons, ih (l.drop q).length (by simp; omega) _ rfl,
        List.take_append_drop]

/-- `m` times `q` values make `m` blocks, and each of them is full -/
theorem cut_full (q : ℕ) (hq : 0 < q) : ∀ (m : ℕ) (l : List F), l.length = m * q →
    (cut q hq l).length = m ∧ ∀ b ∈ cut q hq l, b.length = q
  | 0, l, h => by
    obtain rfl : l = [] := List.length_eq_zero_iff.1 (by simpa using h)
    simp [cut_nil]
  | m + 1, l, h => by
    have hl : q ≤ l.length := by rw [h]; exact Nat.le_mul_of_pos_left q (Nat.succ_pos m)
    have hne : l ≠ [] := by
      rintro rfl
      simp only [List.length_nil] at hl
      omega
    obtain ⟨h1, h2⟩ := cut_full q hq m (l.drop q) (by
      simp only [List.length_drop, h]; rw [Nat.add_mul]; omega)
    rw [cut_more q hq hne]
    refine ⟨by simp [h1], ?_⟩
    simp only [List.mem_cons, forall_eq_or_imp]
    exact ⟨by simp [hl], h2⟩

/-- One entry as before: decode the whole matrix, take row `r`, multiply and add, left to right -/
def wholeRow (add : S → F → F → S) (dec : B → List F) (blocks : List B) (r : ℕ) (x : List F)
    (s : S) : S :=
  ((((blocks.flatMap dec).drop (r * x.length)).take x.length).zip x).foldl
    (fun s p => add s p.1 p.2) s

/-- One entry in the new kernel: for every block of the input decode block `k` of the weights, add
its products, go to the next. Row `r` begins at `k = r * p`, with `p` blocks in a row. -/
def kernelRow (add : S → F → F → S) (dec : B → List F) (blocks : List B) :
    ℕ → List (List F) → S → S
  | _, [], s => s
  | k, xs :: rest, s =>
    kernelRow add dec blocks (k + 1) rest <|
      match blocks[k]? with
      | none => s
      | some b => ((dec b).zip xs).foldl (fun s p => add s p.1 p.2) s

theorem kernelRow_eq (add : S → F → F → S) (dec : B → List F) (blocks : List B) :
    ∀ (xs : List (List F)) (k : ℕ) (s : S), k + xs.length ≤ blocks.length →
      kernelRow add dec blocks k xs s =
        (((blocks.drop k).take xs.length).zip xs).foldl
          (fun s p => ((dec p.1).zip p.2).foldl (fun s p => add s p.1 p.2) s) s
  | [], _, _, _ => by simp [kernelRow]
  | x :: xs, k, s, h => by
    simp only [List.length_cons] at h
    have hk : k < blocks.length := by omega
    rw [kernelRow, kernelRow_eq add dec blocks xs (k + 1) _ (by omega), List.length_cons,
      List.drop_eq_getElem_cons hk, List.take_succ_cons, List.zip_cons_cons, List.foldl_cons,
      List.getElem?_eq_getElem hk]

/-- The new kernel gives every entry as the whole decoded matrix gave it, with the same additions in
the same order -/
theorem kernel_row_is_whole_row (add : S → F → F → S) {dec : B → List F} {q : ℕ} (hq : 0 < q)
    (full : ∀ b, (dec b).length = q) (p r : ℕ) (blocks : List B) (x : List F) (s : S)
    (hx : x.length = p * q) (every : (r + 1) * p ≤ blocks.length) :
    kernelRow add dec blocks (r * p) (cut q hq x) s = wholeRow add dec blocks r x s := by
  obtain ⟨h1, h2⟩ := cut_full q hq p x hx
  have hr : (r + 1) * p = r * p + p := by ring
  have e := same_entry add full p r blocks (cut q hq x) s h2 h1 every
  rw [cut_flatten] at e
  rw [kernelRow_eq add dec blocks _ _ _ (by omega), h1, wholeRow, hx, e]

/-- A part that ends where a block ends may be cut on its own -/
theorem cut_apart (q : ℕ) (hq : 0 < q) : ∀ (m : ℕ) (a b : List F), a.length = m * q →
    cut q hq (a ++ b) = cut q hq a ++ cut q hq b
  | 0, a, b, h => by
    obtain rfl : a = [] := List.length_eq_zero_iff.1 (by simpa using h)
    simp [cut_nil]
  | m + 1, a, b, h => by
    have ha : q ≤ a.length := by rw [h]; exact Nat.le_mul_of_pos_left q (Nat.succ_pos m)
    have hne : a ≠ [] := by
      rintro rfl
      simp only [List.length_nil] at ha
      omega
    rw [cut_more q hq (by simp [hne]), cut_more q hq hne, List.take_append_of_le_length ha,
      List.drop_append_of_le_length ha, List.cons_append]
    congr 1
    exact cut_apart q hq m _ b (by simp only [List.length_drop, h]; rw [Nat.add_mul]; omega)

/-- Quantizing parts side by side and laying the bytes one after the other gives the bytes of the
whole, as long as every part ends where a block ends -/
theorem same_bytes {C : Type*} (enc : List F → List C) (q : ℕ) (hq : 0 < q) :
    ∀ parts : List (List F), (∀ p ∈ parts, q ∣ p.length) →
      (cut q hq parts.flatten).flatMap enc = parts.flatMap fun p => (cut q hq p).flatMap enc
  | [], _ => by simp [cut_nil]
  | p :: parts, h => by
    obtain ⟨m, hm⟩ := h p (by simp)
    rw [List.flatten_cons, cut_apart q hq m p _ (by rw [hm, mul_comm]), List.flatMap_append,
      same_bytes enc q hq parts fun r hr => h r (by simp [hr]), List.flatMap_cons]

/-- The last part may end inside a block: only the ones before it must not -/
theorem same_bytes_short_last {C : Type*} (enc : List F → List C) (q : ℕ) (hq : 0 < q)
    (last : List F) : ∀ parts : List (List F), (∀ p ∈ parts, q ∣ p.length) →
      (cut q hq (parts.flatten ++ last)).flatMap enc =
        (parts.flatMap fun p => (cut q hq p).flatMap enc) ++ (cut q hq last).flatMap enc
  | [], _ => by simp
  | p :: parts, h => by
    obtain ⟨m, hm⟩ := h p (by simp)
    rw [List.flatten_cons, List.append_assoc, cut_apart q hq m p _ (by rw [hm, mul_comm]),
      List.flatMap_append, same_bytes_short_last enc q hq last parts fun r hr => h r (by simp [hr]),
      List.flatMap_cons, List.append_assoc]

/-- A part that ends inside a block gives other bytes: the condition is needed -/
theorem inside_a_block_differs :
    (cut 2 (by decide) ([[1], [2]] : List (List ℕ)).flatten).flatMap (fun b => [b.length]) ≠
      ([[1], [2]] : List (List ℕ)).flatMap fun p =>
        (cut 2 (by decide) p).flatMap fun b => [b.length] := by
  simp [cut_more, cut_nil]

/-! ## Cases for the kernel

The test `super_block_rows_give_the_proved_cases` reads the same lines and runs
`super_block_matvec_into` with 128 rows. Block `k` of the weights holds `k` in its first place and
the input a number in the first place of each block, the rest is 0, so one value stands for a block.
A case is: the blocks in a row, the row, the inputs, and the entry of the product. -/

def cases : List (ℕ × ℕ × List ℤ × ℤ) :=
  [
  (1, 0, [1], 0),
  (1, 5, [1], 5),
  (1, 127, [2], 254),
  (2, 0, [1, 1], 1),
  (2, 3, [1, -1], -1),
  (3, 127, [1, 0, 2], 1147)]

theorem cases_hold : ∀ c ∈ cases,
    kernelRow (fun s a b => s + a * b) (fun k => [(k : ℤ)]) (List.range (128 * c.1)) (c.2.1 * c.1)
      (c.2.2.1.map fun v => [v]) 0 = c.2.2.2 := by
  decide +kernel

end ProvableContracts.BlockRows
