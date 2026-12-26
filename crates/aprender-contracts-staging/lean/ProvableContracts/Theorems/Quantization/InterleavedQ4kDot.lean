import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The dot product of `InterleavedQ4K`

Contract: `q4k-interleaved-scale-min-v1`. Code: `InterleavedQ4K::from_q4k`, `dot` and `dot_scalar` in
`crates/aprender-serve/src/quantize/product.rs`, `extract_scale_min` in `quantize/simd.rs`, and
`dequantize_q4_k_block_scalar` in `quantize/dequant_q4k.rs`, with which `dot` must agree.

A Q4_K super-block holds 256 weights in 8 sub-blocks of 32: two f16 numbers `d` and `dmin`, 12
bytes with a 6-bit scale and a 6-bit minimum per sub-block, and 128 bytes with a 4-bit number per
weight. A weight is `d * scale * q - dmin * min`. Bytes are natural numbers below 256.

The numbers are real: the order of the additions, and so the AVX2 loop, gives the same sum.
-/

namespace ProvableContracts.Quantization.InterleavedQ4kDot

open Finset

/-! ## Scales and minimums -/

/-- `extract_scale_min`, before the conversion to float. -/
def scaleMin (q : ℕ → ℕ) (j : ℕ) : ℕ × ℕ :=
  if j < 4 then (q j &&& 63, q (j + 4) &&& 63)
  else ((q (j + 4) &&& 0x0F) ||| ((q (j - 4) >>> 6) <<< 4), (q (j + 4) >>> 4) ||| ((q j >>> 6) <<< 4))

/-- How `write_kquant_header` (`crates/aprender-quant/src/quantize.rs`) packs the 6-bit scales `ls` and
minimums `lm` into 12 bytes: the first four of each in the low 6 bits of bytes 0 to 7, the low halves of the others in bytes 8 to 11, and their
high 2 bits in the bits that bytes 0 to 7 have left. -/
def packed (ls lm : ℕ → ℕ) (b : ℕ) : ℕ :=
  if b < 4 then (ls b &&& 0x3F) ||| ((ls (b + 4) &&& 0x30) <<< 2)
  else if b < 8 then (lm (b - 4) &&& 0x3F) ||| ((lm b &&& 0x30) <<< 2)
  else (ls (b - 4) &&& 0x0F) ||| ((lm (b - 4) &&& 0x0F) <<< 4)

theorem low_six : ∀ a < 64, ∀ b < 64, ((a &&& 0x3F) ||| ((b &&& 0x30) <<< 2)) &&& 63 = a ∧
    ((a &&& 0x3F) ||| ((b &&& 0x30) <<< 2)) >>> 6 = b >>> 4 := by
  decide +kernel

theorem halves : ∀ a < 16, ∀ b < 16, (a ||| (b <<< 4)) &&& 0x0F = a ∧ (a ||| (b <<< 4)) >>> 4 = b := by
  decide +kernel

theorem join : ∀ a < 64, (a &&& 0x0F) ||| ((a >>> 4) <<< 4) = a := by decide +kernel

theorem low_lt (a : ℕ) : a &&& 0x0F < 16 := lt_of_le_of_lt Nat.and_le_right (by norm_num)

theorem byte_range : ∀ x < 256, ∀ y < 4, ((x &&& 0x0F) ||| (y <<< 4)) ≤ 63 ∧
    ((x >>> 4) ||| (y <<< 4)) ≤ 63 := by decide +kernel

-- Status: proved
/-- **The decoder of ggml.** The scale and minimum of sub-block `j` are where `get_scale_min_k4`
puts them; they undo the packing of the quantizer for all 6-bit values; they are at most 63; only
bytes 0 to 11 are read; and on the twelve bytes of the contract they are the eight known pairs. -/
theorem scale_min_k4_is_the_decode :
    (∀ q j, j < 4 → scaleMin q j = (q j &&& 63, q (j + 4) &&& 63)) ∧
    (∀ q j, 4 ≤ j → scaleMin q j = ((q (j + 4) &&& 0x0F) ||| ((q (j - 4) >>> 6) <<< 4),
      (q (j + 4) >>> 4) ||| ((q j >>> 6) <<< 4))) ∧
    (∀ ls lm : ℕ → ℕ, (∀ i, ls i < 64) → (∀ i, lm i < 64) → ∀ j < 8,
      scaleMin (packed ls lm) j = (ls j, lm j)) ∧
    (∀ q : ℕ → ℕ, (∀ i, q i < 256) → ∀ j < 8, (scaleMin q j).1 ≤ 63 ∧ (scaleMin q j).2 ≤ 63) ∧
    (∀ q q' : ℕ → ℕ, (∀ i < 12, q i = q' i) → ∀ j < 8, scaleMin q j = scaleMin q' j) ∧
    (List.range 8).map (scaleMin fun i =>
        [0xAD, 0x72, 0xC3, 0x1E, 0xB5, 0x49, 0xE6, 0x3C, 0x96, 0x6B, 0x2D, 0xD4].getD i 0) =
      [(45, 53), (50, 9), (3, 38), (30, 60), (38, 41), (27, 22), (61, 50), (4, 13)] := by
  refine ⟨fun q j h => if_pos h, fun q j h => if_neg (by omega), ?_, ?_, ?_, by decide +kernel⟩
  · intro ls lm hs hm j hj
    by_cases h : j < 4
    · have h1 : ¬ j + 4 < 4 := by omega
      have h2 : j + 4 < 8 := by omega
      simp only [scaleMin, packed, if_pos h, if_neg h1, if_pos h2, Nat.add_sub_cancel]
      rw [(low_six _ (hs j) _ (hs (j + 4))).1,
        (low_six _ (hm j) _ (hm (j + 4))).1]
    · obtain ⟨k, rfl⟩ : ∃ k, j = k + 4 := ⟨j - 4, by omega⟩
      have h1 : k < 4 := by omega
      have h2 : ¬ k + 4 + 4 < 4 := by omega
      have h3 : ¬ k + 4 + 4 < 8 := by omega
      have h4 : k + 4 < 8 := by omega
      simp only [scaleMin, packed, if_neg h, if_pos h1, if_neg h2, if_neg h3, if_pos h4,
        Nat.add_sub_cancel]
      rw [(halves _ (low_lt _) _ (low_lt _)).1, (halves _ (low_lt _) _ (low_lt _)).2,
        (low_six _ (hs k) _ (hs (k + 4))).2, (low_six _ (hm k) _ (hm (k + 4))).2,
        join _ (hs _), join _ (hm _)]
  · intro q hq j _
    have six : ∀ x < 256, x >>> 6 < 4 := by
      intro x hx; rw [Nat.shiftRight_eq_div_pow]; omega
    unfold scaleMin
    split_ifs
    · exact ⟨Nat.and_le_right, Nat.and_le_right⟩
    · exact ⟨(byte_range _ (hq _) _ (six _ (hq _))).1, (byte_range _ (hq _) _ (six _ (hq _))).2⟩
  · intro q q' h j hj
    unfold scaleMin
    split_ifs with h4
    · rw [h j (by omega), h (j + 4) (by omega)]
    · rw [h j (by omega), h (j + 4) (by omega), h (j - 4) (by omega)]

/-! ## The two loops -/

/-- The fields of `InterleavedQ4K`: `d`, `dmin` per super-block, 12 bytes of scales and 128 bytes
of 4-bit numbers per super-block, one after the other. -/
structure Interleaved where
  blocks : ℕ
  d : ℕ → ℝ
  dmin : ℕ → ℝ
  scales : ℕ → ℕ
  qs : ℕ → ℕ

variable (x : Interleaved)

/-- `d * scale * q - dmin * min` in super-block `sb`, sub-block `is`. -/
noncomputable def weight (sb is q : ℕ) : ℝ :=
  let sm := scaleMin (fun i => x.scales (sb * 12 + i)) is
  x.d sb * sm.1 * q - x.dmin sb * sm.2

/-- Value `k` of `dequantize_q4_k`: in super-block `k / 256`, each run of 64 values takes 32 low
nibbles, then the 32 high nibbles of the same bytes. -/
noncomputable def dequantized (k : ℕ) : ℝ :=
  let sb := k / 256
  let chunk := k % 256 / 64
  let p := k % 64
  if p < 32 then weight x sb (chunk * 2) (x.qs (sb * 128 + chunk * 32 + p) &&& 0x0F)
  else weight x sb (chunk * 2 + 1) (x.qs (sb * 128 + chunk * 32 + (p - 32)) >>> 4)

/-- An inner loop over 32 values: the running sum and the running `activation_idx`. -/
noncomputable def run32 (act w : ℕ → ℝ) (s : ℝ × ℕ) : ℝ × ℕ :=
  (List.range 32).foldl (fun s i => (s.1 + w i * act s.2, s.2 + 1)) s

/-- The loop over the four groups of 64 values, at `j = 64 * c`. -/
noncomputable def runBlock (act : ℕ → ℝ) (sb : ℕ) (s : ℝ × ℕ) : ℝ × ℕ :=
  (List.range 4).foldl (fun s c =>
    run32 act (fun i => weight x sb (c * 2 + 1) (x.qs (sb * 128 + c * 32 + i) >>> 4))
      (run32 act (fun i => weight x sb (c * 2) (x.qs (sb * 128 + c * 32 + i) &&& 0x0F)) s)) s

/-- `dot_scalar` -/
noncomputable def dotScalar (act : ℕ → ℝ) : ℝ :=
  ((List.range x.blocks).foldl (fun s sb => runBlock x act sb s) (0, 0)).1

/-- `dot`: `none` is the error `InvalidShape`. -/
noncomputable def dot (act : List ℝ) : Option ℝ :=
  if act.length ≠ x.blocks * 256 then none else some (dotScalar x fun i => act.getD i 0)

/-- A loop whose round `i` adds `g i idx` to the sum and `m` to the index. -/
theorem foldl_counter {step : ℝ × ℕ → ℕ → ℝ × ℕ} {g : ℕ → ℕ → ℝ} {m : ℕ}
    (h : ∀ s i, step s i = (s.1 + g i s.2, s.2 + m)) (n : ℕ) (s : ℝ × ℕ) :
    (List.range n).foldl step s = (s.1 + ∑ i ∈ range n, g i (s.2 + i * m), s.2 + n * m) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, ih, List.foldl_cons, List.foldl_nil, h,
      Finset.sum_range_succ]
    exact Prod.ext (by simp only; ring) (by simp only; ring)

theorem run32_eq (act w : ℕ → ℝ) (s : ℝ × ℕ) :
    run32 act w s = (s.1 + ∑ i ∈ range 32, w i * act (s.2 + i), s.2 + 32) := by
  have := foldl_counter (g := fun i k => w i * act k) (m := 1)
    (step := fun s i => (s.1 + w i * act s.2, s.2 + 1)) (fun _ _ => rfl) 32 s
  simpa [run32] using this

theorem sum_range_mul (f : ℕ → ℝ) (a b : ℕ) :
    ∑ k ∈ range (a * b), f k = ∑ i ∈ range a, ∑ j ∈ range b, f (i * b + j) := by
  induction a with
  | zero => simp
  | succ a ih => rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]

theorem dequantized_low (sb c i : ℕ) (hc : c < 4) (hi : i < 32) :
    dequantized x (sb * 256 + (c * 64 + i)) =
      weight x sb (c * 2) (x.qs (sb * 128 + c * 32 + i) &&& 0x0F) := by
  have h1 : (sb * 256 + (c * 64 + i)) / 256 = sb := by omega
  have h2 : (sb * 256 + (c * 64 + i)) % 256 / 64 = c := by omega
  have h3 : (sb * 256 + (c * 64 + i)) % 64 = i := by omega
  simp only [dequantized, h1, h2, h3, if_pos hi]

theorem dequantized_high (sb c i : ℕ) (hc : c < 4) (hi : i < 32) :
    dequantized x (sb * 256 + (c * 64 + (32 + i))) =
      weight x sb (c * 2 + 1) (x.qs (sb * 128 + c * 32 + i) >>> 4) := by
  have h1 : (sb * 256 + (c * 64 + (32 + i))) / 256 = sb := by omega
  have h2 : (sb * 256 + (c * 64 + (32 + i))) % 256 / 64 = c := by omega
  have h3 : (sb * 256 + (c * 64 + (32 + i))) % 64 = 32 + i := by omega
  have h4 : ¬ 32 + i < 32 := by omega
  simp only [dequantized, h1, h2, h3, if_neg h4, Nat.add_sub_cancel_left]

theorem runBlock_eq (act : ℕ → ℝ) (sb : ℕ) (s : ℝ × ℕ) :
    runBlock x act sb s =
      (s.1 + ∑ k ∈ range 256, dequantized x (sb * 256 + k) * act (s.2 + k), s.2 + 256) := by
  have h := foldl_counter
    (g := fun c k => (∑ i ∈ range 32,
        weight x sb (c * 2) (x.qs (sb * 128 + c * 32 + i) &&& 0x0F) * act (k + i)) +
      ∑ i ∈ range 32,
        weight x sb (c * 2 + 1) (x.qs (sb * 128 + c * 32 + i) >>> 4) * act (k + 32 + i))
    (m := 64)
    (step := fun s c =>
      run32 act (fun i => weight x sb (c * 2 + 1) (x.qs (sb * 128 + c * 32 + i) >>> 4))
        (run32 act (fun i => weight x sb (c * 2) (x.qs (sb * 128 + c * 32 + i) &&& 0x0F)) s))
    (fun s c => by beta_reduce; rw [run32_eq, run32_eq]; exact Prod.ext (by simp only; ring) rfl) 4 s
  rw [runBlock, h]
  refine Prod.ext ?_ rfl
  simp only
  congr 1
  rw [show (256 : ℕ) = 4 * 64 from rfl, sum_range_mul]
  refine Finset.sum_congr rfl fun c hc => ?_
  have hc := Finset.mem_range.mp hc
  rw [show (64 : ℕ) = 32 + 32 from rfl, Finset.sum_range_add]
  refine congrArg₂ (· + ·) ?_ ?_
  · refine Finset.sum_congr rfl fun i hi => ?_
    rw [← dequantized_low x sb c i hc (Finset.mem_range.mp hi)]
    congr 2; omega
  · refine Finset.sum_congr rfl fun i hi => ?_
    rw [← dequantized_high x sb c i hc (Finset.mem_range.mp hi)]
    congr 2; omega

theorem dotScalar_eq (act : ℕ → ℝ) :
    dotScalar x act = ∑ k ∈ range (x.blocks * 256), dequantized x k * act k := by
  have h := foldl_counter
    (g := fun sb k => ∑ i ∈ range 256, dequantized x (sb * 256 + i) * act (k + i)) (m := 256)
    (step := fun s sb => runBlock x act sb s) (fun s sb => runBlock_eq x act sb s) x.blocks (0, 0)
  rw [dotScalar, h, sum_range_mul]
  simp

-- Status: proved
/-- **The dot product is that of the dequantized weights**, for all super-blocks, scale bytes and
4-bit numbers, and so for all 8 sub-blocks of each. -/
theorem dot_is_dequantized_dot (act : List ℝ) (h : act.length = x.blocks * 256) :
    dot x act = some (∑ k ∈ range (x.blocks * 256), dequantized x k * act.getD k 0) := by
  rw [dot, if_neg (by simpa using h), dotScalar_eq]

-- Status: proved
/-- **The length check.** `dot` gives an error exactly for a wrong number of activations. -/
theorem wrong_length_is_refused (act : List ℝ) :
    dot x act = none ↔ act.length ≠ x.blocks * 256 := by
  unfold dot
  split_ifs with h <;> simp [h]

/-- The minimum of sub-block `is`. -/
def minimum (sb is : ℕ) : ℕ := (scaleMin (fun i => x.scales (sb * 12 + i)) is).2

-- Status: proved
/-- **Zero scale.** Where `d = 0` in every super-block, the 4-bit numbers and the scales have no
influence, and the minimum part is what remains: `-dmin * min` times the activations of the
sub-block. If `dmin = 0` too, the result is 0. All indices of the loop lie inside the 12 scale
bytes, the 128 bytes and the activations. -/
theorem zero_scale_leaves_minimum (hd : ∀ sb < x.blocks, x.d sb = 0) (act : List ℝ)
    (h : act.length = x.blocks * 256) :
    dot x act = some (-∑ sb ∈ range x.blocks, x.dmin sb * ∑ is ∈ range 8,
      (minimum x sb is : ℝ) * ∑ i ∈ range 32, act.getD (sb * 256 + is * 32 + i) 0) ∧
    ((∀ sb < x.blocks, x.dmin sb = 0) → dot x act = some 0) ∧
    ∀ sb < x.blocks, ∀ c < 4, ∀ i < 32, c * 2 + 1 + 4 < 12 ∧ c * 32 + i < 128 ∧
      sb * 256 + c * 64 + 32 + i < act.length := by
  have main : dot x act = some (-∑ sb ∈ range x.blocks, x.dmin sb * ∑ is ∈ range 8,
      (minimum x sb is : ℝ) * ∑ i ∈ range 32, act.getD (sb * 256 + is * 32 + i) 0) := by
    rw [dot_is_dequantized_dot x act h, sum_range_mul, ← Finset.sum_neg_distrib]
    refine congrArg some (Finset.sum_congr rfl fun sb hsb => ?_)
    have h0 := hd sb (Finset.mem_range.mp hsb)
    have hw : ∀ is q, weight x sb is q = -(x.dmin sb * minimum x sb is) := by
      intro is q; simp [weight, minimum, h0]
    have s8 : ∀ f : ℕ → ℝ, ∑ j ∈ range 8, f j = ∑ c ∈ range 4, (f (c * 2) + f (c * 2 + 1)) :=
      fun f => by rw [show (8 : ℕ) = 4 * 2 from rfl, sum_range_mul]; simp [Finset.sum_range_succ]
    have s256 : ∀ f : ℕ → ℝ, ∑ k ∈ range 256, f k = ∑ c ∈ range 4,
        (∑ i ∈ range 32, f (c * 64 + i) + ∑ i ∈ range 32, f (c * 64 + (32 + i))) := fun f => by
      rw [show (256 : ℕ) = 4 * 64 from rfl, sum_range_mul]
      exact Finset.sum_congr rfl fun c _ => Finset.sum_range_add (fun p => f (c * 64 + p)) 32 32
    rw [s256, s8, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun c hc => ?_
    have hc := Finset.mem_range.mp hc
    rw [mul_add, neg_add, ← mul_assoc, ← mul_assoc, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib]
    refine congrArg₂ (· + ·) ?_ ?_
    · refine Finset.sum_congr rfl fun i hi => ?_
      rw [dequantized_low x sb c i hc (Finset.mem_range.mp hi), hw,
        show sb * 256 + c * 2 * 32 + i = sb * 256 + (c * 64 + i) by ring, neg_mul]
    · refine Finset.sum_congr rfl fun i hi => ?_
      rw [dequantized_high x sb c i hc (Finset.mem_range.mp hi), hw,
        show sb * 256 + (c * 2 + 1) * 32 + i = sb * 256 + (c * 64 + (32 + i)) by ring, neg_mul]
  refine ⟨main, fun hm => ?_, fun sb hsb c hc i hi => ⟨by omega, by omega, by omega⟩⟩
  rw [main]
  refine congrArg some ?_
  rw [neg_eq_zero]
  exact Finset.sum_eq_zero fun sb hsb => by rw [hm sb (Finset.mem_range.mp hsb), zero_mul]

end ProvableContracts.Quantization.InterleavedQ4kDot
