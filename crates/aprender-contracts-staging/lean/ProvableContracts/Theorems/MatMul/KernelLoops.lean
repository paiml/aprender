import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import ProvableContracts.Theorems.Quantization.ClampThenRound

/-!
# The matmul loops: shape, associativity, distributivity, and the error of the quantized dot product

Part one models `matmul_scalar` in `crates/aprender-contracts/src/kernels/matmul.rs`: the three length
checks, then for every row `i` and column `j` the sum over `k` from `0.0`, written to
`c[i * n + j]`. A buffer is a list. A failed check is `none`. The values lie in any semiring, so the
algebra is exact; the rounding of `f32` is not covered, and `f32` is not associative.

Part two models `fused_q8_0_q8_0_dot_scalar` in `crates/aprender-serve/src/quantize/fused_q8_0_q8_0.rs`
and `quantize_activations_q8_0` in `crates/aprender-serve/src/quantize/quantize_rmsnorm_into.rs`:
blocks of 32 values with one scale each, whole numbers from -128 to 127, an integer sum per block,
multiplied once by the product of the two scales. Over the reals. Not covered: the rounding of `f32`,
the storage of a weight scale as `f16`, and the SIMD version.
-/

namespace ProvableContracts.MatMul.KernelLoops

open Finset ProvableContracts.Quantization.ClampThenRound

/-! ## Part one: `matmul_scalar` -/

section Loops

variable {R : Type*} [Semiring R]

/-- The inner loop: `sum = 0; for k in 0..p { sum += a[i * p + k] * b[k * n + j] }`. -/
def entry (p n : ℕ) (a b : List R) (i j : ℕ) : R :=
  (List.range p).foldl (fun s k => s + a.getD (i * p + k) 0 * b.getD (k * n + j) 0) 0

/-- The two outer loops, writing into `c`. -/
def fill (m p n : ℕ) (a b c : List R) : List R :=
  (List.range m).foldl
    (fun c i => (List.range n).foldl (fun c j => c.set (i * n + j) (entry p n a b i j)) c) c

/-- `matmul_scalar(a, b, m, p, n, c)`; `none` is a failed `assert_eq!`. -/
def matmulScalar (m p n : ℕ) (a b c : List R) : Option (List R) :=
  if a.length = m * p ∧ b.length = p * n ∧ c.length = m * n then some (fill m p n a b c) else none

theorem foldl_add (f : ℕ → R) (n : ℕ) (z : R) :
    (List.range n).foldl (fun s k => s + f k) z = z + ∑ k ∈ range n, f k := by
  induction n with
  | zero => simp
  | succ n ih => rw [List.range_succ, List.foldl_append, ih, sum_range_succ]; simp [add_assoc]

theorem entry_eq (p n : ℕ) (a b : List R) (i j : ℕ) :
    entry p n a b i j = ∑ k ∈ range p, a.getD (i * p + k) 0 * b.getD (k * n + j) 0 := by
  rw [entry, foldl_add, zero_add]

/-- One row of writes: length kept, the row's cells set, the others as before. -/
theorem fill_row (n i : ℕ) (f : ℕ → R) (c : List R) (q : ℕ) (hc : i * n + q ≤ c.length) :
    let out := (List.range q).foldl (fun c j => c.set (i * n + j) (f j)) c
    out.length = c.length ∧
      ∀ t, out.getD t 0 = if i * n ≤ t ∧ t < i * n + q then f (t - i * n) else c.getD t 0 := by
  induction q with
  | zero =>
    refine ⟨rfl, fun t => ?_⟩
    rw [if_neg (by omega)]
    rfl
  | succ q ih =>
    obtain ⟨h1, h2⟩ := ih (by omega)
    dsimp only at h1 h2 ⊢
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    refine ⟨by rw [List.length_set, h1], fun t => ?_⟩
    rw [List.getD_eq_getElem?_getD, List.getElem?_set]
    by_cases ht : i * n + q = t
    · rw [if_pos ht, if_pos (by omega), if_pos (by omega)]
      simp [← ht]
    · rw [if_neg ht, ← List.getD_eq_getElem?_getD, h2]
      by_cases h : i * n ≤ t ∧ t < i * n + q
      · rw [if_pos h, if_pos (by omega)]
      · rw [if_neg h, if_neg (by omega)]

/-- All rows: position `t` holds the sum of row `t / n` and column `t % n`. -/
theorem fill_spec (p n : ℕ) (a b c : List R) (m : ℕ) (hc : m * n ≤ c.length) :
    (fill m p n a b c).length = c.length ∧
      ∀ t, (fill m p n a b c).getD t 0 =
        if t < m * n then entry p n a b (t / n) (t % n) else c.getD t 0 := by
  induction m with
  | zero => exact ⟨rfl, fun t => by simp [fill]⟩
  | succ m ih =>
    have hs : (m + 1) * n = m * n + n := by ring
    obtain ⟨h1, h2⟩ := ih (by omega)
    obtain ⟨h3, h4⟩ := fill_row n m (entry p n a b m) (fill m p n a b c) n (by omega)
    have hf : fill (m + 1) p n a b c =
        (List.range n).foldl (fun c j => c.set (m * n + j) (entry p n a b m j))
          (fill m p n a b c) := by
      rw [fill, List.range_succ, List.foldl_append]; rfl
    rw [hf]
    refine ⟨h3.trans h1, fun t => ?_⟩
    rw [h4, h2]
    by_cases h : m * n ≤ t ∧ t < m * n + n
    · have hn : 0 < n := by omega
      have hd : t / n = m := by
        rw [Nat.div_eq_iff hn]
        omega
      have hm : t % n = t - m * n := by
        have := Nat.div_add_mod t n
        rw [hd, Nat.mul_comm] at this
        omega
      rw [if_pos h, if_pos (by omega), hd, hm]
    · rw [if_neg h]
      by_cases h' : t < m * n
      · rw [if_pos h', if_pos (by omega)]
      · rw [if_neg h', if_neg (by omega)]

/-- Entry `(i, j)` of the product, read from the output buffer. -/
theorem fill_entry {m p n : ℕ} {a b c : List R} (hc : c.length = m * n) {i j : ℕ} (hi : i < m)
    (hj : j < n) : (fill m p n a b c).getD (i * n + j) 0 =
      ∑ k ∈ range p, a.getD (i * p + k) 0 * b.getD (k * n + j) 0 := by
  have h1 : (i + 1) * n ≤ m * n := Nat.mul_le_mul_right n hi
  have h2 : (i + 1) * n = i * n + n := by ring
  rw [(fill_spec p n a b c m hc.ge).2, if_pos (by omega), Nat.add_comm, Nat.add_mul_div_right _ _
    (by omega), Nat.div_eq_of_lt hj, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj, zero_add,
    entry_eq]

/-- Two buffers of `m * n` values with the same entries are the same. -/
theorem ext_entries {m n : ℕ} {x y : List R} (hx : x.length = m * n) (hy : y.length = m * n)
    (h : ∀ i j, i < m → j < n → x.getD (i * n + j) 0 = y.getD (i * n + j) 0) : x = y := by
  refine List.ext_getElem (hx.trans hy.symm) fun t h1 h2 => ?_
  have hn : 0 < n := by
    rcases Nat.eq_zero_or_pos n with e | e
    · simp [e] at hx; simp [hx] at h1
    · exact e
  have := h (t / n) (t % n) (Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)) (Nat.mod_lt _ hn)
  rw [Nat.mul_comm, Nat.div_add_mod] at this
  simpa [h1, h2] using this

-- Status: proved
/-- **Shape.** With `A : m × p`, `B : p × n` and room for `m × n` values the call succeeds, the output
has `m * n` values, and row `i`, column `j` of an `m × n` matrix holds `Σ_k A[i,k] B[k,j]`. If a
length does not fit its shape, the call is refused. -/
theorem output_is_rows_by_cols (m p n : ℕ) (a b c : List R) :
    (a.length = m * p → b.length = p * n → c.length = m * n →
      ∃ out, matmulScalar m p n a b c = some out ∧ out.length = m * n ∧
        ∀ i j, i < m → j < n → out.getD (i * n + j) 0 =
          ∑ k ∈ range p, a.getD (i * p + k) 0 * b.getD (k * n + j) 0) ∧
      (¬ (a.length = m * p ∧ b.length = p * n ∧ c.length = m * n) →
        matmulScalar m p n a b c = none) := by
  refine ⟨fun ha hb hc => ⟨fill m p n a b c, if_pos ⟨ha, hb, hc⟩, ?_, ?_⟩, fun h => if_neg h⟩
  · rw [(fill_spec p n a b c m hc.ge).1, hc]
  · exact fun i j hi hj => fill_entry hc hi hj

-- Status: proved
/-- **Associativity.** `(AB)C` and `A(BC)`, each computed by two calls, are the same buffer, whatever
the four output buffers held before. -/
theorem loops_assoc {m p q n : ℕ} {a b c : List R} (ha : a.length = m * p) (hb : b.length = p * q)
    (hc : c.length = q * n) {o₁ o₂ o₃ o₄ : List R} (h₁ : o₁.length = m * q)
    (h₂ : o₂.length = m * n) (h₃ : o₃.length = p * n) (h₄ : o₄.length = m * n) :
    ∃ ab bc out, matmulScalar m p q a b o₁ = some ab ∧ matmulScalar m q n ab c o₂ = some out ∧
      matmulScalar p q n b c o₃ = some bc ∧ matmulScalar m p n a bc o₄ = some out := by
  have l₁ : (fill m p q a b o₁).length = m * q := by rw [(fill_spec p q a b o₁ m h₁.ge).1, h₁]
  have l₃ : (fill p q n b c o₃).length = p * n := by rw [(fill_spec q n b c o₃ p h₃.ge).1, h₃]
  refine ⟨_, _, _, if_pos ⟨ha, hb, h₁⟩, if_pos ⟨l₁, hc, h₂⟩, if_pos ⟨hb, hc, h₃⟩, ?_⟩
  rw [matmulScalar, if_pos ⟨ha, l₃, h₄⟩]
  congr 1
  refine ext_entries (m := m) (n := n) ?_ ?_ fun i j hi hj => ?_
  · rw [(fill_spec p n a _ o₄ m h₄.ge).1, h₄]
  · rw [(fill_spec q n _ c o₂ m h₂.ge).1, h₂]
  · rw [fill_entry h₄ hi hj, fill_entry h₂ hi hj]
    have e₁ : ∀ k ∈ range p, a.getD (i * p + k) 0 * (fill p q n b c o₃).getD (k * n + j) 0 =
        ∑ l ∈ range q, a.getD (i * p + k) 0 * (b.getD (k * q + l) 0 * c.getD (l * n + j) 0) :=
      fun k hk => by rw [fill_entry h₃ (mem_range.mp hk) hj, mul_sum]
    have e₂ : ∀ l ∈ range q, (fill m p q a b o₁).getD (i * q + l) 0 * c.getD (l * n + j) 0 =
        ∑ k ∈ range p, a.getD (i * p + k) 0 * (b.getD (k * q + l) 0 * c.getD (l * n + j) 0) :=
      fun l hl => by
        rw [fill_entry h₁ hi (mem_range.mp hl), sum_mul]
        exact sum_congr rfl fun k _ => mul_assoc _ _ _
    rw [sum_congr rfl e₁, sum_congr rfl e₂, sum_comm]

-- Status: proved
/-- **Distributivity.** `A(B + C)` is `AB + AC`, sums value by value. -/
theorem loops_distrib {m p n : ℕ} {a b c : List R} (ha : a.length = m * p) (hb : b.length = p * n)
    (hc : c.length = p * n) {o₁ o₂ o₃ : List R} (h₁ : o₁.length = m * n) (h₂ : o₂.length = m * n)
    (h₃ : o₃.length = m * n) :
    ∃ ab ac, matmulScalar m p n a b o₁ = some ab ∧ matmulScalar m p n a c o₂ = some ac ∧
      matmulScalar m p n a (List.zipWith (· + ·) b c) o₃ = some (List.zipWith (· + ·) ab ac) := by
  have zip : ∀ {x y : List R} (t : ℕ), x.length = y.length →
      (List.zipWith (· + ·) x y).getD t 0 = x.getD t 0 + y.getD t 0 := by
    intro x y t h
    by_cases ht : t < x.length
    · have ht' : t < y.length := h ▸ ht
      simp [ht, ht']
    · have ht' : ¬ t < y.length := h ▸ ht
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt ht),
        List.getElem?_eq_none (Nat.le_of_not_lt ht'), List.getElem?_zipWith]
  have hz : (List.zipWith (· + ·) b c).length = p * n := by simp [hb, hc]
  have l₁ : (fill m p n a b o₁).length = m * n := by rw [(fill_spec p n a b o₁ m h₁.ge).1, h₁]
  have l₂ : (fill m p n a c o₂).length = m * n := by rw [(fill_spec p n a c o₂ m h₂.ge).1, h₂]
  refine ⟨_, _, if_pos ⟨ha, hb, h₁⟩, if_pos ⟨ha, hc, h₂⟩, ?_⟩
  rw [matmulScalar, if_pos ⟨ha, hz, h₃⟩]
  congr 1
  refine ext_entries (m := m) (n := n) ?_ ?_ fun i j hi hj => ?_
  · rw [(fill_spec p n a _ o₃ m h₃.ge).1, h₃]
  · simp [l₁, l₂]
  · rw [zip _ (l₁.trans l₂.symm), fill_entry h₃ hi hj, fill_entry h₁ hi hj, fill_entry h₂ hi hj,
      ← sum_add_distrib]
    exact sum_congr rfl fun k _ => by rw [zip _ (hb.trans hc.symm), mul_add]

end Loops

/-! ## Part two: the quantized dot product -/

/-- `fused_q8_0_q8_0_dot_scalar` for `n` values: per block the integer sum, times the product of the
scales. The Rust loop leaves a block at the first position outside `n`; here those are skipped. -/
noncomputable def blockDot (n : ℕ) (sw sa : ℕ → ℝ) (qw qa : ℕ → ℤ) : ℝ :=
  (List.range ((n + 31) / 32)).foldl (fun total b =>
    total + sw b * sa b * (((List.range 32).foldl
      (fun s j => s + if 32 * b + j < n then qw (32 * b + j) * qa (32 * b + j) else 0) 0 : ℤ) : ℝ)) 0

/-- `(x / scale).round().clamp(-128, 127)`, with the scale of the block of `i`. -/
noncomputable def level (s : ℕ → ℝ) (x : ℕ → ℝ) (i : ℕ) : ℤ :=
  clampInt (-128) 127 (roundAway (x i / s (i / 32)))

/-- The largest size in block `b`, from `0.0`. -/
noncomputable def blockMax (n : ℕ) (x : ℕ → ℝ) (b : ℕ) : ℝ :=
  (List.range 32).foldl (fun m j => if 32 * b + j < n then max m |x (32 * b + j)| else m) 0

/-- The scales of `quantize_activations_q8_0`. -/
noncomputable def actScale (n : ℕ) (x : ℕ → ℝ) (b : ℕ) : ℝ :=
  if blockMax n x b > 1e-10 then blockMax n x b / 127 else 1 / 127

/-- Scales that are positive and reach every value of their block with 127 steps. -/
def Reaches (n : ℕ) (s x : ℕ → ℝ) : Prop := ∀ i, i < n → 0 < s (i / 32) ∧ |x i| ≤ 127 * s (i / 32)

theorem le_blockMax (n : ℕ) (x : ℕ → ℝ) (b : ℕ) {j : ℕ} (hj : j < 32) (hn : 32 * b + j < n) :
    |x (32 * b + j)| ≤ blockMax n x b := by
  have key : ∀ q, ∀ j < q, 32 * b + j < n → |x (32 * b + j)| ≤
      (List.range q).foldl (fun m j => if 32 * b + j < n then max m |x (32 * b + j)| else m) 0 := by
    intro q
    induction q with
    | zero => intro j hj; omega
    | succ q ih =>
      intro j hj hn
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      by_cases e : j = q
      · subst e; rw [if_pos hn]; exact le_max_right _ _
      · have := ih j (by omega) hn
        split
        · exact le_max_of_le_left this
        · exact this
  exact key 32 j hj hn

-- Status: proved
/-- The scales the code picks do reach every value. -/
theorem actScale_reaches (n : ℕ) (x : ℕ → ℝ) : Reaches n (actScale n x) x := by
  intro i hi
  have e : 32 * (i / 32) + i % 32 = i := Nat.div_add_mod i 32
  have h := le_blockMax n x (i / 32) (Nat.mod_lt i (by omega)) (by omega)
  rw [e] at h
  unfold actScale
  split
  · next hp =>
    have h0 : (0 : ℝ) < blockMax n x (i / 32) := lt_trans (by norm_num) hp
    exact ⟨by positivity, by linarith⟩
  · next hp =>
    exact ⟨by norm_num, h.trans ((not_lt.mp hp).trans (by norm_num))⟩

theorem abs_roundAway_sub (x : ℝ) : |(roundAway x : ℝ) - x| ≤ 1 / 2 := by
  unfold roundAway
  split
  · have h1 := Int.floor_le (x + 1 / 2)
    have h2 := Int.lt_floor_add_one (x + 1 / 2)
    rw [abs_le]; constructor <;> linarith
  · have h1 := Int.floor_le (-x + 1 / 2)
    have h2 := Int.lt_floor_add_one (-x + 1 / 2)
    push_cast
    rw [abs_le]; constructor <;> linarith

-- Status: proved
/-- A value read back is off by at most half a step: the clamp never cuts. -/
theorem read_back_error {n : ℕ} {s x : ℕ → ℝ} (h : Reaches n s x) {i : ℕ} (hi : i < n) :
    |(level s x i : ℝ) * s (i / 32) - x i| ≤ s (i / 32) / 2 := by
  obtain ⟨hs, hx⟩ := h i hi
  obtain ⟨h1, h2⟩ := abs_le.mp hx
  have u : roundAway (x i / s (i / 32)) ≤ 127 := by
    have := roundAway_mono (show x i / s (i / 32) ≤ ((127 : ℤ) : ℝ) by
      rw [div_le_iff₀ hs]; push_cast; exact h2)
    rwa [roundAway_int] at this
  have l : -127 ≤ roundAway (x i / s (i / 32)) := by
    have := roundAway_mono (show ((-127 : ℤ) : ℝ) ≤ x i / s (i / 32) by
      rw [le_div_iff₀ hs]; push_cast; linarith)
    rwa [roundAway_int] at this
  have c : level s x i = roundAway (x i / s (i / 32)) := by unfold level clampInt; omega
  have e : (roundAway (x i / s (i / 32)) : ℝ) * s (i / 32) - x i =
      ((roundAway (x i / s (i / 32)) : ℝ) - x i / s (i / 32)) * s (i / 32) := by
    field_simp
  rw [c, e, abs_mul, abs_of_pos hs]
  have := mul_le_mul_of_nonneg_right (abs_roundAway_sub (x i / s (i / 32))) hs.le
  linarith

/-- Summing block by block is summing over all positions. -/
theorem sum_blocks (f : ℕ → ℝ) (B : ℕ) :
    ∑ b ∈ range B, ∑ j ∈ range 32, f (32 * b + j) = ∑ i ∈ range (32 * B), f i := by
  induction B with
  | zero => simp
  | succ B ih => rw [sum_range_succ, ih, Nat.mul_succ, sum_range_add]

-- Status: proved
/-- The integer form is the dot product of the values read back. -/
theorem blockDot_eq (n : ℕ) (sw sa : ℕ → ℝ) (qw qa : ℕ → ℤ) :
    blockDot n sw sa qw qa =
      ∑ i ∈ range n, ((qw i : ℝ) * sw (i / 32)) * ((qa i : ℝ) * sa (i / 32)) := by
  set g : ℕ → ℝ := fun i =>
    if i < n then ((qw i : ℝ) * sw (i / 32)) * ((qa i : ℝ) * sa (i / 32)) else 0 with hg
  have h1 : blockDot n sw sa qw qa =
      ∑ b ∈ range ((n + 31) / 32), ∑ j ∈ range 32, g (32 * b + j) := by
    unfold blockDot
    rw [foldl_add, zero_add]
    refine sum_congr rfl fun b _ => ?_
    rw [foldl_add, zero_add, Int.cast_sum, mul_sum]
    refine sum_congr rfl fun j hj => ?_
    have hd : (32 * b + j) / 32 = b := by have := mem_range.mp hj; omega
    simp only [hg, hd]
    split
    · push_cast; ring
    · simp
  rw [h1, sum_blocks]
  symm
  have hs : range n ⊆ range (32 * ((n + 31) / 32)) := range_subset_range.mpr (by omega)
  rw [← sum_subset hs fun i _ hi => if_neg (by simpa using hi)]
  exact sum_congr rfl fun i hi => (if_pos (mem_range.mp hi)).symm

-- Status: proved
/-- **The quantized dot product has a bounded error.** Against the values read back, whatever the
numbers and scales are, there is none. Against the values before quantization it is at most half a
step of each factor times the other, plus a quarter of the product of the steps, summed. The weights
may use any scales that reach them; the activations use those of `quantize_activations_q8_0`. -/
theorem quantized_error (n : ℕ) :
    (∀ (sw sa : ℕ → ℝ) (qw qa : ℕ → ℤ),
      |blockDot n sw sa qw qa -
        ∑ i ∈ range n, ((qw i : ℝ) * sw (i / 32)) * ((qa i : ℝ) * sa (i / 32))| = 0) ∧
      (∀ sw w x : ℕ → ℝ, Reaches n sw w →
        |blockDot n sw (actScale n x) (level sw w) (level (actScale n x) x) -
          ∑ i ∈ range n, w i * x i| ≤
        ∑ i ∈ range n, (sw (i / 32) / 2 * |x i| + actScale n x (i / 32) / 2 * |w i| +
          sw (i / 32) * actScale n x (i / 32) / 4)) := by
  refine ⟨fun sw sa qw qa => by rw [blockDot_eq, sub_self, abs_zero], fun sw w x hw => ?_⟩
  rw [blockDot_eq, ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
  have hi := mem_range.mp hi
  have hx := actScale_reaches n x
  have e₁ := read_back_error hw hi
  have e₂ := read_back_error hx hi
  have p₁ := (hw i hi).1
  set u := (level sw w i : ℝ) * sw (i / 32) with hu
  set v := (level (actScale n x) x i : ℝ) * actScale n x (i / 32) with hv
  have split : u * v - w i * x i = (u - w i) * x i + (v - x i) * w i + (u - w i) * (v - x i) := by
    ring
  rw [split]
  have t₁ := mul_le_mul_of_nonneg_right e₁ (abs_nonneg (x i))
  have t₂ := mul_le_mul_of_nonneg_right e₂ (abs_nonneg (w i))
  have t₃ := mul_le_mul e₁ e₂ (abs_nonneg _) (by linarith)
  have a₁ := abs_add_le ((u - w i) * x i + (v - x i) * w i) ((u - w i) * (v - x i))
  have a₂ := abs_add_le ((u - w i) * x i) ((v - x i) * w i)
  rw [abs_mul (u - w i) (v - x i)] at a₁
  rw [abs_mul, abs_mul] at a₂
  linarith

end ProvableContracts.MatMul.KernelLoops
