import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic

/-!
# Old claims about numbers

* 53: the inverse frequencies of the rotary position encoding (`RoPE::new`).
* 323: the number of threads for a matrix product (`gemm_blis_parallel`).
* 324: Amdahl's law (`amdahl`).
* 326: the 6-bit weights as the ARM kernel unpacks them (`slice_dot`).

Whole-number steps are exact, with the width of the type. 53 and 324 are over the real numbers;
the code computes them in `f32` and `f64`.
-/

namespace ProvableContracts.Claims

/-! ## 53: inverse frequencies -/

/-- `RoPE::new(dim, base)` in `crates/aprender-serve/src/layers/position.rs`: it refuses 0 and an
    odd `dim`, then pushes `base^(-2 i / dim)` for `i` in `0..dim/2`. -/
noncomputable def invFreq (dim : ℕ) (base : ℝ) : Option (List ℝ) :=
  if dim = 0 then none
  else if dim % 2 ≠ 0 then none
  else some ((List.range (dim / 2)).map fun i : ℕ => base ^ (-2 * (i : ℝ) / (dim : ℝ)))

/-- Only 0 and an odd size are refused. -/
theorem invFreq_refuses (dim : ℕ) (base : ℝ) :
    invFreq dim base = none ↔ dim = 0 ∨ dim % 2 = 1 := by
  unfold invFreq
  split_ifs with h0 h1 <;> simp <;> omega

/-- What `RoPE::new` returns: half as many frequencies as the head size, all positive, and for a
    base over 1 none over 1 and each smaller than the one before. The code does not check the
    base: 0 gives an infinite entry, a negative one gives NaN, one under 1 a rising list. -/
theorem invFreq_spec {dim : ℕ} {base : ℝ} {f : List ℝ} (hb : 0 < base)
    (h : invFreq dim base = some f) :
    2 * f.length = dim ∧ (∀ x ∈ f, 0 < x) ∧
      (1 < base → (∀ x ∈ f, x ≤ 1) ∧ f.Pairwise (· > ·)) := by
  unfold invFreq at h
  split_ifs at h with h0 h1
  have hd : (0 : ℝ) < dim := by exact_mod_cast Nat.pos_of_ne_zero h0
  obtain rfl := Option.some.inj h
  refine ⟨by simp; omega, ?_, fun h1b => ⟨?_, ?_⟩⟩
  · simp only [List.mem_map]
    rintro x ⟨i, -, rfl⟩
    exact Real.rpow_pos_of_pos hb _
  · simp only [List.mem_map]
    rintro x ⟨i, -, rfl⟩
    apply Real.rpow_le_one_of_one_le_of_nonpos h1b.le
    apply div_nonpos_of_nonpos_of_nonneg _ hd.le
    have : (0 : ℝ) ≤ i := Nat.cast_nonneg i
    linarith
  · refine List.pairwise_map.mpr (List.pairwise_lt_range.imp fun {a b} hab => ?_)
    have hab' : (a : ℝ) < b := by exact_mod_cast hab
    exact Real.rpow_lt_rpow_of_exponent_lt h1b (div_lt_div_of_pos_right (by linarith) hd)

/-- The inference engine does not call `RoPE::new`: `apply_rope` in `gguf/inference/rope.rs`, and
    its twins in `inference/norm.rs` and `apr_transformer/`, write `1 / theta^(2 i / dim)`. For a
    positive base that is the same number, so the rule above holds there too, for each frequency
    they compute. The first one keeps room for 128 of them, so only for head sizes up to 256. -/
theorem invFreq_engine {base : ℝ} (hb : 0 < base) (i dim : ℕ) :
    1 / base ^ (2 * (i : ℝ) / (dim : ℝ)) = base ^ (-2 * (i : ℝ) / (dim : ℝ)) := by
  rw [one_div, ← Real.rpow_neg hb.le]
  congr 1
  ring

/-- Real numbers: head size 4 and base 10000 give `[1, 0.01]`. -/
example : invFreq 4 10000 = some [1, 1 / 100] := by
  have h : (10000 : ℝ) ^ (-2 * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ)) = 1 / 100 := by
    rw [show (10000 : ℝ) = (100 : ℝ) ^ (2 : ℝ) by norm_num, ← Real.rpow_mul (by norm_num),
      show (2 : ℝ) * (-2 * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ)) = -1 by norm_num, Real.rpow_neg_one]
    norm_num
  have hl : invFreq 4 10000 = some [10000 ^ (-2 * ((0 : ℕ) : ℝ) / ((4 : ℕ) : ℝ)),
      10000 ^ (-2 * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ))] := rfl
  rw [hl, h]
  norm_num

/-- The base must be over 1: base 1/4 passes the checks of the code and the list rises. -/
example : invFreq 4 (1 / 4) = some [1, 2] := by
  have h : (1 / 4 : ℝ) ^ (-2 * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ)) = 2 := by
    rw [show (1 / 4 : ℝ) = (2 : ℝ) ^ (-2 : ℝ) by
        rw [Real.rpow_neg (by norm_num)]; norm_num, ← Real.rpow_mul (by norm_num),
      show (-2 : ℝ) * (-2 * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ)) = 1 by norm_num, Real.rpow_one]
  have hl : invFreq 4 (1 / 4) = some [(1 / 4) ^ (-2 * ((0 : ℕ) : ℝ) / ((4 : ℕ) : ℝ)),
      (1 / 4) ^ (-2 * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ))] := rfl
  rw [hl, h]
  simp

/-! ## 323: threads for a matrix product -/

/-- `max_threads` in `gemm_blis_parallel`, `crates/aprender-compute/src/blis/parallel.rs`.
    `phys` is `num_cpus::get_physical()`. -/
def gemmCap (flops phys : ℕ) : ℕ :=
  if flops < 64000000 then min 2 phys
  else if flops < 512000000 then min 4 phys
  else if flops < 4000000000 then min 8 phys
  else min (max (phys / 2) 8) phys

/-- The most threads `gemm_blis_parallel` gives work to, for `A` of `m × k` times `B` of `k × n`.
    `flops` wraps at the width `w` of `usize`; `gemm_should_run_serial` decides about one thread;
    `pool` is `rayon::current_num_threads()`. `partition_m` cuts the rows into at most this many
    pieces, one turn of its loop for each thread. -/
def gemmThreads (w m n k phys pool : ℕ) : ℕ :=
  let flops := m * n * k % 2 ^ w
  if flops < 8000000 ∨ (flops < 64000000 ∧ n < 192) then 1
  else min pool (gemmCap flops phys)

/-- Never 0, never more than the machine has cores, never more than the pool has threads, for all
    sizes, also when `flops` wraps. Both counts are at least 1 by the promise of `num_cpus` and
    `rayon`; with 0 threads the code would divide by zero. -/
theorem gemmThreads_range (w m n k : ℕ) {phys pool : ℕ} (hp : 1 ≤ phys) (hr : 1 ≤ pool) :
    1 ≤ gemmThreads w m n k phys pool ∧ gemmThreads w m n k phys pool ≤ phys ∧
      gemmThreads w m n k phys pool ≤ pool := by
  simp only [gemmThreads, gemmCap]
  split_ifs <;> omega

theorem gemmCap_mono {a b : ℕ} (h : a ≤ b) (phys : ℕ) : gemmCap a phys ≤ gemmCap b phys := by
  simp only [gemmCap]
  split_ifs <;> omega

/-- A product that is larger in every direction never gets fewer threads, as long as the larger
    `flops` fits into `usize`. With 64 bits it does when each of the three matrices is smaller than
    16 TiB; with 32 bits it need not (see the example below). -/
theorem gemmThreads_mono {w m n k m' n' k' phys pool : ℕ} (hp : 1 ≤ phys) (hr : 1 ≤ pool)
    (hm : m ≤ m') (hn : n ≤ n') (hk : k ≤ k') (hfit : m' * n' * k' < 2 ^ w) :
    gemmThreads w m n k phys pool ≤ gemmThreads w m' n' k' phys pool := by
  have hle : m * n * k ≤ m' * n' * k' := Nat.mul_le_mul (Nat.mul_le_mul hm hn) hk
  have hcap := gemmCap_mono hle phys
  have hone := (gemmThreads_range w m' n' k' hp hr).1
  simp only [gemmThreads, Nat.mod_eq_of_lt hfit, Nat.mod_eq_of_lt (hle.trans_lt hfit)] at hone ⊢
  generalize m * n * k = a at *
  generalize m' * n' * k' = b at *
  split_ifs at hone ⊢ <;> omega

/-- 24 cores, pool of 48: 1, 2, 4, 8 and 12 threads for squares of 128, 256, 512, 1024, 2048. -/
example : [128, 256, 512, 1024, 2048].map (fun s => gemmThreads 64 s s s 24 48) =
    [1, 2, 4, 8, 12] := by decide

/-- "Larger" must mean every direction: a thin product with four times the work gets fewer
    threads (1024 × 256 times 256 × 128 against 200 × 200 times 200 × 200). -/
example : gemmThreads 64 1024 128 256 24 48 = 1 ∧ gemmThreads 64 200 200 200 24 48 = 2 ∧
    4 * (200 * 200 * 200) < 1024 * 128 * 256 := by decide

/-- The hypothesis `hfit` is needed: with a 32-bit `usize` a square of 1600 gets 12 threads and
    one of 1626 gets 1, because `1626³` wraps to 3975080. With 64 bits both get 12. -/
example : gemmThreads 32 1600 1600 1600 24 48 = 12 ∧ gemmThreads 32 1626 1626 1626 24 48 = 1 ∧
    gemmThreads 64 1626 1626 1626 24 48 = 12 := by decide

/-! ## 324: Amdahl's law -/

/-- `amdahl(p, n)` in `crates/aprender-cgp/src/profilers/rayon_parallel.rs`. -/
noncomputable def amdahl (p : ℝ) (n : ℕ) : ℝ := 1 / ((1 - p) + p / n)

/-- With a parallel part `p` between 0 and 1 and at least one thread, the gain is at least 1, at
    most the number of threads, and for `p < 1` at most `1 / (1 - p)`, however many threads. The
    code checks neither: for 0 threads and `p > 0` it divides by zero and answers 0. -/
theorem amdahl_bounds {p : ℝ} {n : ℕ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (hn : 1 ≤ n) :
    1 ≤ amdahl p n ∧ amdahl p n ≤ n ∧ (p < 1 → amdahl p n ≤ 1 / (1 - p)) := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hpos : (0 : ℝ) < n := by linarith
  have hq : 0 ≤ p / n := div_nonneg h0 hpos.le
  have hqp : p / n ≤ p := div_le_self h0 hn'
  have hlow : 1 / (n : ℝ) ≤ (1 - p) + p / n := by
    rw [div_le_iff₀ hpos, add_mul, div_mul_cancel₀ p hpos.ne']
    nlinarith
  have hd : 0 < (1 - p) + p / n := lt_of_lt_of_le (by positivity) hlow
  refine ⟨?_, ?_, fun hp => ?_⟩
  · rw [amdahl, le_div_iff₀ hd]
    linarith
  · rw [amdahl, div_le_iff₀ hd]
    calc (1 : ℝ) = n * (1 / n) := by field_simp
      _ ≤ n * ((1 - p) + p / n) := mul_le_mul_of_nonneg_left hlow hpos.le
  · exact one_div_le_one_div_of_le (by linarith) (by linarith)

/-- Real numbers: 95 of 100 parts in parallel and 8 threads give 160/27, about 5.93; the bounds
    are 8 and 20. -/
example : amdahl (95 / 100) 8 = 160 / 27 := by norm_num [amdahl]

/-! ## 326: unpacking 6-bit weights on ARM -/

/-- `mk` in `slice_dot`, `crates/aprender-serve/src/quantize/neon_q6k_matvec4.rs`, for one lane:
    `vsubq_s8(vorrq_u8(lo, vshlq_n_u8::<4>(hi)), 32)`, all in 8 bits. -/
def q6Lane (lo hi : BitVec 8) : BitVec 8 := (lo ||| (hi <<< 4)) - 32#8

/-- `q0 .. q3` of `slice_dot` for one lane, from two bytes of low bits and one of high bits. -/
def q6Unpack (ql0 ql1 qh : BitVec 8) : Fin 4 → BitVec 8 :=
  ![q6Lane (ql0 &&& 0x0F#8) (qh &&& 3#8), q6Lane (ql1 &&& 0x0F#8) ((qh >>> 2) &&& 3#8),
    q6Lane (ql0 >>> 4) ((qh >>> 4) &&& 3#8), q6Lane (ql1 >>> 4) (qh >>> 6)]

/-- The packing of the GGML format (`quantize_row_q6_K`): add 32, the low four bits of values 0
    and 2 into the first byte, of 1 and 3 into the second, the high pairs into the third. -/
def q6Pack (q : Fin 4 → BitVec 8) : BitVec 8 × BitVec 8 × BitVec 8 :=
  (((q 0 + 32#8) &&& 0x0F#8) ||| (((q 2 + 32#8) &&& 0x0F#8) <<< 4),
   ((q 1 + 32#8) &&& 0x0F#8) ||| (((q 3 + 32#8) &&& 0x0F#8) <<< 4),
   ((q 0 + 32#8) >>> 4) ||| (((q 1 + 32#8) >>> 4) <<< 2) ||| (((q 2 + 32#8) >>> 4) <<< 4)
     ||| (((q 3 + 32#8) >>> 4) <<< 6))

/-- The 8-bit steps of the ARM kernel give the same number as the plain code of
    `dequantize_q6_k_into`, which takes the 32 away in 32 bits: no step wraps. -/
theorem q6Lane_value : ∀ lo hi : BitVec 8, lo.toNat < 16 → hi.toNat < 4 →
    (q6Lane lo hi).toInt = (lo.toNat : ℤ) + 16 * hi.toNat - 32 := by
  decide +kernel

/-- Every byte pattern unpacks to four numbers from -32 to 31. -/
theorem q6Unpack_range (ql0 ql1 qh : BitVec 8) (i : Fin 4) :
    -32 ≤ (q6Unpack ql0 ql1 qh i).toInt ∧ (q6Unpack ql0 ql1 qh i).toInt ≤ 31 := by
  have low : ∀ b : BitVec 8, (b &&& 0x0F#8).toNat < 16 ∧ (b >>> 4).toNat < 16 ∧
      (b &&& 3#8).toNat < 4 ∧ (b >>> 6).toNat < 4 := by decide +kernel
  have key : ∀ lo hi : BitVec 8, lo.toNat < 16 → hi.toNat < 4 →
      -32 ≤ (q6Lane lo hi).toInt ∧ (q6Lane lo hi).toInt ≤ 31 := by
    intro lo hi h1 h2
    rw [q6Lane_value lo hi h1 h2]
    omega
  fin_cases i
  · exact key _ _ (low ql0).1 (low qh).2.2.1
  · exact key _ _ (low ql1).1 (low (qh >>> 2)).2.2.1
  · exact key _ _ (low ql0).2.1 (low (qh >>> 4)).2.2.1
  · exact key _ _ (low ql1).2.1 (low qh).2.2.2

/-- Packing the unpacked numbers gives the same three bytes, for every byte pattern. -/
theorem q6Pack_unpack (ql0 ql1 qh : BitVec 8) :
    q6Pack (q6Unpack ql0 ql1 qh) = (ql0, ql1, qh) := by
  simp only [q6Pack, q6Unpack, q6Lane, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
    BitVec.sub_add_cancel, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;>
  · refine BitVec.eq_of_getLsbD_eq fun i hi => ?_
    interval_cases i <;> simp

/-- And back: four numbers from -32 to 31 survive packing and unpacking, all 64 values in each
    of the four places. -/
theorem q6Unpack_pack (q : Fin 4 → BitVec 8)
    (hq : ∀ i, -32 ≤ (q i).toInt ∧ (q i).toInt ≤ 31) :
    (q6Unpack (q6Pack q).1 (q6Pack q).2.1 (q6Pack q).2.2) = q := by
  have six : ∀ b : BitVec 8, -32 ≤ (b - 32#8).toInt ∧ (b - 32#8).toInt ≤ 31 →
      b[6] = false ∧ b[7] = false := by decide +kernel
  obtain ⟨v, rfl⟩ : ∃ v : Fin 4 → BitVec 8, q = fun i => v i - 32#8 :=
    ⟨fun i => q i + 32#8, funext fun i => (BitVec.add_sub_cancel _ _).symm⟩
  have h := fun i => six _ (hq i)
  funext i
  fin_cases i <;> simp only [q6Unpack, q6Pack, q6Lane, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, BitVec.sub_add_cancel] <;>
  · congr 1
    refine BitVec.eq_of_getLsbD_eq fun j hj => ?_
    interval_cases j <;> simp [h]

/-- Real numbers: the bytes `0x42`, `0x42`, `0xE4` hold -30, -14, 4 and 20, as in the Rust test
    `neon_q6k_literal_oracle_all_16_scales_and_qh_bitpairs`. -/
example : (List.finRange 4).map (fun i => (q6Unpack 0x42#8 0x42#8 0xE4#8 i).toInt) =
    [-30, -14, 4, 20] ∧ q6Pack ![-30#8, -14#8, 4#8, 20#8] = (0x42#8, 0x42#8, 0xE4#8) := by
  decide

end ProvableContracts.Claims
