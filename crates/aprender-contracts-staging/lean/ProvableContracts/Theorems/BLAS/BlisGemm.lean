import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Data.Matrix.Basic
/-!
# BLIS GEMM Numerical Correctness & Elementwise SiLU Parity
Formalizes `contracts/trueno/blis-gemm-v1.yaml`:
- `BG-INV-001`: BLIS `kc`-blocked, zero-padded `mr × nr` packed GEMM equals scalar reference over `ℝ`.
- `BG-INV-002`: AVX2 SiLU (`|x| ≤ 50` Cody-Waite `2^k * P_6(r)` degree-6 Taylor `exp`, scalar fallback
  outside `|x| ≤ 50`, matching `Avx2Backend::swish`) stays within `1e-5` of scalar SiLU.
-/
namespace ProvableContracts.BLAS.BlisGemm
open Matrix
def gemm_ref {m n k : ℕ} (A : Matrix (Fin m) (Fin k) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) (C : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j : Fin n) : ℝ :=
  C i j + ∑ p : Fin k, A i p * B p j
def pack_a {m k : ℕ} (A : Matrix (Fin m) (Fin k) ℝ) (ic ir p : ℕ) : ℝ :=
  if h : ic + ir < m ∧ p < k then A ⟨ic + ir, h.1⟩ ⟨p, h.2⟩ else 0
def pack_b {k n : ℕ} (B : Matrix (Fin k) (Fin n) ℝ) (p jc jr : ℕ) : ℝ :=
  if h : p < k ∧ jc + jr < n then B ⟨p, h.1⟩ ⟨jc + jr, h.2⟩ else 0
def gemm_blis {m n k : ℕ} (kc mr nr : ℕ) (A : Matrix (Fin m) (Fin k) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) (C : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j : Fin n) : ℝ :=
  C i j + ∑ b ∈ Finset.range ((k + kc - 1) / kc), ∑ p ∈ Finset.range kc,
    pack_a A ((i.1 / mr) * mr) (i.1 % mr) (b * kc + p) *
    pack_b B (b * kc + p) ((j.1 / nr) * nr) (j.1 % nr)
/-- Exact algebraic equivalence: BLIS `kc`-blocked, zero-padded GEMM equals scalar reference. -/
theorem gemm_blis_eq_ref {m n k : ℕ} (kc mr nr : ℕ) (hkc : 0 < kc)
    (A : Matrix (Fin m) (Fin k) ℝ) (B : Matrix (Fin k) (Fin n) ℝ)
    (C : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) (j : Fin n) :
    gemm_blis kc mr nr A B C i j = gemm_ref A B C i j := by
  have hblocks : ∀ (f : ℕ → ℝ) (nb : ℕ),
      (∑ b ∈ Finset.range nb, ∑ p ∈ Finset.range kc, f (b * kc + p)) =
        ∑ t ∈ Finset.range (nb * kc), f t := by
    intro f nb; induction nb with
    | zero => simp
    | succ nb ih =>
      rw [Finset.sum_range_succ, ih, Nat.add_mul, Nat.one_mul, Finset.sum_range_add]
  unfold gemm_blis gemm_ref; congr 1
  have hi : i.1 / mr * mr + i.1 % mr = i.1 := by rw [mul_comm]; exact Nat.div_add_mod i.1 mr
  have hj : j.1 / nr * nr + j.1 % nr = j.1 := by rw [mul_comm]; exact Nat.div_add_mod j.1 nr
  let f : ℕ → ℝ := fun t => if h : t < k then A i ⟨t, h⟩ * B ⟨t, h⟩ j else 0
  have hterm : ∀ t : ℕ,
      pack_a A (i.1 / mr * mr) (i.1 % mr) t * pack_b B t (j.1 / nr * nr) (j.1 % nr) = f t := by
    intro t; unfold pack_a pack_b f
    simp only [hi, hj, i.isLt, j.isLt, true_and, and_true]; split_ifs with h <;> simp
  simp_rw [hterm]; rw [hblocks f]
  have hle : k ≤ (k + kc - 1) / kc * kc := by
    have h1 := Nat.div_add_mod (k + kc - 1) kc
    have h2 : (k + kc - 1) % kc < kc := Nat.mod_lt _ hkc
    rw [mul_comm] at h1; omega
  rw [← Nat.add_sub_of_le hle, Finset.sum_range_add]
  have hzero : ∑ x ∈ Finset.range ((k + kc - 1) / kc * kc - k), f (k + x) = 0 :=
    Finset.sum_eq_zero fun x _ => dif_neg (by omega)
  rw [hzero, add_zero, ← Fin.sum_univ_eq_sum_range f]
  exact Finset.sum_congr rfl fun p _ => by simp [f, p.isLt]
/-- `BG-INV-001`: BLIS GEMM matches scalar reference within `1e-4` over `ℝ`. -/
theorem gemm_correctness {m n k : ℕ} (kc mr nr : ℕ) (hkc : 0 < kc)
    (A : Matrix (Fin m) (Fin k) ℝ) (B : Matrix (Fin k) (Fin n) ℝ)
    (C : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) (j : Fin n) :
    |gemm_blis kc mr nr A B C i j - gemm_ref A B C i j| < (1e-4 : ℝ) := by
  rw [gemm_blis_eq_ref kc mr nr hkc, sub_self, abs_zero]; norm_num
noncomputable def silu_scalar (x : ℝ) : ℝ := x / (1 + Real.exp (-x))
noncomputable def exp_poly6 (r : ℝ) : ℝ := ∑ j ∈ Finset.range 7, r ^ j / (Nat.factorial j : ℝ)
noncomputable def exp_avx2 (u : ℝ) : ℝ :=
  let k : ℤ := round (u / Real.log 2)
  exp_poly6 (u - k * Real.log 2) * (2 : ℝ) ^ k
noncomputable def silu_avx2 (x : ℝ) : ℝ :=
  if |x| ≤ 50 then x / (1 + exp_avx2 (-x)) else silu_scalar x
/-- `BG-INV-002`: AVX2 SiLU (`|x| ≤ 50` Cody-Waite degree-6 Taylor, scalar fallback outside) matches scalar within `1e-5`. -/
theorem silu_avx2_parity (x : ℝ) : |silu_avx2 x - silu_scalar x| < (1e-5 : ℝ) := by
  have hexp_zpow : ∀ k : ℤ, Real.exp ((k : ℝ) * Real.log 2) = (2 : ℝ) ^ k := by
    intro k; cases k with
    | ofNat n =>
      rw [Int.ofNat_eq_natCast, Int.cast_natCast, Real.exp_nat_mul,
        Real.exp_log (by norm_num : (0 : ℝ) < 2), zpow_natCast]
    | negSucc n =>
      rw [Int.cast_negSucc, neg_mul, Real.exp_neg, Real.exp_nat_mul,
        Real.exp_log (by norm_num : (0 : ℝ) < 2), zpow_negSucc]
  unfold silu_avx2; split_ifs with hx
  · unfold silu_scalar exp_avx2
    set u : ℝ := -x; set k : ℤ := round (u / Real.log 2); set r : ℝ := u - k * Real.log 2
    have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
    have hlog2_lt : Real.log 2 < 0.7 := lt_trans Real.log_two_lt_d9 (by norm_num)
    have hr_abs : |r| ≤ 0.35 := by
      have h1 := abs_sub_round (u / Real.log 2)
      have h2 : r = (u / Real.log 2 - k) * Real.log 2 := by
        have := ne_of_gt hlog2_pos; dsimp only [r]; field_simp
      rw [h2, abs_mul, abs_of_pos hlog2_pos]; nlinarith
    have hpoly_err : |exp_poly6 r - Real.exp r| ≤ (1.5e-7 : ℝ) := by
      rw [abs_sub_comm]
      have hbound := Real.exp_bound (show |r| ≤ 1 by linarith) (show 0 < 7 by omega)
      have hr7 : |r| ^ 7 ≤ (0.35 : ℝ) ^ 7 := pow_le_pow_left₀ (abs_nonneg r) hr_abs 7
      have hnum : (0.35 : ℝ) ^ 7 * (((7 : ℕ) + 1 : ℕ) / ((Nat.factorial 7 : ℝ) * 7)) ≤ 1.5e-7 := by
        norm_num [Nat.factorial]
      exact le_trans hbound (le_trans (mul_le_mul_of_nonneg_right hr7 (by positivity)) hnum)
    have hexp_r_ge : (0.65 : ℝ) ≤ Real.exp r := by
      have := Real.add_one_le_exp r; have := (abs_le.mp hr_abs).1; linarith
    have h2k_pos : (0 : ℝ) < (2 : ℝ) ^ k := zpow_pos (by norm_num) k
    set e : ℝ := Real.exp u; set e' : ℝ := exp_poly6 r * (2 : ℝ) ^ k
    have hexp_split : e = Real.exp r * (2 : ℝ) ^ k := by
      have hru : u = r + (k : ℝ) * Real.log 2 := by dsimp only [r]; ring
      dsimp only [e]; rw [hru, Real.exp_add, hexp_zpow]
    have he_pos : 0 < e := Real.exp_pos u
    have hrel : |e' - e| ≤ (2.5e-7 : ℝ) * e := by
      have hsub : e' - e = (exp_poly6 r - Real.exp r) * (2 : ℝ) ^ k := by
        dsimp only [e']; rw [hexp_split]; ring
      rw [hsub, abs_mul, abs_of_pos h2k_pos, hexp_split]; nlinarith
    have he'_ge : 0.99 * e ≤ e' := by have := (abs_le.mp hrel).1; nlinarith
    have hden1 : 0 < 1 + e' := by linarith
    have hden2 : 0 < 1 + e := by linarith
    have hdiff : x / (1 + e') - x / (1 + e) = x * (e - e') / ((1 + e') * (1 + e)) := by
      field_simp; ring
    rw [hdiff, abs_div, abs_mul, abs_of_pos (mul_pos hden1 hden2), abs_sub_comm,
      div_lt_iff₀ (mul_pos hden1 hden2)]
    have hprod : 3.9 * e ≤ (1 + e') * (1 + e) := by have := sq_nonneg (1 - e); nlinarith
    have hnum : |x| * |e' - e| ≤ 50 * (2.5e-7 * e) :=
      mul_le_mul hx hrel (abs_nonneg _) (by norm_num)
    nlinarith
  · rw [sub_self, abs_zero]; norm_num
end ProvableContracts.BLAS.BlisGemm
