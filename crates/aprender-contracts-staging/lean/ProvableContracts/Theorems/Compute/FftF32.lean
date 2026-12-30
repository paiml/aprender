import ProvableContracts.Defs.FFT
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-! # f32 Complex FFT Proof Obligations (`fft-f32-v1`) -/
namespace ProvableContracts.Theorems.Compute.FftF32
open Complex Finset Real ProvableContracts.FFT

inductive FftErr | zeroLength | notPowerOfTwo (n : ℕ) | outputLengthMismatch (e g : ℕ)
  | r2cOutputLengthMismatch (e g : ℕ) | dimMismatch2d (l nx ny : ℕ) | dimMismatch3d (l nx ny nz : ℕ)
  deriving DecidableEq

noncomputable def idft {n : ℕ} (X : CVec n) (j : Fin n) : ℂ :=
  (1 / (n : ℂ)) * ∑ k : Fin n, X k * Complex.exp (2 * ↑π * I * ↑(j : ℕ) * ↑(k : ℕ) / ↑n)
noncomputable def impulse8 : CVec 8 := fun j => if j.val = 1 then 1 else 0
noncomputable def dft2d {nx ny : ℕ} (x : Fin ny → Fin nx → ℂ) (ky : Fin ny) (kx : Fin nx) : ℂ := dft (fun r => dft (x r) kx) ky
noncomputable def dft3d {nx ny nz : ℕ} (x : Fin nx → Fin ny → Fin nz → ℂ) (kx : Fin nx) (ky : Fin ny) (kz : Fin nz) : ℂ := dft (fun ix => dft (fun iy => dft (x ix iy) kz) ky) kx
noncomputable def idft3d {nx ny nz : ℕ} (X : Fin nx → Fin ny → Fin nz → ℂ) (ix : Fin nx) (iy : Fin ny) (iz : Fin nz) : ℂ := idft (fun kz => idft (fun ky => idft (fun kx => X kx ky kz) ix) iy) iz
noncomputable def chirp (n k : ℕ) : ℂ := Complex.exp (-↑π * I * (k : ℂ) ^ 2 / (n : ℂ))
noncomputable def bluesteinDft {n : ℕ} (x : CVec n) (k : Fin n) : ℂ :=
  chirp n k.val * ∑ j : Fin n, (x j * chirp n j.val) * Complex.exp (↑π * I * ((k.val : ℂ) - (j.val : ℂ)) ^ 2 / (n : ℂ))

def validatePlan (n : ℕ) : Except FftErr ℕ := if n = 0 then .error .zeroLength else if 2 ^ Nat.log2 n = n then .ok (n / 2) else .error (.notPowerOfTwo n)
def runChecked {α : Type} (n inLen : ℕ) (out : List α) (f : List α → List α) : Except FftErr (List α) × List α :=
  if inLen ≠ n then (.error (.outputLengthMismatch n inLen), out) else if out.length ≠ n then (.error (.outputLengthMismatch n out.length), out) else (.ok (f out), f out)
def validateR2c (n realLen halfLen : ℕ) : Except FftErr Unit :=
  match validatePlan n with
  | .error e => .error e
  | .ok _ => if realLen ≠ n then .error (.outputLengthMismatch n realLen) else if halfLen ≠ n / 2 + 1 then .error (.r2cOutputLengthMismatch (n / 2 + 1) halfLen) else .ok ()
def validateNd (len nx ny nz : ℕ) (is3d : Bool) : Except FftErr Unit :=
  if is3d then if nx = 0 ∨ ny = 0 ∨ nz = 0 then .error .zeroLength else if len ≠ nx * ny * nz then .error (.dimMismatch3d len nx ny nz) else .ok ()
  else if len ≠ nx * ny then .error (.dimMismatch2d len nx ny) else .ok ()
def validateBatched (len n batchCount : ℕ) : Except FftErr Unit :=
  if len ≠ n * batchCount then .error (.outputLengthMismatch (n * batchCount) len) else match validatePlan n with | .error e => .error e | .ok _ => .ok ()
def validateBluestein (n outLen : ℕ) : Except FftErr Unit := if n = 0 then .error .zeroLength else if outLen ≠ n then .error (.outputLengthMismatch n outLen) else .ok ()

-- Status: proved
theorem fft_f32_twiddle_octant_and_impulse8 (p q : ℕ) :
    (p < q → 8 * p / q ≤ 7) ∧ dft impulse8 0 = 1 ∧ dft impulse8 1 = (↑(Real.sqrt 2 / 2) : ℂ) - ↑(Real.sqrt 2 / 2) * I ∧
    dft impulse8 2 = -I ∧ dft impulse8 3 = -(↑(Real.sqrt 2 / 2) : ℂ) - ↑(Real.sqrt 2 / 2) * I ∧
    dft impulse8 4 = -1 ∧ dft impulse8 5 = -(↑(Real.sqrt 2 / 2) : ℂ) + ↑(Real.sqrt 2 / 2) * I ∧
    dft impulse8 6 = I ∧ dft impulse8 7 = (↑(Real.sqrt 2 / 2) : ℂ) + ↑(Real.sqrt 2 / 2) * I := by
  let w := Complex.exp (-(↑π / 4 : ℂ) * I)
  have hw : w = ↑(Real.sqrt 2 / 2) - ↑(Real.sqrt 2 / 2) * I := by
    dsimp [w]; rw [show (-(↑π / 4 : ℂ) * I) = ((-(π / 4 : ℝ) : ℝ) : ℂ) * I by push_cast; ring, Complex.exp_mul_I,
      ← Complex.ofReal_cos, ← Complex.ofReal_sin, Real.cos_neg, Real.sin_neg, Real.cos_pi_div_four, Real.sin_pi_div_four]; push_cast; ring
  have himp : ∀ k : Fin 8, dft impulse8 k = w ^ k.val := fun k => by
    rw [dft, Finset.sum_eq_single (1 : Fin 8)]
    · simp only [impulse8, Fin.val_one, ↓reduceIte, one_mul, twiddle, w, ← Complex.exp_nat_mul]; congr 1; push_cast; ring
    · intro j _ hj; simp [impulse8, Fin.ext_iff] at hj ⊢; intro h; exact absurd h hj
    · intro h; exact absurd (Finset.mem_univ _) h
  have h2 : w ^ 2 = -I := by
    rw [hw]; ring_nf; rw [I_sq, ← Complex.ofReal_pow, show (Real.sqrt 2 * (1 / 2)) ^ 2 = (1 / 2 : ℝ) by rw [mul_pow, Real.sq_sqrt (by norm_num)]; norm_num]; push_cast; ring
  have h4 : w ^ 4 = -1 := by rw [show w ^ 4 = (w ^ 2) ^ 2 by ring, h2]; simp [I_sq]
  have h6 : w ^ 6 = I := by rw [show w ^ 6 = w ^ 4 * w ^ 2 by ring, h4, h2]; ring
  refine ⟨fun hpq => Nat.lt_succ_iff.mp ((Nat.div_lt_iff_lt_mul (by omega)).mpr (by omega)), by simp [himp], by simp [himp, hw], by rw [himp]; exact h2,
    by rw [himp, show (3 : Fin 8).val = 3 from rfl, show w ^ 3 = w ^ 2 * w by ring, h2, hw, Complex.ext_iff]; simp,
    by rw [himp, show (4 : Fin 8).val = 4 from rfl]; exact h4,
    by rw [himp, show (5 : Fin 8).val = 5 from rfl, show w ^ 5 = w ^ 4 * w by ring, h4, hw]; ring,
    by rw [himp, show (6 : Fin 8).val = 6 from rfl]; exact h6,
    by rw [himp, show (7 : Fin 8).val = 7 from rfl, show w ^ 7 = w ^ 6 * w by ring, h6, hw, Complex.ext_iff]; simp⟩

-- Status: proved
theorem fft_f32_size4_and_size1_exact (x : CVec 4) (z : CVec 1) :
    dft x 0 = x 0 + x 1 + x 2 + x 3 ∧ dft x 1 = (x 0 - x 2) + (x 3 - x 1) * I ∧
    dft x 2 = x 0 - x 1 + x 2 - x 3 ∧ dft x 3 = (x 0 - x 2) - (x 3 - x 1) * I ∧
    (∀ j : Fin 4, idft (dft x) j = x j) ∧ dft z 0 = z 0 ∧ idft z 0 = z 0 := by
  have hp : Complex.exp ((↑π / 2 : ℂ) * I) = I := by
    rw [show ((↑π / 2 : ℂ) * I) = (((π / 2 : ℝ) : ℝ) : ℂ) * I by push_cast; ring, Complex.exp_mul_I,
      ← Complex.ofReal_cos, ← Complex.ofReal_sin, Real.cos_pi_div_two, Real.sin_pi_div_two]; push_cast; ring
  have he : Complex.exp (-(↑π / 2 : ℂ) * I) = -I := by rw [neg_mul, Complex.exp_neg, hp]; simp
  have ht : ∀ j k : ℕ, twiddle j k 4 = (-I) ^ (j * k) := fun j k => by rw [← he, twiddle, ← Complex.exp_nat_mul]; congr 1; push_cast; ring
  have hi : ∀ j k : ℕ, Complex.exp (2 * ↑π * I * ↑j * ↑k / ↑(4 : ℕ)) = I ^ (j * k) := fun j k => by
    rw [show 2 * ↑π * I * ↑j * ↑k / ↑(4 : ℕ) = ↑(j * k) * ((↑π / 2 : ℂ) * I) by push_cast; ring, Complex.exp_nat_mul, hp]
  have hI6 : I ^ 6 = -1 := by rw [show I ^ 6 = (I ^ 2) ^ 3 by ring, I_sq]; norm_num
  have hI9 : I ^ 9 = I := by rw [show I ^ 9 = (I ^ 2) ^ 4 * I by ring, I_sq]; ring
  have hI3 : (-I) ^ 3 = I := by rw [show (-I) ^ 3 = -(I ^ 2 * I) by ring, I_sq]; ring
  have h4 : dft x 0 = x 0 + x 1 + x 2 + x 3 ∧ dft x 1 = (x 0 - x 2) + (x 3 - x 1) * I ∧
      dft x 2 = x 0 - x 1 + x 2 - x 3 ∧ dft x 3 = (x 0 - x 2) - (x 3 - x 1) * I :=
    ⟨by simp [dft, Fin.sum_univ_four, ht], by simp only [dft, Fin.sum_univ_four, ht]; norm_num [I_sq, hI3]; ring,
     by simp only [dft, Fin.sum_univ_four, ht]; norm_num [I_sq, hI6]; ring,
     by simp only [dft, Fin.sum_univ_four, ht]; norm_num [I_sq, hI3, hI6, show (-I) ^ 9 = -I by rw [neg_pow, show (-1 : ℂ) ^ 9 = -1 by norm_num, hI9]; ring]; ring⟩
  refine ⟨h4.1, h4.2.1, h4.2.2.1, h4.2.2.2, ?_, by simp [dft, twiddle], by simp [idft]⟩
  intro j; fin_cases j <;> (dsimp; simp only [idft, Fin.sum_univ_four, hi, h4.1, h4.2.1, h4.2.2.1, h4.2.2.2, Complex.ext_iff]; norm_num [hI6, hI9]; try (constructor <;> ring))

-- Status: proved
theorem fft_f32_plan_and_buffer_errors (n inLen : ℕ) (out : List ℂ) (f : List ℂ → List ℂ) :
    validatePlan 0 = .error .zeroLength ∧ (n ≠ 0 → 2 ^ Nat.log2 n ≠ n → validatePlan n = .error (.notPowerOfTwo n)) ∧
    (2 ^ Nat.log2 n = n → validatePlan n = .ok (n / 2)) ∧ (inLen ≠ n → runChecked n inLen out f = (.error (.outputLengthMismatch n inLen), out)) ∧
    (inLen = n → out.length ≠ n → runChecked n inLen out f = (.error (.outputLengthMismatch n out.length), out)) := by
  refine ⟨rfl, fun h0 hp => by simp [validatePlan, h0, hp], fun hp => ?_, fun h => by simp [runChecked, h], fun h1 h2 => by simp [runChecked, h1, h2]⟩
  have h0 : n ≠ 0 := by intro h; rw [h] at hp; norm_num at hp
  simp [validatePlan, h0, hp]

-- Status: proved
theorem fft_f32_r2c_hermitian_and_c2r_real_part {n : ℕ} (x : Fin n → ℝ) (k : Fin n) (a b c d : ℝ) (realLen halfLen : ℕ) :
    (∀ (hk : 0 < k.val), star (dft (fun j => (x j : ℂ)) k) = dft (fun j => (x j : ℂ)) ⟨n - k.val, by omega⟩) ∧
    (idft ![⟨a, b⟩, ⟨c, d⟩] 0).re = (a + c) / 2 ∧ (idft ![⟨a, b⟩, ⟨c, d⟩] 1).re = (a - c) / 2 ∧
    (0 < n → 2 ^ Nat.log2 n = n → realLen ≠ n → validateR2c n realLen halfLen = .error (.outputLengthMismatch n realLen)) ∧
    (0 < n → 2 ^ Nat.log2 n = n → realLen = n → halfLen ≠ n / 2 + 1 → validateR2c n realLen halfLen = .error (.r2cOutputLengthMismatch (n / 2 + 1) halfLen)) := by
  refine ⟨fun hk => ?_, by simp [idft, Fin.sum_univ_two]; ring, ?_, fun hn hp hr => by simp [validateR2c, validatePlan, Nat.ne_of_gt hn, hp, hr],
    fun hn hp hr hh => by simp [validateR2c, validatePlan, Nat.ne_of_gt hn, hp, hr, hh]⟩
  · have hn0 : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    simp only [dft, map_sum, map_mul, Complex.star_def, Complex.conj_ofReal, twiddle]
    refine Finset.sum_congr rfl fun j _ => ?_; congr 1; rw [← Complex.exp_conj]
    have hsub : ((n - k.val : ℕ) : ℂ) = (n : ℂ) - (k.val : ℂ) := Nat.cast_sub (by omega)
    have harg : -2 * ↑π * I * ↑(j : ℕ) * ↑(n - k.val) / ↑n = ((-(j.val : ℤ) : ℤ) : ℂ) * (2 * ↑π * I) + starRingEnd ℂ (-2 * ↑π * I * ↑(j : ℕ) * ↑(k : ℕ) / ↑n) := by
      simp only [hsub, map_div₀, map_mul, map_neg, map_ofNat, Complex.conj_ofReal, Complex.conj_I, map_natCast, Int.cast_neg, Int.cast_natCast]; field_simp [hn0]; ring
    rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I (-(j.val : ℤ)), one_mul]
  · simp only [idft, Fin.sum_univ_two, Fin.val_zero, Fin.val_one, Matrix.cons_val_zero, Matrix.cons_val_one, Nat.cast_zero, Nat.cast_one, mul_zero, mul_one, zero_div, Complex.exp_zero]
    rw [show (Nat.succ 0).succ = 2 from rfl, show 2 * ↑π * I / ↑(2 : ℕ) = ↑π * I by push_cast; ring, Complex.exp_pi_mul_I]; simp [Complex.add_re]; ring

-- Status: proved
theorem fft_f32_nd_separable_and_batched (x2 : Fin 2 → Fin 2 → ℂ) (x3 : Fin 2 → Fin 2 → Fin 2 → ℂ) (len nx ny nz n : ℕ) :
    dft2d x2 0 0 = x2 0 0 + x2 0 1 + x2 1 0 + x2 1 1 ∧ dft2d x2 0 1 = x2 0 0 - x2 0 1 + x2 1 0 - x2 1 1 ∧
    dft2d x2 1 0 = x2 0 0 + x2 0 1 - x2 1 0 - x2 1 1 ∧ dft2d x2 1 1 = x2 0 0 - x2 0 1 - x2 1 0 + x2 1 1 ∧
    (∀ ix iy iz, idft3d (dft3d x3) ix iy iz = x3 ix iy iz) ∧ (len ≠ nx * ny → validateNd len nx ny nz false = .error (.dimMismatch2d len nx ny)) ∧
    (nx = 0 ∨ ny = 0 ∨ nz = 0 → validateNd len nx ny nz true = .error .zeroLength) ∧
    (nx ≠ 0 → ny ≠ 0 → nz ≠ 0 → len ≠ nx * ny * nz → validateNd len nx ny nz true = .error (.dimMismatch3d len nx ny nz)) ∧
    (n ≠ 0 → 2 ^ Nat.log2 n ≠ n → validateBatched 0 n 0 = .error (.notPowerOfTwo n)) := by
  have hd2 : ∀ (v : CVec 2), dft v 0 = v 0 + v 1 ∧ dft v 1 = v 0 - v 1 := fun v =>
    ⟨by simp [dft, Fin.sum_univ_two, twiddle], by
      simp only [dft, Fin.sum_univ_two, twiddle, Fin.val_zero, Fin.val_one, Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat, mul_zero, mul_one, zero_div, Complex.exp_zero]
      rw [show -2 * ↑π * I / (2 : ℂ) = -(↑π * I) by ring, Complex.exp_neg, Complex.exp_pi_mul_I]; ring⟩
  have hi2 : ∀ (v : CVec 2) (j : Fin 2), idft (dft v) j = v j := fun v j => by
    fin_cases j
    · dsimp; simp [idft, Fin.sum_univ_two, (hd2 v).1, (hd2 v).2]; ring
    · dsimp; simp only [idft, Fin.sum_univ_two, (hd2 v).1, (hd2 v).2, Fin.val_zero, Fin.val_one, Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat, mul_zero, mul_one, zero_div, Complex.exp_zero]
      rw [show 2 * ↑π * I / (2 : ℂ) = ↑π * I by ring, Complex.exp_pi_mul_I]; ring
  refine ⟨by simp [dft2d, (hd2 _).1]; ring, by simp [dft2d, (hd2 _).1, (hd2 _).2]; ring, by simp [dft2d, (hd2 _).1, (hd2 _).2]; ring,
    by simp [dft2d, (hd2 _).2]; ring, fun ix iy iz => by simp only [idft3d, dft3d, hi2], fun h => by simp [validateNd, h],
    fun h => by simp [validateNd, h], fun hx hy hz hl => by simp [validateNd, hx, hy, hz, hl], fun h0 hp => by simp [validateBatched, validatePlan, h0, hp]⟩

-- Status: proved
theorem fft_f32_bluestein_eq_dft {n : ℕ} (x : CVec n) (k : Fin n) (outLen : ℕ) :
    bluesteinDft x k = dft x k ∧ validateBluestein 0 outLen = .error .zeroLength ∧
    (outLen ≠ n → validateBluestein n outLen = .error (.outputLengthMismatch n outLen)) := by
  have hn : 0 < n := Nat.pos_of_ne_zero (by intro h; subst h; exact Fin.elim0 k)
  have hn0 : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  refine ⟨?_, rfl, fun h => by simp [validateBluestein, Nat.ne_of_gt hn, h]⟩
  simp only [bluesteinDft, dft, chirp, twiddle, Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_
  rw [show Complex.exp (-↑π * I * ↑k.val ^ 2 / ↑n) * (x j * Complex.exp (-↑π * I * ↑j.val ^ 2 / ↑n) * Complex.exp (↑π * I * (↑k.val - ↑j.val) ^ 2 / ↑n)) =
      x j * (Complex.exp (-↑π * I * ↑k.val ^ 2 / ↑n) * Complex.exp (-↑π * I * ↑j.val ^ 2 / ↑n) * Complex.exp (↑π * I * (↑k.val - ↑j.val) ^ 2 / ↑n)) by ring,
    ← Complex.exp_add, ← Complex.exp_add]; congr 2; field_simp [hn0]; ring

end ProvableContracts.Theorems.Compute.FftF32
