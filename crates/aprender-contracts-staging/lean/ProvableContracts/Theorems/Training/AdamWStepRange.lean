import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# One AdamW step stays inside the range of f32

Contract: `adamw-kernel-v1`. Code: `StepCoeffs::checked`, `StepCoeffs::step` and
`StepCoeffs::step_wide` in `crates/aprender-contracts/src/kernels/adamw.rs`.

The code computes the step in f32. If one of `m̂`, `v̂`, `θ'` is not finite, it computes the same
expressions in f64 and stores the nearest finite f32. The model keeps every rounding: `trace fl`
is the list of all intermediate results for a rounding function `fl`, and `step` runs it with the
f32 rounding, then with the f64 rounding if a value left the range of f32.

About a rounding function the proofs use three facts only (`Rounds`), true of the IEEE rounding to
nearest: it is monotone, odd, and leaves the numbers of the format where they are. Overflow is a
result above the largest number of the format. In the code an overflow travels: an infinite value
makes one of `m̂`, `v̂`, `θ'` infinite or NaN. So looking at these three finds an overflow anywhere
in the trace, which is what the model asks. The one place where it could stop is a division by an
infinite `√v̂ + ε`, and that sum stays finite: `√v̂ < 2^64` is lost beside an `ε` near `f32::MAX`.

The AVX2 version multiplies `(1 - β₂) * (g * g)` instead of `((1 - β₂) * g) * g` and takes a lane
that overflows through the code modelled here.

Not modelled: the Adam and AdamW optimizers of `aprender-train` and `aprender-core`. They use other
expressions (a bias-corrected learning rate, or a division by `1 - β^t`) and redo an overflowing
element in f64 the same way; the Rust tests FALSIFY-AW-014 to 022 check them.
-/

namespace ProvableContracts.Training.AdamWStepRange

/-! ## Floats -/

/-- The finite numbers of a binary format with `p` digits and exponents from `lo` to `hi`. -/
def IsFloat (p : ℕ) (lo hi : ℤ) (x : ℝ) : Prop :=
  ∃ n e : ℤ, |n| < 2 ^ p ∧ lo ≤ e ∧ e ≤ hi ∧ x = n * (2 : ℝ) ^ e

/-- What the proofs use of a rounding function. -/
structure Rounds (p : ℕ) (lo hi : ℤ) (fl : ℝ → ℝ) : Prop where
  mono : Monotone fl
  odd : ∀ x, fl (-x) = -fl x
  fix : ∀ x, IsFloat p lo hi x → fl x = x

/-- A finite f32. -/
abbrev IsF32 : ℝ → Prop := IsFloat 24 (-149) 104

/-- `f32::MAX` -/
noncomputable def f32Max : ℝ := (2 ^ 24 - 1) * (2 : ℝ) ^ (104 : ℤ)

theorem f32Max_pos : 0 < f32Max := by unfold f32Max; positivity

theorem f32Max_le : f32Max ≤ (2 : ℝ) ^ (128 : ℤ) := by
  have h : (2 : ℝ) ^ (128 : ℤ) = 2 ^ 24 * (2 : ℝ) ^ (104 : ℤ) := by
    rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]; norm_num
  rw [h, f32Max]
  exact mul_le_mul_of_nonneg_right (by linarith) (by positivity)

theorem IsF32.abs_le {x : ℝ} (h : IsF32 x) : |x| ≤ f32Max := by
  obtain ⟨n, e, hn, -, he, rfl⟩ := h
  have hn' : (|n| : ℝ) ≤ 2 ^ 24 - 1 := by
    have : |n| ≤ 2 ^ 24 - 1 := by omega
    exact_mod_cast this
  rw [abs_mul, abs_of_pos (show (0 : ℝ) < 2 ^ e from zpow_pos two_pos e), f32Max]
  have hp : (2 : ℝ) ^ e ≤ 2 ^ (104 : ℤ) := zpow_le_zpow_right₀ one_le_two he
  exact mul_le_mul hn' hp (by positivity) (by norm_num)

/-- The largest f32 below 1. -/
theorem IsF32.le_of_lt_one {x : ℝ} (h : IsF32 x) (h1 : x < 1) : x ≤ 1 - (2 : ℝ) ^ (-24 : ℤ) := by
  obtain ⟨n, e, hn, -, -, rfl⟩ := h
  have hpos : (0 : ℝ) < 2 ^ e := zpow_pos two_pos e
  have hsmall : (2 : ℝ) ^ (-24 : ℤ) ≤ 1 / 2 := by norm_num
  rcases le_or_gt n 0 with h0 | h0
  · have : (n : ℝ) * 2 ^ e ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (by exact_mod_cast h0) hpos.le
    exact this.trans (sub_nonneg.mpr (hsmall.trans (by norm_num)))
  have hn1 : (n : ℝ) ≤ 2 ^ 24 - 1 := by
    have : n ≤ 2 ^ 24 - 1 := by have := le_abs_self n; omega
    exact_mod_cast this
  rcases le_or_gt (-24) e with he | he
  · -- `n * 2^e < 1` with `e = -k`, so `n ≤ 2^k - 1`
    have hneg : e < 0 := by
      by_contra hc
      have : (1 : ℝ) ≤ 2 ^ e := one_le_zpow₀ one_le_two (by omega)
      have hn1' : (1 : ℝ) ≤ n := by exact_mod_cast h0
      nlinarith
    obtain ⟨k, rfl⟩ : ∃ k : ℕ, e = -(k : ℤ) := ⟨e.natAbs, by omega⟩
    have hk : (2 : ℝ) ^ (-(k : ℤ)) * 2 ^ k = 1 := by
      rw [zpow_neg, zpow_natCast]; exact inv_mul_cancel₀ (by positivity)
    have hlt : (n : ℝ) < 2 ^ k := by
      have := mul_lt_mul_of_pos_right h1 (show (0 : ℝ) < 2 ^ k by positivity)
      rwa [mul_assoc, hk, mul_one, one_mul] at this
    have hle : (n : ℝ) ≤ 2 ^ k - 1 := by
      have : n < 2 ^ k := by exact_mod_cast hlt
      have : n ≤ 2 ^ k - 1 := by omega
      exact_mod_cast this
    have h2 : (2 : ℝ) ^ (-24 : ℤ) ≤ 2 ^ (-(k : ℤ)) := zpow_le_zpow_right₀ one_le_two he
    nlinarith
  · have h2 : (2 : ℝ) ^ e ≤ 2 ^ (-25 : ℤ) := zpow_le_zpow_right₀ one_le_two (by omega)
    have h3 : (n : ℝ) * 2 ^ e ≤ (2 ^ 24 - 1) * 2 ^ (-25 : ℤ) :=
      mul_le_mul hn1 h2 hpos.le (by norm_num)
    have h4 : ((2 : ℝ) ^ 24 - 1) * 2 ^ (-25 : ℤ) ≤ 1 - 2 ^ (-24 : ℤ) := by norm_num
    exact h3.trans h4

/-- The smallest positive f32. -/
theorem IsF32.ge_of_pos {x : ℝ} (h : IsF32 x) (h0 : 0 < x) : (2 : ℝ) ^ (-149 : ℤ) ≤ x := by
  obtain ⟨n, e, -, he, -, rfl⟩ := h
  have hpos : (0 : ℝ) < 2 ^ e := zpow_pos two_pos e
  have hn : (1 : ℝ) ≤ n := by
    have : (0 : ℝ) < n := (pos_iff_pos_of_mul_pos h0).mpr hpos
    have : 0 < n := by exact_mod_cast this
    exact_mod_cast this
  have h2 : (2 : ℝ) ^ (-149 : ℤ) ≤ 2 ^ e := zpow_le_zpow_right₀ one_le_two he
  nlinarith

namespace Rounds

variable {p : ℕ} {lo hi : ℤ} {fl : ℝ → ℝ}

theorem pow2 (h : Rounds p lo hi fl) (hp : 0 < p) {k : ℤ} (h1 : lo ≤ k) (h2 : k ≤ hi) :
    fl (2 ^ k) = 2 ^ k :=
  h.fix _ ⟨1, k, by rw [abs_one]; exact_mod_cast Nat.one_lt_two_pow hp.ne', h1, h2, by simp⟩

theorem zero (h : Rounds p lo hi fl) : fl 0 = 0 := by
  have := h.odd 0
  rw [neg_zero] at this
  linarith

theorem nonneg (h : Rounds p lo hi fl) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ fl x := by
  simpa [h.zero] using h.mono hx

/-- A result bounded by a power of two is still bounded by it after rounding. -/
theorem abs_le (h : Rounds p lo hi fl) (hp : 0 < p) {k : ℤ} (h1 : lo ≤ k) (h2 : k ≤ hi) {x : ℝ}
    (hx : |x| ≤ 2 ^ k) : |fl x| ≤ 2 ^ k := by
  rw [_root_.abs_le] at hx ⊢
  constructor
  · have := h.mono hx.1
    rwa [h.odd, h.pow2 hp h1 h2] at this
  · have := h.mono hx.2
    rwa [h.pow2 hp h1 h2] at this

end Rounds

/-- f32 rounding, with no upper end: a result above `f32Max` is an overflow, see `Trace.Within`. -/
abbrev Rounds32 : (ℝ → ℝ) → Prop := Rounds 24 (-149) 104

/-- f64 rounding. -/
abbrev Rounds64 : (ℝ → ℝ) → Prop := Rounds 53 (-1074) 971

/-! ## Hyperparameters and bias factors -/

/-- A power computed by any order of rounded products, as `f32::powi` does. -/
inductive Power (fl : ℝ → ℝ) (b : ℝ) : ℕ → ℝ → Prop
  | base : Power fl b 1 b
  | mul {i j : ℕ} {x y : ℝ} : Power fl b i x → Power fl b j y → Power fl b (i + j) (fl (x * y))

theorem Power.range {fl : ℝ → ℝ} (hfl : Rounds32 fl) {b : ℝ} (hb : IsF32 b) (h0 : 0 < b)
    (h1 : b < 1) {n : ℕ} {x : ℝ} (h : Power fl b n x) : 0 ≤ x ∧ x ≤ b := by
  induction h with
  | base => exact ⟨h0.le, le_rfl⟩
  | mul _ _ hx hy =>
    refine ⟨hfl.nonneg (mul_nonneg hx.1 hy.1), ?_⟩
    rw [← hfl.fix b hb]
    exact hfl.mono (by nlinarith [hx.1, hx.2, hy.1, hy.2])

/-- `1.0 / (1.0 - beta.powi(t))` in f32, `x` being the computed power. -/
noncomputable def biasFactor (fl : ℝ → ℝ) (x : ℝ) : ℝ := fl (1 / fl (1 - x))

theorem biasFactor_range {fl : ℝ → ℝ} (hfl : Rounds32 fl) {b : ℝ} (hb : IsF32 b) (h0 : 0 < b)
    (h1 : b < 1) {n : ℕ} {x : ℝ} (h : Power fl b n x) :
    1 ≤ biasFactor fl x ∧ biasFactor fl x ≤ 2 ^ (24 : ℤ) := by
  obtain ⟨hx0, hxb⟩ := h.range hfl hb h0 h1
  have hgap := hb.le_of_lt_one h1
  have one : fl 1 = 1 := by simpa using hfl.pow2 (by norm_num) (k := 0) (by norm_num) (by norm_num)
  have d1 : fl (1 - x) ≤ 1 := by simpa [one] using hfl.mono (show 1 - x ≤ 1 by linarith)
  have d2 : (2 : ℝ) ^ (-24 : ℤ) ≤ fl (1 - x) := by
    have := hfl.mono (show (2 : ℝ) ^ (-24 : ℤ) ≤ 1 - x by linarith)
    rwa [hfl.pow2 (by norm_num) (by norm_num) (by norm_num)] at this
  have hd : 0 < fl (1 - x) := lt_of_lt_of_le (by positivity) d2
  have q1 : 1 ≤ 1 / fl (1 - x) := by rw [le_div_iff₀ hd]; linarith
  have q2 : 1 / fl (1 - x) ≤ 2 ^ (24 : ℤ) := by
    rw [div_le_iff₀ hd]
    calc (1 : ℝ) = 2 ^ (24 : ℤ) * 2 ^ (-24 : ℤ) := by norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_left d2 (by positivity)
  constructor
  · simpa [biasFactor, one] using hfl.mono q1
  · have := hfl.mono q2
    rwa [hfl.pow2 (by norm_num) (by norm_num) (by norm_num)] at this

-- Status: proved
/-- **Bias correction.** The exact factor `1 / (1 - β^t)` is above 1 for every `t ≥ 1`. The factor
the code computes in f32, whatever the order of the products in the power, lies between 1 and
`2^24`: 1 is reached once `β^t` is lost beside 1. -/
theorem bias_factor_exact_and_computed {fl : ℝ → ℝ} (hfl : Rounds32 fl) {b : ℝ} (hb : IsF32 b)
    (h0 : 0 < b) (h1 : b < 1) {t : ℕ} (ht : 1 ≤ t) {x : ℝ} (h : Power fl b t x) :
    1 < 1 / (1 - b ^ t) ∧ 1 ≤ biasFactor fl x ∧ biasFactor fl x ≤ 2 ^ (24 : ℤ) := by
  refine ⟨?_, biasFactor_range hfl hb h0 h1 h⟩
  have h2 : 0 < b ^ t := pow_pos h0 t
  have h3 : b ^ t < 1 := pow_lt_one₀ h0.le h1 (by omega)
  rw [one_lt_div (by linarith)]
  linarith

/-- `StepCoeffs` -/
structure Coeffs where
  lr : ℝ
  beta1 : ℝ
  beta2 : ℝ
  eps : ℝ
  wd : ℝ
  bc1 : ℝ
  bc2 : ℝ

/-- What a step may rely on. `accepted_iff_precondition` shows that `checked` gives it. -/
structure Coeffs.Valid (c : Coeffs) : Prop where
  lr : 0 < c.lr ∧ c.lr ≤ f32Max
  beta1 : 0 < c.beta1 ∧ c.beta1 < 1
  beta2 : 0 < c.beta2 ∧ c.beta2 < 1
  eps : (2 : ℝ) ^ (-149 : ℤ) ≤ c.eps ∧ c.eps ≤ f32Max
  wd : 0 ≤ c.wd ∧ c.wd ≤ f32Max
  bc1 : 1 ≤ c.bc1 ∧ c.bc1 ≤ 2 ^ (24 : ℤ)
  bc2 : 1 ≤ c.bc2 ∧ c.bc2 ≤ 2 ^ (24 : ℤ)

/-- An f32 as the checks see it: `none` is NaN or an infinity. Every check of the code fails on
those: a comparison with NaN is false, and `is_finite` or the other bound refuses an infinity. -/
abbrev Input := Option {x : ℝ // IsF32 x}

/-- A check of one number. -/
def Input.ok (P : ℝ → Prop) : Input → Prop
  | none => False
  | some x => P x

/-- The checks of the step counter and the four buffers. -/
def BuffersOk (t : ℕ) (params grads m v : List Input) : Prop :=
  (params.length = grads.length ∧ params.length = m.length ∧ params.length = v.length) ∧
  1 ≤ t ∧ (∀ x ∈ grads, x.ok fun _ => True) ∧ (∀ x ∈ params, x.ok fun _ => True) ∧
  (∀ x ∈ m, x.ok fun _ => True) ∧ (∀ x ∈ v, x.ok fun r => 0 ≤ r)

open Classical in
/-- `StepCoeffs::checked`: `none` is the panic. `x1`, `x2` are the two computed powers. The checks
run before anything is written. -/
noncomputable def checked (fl : ℝ → ℝ) (x1 x2 : ℝ) (lr beta1 beta2 eps wd : Input) (t : ℕ)
    (params grads m v : List Input) : Option Coeffs :=
  if BuffersOk t params grads m v then
    match lr, beta1, beta2, eps, wd with
    | some lr, some b1, some b2, some eps, some wd =>
      if (0 : ℝ) < lr ∧ (0 : ℝ) < b1 ∧ (b1 : ℝ) < 1 ∧ (0 : ℝ) < b2 ∧ (b2 : ℝ) < 1 ∧ (0 : ℝ) < eps
          ∧ (0 : ℝ) ≤ wd then
        some ⟨lr, b1, b2, eps, wd, biasFactor fl x1, biasFactor fl x2⟩
      else none
    | _, _, _, _, _ => none
  else none

-- Status: proved
/-- **What is accepted.** A step runs exactly if the lengths agree, `t ≥ 1`, all inputs are
finite, `v ≥ 0`, `lr, ε > 0`, `λ ≥ 0` and both `β` lie in `(0, 1)`. An accepted call has
coefficients within the bounds that the other theorems need, the bias factors included. -/
theorem accepted_iff_precondition {fl : ℝ → ℝ} (hfl : Rounds32 fl) (x1 x2 : ℝ)
    (lr beta1 beta2 eps wd : Input) (t : ℕ) (params grads m v : List Input)
    (h1 : ∀ b, beta1 = some b → Power fl b t x1) (h2 : ∀ b, beta2 = some b → Power fl b t x2) :
    ((checked fl x1 x2 lr beta1 beta2 eps wd t params grads m v).isSome ↔
      BuffersOk t params grads m v ∧ lr.ok (0 < ·) ∧ beta1.ok (fun b => 0 < b ∧ b < 1) ∧ beta2.ok (fun b => 0 < b ∧ b < 1) ∧
      eps.ok (0 < ·) ∧ wd.ok (0 ≤ ·)) ∧
    ∀ c, checked fl x1 x2 lr beta1 beta2 eps wd t params grads m v = some c → c.Valid := by
  by_cases hb : BuffersOk t params grads m v
  swap
  · simp [checked, hb]
  rcases lr with _ | lr
  · simp [checked, Input.ok]
  rcases beta1 with _ | b1
  · simp [checked, Input.ok]
  rcases beta2 with _ | b2
  · simp [checked, Input.ok]
  rcases eps with _ | eps
  · simp [checked, Input.ok]
  rcases wd with _ | wd
  · simp [checked, Input.ok]
  simp only [checked, hb, if_true, Input.ok, true_and]
  split_ifs with h
  · obtain ⟨a, b, b', d, d', e, f⟩ := h
    refine ⟨by simp [a, b, b', d, d', e, f], fun c hc => ?_⟩
    obtain rfl := Option.some.inj hc
    exact ⟨⟨a, (le_abs_self _).trans lr.2.abs_le⟩, ⟨b, b'⟩, ⟨d, d'⟩,
      ⟨eps.2.ge_of_pos e, (le_abs_self _).trans eps.2.abs_le⟩,
      ⟨f, (le_abs_self _).trans wd.2.abs_le⟩,
      biasFactor_range hfl b1.2 b b' (h1 _ rfl), biasFactor_range hfl b2.2 d d' (h2 _ rfl)⟩
  · refine ⟨?_, fun c hc => absurd hc (by simp)⟩
    simp only [Option.isSome_none, Bool.false_eq_true, false_iff]
    tauto

/-! ## The step -/

/-- One parameter with its two moments. -/
structure State where
  p : ℝ
  m : ℝ
  v : ℝ

/-- All values are finite f32 and `v` is not negative. -/
def State.InRange (s : State) : Prop :=
  |s.p| ≤ f32Max ∧ |s.m| ≤ f32Max ∧ 0 ≤ s.v ∧ s.v ≤ f32Max

/-- Every result of the step in the order of the code. -/
structure Trace where
  c1 : ℝ
  bm : ℝ
  cg : ℝ
  m : ℝ
  c2 : ℝ
  bv : ℝ
  cg2 : ℝ
  cgg : ℝ
  v : ℝ
  mHat : ℝ
  vHat : ℝ
  root : ℝ
  denom : ℝ
  adam : ℝ
  decay : ℝ
  update : ℝ
  delta : ℝ
  p : ℝ

/-- The body of `step` and of `step_wide`, each operation rounded by `fl`. -/
noncomputable def trace (fl : ℝ → ℝ) (c : Coeffs) (g : ℝ) (s : State) : Trace :=
  let c1 := fl (1 - c.beta1)
  let bm := fl (c.beta1 * s.m)
  let cg := fl (c1 * g)
  let m := fl (bm + cg)
  let c2 := fl (1 - c.beta2)
  let bv := fl (c.beta2 * s.v)
  let cg2 := fl (c2 * g)
  let cgg := fl (cg2 * g)
  let v := fl (bv + cgg)
  let mHat := fl (m * c.bc1)
  let vHat := fl (v * c.bc2)
  let root := fl (Real.sqrt vHat)
  let denom := fl (root + c.eps)
  let adam := fl (mHat / denom)
  let decay := fl (c.wd * s.p)
  let update := fl (adam + decay)
  let delta := fl (c.lr * update)
  ⟨c1, bm, cg, m, c2, bv, cg2, cgg, v, mHat, vHat, root, denom, adam, decay, update, delta,
    fl (s.p - delta)⟩

/-- No result is above `B` in magnitude. -/
def Trace.Within (B : ℝ) (r : Trace) : Prop :=
  |r.c1| ≤ B ∧ |r.bm| ≤ B ∧ |r.cg| ≤ B ∧ |r.m| ≤ B ∧ |r.c2| ≤ B ∧ |r.bv| ≤ B ∧ |r.cg2| ≤ B ∧
  |r.cgg| ≤ B ∧ |r.v| ≤ B ∧ |r.mHat| ≤ B ∧ |r.vHat| ≤ B ∧ |r.root| ≤ B ∧ |r.denom| ≤ B ∧
  |r.adam| ≤ B ∧ |r.decay| ≤ B ∧ |r.update| ≤ B ∧ |r.delta| ≤ B ∧ |r.p| ≤ B

/-- `clamp(f32::MIN, f32::MAX)` -/
noncomputable def clamp (x : ℝ) : ℝ := max (-f32Max) (min x f32Max)

theorem abs_clamp_le (x : ℝ) : |clamp x| ≤ f32Max := by
  have := f32Max_pos
  rw [abs_le]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_right _ _)⟩

theorem clamp_nonneg {x : ℝ} (h : 0 ≤ x) : 0 ≤ clamp x :=
  le_max_of_le_right (le_min h f32Max_pos.le)

theorem clamp_of_abs_le {x : ℝ} (h : |x| ≤ f32Max) : clamp x = x := by
  rw [abs_le] at h
  rw [clamp, min_eq_left h.2, max_eq_right h.1]

open Classical in
/-- The trace whose values are stored: the f32 one unless it overflows, else the f64 one. -/
noncomputable def usedTrace (fl32 fl64 : ℝ → ℝ) (c : Coeffs) (g : ℝ) (s : State) : Trace :=
  if (trace fl32 c g s).Within f32Max then trace fl32 c g s else trace fl64 c g s

open Classical in
/-- `StepCoeffs::step`, with `step_wide` as its second branch. -/
noncomputable def step (fl32 fl64 : ℝ → ℝ) (c : Coeffs) (g : ℝ) (s : State) : State :=
  let r := usedTrace fl32 fl64 c g s
  if (trace fl32 c g s).Within f32Max then ⟨r.p, r.m, r.v⟩
  else ⟨clamp (fl32 r.p), clamp (fl32 r.m), clamp (fl32 r.v)⟩

theorem trace_v_nonneg {p : ℕ} {lo hi : ℤ} {fl : ℝ → ℝ} (hfl : Rounds p lo hi fl) {c : Coeffs}
    (hc : c.Valid) (g : ℝ) {s : State} (hv : 0 ≤ s.v) :
    0 ≤ (trace fl c g s).v ∧ 0 ≤ (trace fl c g s).vHat := by
  have h2 : 0 ≤ fl (1 - c.beta2) := hfl.nonneg (by linarith [hc.beta2.2])
  have h3 : 0 ≤ fl (fl (fl (1 - c.beta2) * g) * g) := by
    rcases le_total 0 g with hg | hg
    · exact hfl.nonneg (mul_nonneg (hfl.nonneg (mul_nonneg h2 hg)) hg)
    · have : fl (fl (1 - c.beta2) * g) ≤ 0 := by
        have := hfl.mono (mul_nonpos_of_nonneg_of_nonpos h2 hg)
        rwa [hfl.zero] at this
      exact hfl.nonneg (mul_nonneg_of_nonpos_of_nonpos this hg)
  have h4 : 0 ≤ (trace fl c g s).v :=
    hfl.nonneg (add_nonneg (hfl.nonneg (mul_nonneg hc.beta2.1.le hv)) h3)
  exact ⟨h4, hfl.nonneg (mul_nonneg h4 (by linarith [hc.bc2.1]))⟩

/-! ### f64 has room for the whole step -/

section wide

variable {fl : ℝ → ℝ} (hfl : Rounds64 fl)
include hfl

theorem mul_le {a b k : ℤ} {x y : ℝ} (hx : |x| ≤ 2 ^ a) (hy : |y| ≤ 2 ^ b) (hk : a + b = k)
    (h1 : -1074 ≤ k) (h2 : k ≤ 971) : |fl (x * y)| ≤ 2 ^ k := by
  refine hfl.abs_le (by norm_num) h1 h2 ?_
  rw [abs_mul, ← hk, zpow_add₀ two_ne_zero]
  exact mul_le_mul hx hy (abs_nonneg _) (by positivity)

theorem add_le {a b k : ℤ} {x y : ℝ} (hx : |x| ≤ 2 ^ a) (hy : |y| ≤ 2 ^ b) (ha : a + 1 ≤ k)
    (hb : b + 1 ≤ k) (h1 : -1074 ≤ k) (h2 : k ≤ 971) : |fl (x + y)| ≤ 2 ^ k := by
  refine hfl.abs_le (by norm_num) h1 h2 ((abs_add_le _ _).trans ?_)
  have e : (2 : ℝ) ^ k = 2 ^ (k - 1) + 2 ^ (k - 1) := by
    rw [← two_mul, ← zpow_one_add₀ two_ne_zero]; congr 1; ring
  have ha' : (2 : ℝ) ^ a ≤ 2 ^ (k - 1) := zpow_le_zpow_right₀ one_le_two (by omega)
  have hb' : (2 : ℝ) ^ b ≤ 2 ^ (k - 1) := zpow_le_zpow_right₀ one_le_two (by omega)
  linarith

/-- **The f64 step never overflows**: no result is above `2^432`, and f64 goes past `2^1023`. -/
theorem wide_trace_within {c : Coeffs} (hc : c.Valid) {g : ℝ} (hg : |g| ≤ f32Max) {s : State}
    (hs : s.InRange) : (trace fl c g s).Within (2 ^ (432 : ℤ)) := by
  obtain ⟨hp, hm, hv0, hv⟩ := hs
  have M := f32Max_le
  have pos : ∀ {x : ℝ}, 0 ≤ x → |x| = x := fun h => abs_of_nonneg h
  have up : ∀ {x : ℝ} {k : ℤ}, |x| ≤ 2 ^ k → k ≤ 432 → |x| ≤ 2 ^ (432 : ℤ) :=
    fun h hk => h.trans (zpow_le_zpow_right₀ one_le_two hk)
  have one : (2 : ℝ) ^ (0 : ℤ) = 1 := zpow_zero _
  have hp := hp.trans M
  have hm := hm.trans M
  have hg := hg.trans M
  have hv : |s.v| ≤ 2 ^ (128 : ℤ) := by rw [pos hv0]; exact hv.trans M
  have hb1 : |c.beta1| ≤ 2 ^ (0 : ℤ) := by rw [pos hc.beta1.1.le, one]; exact hc.beta1.2.le
  have hb2 : |c.beta2| ≤ 2 ^ (0 : ℤ) := by rw [pos hc.beta2.1.le, one]; exact hc.beta2.2.le
  have hc1 : |c.bc1| ≤ 2 ^ (24 : ℤ) := by rw [pos (by linarith [hc.bc1.1])]; exact hc.bc1.2
  have hc2 : |c.bc2| ≤ 2 ^ (24 : ℤ) := by rw [pos (by linarith [hc.bc2.1])]; exact hc.bc2.2
  have hlr : |c.lr| ≤ 2 ^ (128 : ℤ) := by rw [pos hc.lr.1.le]; exact hc.lr.2.trans M
  have hwd : |c.wd| ≤ 2 ^ (128 : ℤ) := by rw [pos hc.wd.1]; exact hc.wd.2.trans M
  have eps0 : 0 < c.eps := lt_of_lt_of_le (by positivity) hc.eps.1
  have heps : |c.eps| ≤ 2 ^ (128 : ℤ) := by rw [pos eps0.le]; exact hc.eps.2.trans M
  have sub1 : ∀ {b : ℝ}, 0 < b → b < 1 → |fl (1 - b)| ≤ 2 ^ (0 : ℤ) := fun h h' =>
    hfl.abs_le (by norm_num) (by norm_num) (by norm_num)
      (by rw [one, pos (by linarith)]; linarith)
  obtain ⟨-, hvh0⟩ := trace_v_nonneg hfl hc g hv0
  have a1 := sub1 hc.beta1.1 hc.beta1.2
  have a2 := mul_le hfl hb1 hm (k := 128) (by norm_num) (by norm_num) (by norm_num)
  have a3 := mul_le hfl a1 hg (k := 128) (by norm_num) (by norm_num) (by norm_num)
  have a4 := add_le hfl a2 a3 (k := 129) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have a5 := sub1 hc.beta2.1 hc.beta2.2
  have a6 := mul_le hfl hb2 hv (k := 128) (by norm_num) (by norm_num) (by norm_num)
  have a7 := mul_le hfl a5 hg (k := 128) (by norm_num) (by norm_num) (by norm_num)
  have a8 := mul_le hfl a7 hg (k := 256) (by norm_num) (by norm_num) (by norm_num)
  have a9 := add_le hfl a6 a8 (k := 257) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have b1 := mul_le hfl a4 hc1 (k := 153) (by norm_num) (by norm_num) (by norm_num)
  have b2 := mul_le hfl a9 hc2 (k := 281) (by norm_num) (by norm_num) (by norm_num)
  have b3 : |(trace fl c g s).root| ≤ 2 ^ (141 : ℤ) := by
    refine hfl.abs_le (by norm_num) (by norm_num) (by norm_num) ?_
    rw [pos (Real.sqrt_nonneg _)]
    refine Real.sqrt_le_iff.mpr ⟨by positivity, ((le_abs_self _).trans b2).trans ?_⟩
    rw [← zpow_natCast, ← zpow_mul]
    exact zpow_le_zpow_right₀ one_le_two (by norm_num)
  have b4 := add_le hfl b3 heps (k := 142) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have low : (2 : ℝ) ^ (-149 : ℤ) ≤ (trace fl c g s).denom := by
    have h0 : 0 ≤ (trace fl c g s).root := hfl.nonneg (Real.sqrt_nonneg _)
    have := hfl.mono (show (2 : ℝ) ^ (-149 : ℤ) ≤ (trace fl c g s).root + c.eps by
      linarith [hc.eps.1])
    rwa [hfl.pow2 (by norm_num) (by norm_num) (by norm_num)] at this
  have b5 : |(trace fl c g s).adam| ≤ 2 ^ (302 : ℤ) := by
    refine hfl.abs_le (by norm_num) (by norm_num) (by norm_num) ?_
    have hd : 0 < (trace fl c g s).denom := lt_of_lt_of_le (by positivity) low
    change |(trace fl c g s).mHat / (trace fl c g s).denom| ≤ _
    rw [abs_div, div_le_iff₀ (abs_pos.mpr hd.ne'), pos hd.le]
    calc |(trace fl c g s).mHat| ≤ 2 ^ (153 : ℤ) := b1
      _ = 2 ^ (302 : ℤ) * 2 ^ (-149 : ℤ) := by rw [← zpow_add₀ two_ne_zero]; norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_left low (by positivity)
  have b6 := mul_le hfl hwd hp (k := 256) (by norm_num) (by norm_num) (by norm_num)
  have b7 := add_le hfl b5 b6 (k := 303) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have b8 := mul_le hfl hlr b7 (k := 431) (by norm_num) (by norm_num) (by norm_num)
  have b9 := add_le hfl hp ((abs_neg _).trans_le b8) (k := 432) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  rw [← sub_eq_add_neg] at b9
  exact ⟨up a1 (by norm_num), up a2 (by norm_num), up a3 (by norm_num), up a4 (by norm_num),
    up a5 (by norm_num), up a6 (by norm_num), up a7 (by norm_num), up a8 (by norm_num),
    up a9 (by norm_num), up b1 (by norm_num), up b2 (by norm_num), up b3 (by norm_num),
    up b4 (by norm_num), up b5 (by norm_num), up b6 (by norm_num), up b7 (by norm_num),
    up b8 (by norm_num), b9⟩

end wide

/-! ## What the contract promises -/

section main

variable {fl32 fl64 : ℝ → ℝ} (h32 : Rounds32 fl32) (h64 : Rounds64 fl64)
include h32 h64

-- Status: proved
/-- **Stored values are finite.** For valid coefficients and finite inputs with `v ≥ 0`, whatever
their size, the new weight and both new moments are finite f32, and the new `v` is not negative. -/
theorem stored_state_in_range {c : Coeffs} (hc : c.Valid) (g : ℝ) {s : State} (hs : s.InRange) :
    (step fl32 fl64 c g s).InRange := by
  unfold step usedTrace
  split_ifs with h
  · obtain ⟨-, -, -, hm, -, -, -, -, hv, -, -, -, -, -, -, -, -, hp⟩ := h
    exact ⟨hp, hm, (trace_v_nonneg h32 hc g hs.2.2.1).1, (le_abs_self _).trans hv⟩
  · exact ⟨abs_clamp_le _, abs_clamp_le _,
      clamp_nonneg (h32.nonneg (trace_v_nonneg h64 hc g hs.2.2.1).1),
      (le_abs_self _).trans (abs_clamp_le _)⟩

-- Status: proved
/-- **Bias-corrected moments are finite.** The `m̂` and `v̂` from which the stored weight is computed
are finite numbers of the arithmetic in use, f32 or f64, and so is every other intermediate result;
`v̂` is not negative. -/
theorem corrected_moments_finite {c : Coeffs} (hc : c.Valid) {g : ℝ} (hg : |g| ≤ f32Max)
    {s : State} (hs : s.InRange) :
    ((trace fl32 c g s).Within f32Max ∧ usedTrace fl32 fl64 c g s = trace fl32 c g s ∨
      (trace fl64 c g s).Within (2 ^ (432 : ℤ)) ∧
        usedTrace fl32 fl64 c g s = trace fl64 c g s) ∧
    |(usedTrace fl32 fl64 c g s).mHat| ≤ 2 ^ (432 : ℤ) ∧
    0 ≤ (usedTrace fl32 fl64 c g s).vHat ∧
    (usedTrace fl32 fl64 c g s).vHat ≤ 2 ^ (432 : ℤ) := by
  have big : f32Max ≤ (2 : ℝ) ^ (432 : ℤ) :=
    f32Max_le.trans (zpow_le_zpow_right₀ one_le_two (by norm_num))
  have hw := wide_trace_within h64 hc hg hs
  unfold usedTrace
  split_ifs with h
  · obtain ⟨-, -, -, -, -, -, -, -, -, hm, hv, -⟩ := id h
    exact ⟨Or.inl ⟨h, rfl⟩, hm.trans big, (trace_v_nonneg h32 hc g hs.2.2.1).2,
      ((le_abs_self _).trans hv).trans big⟩
  · obtain ⟨-, -, -, -, -, -, -, -, -, hm, hv, -⟩ := id hw
    exact ⟨Or.inr ⟨hw, rfl⟩, hm, (trace_v_nonneg h64 hc g hs.2.2.1).2, (le_abs_self _).trans hv⟩

/-- The state after `n` steps, with the coefficients and the gradient of each. -/
noncomputable def states (fl32 fl64 : ℝ → ℝ) (c : ℕ → Coeffs) (g : ℕ → ℝ) (s : State) : ℕ → State
  | 0 => s
  | n + 1 => step fl32 fl64 (c n) (g n) (states fl32 fl64 c g s n)

-- Status: proved
/-- **The second moment stays non-negative** after any number of steps with any gradients, and all
stored values stay finite, so the next step is accepted again. -/
theorem second_moment_nonneg_every_step {c : ℕ → Coeffs} (hc : ∀ n, (c n).Valid) (g : ℕ → ℝ)
    {s : State} (hs : s.InRange) (n : ℕ) :
    0 ≤ (states fl32 fl64 c g s n).v ∧ (states fl32 fl64 c g s n).InRange := by
  have h : (states fl32 fl64 c g s n).InRange := by
    induction n with
    | zero => exact hs
    | succ n ih => exact stored_state_in_range h32 h64 (hc n) (g n) ih
  exact ⟨h.2.2.1, h⟩

end main

/-! ## Without rounding -/

-- Status: proved
/-- **Moments are moving averages of the old values.** Without rounding, the new moments are
`β₁ m + (1 - β₁) g` and `β₂ v + (1 - β₂) g²`; the second is cut at `f32::MAX`. The first never
needs the cut. -/
theorem moments_are_averages {c : Coeffs} (hc : c.Valid) {g : ℝ} (hg : |g| ≤ f32Max) {s : State}
    (hs : s.InRange) :
    (step id id c g s).m = c.beta1 * s.m + (1 - c.beta1) * g ∧
    (step id id c g s).v = min (c.beta2 * s.v + (1 - c.beta2) * g ^ 2) f32Max := by
  have hv : (trace id c g s).v = c.beta2 * s.v + (1 - c.beta2) * g ^ 2 := by
    simp only [trace, id]; ring
  have hm : |c.beta1 * s.m + (1 - c.beta1) * g| ≤ f32Max := by
    obtain ⟨b0, b1⟩ := hc.beta1
    have hsm := hs.2.1
    rw [abs_le] at hg hsm ⊢
    constructor <;> nlinarith
  unfold step usedTrace
  split_ifs with h
  · refine ⟨rfl, ?_⟩
    have := (le_abs_self _).trans h.2.2.2.2.2.2.2.2.1
    rw [hv] at this
    simp only [hv, min_eq_left this]
  · refine ⟨clamp_of_abs_le hm, ?_⟩
    have h0 : 0 ≤ c.beta2 * s.v + (1 - c.beta2) * g ^ 2 := by
      rw [← hv]
      have hid : Rounds 24 (-149) 104 id := ⟨monotone_id, fun _ => rfl, fun _ _ => rfl⟩
      exact (trace_v_nonneg hid hc g hs.2.2.1).1
    have h1 : 0 ≤ min (c.beta2 * s.v + (1 - c.beta2) * g ^ 2) f32Max := le_min h0 f32Max_pos.le
    simp only [id, hv, clamp]
    exact max_eq_right (by linarith [f32Max_pos])

-- Status: proved
/-- **Decay is decoupled.** Without rounding, the new weight is the plain Adam step minus
`lr * λ * θ`, cut to the range of f32, and `λ` and `θ` have no influence on the moments. -/
theorem decay_is_decoupled {c : Coeffs} (hc : c.Valid) {g : ℝ} (hg : |g| ≤ f32Max) {s : State}
    (hs : s.InRange) :
    (step id id c g s).p =
      clamp ((s.p - c.lr * ((trace id c g s).mHat / (√(trace id c g s).vHat + c.eps)))
        - c.lr * c.wd * s.p) ∧
    ∀ wd' p', 0 ≤ wd' → wd' ≤ f32Max → |p'| ≤ f32Max →
      (step id id { c with wd := wd' } g { s with p := p' }).m = (step id id c g s).m ∧
      (step id id { c with wd := wd' } g { s with p := p' }).v = (step id id c g s).v := by
  constructor
  · have hp : (trace id c g s).p = (s.p - c.lr * ((trace id c g s).mHat /
        (√(trace id c g s).vHat + c.eps))) - c.lr * c.wd * s.p := by
      simp only [trace, id]; ring
    rw [← hp]
    unfold step usedTrace
    split_ifs with h
    · exact (clamp_of_abs_le h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2).symm
    · rfl
  · intro wd' p' h0 h1 h2
    have hc' : ({ c with wd := wd' } : Coeffs).Valid :=
      ⟨hc.lr, hc.beta1, hc.beta2, hc.eps, ⟨h0, h1⟩, hc.bc1, hc.bc2⟩
    have hs' : ({ s with p := p' } : State).InRange := ⟨h2, hs.2⟩
    obtain ⟨a, b⟩ := moments_are_averages hc hg hs
    obtain ⟨a', b'⟩ := moments_are_averages hc' hg hs'
    exact ⟨a'.trans a.symm, b'.trans b.symm⟩

/-! ## The training loop -/

/-- `while t < max_steps { t += 1; step }`: how many steps it makes from counter `t`. -/
def loopCalls (maxSteps t : ℕ) : ℕ :=
  if t < maxSteps then 1 + loopCalls maxSteps (t + 1) else 0
termination_by maxSteps - t

-- Status: proved
/-- **The step counter advances to the end.** `V = max_steps - t` falls by one with every step
and is not negative while the loop runs; from 0 the loop makes exactly `max_steps` steps. -/
theorem counter_reaches_max_steps (maxSteps : ℕ) :
    (∀ t : ℕ, t < maxSteps → 0 ≤ (maxSteps : ℤ) - (t + 1 : ℕ) ∧
      (maxSteps : ℤ) - (t + 1 : ℕ) < (maxSteps : ℤ) - t) ∧
    loopCalls maxSteps 0 = maxSteps := by
  refine ⟨fun t ht => by omega, ?_⟩
  have h : ∀ k t, maxSteps - t = k → loopCalls maxSteps t = k := by
    intro k
    induction k with
    | zero => intro t ht; rw [loopCalls, if_neg (by omega)]
    | succ k ih => intro t ht; rw [loopCalls, if_pos (by omega), ih (t + 1) (by omega)]; omega
  exact h _ 0 (by omega)

end ProvableContracts.Training.AdamWStepRange
