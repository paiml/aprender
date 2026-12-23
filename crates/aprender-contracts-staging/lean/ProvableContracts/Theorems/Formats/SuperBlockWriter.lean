import ProvableContracts.Theorems.Formats.BlockWriters
import Mathlib.Data.Finset.Lattice.Fold

/-!
# `Q4_K`: what a block of 256 gives back

Contract: `model-file-writers-v1`. Rust, all in `crates/aprender-quant/src`:
`compute_sub_block_stats`, `compute_global_scales`, `quantize_one`, `quantize_q4_k` in `quantize.rs`
and `dequantize_q4k_block` in `dequantize.rs`. A block is 8 parts of 32 numbers. Each part has a
scale and an offset, kept as six bits times a common step; the two common steps stand in the header
as f16. `d'` and `m'` are the numbers that the reader finds there.

The code takes the scale of a part from its smallest to its largest number, but the offset only ever
moves numbers up. A part whose smallest number is above zero is therefore cut off at the top: that
number is the loss in `q4k_read_back`, and `q4k_positive_lost` shows it. ggml counts the smallest
number as at most zero (`if (min > 0) min = 0`); with that rule the loss is gone, see
`q4k_read_back_from_zero`. `low` is `id` for the code and `min · 0` for that rule.
-/

namespace ProvableContracts.Formats

/-! ## The writer -/

/-- Smallest and largest number of part `j`. -/
noncomputable def subLo (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (x j)
noncomputable def subHi (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (x j)

/-- `compute_sub_block_stats`: the scale of part `j` ... -/
noncomputable def subScale (low : ℝ → ℝ) (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : ℝ :=
  if fmin < subHi x j - low (subLo x j) then (subHi x j - low (subLo x j)) / 15 else fmin
/-- ... and its offset, `(-min).max(0.0)`. -/
noncomputable def subOff (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : ℝ := max (-subLo x j) 0

/-- `compute_global_scales`: the largest of the eight over 63, but never below `F16_MIN_NORMAL`. -/
noncomputable def gridStep (f : Fin 8 → ℝ) : ℝ :=
  if fmin < Finset.univ.fold max 0 f then Finset.univ.fold max 0 f / 63 else fmin
/-- `((v / step).round() as u8).min(63)`. -/
noncomputable def sixBits (v step : ℝ) : ℤ := level (v / step) 0 63

noncomputable def bigD (low : ℝ → ℝ) (x : Fin 8 → Fin 32 → ℝ) : ℝ := gridStep (subScale low x)
noncomputable def bigM (x : Fin 8 → Fin 32 → ℝ) : ℝ := gridStep (subOff x)
noncomputable def scale6 (low : ℝ → ℝ) (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : ℤ :=
  sixBits (subScale low x j) (bigD low x)
noncomputable def off6 (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : ℤ := sixBits (subOff x j) (bigM x)

/-- `quantize_one`: `s` scale, `o` offset. -/
noncomputable def quantOne (v o s : ℝ) : ℤ := if 1e-10 < s then level ((v + o) / s) 0 15 else 0

/-- The step between two values of part `j`, as the writer uses it. -/
noncomputable def q4kStep (low : ℝ → ℝ) (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : ℝ :=
  bigD low x * scale6 low x j

/-- Written and read back: the reader has `d'` and `m'` in place of the two common steps. -/
noncomputable def q4kRead (low : ℝ → ℝ) (x : Fin 8 → Fin 32 → ℝ) (d' m' : ℝ) (j : Fin 8)
    (i : Fin 32) : ℝ :=
  d' * scale6 low x j * quantOne (x j i) (bigM x * off6 x j) (q4kStep low x j) - m' * off6 x j

/-! ## Bounds of the parts -/

theorem fmin_pos : 0 < fmin := by unfold fmin; norm_num

theorem le_foldMax (f : Fin 8 → ℝ) (j : Fin 8) : f j ≤ Finset.univ.fold max 0 f :=
  (Finset.le_fold_max _).2 (Or.inr ⟨j, Finset.mem_univ j, le_rfl⟩)

theorem gridStep_ge (f : Fin 8 → ℝ) : fmin / 63 ≤ gridStep f := by
  have := fmin_pos
  unfold gridStep; split <;> linarith

/-- Six bits hold every one of the eight, at most half a common step off. -/
theorem sixBits_err {f : Fin 8 → ℝ} (h0 : ∀ j, 0 ≤ f j) (j : Fin 8) :
    |gridStep f * sixBits (f j) (gridStep f) - f j| ≤ gridStep f / 2 ∧
      0 ≤ sixBits (f j) (gridStep f) ∧ sixBits (f j) (gridStep f) ≤ 63 := by
  have hg : 0 < gridStep f := lt_of_lt_of_le (by linarith [fmin_pos]) (gridStep_ge f)
  have hle : f j / gridStep f ≤ 63 := by
    rw [div_le_iff₀ hg]
    have h1 := le_foldMax f j
    have := fmin_pos
    unfold gridStep; split
    · linarith
    · rename_i h; linarith [not_lt.1 h]
  have hnn : 0 ≤ f j / gridStep f := div_nonneg (h0 j) hg.le
  unfold sixBits
  rw [level_eq (by exact_mod_cast hnn) (by exact_mod_cast hle)]
  refine ⟨?_, le_rround (by exact_mod_cast hnn), rround_le (by exact_mod_cast hle)⟩
  have h := rround_err (f j / gridStep f)
  calc |gridStep f * (rround (f j / gridStep f) : ℝ) - f j|
      = gridStep f * |(rround (f j / gridStep f) : ℝ) - f j / gridStep f| := by
        rw [← abs_of_pos hg, ← abs_mul, abs_of_pos hg, mul_sub, mul_div_cancel₀ _ hg.ne']
    _ ≤ gridStep f / 2 := by nlinarith

theorem subScale_pos (low : ℝ → ℝ) (x : Fin 8 → Fin 32 → ℝ) (j : Fin 8) : 0 < subScale low x j := by
  have := fmin_pos
  unfold subScale; split <;> linarith

/-- One number, given how far the offset and the scale of its part can be off. -/
theorem quantOne_err {v o s e₁ e₂ : ℝ} (hs : s ≤ 1e-10 → s = 0) (hs0 : 0 ≤ s)
    (h₁ : -v - o ≤ e₁) (h₂ : v + o ≤ 15 * s + e₂) :
    |s * quantOne v o s - o - v| ≤ max (s / 2) (max e₁ e₂) := by
  unfold quantOne
  split
  · rename_i h
    have hp : 0 < s := lt_trans (by norm_num) h
    have hy := abs_le.1 (rround_err ((v + o) / s))
    have hv : (v + o) / s * s = v + o := div_mul_cancel₀ _ hp.ne'
    set r := rround ((v + o) / s) with hr
    unfold level; rw [← hr]
    rcases lt_or_ge r 0 with h0 | h0
    · rw [max_eq_left (by omega), Int.cast_zero, mul_zero]
      have : (r : ℝ) ≤ -1 := by exact_mod_cast (by omega : r ≤ -1)
      have : v + o ≤ 0 := by nlinarith [hy.1]
      rw [abs_of_nonneg (by linarith)]
      exact le_max_of_le_right (le_max_of_le_left (by linarith))
    · rcases lt_or_ge 15 r with h15 | h15
      · rw [min_eq_right (by omega), max_eq_right (by norm_num)]
        have : (16 : ℝ) ≤ r := by exact_mod_cast (by omega : 16 ≤ r)
        have : 15 * s ≤ v + o := by nlinarith [hy.2]
        push_cast; rw [abs_of_nonpos (by linarith)]
        exact le_max_of_le_right (le_max_of_le_right (by linarith))
      · rw [min_eq_left h15, max_eq_right h0]
        refine le_max_of_le_left ?_
        rw [abs_le]; constructor <;> nlinarith [hy.1, hy.2]
  · rename_i h
    have h0 := hs (not_lt.1 h)
    subst h0
    rw [zero_mul, zero_div, abs_le]
    have ha := le_max_left e₁ e₂; have hb := le_max_right e₁ e₂
    have hc := le_max_right 0 (max e₁ e₂)
    constructor <;> linarith

/-- The bound for both rules. `low lo + max (-lo) 0` is what the scale misses at the top. -/
theorem q4k_err (low : ℝ → ℝ) (x : Fin 8 → Fin 32 → ℝ) (d' m' : ℝ)
    (j : Fin 8) (i : Fin 32) : |q4kRead low x d' m' j i - x j i| ≤
      max (q4kStep low x j / 2)
          (max (bigM x / 2)
            (15 / 2 * bigD low x + bigM x / 2 + (low (subLo x j) + max (-subLo x j) 0)))
        + (945 * |d' - bigD low x| + 63 * |m' - bigM x|) := by
  have hlo : subLo x j ≤ x j i := Finset.inf'_le _ (Finset.mem_univ i)
  have hhi : x j i ≤ subHi x j := Finset.le_sup' _ (Finset.mem_univ i)
  obtain ⟨hS, hS0, hS63⟩ := sixBits_err (fun j => (subScale_pos low x j).le) j
  obtain ⟨hT, hT0, hT63⟩ := sixBits_err (f := subOff x) (fun j => le_max_right _ _) j
  change |bigD low x * scale6 low x j - subScale low x j| ≤ bigD low x / 2 at hS
  change |bigM x * off6 x j - subOff x j| ≤ bigM x / 2 at hT
  change 0 ≤ scale6 low x j at hS0; change scale6 low x j ≤ 63 at hS63
  change 0 ≤ off6 x j at hT0; change off6 x j ≤ 63 at hT63
  have hD : fmin / 63 ≤ bigD low x := gridStep_ge _
  have hf : fmin = 6.1e-5 := rfl
  have hD' : 1e-10 < bigD low x := lt_of_lt_of_le (by rw [hf]; norm_num) hD
  have hrange : subHi x j - low (subLo x j) ≤ 15 * subScale low x j := by
    unfold subScale; split
    · linarith
    · rename_i h; linarith [not_lt.1 h, fmin_pos]
  have hoff : -subLo x j ≤ subOff x j := le_max_left _ _
  have hoffdef : subOff x j = max (-subLo x j) 0 := rfl
  have hS0' : (0 : ℝ) ≤ scale6 low x j := by exact_mod_cast hS0
  have key := quantOne_err (v := x j i) (o := bigM x * off6 x j) (s := q4kStep low x j)
    (e₁ := bigM x / 2)
    (e₂ := 15 / 2 * bigD low x + bigM x / 2 + (low (subLo x j) + max (-subLo x j) 0))
    (fun h => by
      unfold q4kStep at h ⊢
      rcases (Int.le_iff_lt_or_eq.1 hS0) with h1 | h1
      · have : (1 : ℝ) ≤ scale6 low x j := by exact_mod_cast h1
        nlinarith
      · rw [← h1, Int.cast_zero, mul_zero])
    (mul_nonneg (by linarith) hS0')
    (by linarith [(abs_le.1 hT).1])
    (by unfold q4kStep; linarith [(abs_le.1 hT).2, (abs_le.1 hS).1])
  set q := quantOne (x j i) (bigM x * off6 x j) (q4kStep low x j) with hq
  have hq0 : (0 : ℝ) ≤ q ∧ (q : ℝ) ≤ 15 := by
    have : 0 ≤ q ∧ q ≤ 15 := by rw [hq]; unfold quantOne level; split <;> omega
    exact ⟨by exact_mod_cast this.1, by exact_mod_cast this.2⟩
  have hS63' : (scale6 low x j : ℝ) ≤ 63 := by exact_mod_cast hS63
  have hT0' : (0 : ℝ) ≤ off6 x j := by exact_mod_cast hT0
  have hT63' : (off6 x j : ℝ) ≤ 63 := by exact_mod_cast hT63
  have e1 : |(d' - bigD low x) * (scale6 low x j * q)| ≤ 945 * |d' - bigD low x| := by
    rw [abs_mul, mul_comm (945 : ℝ), abs_of_nonneg (mul_nonneg hS0' hq0.1)]
    exact mul_le_mul_of_nonneg_left (by nlinarith [hq0.1, hq0.2]) (abs_nonneg _)
  have e2 : |(m' - bigM x) * off6 x j| ≤ 63 * |m' - bigM x| := by
    rw [abs_mul, mul_comm (63 : ℝ), abs_of_nonneg hT0']
    exact mul_le_mul_of_nonneg_left hT63' (abs_nonneg _)
  calc |q4kRead low x d' m' j i - x j i|
      = |(q4kStep low x j * q - bigM x * off6 x j - x j i)
          + ((d' - bigD low x) * (scale6 low x j * q) - (m' - bigM x) * off6 x j)| := by
        unfold q4kRead; rw [← hq]; unfold q4kStep; congr 1; ring
    _ ≤ _ := (abs_add_le _ _).trans (add_le_add key ((abs_sub _ _).trans (add_le_add e1 e2)))

/-- **What `Q4_K` gives back, as the code computes it**: at most half a step off, or, where the
number lies outside the steps of its part, `7.5` common scale steps and half a common offset step,
plus the smallest number of the part when that is above zero. The last two terms are what the f16
header adds: `15 * 63` times the error of one step and `63` times that of the other. -/
theorem q4k_read_back (x : Fin 8 → Fin 32 → ℝ) (d' m' : ℝ) (j : Fin 8) (i : Fin 32) :
    |q4kRead id x d' m' j i - x j i| ≤
      max (q4kStep id x j / 2) (15 / 2 * bigD id x + bigM x / 2 + max (subLo x j) 0)
        + (945 * |d' - bigD id x| + 63 * |m' - bigM x|) := by
  refine (q4k_err id x d' m' j i).trans (add_le_add ?_ le_rfl)
  have hD : fmin / 63 ≤ bigD id x := gridStep_ge _
  have h0 := fmin_pos
  have h1 : id (subLo x j) + max (-subLo x j) 0 = max (subLo x j) 0 := by
    simp only [id]
    rcases le_total (subLo x j) 0 with h | h
    · rw [max_eq_left (by linarith), max_eq_right h]; ring
    · rw [max_eq_right (by linarith), max_eq_left h]; ring
  rw [h1]
  refine max_le_max le_rfl (max_le ?_ le_rfl)
  linarith [le_max_right (subLo x j) 0]

/-- **With ggml's rule** (the smallest number of a part counts as at most zero) the same bound holds
for every block, without the loss. This is the repair that the code still needs. -/
theorem q4k_read_back_from_zero (x : Fin 8 → Fin 32 → ℝ) (d' m' : ℝ) (j : Fin 8) (i : Fin 32) :
    |q4kRead (min · 0) x d' m' j i - x j i| ≤
      max (q4kStep (min · 0) x j / 2) (15 / 2 * bigD (min · 0) x + bigM x / 2)
        + (945 * |d' - bigD (min · 0) x| + 63 * |m' - bigM x|) := by
  refine (q4k_err (min · 0) x d' m' j i).trans (add_le_add ?_ le_rfl)
  have hD : fmin / 63 ≤ bigD (min · 0) x := gridStep_ge _
  have h0 := fmin_pos
  have h1 : min (subLo x j) 0 + max (-subLo x j) 0 = 0 := by
    rcases le_total (subLo x j) 0 with h | h
    · rw [max_eq_left (by linarith), min_eq_left h]; ring
    · rw [max_eq_right (by linarith), min_eq_right h]; ring
  simp only [h1, add_zero]
  exact max_le_max le_rfl (max_le (by linarith) le_rfl)

/-! ## Where the code is exact, and where it is not -/

theorem foldMax_eq {f : Fin 8 → ℝ} {j : Fin 8} (h0 : 0 ≤ f j) (hm : ∀ k, f k ≤ f j) :
    Finset.univ.fold max 0 f = f j :=
  le_antisymm ((Finset.fold_max_le _).2 ⟨h0, fun k _ => hm k⟩) (le_foldMax f j)

/-- The largest of the eight is kept exactly, as 63 common steps. -/
theorem sixBits_top {f : Fin 8 → ℝ} {j : Fin 8} (h : fmin < f j) (hm : ∀ k, f k ≤ f j) :
    gridStep f * sixBits (f j) (gridStep f) = f j := by
  have hp : 0 < f j := fmin_pos.trans h
  have hg : gridStep f = f j / 63 := by unfold gridStep; rw [foldMax_eq hp.le hm, if_pos h]
  unfold sixBits
  rw [hg, show f j / (f j / 63) = ((63 : ℤ) : ℝ) by push_cast; field_simp,
    level_eq (by norm_num) le_rfl, rround_int]
  push_cast; ring

/-- A part with offset zero keeps offset zero. -/
theorem sixBits_zero (s : ℝ) : sixBits 0 s = 0 := by
  have h := rround_int 0
  rw [Int.cast_zero] at h
  unfold sixBits; rw [zero_div, level_eq (by norm_num) (by norm_num), h]

theorem quantOne_top {v o s : ℝ} (hs : 1e-10 < s) (h : v + o = 15 * s) : quantOne v o s = 15 := by
  have hp : 0 < s := lt_trans (by norm_num) hs
  unfold quantOne
  rw [if_pos hs, h, mul_div_cancel_right₀ _ hp.ne', show (15 : ℝ) = ((15 : ℤ) : ℝ) by norm_num,
    level_eq (by norm_num) le_rfl, rround_int]

theorem quantOne_bottom {v o s : ℝ} (h : v + o = 0) : quantOne v o s = 0 := by
  have h0 := rround_int 0
  rw [Int.cast_zero] at h0
  unfold quantOne; split
  · rw [h, zero_div, level_eq (by norm_num) (by norm_num), h0]
  · rfl

/-- **Exact at the ends**: in the part with the largest scale and the largest offset, its smallest
and its largest number come back as they were, if the header held the two steps exactly. -/
theorem q4k_ends_exact {x : Fin 8 → Fin 32 → ℝ} {j : Fin 8} (hS : fmin < subScale id x j)
    (hSm : ∀ k, subScale id x k ≤ subScale id x j) (hT : fmin < subOff x j)
    (hTm : ∀ k, subOff x k ≤ subOff x j) {i : Fin 32}
    (hi : x j i = subLo x j ∨ x j i = subHi x j) :
    q4kRead id x (bigD id x) (bigM x) j i = x j i := by
  have h1 : bigD id x * scale6 id x j = subScale id x j := sixBits_top hS hSm
  have h2 : bigM x * off6 x j = subOff x j := sixBits_top hT hTm
  have hoff : subOff x j = -subLo x j := by
    unfold subOff at hT ⊢
    rcases max_cases (-subLo x j) 0 with ⟨h, _⟩ | ⟨h, _⟩
    · exact h
    · rw [h] at hT; exact absurd hT (not_lt.2 fmin_pos.le)
  have hs : 15 * subScale id x j = subHi x j - subLo x j := by
    unfold subScale at hS ⊢; simp only [id] at hS ⊢
    split
    · ring
    · rename_i h; rw [if_neg h] at hS; exact absurd hS (lt_irrefl _)
  unfold q4kRead q4kStep
  rw [h1, h2, hoff]
  rcases hi with hi | hi
  · rw [quantOne_bottom (by rw [hi]; ring), hi]; push_cast; ring
  · rw [quantOne_top (lt_trans (by unfold fmin; norm_num) hS) (by rw [hi, hs]; ring), hi]
    push_cast; rw [mul_comm, hs]; ring

theorem subLo_const (a : ℝ) (j : Fin 8) : subLo (fun _ _ => a) j = a := Finset.inf'_const _ _
theorem subHi_const (a : ℝ) (j : Fin 8) : subHi (fun _ _ => a) j = a := Finset.sup'_const _ _

/-- In an all-equal block the scale is the floor `F16_MIN_NORMAL`, whatever the number is. -/
theorem q4kStep_const (a : ℝ) (j : Fin 8) :
    q4kStep id (fun _ _ => a) j = fmin ∧ scale6 id (fun _ _ => a) j = 1 ∧
      bigD id (fun _ _ => a) = fmin := by
  have hs : ∀ k, subScale id (fun _ _ => a) k = fmin := fun k => by
    unfold subScale; rw [subLo_const, subHi_const, id, sub_self, if_neg (not_lt.2 fmin_pos.le)]
  have hd : bigD id (fun _ _ => a) = fmin := by
    unfold bigD gridStep
    rw [foldMax_eq (j := j) (by rw [hs]; exact fmin_pos.le) (fun k => by rw [hs, hs]), hs,
      if_neg (lt_irrefl _)]
  have h6 : scale6 id (fun _ _ => a) j = 1 := by
    have h := rround_int 1
    rw [Int.cast_one] at h
    unfold scale6 sixBits
    rw [hd, hs, div_self fmin_pos.ne', level_eq (by norm_num) (by norm_num), h]
  exact ⟨by unfold q4kStep; rw [h6, hd]; push_cast; ring, h6, hd⟩

/-- An all-zero block comes back as zeros, whatever stands in the header. -/
theorem q4k_zero_exact (d' m' : ℝ) (j : Fin 8) (i : Fin 32) :
    q4kRead id (fun _ _ => 0) d' m' j i = 0 := by
  have ho : off6 (fun _ _ => 0) j = 0 := by
    unfold off6 subOff; rw [subLo_const, neg_zero, max_self]; exact sixBits_zero _
  unfold q4kRead
  rw [ho, quantOne_bottom (by push_cast; ring)]; push_cast; ring

/-- A block of one negative number comes back exactly, if the header held the offset step so. -/
theorem q4k_all_equal_negative {a : ℝ} (ha : fmin < -a) (j : Fin 8) (i : Fin 32) (d' : ℝ) :
    q4kRead id (fun _ _ => a) d' (bigM fun _ _ => a) j i = a := by
  have ho : ∀ k, subOff (fun _ _ => a) k = -a := fun k => by
    unfold subOff; rw [subLo_const, max_eq_left (fmin_pos.trans ha).le]
  have h2 : bigM (fun _ _ => a) * off6 (fun _ _ => a) j = -a := by
    rw [← ho j]; exact sixBits_top (by rw [ho]; exact ha) (fun k => by rw [ho, ho])
  unfold q4kRead
  rw [h2, quantOne_bottom (by ring)]; push_cast; ring

/-- **A block of one positive number is lost.** Whatever the number is, from `0.0009` on the code
gives back fifteen times `6.1e-5`: `1.0` and `1000.0` both come back as `0.000915`. -/
theorem q4k_positive_lost {a : ℝ} (ha : 15 * fmin ≤ a) (j : Fin 8) (i : Fin 32) (m' : ℝ) :
    q4kRead id (fun _ _ => a) (bigD id fun _ _ => a) m' j i = 0.000915 := by
  have h0 : 0 ≤ a := le_trans (by linarith [fmin_pos]) ha
  have ho : off6 (fun _ _ => a) j = 0 := by
    unfold off6 subOff; rw [subLo_const, max_eq_right (by linarith)]; exact sixBits_zero _
  obtain ⟨h1, h2, h3⟩ := q4kStep_const a j
  have hq : quantOne a (bigM (fun _ _ => a) * off6 (fun _ _ => a) j) fmin = 15 := by
    unfold quantOne level
    rw [if_pos (by unfold fmin; norm_num), ho, Int.cast_zero, mul_zero, add_zero]
    have : 15 ≤ rround (a / fmin) := le_rround (by
      rw [le_div_iff₀ fmin_pos]; push_cast; exact ha)
    omega
  unfold q4kRead
  rw [h1, hq, h2, h3, ho]; unfold fmin; norm_num

/-- With ggml's rule the same block comes back as it was. -/
theorem q4k_positive_kept_from_zero {a : ℝ} (ha : 15 * fmin < a) (j : Fin 8) (i : Fin 32)
    (m' : ℝ) : q4kRead (min · 0) (fun _ _ => a) (bigD (min · 0) fun _ _ => a) m' j i = a := by
  have h0 : 0 < a := lt_trans (by linarith [fmin_pos]) ha
  have hs : ∀ k, subScale (min · 0) (fun _ _ => a) k = a / 15 := fun k => by
    unfold subScale
    rw [subLo_const, subHi_const]; simp only [min_eq_right h0.le, sub_zero]
    rw [if_pos (by linarith [fmin_pos])]
  have ho : off6 (fun _ _ => a) j = 0 := by
    unfold off6 subOff; rw [subLo_const, max_eq_right (by linarith)]; exact sixBits_zero _
  have h1 : q4kStep (min · 0) (fun _ _ => a) j = a / 15 := by
    rw [← hs j]; exact sixBits_top (by rw [hs]; linarith) (fun k => by rw [hs, hs])
  have hq : quantOne a (bigM (fun _ _ => a) * off6 (fun _ _ => a) j) (a / 15) = 15 :=
    quantOne_top (lt_trans (by unfold fmin; norm_num) (by linarith : fmin < a / 15))
      (by rw [ho, Int.cast_zero]; ring)
  unfold q4kRead
  rw [h1, hq, ho]
  change q4kStep (min · 0) (fun _ _ => a) j * _ - _ = _
  rw [h1]; push_cast; ring

/-- **Small differences are lost.** If every part spans less than `4.6e-4`, all numbers of a part
come back as the same number: the common step never goes below `6.1e-5`. -/
theorem q4k_small_range_flat {x : Fin 8 → Fin 32 → ℝ} (h : ∀ k, subScale id x k < fmin / 2)
    (d' m' : ℝ) (j : Fin 8) (i i' : Fin 32) :
    q4kRead id x d' m' j i = q4kRead id x d' m' j i' := by
  have hp := fmin_pos
  have hd : bigD id x = fmin := by
    unfold bigD gridStep
    rw [if_neg (not_lt.2 ((Finset.fold_max_le _).2 ⟨hp.le, fun k _ => by linarith [h k]⟩))]
  have h6 : scale6 id x j = 0 := by
    have hn := (subScale_pos id x j).le
    have h1 : rround (subScale id x j / fmin) = 0 := by
      unfold rround
      rw [if_pos (div_nonneg hn hp.le), Int.floor_eq_iff]
      have : subScale id x j / fmin < 1 / 2 := by rw [div_lt_iff₀ hp]; linarith [h j]
      have := div_nonneg hn hp.le
      constructor <;> push_cast <;> linarith
    unfold scale6 sixBits level; rw [hd, h1]; rfl
  unfold q4kRead; rw [h6]; push_cast; ring

/-- The conditions of `q4k_ends_exact` with numbers: every part holds `-1` and `0.5`, the others lie
between; the scale is `0.1`, the offset `1`. -/
example : let x : Fin 8 → Fin 32 → ℝ := fun _ i => if i = 0 then -1 else if i = 1 then 0.5 else 0
    q4kRead id x (bigD id x) (bigM x) 3 0 = -1 ∧ q4kRead id x (bigD id x) (bigM x) 3 1 = 0.5 := by
  intro x
  have hlo : ∀ j, subLo x j = -1 := fun j => by
    apply le_antisymm (Finset.inf'_le_of_le _ (Finset.mem_univ 0) (by simp [x]))
    refine Finset.le_inf' _ _ fun i _ => ?_
    simp only [x]; split_ifs <;> norm_num
  have hhi : ∀ j, subHi x j = 0.5 := fun j => by
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun i _ => ?_
      simp only [x]; split_ifs <;> norm_num
    · exact Finset.le_sup'_of_le _ (Finset.mem_univ 1) (by simp [x])
  have hs : ∀ j, subScale id x j = 0.1 := fun j => by
    unfold subScale; rw [hlo, hhi]; unfold fmin; norm_num
  have ho : ∀ j, subOff x j = 1 := fun j => by
    unfold subOff; rw [hlo, neg_neg]; exact max_eq_left (by norm_num)
  have H := fun i hi => q4k_ends_exact (x := x) (j := 3) (by rw [hs]; unfold fmin; norm_num)
    (fun k => by rw [hs, hs]) (by rw [ho]; unfold fmin; norm_num) (fun k => by rw [ho, ho])
    (i := i) hi
  exact ⟨by rw [H 0 (Or.inl (by rw [hlo]; simp [x]))]; simp [x],
    by rw [H 1 (Or.inr (by rw [hhi]; simp [x]))]; simp [x]⟩

/-- `q4k_small_range_flat` with numbers: a block of `0.0002` and `-0.0002` comes back all equal. -/
example (d' m' : ℝ) : let x : Fin 8 → Fin 32 → ℝ := fun _ i => if i = 0 then 0.0002 else -0.0002
    q4kRead id x d' m' 0 0 = q4kRead id x d' m' 0 1 := by
  intro x
  refine q4k_small_range_flat (fun j => ?_) d' m' 0 0 1
  have hlo : -0.0002 ≤ subLo x j := Finset.le_inf' _ _ fun i _ => by
    simp only [x]; split_ifs <;> norm_num
  have hhi : subHi x j ≤ 0.0002 := Finset.sup'_le _ _ fun i _ => by
    simp only [x]; split_ifs <;> norm_num
  have h0 : fmin < subHi x j - subLo x j := by
    have h1 : (0.0002 : ℝ) ≤ subHi x j :=
      Finset.le_sup'_of_le _ (Finset.mem_univ 0) (by simp [x])
    have h2 : subLo x j ≤ -0.0002 := Finset.inf'_le_of_le _ (Finset.mem_univ 1) (by simp [x])
    unfold fmin; linarith
  unfold subScale; simp only [id]; rw [if_pos h0]; unfold fmin; linarith

end ProvableContracts.Formats
