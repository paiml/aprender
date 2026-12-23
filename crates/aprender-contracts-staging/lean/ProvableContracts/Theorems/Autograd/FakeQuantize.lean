import ProvableContracts.Theorems.Autograd.ElementwiseMap
import ProvableContracts.Theorems.Autograd.Linear
import Mathlib.Data.Real.Archimedean
import Mathlib.Topology.Order.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! # Backward step for `FakeQuantize` (Straight-Through Estimator)
Models `FakeQuantize::forward` (`crates/aprender-core/src/nn/quantization.rs`) and
`StraightThroughBackward` over `ℝ` (`s > 0`, `qmin ≤ 0 ≤ qmax`) with Rust `f32::round` (ties
away from zero). `steBwd` is `RightBackward` for `steSurrogate`, not for `fqForward`. -/

namespace ProvableContracts.Autograd
/-- Rust `f32::round` (nearest, ties away from zero) in `FakeQuantize::forward`. -/
noncomputable def rustRound (v : ℝ) : ℤ := if 0 ≤ v then ⌊v + 1 / 2⌋ else -⌊-v + 1 / 2⌋
/-- `FakeQuantize::forward` (`nn/quantization.rs`): clamped round-dequantize `(q - z) * s`. -/
noncomputable def fqForward {ι : Type*} (s z : ℝ) (qmin qmax : ℤ) (x : ι → ℝ) : ι → ℝ :=
  fun i => (((min (max (rustRound (x i / s + z)) qmin) qmax : ℤ) : ℝ) - z) * s
/-- `StraightThroughBackward` (`nn/quantization.rs`): `g i` if rounded value ∈ `[qmin, qmax]`. -/
noncomputable def steBwd {ι : Type*} (s z : ℝ) (qmin qmax : ℤ) (x g : ι → ℝ) : ι → ℝ :=
  fun i => if qmin ≤ rustRound (x i / s + z) ∧ rustRound (x i / s + z) ≤ qmax then g i else 0
/-- For `qmin ≤ 0 ≤ qmax`, `rustRound v ∈ [qmin, qmax]` iff `v ∈ (qmin - 1/2, qmax + 1/2)`. -/
theorem rustRound_inside_iff {qmin qmax : ℤ} (hmin : qmin ≤ 0) (hmax : 0 ≤ qmax) (v : ℝ) :
    (qmin ≤ rustRound v ∧ rustRound v ≤ qmax) ↔
      ((qmin : ℝ) - 1 / 2 < v ∧ v < (qmax : ℝ) + 1 / 2) := by
  have fl (a : ℝ) (n : ℤ) : ⌊a⌋ ≤ n ↔ a < (n : ℝ) + 1 :=
    ⟨fun h => by have : (⌊a⌋ : ℝ) ≤ n := Int.cast_le.mpr h; linarith [Int.lt_floor_add_one a],
    fun h => by
      have hlt : (⌊a⌋ : ℝ) < ((n + 1 : ℤ) : ℝ) := by
        rw [Int.cast_add, Int.cast_one]; linarith [Int.floor_le a]
      have := Int.cast_lt.mp hlt; omega⟩
  have fl_nn (a : ℝ) (ha : 0 ≤ a) : 0 ≤ ⌊a⌋ := by
    by_contra h; have c := (fl a (-1)).mp (by omega)
    rw [Int.cast_neg, Int.cast_one] at c; linarith
  have hminR : (qmin : ℝ) ≤ 0 := by rw [← Int.cast_zero]; exact Int.cast_le.mpr hmin
  have hmaxR : (0 : ℝ) ≤ qmax := by rw [← Int.cast_zero]; exact Int.cast_le.mpr hmax
  unfold rustRound; by_cases hv : 0 ≤ v
  · rw [if_pos hv]; have hnn := fl_nn (v + 1 / 2) (by linarith); have hq := fl (v + 1 / 2) qmax
    exact ⟨fun ⟨_, h⟩ => ⟨by linarith, by linarith [hq.mp h]⟩,
      fun ⟨_, h⟩ => ⟨by omega, hq.mpr (by linarith)⟩⟩
  · rw [if_neg hv]; have hneg := not_le.mp hv; have hnn := fl_nn (-v + 1 / 2) (by linarith)
    have hq := fl (-v + 1 / 2) (-qmin); rw [Int.cast_neg] at hq
    exact ⟨fun ⟨h, _⟩ => ⟨by linarith [hq.mp (by omega)], by linarith⟩,
      fun ⟨h, _⟩ => ⟨by have := hq.mpr (by linarith); omega, by omega⟩⟩
example : ((-127 : ℤ) ≤ rustRound (127 : ℝ) ∧ rustRound (127 : ℝ) ≤ 127) ↔
    (((-127 : ℤ) : ℝ) - 1 / 2 < (127 : ℝ) ∧ (127 : ℝ) < ((127 : ℤ) : ℝ) + 1 / 2) :=
  rustRound_inside_iff (qmin := -127) (qmax := 127) (by omega) (by omega) (127 : ℝ)
/-- Surrogate for `FakeQuantize::forward`: clamp `x/s+z` to `[qmin-1/2, qmax+1/2]` (no round). -/
noncomputable def steSurrogate {ι : Type*} (s z : ℝ) (qmin qmax : ℤ) (x : ι → ℝ) : ι → ℝ :=
  fun i => (min (max (x i / s + z) ((qmin : ℝ) - 1 / 2)) ((qmax : ℝ) + 1 / 2) - z) * s
/-- Off endpoints, `steBwd` is `RightBackward` for `steSurrogate` (`FakeQuantize::forward`). -/
theorem steBwd_rightBackward_surrogate {ι : Type*} [Fintype ι] {s z : ℝ} {qmin qmax : ℤ}
    (hs : 0 < s) (hmin : qmin ≤ 0) (hmax : 0 ≤ qmax) (x : ι → ℝ)
    (hlo : ∀ i, x i / s + z ≠ (qmin : ℝ) - 1 / 2)
    (hhi : ∀ i, x i / s + z ≠ (qmax : ℝ) + 1 / 2) :
    RightBackward (steSurrogate s z qmin qmax) (steBwd s z qmin qmax x) x := by
  let lo : ℝ := (qmin : ℝ) - 1 / 2; let hi : ℝ := (qmax : ℝ) + 1 / 2
  let φ : ℝ → ℝ := fun t => (min (max (t / s + z) lo) hi - z) * s
  let d (t : ℝ) : ℝ := if qmin ≤ rustRound (t / s + z) ∧ rustRound (t / s + z) ≤ qmax then 1 else 0
  have hlohi : lo < hi := by
    have : (qmin : ℝ) ≤ qmax := Int.cast_le.mpr (hmin.trans hmax); dsimp only [lo, hi]; linarith
  have lt_iff (a b : ℝ) : a / s + z < b ↔ a < (b - z) * s := by
    rw [← div_lt_iff₀ hs]; exact ⟨fun h => by linarith, fun h => by linarith⟩
  have gt_iff (a b : ℝ) : b < a / s + z ↔ (b - z) * s < a := by
    rw [← lt_div_iff₀ hs]; exact ⟨fun h => by linarith, fun h => by linarith⟩
  have hderiv : ∀ i, HasDerivAt φ (d (x i)) (x i) := fun i => by
    have hiff := rustRound_inside_iff hmin hmax (x i / s + z)
    rcases lt_or_gt_of_ne (hlo i) with hlt | hgt
    · rw [show d (x i) = 0 from if_neg fun h => not_lt.mpr hlt.le (hiff.mp h).1]
      refine (hasDerivAt_const (x i) ((lo - z) * s)).congr_of_eventuallyEq
        (Filter.eventually_of_mem (Iio_mem_nhds ((lt_iff (x i) lo).mp hlt)) fun t ht => ?_)
      dsimp only [φ]; rw [max_eq_right ((lt_iff t lo).mpr ht).le, min_eq_left hlohi.le]
    · rcases lt_or_gt_of_ne (hhi i) with hlt' | hgt'
      · rw [show d (x i) = 1 from if_pos (hiff.mpr ⟨hgt, hlt'⟩)]
        refine (hasDerivAt_id (x i)).congr_of_eventuallyEq (Filter.eventually_of_mem
          (Ioo_mem_nhds ((gt_iff (x i) lo).mp hgt) ((lt_iff (x i) hi).mp hlt')) fun t ht => ?_)
        dsimp only [φ]; rw [max_eq_left ((gt_iff t lo).mpr ht.1).le,
          min_eq_left ((lt_iff t hi).mpr ht.2).le, add_sub_cancel_right, div_mul_cancel₀ t
          hs.ne']; rfl
      · rw [show d (x i) = 0 from if_neg fun h => not_lt.mpr hgt'.le (hiff.mp h).2]
        refine (hasDerivAt_const (x i) ((hi - z) * s)).congr_of_eventuallyEq
          (Filter.eventually_of_mem (Ioi_mem_nhds ((gt_iff (x i) hi).mp hgt')) fun t ht => ?_)
        have ht' := (gt_iff t hi).mpr ht
        dsimp only [φ]; rw [max_eq_left (hlohi.trans ht').le, min_eq_right ht'.le]
  have hbwd : (fun (g : ι → ℝ) i => g i * d (x i)) = steBwd s z qmin qmax x := by
    funext g i; dsimp only [d, steBwd]
    by_cases h : qmin ≤ rustRound (x i / s + z) ∧ rustRound (x i / s + z) ≤ qmax
    · rw [if_pos h, if_pos h, mul_one]
    · rw [if_neg h, if_neg h, mul_zero]
  rw [← hbwd]; exact rightBackward_elementwise φ d x hderiv
example : RightBackward (steSurrogate (1 / 2) 10 0 255 (ι := Fin 1))
    (steBwd (1 / 2) 10 0 255 (fun _ => 1)) (fun _ => 1) :=
  steBwd_rightBackward_surrogate (s := 1 / 2) (z := 10) (qmin := 0) (qmax := 255) (by norm_num)
    (by omega) (by omega) (fun _ : Fin 1 => (1 : ℝ)) (fun _ => by norm_num) (fun _ => by norm_num)

/-- `steBwd` at `x = 0`, `g = 1` on `[-127, 127]` equals `1` (`FakeQuantize::forward`). -/
private lemma steBwd0 : steBwd 1 0 (-127) 127 (fun _ : Fin 1 => (0 : ℝ)) (fun _ => 1) 0 = 1 :=
  if_pos ((rustRound_inside_iff (qmin := -127) (qmax := 127) (by omega) (by omega) _).mpr
    ⟨by norm_num, by norm_num⟩)
/-- `steBwd` is not the derivative of `FakeQuantize::forward` (`fqForward` is `0` near `0`). -/
theorem steBwd_not_derivative_of_forward :
    ¬ RightBackward (fqForward 1 0 (-127) 127 (ι := Fin 1))
      (steBwd 1 0 (-127) 127 (fun _ => 0)) (fun _ => 0) := by
  intro hste
  have hderiv : ∀ _ : Fin 1, HasDerivAt
      (fun t => (((min (max (rustRound (t / 1 + 0)) (-127)) 127 : ℤ) : ℝ) - 0) * 1) 0 0 :=
    fun _ => (hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Ioo_mem_nhds (by norm_num : (-1 / 2 : ℝ) < 0)
        (by norm_num : (0 : ℝ) < 1 / 2)) fun t ht => by
        have h0 := (rustRound_inside_iff (qmin := 0) (qmax := 0) le_rfl le_rfl (t / 1 + 0)).mpr
          ⟨by rw [Int.cast_zero]; linarith [ht.1], by rw [Int.cast_zero]; linarith [ht.2]⟩
        beta_reduce
        rw [le_antisymm h0.2 h0.1, (by decide : min (max (0 : ℤ) (-127)) 127 = 0),
          Int.cast_zero]; norm_num)
  have hzero := rightBackward_elementwise _ (fun _ => 0) (fun _ : Fin 1 => (0 : ℝ)) hderiv
  have heq := rightBackward_unique hste hzero (fun _ => 1) 0
  rw [steBwd0] at heq; norm_num at heq
/-- Zero backward fails `RightBackward` for `steSurrogate` (`FakeQuantize::forward`). -/
theorem steBwd_zero_wrong :
    ¬ RightBackward (steSurrogate 1 0 (-127) 127 (ι := Fin 1)) (fun _ _ => 0) (fun _ => 0) := by
  intro hzero
  have hok := steBwd_rightBackward_surrogate (s := 1) (z := 0) (qmin := -127) (qmax := 127)
    (by norm_num) (by omega) (by omega) (fun _ : Fin 1 => (0 : ℝ))
    (fun _ => by norm_num) (fun _ => by norm_num)
  have heq := rightBackward_unique hok hzero (fun _ => 1) 0
  rw [steBwd0] at heq; norm_num at heq
/-- At `x = 200`, `g ↦ g` fails `RightBackward` for `steSurrogate` (`FakeQuantize::forward`). -/
theorem ste_identity_wrong :
    ¬ RightBackward (steSurrogate 1 0 (-127) 127 (ι := Fin 1)) (fun g => g) (fun _ => 200) := by
  intro hid
  have hok := steBwd_rightBackward_surrogate (s := 1) (z := 0) (qmin := -127) (qmax := 127)
    (by norm_num) (by omega) (by omega) (fun _ : Fin 1 => (200 : ℝ))
    (fun _ => by norm_num) (fun _ => by norm_num)
  have heq := rightBackward_unique hok hid (fun _ => 1) 0; dsimp only [steBwd] at heq
  have hout : ¬ ((-127 : ℤ) ≤ rustRound ((200 : ℝ) / 1 + 0) ∧
      rustRound ((200 : ℝ) / 1 + 0) ≤ 127) := fun h => by
    have := ((rustRound_inside_iff (qmin := -127) (qmax := 127) (by omega) (by omega) _).mp h).2
    norm_num at this
  rw [if_neg hout] at heq; norm_num at heq
end ProvableContracts.Autograd
