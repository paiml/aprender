import Mathlib.Algebra.Order.Round
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Rounding a weight after clamping it

The K-quant encoders (`crates/aprender-quant/src/quantize.rs`) turn `x`, a weight divided by its
scale, into an integer level. `round_level` clamps `x` to the range of levels first. Then it takes
the size `|x|`, adds and takes away `2^23`, which leaves one of the nearest whole numbers, and steps
up if that number lies one half below. The sign comes back at the end.

`clamp_then_round` proves that this is `x.round().clamp(lo, hi)`, where `round` is Rust's: nearest,
halves away from zero. It holds for every way to pick a nearest number, so also for the rounding to
even numbers that a float addition does. Without the step up it is wrong (`step_is_needed`), and so
is adding one half and cutting off (`add_half_wrong_below_zero`).
-/

namespace ProvableContracts.Quantization.ClampThenRound

/-- `f32::round`: nearest integer, halves away from zero. -/
noncomputable def roundAway (x : ℝ) : ℤ := if 0 ≤ x then ⌊x + 1 / 2⌋ else -⌊-x + 1 / 2⌋

/-- `near` picks a nearest whole number for every size, either one if two are equally near. This is
what `(size + 2^23) - 2^23` does to a size up to 4096. -/
def Nearest (near : ℝ → ℤ) : Prop := ∀ y : ℝ, 0 ≤ y → |y - near y| ≤ 1 / 2

/-- The size rounded: a nearest whole number, one more if it lies one half below. -/
noncomputable def whole (near : ℝ → ℤ) (y : ℝ) : ℤ :=
  near y + if 1 / 2 ≤ y - near y then 1 else 0

/-- `round_level` after the clamp: round the size, give it the sign of `x`. -/
noncomputable def level (near : ℝ → ℤ) (x : ℝ) : ℤ :=
  if 0 ≤ x then whole near |x| else -whole near |x|

/-- `max(lo)`, then `min(hi)`. -/
noncomputable def clampReal (lo hi : ℤ) (x : ℝ) : ℝ := min (max x lo) hi

def clampInt (lo hi n : ℤ) : ℤ := min (max n lo) hi

/-- A nearest whole number, one more if it lies one half below, is the size rounded half up. -/
theorem whole_eq {near : ℝ → ℤ} (h : Nearest near) {y : ℝ} (hy : 0 ≤ y) :
    whole near y = ⌊y + 1 / 2⌋ := by
  obtain ⟨h1, h2⟩ := abs_le.mp (h y hy)
  symm
  unfold whole
  split_ifs with hs <;> rw [Int.floor_eq_iff] <;> push_cast <;> constructor <;> linarith

-- Status: proved
/-- **Nearest and step is `f32::round`.** For every real `x`, of either sign. -/
theorem level_eq_roundAway {near : ℝ → ℤ} (h : Nearest near) (x : ℝ) :
    level near x = roundAway x := by
  unfold level roundAway
  rw [whole_eq h (abs_nonneg x)]
  split_ifs with hx
  · rw [abs_of_nonneg hx]
  · rw [abs_of_neg (not_le.mp hx)]

theorem roundAway_mono {x y : ℝ} (h : x ≤ y) : roundAway x ≤ roundAway y := by
  unfold roundAway
  split_ifs with hx hy hy
  · exact Int.floor_mono (by linarith)
  · exact absurd (le_trans hx h) hy
  · have h1 : 0 ≤ ⌊-x + 1 / 2⌋ := Int.floor_nonneg.mpr (by linarith [not_le.mp hx])
    have h2 : 0 ≤ ⌊y + 1 / 2⌋ := Int.floor_nonneg.mpr (by linarith)
    omega
  · exact neg_le_neg (Int.floor_mono (by linarith))

theorem roundAway_int (n : ℤ) : roundAway n = n := by
  have h : ⌊(1 / 2 : ℝ)⌋ = 0 := by rw [Int.floor_eq_iff]; norm_num
  unfold roundAway
  split_ifs
  · rw [Int.floor_intCast_add, h, add_zero]
  · rw [show -(n : ℝ) + 1 / 2 = ((-n : ℤ) : ℝ) + 1 / 2 by push_cast; ring,
      Int.floor_intCast_add, h, add_zero, neg_neg]

-- Status: proved
/-- **The order of the two steps does not matter.** Clamping to the levels `lo … hi` and rounding
after gives what rounding first and clamping after gives. `Q4_K` uses `0 … 15`, `Q5_K` `0 … 31` and
`Q6_K` `-32 … 31`. -/
theorem clamp_then_round {near : ℝ → ℤ} (h : Nearest near) (lo hi : ℤ) (x : ℝ) :
    level near (clampReal lo hi x) = clampInt lo hi (roundAway x) := by
  have hmono : Monotone roundAway := fun _ _ hle => roundAway_mono hle
  rw [level_eq_roundAway h, clampReal, clampInt, hmono.map_min, hmono.map_max, roundAway_int,
    roundAway_int]

-- Status: proved
/-- The level is inside the range, so storing it in 4, 5 or 6 bits loses nothing. -/
theorem level_mem {near : ℝ → ℤ} (h : Nearest near) {lo hi : ℤ} (hle : lo ≤ hi) (x : ℝ) :
    lo ≤ level near (clampReal lo hi x) ∧ level near (clampReal lo hi x) ≤ hi := by
  rw [clamp_then_round h]
  unfold clampInt
  omega

/-- `level_byte`: the bits of the float `2^23 + n` are `0x4B000000 + n`, and their last byte is
`n`. -/
theorem last_byte {n : ℕ} (h : n < 256) : (0x4B000000 + n) % 256 = n := by omega

/-- There is such a choice, for example the nearest number with halves up. -/
theorem nearest_round : Nearest round := fun y _ => abs_sub_round y

/-- **The step up is needed.** With halves down, a nearest number of `2.5` is `2`, but `f32::round`
gives `3`. -/
theorem step_is_needed :
    Nearest (fun y => ⌈y - 1 / 2⌉) ∧ ⌈(2.5 - 1 / 2 : ℝ)⌉ = 2 ∧ roundAway 2.5 = 3 := by
  refine ⟨fun y _ => ?_, ?_, ?_⟩
  · have h1 := Int.le_ceil (y - 1 / 2)
    have h2 := Int.ceil_lt_add_one (y - 1 / 2)
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · rw [Int.ceil_eq_iff]; norm_num
  · rw [roundAway, if_pos (by norm_num), Int.floor_eq_iff]; norm_num

/-- "Add one half and cut off" is wrong below zero: `-1.2 + 0.5 = -0.7` is cut to `0`. -/
theorem add_half_wrong_below_zero : ⌈(-1.2 + 1 / 2 : ℝ)⌉ = 0 ∧ roundAway (-1.2) = -1 := by
  have h : ⌊(-(-1.2) + 1 / 2 : ℝ)⌋ = 1 := by rw [Int.floor_eq_iff]; norm_num
  constructor
  · rw [Int.ceil_eq_iff]; norm_num
  · rw [roundAway, if_neg (by norm_num), h]

end ProvableContracts.Quantization.ClampThenRound
