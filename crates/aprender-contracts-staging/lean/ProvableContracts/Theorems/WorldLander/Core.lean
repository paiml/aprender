/-!
The real craft's rules, and eight laws that hold for every play. It gets lighter as it burns, so its push grows.
The same proof as `Lander.lean`, with a push table of eight rows. Core Lean 4 only, no Mathlib.
A script made this copy from `Lander.lean` and the push table in `src/lander.rs`.
`Replay.lean` checks the copy against the Rust.
-/
namespace ProvableContracts.Theorems.WorldLander

def M : Int := 4096
def G : Int := 7
def FUEL : Int := 420

inductive Phase | flying | landed | crashed
  deriving DecidableEq, Repr

structure State where
  (t x y vx vy tilt fuel : Int)
  phase : Phase
  deriving DecidableEq, Repr

structure Input where
  burn : Bool
  turn : Int
  deriving Repr

def clamp (v lo hi : Int) : Int := if v < lo then lo else if hi < v then hi else v

def side0 (a : Int) : Int := if a = -6 then -14 else if a = -5 then -14 else if a = -4 then -13 else if a = -3 then -10 else if a = -2 then -7 else if a = -1 then -4 else if a = 0 then 0 else if a = 1 then 4 else if a = 2 then 7 else if a = 3 then 10 else if a = 4 then 13 else if a = 5 then 14 else if a = 6 then 14 else 0
def side1 (a : Int) : Int := if a = -6 then -15 else if a = -5 then -15 else if a = -4 then -13 else if a = -3 then -11 else if a = -2 then -8 else if a = -1 then -4 else if a = 0 then 0 else if a = 1 then 4 else if a = 2 then 8 else if a = 3 then 11 else if a = 4 then 13 else if a = 5 then 15 else if a = 6 then 15 else 0
def side2 (a : Int) : Int := if a = -6 then -17 else if a = -5 then -16 else if a = -4 then -14 else if a = -3 then -12 else if a = -2 then -8 else if a = -1 then -4 else if a = 0 then 0 else if a = 1 then 4 else if a = 2 then 8 else if a = 3 then 12 else if a = 4 then 14 else if a = 5 then 16 else if a = 6 then 17 else 0
def side3 (a : Int) : Int := if a = -6 then -18 else if a = -5 then -17 else if a = -4 then -16 else if a = -3 then -13 else if a = -2 then -9 else if a = -1 then -5 else if a = 0 then 0 else if a = 1 then 5 else if a = 2 then 9 else if a = 3 then 13 else if a = 4 then 16 else if a = 5 then 17 else if a = 6 then 18 else 0
def side4 (a : Int) : Int := if a = -6 then -19 else if a = -5 then -19 else if a = -4 then -17 else if a = -3 then -14 else if a = -2 then -10 else if a = -1 then -5 else if a = 0 then 0 else if a = 1 then 5 else if a = 2 then 10 else if a = 3 then 14 else if a = 4 then 17 else if a = 5 then 19 else if a = 6 then 19 else 0
def side5 (a : Int) : Int := if a = -6 then -21 else if a = -5 then -21 else if a = -4 then -18 else if a = -3 then -15 else if a = -2 then -11 else if a = -1 then -6 else if a = 0 then 0 else if a = 1 then 6 else if a = 2 then 11 else if a = 3 then 15 else if a = 4 then 18 else if a = 5 then 21 else if a = 6 then 21 else 0
def side6 (a : Int) : Int := if a = -6 then -24 else if a = -5 then -23 else if a = -4 then -20 else if a = -3 then -17 else if a = -2 then -12 else if a = -1 then -6 else if a = 0 then 0 else if a = 1 then 6 else if a = 2 then 12 else if a = 3 then 17 else if a = 4 then 20 else if a = 5 then 23 else if a = 6 then 24 else 0
def side7 (a : Int) : Int := if a = -6 then -26 else if a = -5 then -25 else if a = -4 then -23 else if a = -3 then -19 else if a = -2 then -13 else if a = -1 then -7 else if a = 0 then 0 else if a = 1 then 7 else if a = 2 then 13 else if a = 3 then 19 else if a = 4 then 23 else if a = 5 then 25 else if a = 6 then 26 else 0
/-- Sideways push by row and tilt. -/
def side (r : Nat) (a : Int) : Int := if r = 0 then side0 a else if r = 1 then side1 a else if r = 2 then side2 a else if r = 3 then side3 a else if r = 4 then side4 a else if r = 5 then side5 a else if r = 6 then side6 a else side7 a

def up0 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 4 else if a = -4 then 7 else if a = -3 then 10 else if a = -2 then 13 else if a = -1 then 14 else if a = 0 then 14 else if a = 1 then 14 else if a = 2 then 13 else if a = 3 then 10 else if a = 4 then 7 else if a = 5 then 4 else if a = 6 then 0 else 0
def up1 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 4 else if a = -4 then 8 else if a = -3 then 11 else if a = -2 then 13 else if a = -1 then 15 else if a = 0 then 15 else if a = 1 then 15 else if a = 2 then 13 else if a = 3 then 11 else if a = 4 then 8 else if a = 5 then 4 else if a = 6 then 0 else 0
def up2 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 4 else if a = -4 then 8 else if a = -3 then 12 else if a = -2 then 14 else if a = -1 then 16 else if a = 0 then 17 else if a = 1 then 16 else if a = 2 then 14 else if a = 3 then 12 else if a = 4 then 8 else if a = 5 then 4 else if a = 6 then 0 else 0
def up3 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 5 else if a = -4 then 9 else if a = -3 then 13 else if a = -2 then 16 else if a = -1 then 17 else if a = 0 then 18 else if a = 1 then 17 else if a = 2 then 16 else if a = 3 then 13 else if a = 4 then 9 else if a = 5 then 5 else if a = 6 then 0 else 0
def up4 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 5 else if a = -4 then 10 else if a = -3 then 14 else if a = -2 then 17 else if a = -1 then 19 else if a = 0 then 19 else if a = 1 then 19 else if a = 2 then 17 else if a = 3 then 14 else if a = 4 then 10 else if a = 5 then 5 else if a = 6 then 0 else 0
def up5 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 6 else if a = -4 then 11 else if a = -3 then 15 else if a = -2 then 18 else if a = -1 then 21 else if a = 0 then 21 else if a = 1 then 21 else if a = 2 then 18 else if a = 3 then 15 else if a = 4 then 11 else if a = 5 then 6 else if a = 6 then 0 else 0
def up6 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 6 else if a = -4 then 12 else if a = -3 then 17 else if a = -2 then 20 else if a = -1 then 23 else if a = 0 then 24 else if a = 1 then 23 else if a = 2 then 20 else if a = 3 then 17 else if a = 4 then 12 else if a = 5 then 6 else if a = 6 then 0 else 0
def up7 (a : Int) : Int := if a = -6 then 0 else if a = -5 then 7 else if a = -4 then 13 else if a = -3 then 19 else if a = -2 then 23 else if a = -1 then 25 else if a = 0 then 26 else if a = 1 then 25 else if a = 2 then 23 else if a = 3 then 19 else if a = 4 then 13 else if a = 5 then 7 else if a = 6 then 0 else 0
/-- Upward push by row and tilt. -/
def up (r : Nat) (a : Int) : Int := if r = 0 then up0 a else if r = 1 then up1 a else if r = 2 then up2 a else if r = 3 then up3 a else if r = 4 then up4 a else if r = 5 then up5 a else if r = 6 then up6 a else up7 a

/-- Which row of the push table: the lighter the craft, the later the row. -/
def row (fuel : Int) : Nat := if 368 ≤ fuel then 0 else if 316 ≤ fuel then 1 else if 263 ≤ fuel then 2 else if 211 ≤ fuel then 3 else if 158 ≤ fuel then 4 else if 106 ≤ fuel then 5 else if 53 ≤ fuel then 6 else 7

def start (k : Fin 64) : State := ⟨0, (20 + k.val) * M, 150 * M, 160 - 2 * k.val, 0, 0, FUEL, .flying⟩

abbrev Safe (x vx vy tilt : Int) : Prop :=
  -240 ≤ vy ∧ -120 ≤ vx ∧ vx ≤ 120 ∧ tilt = 0 ∧ 112 * M ≤ x ∧ x ≤ 136 * M

/-- The only way the world changes. -/
def step (s : State) (i : Input) : State :=
  if s.phase = .flying then
    let tilt := clamp (s.tilt + clamp i.turn (-1) 1) (-6) 6
    let b : Int := if i.burn = true ∧ 0 < s.fuel then 1 else 0
    let vx := s.vx + b * side (row s.fuel) tilt
    let vy := s.vy + b * up (row s.fuel) tilt - G
    let x := s.x + vx
    let y := s.y + vy
    if 0 < y then ⟨s.t + 1, x, y, vx, vy, tilt, s.fuel - b, .flying⟩
    else ⟨s.t + 1, x, 0, vx, vy, tilt, s.fuel - b, if Safe x vx vy tilt then .landed else .crashed⟩
  else s

/-- A play is a start and any list of inputs. -/
def play (k : Fin 64) (is : List Input) : State := is.foldl step (start k)

/-- 1 + 2 + ... + n -/
def tri : Nat → Int
  | 0 => 0
  | n + 1 => tri n + (n + 1)

theorem side0_le (a : Int) : -26 ≤ side0 a ∧ side0 a ≤ 26 := by unfold side0; repeat' split <;> omega
theorem up0_le (a : Int) : 0 ≤ up0 a ∧ up0 a ≤ 26 := by unfold up0; repeat' split <;> omega
theorem side1_le (a : Int) : -26 ≤ side1 a ∧ side1 a ≤ 26 := by unfold side1; repeat' split <;> omega
theorem up1_le (a : Int) : 0 ≤ up1 a ∧ up1 a ≤ 26 := by unfold up1; repeat' split <;> omega
theorem side2_le (a : Int) : -26 ≤ side2 a ∧ side2 a ≤ 26 := by unfold side2; repeat' split <;> omega
theorem up2_le (a : Int) : 0 ≤ up2 a ∧ up2 a ≤ 26 := by unfold up2; repeat' split <;> omega
theorem side3_le (a : Int) : -26 ≤ side3 a ∧ side3 a ≤ 26 := by unfold side3; repeat' split <;> omega
theorem up3_le (a : Int) : 0 ≤ up3 a ∧ up3 a ≤ 26 := by unfold up3; repeat' split <;> omega
theorem side4_le (a : Int) : -26 ≤ side4 a ∧ side4 a ≤ 26 := by unfold side4; repeat' split <;> omega
theorem up4_le (a : Int) : 0 ≤ up4 a ∧ up4 a ≤ 26 := by unfold up4; repeat' split <;> omega
theorem side5_le (a : Int) : -26 ≤ side5 a ∧ side5 a ≤ 26 := by unfold side5; repeat' split <;> omega
theorem up5_le (a : Int) : 0 ≤ up5 a ∧ up5 a ≤ 26 := by unfold up5; repeat' split <;> omega
theorem side6_le (a : Int) : -26 ≤ side6 a ∧ side6 a ≤ 26 := by unfold side6; repeat' split <;> omega
theorem up6_le (a : Int) : 0 ≤ up6 a ∧ up6 a ≤ 26 := by unfold up6; repeat' split <;> omega
theorem side7_le (a : Int) : -26 ≤ side7 a ∧ side7 a ≤ 26 := by unfold side7; repeat' split <;> omega
theorem up7_le (a : Int) : 0 ≤ up7 a ∧ up7 a ≤ 26 := by unfold up7; repeat' split <;> omega
theorem side_le (r : Nat) (a : Int) : -26 ≤ side r a ∧ side r a ≤ 26 := by
  unfold side; repeat' split
  all_goals first | exact side0_le a | exact side1_le a | exact side2_le a | exact side3_le a | exact side4_le a | exact side5_le a | exact side6_le a | exact side7_le a
theorem up_le (r : Nat) (a : Int) : 0 ≤ up r a ∧ up r a ≤ 26 := by
  unfold up; repeat' split
  all_goals first | exact up0_le a | exact up1_le a | exact up2_le a | exact up3_le a | exact up4_le a | exact up5_le a | exact up6_le a | exact up7_le a
theorem clamp_in (v lo hi : Int) (h : lo ≤ hi) : lo ≤ clamp v lo hi ∧ clamp v lo hi ≤ hi := by unfold clamp; repeat' split <;> omega
theorem tri_pos (n : Nat) : 0 ≤ tri n := by induction n with | zero => simp [tri] | succ n ih => simp only [tri]; omega
theorem tri_closed (n : Nat) : 2 * tri n = (n : Int) * (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [tri, Int.mul_add, Int.add_mul, Int.natCast_add, Int.natCast_one, Int.mul_one, Int.one_mul] at *
    omega
theorem tri_end : tri 3175 = 5041900 := by have := tri_closed 3175; omega

/-- What is true after `n` inputs, whatever they were. -/
structure Inv (n : Nat) (s : State) : Prop where
  fuel : 0 ≤ s.fuel ∧ s.fuel ≤ FUEL
  clock : 0 ≤ s.t ∧ s.t ≤ 3175
  tilt : -6 ≤ s.tilt ∧ s.tilt ≤ 6
  room : -(11080 * s.t) ≤ s.x ∧ s.x ≤ 339968 + 11080 * s.t
  sky : 0 ≤ s.y ∧ s.y ≤ 614400 + 10920 * s.t
  push : -(26 * (FUEL - s.fuel)) - 160 ≤ s.vx ∧ s.vx ≤ 160 + 26 * (FUEL - s.fuel)
  lift : -(G * s.t) ≤ s.vy ∧ s.vy ≤ 26 * (FUEL - s.fuel) - G * s.t
  fly : s.phase = .flying → s.t = n ∧ 0 < s.y ∧ s.y ≤ 150 * M + 26 * FUEL * n - G * tri n
  over : s.phase ≠ .flying → s.y = 0
  earned : s.phase = .landed → Safe s.x s.vx s.vy s.tilt

theorem inv_start (k : Fin 64) : Inv 0 (start k) := by
  have := k.isLt
  constructor <;> simp [start, FUEL, G, M, tri] <;> omega

theorem inv_step (n : Nat) (s : State) (i : Input) (h : Inv n s) : Inv (n + 1) (step s i) := by
  obtain ⟨hf, ht, ha, hr, hy, hp, hl, hfly, hover, hearn⟩ := h
  unfold step
  by_cases hph : s.phase = .flying
  · obtain ⟨h1, h2, h3⟩ := hfly hph
    simp only [hph, if_true]
    have hc := clamp_in (s.tilt + clamp i.turn (-1) 1) (-6) 6 (by omega)
    generalize clamp (s.tilt + clamp i.turn (-1) 1) (-6) 6 = a at *
    have hs := side_le (row s.fuel) a
    have hu := up_le (row s.fuel) a
    generalize side (row s.fuel) a = sd at *
    generalize up (row s.fuel) a = ud at *
    have htri : tri (n + 1) = tri n + (n + 1) := rfl
    simp only [FUEL, G, M] at *
    have hlast : n ≠ 3175 := by
      intro hn; subst hn; rw [tri_end] at h3; omega
    by_cases hb : i.burn = true ∧ 0 < s.fuel
    · simp only [hb, and_self, if_true, Int.one_mul]
      split
      · constructor <;> simp [FUEL, G, M] <;> omega
      · constructor <;> simp [FUEL, G, M] <;> (try omega)
        all_goals first
          | (intros; simp only [Safe, M]; omega)
          | (intro hq; split at hq <;> simp at hq)
    · simp only [hb, if_false, Int.zero_mul, Int.add_zero, Int.sub_zero]
      split
      · constructor <;> simp [FUEL, G, M] <;> omega
      · constructor <;> simp [FUEL, G, M] <;> (try omega)
        all_goals first
          | (intros; simp only [Safe, M]; omega)
          | (intro hq; split at hq <;> simp at hq)
  · simp only [hph, if_false]
    exact ⟨hf, ht, ha, hr, hy, hp, hl, fun h => absurd h hph, hover, hearn⟩

theorem inv_fold (is : List Input) (n : Nat) (s : State) (h : Inv n s) : Inv (n + is.length) (is.foldl step s) := by
  induction is generalizing n s with
  | nil => simpa using h
  | cons i is ih =>
    have := ih (n + 1) (step s i) (inv_step n s i h)
    simpa [Nat.add_assoc, Nat.add_comm 1] using this

theorem inv_play (k : Fin 64) (is : List Input) : Inv is.length (play k is) := by
  have h := inv_fold is 0 (start k) (inv_start k)
  rw [Nat.zero_add] at h
  exact h

/-! ## The laws -/

/-- LAW 1. Fuel never goes below zero or above the tank, whatever you press. -/
theorem fuel_law (k : Fin 64) (is : List Input) : 0 ≤ (play k is).fuel ∧ (play k is).fuel ≤ 420 := (inv_play k is).fuel

/-- LAW 2. No free push. Speed is never more than the start, the burned fuel and gravity can pay for. -/
theorem no_free_push (k : Fin 64) (is : List Input) :
    let s := play k is
    s.vy ≤ 26 * (420 - s.fuel) - 7 * s.t ∧ s.vx ≤ 160 + 26 * (420 - s.fuel) ∧ -s.vx ≤ 160 + 26 * (420 - s.fuel) := by
  obtain ⟨_, _, _, _, _, hp, hl, _, _, _⟩ := inv_play k is
  simp only [FUEL, G] at hp hl
  refine ⟨?_, ?_, ?_⟩ <;> omega

theorem foldl_over (is : List Input) (s : State) (h : s.phase ≠ .flying) : is.foldl step s = s := by
  induction is with
  | nil => rfl
  | cons i is ih => simp [step, h, ih]

/-- LAW 3. Every game ends. No play lasts past 3,175 ticks, which is 105 seconds. -/
theorem every_game_ends (k : Fin 64) (is : List Input) (h : 3175 ≤ is.length) : (play k is).phase ≠ .flying := by
  intro hf
  have hi := inv_play k is
  obtain ⟨h1, h2, h3⟩ := hi.fly hf
  have hn : is.length = 3175 := by have := hi.clock.2; omega
  rw [hn, tri_end] at h3
  simp only [FUEL, G, M] at h3
  omega

/-- LAW 4. A landing is earned: slow, upright and on the pad. -/
theorem landing_is_earned (k : Fin 64) (is : List Input) (h : (play k is).phase = .landed) :
    let s := play k is
    s.y = 0 ∧ -240 ≤ s.vy ∧ -120 ≤ s.vx ∧ s.vx ≤ 120 ∧ s.tilt = 0 ∧ 112 * 4096 ≤ s.x ∧ s.x ≤ 136 * 4096 := by
  have hi := inv_play k is
  have := hi.earned h
  exact ⟨hi.over (by simp [h]), this⟩

theorem step_down (s : State) (i : Input) (h : s.phase = .flying) (h' : (step s i).phase ≠ .flying) :
    s.y + (step s i).vy ≤ 0 ∧ (step s i).y = 0 := by
  unfold step at h' ⊢
  rw [if_pos h] at h' ⊢
  dsimp only at h' ⊢
  generalize (if i.burn = true ∧ 0 < s.fuel then (1 : Int) else 0) = b at h' ⊢
  split at h'
  · exact absurd rfl h'
  · next hy => rw [if_neg hy]; exact ⟨by dsimp only; omega, rfl⟩

/-- LAW 4, the other half. No play ends in the air: the last tick reached the ground, and the craft rests on it. -/
theorem no_play_ends_in_the_air (k : Fin 64) (is : List Input) (i : Input)
    (h : (play k is).phase = .flying) (h' : (play k (is ++ [i])).phase ≠ .flying) :
    (play k is).y + (play k (is ++ [i])).vy ≤ 0 ∧ (play k (is ++ [i])).y = 0 := by
  have e : play k (is ++ [i]) = step (play k is) i := by simp [play]
  rw [e] at h' ⊢
  exact step_down _ i h h'

/-- What we ask of every state: if it is a crash, then something was not safe. -/
abbrev Fair (s : State) : Prop := s.phase = .crashed → ¬ Safe s.x s.vx s.vy s.tilt

theorem step_fair (s : State) (i : Input) (h : Fair s) : Fair (step s i) := by
  unfold step Fair
  split
  · dsimp only
    generalize (if i.burn = true ∧ 0 < s.fuel then (1 : Int) else 0) = b
    split
    · intro c; cases c
    · intro c safe
      dsimp only at c safe
      rw [if_pos safe] at c
      cases c
  · exact h

theorem fold_fair (is : List Input) (s : State) (h : Fair s) : Fair (is.foldl step s) := by
  induction is generalizing s with
  | nil => exact h
  | cons i is ih => exact ih _ (step_fair s i h)

/-- LAW 9. Every crash has a reason: too fast, tilted, or off the pad. No perfect landing is ever called a crash. -/
theorem every_crash_has_a_reason (k : Fin 64) (is : List Input) (h : (play k is).phase = .crashed) :
    let s := play k is
    ¬ (-240 ≤ s.vy ∧ -120 ≤ s.vx ∧ s.vx ≤ 120 ∧ s.tilt = 0 ∧ 112 * 4096 ≤ s.x ∧ s.x ≤ 136 * 4096) :=
  fold_fair is (start k) (by intro c; cases c) h

/-- LAW 5. The end is final. Nothing you press after it changes anything. -/
theorem the_end_is_final (k : Fin 64) (is js : List Input) (h : (play k is).phase ≠ .flying) :
    play k (is ++ js) = play k is := by
  simp only [play, List.foldl_append]
  exact foldl_over js _ h


/-! ## The explanation adds up -/

def tiltAfter (s : State) (i : Input) : Int := clamp (s.tilt + clamp i.turn (-1) 1) (-6) 6
def burns (s : State) (i : Input) : Int := if i.burn = true ∧ 0 < s.fuel then 1 else 0

/-- What the page says when you ask "why so fast?": one line a tick, what the engine gave and what gravity took. -/
def account : List Input → State → List (Int × Int)
  | [], _ => []
  | i :: is, s => if s.phase = .flying then (burns s i * up (row s.fuel) (tiltAfter s i), -G) :: account is (step s i) else []

theorem account_sum (is : List Input) (s : State) :
    (is.foldl step s).vy = s.vy + ((account is s).map fun e => e.1 + e.2).sum := by
  induction is generalizing s with
  | nil => simp [account]
  | cons i is ih =>
    by_cases h : s.phase = .flying
    · have hs : (step s i).vy = s.vy + (burns s i * up (row s.fuel) (tiltAfter s i) + -G) := by
        unfold step; rw [if_pos h]; simp only [burns, tiltAfter]; repeat' split
        all_goals (try dsimp only)
        all_goals omega
      rw [List.foldl_cons, ih, hs]
      simp only [account, if_pos h, List.map_cons, List.sum_cons]; omega
    · rw [foldl_over (i :: is) s h]; simp [account, h]

/-- LAW 8. The explanation adds up. In every play the speed at the end is exactly the sum of the lines we show. -/
theorem the_explanation_adds_up (k : Fin 64) (is : List Input) :
    (play k is).vy = ((account is (start k)).map fun e => e.1 + e.2).sum := by
  have := account_sum is (start k); simp only [start] at this; simpa [play, start] using this

/-- LAW 7. The numbers stay small. In every play every value fits in 32 bits, so a 64-bit word cannot overflow. -/
theorem no_overflow (k : Fin 64) (is : List Input) :
    let s := play k is
    ∀ v ∈ [s.t, s.x, s.y, s.vx, s.vy, s.tilt, s.fuel], -2 ^ 31 < v ∧ v < 2 ^ 31 := by
  obtain ⟨hf, ht, ha, hr, hy, hp, hl, _, _, _⟩ := inv_play k is
  simp only [FUEL, G] at *
  simp only [List.mem_cons, List.not_mem_nil, or_false]
  rintro v (rfl | rfl | rfl | rfl | rfl | rfl | rfl) <;> omega

end ProvableContracts.Theorems.WorldLander
