/-!
The real craft's rules, and eight laws that hold for every play. It gets lighter as it burns, so its push grows.
The same proof as `Lander.lean`, with a push table of eight rows. Core Lean 4 only, no Mathlib.
A script made this copy from `Lander.lean` and the push table in `src/lander.rs`.
`Replay.lean` checks the copy against the Rust.
-/
namespace RealCraft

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

/-! ## It can be won: one landing log per start, replayed by the kernel -/

/-- One input per base-6 digit: burn or not, turn left, none or right. -/
def readLog : Nat → Nat → State → State
  | 0, _, s => s
  | n + 1, c, s => readLog n (c / 6) (step s ⟨decide (3 ≤ c % 6), (c % 3 : Nat) - 1⟩)

def inputs : Nat → Nat → List Input
  | 0, _ => []
  | n + 1, c => ⟨decide (3 ≤ c % 6), (c % 3 : Nat) - 1⟩ :: inputs n (c / 6)

theorem readLog_eq (n c : Nat) (s : State) : readLog n c s = (inputs n c).foldl step s := by
  induction n generalizing c s with
  | zero => rfl
  | succ n ih => simp [readLog, inputs, ih]

theorem land_0 : (readLog 652 0x902be65ff88966df39343b33e48a2f0541ca30271660fd7902771f8e7af40eed14550877b9f7ac778e528f2e20ceac2cde49071786e4fa4655585ff97fad431da566005b313333f178646be21a92eaa21be75fc82f7de084f6aa28fdb525ec3ad7c81265905b10ff359e509ba4d63fd2e9d3210388ce816e521944dd9d4c37b32bbab7fb0aab2dca555c6f5c4fc143948bc692293be068c2548f04c1ba415f1c75cbf224e504d553a6a9c60f6d822991eb776b2df5b33333333333336490e7dcc639a6543f9bfd901656ccccccccccccccac6 (start 0)).phase = .landed := by decide +kernel
theorem land_1 : (readLog 663 0xc2c0f3e044a12762964bafa5474875518e88af28cc609ff369e16283651b792e2364814150ed7f96164d90a6416fe7323d2d54a353f192d279d836f9c9a3b75bcf8c513a3c8b5cd88a89db064eb6aff5033ac1663d27976aa65c476fdb6c734adb17004d18cf0fa0db8d47e7797041429c3300d056bf30b337d8aa6dfed3e961a84bb886bfd1866391dbe1df2d7aa7a44272302b0699428546c58c20f31d5bb0cb920df4a94f03760899b145fbeafbae0e09a443b2a08cae1233333333333336490e7dcc639a6543f9bfd901656ccccccccccccccac6 (start 1)).phase = .landed := by decide +kernel
theorem land_2 : (readLog 657 0x3820083bfdd79a3d6f5fd2a13d901db0b50149403a47887070a5736416d65cd9149fd7fe1c144af6ab1c1d80561398ecb19184e4ef20c8218791c751a79d7a5fd0a2845895e664eab9d6e525fc053e363d60d710ccacfe5b67e6bd6ea90c6ca6e82a3d2eb370cd7902a9d2736f305122c789cf5907ffdaebe6355cde9446506cb8b007b7a5df0411c11f3aa9cee94ac34df14792a26ab22947f29f451f4f0f41d9bfddd7405157caf4002a4e90181decaca4f089ba693c4d3333333333336490e7dcc639a6543f9bfd901656ccccccccccccccac6 (start 2)).phase = .landed := by decide +kernel
theorem land_3 : (readLog 651 0x1fd918d291f77a400dc0c9fc4108d628010d27d034883826d140c368fd96b5d6134a2aacf00cbc257ab68812b85bcb715e1396a61cd08377099f5747ba0592b94d4805164652c3d07f01d68a3cbdf1e7a92bc61102081a6c53964cf0aef5532149dd8798176d6b0a65a616655ded65957d89ca051b86e003eabec576aeb511308429ff18d693625432293d0b894ef4b8e0b77788b4fab0f81639ce9a7fd14c884659867d3bc9704190727e77410e28fd54a8e902cd50f333333333336490e7dcc639a6543f9bfd901656ccccccccccccccac6 (start 3)).phase = .landed := by decide +kernel
theorem land_4 : (readLog 665 0x1b63224b89a6a15386b0359a7138e9c5e75b6be4e1387b2a9ee2192663cbee3c7d4df2027ec2931f0dba6f5953ca4538033f1f57cdaf9ae118ff6cf3e811622bc79e40861ad572700f48bbeb0d8804cb24a48035f0a0b9e884f664d0dc1526d237af30e379f7624832e7d444ef82c67db50a1b3ff44b13320e08d1b5bed7ff342d0d88a041e04ab453ffc424af048e33664647de4c6e3e06828384a53a6d6ca9b4e0da1f86dcb33539d865f5a821c2664430ccef6f448e91434c1f8f3333333345b656f2ca559e5f97da7f1608608ccccccccccccccac6 (start 4)).phase = .landed := by decide +kernel
theorem land_5 : (readLog 659 0x7e4812859a0495d1916d33764d2e930c154f30523917f2b127469e7661aa824d5acc43f875d41022f0dddb3dd8bc386529e723479357bd26ba2bacc76eef0adfb29550f2621f4d0c0db488a84199f45d3dbb5ace38251a1b7f552fc7f74e0564f0dbcb1274f17b68910da3bd111d7e1e3c43fa53a4b50da259939e5e8db11ece4a38877cb97601a68d4572e53d5ccf8665b622102370b3d7fbccd5f894dc6d039a70bf732401ef7f77300b788fb65679fd833e05b93e101aaf8db333333345b656f2ca559e5f97da7f1608608ccccccccccccccac6 (start 5)).phase = .landed := by decide +kernel
theorem land_6 : (readLog 666 0xa452cdc539e7c7f52821419ea754bad06b2132baf588a347a0a576f0805709eb251cac340679a46cbc4eaebf564ee24a69da2333aec717236c1ae0044bc50e1a8f94cae9a5392834a4bfd85210bbbe3e9a9305d2a7261505fdebff1c7306db16ec2397cc92741e6c49819293f187c56c85f2be72186860fdb6e286ff1cc33b5284c64b796d6e48f96d2d0f62407a5e2f5849ee6fceef8c488d93cde3c56c6144fffc9ba237116619946dbbfce5b884334da1efaca86af758eb77fbfa2333333345b656f2ca559e5f97da7f1608608ccccccccccccccac6 (start 6)).phase = .landed := by decide +kernel
theorem land_7 : (readLog 662 0x20757dfab61ad22a1ae3cdc0863057786e0491683bfe53d1b1fea1dae7caa7c38940d19c46320d6a186e79318047c63e12b74538d362e03cfc1a9718f72ed7574cb0b0c61ae14a1480344064df89fac549c0ce1bff61a8ea4975f8eba300585560fb81944eeb6e1126dbaf0a08d7db0db63e7fc45cb5c5abbaf5b6dab05840fd89e9c41008a1c27d69f15f9f83f7c9beef3ebe3f9d1417a386a30f0bcfed919aec2638f60a17fe7d3a9aa67fbf423648e47e2bf7f14204bcbd091ef233333345b656f2ca559e5f97da7f1608608ccccccccccccccac6 (start 7)).phase = .landed := by decide +kernel
theorem land_8 : (readLog 670 0x33fe331b6752564491b285c332f1cf1bf1e5094bd136959f3f78516a765548976b9cde47fb36fea4d6bbf30cee8db1acd14390b93c02782b92e8981c914d4b44d5ca547a8b54a1ddb0670125c1969c3815eb1930b9c319ce0465da0e1ccd911b14e7e64e4809c03176e6ac4aaa6c4e077cc1b1655e30d5c7a5af3300207ef638f72086bfd73358cab1717fd5743da6270d6c8b9c032086805b987a1e4d6eb6e367e53b534f6034c71dbfefc33a0acc1d4842ad72154c04142412ad085f7d8d3333345b656f2ca559e5f97da7f1608608ccccccccccccccac6 (start 8)).phase = .landed := by decide +kernel
theorem land_9 : (readLog 665 0x24515f90b0f8cacd5f2152368b02f558baec1ca9e97f66141632205bcb32628f05c8b839f442673cb893341a8359a7903327f33b4be9ebf3cc2bbd1c607bcb165ad7645dd8088ab330bc87097bf700d04a3df823269c07e28646db19de3e46903376cd4a3f1585e2b457bff5107fd4445956e17b5cb8e0bc457615746ff444968b967dd4ce7cfbd9e3bec3f6ddde2b5bd94685b98a8a9e322496948b80d9219a391b8b9970bf5d61a6e8598eb67af3d37ae3f0540bb10d1df4a53d61388f333345b656f2ca559e5f97da7f1608608ccccccccccccccac6 (start 9)).phase = .landed := by decide +kernel
theorem land_10 : (readLog 676 0x2503b7e2424e5dea50b957ba3704a5b1a4f54dde39aea6112245e5bd0c9f252219d92153ff58d2c7faaa45183f96f06f9ec0e62d13fafe429b2bfa3491b5604f162b641df1454a9833354095370f910dae64216181c3881a151270ff80d2dbaf9e2461c8a8d45063e648b1c77f91096c1d876add9f6bf9289e7fe4cfded935d9a75990c1b6fc615d0dfe512b96f2f3040a32788fe316f3c3384d0a9e2a777db61ce8f41009aca4d4eaced7d6f3c716f5537c416af5d009e3190b277aecbb9c1d79f0f33a24609b0be01b63d8f1efa8432434ccccccccccccccac6 (start 10)).phase = .landed := by decide +kernel
theorem land_11 : (readLog 669 0x8aa5dd9e68db90b6d9dc0f5ddd2f7d9fda62c374d8c6a791cf42d86a35f159c0620c4d1f13f6bea458ab215010d43057755d8758b3447a7cb3994b146800b502b558f3a2ac86629bf8e71b742c687e0ec52cd0fce0c408833ade8abffcb923e7fbefee2835e817779e8664ed70c698cd225f39dbe9cd0c692bff951afd6d5d1e302dd2d5d34869530729a2d21a2260332d94e4dc1ddf6db8ba68910d3ae11a2e56d0758655540cd2009aa2329f20fee83eaf697feaf49d228152164fece85e5db3a24609b0be01b63d8f1efa8432434ccccccccccccccac6 (start 11)).phase = .landed := by decide +kernel
theorem land_12 : (readLog 677 0xde164f4d8dd6337de4580e5d4a1be229ddbfd3355a17e452dddbb26e1887012d3e9b10a46c5c7f2720ac5a0c516c43dba972c11be8bfe587556a714a74639d53ab805cfc4e736f4247f25582486e5077555194c3f99b1b73646783eb265b30bc2a95bc635a0e9d0c472c7bbbb0c155f7905258028067849e45fe60b9c399eae3154c099c8c5c74f0eebe80a698e8fbdb1418c04601d04e6abad3aa8fab2dc45a76b4ee5d5b5587391a5e98752630462585e322ed3ac3fa3a336e0e21ea9bf0de8792823a24609b0be01b63d8f1efa8432434ccccccccccccccac6 (start 12)).phase = .landed := by decide +kernel
theorem land_13 : (readLog 673 0x2bde7b1f1f2d78c9daeea0dcb2fc06bf94193fd7f883270cc9a3f3df5907529702a32698d42a72e0ade95e7b8b9745f820f05982c89d253f2062234aed0840894cf25ebc213d8bfc084b2146df5b485f4aae9252d51126e8bdcaeadec77c69ff7f38a3d2d37d6d12e8aac734ef18958f93e3af27f0b88487c73129081aa0867963e342879d4b8d11efef2a4f81357bddbe79b7f0ca5808aee3ba6d919d854aea11efe02842e0337d5b3a79fa69c84c6124f840913d2c487233f6eeb7b6bf3df1d4bd2a24609b0be01b63d8f1efa8432434ccccccccccccccac6 (start 13)).phase = .landed := by decide +kernel
theorem land_14 : (readLog 683 0xd1a9e0820edd448373ec74d25d45e65524ce7db6cbf8d3bd348b02bdf59d374a33abcb4f557beb18a5bc40d7a92123404c991ff3c9547f4763d8d6abcb6277434c065fd79eb795d68f6b6be33c1a42faab48b1594c8bb027eaac8750aa228c982129f9f61f008f22069e962c2409db6eae805528c24da2eeaf4c2db24692a80dac38340512d78b7c88da233b22cc69b075db61c2a310c48b6ad256abcda78cb48b023a5db3009855e6f4e16ad6134166831ddca62584fb81f2f0ee3212a848ffc18dbf0ba6d424609b0be01b63d8f1efa8432434ccccccccccccccac6 (start 14)).phase = .landed := by decide +kernel
theorem land_15 : (readLog 678 0x111626b5bfd34e4f3516f2d8224451b459f93c8dcce351003db7574408fb91585753565bbe5e02b43438f2cfba0d87971f00f3bfc24a42cfe300d1b578587d73cb28e59498971cf052d7566746be90f1525eec0ce424746e87b9f6b3b3e4fb6ccdbbbfbbe6f8befc0668a8d4f8a9a1b1f6ff9474aff36cf8081df6645885124ae264980a45b44b35959c99c9d88c92f7654ac0b56543ba0d6bd978ca3d445c166de5b4beb947ecd850f4b1b3a6380ce8643c07ca35e55029db393ce6dc143bb40718d22d87e4609b0be01b63d8f1efa8432434ccccccccccccccac6 (start 15)).phase = .landed := by decide +kernel
theorem land_16 : (readLog 686 0x1b4b35f20bab2b4d5dd287939b3855cb3c4e484dc93aa5f0e730b1a030de1a5ed837b89b580bb0ea107049bbe37d001b65b058212ee651dd55d10e6491e75598895828fe3bcaf976adb75f01088fb3430ef380880450eea9221026c0f1739f1e767694288d18079e2de09b75102e672550663e9c52fe7efed294ab2701eec42ec3cf834424f613644b170971c30101cc18c0ad21b0a6d49b7b41abed9566ecf36b9f929bd5d42d5a2f8e7a12b59073ebd2c8d4fdd839467830ad8aa9ecb326e039e6f66d45f4a2240609b0be01b63d8f1efa8432434ccccccccccccccac6 (start 16)).phase = .landed := by decide +kernel
theorem land_17 : (readLog 682 0x1a5833242249137630c9fc4ad163d701f20fcf6fcc3354c0299d2f350178127284b847e5e802baeecf3db0277204386ea91e6be8295a31780459f447a8796d975f65774e99ded3becee34841b5a2c0497d8e09cb53c0ce0f450f134dedb69f1344b04e717eecdc390224edf02fc399d6bcaf9967ca28322adb0cff16d4de622862b23370631416f356a1b47cf1a45dbc51afaedf99f0dcda8dee437687d4fa6914c884d70f4a8a078a375080515a4bb433690ca3901be7c8de28dcc1876330674be15bae894719eba24740a45715ab9df192d93cccccccccccccccac6 (start 17)).phase = .landed := by decide +kernel
theorem land_18 : (readLog 690 0x37f91eb244ac41d6b25b711cc4cc5ca6631490792f0c7078be71a2c65b756b2c1768809a3b26eb5fbc576ffcca55496b31d2cef15d381a1d389afdb4d1fc76c5aa72d1e6907f1293e0bda27066aebd78b66c1e26d97c307554270220f39194cd6b2bdabfc92db2bcd34503d13cf5968c8ab426c31cb389d364b27ad3df8aae966ad66d7dd0176953f9f959995c0bda38f550f04e0793c7027e91b726c637999c2a2351bd2e5f5e9bdf135ff2b82fdafd7a57f349cdfe106fa52d4be9d5ea06bf4ec490b0380ed3574d372a24740a45715ab9df192d93cccccccccccccccac6 (start 18)).phase = .landed := by decide +kernel
theorem land_19 : (readLog 680 0xb133b6c0ec63583724e3d31d0b37d03194265c42d47e5e16d4e87585ed3b255cce2c58869bf4248e7bb34389914fe04f43203423ca3f797202ea26178c1042af612d0efd9018cf1c711b1d6fcd30bd6953461b048d482dfe960f9b91916a8c410a556200e78830c88d0f97f7a91965c31fd95b466b7e632b297d8ed4250c64b4073f59897ebbba556ff6ce32c25e7fd05afa961b5016d81ed954e22cf4c61a8e5aaaa34bee7768da6ae8a79fd7937aa7f8af4dff68ffd4c513068c1df78d637ea30bdf2f76f25b924740a45715ab9df192d93cccccccccccccccac6 (start 19)).phase = .landed := by decide +kernel
theorem land_20 : (readLog 688 0x12c27fbdbe326884d378655ae8ba871f361103f1957c463875505414f5793c8f4dbb1a81cbbbd329f202826f02c638b1159ef309040ee802272b576f57eeb76a2b7914995032781ad5c451350a881b0563c613dd03ea1905ed9cb0ec0d0a8d592f13b6b304405c12857f161b5cc0cb7fe2b3f5ca5ccc1e22a35320eff011fbc85409c7599f8c5da8969559ff0bfb43f6fcb268376e75a9dc27beef52f7ec3c9d828dfd699ec778fac61390fcddbba1d1425ea9f8cad49416872ef851f8645f8cdfe072bbe51853f3c9c87c4740a45715ab9df192d93cccccccccccccccac6 (start 20)).phase = .landed := by decide +kernel
theorem land_21 : (readLog 683 0xd1a998169bf610b27964cbc0c7e4b2572e892fd6da93f39405eab673a5dd7df26897508de3edebd7fa325621202ccbf835331f82eb7dbbdd2b9d17fa98fdc7486e29e3660fae31cb384b351629ae603444682b777fc806f43ba6aac317729e379bf58e9ac48e3a7c0c865ae669cb6c87116869d3c0af85504b28d4624ff5235cf3cadaa84127708707e10c07a36ea215653c16e9242334e0b835767f71348a93ca5d2e09b6416a69abaa56776d024a4e65c140d94540ce908e29db6678c69df3ad571cbc6a63c23ee80740a45715ab9df192d93cccccccccccccccac6 (start 21)).phase = .landed := by decide +kernel
theorem land_22 : (readLog 686 0xb0e7185313979e16966d0beaa8a8f6798f43c05d486cd584e4fd8ee8a39e365de10efbefa7cd3a9a22406c2056212464ae84ef7df567c53e299a304585d5e5b3d1016d99b3db3513e84194d7bb31dacd94cc13ef1ccef9d4ddc0143f89d0b2570c523c6f9b0fc53951a6adf6c93925f232ea475db905a698f9efc6dcb46ed389da1be16f3a65effe969baf48fba6edc7040a1cdc5e5debb7d5c5437e54c655293e3aef9fd69b53f45b5dc94d3ac8be6105ffe0b3ee0544c648924f77322b249ef290f5e82bf6eefd30a0cbe01b63d8f1efa8432434ccccccccccccccac6 (start 22)).phase = .landed := by decide +kernel
theorem land_23 : (readLog 681 0x4273648858a54114add56f2ae434ee12978e62990faf63488e8f533e78f2e4033b5456a905be96aa4b46c2847fdc135bbb1ddf5fe66a61f71dd7e3f77edcc812ea491d3d896a523adc87c48bd895cf692ef63ad7550f8d03c927063218996eb62265b817f6e46d6e8f201e180519214560e8fee1a7dc8cf860e7806a1fcec34b32bf79c3aeae5d019ff2b562eaacf49a34376f069beb2c276392f3431b15e727e9dadbc66e959f2ea7077474f04da22bfc97c0fe58894cec30df9e9385a0081ec60a60c6a94343574eca559e5f97da7f1608608ccccccccccccccac6 (start 23)).phase = .landed := by decide +kernel
theorem land_24 : (readLog 684 0x3b4a44bbdc55a74f23ede215b7c0e1a8dd4b2e0ac64550dc530dff88f23681d006256894a96ed02e3bfb47b363f226b8e538063a3e5c0726dcf64c214772586a3108f7677ac9bb05477b82f09a25a3e606f57a2b7bcc7430b13cf9d22de2f26cb3c336acce0a2bac066cf057e0c7aec5781dfc05514549304b855cbe246abcd884297efa4639013d35d3f098712241fd4313dc5218ba775dfe6483eff546b3ff16a4ebc28c06f2fe1ec62e499aa82be82026afbf59e4a70156e8cb519b6879026891878546a933d60ed9cc639a6543f9bfd901656ccccccccccccccac6 (start 24)).phase = .landed := by decide +kernel
theorem land_25 : (readLog 678 0x53485dbd1530534f35a10562fbca74cfb327ef3401c8f59ed4ecf3322c20eb78fa1709316cfcb14793d2d1cddb401c50bc1e87d3b054c0b18e6d390a977d96998e234c9477471787244c772f444648566d5a0ddf965782c146d0d54f48c18a8f5b8e46fc0b8b0a6b2ec87d1eb7d86ed708855e052fc61f39dbf0d00c4fa2ec2f9f682665588ccd5a7fc3ebe72f587aab195d2759d62a8a0c1bf8e09d2d7d8f965630b8d551dbb429f28bcd4fc277b0ed8a5d7d930b2b0d478fd9db64bfffe75cb86993716df3d81ba21099bb8b544aa42ae63ccccccccccccccac6 (start 25)).phase = .landed := by decide +kernel
theorem land_26 : (readLog 670 0xaaac2d5463dc3171c801abf5a1aa75c578a77d1fd5ad66906e1f0ad0f771f32c8ec83eeb542c33b6a399b5186e5df3315f5a15eecfad2666253eb5c3b7b2696aeddd2c40ef47a706c6870636dbe430d20c92b51e68d0d63e41372b12f789d7d8da2b566dab312ba6e79dd17abee9638b8b296df516654ac94fbb7efe47967757a844f7ba7ddcdd26213e5fb51f91148a534f8c75970886c08f3aa2be793de55a4c52ebbaeac5d378dc8b41a979e369ead0f065a5ac0c00788e3aed8940a40c797b22d86245145ad6ef49738b71b5c7bb4cccccccccccccac6 (start 26)).phase = .landed := by decide +kernel
theorem land_27 : (readLog 673 0x9001463f3441c9b800c169174067d35e9dcd5192dc4a4df77f302c6137b08153f97b78a5fc0d306a7049352f7db5430f6a69ba65523751fe68f652f52ddbdcf8461259e1ccff4e1b668b568f873816b9f8e177a2da2a55625fe4a60f24e862dc67d644144431432082356345041d68136b84349d80c1e76973048e945a7d30044a80cdd664b0ba9c99e67cbd8991c851fed2c2d7750928fe05de59eabcb7632c37d1559ac7dd8b7653bd674fab478a249e314547500d4eb5ccc34ac99d120b5b9cb0b4b13a3af8b9ce7d36e8973d9e4bf48cccccccccccccac6 (start 27)).phase = .landed := by decide +kernel
theorem land_28 : (readLog 663 0xc2c0f3e044a0ecfca156d28325220cd116aa559f90b78698237bbe9046271ed5396a445ac58bc20f5740e9857f9d319c6a9f4e2afea4134994f61a62f88b3bdf84dd0757c8e8d581d9fc31132064a6788b15385cf8f58cf0dd0ff0612343ea209a0d7aec7870f412d1ab7d39246cd0bc6a3053c349604adb2e326c460dba3c095923bc6ccc9a636dba99a8b76ef6cb2be138f691b6137a886cb31748c89f32974bc7d2b3486d79da707bec025d9779dd2aa283191ad2253bf3c4f4ee93ad00773097949744d14de7c1934efb7536cccccccccccccac6 (start 28)).phase = .landed := by decide +kernel
theorem land_29 : (readLog 669 0x8aa5dd9e68db90b6d9dc0f5ddd2f7d9fda62c374d8885757015fb7d9ca604bbad59fe07a144c5650b32d089e457acec5d609eb21b174c5d2018079cf369a86fe36b1f2e9289d133dda096639e34abc0e31a45c6cee44898fcd25e09149a0651d120811afc88b3f3d1a5822c7a5fae9595bd311d4740bc836c1f187bf42ccc44ab099c381753bcdf3c08abf8a01888ae4ee42e834660fd9c595ba833e440328e09abd38bbc51009766f68020ba83fbfd2b8b823b368a636d5409e7cf37be75bad0077301590193622e2514aede27f3e33cccccccccccccac6 (start 29)).phase = .landed := by decide +kernel
theorem land_30 : (readLog 660 0xe6d1b8bdf285d680bf377e3c9dc98a73116194e316c7093859f01460514daa3eb586fde86d464327f6d06d53e15f373fc987a677a9a0d1937bf111b77c2e3359059b9f1e218ed0e953fbaa324f5157367f803192916a8b1827e13a1f688e9d9355b6895edcbd24d16d65efd8846d5729a071b25efa52cd6368bbd28452ce92ef31a570d7926b556b42d443e9f0d03a12ced8db8e27556750954e436a1c372fe7bd52ef4de70a0e03f4c20526205c087508cac98601814af096e76c260e02cb1fe9b0aede5b25b83727a5bfdfb34ccccccccccccac6 (start 30)).phase = .landed := by decide +kernel
theorem land_31 : (readLog 666 0xa452cdc539e7c7f52821419ea754bad06b1fb83ea1d0ff9037a8bb9f516369212d360a17191be792517928018d605d791e1a2f5ff87210c1773e05eca3f9d54d7076c7c58b9d5eaf6c502ba5c0289a8a53ecc7c5bf4b149c9afa7be2a1c7902cdbe630d0a34d7d5ba0bf7b4f9f2247838458069015f4d2e4082d78f112a341e903c2e4cb63b375829db9b86921dca0e3ef8ab257abf1b4ad35976449542e6125bbf1038809562e30d90a994bfff203b872e1fb9587f06603631f32f85799a4a4cb1fe6141d250f30f40931464aa5488ccccccccccccac6 (start 31)).phase = .landed := by decide +kernel
theorem land_32 : (readLog 656 0x3c76251fc11b800defdade6bf1d107d24a15703e13381be967824806060686b5b7cccfba37fafa7cbb12bef7aaf84a229f77d242502b855df73b56dac2ac464c77cd605f0c892f6db5945feffd71589fd4d9ea7ff54505d744a7aff093a5d1825793648f1b0a9c4b5cf150b71acb8b54dfc871af036e514b8b48067494f1b213856416184a978a4a53dd76dd19a5d03df02891c2aa188d5d4b1cd6f9c140cb971cc1f32d2c73ec4dd9cb5dc5e17092cc9bad90d484928ac68104b694d12a18057a04db828828ac32e10c70e16ccccccccccccac6 (start 32)).phase = .landed := by decide +kernel
theorem land_33 : (readLog 645 0x2cbc5c756355108ffb0390fc3284d3b1dbc685cd6a82095375ccaa86f4ec40ec04c37ca0eeaf7d62020b24dcd7741a21391875fa981197c74ff1de31ebd6baccbc3b9580aa829e668419ba319d9c084ae32eaac838afae0b1dbffbd941ae033c65cfa521a73e1e8a463e3d73cdea82efa15efc637cd278bf3d7b81856f75e9a7fd4b6bbcd3c5957cd3d1144edc21a7d16f2c3d596bc125f2076dbe5fb7ec2db0dd2bdff691e7345af0cfc4f3d6bf686e97c1f79fa1bd3f7fcbeb9a2b2340e5b6e4ae4af7330eb0322b4cccccccccccac6 (start 33)).phase = .landed := by decide +kernel
theorem land_34 : (readLog 635 0x1eb9eb96d07a5c11e96b5cab9f188808e0ba0c0b9e30cdb26dc65ee6f6e424ea0f601e9b680a73f59c469ce61e921da101f976418825513d31e7e5d4f3e0525c714c4ae1864c6dd555f50f7caf69d5aabf6b361c3ba2aea409bdb36216f8dcfde8968829feef2337c0342d86741ec4f3496ee7df3bc1a16909adb1ff1209ebddd4d09d9924f2be9f9e9beb276dd6d966fe0b1940803a9e3d910634b991ac94ce9dd07fb71c11e89d6c6863be13f819eba98841fe4f7beb9a2b23357b9e7b7261d3ddd7c8085c8cccccccccccac6 (start 34)).phase = .landed := by decide +kernel
theorem land_35 : (readLog 640 0x11c51ceffd2dc203e53813df5566b99dd1a51e97fb82cd582583c17716a48c075f663b9e25e56cbe7ceba37caf2cc49ad9e5f896d5b8d4557795d9f56e03221a5c6ca41677b59da84f4f236cd024866ee0f4f25d5463b851096d9010985ba852d08e9a37a9b7766d64213fd2f5e7cf5c17a10f9460429ae0431263335822634bb9fe23d0cc709fb1349dce531f0e27e2591ccf110fe485088216d46311b735e0242998dcdce697bf10f144f0013d0dee8e0fe922c5231a3b7e6ab2333949a69e865a34fa3f6ac0f6cccccccccccac6 (start 35)).phase = .landed := by decide +kernel
theorem land_36 : (readLog 632 0x246a9279daa3fb579962cca57a575fb1512acb01f61b3ec03ee3d3c8105b8b98484d6d3b09fa24611be1268874ee1737590844a08886591d6a691ff5946566893928c937395e0cb9603361fe119a8e03d8d39a081dedf3578c580a4cf2cf6c685d8b40e0dc0e48996f242dd993316f654bf816b2787580e7eb6736344cbff69205fab6e6dc270e70cc46bde369dead71cfb7f3802ea2c496b31af0770fe83c04d45af305a8b5a299472bf6df2ec64a1fb46e6d8fbfcd9d02d333436f11a6bb9b37f0a91cad3cccccccccccac6 (start 36)).phase = .landed := by decide +kernel
theorem land_37 : (readLog 624 0x92f23ed00fc4f52355c866b201180f0300bf9a2007a5919fa5f28ff471fb2c51dc79f4d45c47343e5e72f4106c286a441c134ca528fdc59494cb51003a620ab34bb953d39a1b2028c72e9452c1bf56eb422dd84fc0ef777ca0900422561764b4daef565ecd1c976b5a4af0cb1dc0eea606d58e2393fffde77b75d71205cc0b70351ab53a081210762b408f8ec35a488db6908fd21335fa2335fbc918668ba1a66e7ee44089c1af4d4d15e383092ad7bc1e67ff6802d33335e7d8467499dea81c2f7234ccccccccccac6 (start 37)).phase = .landed := by decide +kernel
theorem land_38 : (readLog 630 0x689cf5379f39f78467d1ca49673587129e9589aee18a97f7db89f9eb55b64a0fe11be1221e5f8338be465686c2f95c5538fbecdd4e79c1cf9c25321499471e92f3b17e0a924272b4dfe32a199133a54a8169c17c0c0311b257a2addee9288240c5feffa93460c0b345387138d686e1dbc01a152345bb29f76662c98b5fff1f579e9a94ce2a21607a51a5e6f42643cc4fa119fc4a863e401bd7e5ff9f2a7d4cc7b0d26cbe171000cc8133685c6a359d430e68b66ffc7010f33333a6a40bbe19a51c04b29308ccccccccccac6 (start 38)).phase = .landed := by decide +kernel
theorem land_39 : (readLog 620 0x47da3004beb5616e4780f89cfee7600d8adcdc349c40efe30f8af6d79855ee05fbafabdb6cdcb6ad90f6b0ce80051b964c02e952eafcd53dcc7b1f94cec37636dde4af7120ef1da93a2be43435d04c1c89b316771ce49f9493aa84345c513e20146d812244cecb4a3171fafc694a01b0b2a9e6b2236098d28c575e800e01308af1e0ec86bc894a79bec72cfef6e63364dfdc0bc08ac0e6ee54aec2daacb4faf5187f2480fa222ab1ecbab14170dd74c616fcfc10f333334670ac9faef0da00c86dd6ccccccccccac6 (start 39)).phase = .landed := by decide +kernel
theorem land_40 : (readLog 610 0x80dc5f09827bd8f932c4637ab20f629ae65783914922a481b7285adb33e671d5815522325485efb755de175181fd8c6509446a89af46e184dd92662ec91cb62dff6a42d287edeb61dde90c9b4c9740f845fc5433b653a7283869f03c54115c5e79a1611bf4a9f6471a84987685076057601adda85936c3b4ab5f18e249324815ff9929f750ec9c0ec5e275561f4da8ea63565b5049a9ce8b7141d54062797eeef01c6be1724d5e2cebef20e36e8b066d333333333bc04cb8bf877d55ae69b4cccccccccac6 (start 40)).phase = .landed := by decide +kernel
theorem land_41 : (readLog 615 0xf4a25c6c0db6f7025efda7b9a849932b47eb6caa7f9eb686dfd9916298599e53f07aed6010703c298ebbc2200ce22be0bdaa774ca222ce48b8d32184f60728571d70329bdf4b8570049667f307be1fd7e315f4847ed20beff9c85927d9f5a23491a9124dab0c17c4721fe0faf8bbdb440ec802790d2a4b6421e651ab59c877a745acfe5b0f06dddc0c7e6e4bb417cb0730088923574c13aca4e693a492ddf60a0f2005a24aae71f0d79947b97ba2deb266d3333333334a00cc975413f8e47bc48cccccccccac6 (start 41)).phase = .landed := by decide +kernel
theorem land_42 : (readLog 619 0x3a5ebd54aabf6d19ba5999e7f415421255902ea2bb334ce1667f4c36d910b613f4a54a409e1f7903ce1baa9999a6a56b92d287522bae22753e6a5c9cf27c49c573874acc39209a6208e94c3c7ec22d33ce0f31fcdb596cc13dea63257f5451b91d25b032786e303b87db1b55024b751e1cff97661dcd4523bcf91052e486af3f49588ff3a53aec7648289c1143b77ea2411819869e2aa8e526f201f9504e8719a37f54f7ef9e8ee1302c2e6c68f8912d07668f3333333333700221938adfed0bf4b6cccccccccac6 (start 42)).phase = .landed := by decide +kernel
theorem land_43 : (readLog 610 0x13efbbd178a5825e49d5b9595ea8a880a99c12abf673f05545da7de3a2dd74ecefe1520d4dc4ae9ddda1ee6fbde4d894fe3308d3e63ee1ac220533ff87fe7a91ab39fd3f2ae1549d8a674222d41c1ffc5c04dfcf8f7ef4aabbc9b2b341f02ff24d1d6e72efa232e22377c24d2fc5ecb6048fd97116d8f94e4539a4f04754b8e1b3043ef2a7f34c37f83c010fdfd5fff6a25683f3a420682874b802f1a97087cec0dd86d5d9c544c2703b11117ce2c675b33333333333d55b04341cffcd75373cccccccccac6 (start 43)).phase = .landed := by decide +kernel
theorem land_44 : (readLog 601 0x2130a0f94a228b065a47424cdb8a3adf2ea984a60bad587308769c942c036e766ab0ce2fc320206d24118d9c0510b2620256ad26323126235c94552d2997f33ea6238d2fd7adb335e2be236f858b29114ffca866d8fca39ef46d4c63ee2ebff6ca0b69df7b2f694e020169ffd5324e8bb7741af78d686b13f31c3728ca6643b8d24f80f8882af65494aee5b07b1e2b224dd67cd76858e69fca0f600232554e008c3db3794d47956868ed50a6c23333333333334e39d608af7ff7938934ccccccccac6 (start 44)).phase = .landed := by decide +kernel
theorem land_45 : (readLog 603 0x16bfe3907c11d7bd4faeff5e715dc99a16cc95ef31429e1f075874355a19896b79c7e5c86d025d746bf7dcad2a1085b342fefea96ea620707231151203ef0d38ed2d6621d135695cc9d9e7dd690c56595b615f820cf56e84416b289e38afdffcdeaed7613a887cf84841a602efc196e69b1a6c66c51e839de6e0100fe5a16ad7d7d627f2c9c4c1334fa49ba4921678b65fae61c1c580e39e6044825c9647595da2063b9ab628d7db0a53697223333333333333333f36263cbfc718b3596ccccccccac6 (start 45)).phase = .landed := by decide +kernel
theorem land_46 : (readLog 592 0x10d55958b1f9433668240b3af5539fa1066a2b5a70daf64de4446df12193260253a8e265e80cc64a185230d326c539f5fd3988b9b29e07ce5f0eeb96c25497ba3bfa434203164b69f0830a99752902d8b7b2c088fa66e20ce35f78fe6a4d077ad77214c8c24db5b80b024da6e46b4ca123ba9c665333f2945dae83b50d2cfbf7b82211d1fc00edd16aca660a91eea642ea6c5c9d3eb86206fc9f9d26fa868b3391e2ea81c89f478acd3333333333333333533b10a1ff6841de43ccccccccac6 (start 46)).phase = .landed := by decide +kernel
theorem land_47 : (readLog 593 0x85ed755819282178b8030a7a5f752bea00f450984b944f1c40ef673956fa9fb6b552ce9e2caad3b8b7db8547ac7b24969e6c036e19bae68548f32647f701b5006354251e23f488182a732e308f0707aa08d3c2b6600b865997f0d8981ac2fa03d1dcc3c90c69d3b63652f7ae9f9c89bc931106fbdb3c682fb990fa9d464f7e4d88a093c34908d0e324fac4937256840a8ac160fd5f4550e4521373b6ce1c55263583e54036660f84db33333333333333333889d81affe6b5a50b4cccccccac6 (start 47)).phase = .landed := by decide +kernel
theorem land_48 : (readLog 593 0x64fe954bbd390a682d540f7185fc22c571c89aab9e4e1a577eb750498ef512bb6934783023a5bebaa15a61daab9fe89922ec4e228eed0d3046ae5fdb844833f4e2b0e886c674b4dad6d6c3f54fbcc15e77b46e77252196b70a7e21ab827fac0598871c869879540dbfc35c650588b7a66bd7507574d70f48e2eae708e5728f7117a1cb3554006303a76753edd34fffad69bec2bebf050b02fe38c2fced692624fe1f09a2a686a51d2333333333333333333416f959d5511e462c8cccccccac6 (start 48)).phase = .landed := by decide +kernel
theorem land_49 : (readLog 595 0xe33ccc5dc7b869148c9b7a65ebeb0bfcd22b12c4da99ae9c13b11240638a15fd0cb3a28c5bb821db1bd95ab31d44185cb2b62ea9f469af63f9b6fac74e99e75387b9ccf961351f249208ee77b90715b20845d722bc471e9e6aad534712473916f1add0cef6640bc0bf110414e59fabc49cda52de2b9f968186468c3aa1f3b0c0ded030164f724fe898fb5ec2a85d3aec3653ef9ed2fe24af1516637a365f452e4462a1adf6aef3818f333333333333333333359298ef8e2da61076cccccccac6 (start 49)).phase = .landed := by decide +kernel
theorem land_50 : (readLog 581 0x2e918e1dbe2f878ac14b5e0f2edd9cc1ec1edfb559e58950fedb9f6d80bdc22ab54f229aebb05c2a15545cc8d3a1186ac8b8f984e882d52953c65737f1ddfa9d529a5e1c989a2decbefb80d8ed6fe07290e67de93b081046822c1ea09592295db2bc005c4b1fb7b3bf27ee4ed8385de49ca948ee56170cb33ce48879ab2dc2cab96fbf747684e3265b6449819e02130e734e252624b6009dee70821314b97cac474cbe2333333333333333333333334412786e9db664034ccccccac6 (start 50)).phase = .landed := by decide +kernel
theorem land_51 : (readLog 593 0x85ee801c2f7f4afd053948999899ada5ba1eb84938ce2bf6209a3ae4aa5ed1ec67ace068361a56a979039a5efc8e79e42dd94cae0b601c8b3029bdda54419e034ff62b376ae957803f6cf9234e6a9133b1ad9bf44859dbead3a4aa6be28dd52eb6c4db3192180627ee89d9eacf2c9f49e0bf08b1eecdd9ff6a1508e5004e308bf36f21abb45eb47c7f7208d012d8255326750670b49f5ada414227880ff9ce680b2d92ccb4abcf33333333333333333333333360314126f9e66008ccccccac6 (start 51)).phase = .landed := by decide +kernel
theorem land_52 : (readLog 591 0x9358375f65254cbdbfa1affc3ee86ede8822b60fe2931ce52e083c085ff227524004c1e6ee940b699d8677b3d1ab9b435077ce47f5185b2c593d650b67498c898df1e00e6e2154c140f093fed7eba9a6dd4ec9bc0579caab6d67fb51e5af8202c12bf81fb67f3122d3041bf256b1a97434c0896209e33541ec9abb075f33ad017979f1da7f44c38212851d705875de60702ba1996e304281ba7d983c8af8828cf3edcb870f6d33333333333333333333333333ab2e03129a66556ccccccac6 (start 52)).phase = .landed := by decide +kernel
theorem land_53 : (readLog 584 0xa824e2cd645d9d10aaa51dbac7dfbcc46a4112c2c3ce05ae01c720fd4578512d03e8ad74a00636d559deacfbfdce1acf711ce1feac6c228f626982bd790e93a07f0b31c741bd716be46e75e146d8e60e04d0763db0510f4ce01ee17ad90eeb58323ac149c8ae21ccb522464dfbe13a1ee49ac1f03b9952f3c7f85eb03dbb692660f3f74f63b1bec748a8ad9a63fc1b0ba61835716dc40ff96220b96494c70a77a3cd33333333333333333333333333333368863a41282d7b4cccccac6 (start 53)).phase = .landed := by decide +kernel
theorem land_54 : (readLog 581 0x10a79c9aa320ff9611992be9439255f196f60c61020044f2b60773971ceb3463d516b21f9e62c5b2037aa23ea04be8e4eeaa7024274c2ded54012b1f8f3f97525b4870558a18a8263e7216d519cfdbd099ef35653aebc88ea60e285d71883b9bbb82e3208eda47f0b974576562cb7b3d73c7e8bbef7725cc0afaefcc6021c4698931ee2c4f212b319adc29e1c68e7b472c64ba479ba9f3266a13dd4f32ba17235233333333333333333333333333333333c165f0adc07948cccccac6 (start 54)).phase = .landed := by decide +kernel
theorem land_55 : (readLog 578 0x14b2780d38151fcbea591a151d3e923c2bc54adf21e48a9873b95f457ded66d2d70da07895c327f254d136a3f7efec64561ea816b4b2b31223d18aeb116d2c7c5da17b16724cdd013089be5abda18006c201c08ec909a709ae10de9e1f3c2e6e151aa2f4d6307e99af3c606698f49ed1b0f36d707bdaa8b9890dd8e0cde97097d845672a5cb0d1b3363ae7d63c6ae104774359fd36b3e385c463a0ce1522d023333333333333333333333333333333334ae652c7a01436cccccac6 (start 55)).phase = .landed := by decide +kernel
theorem land_56 : (readLog 573 0x1d1291748b2d7be66ed4d57a4e9355db978d7bf0b3a9147fb9cb0a39a1e532530d21d4a19a7a9becb7aecb4fddba8682282ec4ee524163ff1e9f8469fa2305e46a6285cf146bea63198fdb09acac3bd589bdfb13dedb8c660141b2da1613929ca20e56d718bd54277958a60bf61dc82b6069d338b6a66b5ce23467a4d620884bc4b25c5d790fdff01d497e885925be23a75debdf7cd2dabcb483e4d5f9db333333333333333333333333333333333372663214558b3cccccac6 (start 56)).phase = .landed := by decide +kernel
theorem land_57 : (readLog 578 0xec9c9ed0041f1ee2fede3ae9b4ce01b00f3711e8183d126da77970ba6fede27c08fe403616ac313d8551374cbadfb9ae860ac5cabebd19b47864ac27d0609fc3bae536f2a43757a8fecaebaf27bc99fce4c7677db941c79f83586d18ad34c928a2fc58efd33288deb4e8cfd29dc5e039cc38480408bd773ea25267cd625316ec113a0cd2f5009651adc505a2ff57e9bf19a69e1f93c8d72c16193867233333333333333333333333333333333333333334f49dd5e5ee88ccccac6 (start 57)).phase = .landed := by decide +kernel
theorem land_58 : (readLog 569 0x5be230d95e9823db586de9b2986409d805c20cd80ee642f4e794c78328d1a0bb2581cdf6277961befcda3bfa8c1be3a7f82f6f3e7cc5d4a8e853929db63c45970af2fb3357a4294dfe1e6abab3a1c9e7b7782d428d248d3a42404b2dce6ff2b27cece4f2c380b830f961313cc9faf00232ff7773b3ae53af628b900ed96b14133199eae8528943a3a0d7244862cb1919e1ad202cf1568d53ccd3333333333333333333333333333333333333333337e1a4e50fd16ccccac6 (start 58)).phase = .landed := by decide +kernel
theorem land_59 : (readLog 575 0x1764f10bc7ff54ac4cf9e63f0d29694638bbd6605fe3126cc040a42cfc223532914ae6b733b69d4cfdd2dc4900009076b893a225b14cece0647d3a83c754f003a05dce13ec7bd832fc0cf5d37ca079a4b904fb0ba66aec1e641c5b36fd2981f418d062f4aa03f5e064fa54d92b79b5d8256ff06cd2d102fbd41b93cc2ce3a9f2440beade2452ebdd4a49b40257bc5061abca562f753a9694ed715b33333333333333333333333333333333333333333333faf0d0d7f83ccccac6 (start 59)).phase = .landed := by decide +kernel
theorem land_60 : (readLog 567 0x28deb5b10b66f545aa497215781672761e944cf112cf30de07782fe9cf1d8bc789a974d6186dfe7bd9177929f1da03eaf4689c9c068e8032edf5175ee42c1df843bef49513209f1403827e6ed2640620fb673413cc1ac218a2221dba6042642f1d63c285ccee1111c24e41e9eb423d08b4d21e5bd3c6f90fd64fde9216eb9a6825d4f08e0e039744cb58b608dbd352c647e1f03ecf4fd6b333333333333333333333333333333333333333333333338bf9405ffc8cccac6 (start 60)).phase = .landed := by decide +kernel
theorem land_61 : (readLog 572 0x14ff30299b84b17a654dd23fde32beb87c236a679a0abea273c83c337eaad265ec9176ebc3763326fc3355e7beff879ae4fde7fca21b109556810459ba2593ebe6c4570ee90395dbe6855cb38532897ffaf6a26ebc89eb89c4fa6f6f71920868b50ce82cb4f8dc72f8b57eef955ab15bc05eb1409f21c8aa5cb74f7c7f809ac0738222409cad0bc0e9ed10050ba77e13b1036646daf59bedd73333333333333333333333333333333333333333333333341fee00fff6cccac6 (start 61)).phase = .landed := by decide +kernel
theorem land_62 : (readLog 564 0x30a20ae63a456042802ef563f578bf26a2e22b053f1c14be065124347df3d955b43ca5e1f3d09504831e57348c37559a454a5e2b6b982f7c24054172635a17eb6f8ad2f7f452b4549efd2cd8d299bc19bb817623c7171a665b5e7893aa39d17cdd73a5b9d230de8244b32c4c2a08904eedb10387cdc63e35f51bd1c591b569d4aedb54f13022832746ea82bc8e371c88cf829770d15e93333333333333333333333333333333333333333333333335aa7aad553cccac6 (start 62)).phase = .landed := by decide +kernel
theorem land_63 : (readLog 566 0x6cfc8f2d73bd38b9c6193e9536ca48fd3b519f42aaca7f9bec9f62f4f5df16cbada4040ad371bdebaf43837c7774dea97d5195c8cb10dac9c5f6e1cb4a537d85894690fd2d5cd818bc52149b62df0fe4c02ba9bcb3f69b612c3e78c8081b886b3ecc445fa60b6bb955bcea76aaaa029346742f18b5bdeac96f48ae705d441d1d331315e173c27ab29b7da7f164feb3d7adcf6be4eb018cb33333333333333333333333333333333333333333333333344bc4bed08ccac6 (start 63)).phase = .landed := by decide +kernel

theorem win {k : Fin 64} {n c : Nat} (h : (readLog n c (start k)).phase = .landed) : ∃ is, (play k is).phase = .landed :=
  ⟨inputs n c, by rw [play, ← readLog_eq]; exact h⟩

/-- LAW 6. No start is hopeless. Every one of the 64 can be landed. -/
theorem every_start_can_be_won (k : Fin 64) : ∃ is, (play k is).phase = .landed :=
  match k with
  | ⟨0, _⟩ => win land_0
  | ⟨1, _⟩ => win land_1
  | ⟨2, _⟩ => win land_2
  | ⟨3, _⟩ => win land_3
  | ⟨4, _⟩ => win land_4
  | ⟨5, _⟩ => win land_5
  | ⟨6, _⟩ => win land_6
  | ⟨7, _⟩ => win land_7
  | ⟨8, _⟩ => win land_8
  | ⟨9, _⟩ => win land_9
  | ⟨10, _⟩ => win land_10
  | ⟨11, _⟩ => win land_11
  | ⟨12, _⟩ => win land_12
  | ⟨13, _⟩ => win land_13
  | ⟨14, _⟩ => win land_14
  | ⟨15, _⟩ => win land_15
  | ⟨16, _⟩ => win land_16
  | ⟨17, _⟩ => win land_17
  | ⟨18, _⟩ => win land_18
  | ⟨19, _⟩ => win land_19
  | ⟨20, _⟩ => win land_20
  | ⟨21, _⟩ => win land_21
  | ⟨22, _⟩ => win land_22
  | ⟨23, _⟩ => win land_23
  | ⟨24, _⟩ => win land_24
  | ⟨25, _⟩ => win land_25
  | ⟨26, _⟩ => win land_26
  | ⟨27, _⟩ => win land_27
  | ⟨28, _⟩ => win land_28
  | ⟨29, _⟩ => win land_29
  | ⟨30, _⟩ => win land_30
  | ⟨31, _⟩ => win land_31
  | ⟨32, _⟩ => win land_32
  | ⟨33, _⟩ => win land_33
  | ⟨34, _⟩ => win land_34
  | ⟨35, _⟩ => win land_35
  | ⟨36, _⟩ => win land_36
  | ⟨37, _⟩ => win land_37
  | ⟨38, _⟩ => win land_38
  | ⟨39, _⟩ => win land_39
  | ⟨40, _⟩ => win land_40
  | ⟨41, _⟩ => win land_41
  | ⟨42, _⟩ => win land_42
  | ⟨43, _⟩ => win land_43
  | ⟨44, _⟩ => win land_44
  | ⟨45, _⟩ => win land_45
  | ⟨46, _⟩ => win land_46
  | ⟨47, _⟩ => win land_47
  | ⟨48, _⟩ => win land_48
  | ⟨49, _⟩ => win land_49
  | ⟨50, _⟩ => win land_50
  | ⟨51, _⟩ => win land_51
  | ⟨52, _⟩ => win land_52
  | ⟨53, _⟩ => win land_53
  | ⟨54, _⟩ => win land_54
  | ⟨55, _⟩ => win land_55
  | ⟨56, _⟩ => win land_56
  | ⟨57, _⟩ => win land_57
  | ⟨58, _⟩ => win land_58
  | ⟨59, _⟩ => win land_59
  | ⟨60, _⟩ => win land_60
  | ⟨61, _⟩ => win land_61
  | ⟨62, _⟩ => win land_62
  | ⟨63, _⟩ => win land_63
  | ⟨n + 64, h⟩ => absurd h (by omega)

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

end RealCraft
