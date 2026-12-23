/-!
The simple craft's rules, and eight laws that hold for every play. Core Lean 4 only, no Mathlib.
This is a copy of `src/lander.rs`, written by hand. `Replay.lean` checks the copy against the Rust.
-/
namespace Lander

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

/-- Sideways push by tilt. -/
def side (a : Int) : Int :=
  if a = -6 then -19 else if a = -5 then -18 else if a = -4 then -16 else if a = -3 then -13 else if a = -2 then -10
  else if a = -1 then -5 else if a = 1 then 5 else if a = 2 then 10 else if a = 3 then 13 else if a = 4 then 16
  else if a = 5 then 18 else if a = 6 then 19 else 0

/-- Upward push by tilt. -/
def up (a : Int) : Int :=
  if a = -6 then 0 else if a = -5 then 5 else if a = -4 then 10 else if a = -3 then 13 else if a = -2 then 16
  else if a = -1 then 18 else if a = 1 then 18 else if a = 2 then 16 else if a = 3 then 13 else if a = 4 then 10
  else if a = 5 then 5 else if a = 6 then 0 else 19

def start (k : Fin 64) : State := ⟨0, (20 + k.val) * M, 150 * M, 160 - 2 * k.val, 0, 0, FUEL, .flying⟩

abbrev Safe (x vx vy tilt : Int) : Prop :=
  -240 ≤ vy ∧ -120 ≤ vx ∧ vx ≤ 120 ∧ tilt = 0 ∧ 112 * M ≤ x ∧ x ≤ 136 * M

/-- The only way the world changes. -/
def step (s : State) (i : Input) : State :=
  if s.phase = .flying then
    let tilt := clamp (s.tilt + clamp i.turn (-1) 1) (-6) 6
    let b : Int := if i.burn = true ∧ 0 < s.fuel then 1 else 0
    let vx := s.vx + b * side tilt
    let vy := s.vy + b * up tilt - G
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

theorem side_le (a : Int) : -19 ≤ side a ∧ side a ≤ 19 := by unfold side; repeat' split <;> omega
theorem clamp_in (v lo hi : Int) (h : lo ≤ hi) : lo ≤ clamp v lo hi ∧ clamp v lo hi ≤ hi := by unfold clamp; repeat' split <;> omega
theorem tri_pos (n : Nat) : 0 ≤ tri n := by induction n with | zero => simp [tri] | succ n ih => simp only [tri]; omega
theorem tri_closed (n : Nat) : 2 * tri n = (n : Int) * (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [tri, Int.mul_add, Int.add_mul, Int.natCast_add, Int.natCast_one, Int.mul_one, Int.one_mul] at *
    omega
theorem tri_end : tri 2354 = 2771835 := by have := tri_closed 2354; omega
theorem up_le (a : Int) : 0 ≤ up a ∧ up a ≤ 19 := by unfold up; repeat' split <;> omega

/-- What is true after `n` inputs, whatever they were. -/
structure Inv (n : Nat) (s : State) : Prop where
  fuel : 0 ≤ s.fuel ∧ s.fuel ≤ FUEL
  clock : 0 ≤ s.t ∧ s.t ≤ 2354
  tilt : -6 ≤ s.tilt ∧ s.tilt ≤ 6
  room : -(8140 * s.t) ≤ s.x ∧ s.x ≤ 339968 + 8140 * s.t
  sky : 0 ≤ s.y ∧ s.y ≤ 614400 + 7980 * s.t
  push : -(19 * (FUEL - s.fuel)) - 160 ≤ s.vx ∧ s.vx ≤ 160 + 19 * (FUEL - s.fuel)
  lift : -(G * s.t) ≤ s.vy ∧ s.vy ≤ 19 * (FUEL - s.fuel) - G * s.t
  fly : s.phase = .flying → s.t = n ∧ 0 < s.y ∧ s.y ≤ 150 * M + 19 * FUEL * n - G * tri n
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
    have hs := side_le a
    have hu := up_le a
    have htri : tri (n + 1) = tri n + (n + 1) := rfl
    simp only [FUEL, G, M] at *
    have hlast : n ≠ 2354 := by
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
    s.vy ≤ 19 * (420 - s.fuel) - 7 * s.t ∧ s.vx ≤ 160 + 19 * (420 - s.fuel) ∧ -s.vx ≤ 160 + 19 * (420 - s.fuel) := by
  obtain ⟨_, _, _, _, _, hp, hl, _, _, _⟩ := inv_play k is
  simp only [FUEL, G] at hp hl
  refine ⟨?_, ?_, ?_⟩ <;> omega

theorem foldl_over (is : List Input) (s : State) (h : s.phase ≠ .flying) : is.foldl step s = s := by
  induction is with
  | nil => rfl
  | cons i is ih => simp [step, h, ih]

/-- LAW 3. Every game ends. No play lasts past 2,354 ticks, which is 78 seconds. -/
theorem every_game_ends (k : Fin 64) (is : List Input) (h : 2354 ≤ is.length) : (play k is).phase ≠ .flying := by
  intro hf
  have hi := inv_play k is
  obtain ⟨h1, h2, h3⟩ := hi.fly hf
  have hn : is.length = 2354 := by have := hi.clock.2; omega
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

theorem land_0 : (readLog 645 0x2cc2c78ca877566832a273c3c9d09415c0d85db283483377224c9cd475ef48fb4c0e655f8fd9ad67c8ac3c2be8b67906ff38c1bac42f515daadb1b9686cc6dce450806be3e2f60d649ecfd105167cc5cdebaf38b98463532467a8c6479da58d67ac2c97e989623a2ed0775a39b55e2c30429514b83fc0796e3f2d14b70fe386284eb0f5fd74eab379d2b60c1e534bd8f08abc19df86ed83c38ed0546ede1e68eb143a5ccfec7625669fddab3333333333333333333333333333333333333333333333333394f61043adb7046ff6cc83e6 (start 0)).phase = .landed := by decide +kernel
theorem land_1 : (readLog 643 0x140766dec4f6e07256d9c6766d605df18768f138ca9a57ac3b7c4602981acbc332a4c36e4e47537495de02d8d199bab1a12ca709477c85d0fb06bbf430f8494031ebe5db164fdf8d8046b8c758e5a10b9313b1ea8a1a77316ff47318393e853c283869592be41567df88bd96937d693bd57a800b167da5df70b09820886c0c30a32be93164087f851d440c3888b1722ed0c0161636a639cb0cca06e9df622fd245c77827b7308a92f855ab3333333333333333333333333333333333333333333333333394f61043adb7046ff6cc83e6 (start 1)).phase = .landed := by decide +kernel
theorem land_2 : (readLog 646 0x2a36fe11f5d269faa0d9bbfdf939b9465aa7336876b61fe53ffe70109108e53e44bf105d23184af2b65633b721e3f7d19c1989babf79e7957a38e9421ce2582f9f3bb1b0acf6972bf6592b8f2e8f5afeb4328c4f5b1de3c50e0b84c25fe45fd11e69eb67de54cd6d21e1df8a6876bfebcdb2d5bf70f1e0995f697decf29873e99c4c70579356dd4aca8d417cf739a4c7c1ffb8b6d1ee7439728f7158c7aa7bdcef03995b8c0773821eac4b8f3333333333333333333333333333333333333333333333333394f5f641a7dae572b6cc83e6 (start 2)).phase = .landed := by decide +kernel
theorem land_3 : (readLog 644 0x774ba274c6df3b5eb27827a296430b8d052b6e4926fa4e313399f80acc7ae17c8563f336a52bc72ccdaef53ec2d2dc83451306bb9ccab57e183d6e061b7125e0895f9fd2f2e3ab265ee4a1072a0a2dcc8d8761da07ef551d79c84e317b7e68d8a975b2d1650f96d2dbbaa9eab5d5dada18e36db7ed9feb16cb096e5685ab8e08452e32b26629f71aa0870bf64251f6917f634f4c6f612376d86f21e6322f69ad78fb5b8c0773821eac4b8f3333333333333333333333333333333333333333333333333394f5f641a7dae572b6cc83e6 (start 3)).phase = .landed := by decide +kernel
theorem land_4 : (readLog 642 0x35052bb976cc6c1cb01cce1c871bafeab283736ccbfddb17f6179b516418be986ee7c19f72b0e6ceb123c6660b51361a0afa170f68bd42d7c6544469583f77ab63a809fa7c9ac45311fb4ed135066ce84677b6f81e30764acc5f4031b7cb834f85d0585c516f2b9c048913b4715a7d60470b14c655a548f02a5b764c2f858441611f4d51231e5367f83d1426532cd0840edf91600a06fb52b3ac841809f367f8aa37693cc31d75eac4b8f3333333333333333333333333333333333333333333333333394f5f641a7dae572b6cc83e6 (start 4)).phase = .landed := by decide +kernel
theorem land_5 : (readLog 640 0x1790b65d773b5b3deeadd6f173396da522f9dc78c5a79bf320579d32d4de51279e515f12c0d54004da7b1e7a91427f19698676f710727e2e91a3e5b84af80c65bef5000a953d5c6d8abaabd7f47a441296c826d499add1be5620c566d9e1679c41548274cdd0e9e8b5bb2d00982ad0fef19025114b41a7b890ff43a0ecadc5bc69f0e56380c3f5fd3bb1af33edb34933d76cfc96053cb6a1a3432285b5c8f963b9239c3273f78e316da333333333333333333333333333333333333333333333333335ecdc059eabda9092b6cc83e6 (start 5)).phase = .landed := by decide +kernel
theorem land_6 : (readLog 638 0xa791effd4d79eacb13c057040a049a06d218882f7cc2116a5128110579a5bd6c609372bd18f6b7e9546d942267cf1f63659e3ca0fd02cc4477c9d26936605f370c8175f1b4dc1c6085bfea01284b793dde53f29d5ef44829af9be648edc981e725a569f233ac13658bbffb3f91ae47c24de8586e60fc7f25b6aa0eb2fe4ced823708ce64b3125c96984cd47cbd2dba65c92860053cb6a1a3432285b5c8f963b9239c3273f78e316da333333333333333333333333333333333333333333333333335ecdc059eabda9092b6cc83e6 (start 6)).phase = .landed := by decide +kernel
theorem land_7 : (readLog 627 0x7c53b822d8cb3617d7b68186dd83ff3dadcf0b25255a510c3de74538356d57d8dbe9b28f0f6ed76c8f96b98156c7e3134e32f5cedbc4488648c96d255bee7d6197600532281d8543d1e3443e39a6cdb8ec7c759e68560ebf9e6f79c10a1aace1f2ef1515c5387302e2ccb68d32998893de41bac48f28c281e11883ce823f060f9986e2c203cd450a0e79a3e6ceead5ed0c5e777d6436d52565a272c882b1ee69bbd59b1305b333333333333333333333333333333333333333333333333357dc46196ed7bcfb2b6cc83e6 (start 7)).phase = .landed := by decide +kernel
theorem land_8 : (readLog 625 0x3741357bbee5033d27670cb191478f00d5f6b56619df2a5641e8466a511e23b59698c3ee6c1ce914901a9d64d6b8386655ee807c164551074bfb29f68ff41c3839490ac47c90253a4ac37e3e388f60d3ca27731716e63fcdbb662499278c65f23790b8d42a9c4b8b86951e2f511ad38a993c02d964c417f10637c4720f8dafdfb0b08cdb09ce2f2b2df6dd4e4c6ac59fc5e777d6436d52565a272c882b1ee69bbd59b1305b333333333333333333333333333333333333333333333333357dc46196ed7bcfb2b6cc83e6 (start 8)).phase = .landed := by decide +kernel
theorem land_9 : (readLog 620 0x1600324de077acef1274f50fbe948c91205a3db153bc4c25fff93db5e6fec860a999745027993958179be4a4cabe9dfe4fc321665f5269c4f5c943ee20907683060310265a8d3f9e0ff583bc86f3263e1048381d9898d99a8e696f89a2ed49ed8551cb4ffa3612c7c24a9480c421cf4e077154760548a966b4cdfa071cac75598e3a9ccaca8e395a5d76d0ed5c9c29e81bb868bb8679624efae502b1ee69bbd59b1305b333333333333333333333333333333333333333333333333357dc46196ed7bcfb2b6cc83e6 (start 9)).phase = .landed := by decide +kernel
theorem land_10 : (readLog 621 0xaf5c88ad6e8480be9b55d13bcfbbd3804ba58d6e42313432c366679ae7f1c92c444862ea4cae2cc33abdf4175f8ffae7aa1a5e7843a255bb3f2667c6f713a6999aa3ed09c16b96e43156a7ae73561713833a977661159f4bf83058f2df0b4e85c4a908253d3ba2bc82952009173f09ca37f256601388ba8891020af87f08826c1defbf022b10270e52e4ac8513e2198cb0cca06e9df622fd245c77827b7308a92f855ab333333333333333333333333333333333333333333333333357dc46196124a1a9fc8cc83e6 (start 10)).phase = .landed := by decide +kernel
theorem land_11 : (readLog 622 0x3140064eb56e346d36f42f3e135811215f741edc6394d50d248fed0473b246e342e79cacb6a2f5934713459e93869cc3fde6a4ae39704d965bfc05a052fc3cf2a7d6104beaff2de846fc560e3f4cfdcc61bcab4ab7bb0aaaeef4a4654ccb9797c7fd21103d49e8515167ceb7158d0fd0fcfcdb56faa87c16344844b048d2e1fa43de2c3614b90ad9d45b8c575e20e9f09a8f7158c7aa7bdcef03995b8c0773821eac4b8f333333333333333333333333333333333333333333333333357dc3c589ef2160b048cc83e6 (start 11)).phase = .landed := by decide +kernel
theorem land_12 : (readLog 618 0xcfd1ed95f75ebf39e6a70689fea4d5237d2fbc099503c355434df578399b98217ce9378ce0096c67f2e602f968d769245d00979d37a24efd50c32215f8baa6b5db32d748f3572a6bf05f5a63902e6d0ca6016ca3bb2fdbddc74db83da282b64a2e75e918f89f12cf52b32b87c719cd552c0ef31f81d437d1cf37fb99060326e85933c8947f9006f2f75758a48a961a1586f21e6322f69ad78fb5b8c0773821eac4b8f333333333333333333333333333333333333333333333333357dc3c589ef2160b048cc83e6 (start 12)).phase = .landed := by decide +kernel
theorem land_13 : (readLog 614 0x1ecaf493b7fbf00065ab28320f42be1134e06ffd53b3c7d19c783baaeb8a1e475b79ea1efef56c2d814a6050a9b4a3dd3a26ff9d1d73d5259129973b0ad4b81c5176380d91c5a58c257ce2541d8a5ed815010f35b462d14c7542b32702e2c68afa58e45a7e0d6c1c44719f066e0e3c544b10f764648b61ab95fe65fa366d3c010fc2b05c4abf3118814e0c3592d3bc86f21e6322f69ad78fb5b8c0773821eac4b8f333333333333333333333333333333333333333333333333357dc3c589ef2160b048cc83e6 (start 13)).phase = .landed := by decide +kernel
theorem land_14 : (readLog 608 0x8dc53ae4c3aa5fd9894af0e1019e9f48851ae04bb5d4b613da7ea013822dc5d2d83b2f181e13e369f7bd09ef86223f9221dc7a8df9934f785658b3d43dd9a738300422c7aa36761c3c87fa9b318452ed365948aff3aa04381f95efd0b072d6584bc5b851c1d444f490f7999269724f4698fad5aefbe4d512bba358b4a6aa31f2a36821129b31e00efd8fe447fa1a2c34ccfccefc42e0b239c3273f78e316da3333333333333333333333333333333333333333333333333438d2821b8071f637048cc83e6 (start 14)).phase = .landed := by decide +kernel
theorem land_15 : (readLog 603 0x1e5fae70da228bdd6f01bb632a25b3fc6d84ceff90782bd9ccf8c305c8ab40b666eb332fa4816ceba54239e7dc4806c05cfcb77c5b76c99c7365f16bbea53df9942a29eb761c41c96c56b69d2c7b9fcb51cf3f92261796dbe5421f7b1f886bcb60b920c5382d75c2b889a1fe4c3ba5b3189fb4b2050009be0579a6dd87ea5d82fb24e8adae118f525c59401de2432285b5c8f963b9239c3273f78e316da3333333333333333333333333333333333333333333333333438d2821b8071f637048cc83e6 (start 15)).phase = .landed := by decide +kernel
theorem land_16 : (readLog 590 0x77e0b86b4fb573b0a2e9c0bc24a57bcd52c514d8fe6db050343183091ba322a693b57d1756c2464b6932bb9a62a8c38e42a51da458095944ffd7497ab66497ed261c10ef29c4258591dbbffee48d95659d5df7e9ae601c4713730ebbbb48f54433520fc2b313a83ebb32677efc8859da3a1b286b96d2f681de18a8421b84eb4fc555bbd75b6128c2a6b6d52565a272c882b1ee69bbd59b1305b33333333333333333333333333333333333333333333333340f29a498990e6de3048cc83e6 (start 16)).phase = .landed := by decide +kernel
theorem land_17 : (readLog 586 0x1f91685969719d94856aa5df1a8c0fae8fc3dae6b2b0e6609353b536d6ef3c34454ada1ab6267d642d1a74d7ccd104107ee9f62033bf658e471b88e1ba105b4fbbe88301e616d157d776263bb3a09cbef7d9a63d1b6d11f8d27407b044854b661ce18ba40a2a0d2b032fd4dcbeca5a83e8f2a51512cbadf93671dafa5855e753119d6df22d4b460226d52565a272c882b1ee69bbd59b1305b33333333333333333333333333333333333333333333333340f29a498990e6de3048cc83e6 (start 17)).phase = .landed := by decide +kernel
theorem land_18 : (readLog 583 0x5bfe578a6e1e18e16b84e3b25eb1374fc5e61090e0eaec5cf0a8e123b9a48d6be95df4399ac94136cae89bea719bd851a07673e6ef8a8e27f830a21bf3c82153016505c7e4fbb7591f93e79d29c7f3cb042d1f5ac800f58133b0ca21a61982d3ed092f0f192b21f0a42c21e23cf25a7ab126300157ad09d2e55d3d3a439a4bbe02ea3225c0dc8f65d52565a272c882b1ee69bbd59b1305b33333333333333333333333333333333333333333333333340f29a498990e6de3048cc83e6 (start 18)).phase = .landed := by decide +kernel
theorem land_19 : (readLog 582 0xf54c1ef1cd40e81dc4ccda259e1fd63352babf888ab07b2db94c5e95214fb3fb9f49eb9b4350e70d0e53a16e3df3f97b58a4fff8fe5a1d44c7e58bc85242eebf1bbca8ade618fc92c2b14a02dcdc48921ea82318a57ced66bdc265c62de7cc8f33be4715e5b84ccdc5cd38e047da024b590331a88176e3f6f961467b12af1016a5871eff0e5097edde1e68eb143a5ccfec7625669fddab33333333333333333333333333333333333333333333333340f29a49846dbc9fbeb4cc83e6 (start 19)).phase = .landed := by decide +kernel
theorem land_20 : (readLog 577 0x348dd240e8fa034dbe11708a67c98a7da9d8e279ee3787a9da4de099eb7bad4d845b689288e84e1d8dd09f959387f389a52fc97c39a4a4106f21df708d19f6a09941472aa0d4770c8a392d928fa73791e083f581f282826d36c4f1a12882f7861302dc6839ca6957bdab6862e1c436fa8f820c6667a3992b10ae7f2d9a16d2c3543a740fc7816cf622fd245c77827b7308a92f855ab33333333333333333333333333333333333333333333333340f29a49846dbc9fbeb4cc83e6 (start 20)).phase = .landed := by decide +kernel
theorem land_21 : (readLog 578 0x314188e5fbec1d71f337956cc1e70f3348d6488af3d6ef13cccc76c078787879f39c90cc8a7ac98dba037ddd7e4f7e892f20d1c2a2c5affd9a6ba8d82015727e3763c33872d3467144139da3b20d7bdeefa58f9b4a29af11270763268ce37835034e3023e5996dc1b04992f870047e78af13cff69dff3b50995de1e6b52541dde300b6586f185684fbdcef03995b8c0773821eac4b8f33333333333333333333333333333333333333333333333340f296a13b9ac84421b4cc83e6 (start 21)).phase = .landed := by decide +kernel
theorem land_22 : (readLog 572 0x14bbea496b9dcb47a88872fec1d36595429b83356a65e2d6637f4d9d9eb3e8a47c4ac9814d0837ce30e23b4c701089dd73e110fe684fff049f9b9f6c7345d9b2f500364f132f0488b7d2adb098a2d69c70a0f8ad0074940fb3584ef4920232249305fee858563cc2d522fd23a6b50c41610b393e454d302030f89daa3e3c6154f4bc2a3141c35769ad78fb5b8c0773821eac4b8f33333333333333333333333333333333333333333333333340f296a13b9ac84421b4cc83e6 (start 22)).phase = .landed := by decide +kernel
theorem land_23 : (readLog 566 0x1d2b0a62b5c3e267e09e8bf7dbe6ba4a32cd01c58717b130fa6cffe6f00e59069cfbda060c0f10751f0d8e13e035732b1cfa07628a6e58666889cdc91096afe55f916b7cea59d80a34af9928f16c5e8fd118ae0376a3cb9b46ee0d64e12b7f667550f089a7fa1f749753cad297f523c4b32142b688727fee3b85afa6317e6dcccc79a0ab5e367f8aa37693cc31d75eac4b8f33333333333333333333333333333333333333333333333340f296a13b9ac84421b4cc83e6 (start 23)).phase = .landed := by decide +kernel
theorem land_24 : (readLog 557 0x404c4cce32b7ae22f0f0ba48cfd75915b1d92dc4c1aeb25e27de0eba6afc242372aa7a42f26f07d29622ba9b7562f38dff1a2e1b8d1c4b7276a50c3e05afd7c3c449638ffede78a6d6ed56d2d71620a25c49a98474704304673092c132c6a1445e8df7736f68c8c44daf7c36b2220fdebbd8da8972886acc4b07ba7f02774a8b8d0e27f963b9239c3273f78e316da3333333333333333333333333333333333333333333333333954ef0ca502abc54a1b4cc83e6 (start 24)).phase = .landed := by decide +kernel
theorem land_25 : (readLog 554 0x4cb923333c09e8eddedd28f8ab6defdb606ba90552557ebbb8bf3ebde73fb7489d710b81a0f3af6aa79556297932d9e9c7c98f61b5a5ef7fd239971b973baccdb9896a30958369c1e60054950d14469920849389ed6a4d58e587c477066e6e739e163a106cfcb186ce68426d76c0d0e52cc3e327b151e4820822732d27b242eb74e3e963b9239c3273f78e316da3333333333333333333333333333333333333333333333333954ef0ca502abc54a1b4cc83e6 (start 25)).phase = .landed := by decide +kernel
theorem land_26 : (readLog 542 0x17a8fa07626d87bb6c8f57c22c1ab3d1a1032cd2b667904aa2c13bbcfcca365db84d8eee89858cc0957e076849627613852720d05153b3d3c131e3ebee3707a8d73c48c39d1789102e4c2b927f2446fbb401af2693f3dfd0febe1bc586e4dca60f231c61b4ffb64b897f8dcbf716751326b86a1ac7bc29f4992c284beb3b2f0f6da2b1ee69bbd59b1305b33333333333333333333333333333333333333333333333385af9db93965693521b4cc83e6 (start 26)).phase = .landed := by decide +kernel
theorem land_27 : (readLog 541 0x19452640a0df2a9a0e1408fd29741a2370dfdf6231c3af266861210cf67c5c5e519718f12ea76e1af1f4dd450766c91d7656017ba4ccf3e5117bb829ac7cb354eb1f25fb8660231ec2938314eaa6b41f7341ed8d5e4a6e4d865524f75ea963dcd970f9ff9c409da2eafe4df9a334e81ec9673fa3518c3398ad040638171f3b73a1eb1ee69bbd59b1305b33333333333333333333333333333333333333333333333385af9db93965693521b4cc83e6 (start 27)).phase = .landed := by decide +kernel
theorem land_28 : (readLog 543 0x2a8549383de9d70ff5340a402ed6128ea7fe540ac7adadcdf5e94fb3b89adacc3ce8f1a205f738c03dfa63e442f8172f886f94d07d87a35c72c9fc4c92858e8bb084387a5d3481b89afe556122f5d491b1036eb7963bfa7fed152406b2f9c031ccbe541b165c345ee04e64c564809866afeddba7d75553bf8ce697fc4e1d145472c531ee69bbd59b1305b33333333333333333333333333333333333333333333333385af9db93965693521b4cc83e6 (start 28)).phase = .landed := by decide +kernel
theorem land_29 : (readLog 543 0x8b9224b2c739cced6ef288ac56f79751e71d85e10441c1c73bd6a22f23ff3f9ae64f80203eda6967829e1d1162a9e3c79b0612677c9d463a46360d02dd72dc65b87e6018b3ecfb3638942f01464851151639dbdc95b29ecd9d55cd7fbac8f386837ef0fd774d274d1bc9b240d67eeef4ae9a9b3b2344d5575d2bfcfa093201295778ca7b7308a92f855ab33333333333333333333333333333333333333333333333385af9db91a926bbe783ccc83e6 (start 29)).phase = .landed := by decide +kernel
theorem land_30 : (readLog 545 0x13a089cc72c98b75ee16deb56ea5ec842a3ba5e027f0d7f71c4654f0b64731c5dcc59ec81c851c1a098c3dde7219de50030b7224ffeed9bb25fdfafd9ebe1d506f8c36f50c059ce52c28cb490882c9122ac4009f56baac841cebbc9a4739e026a75011f1ff254e20c135c066818ee71da5926bd43d47462de80496cdc6f8944ec71e6eeb40773821eac4b8f33333333333333333333333333333333333333333333333385af87c765a0b198ca3ccc83e6 (start 30)).phase = .landed := by decide +kernel
theorem land_31 : (readLog 544 0xff7e7d8947c3c980c3f6c06be07ba941a38f5166d46583b82b739ced8753cdab46361ded62f0227380a07fe2091692ced6ef3ed414a98b5a871df1c0627c048d27392f47813467712e96d25596889f42528a65ee48eac5a5becca9ff82d080e5c0e6d3d31f038391719b97a569d11ca2dbebc8eafc136235cf98180e69291aa683d30f68773821eac4b8f33333333333333333333333333333333333333333333333385af87c765a0b198ca3ccc83e6 (start 31)).phase = .landed := by decide +kernel
theorem land_32 : (readLog 541 0x190f5b2cf7897341da4bdbd212644fd66df693d16d05e1909203069037ca853230385aa55030e13fee08691edce6bf796521ca4a1a9c9a546e256f11710c1ce439b3ec371523a67e0bfc50bfa0cdc1716964ada84dd4c0bcf7d135830a234a0b8789872be7b89cae8192e85e51adb3685a793d66dd5d0a1b87b022cc6b7988d26ad539a773821eac4b8f33333333333333333333333333333333333333333333333385af87c765a0b198ca3ccc83e6 (start 32)).phase = .landed := by decide +kernel
theorem land_33 : (readLog 533 0x2c1c8f0559336149781f750f8809b957a1048eabc0328a61aeec522cc8cf69faa878dd5180caaf238b25bf70df9108e7c26e0811ee625119a41d3a99b5b038296b5bc7102276ea1121a0bca1d6f0b164cb104479d2f5ac4da659a272c607851f4e197263c4809cf11e2e411f5c88475f46b050f03cd5babba9375946dfb2a7ab73c13f78e316da33333333333333333333333333333333333333333333333357fd9a4bde10069fbca3ccc83e6 (start 33)).phase = .landed := by decide +kernel
theorem land_34 : (readLog 531 0x139aea3b4416d5e7c39ed1a735aaf572c3431aa267db7be6ff7892c494ba4b11a8c847820640bff99aa4afb74db7c685b03b448a3d96e3b1eaa1ab79be0052a67ea784df6a71522a78e463efe8cbfbca31ca11a8a85e99a66cf122f889b51d3e917346f5765873bbb9404dfbbf456a7eccd53b14a4452c1f7059ebde34b8424fe70ff78e316da33333333333333333333333333333333333333333333333357fd9a4bde10069fbca3ccc83e6 (start 34)).phase = .landed := by decide +kernel
theorem land_35 : (readLog 543 0x386275e21d89714a12dcf0401272187fb737b240669b9fc21889d61117cd3183b5a1d7089d5f4a1793fc816a51704bf89489dd15b8b80623d714761d6b5b5b69a6cff518a28deaa3c8f1d22e25cab78db52154b318c5da572ddc0039853d41fa7ee2a436f9f7162a262b37ab23d9ea7970815caaea58b8fb377159b861b23f1117814ec118418d9b1305b333333333333333333333333333333333333333333333335221db2575860773eca3ccc83e6 (start 35)).phase = .landed := by decide +kernel
theorem land_36 : (readLog 544 0x1524bf22dd32a38837fc394c64109d1531590e67d4f15816b68a7f2dfaed89b43528d0e8f9563f86b13299a4e25742effb5f3f12bd456b6753f3742449ea1d144c5ac3c8c0b9f37e0a98f309e485c372b2a9d11c27bebe88e4bbb8f64f4a00145e353a5bbd00619e02da0c69db08c0f7bf83f0cb7816b43d324ba8d349925cf5b785ae6601e2cb49b1305b333333333333333333333333333333333333333333333335221db2575860773eca3ccc83e6 (start 36)).phase = .landed := by decide +kernel
theorem land_37 : (readLog 546 0x75c58784e4030d9111a0cca496514576d7ba97bb74a66a0051952b0c5d93c4eef527bf1fb5ee2d75d6791388982f595831fcafb921c9ded127331bd12a381b03d26aaadfb4f020dbbbf112bbfe43097085662f199555033c8e88b6f9914270688b4457ea62f2c838a0cdb96310efdfe678ca766824a820adfc211025b86ed90d4c52885131dbbe153b1305b333333333333333333333333333333333333333333333335221db2575860773eca3ccc83e6 (start 37)).phase = .landed := by decide +kernel
theorem land_38 : (readLog 532 0x75a17d639889036e95a93828e7ed3e630994b251347e3b74cd16c018244b7def3d6b9fb361dee71b52bbd8aac564379fa32d0dd3685e17024e784ebb14d2b9784b0fa7e6ed20f18d5781f146778eaa28deb5bf71410ad2739f08b37d776eb1a75e45201cf1b198ba85f6135e8a8d14d8d171b7782bf84cbe118b8f97347df243b361a6c85fddab333333333333333333333333333333333333333333333335221db2569f6e8676d16ccc83e6 (start 38)).phase = .landed := by decide +kernel
theorem land_39 : (readLog 530 0x3447c5f3603ce514b44b3c4c462a4a30d638f1c41533742625bd246e2f5afec90368d0c0e0fbe0191c7da1f7012f6fb8a7f5a3cd24ddb4ddadbae20eaa5503300b690f2427595fb77a4f5c4dc91ad6261bdfaabbbe2dd6e6ed8919545a08307c66409e4bbb03ff2d17ff080f2ac5ff2516728fe4afd6958013f0241363be2cac19aa7e55455ab333333333333333333333333333333333333333333333335221db2569f6e8676d16ccc83e6 (start 39)).phase = .landed := by decide +kernel
theorem land_40 : (readLog 541 0x3e0805f8c377fdba5f65af41aaf8bff21ea9373aeff2780d6dba0bb657a5e3e273b669f4f0e729818a40fcb1660014de32bb23b8ada4989f429dcfd5f53617ee09f7efa90919d2ba6349b5ac4e22410d56698d1a3b9346c9bfd524ffdd118853fd3ac8703cf43dc1dcb97ba67aafa61c85b381e3a3ea139250b8f13e059d33aa194babbd60eb328ee28f333333333333333333333333333333333333333333333335221d2eac61c42994bd6ccc83e6 (start 40)).phase = .landed := by decide +kernel
theorem land_41 : (readLog 565 0x4dc81bb1e4b5066a56f795644665f31e5f6b370158a763ba0e51a410e191473f05f453ab8a69706af6ffda6dc4ef398de541d518c1a9188ca216e79f3471f7432f91b5699095b9a830cbd3f30c9ff0646ecb13ca1238bcba4af02e8d7f37cb17768ce08575554120bcc4944769b0c3b116fff7eb1384c0311004793cdcc25e6cdec58c047f673b34d859cc9a7af71bb91cf333333333333333333333333333333333333333333333335221d2eac61c42994bd6ccc83e6 (start 41)).phase = .landed := by decide +kernel
theorem land_42 : (readLog 550 0xb59decaafa4ac6c05ee8f334fcdb4b18fefd407d79c75a8ef1e6b441f59c9ceb0b87958c7a76ce1c07f26a77cd6a88496d2ab8bb97d3019234a16c0175f29e12f2ddaadc0696360d8a7f17b244866d8b7ffe25dafffd3791589bdba6d076de0cc8be69f7ba4550aebac11a33de7d189d13bf5cf6f0255bb777068dab4b69c757e4a162abde4083d87e0f26a37333333333333333333333333333333333333333333333335221d2eac61c42994bd6ccc83e6 (start 42)).phase = .landed := by decide +kernel
theorem land_43 : (readLog 558 0x1846942335ee09415da2b0829cbb038626f067a84dd9c4297765768526c774c6d7630d5f798ff37e71a9f120df4244ff27dd1acd8a477826a6e18417f17a08f53ea8b5818bc4ced7f6a2dcdd17bb01803bf29ec37751e72ebd5cc24e57ae497330d5761648f9556fbb6542c7621b357c462786cf7b909751a05d2ed31c97af944c9855aac0f5d9d1157c2e1a4e4e21c2d3333333333333333333333333333333333333333333340ff19dc7346027be6bd6ccc83e6 (start 43)).phase = .landed := by decide +kernel
theorem land_44 : (readLog 572 0x1b7eb57c2c2760e07dcc8fd035fc8171a272d9875ae0cac2d9b3ea7cb08114c9ea1177b6a67a0bffc4ce09492a8833825aca7570c8f7c07d7dc4210802ad043ec452c8928c552e3e6c291d2e50a81d2d11cfbdac71268697ce5a810abb8e2f6727a989b6e97d618f56122c527d83783449b67994c7a08079df1ea5e46b36401137d32ebd84a8830ea316c18483f7ad83e8db7339c02333333333333333333333333333333333333333333340ff19dc7346027be6bd6ccc83e6 (start 44)).phase = .landed := by decide +kernel
theorem land_45 : (readLog 582 0x63c53d207f798e67be124d8eaaf7f37fe584fb0fd4d05130f5f6417d87a5d389e4d759affef30be47c1e7cf240699ac5663e3f2793ce16363e810183936f49e7de76f1a29709e0b5c02206433b4697f67c19e5c1bae4000eeb21032555e431fa68b32a7260869d162325c0946cc8d76a763fed635faa22b197414c80cf73e92871e41ac34b96632ad1d4c14ff5654eb6766cc8031137e63fdcd333333333333333333333333333333333333333333eccb22e0c1242cb78bd6ccc83e6 (start 45)).phase = .landed := by decide +kernel
theorem land_46 : (readLog 594 0x7c54dc55563bbf04ead308379f688e3299d185649e47660d9f5c262c0fdd880ce15888f948592494af47ed19e02fb9d95f2b9cb2e9a1d0bf8b1f038f78e9ba5f4dcdeca44faa8a75d7a68886e1afdf3e36e684998e3256a313c7f8b723a2e4f689c0fdadb95742acefc4ab437c8b86813582c2fbf13fefa086ee4ce9d378f1fa86a1937064ea65a931ad0746ac95c2f2696edfecbd6dd54de60128e8c3f233333333333333333333333333333333333333333eccb22e0c1242cb78bd6ccc83e6 (start 46)).phase = .landed := by decide +kernel
theorem land_47 : (readLog 590 0x77e0b86d1688df5222caf04a8a5813541a3313a74296b31c48b6e3d7a31698846e07b4fba025edf55976b61641b4376f73e747d774f0f668098bd55371383a95e76871888917db07413bb514ea1885fe24bf5e66b7e1b1a7928899b249cffdb4c49dc82ae0c87eb59c7524faf49677cdd43bbeacbafdd7329cd67b26965da1204f0b0ebd55305b083edde0cf6ef27dd84febf1b8240d4206c82c2ed535b333333333333333333333333333333333333333eccb22e0c1242cb78bd6ccc83e6 (start 47)).phase = .landed := by decide +kernel
theorem land_48 : (readLog 591 0x3b8671d37aec39ea6198ef2005340279c9f85db3a50d65e2f68bca90ff8087f105fd6227a3bec1bed8f2c418384e72cfe3383d5f55577ff4781cd110ff0f8d4ef6d6cbf634c26a4b4c85c3a6a58abc4f7d4aa2e771d632a7779edef9f9a5e65d1fe85bc5b68b3b511f801f2690cdeef7c6ea121d7b9dff989c93a1379d8375d8420f1ed28eb74c44d3de5e795326371278a16dda6988cf3c782b2f070a14d33333333333333333333333333333333333333eccb22e07bc9726c8e88ccc83e6 (start 48)).phase = .landed := by decide +kernel
theorem land_49 : (readLog 606 0x197438f16325e8e0c6d4f8b9b07c66cbdf26788a22f129139013c27c734518671e47100a6476775ecf92059379de8e7001cd50ee6478eb446f229d5441d5b83354e001553e563035b22f01ad7c73a0983d68d4de9ac9d52a2216a24257b464193b89a17035b94e3a0bdf753b83e0944257b49ac10e95c1050c9fc096a4df091b62b4a2e93bf1e7c4faa7835c0c9917cadf4dd2fc6c2a30a1fda74d4971bec29381d699ddb333333333333333333333333333333333333eccaf180a4a98f97c708ccc83e6 (start 49)).phase = .landed := by decide +kernel
theorem land_50 : (readLog 602 0x50ff2687acc9656289fa7a29a27c7db544389f71c624605cd768c5e805682ec5b4e474a17d7c7e7a15ff3614865019ee07b8ec08cb6b8af696de81ccea340406ba3e2af2a842ef2bfb0636dbd80eb05a403fcbfd251c896e3c6fe21a6751b91bc21ab4849350493339b3da1ed7e70f137c5bda0e4fa5907f7f9f7cbca8ef84a8c3bebdb6384faf700e52ed4919a63406e3513cad0cf0dba28e88996df0f43a3ef345d8f33333333333333333333333333333333333eccaf180a4a98f97c708ccc83e6 (start 50)).phase = .landed := by decide +kernel
theorem land_51 : (readLog 608 0x8dc7ffc09042c03fa49ba8d9c903f7684856a29878cbe7bbb26784bd37124540174c8ab245cec41139ed5b5b14141d093bd390e424aa40e9a010bb1f6801e97b230e396fc6a7886b22019cc0e5f880b10f7e34adeea0ec16c33d74cf32087135b5aa08940763f5fc7219a1591dcb24e163a8a3a06fce0ccae9b1de81131bb04fb165f6c09e533817529ab33b08933b5307813f8f988687f0c87748f599838425d578f67be4cd3333333333333333333333333333333333eccaf180a4a98f97c708ccc83e6 (start 51)).phase = .landed := by decide +kernel
theorem land_52 : (readLog 610 0x80dc5f0af99c5cb5e155c6801c040deea9bb93a506b7b98507f143f96ebb281f04f33656a424daa0c06778ce05ae6a69ec0b6390e6dc5e47fe3b0202ac4984c7fb56735a3fa84a0c556e90bb00dff12df8e052c5e3e1dc2f2dc009a3f33747d5228c1cbcc073eb49e5f7f13fa14a48b42ff13a09b8d9f80e51a8c89acd2effd6db7ca5effb520a3b405f4eec71fc62fa269a9c2f826149741114d7b94056b0e0104999f28fca428f33333333333333333333333333333385fa9b2ab3a40ee768708ccc83e6 (start 52)).phase = .landed := by decide +kernel
theorem land_53 : (readLog 623 0x3ca1490e1f8f78f66039fb8251c6321e44be81d6a01d1e2461ef5b4e996751a502537d32e579b02ab15310a45487373e58a265a0b472c1b49208bed6cdbedbc2829e1af853ad9f8de8de9154b5a02ab1423ee09d83a984a72bdfde5b1542c51fb27b37550f6e1a172b218a3117926d9d05044fd823318f748ea71626bd152de2bbcdc56822f01d70606198914c94ef802eaa0ebbe405000f4225ff2fac206549628b0fbdd234b55a640dfdc84d3333333333333333333333333333385fa9b2ab3a40ee768708ccc83e6 (start 53)).phase = .landed := by decide +kernel
theorem land_54 : (readLog 619 0x4deeb912ec165685de440d3bf06e50cfdb856595f0d4992ee31fd093966c3b22025882f638b783e6e1f7c4ea75fddf97f883af547fdd4257390070e0c03a9dd1557a9c5679b855ef418a12f9804532331068ef17e726869ccb2f2c037a7d0316159975c3fbf447c619aa99d64805a7ee5ae55288e664212314250de412d9babaf8bee0be0c10790ae3b01d8e819cb52721bd3dc12c39353d7e8e3bd22c17b13ab341fabe22158d69958e999db33333333333333333333333333378cc2d14486d90c4d4708ccc83e6 (start 54)).phase = .landed := by decide +kernel
theorem land_55 : (readLog 605 0x334370cb14b2b9fd214e8480b95a77c559f234fbb98db39de66f057313a159e27925d19f6098cad752903f0cd27ebc83099479b47c54439780bcd56d9add64f28f200382fa9ea885cb99fb0b8c9e8dc11d2ac70dc210511ac171d094046916810a7233d55722c5881e3f939d71b341f4fbd18fe532cc6574b59d3bf1c096000baf0c60c3d0ef771062429a2f17d79ccb53f3814b50753c610336f950bc374e0aa6ab159aadd65fbed3333333333333333333333333378cc2d14486d90c4d4708ccc83e6 (start 55)).phase = .landed := by decide +kernel
theorem land_56 : (readLog 612 0x121efd89d8d5bd0a058d1e1231e4902ea39d235057602f7c21ed29fa50c7c33a953a8ba6712e224cd8dbf5269394e59f49ff0fe0b9b8853aa1cd189d9e4e93a622c3507f578be6af9c19a17fe6a865161da3f4c2331fe777d2bcb0c2f78d38902d3dccb3ba0a3220534bedad955b46e9f2ebeda603aef30ecd20e66a4eff1550a5a71c92c7694bf2dd000e134868658aae81caf87b3f6f71c550353e2690d79b40608e3e7fd3455287d0ca2333333333333333333333333378cc2d14486d90c4d4708ccc83e6 (start 56)).phase = .landed := by decide +kernel
theorem land_57 : (readLog 608 0x39457f93199ad3df0ed0ca000c73946a128c419eada6fd1eae58a34816a200051aa0441458b0760d8b09375d7db2bc49a793def07e3499300564c380560018b919d8bcfb606302570d264dc37a6d1be1726c1b16449c09c63799dbb241a1a9a82c22c9e0c2fe0eb7f3230abc13f7ad449a88985fb2ffc1c368194f2752ca940e28428021ed855c14b6c899d18ab3db6c8592bc61684ece8e15140f927113da45d7feaeb9fc79169739394f3333333333333333333333378cc2d142e6b8ae8b5734ccc83e6 (start 57)).phase = .landed := by decide +kernel
theorem land_58 : (readLog 600 0x59f8cdcd00eb34e3a486be4fcb9338ac54ec6bcb350ba7d2fd86f210c3927a6afd873651e2aee212f21663b83334c634829073ecd66d1327564de49337798ae6968e8a3a5bf30234474e9edfcebaeaf659a296fd4e8820967b35b211374a5e5cf0f759389820c393f4faca742c685ddfd3011a1671173afdf3c9cd198be40ae4de94f63061d9c2cd7ad5dee4054fda4f9f59ec4f1c12e7738b340259b22283b10f1bc60ce420f8376d333333333333333333333378cc2d142e6b8ae8b5734ccc83e6 (start 58)).phase = .landed := by decide +kernel
theorem land_59 : (readLog 617 0x19fb3e5b50504bec7c440b0ec751877375a110d1c6121b86c079d098399e4383d85a42f6583605eff46e9589cd93280110709054b1756a64aeb63066cc8dc39fcdee502996d2805f5402c7ed1b5ad14f5b9047883c5e06852109ca8d651c4206f4baea9de89b286b7d25d13a2bfeef0a3bd7ba7ffd811963d0441ee3e736291001b2361fb95d7791ec518732fd22df7d58366bcc1fd4a2747765ec24240bafd187696b17b73559a3ea8f1ac45026a5b3333333333333333333378cc1a903dbf95d8eaa34ccc83e6 (start 59)).phase = .landed := by decide +kernel
theorem land_60 : (readLog 610 0x80dc604605fc35df8975bf0fd18dd0e417243dcd408779c9c021716aaf809d38a809da06a6606ca15d6b1bfcc97c57bab6fa3a7b877322cb2906c39faadbea00f58cdbe8ba9f26713c14cfe7953498394e2acb4097fe0d64618a61008503cd5fbe77b1cdac7106199b43861de0e7e143044de19b25a09001548ece1a987e2ba1942a8c62cd5bf79708ec1900c6a24c03828a05036e380ad406333e03736cbb153cc4ef3c3bb5031dcada7a5ee4f333333333333333333378cc1a903dbf95d8eaa34ccc83e6 (start 60)).phase = .landed := by decide +kernel
theorem land_61 : (readLog 604 0x88b3d772e1dc9aa3037c0c01ee4694b8efdb37f4997b5f460ff2f84be6d440b1506e049d01558081e28c212bd17d78ad0c9340ec7ecc7800ef4804dbdaf25c4f39f2010b6042a2c2e0574c1d36aea91b46ed0a1c07597f158a0f75fe1073f6d3173c5268ccd5b7576c53735975a95ef9d0e419e4c3fe5e0cadffcb96b4977b7cce5f85f2ec8a1cc70b59b4c002e3e6a4e21b85e23045f469ab7060f3e741a5e7110dbaafc766e8a2a63f2dd233333333333333333378cc1a903dbf95d8eaa34ccc83e6 (start 61)).phase = .landed := by decide +kernel
theorem land_62 : (readLog 617 0x19fb3e5bb3ff325c7d443c6ea1b8ec6f760d7e07839f93d46e62505c1ca02d43b50c87ab3eab49406d0ec71ae41e2e9c46126c6024bafa820b5537678d2676295e3a29ac8884d1e235545255642263d45374c455b49695031fd2475010825d0bb0d4a354b84413b257ad3b5af5095ef4d7d7d118f5298a8d8e4c92429da81370c454c7ce6f0480ac7dfa3eb371cfb39fe54cf06e968943455b43f71ac92cf9928df382565754057a6062e6c92eb0e36e53db33333333333333523dfa30035d8596c72a34ccc83e6 (start 62)).phase = .landed := by decide +kernel
theorem land_63 : (readLog 614 0x1ebf20b18ec215a8f06b2dc10e75560a329af8a4ce8db7a16f0d2a58b93604eb15996b89b0070c0d5ececd09dc5105b83c8596f33eddc4fc2bc5e34b8811756f7428835f72aa8480582e263068e4505418c6de24568c1bce492fb9042bd975e7f2ff522a38ada9576189044ed109370d94012591548ece4003a15890797dea702bb895aa300638b31832bed88cbc88e65c2781c5d8cdedacdb5bca3c4bfbb7177872e65903747e11cf9b5f48c2232668e6d3333333333333523dfa30035d8596c72a34ccc83e6 (start 63)).phase = .landed := by decide +kernel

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
  | i :: is, s => if s.phase = .flying then (burns s i * up (tiltAfter s i), -G) :: account is (step s i) else []

theorem account_sum (is : List Input) (s : State) :
    (is.foldl step s).vy = s.vy + ((account is s).map fun e => e.1 + e.2).sum := by
  induction is generalizing s with
  | nil => simp [account]
  | cons i is ih =>
    by_cases h : s.phase = .flying
    · have hs : (step s i).vy = s.vy + (burns s i * up (tiltAfter s i) + -G) := by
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

end Lander
