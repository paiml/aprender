import Mathlib.Data.Nat.Notation
import Mathlib.Tactic.NormNum

/-!
# Philox 4x32-10 and Threefry 4x64-20
Contract: `contracts/rand-counter-v1.yaml`.

Code: `philox4x32_round`, `philox4x32_10` and `Philox4x32` in `crates/aprender-rand/src/philox.rs`;
`mix`, `threefry4x64_20` and `Threefry4x64` in `crates/aprender-rand/src/threefry.rs`.

A word is a natural number, and the operations wrap at `2^32` or `2^64` as the Rust ones do. The
known answers and the bit flips are computed by the Lean kernel (`decide +kernel`, no compiler).
-/

namespace ProvableContracts.Rand.CounterGenerators

/-- Four words. -/
abbrev Words := ℕ × ℕ × ℕ × ℕ

/-! ## Philox -/

/-- `philox4x32_round`. -/
def philoxRound (c : Words) (k : ℕ × ℕ) : Words :=
  let p0 := 0xD2511F53 * c.1
  let p1 := 0xCD9E8D57 * c.2.2.1
  (p1 / 2 ^ 32 ^^^ c.2.1 ^^^ k.1, p1 % 2 ^ 32, p0 / 2 ^ 32 ^^^ c.2.2.2 ^^^ k.2, p0 % 2 ^ 32)

/-- The key schedule between two rounds. -/
def philoxBump (k : ℕ × ℕ) : ℕ × ℕ :=
  ((k.1 + 0x9E3779B9) % 2 ^ 32, (k.2 + 0xBB67AE85) % 2 ^ 32)

/-- `rounds` rounds, with the key growing before each but the first. -/
def philoxRounds : ℕ → Words → ℕ × ℕ → Words
  | 0, c, _ => c
  | r + 1, c, k => philoxRounds r (philoxRound c k) (philoxBump k)

/-- `Philox4x32::generate_at`. -/
def philoxAt (key : ℕ × ℕ) (counter : Words) : Words := philoxRounds 10 counter key

/-! ## Threefry -/

/-- `u64::rotate_left`. -/
def rotl (b r : ℕ) : ℕ := (b <<< r) % 2 ^ 64 ||| b >>> (64 - r)

/-- `mix`. -/
def mixPair (a b r : ℕ) : ℕ × ℕ := let s := (a + b) % 2 ^ 64; (s, rotl b r ^^^ s)

/-- `R_4X64`. -/
def rotations : List (ℕ × ℕ) :=
  [(14, 16), (52, 57), (23, 40), (5, 37), (25, 33), (46, 12), (58, 22), (32, 32)]

/-- The body of the loop of `threefry4x64_20`: two mixes, then the key after every fourth round. -/
def threefryRound (ks : List ℕ) (x : Words) (round : ℕ) : Words :=
  let rc := rotations.getD (round % 8) (0, 0)
  let y : Words :=
    if round % 2 = 0 then
      let ab := mixPair x.1 x.2.1 rc.1
      let cd := mixPair x.2.2.1 x.2.2.2 rc.2
      (ab.1, ab.2, cd.1, cd.2)
    else
      let ab := mixPair x.1 x.2.2.2 rc.1
      let cd := mixPair x.2.2.1 x.2.1 rc.2
      (ab.1, cd.2, cd.1, ab.2)
  if (round + 1) % 4 = 0 then
    let s := (round + 1) / 4
    ((y.1 + ks.getD (s % 5) 0) % 2 ^ 64, (y.2.1 + ks.getD ((s + 1) % 5) 0) % 2 ^ 64,
      (y.2.2.1 + ks.getD ((s + 2) % 5) 0) % 2 ^ 64,
      (y.2.2.2 + (ks.getD ((s + 3) % 5) 0 + s) % 2 ^ 64) % 2 ^ 64)
  else y

/-- `Threefry4x64::generate_at`. -/
def threefryAt (k c : Words) : Words :=
  let ks4 := 0x1BD11BDAA9FC1A22 ^^^ k.1 ^^^ k.2.1 ^^^ k.2.2.1 ^^^ k.2.2.2
  (List.range 20).foldl (threefryRound [k.1, k.2.1, k.2.2.1, k.2.2.2, ks4])
    ((c.1 + k.1) % 2 ^ 64, (c.2.1 + k.2.1) % 2 ^ 64, (c.2.2.1 + k.2.2.1) % 2 ^ 64,
      (c.2.2.2 + k.2.2.2) % 2 ^ 64)

/-! ## The generators with state -/

/-- `increment_counter`, for words that wrap at `B`. -/
def bumpCounter (B : ℕ) (c : Words) : Words :=
  let a := (c.1 + 1) % B
  if a = 0 then
    let b := (c.2.1 + 1) % B
    if b = 0 then
      let d := (c.2.2.1 + 1) % B
      if d = 0 then (a, b, d, (c.2.2.2 + 1) % B) else (a, b, d, c.2.2.2)
    else (a, b, c.2.2.1, c.2.2.2)
  else (a, c.2.1, c.2.2.1, c.2.2.2)

/-- `next_4u32` and `next_4u64`: the output at the counter, and the state after. -/
def nextBlock {K : Type} (B : ℕ) (gen : K → Words → Words) (s : K × Words) : Words × (K × Words) :=
  (gen s.1 s.2, (s.1, bumpCounter B s.2))

/-- The state after `t` calls. -/
def stateAfter {K : Type} (B : ℕ) (gen : K → Words → Words) (s : K × Words) : ℕ → K × Words
  | 0 => s
  | t + 1 => (nextBlock B gen (stateAfter B gen s t)).2

/-- The counter read as one number, lowest word first. -/
def asNumber (B : ℕ) (c : Words) : ℕ := c.1 + B * (c.2.1 + B * (c.2.2.1 + B * c.2.2.2))

/-- The four words of a number, reduced to four words. -/
def asWords (B N : ℕ) : Words := (N % B, N / B % B, N / B / B % B, N / B / B / B % B)

/-- All four words fit. -/
def InWords (B : ℕ) (c : Words) : Prop := c.1 < B ∧ c.2.1 < B ∧ c.2.2.1 < B ∧ c.2.2.2 < B

theorem split_number {B a : ℕ} (r : ℕ) (h : a < B) : (a + B * r) % B = a ∧ (a + B * r) / B = r := by
  constructor
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h]
  · rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt h, Nat.zero_add]

theorem asWords_asNumber {B : ℕ} {c : Words} (h : InWords B c) : asWords B (asNumber B c) = c := by
  obtain ⟨a, b, d, e⟩ := c
  obtain ⟨ha, hb, hd, he⟩ := h
  simp only at ha hb hd he
  simp only [asWords, asNumber, split_number _ ha, split_number _ hb, split_number _ hd,
    Nat.mod_eq_of_lt he]

/-- The nested `if`s add one to the whole counter, and wrap from the largest to zero. -/
theorem bumpCounter_eq {B : ℕ} {c : Words} (h : InWords B c) :
    bumpCounter B c = asWords B (asNumber B c + 1) := by
  obtain ⟨a, b, d, e⟩ := c
  obtain ⟨ha, hb, hd, he⟩ := h
  simp only at ha hb hd he
  have step : ∀ {y : ℕ} (r : ℕ), y < B →
      (y + 1 < B ∧ (y + 1) % B = y + 1 ∧ (y + B * r + 1) % B = y + 1 ∧ (y + B * r + 1) / B = r) ∨
      (y + 1 = B ∧ (y + 1) % B = 0 ∧ (y + B * r + 1) % B = 0 ∧ (y + B * r + 1) / B = r + 1) := by
    intro y r hy
    rcases Nat.lt_or_ge (y + 1) B with hlt | hge
    · left
      have e1 : y + B * r + 1 = (y + 1) + B * r := by omega
      rw [e1]
      exact ⟨hlt, Nat.mod_eq_of_lt hlt, (split_number r hlt).1, (split_number r hlt).2⟩
    · right
      have hB : y + 1 = B := by omega
      have e1 : y + B * r + 1 = 0 + B * (r + 1) := by rw [Nat.mul_add]; omega
      rw [e1, hB]
      exact ⟨rfl, Nat.mod_self B, (split_number (r + 1) (by omega)).1,
        (split_number (r + 1) (by omega)).2⟩
  simp only [bumpCounter, asWords, asNumber]
  rcases step (b + B * (d + B * e)) ha with ⟨_, a1, a2, a3⟩ | ⟨_, a1, a2, a3⟩
  · simp only [a1, a2, a3, split_number _ hb, split_number _ hd, Nat.mod_eq_of_lt he]
    simp
  · simp only [a1, a2, a3, if_true]
    rcases step (d + B * e) hb with ⟨_, b1, b2, b3⟩ | ⟨_, b1, b2, b3⟩
    · simp only [b1, b2, b3, split_number _ hd, Nat.mod_eq_of_lt he]
      simp
    · simp only [b1, b2, b3, if_true]
      rcases step e hd with ⟨_, d1, d2, d3⟩ | ⟨_, d1, d2, d3⟩
      · simp only [d1, d2, d3, Nat.mod_eq_of_lt he]
        simp
      · simp only [d1, d2, d3, if_true]

theorem asWords_inWords {B : ℕ} (hB : 0 < B) (N : ℕ) : InWords B (asWords B N) :=
  ⟨Nat.mod_lt _ hB, Nat.mod_lt _ hB, Nat.mod_lt _ hB, Nat.mod_lt _ hB⟩

/-- Adding one before or after the reduction to four words gives the same words. -/
theorem asWords_succ {B : ℕ} (hB : 0 < B) (N : ℕ) :
    asWords B (asNumber B (asWords B N) + 1) = asWords B (N + 1) := by
  have key : ∀ M, asNumber B (asWords B M) = M % (B * (B * (B * B))) := by
    intro M
    simp only [asNumber, asWords, Nat.mod_mul]
  have shift : ∀ M, asWords B (M % (B * (B * (B * B)))) = asWords B M := by
    intro M
    rw [← key, asWords_asNumber (asWords_inWords hB M)]
  rw [key, ← shift (N % _ + 1), Nat.mod_add_mod, shift]

theorem stateAfter_eq {K : Type} {B : ℕ} (hB : 0 < B) (gen : K → Words → Words) (k : K)
    {c : Words} (hc : InWords B c) (t : ℕ) :
    stateAfter B gen (k, c) t = (k, asWords B (asNumber B c + t)) := by
  induction t with
  | zero => rw [Nat.add_zero, asWords_asNumber hc]; rfl
  | succ t ih =>
    simp only [stateAfter, ih, nextBlock]
    rw [bumpCounter_eq (asWords_inWords hB _), asWords_succ hB, Nat.add_assoc]

/-! ## The promises -/

/-- RANDCTR-INV-001. -/
theorem philox_known_answers :
    philoxAt (0, 0) (0, 0, 0, 0) = (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8) ∧
    philoxAt (0xffffffff, 0xffffffff) (0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff) =
      (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd) ∧
    philoxAt (0xa4093822, 0x299f31d0) (0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344) =
      (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1) := by decide +kernel

/-- RANDCTR-INV-002. -/
theorem threefry_known_answers :
    threefryAt (0, 0, 0, 0) (0, 0, 0, 0) =
      (0x09218ebde6c85537, 0x55941f5266d86105, 0x4bd25e16282434dc, 0xee29ec846bd2e40b) ∧
    threefryAt (2 ^ 64 - 1, 2 ^ 64 - 1, 2 ^ 64 - 1, 2 ^ 64 - 1)
        (2 ^ 64 - 1, 2 ^ 64 - 1, 2 ^ 64 - 1, 2 ^ 64 - 1) =
      (0x29c24097942bba1b, 0x0371bbfb0f6f4e11, 0x3c231ffa33f83a1c, 0xcd29113fde32d168) := by
  decide +kernel

/-- RANDCTR-INV-003. Call number `t`, from 0, of a generator with state gives `generate_at` of its
key and of the counter it started with plus `t`, read as one number of four words. The counter
wraps to zero after its largest value. The key never changes. -/
theorem stateful_generator_walks_the_counters {c : Words} (t : ℕ) :
    (∀ k : ℕ × ℕ, InWords (2 ^ 32) c →
      (nextBlock (2 ^ 32) philoxAt (stateAfter (2 ^ 32) philoxAt (k, c) t)).1 =
        philoxAt k (asWords (2 ^ 32) (asNumber (2 ^ 32) c + t)) ∧
      (nextBlock (2 ^ 32) philoxAt (k, c)).1 = philoxAt k c) ∧
    (∀ k : Words, InWords (2 ^ 64) c →
      (nextBlock (2 ^ 64) threefryAt (stateAfter (2 ^ 64) threefryAt (k, c) t)).1 =
        threefryAt k (asWords (2 ^ 64) (asNumber (2 ^ 64) c + t)) ∧
      (nextBlock (2 ^ 64) threefryAt (k, c)).1 = threefryAt k c) := by
  refine ⟨fun k h => ⟨?_, by rw [nextBlock]⟩, fun k h => ⟨?_, by rw [nextBlock]⟩⟩
  · rw [nextBlock, stateAfter_eq (by norm_num) _ k h]
  · rw [nextBlock, stateAfter_eq (by norm_num) _ k h]

/-- Number of ones among the lowest `bits` bits. -/
def ones (bits x : ℕ) : ℕ := (List.range bits).foldl (fun n i => n + x / 2 ^ i % 2) 0

/-- Number of bits in which two outputs differ. -/
def changed (bits : ℕ) (u v : Words) : ℕ :=
  ones bits (u.1 ^^^ v.1) + ones bits (u.2.1 ^^^ v.2.1) + ones bits (u.2.2.1 ^^^ v.2.2.1) +
    ones bits (u.2.2.2 ^^^ v.2.2.2)

/-- `words[bit / bits] ^= 1 << (bit % bits)`. -/
def flipBit (bits : ℕ) (w : List ℕ) (bit : ℕ) : List ℕ :=
  w.set (bit / bits) (w.getD (bit / bits) 0 ^^^ 2 ^ (bit % bits))

/-- Philox of six words: the counter, then the key. -/
def philoxOf (w : List ℕ) : Words :=
  philoxAt (w.getD 4 0, w.getD 5 0) (w.getD 0 0, w.getD 1 0, w.getD 2 0, w.getD 3 0)

/-- Threefry of eight words: the counter, then the key. -/
def threefryOf (w : List ℕ) : Words :=
  threefryAt (w.getD 4 0, w.getD 5 0, w.getD 6 0, w.getD 7 0)
    (w.getD 0 0, w.getD 1 0, w.getD 2 0, w.getD 3 0)

/-- The input of the test for Philox. -/
def philoxInput : List ℕ := [0x01234567, 0x89abcdef, 0xdeadbeef, 0x0badf00d, 5, 6]

/-- The input of the test for Threefry: the first words of the fraction of pi. -/
def threefryInput : List ℕ :=
  [0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89,
    0x452821e638d01377, 0xbe5466cf34e90c6c, 0xc0ac29b7c97c50dd, 0x3f84d5b5b5470917]

/-- RANDCTR-INV-004, on the two inputs of the test. -/
theorem one_bit_changes_about_half :
    (∀ bit < 192, 43 ≤ changed 32 (philoxOf philoxInput) (philoxOf (flipBit 32 philoxInput bit)) ∧
      changed 32 (philoxOf philoxInput) (philoxOf (flipBit 32 philoxInput bit)) ≤ 85) ∧
    (∀ bit < 512,
      85 ≤ changed 64 (threefryOf threefryInput) (threefryOf (flipBit 64 threefryInput bit)) ∧
      changed 64 (threefryOf threefryInput) (threefryOf (flipBit 64 threefryInput bit)) ≤ 171) := by
  decide +kernel

end ProvableContracts.Rand.CounterGenerators
