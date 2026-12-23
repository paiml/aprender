module
public import ProvableContracts.Defs.Ptx
public import Mathlib.Tactic
@[expose] public section

/-!
# The GPU addition of every layer: `residual_add`

The text is `Ptx/residual_add.ptx`. The Rust test `residual_add_text_is_the_proved_text`
(aprender-gpu) keeps it equal to what `ResidualAddKernel` writes, for every target and every `n`.
"PTX proved" is all this says: the machine code comes from NVIDIA's closed compiler.
-/

namespace ProvableContracts.Ptx

/-- The text our writer makes, from `.visible` on (before it stand only version, target, size). -/
def residualAddText : String := include_str "../../Ptx/residual_add.ptx"

/-- The same kernel as data. -/
def residualAdd : Kernel where
  name := "residual_add"
  params := [("u64", "input1_ptr"), ("u64", "input2_ptr"), ("u64", "output_ptr"), ("u32", "n")]
  regs := [("f32", "%f", 3), ("pred", "%p", 1), ("u32", "%r", 6), ("u64", "%rd", 7)]
  code := [
    .movSpecial 0 "%tid.x", .movSpecial 1 "%ctaid.x", .movSpecial 2 "%ntid.x", .madLo 3 1 2 0,
    .ldParam32 4 "n", .ldParam64 0 "input1_ptr", .ldParam64 1 "input2_ptr",
    .ldParam64 2 "output_ptr", .setpLt 0 3 4, .braUnless 0 "exit", .movImm 5 4, .mulWide 3 3 5,
    .add64 4 0 3, .add64 5 1 3, .add64 6 2 3, .ldF32 0 4, .ldF32 1 5, .addF32 false 2 0 1,
    .stF32 6 2, .label "exit", .ret]

/-- The launch: thread `t` of all threads is thread `t % 256` of block `t / 256`. -/
def residualEnv (fadd : BitVec 32 → BitVec 32 → BitVec 32) (in1 in2 out : BitVec 64) (n : BitVec 32)
    (t : ℕ) : Env where
  special x := if x = "%tid.x" then some (BitVec.ofNat 32 (t % 256))
    else if x = "%ctaid.x" then some (BitVec.ofNat 32 (t / 256))
    else if x = "%ntid.x" then some 256 else none
  param32 x := if x = "n" then some n else none
  param64 x := if x = "input1_ptr" then some in1
    else if x = "input2_ptr" then some in2
    else if x = "output_ptr" then some out else none
  fadd := fadd

set_option maxRecDepth 100000 in
/-- The data above is the text, character for character. -/
theorem residual_add_text : residualAdd.print = residualAddText.toList := by
  have h : String.ofList residualAdd.print = residualAddText := by rfl
  rw [← h, String.toList_ofList]

/-! ## The proof -/

section Proof

variable {fadd : BitVec 32 → BitVec 32 → BitVec 32} {in1 in2 out : BitVec 64} {n : BitVec 32}

private theorem word_toNat {a : BitVec 64} {k i : ℕ} (h : a.toNat + 4 * k ≤ 2 ^ 64) (hi : i < k) :
    (word a i).toNat = a.toNat + 4 * i := by
  unfold word
  rw [BitVec.toNat_add, BitVec.toNat_ofNat]
  omega

/-- What thread `g` knows when it is at instruction `pc`; `x`, `y` are its two inputs. -/
private structure Local (fadd : BitVec 32 → BitVec 32 → BitVec 32) (in1 in2 out : BitVec 64)
    (n : BitVec 32) (g : ℕ) (x y : BitVec 32) (s : Thread) : Prop where
  pc : s.pc ≤ 20
  r0 : 0 < s.pc → s.r 0 = BitVec.ofNat 32 (g % 256)
  r1 : 1 < s.pc → s.r 1 = BitVec.ofNat 32 (g / 256)
  r2 : 2 < s.pc → s.r 2 = 256
  r3 : 3 < s.pc → s.r 3 = BitVec.ofNat 32 g
  r4 : 4 < s.pc → s.r 4 = n
  d0 : 5 < s.pc → s.rd 0 = in1
  d1 : 6 < s.pc → s.rd 1 = in2
  d2 : 7 < s.pc → s.rd 2 = out
  p0 : 8 < s.pc → s.p 0 = decide (g < n.toNat)
  lt : 9 < s.pc → s.pc < 19 → g < n.toNat
  r5 : 10 < s.pc → s.pc < 19 → s.r 5 = 4
  d3 : 11 < s.pc → s.pc < 19 → s.rd 3 = BitVec.ofNat 64 (4 * g)
  d4 : 12 < s.pc → s.pc < 19 → s.rd 4 = word in1 g
  d5 : 13 < s.pc → s.pc < 19 → s.rd 5 = word in2 g
  d6 : 14 < s.pc → s.pc < 19 → s.rd 6 = word out g
  f0 : 15 < s.pc → s.pc < 19 → s.f 0 = x
  f1 : 16 < s.pc → s.pc < 19 → s.f 1 = y
  f2 : 17 < s.pc → s.pc < 19 → s.f 2 = fadd x y

private theorem gid {g : ℕ} :
    BitVec.ofNat 32 (g / 256) * 256#32 + BitVec.ofNat 32 (g % 256) = BitVec.ofNat 32 g := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, BitVec.toNat_mul, BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod]
  omega

private theorem offset {g : ℕ} (hg : g < 2 ^ 32) :
    (BitVec.ofNat 32 g).setWidth 64 * 4#64 = BitVec.ofNat 64 (4 * g) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_mul, BitVec.toNat_setWidth, BitVec.toNat_ofNat, Nat.reducePow,
    Nat.reduceMod]
  omega

private theorem exit_at : residualAdd.code.idxOf? (.label "exit") = some 19 := by decide

/-- What is known stays known; what is new follows from the given facts. -/
local macro "keep" "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (constructor <;> intros <;> dsimp only at * <;>
    first | omega | assumption | (simp [$ls,*]; done)))

/-- One turn of thread `g`. -/
private theorem step_local {g : ℕ} {x y : BitVec 32} {m : Mem} {s : Thread} (hg : g < 2 ^ 32)
    (hs : Local fadd in1 in2 out n g x y s)
    (h1 : g < n.toNat → s.pc < 19 → load m (word in1 g) = some x)
    (h2 : g < n.toNat → s.pc < 19 → load m (word in2 g) = some y)
    (ho : g < n.toNat → ∃ v, load m (word out g) = some v) :
    ∃ s' w, step (residualEnv fadd in1 in2 out n g) residualAdd.code m s = some (s', w) ∧
      Local fadd in1 in2 out n g x y s' ∧ min (s.pc + 1) 20 ≤ s'.pc ∧
      (s.pc = 18 → w = some (word out g, fadd x y) ∧ g < n.toNat ∧ s'.pc = 19) ∧
      (s.pc ≠ 18 → w = none ∧ (g < n.toNat → (19 ≤ s'.pc ↔ 19 ≤ s.pc))) := by
  obtain ⟨pc, r, rd, f, p⟩ := s
  obtain ⟨hpc, r0, r1, r2, r3, r4, d0, d1, d2, p0, lt, r5, d3, d4, d5, d6, f0, f1, f2⟩ := hs
  simp only at *
  interval_cases pc
  all_goals simp only [Nat.reduceLT, forall_const, IsEmpty.forall_iff] at *
  case «9» =>
    by_cases hlt : g < n.toNat
    · refine ⟨⟨10, r, rd, f, p⟩, none, ?_, ?_, ?_, ?_, ?_⟩
      · simp [step, residualAdd, p0, hlt]
      · keep [p0]
      all_goals simp
    · refine ⟨⟨19, r, rd, f, p⟩, none, ?_, ?_, ?_, ?_, ?_⟩
      · have := exit_at
        simp only [residualAdd] at this
        simp [step, residualAdd, p0, hlt, this]
      · keep [p0]
      all_goals simp [hlt]
  case «15» =>
    refine ⟨_, _, by simp [step, residualAdd, d4, h1 lt]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_⟩
    · keep [p0]
    all_goals simp
  case «16» =>
    refine ⟨_, _, by simp [step, residualAdd, d5, h2 lt]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_⟩
    · keep [p0]
    all_goals simp
  case «18» =>
    obtain ⟨v, hv⟩ := ho lt
    refine ⟨_, _, by simp [step, residualAdd, d6, hv]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_⟩
    · keep [p0]
    all_goals simp [f2, lt]
  case «8» =>
    refine ⟨_, _, by simp [step, residualAdd]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_⟩
    · keep [BitVec.lt_def, r3, r4, Nat.mod_eq_of_lt (show g < 4294967296 from hg)]
    all_goals simp
  all_goals
    refine ⟨_, _, by simp [step, residualAdd, residualEnv]; exact ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_⟩
    · keep [gid, offset hg, word, r0, r1, r2, r3, r4, r5, d0, d1, d2, d3, f0, f1]
    all_goals simp


/-- Different words of a buffer have different addresses. -/
private theorem word_inj {a : BitVec 64} {k i j : ℕ} (h : a.toNat + 4 * k ≤ 2 ^ 64) (hi : i < k)
    (hj : j < k) (e : word a i = word a j) : i = j := by
  have := congrArg BitVec.toNat e
  rw [word_toNat h hi, word_toNat h hj] at this
  omega

/-- If the output shares a word with an input, it is the same word of the same buffer. -/
private theorem word_apart {a b : BitVec 64} {k i j : ℕ} (ha : a.toNat + 4 * k ≤ 2 ^ 64)
    (hb : b.toNat + 4 * k ≤ 2 ^ 64) (h : SameOrApart a b k) (hi : i < k) (hj : j < k)
    (e : word b j = word a i) : i = j := by
  have := congrArg BitVec.toNat e
  rw [word_toNat hb hj, word_toNat ha hi] at this
  rcases h with rfl | h | h <;> omega

private theorem load_word {m : Mem} {a : BitVec 64} {k i : ℕ} (h4 : a.toNat % 4 = 0)
    (h : a.toNat + 4 * k ≤ 2 ^ 64) (hi : i < k) :
    load m (word a i) = m (word a i) := by
  have : (word a i).toNat % 4 = 0 := by rw [word_toNat h hi]; omega
  simp [load, this]

/-- What holds after every turn; `c t` is the number of turns thread `t` had. -/
private structure Good {T : ℕ} (fadd : BitVec 32 → BitVec 32 → BitVec 32) (in1 in2 out : BitVec 64)
    (n : BitVec 32) (m0 : Mem) (x y : ℕ → BitVec 32) (c : Fin T → ℕ) (s : Machine T) : Prop where
  threads : ∀ t : Fin T, Local fadd in1 in2 out n t (x t) (y t) (s.threads t)
  turns : ∀ t, min (c t) 20 ≤ (s.threads t).pc
  outside : ∀ a, (∀ i < n.toNat, a ≠ word out i) → s.mem a = m0 a
  inside : ∀ t : Fin T, t.val < n.toNat → s.mem (word out t) =
    if 19 ≤ (s.threads t).pc then some (fadd (x t) (y t)) else m0 (word out t)

private theorem turn_good {T : ℕ} (hT : T ≤ 2 ^ 32) {m0 : Mem}
    {x y : ℕ → BitVec 32} (h1 : Buffer m0 in1 n.toNat) (h2 : Buffer m0 in2 n.toNat)
    (ho : Buffer m0 out n.toNat) (ha1 : SameOrApart out in1 n.toNat)
    (ha2 : SameOrApart out in2 n.toNat)
    (hx : ∀ i < n.toNat, m0 (word in1 i) = some (x i))
    (hy : ∀ i < n.toNat, m0 (word in2 i) = some (y i))
    {c : Fin T → ℕ} {s : Machine T} (hs : Good fadd in1 in2 out n m0 x y c s) (t : Fin T) :
    ∃ s', s.turn (fun t => residualEnv fadd in1 in2 out n t) residualAdd.code t = some s' ∧
      Good fadd in1 in2 out n m0 x y (Function.update c t (c t + 1)) s' := by
  obtain ⟨hth, htu, hou, hin⟩ := hs
  -- an input word that thread `t` still has to read is unchanged
  have read {b : BitVec 64} {v : BitVec 32} (hb : Buffer m0 b n.toNat)
      (hab : SameOrApart out b n.toNat) (ht : t.val < n.toNat) (hpc : (s.threads t).pc < 19)
      (hv : m0 (word b t) = some v) : load s.mem (word b t) = some v := by
    rw [load_word hb.1 hb.2.1 ht, ← hv]
    by_cases hw : ∃ i < n.toNat, word b t = word out i
    · obtain ⟨i, hi, e⟩ := hw
      obtain rfl := word_apart ho.2.1 hb.2.1 hab hi ht e
      have : ¬ 19 ≤ (s.threads t).pc := by omega
      simp [e, hin t ht, this]
    · exact hou _ fun i hi e => hw ⟨i, hi, e⟩
  have own (ht : t.val < n.toNat) : ∃ v, load s.mem (word out t) = some v := by
    rw [load_word ho.1 ho.2.1 ht, hin t ht]
    split
    · exact ⟨_, rfl⟩
    · exact Option.isSome_iff_exists.1 (ho.2.2 t ht)
  obtain ⟨th, w, hstep, hloc, hpc, hst, hns⟩ := step_local (by omega) (hth t)
    (fun h hp => read h1 ha1 h hp (hx t h)) (fun h hp => read h2 ha2 h hp (hy t h)) own
  have threads' : ∀ u : Fin T, Local fadd in1 in2 out n u (x u) (y u)
      (Function.update s.threads t th u) := by
    intro u
    by_cases hu : u = t
    · subst hu; simpa using hloc
    · simpa [hu] using hth u
  have turns' : ∀ u, min (Function.update c t (c t + 1) u) 20 ≤
      (Function.update s.threads t th u).pc := by
    intro u
    by_cases hu : u = t
    · subst hu
      have := htu u
      simp only [Function.update_self]
      omega
    · simpa [hu] using htu u
  by_cases h18 : (s.threads t).pc = 18
  · obtain ⟨rfl, ht, h19⟩ := hst h18
    refine ⟨⟨Function.update s.threads t th, 
      Function.update s.mem (word out t) (some (fadd (x t) (y t)))⟩,
      by simp [Machine.turn, hstep], threads', turns', ?_, ?_⟩
    · intro a ha
      simpa [ha t ht] using hou a ha
    · intro u hu
      by_cases hut : u = t
      · subst hut; simp [h19]
      · have : word out u ≠ word out t := fun e => hut (Fin.ext (word_inj ho.2.1 hu ht e))
        simpa [this, hut] using hin u hu
  · obtain ⟨rfl, hiff⟩ := hns h18
    refine ⟨⟨Function.update s.threads t th, s.mem⟩, by simp [Machine.turn, hstep],
      threads', turns', hou, ?_⟩
    intro u hu
    by_cases hut : u = t
    · subst hut; simpa [hiff hu] using hin u hu
    · simpa [hut] using hin u hu

private theorem run_good {T : ℕ} (hT : T ≤ 2 ^ 32) {m0 : Mem}
    {x y : ℕ → BitVec 32} (h1 : Buffer m0 in1 n.toNat) (h2 : Buffer m0 in2 n.toNat)
    (ho : Buffer m0 out n.toNat) (ha1 : SameOrApart out in1 n.toNat)
    (ha2 : SameOrApart out in2 n.toNat)
    (hx : ∀ i < n.toNat, m0 (word in1 i) = some (x i))
    (hy : ∀ i < n.toNat, m0 (word in2 i) = some (y i)) (sched : List (Fin T)) :
    ∀ {c : Fin T → ℕ} {s : Machine T}, Good fadd in1 in2 out n m0 x y c s →
      ∃ s', run (fun t => residualEnv fadd in1 in2 out n t) residualAdd.code s sched = some s' ∧
        Good fadd in1 in2 out n m0 x y (fun t => c t + sched.count t) s' := by
  induction sched with
  | nil => intro c s hs; exact ⟨s, rfl, by simpa using hs⟩
  | cons t ts ih =>
    intro c s hs
    obtain ⟨s1, e1, g1⟩ := turn_good hT h1 h2 ho ha1 ha2 hx hy hs t
    obtain ⟨s2, e2, g2⟩ := ih g1
    refine ⟨s2, ?_, ?_⟩
    · rw [run, List.foldlM_cons, e1]; exact e2
    · convert g2 using 2 with u
      by_cases hu : u = t
      · subst hu; simp; omega
      · simp [hu, Ne.symm hu]

end Proof

/-- **`residual_add` adds.** For every number of floats `n`, every grid that holds `n` threads and
has at most `2 ^ 32` of them, every memory, every start value of the registers, and every order in which
the threads take turns:
no thread ever does something undefined (no address outside the three buffers); at no moment has a
word outside the output changed; and once every thread had 20 turns all are finished and word `i` of
the output is the GPU's float addition of word `i` of both inputs, as they were before the launch.
The output may be one of the inputs, or both, but must not overlap one halfway. -/
theorem residual_add_spec (fadd : BitVec 32 → BitVec 32 → BitVec 32)
    (in1 in2 out : BitVec 64) (n : BitVec 32) (blocks : ℕ)
    (hcover : n.toNat ≤ blocks * 256) (hgrid : blocks * 256 ≤ 2 ^ 32)
    (s0 : Machine (blocks * 256)) (hstart : ∀ t, (s0.threads t).pc = 0)
    (h1 : Buffer s0.mem in1 n.toNat) (h2 : Buffer s0.mem in2 n.toNat)
    (ho : Buffer s0.mem out n.toNat)
    (ha1 : SameOrApart out in1 n.toNat) (ha2 : SameOrApart out in2 n.toNat)
    (sched : List (Fin (blocks * 256))) :
    ∃ s, run (fun t => residualEnv fadd in1 in2 out n t) residualAdd.code s0 sched = some s ∧
      (∀ a, (∀ i < n.toNat, a ≠ word out i) → s.mem a = s0.mem a) ∧
      ((∀ t, 20 ≤ sched.count t) →
        (∀ t, (s.threads t).finished residualAdd.code) ∧
        ∀ i < n.toNat, ∃ x y, s0.mem (word in1 i) = some x ∧ s0.mem (word in2 i) = some y ∧
          s.mem (word out i) = some (fadd x y)) := by
  have hx (i : ℕ) (hi : i < n.toNat) :
      s0.mem (word in1 i) = some ((s0.mem (word in1 i)).getD 0) := by
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.1 (h1.2.2 i hi); simp [hv]
  have hy (i : ℕ) (hi : i < n.toNat) :
      s0.mem (word in2 i) = some ((s0.mem (word in2 i)).getD 0) := by
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.1 (h2.2.2 i hi); simp [hv]
  have start : Good fadd in1 in2 out n s0.mem (fun i => (s0.mem (word in1 i)).getD 0)
      (fun i => (s0.mem (word in2 i)).getD 0) (fun _ => 0) s0 := by
    refine ⟨fun t => ?_, fun t => by simp, fun _ _ => rfl, fun t _ => by simp [hstart t]⟩
    constructor <;> simp [hstart t]
  obtain ⟨s, e, g⟩ := run_good hgrid h1 h2 ho ha1 ha2 hx hy sched start
  refine ⟨s, e, g.outside, fun hall => ?_⟩
  have done (t) : (s.threads t).pc = 20 := by
    have a := g.turns t
    have b := (g.threads t).pc
    have := hall t
    simp only [Nat.zero_add] at a
    omega
  refine ⟨fun t => by simp [Thread.finished, done t, residualAdd], fun i hi => ?_⟩
  refine ⟨_, _, hx i hi, hy i hi, ?_⟩
  simpa [done] using g.inside ⟨i, by omega⟩ hi

/-- The number of blocks our launcher computes in 32 bits, `(n + 255) / 256`
(`residual_add_into` in aprender-serve), meets both conditions on the grid up to
`n = 2 ^ 32 - 256`. -/
theorem residual_blocks_ok (n : BitVec 32) (hn : n.toNat ≤ 2 ^ 32 - 256) :
    n.toNat ≤ ((n + 255) / 256).toNat * 256 ∧ ((n + 255) / 256).toNat * 256 ≤ 2 ^ 32 := by
  have h : (n + 255).toNat = n.toNat + 255 := by
    rw [BitVec.toNat_add, show (255 : BitVec 32).toNat = 255 from rfl]; omega
  rw [BitVec.toNat_udiv, h, show (256 : BitVec 32).toNat = 256 from rfl]
  omega

/-- One more and the sum wraps around: no block at all is launched. -/
theorem residual_blocks_wrap : ((BitVec.ofNat 32 (2 ^ 32 - 255) + 255) / 256).toNat = 0 := by
  decide

end ProvableContracts.Ptx
