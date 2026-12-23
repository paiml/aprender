module
public import Mathlib.Data.Nat.Notation
public import Mathlib.Logic.Function.Basic
@[expose] public section

/-!
# A small part of PTX: how it is written, and what it does

Only the instructions that the kernels proved here use. `Kernel.print` gives the text of a kernel
character for character, so a theorem can say that it is about exactly the text our writer makes.
`run` is the meaning: threads take turns in any order (`sched`), one instruction at a time.

Trusted, because it is written by hand from NVIDIA's "PTX ISA" (8.8): `Instr.print` and `step`.
A step that the ISA leaves undefined (a wrong address, a missing label, the end of the text without
`ret`) is `none`, so "the run is `some`" says that none of this happens.
NVIDIA's compiler, which turns this text into machine code, is not part of this.
-/

namespace ProvableContracts.Ptx

/-- One instruction. Numbers name registers: `%r` 32 bit, `%rd` 64 bit, `%f` float, `%p`
predicate. -/
inductive Instr where
  | movSpecial (d : ℕ) (reg : String)
  | movImm (d v : ℕ)
  | madLo (d a b c : ℕ)
  | ldParam32 (d : ℕ) (name : String)
  | ldParam64 (d : ℕ) (name : String)
  | setpLt (p a b : ℕ)
  | braUnless (p : ℕ) (label : String)
  | mulWide (d a b : ℕ)
  | add64 (d a b : ℕ)
  | ldF32 (d addr : ℕ)
  /-- `rn`: the rounding is written out (`add.rn.f32`). Without it NVIDIA may merge the addition
  with a multiplication before it; this language has no float multiplication, so both mean the same. -/
  | addF32 (rn : Bool) (d a b : ℕ)
  | stF32 (addr v : ℕ)
  | label (l : String)
  | ret
  deriving DecidableEq

/-- A kernel: name, parameters (type, name), register declarations (type, prefix, count), code. -/
structure Kernel where
  name : String
  params : List (String × String)
  regs : List (String × String × ℕ)
  code : List Instr

/-! ## The text -/

/-- A number in decimal digits (at most 20 of them, enough for 64 bits). -/
def digits (v : ℕ) (fuel : ℕ := 20) : List Char :=
  match fuel with
  | 0 => []
  | k + 1 => (if v < 10 then [] else digits (v / 10) k) ++ [Char.ofNat (48 + v % 10)]

/-- A register: prefix and number. -/
def reg (pre : String) (i : ℕ) : List Char := pre.toList ++ digits i

/-- Operands with commas between them. -/
def ops : List (List Char) → List Char
  | [] => []
  | [a] => a
  | a :: as => a ++ ", ".toList ++ ops as

/-- `    opcode operands;` -/
def line (op : String) (as : List (List Char)) : List Char :=
  "    ".toList ++ op.toList ++ [' '] ++ ops as ++ ";\n".toList

/-- `[inner]` -/
def mem (inner : List Char) : List Char := '[' :: inner ++ [']']

/-- The text of one instruction. -/
def Instr.print : Instr → List Char
  | movSpecial d s => line "mov.u32" [reg "%r" d, s.toList]
  | movImm d v => line "mov.u32" [reg "%r" d, digits v]
  | madLo d a b c => line "mad.lo.u32" [reg "%r" d, reg "%r" a, reg "%r" b, reg "%r" c]
  | ldParam32 d x => line "ld.param.u32" [reg "%r" d, mem x.toList]
  | ldParam64 d x => line "ld.param.u64" [reg "%rd" d, mem x.toList]
  | setpLt p a b => line "setp.lt.u32" [reg "%p" p, reg "%r" a, reg "%r" b]
  | braUnless p l => "    @!".toList ++ reg "%p" p ++ " bra ".toList ++ l.toList ++ ";\n".toList
  | mulWide d a b => line "mul.wide.u32" [reg "%rd" d, reg "%r" a, reg "%r" b]
  | add64 d a b => line "add.u64" [reg "%rd" d, reg "%rd" a, reg "%rd" b]
  | ldF32 d a => line "ld.global.f32" [reg "%f" d, mem (reg "%rd" a)]
  | addF32 rn d a b =>
    line (if rn then "add.rn.f32" else "add.f32") [reg "%f" d, reg "%f" a, reg "%f" b]
  | stF32 a v => line "st.global.f32" [mem (reg "%rd" a), reg "%f" v]
  | label l => l.toList ++ ":\n".toList
  | ret => "    ret;\n".toList

/-- The parameter lines. -/
def printParams : List (String × String) → List Char
  | [] => []
  | [(t, x)] => "    .param .".toList ++ t.toList ++ [' '] ++ x.toList ++ ['\n']
  | (t, x) :: ps =>
    "    .param .".toList ++ t.toList ++ [' '] ++ x.toList ++ ",\n".toList ++ printParams ps

/-- The text of a kernel. -/
def Kernel.print (k : Kernel) : List Char :=
  ".visible .entry ".toList ++ k.name.toList ++ "(\n".toList ++ printParams k.params ++
  ") {\n".toList ++
  k.regs.flatMap (fun (t, x, c) => "    .reg .".toList ++ t.toList ++ "  ".toList ++ x.toList ++
    ['<'] ++ digits c ++ ">;\n".toList) ++
  ['\n'] ++ k.code.flatMap Instr.print ++ "}\n".toList

/-! ## The meaning -/

/-- Global memory in 4-byte words, by the address of the first byte. `none`: not ours to touch. -/
abbrev Mem := BitVec 64 → Option (BitVec 32)

/-- What a thread knows about its place, the launch's parameters, and the GPU's `add.rn.f32`. -/
structure Env where
  special : String → Option (BitVec 32)
  param32 : String → Option (BitVec 32)
  param64 : String → Option (BitVec 64)
  fadd : BitVec 32 → BitVec 32 → BitVec 32

/-- A thread: the next instruction and the registers. -/
structure Thread where
  pc : ℕ
  r : ℕ → BitVec 32
  rd : ℕ → BitVec 64
  f : ℕ → BitVec 32
  p : ℕ → Bool

/-- A 4-byte load: the address must be a multiple of 4 and ours. -/
def load (m : Mem) (a : BitVec 64) : Option (BitVec 32) := if a.toNat % 4 = 0 then m a else none

/-- One instruction of one thread: its next state, and the word it writes, if any. -/
def step (e : Env) (code : List Instr) (m : Mem) (s : Thread) :
    Option (Thread × Option (BitVec 64 × BitVec 32)) :=
  let next := s.pc + 1
  let r32 (d : ℕ) (v : BitVec 32) :=
    some ({ s with pc := next, r := Function.update s.r d v }, none)
  let r64 (d : ℕ) (v : BitVec 64) :=
    some ({ s with pc := next, rd := Function.update s.rd d v }, none)
  match code[s.pc]? with
  | none => none
  | some i => match i with
    | .movSpecial d x => (e.special x).bind (r32 d)
    | .movImm d v => r32 d (BitVec.ofNat 32 v)
    | .madLo d a b c => r32 d (s.r a * s.r b + s.r c)
    | .ldParam32 d x => (e.param32 x).bind (r32 d)
    | .ldParam64 d x => (e.param64 x).bind (r64 d)
    | .setpLt p a b =>
      some ({ s with pc := next, p := Function.update s.p p (decide (s.r a < s.r b)) }, none)
    | .braUnless p l =>
      if s.p p then some ({ s with pc := next }, none)
      else (code.idxOf? (.label l)).map fun t => ({ s with pc := t }, none)
    | .mulWide d a b => r64 d ((s.r a).setWidth 64 * (s.r b).setWidth 64)
    | .add64 d a b => r64 d (s.rd a + s.rd b)
    | .ldF32 d a =>
      (load m (s.rd a)).map fun v => ({ s with pc := next, f := Function.update s.f d v }, none)
    | .addF32 _ d a b =>
      some ({ s with pc := next, f := Function.update s.f d (e.fadd (s.f a) (s.f b)) }, none)
    | .stF32 a v => (load m (s.rd a)).map fun _ => ({ s with pc := next }, some (s.rd a, s.f v))
    | .label _ => some ({ s with pc := next }, none)
    | .ret => some (s, none)

/-- All threads and the memory they share. -/
structure Machine (T : ℕ) where
  threads : Fin T → Thread
  mem : Mem

/-- Thread `t` takes one step. -/
def Machine.turn {T : ℕ} (env : Fin T → Env) (code : List Instr) (s : Machine T) (t : Fin T) :
    Option (Machine T) :=
  (step (env t) code s.mem (s.threads t)).map fun (th, w) =>
    ⟨Function.update s.threads t th, match w with
      | none => s.mem
      | some (a, v) => Function.update s.mem a (some v)⟩

/-- The threads take turns as `sched` says. -/
def run {T : ℕ} (env : Fin T → Env) (code : List Instr) (s : Machine T) (sched : List (Fin T)) :
    Option (Machine T) :=
  sched.foldlM (Machine.turn env code) s

/-- A thread that is about to run `ret` is finished. -/
def Thread.finished (code : List Instr) (s : Thread) : Prop := code[s.pc]? = some .ret

/-! ## What a launch gives -/

/-- The address of word `i` of the buffer at `a`. -/
def word (a : BitVec 64) (i : ℕ) : BitVec 64 := a + BitVec.ofNat 64 (4 * i)

/-- A buffer of `n` floats: on a 4-byte boundary, below the end of the 64-bit addresses, ours. -/
def Buffer (m : Mem) (a : BitVec 64) (n : ℕ) : Prop :=
  a.toNat % 4 = 0 ∧ a.toNat + 4 * n ≤ 2 ^ 64 ∧ ∀ i < n, (m (word a i)).isSome

/-- Two buffers of `n` floats are the same one or have no byte in common. -/
def SameOrApart (a b : BitVec 64) (n : ℕ) : Prop :=
  a = b ∨ a.toNat + 4 * n ≤ b.toNat ∨ b.toNat + 4 * n ≤ a.toNat

end ProvableContracts.Ptx
