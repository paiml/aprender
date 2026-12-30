import ProvableContracts.Theorems.WorldLander.Core

/-!
#9787: State-by-state replay of Rust-played `aprender-world` games against the
Lean 4 specification (`ProvableContracts.Theorems.WorldLander.step`).

Usage:
  cargo run -p aprender-world --example world_replay_logs -- 200 > /tmp/wl200.txt
  LEAN_PATH=<olean_dir> lean --run crates/aprender-contracts-staging/lean/scripts/world_lander_replay.lean /tmp/wl200.txt
-/

open ProvableContracts.Theorems.WorldLander

def words (s : State) : List Int :=
  [s.t, s.x, s.y, s.vx, s.vy, s.tilt, s.fuel,
    match s.phase with | .flying => 0 | .landed => 1 | .crashed => 2]

def rot5 (h : UInt64) : UInt64 := (h <<< 5) ||| (h >>> 59)

def fnv (h : UInt64) (w : Int) : UInt64 := Id.run do
  let mut h := h
  let mut u : UInt64 := UInt64.ofInt w
  for _ in [0:8] do
    h := (h ^^^ (u &&& 255)) * 0x100000001b3
    u := u >>> 8
  return h

/-- Replay `<start> <digits> <rust_fingerprint>` lines and verify 0 state mismatches. -/
def replay (file : String) : IO UInt32 := do
  let mut games : Nat := 0
  let mut moves : Nat := 0
  let mut landed : Nat := 0
  let mut bad : Nat := 0
  for l in ← IO.FS.lines file do
    if l.isEmpty then continue
    let f := (l.splitOn " ").toArray
    if f.size < 3 then
      IO.eprintln s!"malformed line: {l}"
      return 2
    let k := f[0]!.toNat!
    if h : k < 64 then
      let mut s := start ⟨k, h⟩
      let mut c : UInt64 := 0
      for ch in f[1]!.toList do
        let d := ch.toNat - 48
        s := step s ⟨decide (3 ≤ d), (d % 3 : Nat) - 1⟩
        c := rot5 c ^^^ (words s).foldl fnv 0xcbf29ce484222325
        moves := moves + 1
      games := games + 1
      if s.phase = .landed then landed := landed + 1
      if toString c ≠ f[2]! then bad := bad + 1
    else
      IO.eprintln s!"invalid start {k}"
      return 2
  IO.println s!"{games} games, {moves} moves, {landed} landings, {bad} differ"
  return if bad = 0 ∧ 0 < moves then 0 else 1

def main : List String → IO UInt32
  | [file] => replay file
  | _ => do
    IO.eprintln "usage: world_lander_replay.lean <logs-file>"
    return 2
