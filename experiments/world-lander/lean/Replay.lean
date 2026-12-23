import Lander
import RealCraft
/-!
Does the Rust that flies do what the proved rules say? Replay its games here and compare every state.

    cargo run --release --bin games -- logs 5000 > /tmp/simple.txt
    cargo run --release --bin games -- logs 5000 real > /tmp/real.txt
    lean -o Lander.olean Lander.lean && lean -o RealCraft.olean RealCraft.lean
    LEAN_PATH=. lean --run Replay.lean simple /tmp/simple.txt
    LEAN_PATH=. lean --run Replay.lean real /tmp/real.txt
-/

/-- What the replay needs to know of a craft: its start, its step, and its state as eight numbers. -/
structure World where
  State : Type
  start : Fin 64 → State
  step : State → Bool → Int → State
  words : State → List Int

def simple : World where
  State := Lander.State
  start := Lander.start
  step s burn turn := Lander.step s ⟨burn, turn⟩
  words s := [s.t, s.x, s.y, s.vx, s.vy, s.tilt, s.fuel,
    match s.phase with | .flying => 0 | .landed => 1 | .crashed => 2]

def real : World where
  State := RealCraft.State
  start := RealCraft.start
  step s burn turn := RealCraft.step s ⟨burn, turn⟩
  words s := [s.t, s.x, s.y, s.vx, s.vy, s.tilt, s.fuel,
    match s.phase with | .flying => 0 | .landed => 1 | .crashed => 2]

def rot5 (h : UInt64) : UInt64 := (h <<< 5) ||| (h >>> 59)

def fnv (h : UInt64) (w : Int) : UInt64 := Id.run do
  let mut h := h
  let mut u : UInt64 := UInt64.ofInt w
  for _ in [0:8] do
    h := (h ^^^ (u &&& 255)) * 0x100000001b3
    u := u >>> 8
  return h

/-- One line a game: the start, the presses as digits 0 to 5, and the chained hash the Rust printed. -/
def replay (w : World) (file : String) : IO UInt32 := do
  let mut games := 0
  let mut moves := 0
  let mut landed := 0
  let mut bad := 0
  for l in ← IO.FS.lines file do
    let f := (l.splitOn " ").toArray
    let k := f[0]!.toNat!
    if h : k < 64 then
      let mut s := w.start ⟨k, h⟩
      let mut c : UInt64 := 0
      for ch in f[1]!.toList do
        let d := ch.toNat - 48
        s := w.step s (decide (3 ≤ d)) ((d % 3 : Nat) - 1)
        c := rot5 c ^^^ (w.words s).foldl fnv 0xcbf29ce484222325
        moves := moves + 1
      games := games + 1
      if (w.words s).getLast? = some 1 then landed := landed + 1
      if toString c ≠ f[2]! then bad := bad + 1
  IO.println s!"{games} games, {moves} moves, {landed} landings, {bad} differ"
  return if bad = 0 ∧ 0 < moves then 0 else 1

def main : List String → IO UInt32
  | ["simple", file] => replay simple file
  | ["real", file] => replay real file
  | _ => do IO.eprintln "say simple or real, then the file"; return 2
