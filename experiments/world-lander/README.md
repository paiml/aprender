# A lander whose rules are proved

A sketch. It never merges. It has its own workspace, so it cannot touch the normal build or CI.

A world is a start, some laws and a list of inputs. This one is a lunar lander, in whole numbers only.
No clock, no float, no random call. The same inputs give the same bits on every machine.

The rules are written once, in `src/lander.rs`, over a number type. `i64` flies them. `Line`, a number
nobody has fixed yet, proves them. So the proof reads the lines that fly the craft, not a copy.

## Run it

```text
cargo run --release --bin judge                       # every law, for both craft
cargo test                                            # 136 attacks, all refused, in about a second
cargo run --release --bin games -- trace 100000       # 373d3b15c5cd0050, native, Node and Chrome
cd lean && lean Lander.lean && lean RealCraft.lean     # the same laws in Lean, about 10 minutes and 5 GB
```

## The nine laws

They hold for every start and every list of presses.

1. The tank never goes below zero, or above full.
2. No free push. Speed never beats what fuel and gravity paid for.
3. Every game ends. The simple craft by tick 2,354 (78 s). The real craft by tick 3,175 (106 s).
4. A landing is earned: slow, upright and on the pad. No play ends in the air.
5. The end is final.
6. Every one of the 64 starts can be won.
7. No number outgrows 32 bits.
8. The explanation of the fall speed adds up: what the engine gave, less what gravity took.
9. Every crash has a reason: too fast, tilted or off the pad. No perfect landing is ever called a crash.

There are two craft. The simple one always pushes the same. The real one gets lighter as it burns, so its
push grows from 14 to 26 in eight steps. It is one table more, and the same rules.

## The judge

`src/judge.rs` knows one idea. If a thing is true at the start, and every tick keeps it true, it is always
true. The whole proof is fifteen facts and four sums. The judge splits a tick into every tilt, every press
and every answer the rules can get, and adds up whole numbers. It does nothing else.

| | Simple craft | Real craft |
|---|---|---|
| Cases | 2,223 | 7,410 |
| Sums | 45,010 | 147,385 |
| Native | 12 ms | 36 ms |
| Chrome 159, first press | 34 to 64 ms | 71 to 100 ms |
| Chrome 159, after that | 9 to 34 ms | 29 to 58 ms |

Both craft, the pilot and the judge are 12 KB of WASM with Brotli (14 KB with gzip).
Built with `opt-level = 3` they are 17 KB, and the real craft's first press takes 44 to 71 ms.
Five fresh browser profiles for each number, on one x86-64 machine with two slow cores.

## The attacks

`tests/attacks.rs` hands the judge a broken world or a broken proof: 23 broken rules, 3 broken starts,
15 deleted facts, 22 bent sums and 5 false claims, for each craft. Nothing is rebuilt. No source is changed.
All 136 are refused, for 14 different reasons, and the test fails if a reason has no attack.

An early version of this judge let four broken rules through. A crash threw the craft into the sky. A play
ended in mid-air. A dry craft started again after the end. The explanation went on after the end.
A fifth broke no law at all: it called a perfect landing a crash. Nothing said it may not. Now law 9 does.
Each is now an attack. When you find the next hole, add it here first.

## The second judge

`lean/Lander.lean` states the same laws in Lean 4 for the simple craft, `lean/RealCraft.lean` for the real one.
No Mathlib, no `sorry`, and only the standard axioms. Most of the time goes into law 6: the kernel flies one
landing for each of the 64 starts.

Lean reads a copy of the rules, not the Rust. `lean/Replay.lean` checks that copy against the Rust:

| | Simple craft | Real craft |
|---|---|---|
| Games replayed | 5,000 | 5,000 |
| Moves compared, state by state | 3,236,336 | 3,292,961 |
| States that differ | 0 | 0 |

Each file in `lean/bugs/` plants one bug in `Lander.lean`. All nine go red.

The two judges cover each other. Ours reads the real code, but we wrote it. Lean is not ours, but it reads a copy.

## What you still have to trust

The Rust compiler. `Num for i64`, which is plus and minus. The one line in `fly` that answers `v >= 0`.
And the judge itself, until Lean says the same.

## What is missing

- A Kani harness. A run on ARM. Line coverage was not measured.
- Checked with Lean 4.33.0. The Lean project in this repo pins v4.29.0-rc4. Check it there first.
- The judge can only add. A law that needs the product of two unknowns is beyond it.
- Law 8 explains the fall speed only, not the sideways speed.
