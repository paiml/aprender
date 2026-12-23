# Lean proofs about translated Rust

The main tree (`../lean`) proves statements about models that people wrote. Here the model is the
Rust code itself: Charon and Aeneas translate it into Lean, and the theorem is about the result.

| Rust | Lean made from it | Theorem |
|---|---|---|
| `aprender-serve/src/quantize/q4k_chunk_sums.rs` | `ProvableContracts/Generated/Q4kChunkSums.lean` | `ProvableContracts.Q4K.q4k_q8k_chunk_sums_spec` |

**Own Lean version.** Aeneas (`main`, 23 December 2026) supports Lean 4.36.0; its move to 4.37 is an
open pull request (AeneasVerif/aeneas#1670). So this tree has its own `lean-toolchain`. When Aeneas
supports the version of the main tree, move the files there.

**Check it**

- `lake exe cache get && lake build` here: the proof.
- `AENEAS_BIN=... ./regen.sh`: the Lean file is really what the tool makes from the Rust file.
- `cargo test -p aprender-serve --lib q4k_chunk_sums`: the Rust file is the one that was translated
  (`Generated/q4k_chunk_sums.rs` is its copy), and the sums are right.

After a change of the Rust file: `./regen.sh --write`, then `lake build`.

**Trusted, not proved:** Charon, Aeneas and its Lean model of Rust's core library, rustc, and the
statement itself. The vector paths (AVX2, AVX-512, NEON, WASM) are other code and are not covered.
