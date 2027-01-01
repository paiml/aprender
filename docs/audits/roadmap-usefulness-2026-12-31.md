# Roadmap audit — usefulness to strangers (2026-12-31)

**Reference:** `cecfb4dc938` (`chore(release): bump workspace to 0.83.2`)
**Question:** if every roadmap milestone hits, does a stranger get useful work out of `apr` — and what proves it?

## Verdict

The roadmap proves **internal correctness against insider gates**. It does not yet prove
**usefulness to a stranger**. A new user still has to assemble the first-run path from the
repo, a toolchain, a network model download, and hardware/pinned comparators that only the
project has. The missing artifact is a public, offline, falsifiable stranger receipt.

This audit supplies that artifact: `scripts/stranger-proof.sh`, its checked-in toy fixture,
and a receipt under `evidence/stranger-proof/`.

## Findings (measured in this tree)

| # | Finding | Evidence |
|---|---|---|
| 1 | **`ROADMAP.md` is stale at the top.** It calls v0.59.0 current (2026-07-04); the workspace is 0.83.2 (2026-12-31). | `ROADMAP.md:7-39`, `Cargo.toml:186`, `CHANGELOG.md:38` |
| 2 | **Roadmap counts are stale.** It says 86 crates and 104 subcommands; this tree has 96 workspace packages, and the installed 0.83.0 `apr --help` lists 120 top-level commands. `ROADMAP.md` also repeats the 25,300-test figure; the 2026-12 audit measured ~83,500 executed lib tests. | `cargo metadata --no-deps`, `apr --help`, `docs/specifications/APR-ARCH-AUDIT-2026-12.md` §1, `docs/specifications/fable-architectural-review.md` §7a |
| 3 | **A withdrawn competitor claim is still in the mission table.** `ROADMAP.md:55` says P4 decode is "1.2–1.37× on RTX 4090"; `docs/BEATS.md` withdrew 1.371× and records parity (1.015–1.109×) plus a narrow llama.cpp loss. | `ROADMAP.md:55`, `docs/BEATS.md:55-66,235-286` |
| 4 | **No milestone owns "a stranger can use this".** The canonical roadmap has 1,205 items (316 completed, 759 planned, 124 in progress, 6 blocked) and every completion criterion in the BEAT campaign is an internal contract/gate, not a first-run user outcome. | `docs/roadmaps/roadmap.yaml`; `ROADMAP.md:43-62` |
| 5 | **The repo's dogfood gate is for maintainers, not strangers.** `scripts/dogfood.sh` requires a source checkout, cargo, jq, pinned comparators (`llama.cpp`, Ollama, Python/sklearn) and self-hosted GPU silicon. No single command took an installed binary to a useful result offline. | `scripts/dogfood.sh`, `evidence/dogfood/*`, `Cargo.toml` `[package.metadata.dogfood]` |
| 6 | **No valid checked-in model existed for an offline first run.** Measured with `apr 0.83.0`: `mnist_784x2.apr` and `tiny_sentiment.apr` are legacy APR and rejected; `sentiment_mini.apr` has an invalid header; `mock.gguf` and `qwen2-0.5b-q4.gguf` are 0 bytes; `golden_v2.apr` has no tokenizer. | `apr inspect`/`apr run` on each fixture; `ls -l` (0-byte GGUF files) |
| 7 | **The README first-run is still a target, not proven.** README says `apr run`/`apr list`/`apr rm` "are the target commands of the first-run plan; not all of them work in the current release yet" and points at #7477. | `README.md:43-56` |
| 8 | **Pre-built distribution is Linux-only.** `scripts/install.sh` errors on macOS/Windows and points those users at `cargo install`. Checksum verification exists; no minisign/signature verification is in the installer. | `scripts/install.sh` `detect_target()` |

## What was built as the proof

`scripts/stranger-proof.sh` runs against an **installed `apr` binary** (no source build, no
network, no GPU, no Python, no jq) and emits a JSON receipt. It checks:

1. `apr --version` prints an apr semver
2. `apr capability --offline --json` returns a non-empty registry
3. `apr devices --offline --json` returns `apr-devices-v1` with a CPU entry
4. the fixture's SHA-256 matches the pinned hash (`3c73bc…c6fe`)
5. `apr inspect` reports GGUF / qwen4exp / 6,360 params / 50 tensors
6. `apr validate` reports 50 tensors / 0 failures
7. `apr run … --offline --json` returns the pinned tokens `[4,11,9,7]` on CPU
8. `apr serve run …` answers `POST /v1/completions` with HTTP 200 and `completion_tokens: 4`

The model is `tests/fixtures/stranger/tiny-qwen4.gguf`, 33,888 bytes generated from the
existing `tiny_qwen4.rs` test writer. It is deliberately **not** an intelligence claim; it
proves the inspect → validate → infer → serve pipeline works for a stranger offline.

The proof is falsifiable: `--self-test` wraps the real binary with a forged `apr` that
returns wrong tokens from `run`, and requires the proof to fail with a `verdict: "fail"`
receipt (it does: rc 1, `FAIL infer`).

Run it:

```bash
cargo install aprender        # or the installer
scripts/stranger-proof.sh --receipt evidence/stranger-proof/apr-<version>-<date>.json
scripts/stranger-proof.sh --self-test
```

### What this proof does not claim

It does not prove model quality, GPU throughput, multi-turn agent parity, or that the README
quickstart works against Hugging Face. Those still need their own public, stranger-runnable
receipts. It closes the first gap: a stranger can install the binary and get a deterministic
useful result offline, and the proof turns red when the product is wrong.

## Criteria for future roadmap milestones to count as stranger-useful

1. **A stranger can run it**: installed binary, public model/dataset, one command, no insider
   fixtures or comparator install; receipt committed with the exact version/commit.
2. **It measures the user outcome**, not only an internal unit/contract: latency/tokens of a
   real public task, a real model download/run, a real HTTP response.
3. **It fails closed on a swapped binary/model**: pinned hashes and a mutation self-test.
4. **The roadmap's public claims match its measured scoreboard**: no stale version/count/win
   in the top table; withdrawals propagate to `ROADMAP.md` the same day.
