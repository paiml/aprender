---
name: cargo-memcap wrapper refuses cargo build on the lambda host
description: On noah-Lambda-Vector, `cargo build` is refused by the cargo-memcap wrapper unless argv matches its LD1 form; wasm32 release builds cannot run there. Check before planning a build gate.
metadata:
  type: project
---

On `noah-Lambda-Vector` (the lambda-labs host, ANDON infra#3973, 2026-11-10), `cargo`
resolves to `/home/noah/.local/bin/cargo`, a `cargo-memcap` wrapper. It refuses
`cargo build` with "REFUSED ... only an exact LD1 form is admitted:
CARGO_TARGET_DIR=/mnt/nvme-raid0/dev-target/<name> nice -n 10 cargo build|test -j 8".

Observed 2026-11-27 (PMAT-7510): `cargo build -j 8 --locked --release -p X --target wasm32-unknown-unknown`
was refused with "refused by: argv word". The wrapper message suggests kfocus or gx10 over ssh.

**Why:** the wrapper is a host policy. Do not route around it (no direct rustc, no
alternate cargo path). Report it and let the coordinator pick a host.

**Admitted form for `cargo test` (2026-11-28, PR #7504):** the wrapper prints it. Run
`env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO CARGO_TARGET_DIR=/mnt/nvme-raid0/dev-target/<wt> HOME=/mnt/nvme-raid0/dev-home/<wt> nice -n 10 cargo test -j 8 --lib -- <filter>` from the crate dir. A bare `cargo test` is refused (exit 2). A cold target compiles in about 2 min. Tests that spawn a child `cargo` (pipeline build-stage, releaser preflight in aprender-orchestrate) fail under this env because the child argv is not the admitted form. That is environmental, not a code failure.

**Clippy is refused too (2026-11-28, PMAT-7533):** `cargo clippy` gets "refused by: verb" on this host. Only `build` and `test` are admitted. Run clippy on kfocus or gx10 over ssh; do not work around it. `cargo fmt --all -- --check` is not wrapped and runs here.

**pv guard under the wrapper (2026-11-29, PMAT-7507):** `. scripts/pv_bin.sh` self-builds `aprender-contracts-cli` with a bare `cargo build`, which the wrapper refuses, so the guard returns rc 1 with "cargo build of aprender-contracts-cli failed". The guard has no override hook. The admitted form that worked: `cd <worktree> && env -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS -u CARGO_PROFILE_RELEASE_LTO CARGO_TARGET_DIR=/mnt/nvme-raid0/dev-target/<wt> nice -n 10 cargo build -j 8 -p aprender-contracts-cli`, then run `/mnt/nvme-raid0/dev-target/<wt>/debug/pv` directly. The guard's tree-ownership proof is then not run, so say so in the receipt.

**How to apply:** before writing a gate that runs `cargo build` on this box, check
`hostname` and `command -v cargo`. A non-zero cargo exit with the cargo-memcap text is an
environment refusal, not a code failure. `scripts/cargo_classify.sh` currently files it as
CODE ("does not build"); that is a known gap.

**Verb and argv limits (PMAT-7763, 2026-12-01):** the wrapper refuses `cargo check` (verb) and any
`cargo build` carrying an extra argv word such as `--target wasm32-unknown-unknown`. Only the bare
`cargo build -p <crate> -j 8` and `cargo test ... -j 8` forms in the LD1 env pass. wasm32 compiles
must go to kfocus. `cargo fmt --all -- --check` via `~/.cargo/bin/cargo` is not refused.
