---
name: ci-tools guard scripts under cargo-memcap
description: scripts that self-build aprender-ci-tools are refused on the lambda-labs worktree host; build in the admitted LD1 form and point CI_TOOLS_BIN at it
metadata:
  type: project
---

On this host the cargo-memcap wrapper refuses `cargo build -q --locked -p aprender-ci-tools` (the form scripts/ci_tools_bin.sh uses). The guard then fails with "ci_tools_bin: cargo build failed" and rc 1 with no output, so `bash scripts/spec_conformance.sh` cannot self-build here.

Admitted form that works: `cd crates/aprender-ci-tools && CARGO_TARGET_DIR=/mnt/nvme-raid0/dev-target/<name> nice -n 10 cargo build -j 8 -p aprender-ci-tools`. Verified 2026-11-28: the `-q` form without `nice -n 10 ... -j 8` is refused with "refused by: nice" (rc 2). Build with the `nice`/`-j 8` form, not `-q`. The mutation harness (`scripts/mutate_spec_conformance.sh`) builds in this form; point `MUTATE_TARGET_DIR` at `/mnt/nvme-raid0/dev-target/<name>`. The default under `$TMPDIR` is untested on this host; the run used the `/mnt/nvme-raid0/dev-target` override. Then `export CI_TOOLS_BIN=/mnt/nvme-raid0/dev-target/<name>/debug/aprender-ci-tools` and run the guard. ci_tools_bin honours a preset CI_TOOLS_BIN.

`cargo test` is refused when CARGO_PROFILE_RELEASE_LTO is in the shell env. Use `env -u CARGO_PROFILE_RELEASE_LTO -u CARGO_PROFILE_RELEASE_CODEGEN_UNITS CARGO_TARGET_DIR=... HOME=/mnt/nvme-raid0/dev-home/<name> nice -n 10 cargo test -j 8 -p <crate>`.

`cargo clippy` is refused outright. Record it as not measured. Do not route around it.

Temp copies: `git archive HEAD | tar -x -C /tmp/...` gives a full tree. A partial copy (scripts plus evidence only) makes the C3 surface rows fail, which is an artifact of the copy and not a finding.

**Why:** the wrapper is an operator guard (infra#3973). **How to apply:** whenever a guard script self-builds a cargo binary on this host, check the argv against the LD1 form first.
