# Release Train v2 Specification

**Status**: Proposed (PR 1 of 2 — Spec + Auto-Topological Publisher)
**Date**: 2026-12-31
**Target Milestones**: `v0.83.3` (PR 1), `v0.84.0` (PR 2)

---

## 1. Root Cause Summary (`v0.83.2` Wall-Clock Analysis)

The `v0.83.2` release cut required roughly seven hours of wall-clock time across serial verification, manual coordination overhead, and sequential crate publishing with fixed per-crate sleep delays. The target for Release Train v2 is an end-to-end cut time of `<= 25 min` on a green merge commit (`MC`) without weakening any existing release, branch, or tag protection gate.

Primary bottlenecks addressed in v2:
1. **Serial Pre-Tag Gates**: Clean-room verification, `models_t1`, and crate-contents/preflight ran sequentially instead of concurrently against the same `MC`.
2. **Release-Window Serialization**: Coordinating multi-hour serial verification against `main` stalled routine development merges and accumulated merge conflicts.
3. **Static Publish List & Per-Crate Sleeps**: Manually maintained `publish-order.txt` drifted as crates were added/renamed, and sequential `cargo publish` with fixed per-crate sleeps serialized 82+ workspace crates across ~15+ minutes of pure idle wait.
4. **Non-Idempotent Post-Tag Resume**: Partial publish or binary-asset failures required manual recovery instead of safe, idempotent re-entry.

---

## 2. Pinned-Commit Execution & Linear History Invariant

Release Train v2 preserves all required branch protection and linear-history guarantees while decoupling verification runtime from unrelated merges:
- **Bump-on-`main`**: The version-bump PR lands on `main` through standard required checks as merge commit `MC`, preserving strict linear history and the linear-history ancestor invariant (`tag_sha` is a direct ancestor of `origin/main`).
- **Pinned `MC` Execution**: Stage 1 and Stage 2 release workflows check out and verify the exact pinned `MC` SHA, keeping all existing `main` branch protection rules and required checks intact.

---

## 3. Two-Stage Parallel DAG (`.github/workflows/release.yml`)

### Stage 1 — Pre-Tag Parallel Verification (Pinned to `MC`)

All three verification legs run in parallel on `MC`:
```text
MC ──┬── clean-room(MC, attested SHA-deduped)
     ├── models_t1 (PTY-detached)
     └── crate-contents + preflight
```
- **Attested SHA-Deduped Clean-Room**: May reuse an existing green clean-room receipt only when all fail-closed integrity and freshness checks pass: exact `MC` commit SHA match, exact Git tree SHA match, exact clean-room container image digest match, and bounded receipt age (TTL). Any mismatch, missing attestation, or expired receipt fails closed and triggers a fresh clean-room verification run.
- **PTY-Detached `models_t1`**: Runs model verification detached from interactive PTY hang risks.
- **Crate-Contents + Preflight**: Verifies tarball contents, license/README metadata, and workspace version alignment in parallel.

### Operator-Approved Tag Gate

Once all three Stage 1 legs are green on `MC`:
- Tag creation remains strictly operator-approved under the repository's tag-protection ruleset for both patch (`vX.Y.Z`) and minor/major (`vX.Y.0`) cuts.
- No automated workflow bypasses tag protection without explicit operator approval.

### Stage 2 — Post-Tag Idempotent Parallel Release

```text
vX.Y.Z tag ──┬── binary-release (18 assets)
             └── topo_publish.sh (auto-Kahn + OIDC)
                      │
                      ▼
       verify 18/18 assets + all crates live + post_publish_smoke PASS
                      │
                      ▼
       publish GitHub release (draft=false) + close milestone
```
- **Crate Count Reconciliation**: The primary workspace contains `82` publishable crates (resolved dynamically from `cargo metadata`); when bundled with `2` out-of-workspace crates passed via `--extra-manifest`, the full release set is `84` crates.
- **Idempotent Resume**: Both `binary-release` and `topo_publish.sh` check already-published artifacts/versions (confirming crates are live and unyanked on `index.crates.io`) and skip completed units cleanly on retry.
- **Release Gate**: The GitHub release transitions from `draft=true` to `draft=false` and the milestone closes only after 18/18 binary assets, all planned crates (82 workspace + any `--extra-manifest` crates) are confirmed live and unyanked on crates.io, and `post_publish_smoke` passes.

---

## 4. Auto-Topological Publisher (`scripts/release/topo_publish.sh`)

`scripts/release/topo_publish.sh` replaces static publish lists with a zero-Python (`bash + jq + awk`) DAG publisher:
1. **Dynamic Kahn Levels**: Extracts all publishable crates.io workspace crates (`publish == null` or `publish` containing `"crates-io"`, plus optional `--extra-manifest` for out-of-workspace crates filtered strictly to each manifest's own package) from `cargo metadata --no-deps --format-version 1`, using `normal` + `build` dependencies (excluding `dev` dependencies) to compute deterministic ASCII-sorted Kahn topological levels with per-crate versions.
2. **Fail-Closed & Anti-Vacuity**: Refuses empty crate sets (`0` crates), refuses duplicate crate names across manifests, refuses dependency cycles including self-cycles (reporting the exact unvisited cycle members), and fails closed if any workspace crate version disagrees with `--target X.Y.Z`.
3. **Full Verification & Every-Level Sparse-Index Poll**: Runs `cargo publish` with Cargo's default package verification enabled (no `--no-verify`) under bounded concurrency (`--max-parallel N`, default `2`) with strict HTTP 429 exponential backoff, then polls the Cargo sparse index (`https://index.crates.io/...`) for every crate's own version after **every** DAG level—including the final level—before exiting.
4. **Idempotent Skip & OIDC Guard**: Skips any crate confirmed live and unyanked at its target version on the sparse index, verifies crates.io live status before treating an "already exists/uploaded" response as a skip, and clears both `CARGO_REGISTRY_TOKEN` and `CARGO_REGISTRIES_CRATES_IO_TOKEN` unless `TOPO_PUBLISH_USE_OIDC=1` is explicitly set.
5. **Self-Testing (`--self-test`)**: Verifies empty-universe anti-vacuity, 2-node and self-cycle detection, multi-level diamond DAG + registry filtering, duplicate crate rejection, already-live skip + all-level polling + `--target` mismatch failure, non-vacuous OIDC token stripping, and CLI/URL edge cases before any release run.

---

## 5. Two-PR Rollout Plan

1. **PR 1 (`v0.83.3`, `paiml/aprender`)**:
   - Lands `docs/specifications/release-train-v2-spec.md` and `scripts/release/topo_publish.sh` (`--plan`, `--dry-run`, `--target`, `--max-parallel`, `--extra-manifest`, `--self-test`).
   - Zero impact on existing release workflows while allowing immediate `--plan`, `--dry-run`, and `--self-test` validation.
2. **PR 2 (`v0.84.0`, `paiml/aprender` + CI infrastructure configuration)**:
   - Wires Stage 1 / Operator-Approved Tag Gate / Stage 2 into `.github/workflows/release.yml` calling `scripts/release/topo_publish.sh`.
   - Configures dedicated high-memory release runners in CI infrastructure configuration while preserving existing branch and tag-protection rulesets.
