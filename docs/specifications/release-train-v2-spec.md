# Release Train v2 Specification

**Status**: Proposed (PR 1 of 2 — Spec + Auto-Topological Publisher)
**Date**: 2026-12-31
**Target Milestones**: `v0.83.3` (PR 1), `v0.84.0` (PR 2)

---

## 1. Root Cause Summary (`v0.83.2` Wall-Clock Analysis)

The `v0.83.2` release cut required roughly seven hours of wall-clock time across serial verification, manual tag-unlock coordination, and sequential crate publishing with per-crate sleep delays. The target for Release Train v2 is an end-to-end cut time of `<= 25 min` on a green merge commit (`MC`).

Primary bottlenecks eliminated in v2:
1. **Serial Pre-Tag Gates**: Clean-room verification, `models_t1`, and crate-contents/preflight ran sequentially instead of concurrently against the same `MC`.
2. **Prolonged `main` Freeze**: Holding `main` frozen across the entire multi-hour release window stalled unrelated PR merges and accumulated merge conflicts.
3. **Static Publish List & Per-Crate Sleeps**: Manually maintained `publish-order.txt` drifted as crates were added/renamed, and sequential `cargo publish` with fixed per-crate sleeps serialized 84+ crates across ~15+ minutes of pure idle wait.
4. **Non-Idempotent Post-Tag Resume**: Partial publish or binary-asset failures required manual recovery instead of safe, idempotent re-entry.

---

## 2. Zero `main` Freeze & Linear History Invariant

Release Train v2 eliminates prolonged `main` freezes:
- **Bump-on-`main`**: The version-bump PR lands directly on `main` as merge commit `MC`, preserving strict linear history and the `R4` ancestor invariant (`tag_sha` is a direct ancestor of `origin/main`).
- **Immediate Lift**: As soon as `MC` merges on `main`, normal PR merges resume immediately; Stage 1 and Stage 2 release jobs execute against the pinned `MC` SHA without blocking subsequent development commits on `main`.

---

## 3. Two-Stage Parallel DAG (`.github/workflows/release.yml`)

### Stage 1 — Pre-Tag Parallel Verification (Pinned to `MC`)

All three verification legs run in parallel on `MC`:
```text
MC ──┬── clean-room(MC, SHA-deduped)
     ├── models_t1 (PTY-detached)
     └── crate-contents + preflight
```
- **SHA-Deduped Clean-Room**: Reuses an existing green clean-room receipt if `MC` was already verified.
- **PTY-Detached `models_t1`**: Runs model verification detached from interactive PTY hang risks.
- **Crate-Contents + Preflight**: Verifies tarball contents, license/README metadata, and workspace version alignment in parallel.

### Scoped Tag Gate (`tags-locked` Ruleset `24454023`)

Once all three Stage 1 legs are green on `MC`:
- **Patch Cuts (`vX.Y.Z`, `Z > 0`)**: Auto-approved; the Release App tags `MC` directly.
- **Minor & Major Cuts (`vX.Y.0`)**: Gated by a single 1-click approval in GitHub Environment `release-minor`.
- **Least-Privilege Bypass**: The `tags-locked` ruleset (`24454023`) bypass is strictly scoped to the Release App invoked from `.github/workflows/release.yml` on `main`.

### Stage 2 — Post-Tag Idempotent Parallel Release

```text
vX.Y.Z tag ──┬── binary-release (18 assets)
             └── topo_publish.sh (auto-Kahn + OIDC)
                      │
                      ▼
       verify 18/18 assets + 84/84 crates + post_publish_smoke PASS
                      │
                      ▼
       publish GitHub release (draft=false) + close milestone
```
- **Idempotent Resume**: Both `binary-release` and `topo_publish.sh` check already-published artifacts/versions and skip completed units cleanly on retry.
- **Release Gate**: The GitHub release transitions from `draft=true` to `draft=false` and the milestone closes only after 18/18 binary assets, 84/84 crates on crates.io, and `post_publish_smoke` all pass.

---

## 4. Auto-Topological Publisher (`scripts/release/topo_publish.sh`)

`scripts/release/topo_publish.sh` replaces static publish lists with a zero-Python (`bash + jq + awk`) DAG publisher:
1. **Dynamic Kahn Levels**: Extracts all publishable workspace crates (`publish != []`, plus optional `--extra-manifest` for out-of-workspace `provable-contracts*`) from `cargo metadata --no-deps --format-version 1`, using `normal` + `build` dependencies (excluding `dev` dependencies) to compute deterministic lexicographical Kahn topological levels.
2. **Fail-Closed & Anti-Vacuity**: Refuses empty crate sets (`0` crates) and refuses dependency cycles (reporting the exact unvisited cycle members).
3. **Single Sparse-Index Poll per Level**: Publishes crates within each level under bounded concurrency (`--max-parallel N`, default `2`) with adaptive HTTP 429 exponential backoff, then polls the Cargo sparse index (`https://index.crates.io/...`) once per level before advancing to the next level.
4. **Idempotent Skip & OIDC Guard**: Skips any crate already live at `--target X.Y.Z` on the sparse index, and runs `unset CARGO_REGISTRY_TOKEN` unless `TOPO_PUBLISH_USE_OIDC=1` is explicitly set.
5. **Self-Testing (`--self-test`)**: Verifies empty-universe anti-vacuity, cycle detection, multi-level diamond DAG ordering, and already-live skip behavior before any release run.

---

## 5. Two-PR Rollout Plan

1. **PR 1 (`v0.83.3`, `paiml/aprender`)**:
   - Lands `docs/specifications/release-train-v2-spec.md` and `scripts/release/topo_publish.sh` (`--plan`, `--dry-run`, `--target`, `--max-parallel`, `--extra-manifest`, `--self-test`).
   - Zero impact on existing `v0.83.2` release workflows while allowing immediate `--plan` and `--dry-run` validation.
2. **PR 2 (`v0.84.0`, `paiml/aprender` + `paiml/infra`)**:
   - Wires Stage 1 / Scoped Tag Gate / Stage 2 into `.github/workflows/release.yml` calling `scripts/release/topo_publish.sh`.
   - Configures priority `mem48` release runner pool and scoped `tags-locked` (`24454023`) Release App bypass in `paiml/infra`.
