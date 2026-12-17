# GitHub-Only Merge-Path Dependencies (EPIC #8989, MT-09)

This document inventories every GitHub-only merge-path dependency in `.github/workflows/`
and defines its concrete own-host replacement for sovereign CI/merge execution.

## 1. Workflow Inventory (`merge_group` and `mg-` references)

| Workflow File | Line(s) | GitHub-Only Dependency | Role |
| :--- | :--- | :--- | :--- |
| `ci.yml` | 29, 63 | `on: merge_group` trigger & concurrency | Dispatches merge-queue batch runs; cancels superseded queue entries. |
| `ci.yml` | 107, 136-138 | `mg-reuse` job (`github.event.merge_group.*`) | Reads queue head/base SHAs to skip `x86-main`/`determinism` when PR head matches. |
| `ci.yml` | 156-183 | `mg-reuse-wt` job (`merge_group` only) | Resolves whether `workspace-test-shard` can reuse an earlier green run. |
| `ci.yml` | 189 | `mg-reuse-self-test` job | Runs `ci_mg_reuse.sh` self-tests on `pull_request`, `merge_group`, and `push`. |
| `ci.yml` | 501-1329 | `merge_group` event conditionals & `verdict` | Gates `x86-main`, `guards`, `determinism`, and `verdict` on `merge_group` outputs. |
| `nightly-quality.yml` | 26, 50, 1371-1397 | `mg-reuse-self-test` / `mg-reuse-lab` | Nightly lab lane testing `ci_mg_reuse.sh` and `ci_wait_cancel.sh`. |
| `nightly.yml` | 2062 | `github.event.merge_group.base_sha` | Fallback base SHA expression when computing diff ranges. |

## 2. Branch Protection & Org Ruleset Enforcement

- **Required status checks**: GitHub branch protection / org rulesets require `verdict` (and
  associated `ci.yml` jobs) to pass on the synthetic `merge_group` ref before GitHub
  fast-forwards `main`.
- **Merge queue serialization**: GitHub's merge queue forms speculative batches, manages
  kicked/re-enqueued entries, and blocks direct pushes to `main` outside the queue.
- **GitHub API coupling**: `scripts/ci_mg_reuse.sh` queries GitHub Actions workflow-run
  APIs to verify prior green runs for `mg-reuse` and `mg-reuse-wt`.

## 3. Own-Host Replacements

| GitHub-Only Mechanism | Own-Host Replacement |
| :--- | :--- |
| `on: merge_group` & GitHub merge queue | **Pre-merge batch runner (MT-10)**: local/self-hosted queue daemon that rebases candidate branches onto `main` and runs the gate suite. |
| `mg-reuse` / `mg-reuse-wt` (GitHub API lookup) | **Signed tree receipt**: content-addressed receipt (tree SHA + gate verdict + Ed25519/HMAC signature) stored locally/in object store; skip re-run when tree SHA matches a valid receipt. |
| `mg-reuse-self-test` (`ci.yml`, `nightly-quality.yml`) | **Local gate self-test**: run `scripts/ci/audit_github_dependence.sh --self-test` and batch-runner self-tests directly in the own-host pre-merge pipeline. |
| `github.event.merge_group.{head_sha,base_sha,head_ref}` | **Explicit git refs**: pass `BASE_SHA` and `HEAD_SHA` from `git rev-parse` in the batch runner environment. |
| Branch protection + GitHub merge button | **Local fast-forward push**: after the batch runner emits a valid signed tree receipt, push `git push origin <verified-sha>:refs/heads/main` (fast-forward only) from the trusted runner. |

## 4. Verification

Run `bash scripts/ci/audit_github_dependence.sh` to verify that every workflow file in
`.github/workflows/` containing `merge_group` or `mg-` is documented here.
