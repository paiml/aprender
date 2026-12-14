# BP-04: Where the Full Test Set Runs Before a Change Reaches `main`

Ticket: `#8481` (`BUILD-PERF-002`, tracking: `paiml/infra#6895`).
Measured at `2026-12-14T07:10:54Z`..`2026-12-14T07:11:01Z` (14-day window start `2026-11-30T07:12:00Z`).

**Does any job before `main` link or run the full set today? No — neither `pull_request` nor `merge_group` (inactive since `2026-11-05T15:25:11Z`) links or runs all `765` `crates/*/tests/` integration test targets (`pr-fast` links/runs only a diff subset in `SOME` mode or `3` root `aprender` targets in `ALL` mode, `mg-reuse-self-test` runs `1` target, `book-integration-tests` runs `1` path-gated target, `guards` runs `4` targets, and `workspace-test-shard` / `workspace-test` are gated to `push || schedule` where even `full` tier executes only the `196`-command `ci/explicit-test-commands.d/` subset).**

## 1. Required Checks & Integration Test Denominator

- Required contexts on `main`: `ci / gate` and `workspace-test` (`branches/main/protection`), `gate` (org ruleset `13878864`), `workspace-test` (org ruleset `19814559`); repo ruleset `17836320` ("Merge Queue (main)") has `rules: []`.
- Workspace `kind == ["test"]` targets: `768` total (`765` under `crates/*/tests/` + `3` in root `aprender`).
- Non-matching workflows in `.github/workflows/`: `fork-pr-closer.yml` (`pull_request_target` only, `697` runs in 14d, `no`/`no`), `binary-release.yml` (`release`/`workflow_dispatch`/`workflow_run` only), `release.yml` (`workflow_dispatch` only); `ops-maintenance.yml` `x86-main-shadow`/`probe`/`probe-gate`/`summary`, `nightly-gpu.yml` `b2-gpu`/`story-gate`/`story` are `workflow_dispatch`/`workflow_call`/`workflow_run`-only. No workflow triggers on `push` to `batch/*`.

## 2. Workflows & Jobs (`pull_request`, `merge_group`, `push`, `schedule`)

Workflow-trigger run counts are reported per workflow event (`per-job` execution vs conditional skip inside multi-cron/path-filtered runs is `not_measured` individually; workflow totals are exact).

| Workflow / Job | Trigger(s) | Required? | Runs (14d, workflow-trigger) | Int. Tests Linked | Int. Tests Run | Command / Evidence |
|---|---|---|---|---|---|---|
| `ci.yml` / `mg-reuse` | `push` (`main`) | no (in `gate`, `ci / gate`) | `push(main): 551` | no | no | `scripts/ci_mg_reuse.sh` |
| `ci.yml` / `mg-reuse-wt` | `merge_group` | no | `MG: 0` | no | no | `scripts/ci_mg_reuse.sh` (hardcodes `wt=0`) |
| `ci.yml` / `mg-reuse-self-test` | `pull_request` (!draft), `merge_group`, `push`, `schedule` | no (in `gate`) | `PR: 1946; MG: 0; push: 553; sched: 11` | subset (`1`) | subset (`1`) | `cargo test --locked -p aprender-contracts --test falsification_pr_spot_labels` |
| `ci.yml` / `pr-fast` | `pull_request` (!draft) | no (in `gate`, `ci / gate`) | `PR: 1946` | subset | subset | `scripts/ci/pr_fast_cargo.sh` (`ALL`: root `--tests`; `SOME`: planned `--tests --no-run`, direct `--test`) |
| `ci.yml` / `pr-light` | `pull_request` (!draft) | no (in `gate`, `ci / gate`) | `PR: 1946` | no | no | `guard-tree`, `pr-review-sign`, `cargo fmt --check`, cheap script checks |
| `ci.yml` / `x86-main` | `push`, `schedule` | no (in `gate`, `ci / gate`) | `push: 553; sched: 11; PR: 0; MG: 0` | subset (`6`) | subset (`6`) | `guard-cargo`: `validate_contracts`, `kani_harness_generation`, `probar_test_generation`, `falsification_spec_v10_tests`; `determinism[X64]`: `render_determinism`, `raster_determinism`; `sov.test`: `--lib` |
| `ci.yml` / `guards` | `merge_group` | no (in `gate`) | `MG: 0` | subset (`4`) | subset (`4`) | `guard-tree`, `guard-cargo` (same `4` targets), `vendored-schemas` |
| `ci.yml` / `runner-smells` | `pull_request` (!draft,!fork), `merge_group`, `push`, `schedule` | no | `PR: 1946; MG: 0; push: 553; sched: 11` | no | no | `paiml/.github/.github/workflows/runner-smells.yml` |
| `ci.yml` / `pr-authorize` | `pull_request` (!fork) | no | `PR: 1946` | no | no | `paiml/.github/.github/workflows/pr-gate.yml` |
| `ci.yml` / `no-pull-request-target` | `pull_request` (!fork) | no | `PR: 1946` | no | no | `no-pull-request-target-guard.sh`, `workflow-budget-guard.sh`, `check-pr-runner-labels.sh` |
| `ci.yml` / `x86-main-advisories` | `push` (when `mg-reuse.x86 == 1`) | no (in `gate`, `ci / gate`) | `push: 553` (skipped if `x86!=1`) | no | no | `scripts/ci/advisory_gate.sh` |
| `ci.yml` / `determinism` | `push`, `schedule` | no (in `gate`) | `push: 553; sched: 11; PR: 0; MG: 0` | subset (`2`) | subset (`2`) | `aprender-viz --test render_determinism`, `--test raster_determinism` |
| `ci.yml` / `workspace-test-shard` | `push`, `schedule` (4 shards) | no (feeds `workspace-test`) | `push: 553; sched: 11; PR: 0; MG: 0` | subset | subset | `--lib` + `ci/explicit-test-commands.d/` (`196` cmds) on `full`; touched+tree-readers on `quick` |
| `ci.yml` / `workspace-test-ran` | `pull_request` (needs `workspace-test-shard`) | no | `PR: 1946` (always skipped) | no | no | `echo` only (skipped because `workspace-test-shard` is `push \|\| schedule`) |
| `ci.yml` / `workspace-test` | `push`, `schedule` | **yes** | `push: 553; sched: 11; PR: 0; MG: 0` | no | no | Verdict fan-in + `sigma_executed.py` over `workspace-test-shard` |
| `ci.yml` / `ci-gate` (`ci / gate`) | `pull_request`, `merge_group`, `push`, `schedule` | **yes** | `PR: 1946; MG: 0; push: 553; sched: 11` | no | no | Verdict aggregator (`pr-light`+`pr-fast` on PR; `sov.gate` on push/MG/sched) |
| `ci.yml` / `gate` | `pull_request`, `merge_group`, `push`, `schedule` | **yes** | `PR: 1946; MG: 0; push: 553; sched: 11` | no | no | Verdict aggregator + `gate_truth_test.sh` (non-PR: `push`, `merge_group`, `schedule`, `workflow_dispatch`) |
| `ci.yml` / `ci-paths` | `pull_request` (!draft), `push`, `schedule` | no | `PR: 1946; push: 553; sched: 11` | no | no | `git diff --name-only` path filter |
| `ci.yml` / `book-build` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | no | no | `mdbook build book`, `check_book_*.sh`, `pmat comply check` |
| `ci.yml` / `book-deploy` | `push` (`main`, path) | no | `push(main): 551` (wf) | no | no | `actions/deploy-pages@v5` |
| `ci.yml` / `book-chapter-examples-compile` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | no | no | `cargo build -p aprender-core --example ch01..ch27` |
| `ci.yml` / `book-chapter-examples-run` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | no | no | `cargo run -p aprender-core --example ch01..ch27` |
| `ci.yml` / `book-integration-tests` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | subset (`1`) | subset (`1`) | `cargo test -p aprender-core --test book_contracts` |
| `ci.yml` / `book-contract-enforcement` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | no | no | Shell checks on `contracts/` and `book/` |
| `ci.yml` / `book-namespace-discipline` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | no | no | Shell checks on `ch*.rs` and `book/src/` |
| `ci.yml` / `book-summary-integrity` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | no | no | Shell checks on `book/src/SUMMARY.md` |
| `ci.yml` / `install-script-test` | `pull_request` (path), `push` (path), `schedule` | no | `PR: 1946; push: 553; sched: 11` (wf) | no | no | `bashrs lint`, `scripts/tests/install_test.sh` |
| `ops-maintenance.yml` / `andon` | `push` (`main`), `schedule` (`17 */2 * * *`) | no | `push: 367; sched: 27` (wf) | no | no | `cargo deny --locked --all-features check advisories` |
| `ops-maintenance.yml` / `unwedge` | `schedule` (`*/10 * * * *`) | no | `sched: 27` (wf) | no | no | `scripts/check_ci_unwedge.sh` |
| `nightly.yml` / `gate`, `build`, `build-darwin`, `publish`, `publish-darwin` | `schedule` (`0 20 * * *`) | no | `sched: 63` (wf) | no | no | `nightly_manifest.py`, `cargo build --release` (`[[bin]]`s) |
| `nightly.yml` / `mac-check` | `schedule` (`0 20 * * *`) | no | `sched: 63` (wf) | no | no | `cargo check --workspace --all-targets --locked` + `cargo nextest run -p apr-cli --lib` |
| `nightly.yml` / `deep-doctests`, `deep-nodefault`, `deep-bins-smoke` | `schedule` (`30 20 * * *`) | no | `sched: 63` (wf) | no | no | `cargo test --doc`, `cargo check --no-default-features`, `cargo build --release` |
| `nightly.yml` / `examples` | `schedule` (`30 22 * * *`) | no | `sched: 63` (wf) | no | no | `scripts/dogfood_examples.sh` |
| `nightly.yml` / `models-evidence`, `models`, `models-ladder`, `readiness-inputs`, `readiness` | `schedule` (`17 22 * * *`, `17 23 * * *`) | no | `sched: 63` (wf) | no | no | `models_nightly.sh`, `release_readiness.sh` |
| `nightly.yml` / `milestone`, `preflight`, `crate-contents`, `reconcile` | `schedule` (`15 22 * * *`) | no | `sched: 63` (wf) | no | no | Release gate checks (`check_milestone_cut.sh`, `check_reconcile.sh`, etc.) |
| `nightly.yml` / `pick`, `case-table`, `b2-gpu-at-c`, `measure-cleanroom-gpu`, `cleanroom-gpu`, `measure-cleanroom-cpu`, `cleanroom-cpu`, `measure-publish-dryrun`, `publish-dryrun` | `schedule` (`17 23 * * *`, `20 5 * * *`) | no | `sched: 63` (wf) | no | no | `release_lanes.sh`, `b2-gpu` (`aprender-gpu --lib --features cuda`) |
| `nightly.yml` / `rehearsal-pick`, `rehearsal-models`, `rehearse` | `schedule` (`20 5 * * *`) | no | `sched: 63` (wf) | no | no | `scripts/release/rehearse.sh` |
| `nightly.yml` / `assets-check`, `assets-build`, `assets-build-all-bins`, `assets-build-apr-cuda`, `assets-build-apr-cpu`, `assets-build-apr-darwin`, `assets-verify` | `schedule` (`37 0 * * *`) | no | `sched: 63` (wf) | no | no | `assets_rehearsal.sh`, `cargo build --release` (`pv`, `apr`, `[[bin]]`s) |
| `nightly.yml` / `preflight-scope`, `nightly-preflight`, `preflight-verdict` | `schedule` (`00 4 * * *`) | no | `sched: 63` (wf) | no | no | `nightly_preflight.sh` |
| `nightly.yml` / `train`, `andon` | `schedule` (`30 4 * * *`) | no | `sched: 63` (wf) | no | no | `nightly_train.sh` |
| `nightly-quality.yml` / `guards-nightly` | `schedule` (`47 21 * * *`) | no | `sched: 75` (wf) | subset (`3`) | subset (`3`) | `aprender-core --features model-tests --test falsification_{spec_v10,stress,gpu_state}_tests`, `--lib` |
| `nightly-quality.yml` / `wasm32-viz-lab` | `schedule` (`47 21 * * *`) | no | `sched: 75` (wf) | no | no | `check_wasm32_viz_builds.sh` |
| `nightly-quality.yml` / `coverage` | `schedule` (`0 22 * * *`) | no | `sched: 75` (wf) | no | no | `make coverage` (`cargo llvm-cov test --lib` only) |
| `nightly-quality.yml` / `mutants`, `stop` | `schedule` (`0 1 * * 0`) | no | `sched: 75` (wf) | no | no | `mutants_diff_gate.sh` (`--lib` only), `mutants_weekly_stop.sh` |
| `nightly-quality.yml` / `msrv-floor`, `clippy-current-stable`, `clippy-feature-matrix` | `schedule` (`0 0 * * *`) | no | `sched: 75` (wf) | no | no | `check_msrv.sh`, `check_clippy_current_stable.sh`, `check_clippy_feature_matrix.sh` |
| `nightly-quality.yml` / `measure` | `if: false` (disabled) | no | `0` | no | no | Disabled (`#7076`) |
| `nightly-quality.yml` / `beat-speed` | `schedule` (`45 0 * * *`) | no | `sched: 75` (wf) | subset (`10`) | subset (`10`) | `cargo test -p aprender-{core,train} --release --test beat_*_speed -- --ignored` (`10` targets) |
| `nightly-quality.yml` / `provable-ladder-nightly`, `conleche`, `probe`, `rollup`, `mg-reuse-self-test`, `plan-review-lanes`, `check`, `spec-status-headers`, `spec-sweep-rules`, `present` | `schedule` (various) | no | `sched: 75` (wf) | no | no | Lean/script/review/preflight lanes only |
| `nightly-gpu.yml` / `falsifiers` | `schedule` (`30 20 * * *`, `CUDA_RUNNER_READY`) | no | `sched: 19` (wf) | subset (`4`) | subset (`4`) | `falsify_stream_ordering_2767`, `falsify_cb008_no_frozen_slots_2753`, `beat_ollama_decode_throughput_speed`, `qwen3_moe_apr_run_live_falsifier` |
| `nightly-gpu.yml` / `ada-yoga`, `gx10`, `yoga`, `coverage`, `x86_64-cpu`, `aarch64-cuda-sm121`, `summary`, `edge` | `schedule` (`30 20`, `0 21`, `30 22`, `30 0`) | no | `sched: 19` (wf) | no | no | `--lib` CUDA/SIMD suites and `apr` binary probes |

## 3. Exact Measurement Commands & UTC Timestamps

- **Required checks** (`2026-12-14T07:06:26Z`): `gh api repos/paiml/aprender/rulesets`, `gh api repos/paiml/aprender/rulesets/13878864`, `gh api repos/paiml/aprender/rulesets/19814559`, `gh api repos/paiml/aprender/rulesets/17836320`, `gh api repos/paiml/aprender/branches/main/protection`.
- **Integration target & explicit-command counts** (`2026-12-14T07:06:43Z`):
  - `cargo metadata --no-deps --format-version 1 | jq '[.packages[].targets[] | select(.kind == ["test"])] | length'` -> `768` (`765` under `/crates/`, `3` in `aprender`).
  - `bash scripts/ci_run_explicit_test_commands.sh --list ci/explicit-test-commands.d | wc -l` -> `196` commands.
- **14-day commit & workflow-run counts** (`2026-12-14T07:10:54Z`..`2026-12-14T07:11:01Z`, cutoff `2026-11-30T07:12:00Z`):
  - GraphQL `main` commits (`551`): `gh api graphql -f query='query { repository(owner: "paiml", name: "aprender") { defaultBranchRef { target { ... on Commit { history(since: "2026-11-30T07:12:00Z") { totalCount } } } } } }'`.
  - GitHub GraphQL `Repository` exposes no `workflowRuns` connection (`__type(name: "Repository")`), so workflow-trigger counts were read from REST `gh api "repos/paiml/aprender/actions/workflows/<wf>/runs?event=<ev>&created=>=2026-11-30T07:12:00Z&per_page=1" | jq '.total_count'`:
    - `ci.yml`: `pull_request=1946`, `merge_group=0` (last run `42054779076` at `2026-11-05T15:25:11Z`), `push=553` (`branch=main` `551` + `2` tags), `schedule=11`.
    - `nightly.yml`: `schedule=63`; `nightly-gpu.yml`: `schedule=19`; `nightly-quality.yml` (`444893620`): `schedule=75`; `ops-maintenance.yml` (`444893623`): `push=367`, `schedule=27`; `fork-pr-closer.yml`: `pull_request_target=697`.
