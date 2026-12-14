# BP-16: `guard-tree` Cost, Self-Test Wiring, and Proposed Path Filter

## 1. Measured Cost Over 20 Newest Green `pr-light` Runs

Measured 2026-12-14 on `paiml/aprender` across the 20 newest green `pull_request` runs of `ci.yml` (`pr-light` job and step `PR-only sections (guard-tree, pr-review-sign)`, timestamps `01:43:14Z`–`04:04:20Z` UTC):

- **`PR-only sections (guard-tree, pr-review-sign)` step:** **median `630.0 s`**, **p90 `663 s`** (nearest-rank `ceil(0.9 * 20) = 18`th), min `592 s`, max `833 s`.
- **`pr-light` job overall:** **median `784.0 s`**, **p90 `821 s`**, min `719 s`, max `976 s`.
- **Inside run `49207686228` (`job 151379804827`, step `640 s`):** `pr-review-sign` took `5 s`; `guard-tree` took `639 s` (`pin_build_base.sh` `11.1 s`, `ci_guards.sh guard-tree` `619.9 s` across `m0..m45`, PR-body checks `2.3 s`; `m0` `guard_tree.sh --no-cargo` alone took `455.2 s` for 224 checks across 149 scripts).

```bash
rows=""; n=0
for id in $(gh run list --repo paiml/aprender --workflow ci.yml --event pull_request --status success --limit 40 --json databaseId | jq -r '.[].databaseId'); do
  row=$(gh run view "$id" --repo paiml/aprender --json jobs | jq -r --arg id "$id" '
    .jobs[] | select(.name == "pr-light" and .conclusion == "success")
    | (.steps[] | select(.name == "PR-only sections (guard-tree, pr-review-sign)")) as $s
    | [$id, (.databaseId|tostring), ((($s.completedAt|fromdateiso8601)-($s.startedAt|fromdateiso8601))|tostring), (((.completedAt|fromdateiso8601)-(.startedAt|fromdateiso8601))|tostring)] | @tsv')
  [ -n "$row" ] || continue; rows="${rows}${row}"$'\n'; n=$((n + 1)); [ "$n" -ge 20 ] && break
done
printf '%s' "$rows" | awk '{ s[NR]=$3; j[NR]=$4 } END { n=NR; asort(s); asort(j); p90=int((0.9*n==int(0.9*n))?0.9*n:int(0.9*n)+1); sm=(n%2==1)?s[(n+1)/2]:(s[n/2]+s[n/2+1])/2; jm=(n%2==1)?j[(n+1)/2]:(j[n/2]+j[n/2+1])/2; printf "n=%d step_med=%.1f step_p90=%d job_med=%.1f job_p90=%d\n", n, sm, s[p90], jm, j[p90] }'
```

**20 sampled `run_id (step_s/job_s)`:** `49207686228` (640/807), `49206028041` (669/821), `49205667388` (633/770), `49205636771` (613/759), `49205612266` (629/780), `49205579469` (663/834), `49205126975` (650/788), `49205078539` (618/814), `49204027159` (607/740), `49203616069` (594/722), `49202884126` (592/719), `49201569875` (639/766), `49199139032` (616/753), `49198199353` (607/789), `49197990185` (660/799), `49197202068` (653/818), `49195368546` (604/734), `49194860228` (600/742), `49193358272` (833/976), `49193247879` (631/801).

## 2. Self-Tests in `guard-tree` (111 Distinct) and Where Else They Run

Every `guard-tree` run (`m0` `scripts/guard_tree.sh --no-cargo` = 75 `[self-test]` + 74 `[run]`-only, plus 36 additional explicit self-tests in `guard-tree` wrapper and `guard-tree-steps` `m1..m45`; `check_receipt_gate_base_owned.sh` and `check_guard_steps_run_all.sh` run in both `m0` and `m41`/`m45`) also runs unconditionally in `ci.yml` `guards` (`merge_group`, gating main), in `ci.yml` `x86-main` (`push` when `needs.mg-reuse.outputs.x86 != '1'` — skipped if `merge_group` is reused — and `schedule`), and in `ops-maintenance.yml` `x86-main-shadow` (`workflow_dispatch`; `ops-maintenance.yml` `probe` searches `ci.yml` for `guard-tree:` while `guard-tree` lives in `ci/sections.yml`, so `probe` fails plan extraction and does not run it). Column 3 lists **other** jobs/triggers outside the `guard-tree` section (`wts` = `ci.yml` `workspace-test-shard` (`push`, `schedule`) + `ops-maintenance.yml` `x86-main-shadow` (`workflow_dispatch`); `x86m` = `ci.yml` `x86-main` (`push` unless `mg-reuse` skips, `schedule`); `prl` = `ci.yml` `pr-light` (`pull_request`) direct step; `gcs` = `ci.yml` `guards` (`merge_group`) + `x86m` + `ops-maintenance.yml` via `guard-cargo-steps`).

| Self-test (invoked in `guard-tree`) | Input paths (self-test & script scope) | Other places it runs (job & trigger, or `none`) |
|---|---|---|
| `scripts/bump-version.sh --self-test` (`m6`) | `Cargo.toml`, `crates/*/Cargo.toml`, `crates/facades/**`, `Cargo.lock`, `Makefile`, `docs/roadmaps/roadmap.yaml` | `ci.yml` `prl` (`pull_request`), `x86m`; `ops-maintenance.yml` `x86-main-shadow` (`workflow_dispatch`) |
| `scripts/check_append_only_ledgers.sh --self-test` (`m0`) | `docs/audits/*.jsonl`, `.gitattributes` | `none` |
| `scripts/check_arch_constraints_contract_covers_fallback.sh --self-test` (`m0`) | `contracts/arch-constraints-v1.yaml`, `crates/aprender-serve/src/gguf/arch_constraints_fallback.rs` | `none` |
| `scripts/check_assertions_exclude.sh --self-test` (`m0`) | `scripts/lib/assertions_exclude.awk`, `scripts/assertion_exclusion_baseline.txt`, `scripts/lib_baseline_ratchet.sh`, `crates/**/*.rs` | `none` |
| `scripts/check_batch_fold.sh --self-test` (`m0`) | `scripts/batch_fold.sh` (+ synthetic repo/pv fixture) | `none` |
| `scripts/check_batch_sweep.sh --self-test` (`m0`) | `contracts/batch-sweep-v1.yaml` (+ synthetic repo fixture) | `none` |
| `scripts/check_binary_debt.sh --self-test` (`m0`) | `Cargo.toml`, `crates/*/Cargo.toml`, `tools/*/Cargo.toml`, `fuzz/Cargo.toml`, `contracts/binary-debt-v1.yaml`, `scripts/lib/python_fleet_state.sh` | `none` |
| `scripts/check_bin_cli_tests_wired.sh --self-test` (`m0`) | `Cargo.toml`, `crates/*/Cargo.toml`, `crates/**/tests/**`, `tests/**`, `ci/explicit-test-commands.d/`, `.github/workflows/ci.yml`, `scripts/bin_cli_unwired_baseline.txt` | `none` |
| `scripts/check_bin_names_aprender.sh --self-test` (`m0`) | `Cargo.toml`, `crates/*/Cargo.toml`, `crates/facades/**`, `crates/**/src/bin/**`, `src/bin/**`, `scripts/bin_names_pending_fold.txt` | `none` |
| `scripts/check_bio_contracts.sh --self-test` (`m0`) | `contracts/bio/*.yaml`, `crates/` | `none` |
| `scripts/check_census_derived.sh --self-test` (`m0`) | `contracts/census.json`, `Makefile`, `scripts/lib_baseline_ratchet.sh` | `none` |
| `scripts/check_chown_loud.sh --self-test` (`m0`) | `ci/sections.yml` (+ synthetic fixture) | `wts` (`848-chown-loud.cmd`) |
| `scripts/check_ci_concurrency_cancel.sh --self-test` (`m0`) | `.github/workflows/ci.yml` (+ synthetic fixture) | `none` |
| `scripts/check_ci_no_pr_shadow.sh --self-test` (`m0`) | `.github/workflows/ci.yml`, `scripts/ci/fat_driver.py` (+ synthetic YAML) | `wts` (`893-ci-no-pr-shadow.cmd`) |
| `scripts/check_ci_push_reuse.sh --self-test` (`m0`) | `scripts/ci_mg_workspace_result.sh`, `scripts/ci_test_tier.sh`, `scripts/ci_mg_reuse.sh`, `.github/workflows/ci.yml`, `ci/sections.yml` | `none` |
| `scripts/check_ci_reusable_workflow_pinned.sh --self-test` (`m31`) | `ci/sections.yml`, `ci/vendor/sovereign-ci.yml`, `.github/workflows/sovereign-ci.yml` | `none` |
| `scripts/check_coverage_has_producers.sh --self-test` (`m0`) | `Makefile`, `scripts/dogfood.sh`, `.github/workflows/{ci,nightly-quality,coverage-nightly}.yml`, `ci/sections.yml` | `ci.yml` `prl` (`pull_request`), `x86m` |
| `scripts/check_coverage_log_complete.sh --self-test` (`m0`) | `scripts/check_coverage_log_complete.sh` (+ synthetic log fixtures) | `none` |
| `guard-tree-steps` `#m1` (coverage receipt guard, `#4672`) | `nightly-quality.yml`, `scripts/release/tag_coverage_gate.sh`, coverage receipt producer | `none` |
| `scripts/check_coverage_report_scoped.sh --self-test` (`m0`) | `Makefile`, `scripts/*.sh`, `.github/workflows/*.yml`, `scripts/coverage_report_scope.{py,sh}` | `none` |
| `scripts/check_dogfood_coverage.sh --self-test` (`m0`) | `docs/audits/{surface_audit.csv,dogfood-the-44.yaml,cluster_reassignments.yaml}`, `contracts/{apr-dogfood-coverage-v1,cluster-floor}.yaml`, `scripts/{lib/dogfood_*,bin_renames.txt,feature_renames.txt}`, `.claude/skills/apr-dogfood/SKILL.md` | `none` |
| `scripts/check_dogfood_reads_ci.sh --self-test` (`m0`) | `scripts/dogfood.sh`, `scripts/release/{sha_checks,tag_coverage_gate}.sh` | `none` |
| `scripts/check_dogfood_row_order.sh --self-test` (`m0`) | `scripts/dogfood.sh` (+ synthetic runner fixture) | `none` |
| `scripts/check_fat_secrets_passed.sh --self-test` (`m39`) | `ci/sections.yml`, `.github/workflows/ci.yml`, `scripts/ci/fat_driver.py` | `none` |
| `scripts/check_fleet_pv_shapes_advisory.sh --self-test` (`m0`) | `contracts/**`, `crates/aprender-contracts/src/ontology/shapes.rs`, `scripts/contracts_gate.sh` | `none` |
| `scripts/check_format_command_matrix.sh --self-test` (`m26`) | `scripts/qwen-story.sh`, `scripts/make_sharded_safetensors.py` (+ stub apr/fixture) | `none` |
| `scripts/check_guard_shard_target_dirs.sh --self-test` (`m0`) | `ci/sections.yml`, `scripts/ci/guard_shard_target_dir.sh` | `none` |
| `scripts/check_guard_steps_isolated.sh --self-test` (`m0`) | `ci/sections.yml`, `ci/*.yml`, `ci/vendor/*.yml`, `.github/workflows/*.{yml,yaml}`, `.github/actions/*/action.{yml,yaml}` | `none` |
| `scripts/check_guard_steps_run_all.sh --self-test` (`m0`,`m45`) | `scripts/ci_guards.sh`, `scripts/lib/ci_guard_steps.{sh,jq,awk}`, `ci/sections.yml` | `none` |
| `scripts/check_hardcoded_paths.sh --self-test` (`m34`) | `scripts/lib/hardcoded_path_selftest_{bad,good}.yaml.txt`, `scripts/{hardcoded_path_shipped_baseline.txt,pmat_pin.sh,pmat_bin.sh,lib_baseline_ratchet.sh,lib/resolve_base.sh}`, `contracts/**`, `tools.toml` | `ci.yml` `prl` (`pull_request`), `x86m`; `ops-maintenance.yml` `x86-main-shadow` (`workflow_dispatch`) |
| `scripts/check_kind_labels_derived.sh --self-test` (`m0`) | `docs/specifications/pp-066-dag.yaml`, `docs/roadmaps/roadmap.yaml` (+ synthetic YAML) | `none` |
| `scripts/check_ladder_only_selection.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_ladder_output_judged.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_ladder_provenance.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_ladder_serve_teardown.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_ladder_serve_verdict.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_ladder_write_errors.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_laya_train_rules.sh --self-test` (`m0`) | `evidence/laya-train/**`, `crates/aprender-{decide,decide-train,train}/**`, `contracts/apr-cli-commands-v1.yaml` (+ synthetic git repo) | `wts` (`795-laya-train-rules-self-test.cmd`) |
| `scripts/check_leanchecker_scoped.sh --self-test` (`m0`) | `.github/workflows/*.{yml,yaml}`, `Makefile`, `**/*.mk`, `**/*.sh`, `crates/aprender-contracts-staging/lean/**` | `gcs` (`ci/sections.yml` `guard-cargo-steps`) |
| `scripts/check_lean_modules_reachable.sh --self-test` (`m0`) | `crates/aprender-contracts-staging/lean/**` | `gcs` (`ci/sections.yml` `guard-cargo-steps`) |
| `scripts/check_mktemp_exit_trap.sh --self-test` (`m0`) | `scripts/*.sh`, `scripts/ci/*.sh` | `none` |
| `scripts/check_model_parity.sh --self-test` (`m23`) | `evidence/models/supported.yaml`, `evidence/parity/thresholds.yaml`, `evidence/parity/l0-1/{lambda,gx10}`, `tests/fixtures/parity/**` | `none` |
| `scripts/check_models_t1_hosts_config.sh --self-test` (`m0`) | `scripts/release/{models_t1.sh,models_t1_hosts.conf}` (+ synthetic conf) | `none` |
| `scripts/check_moe_routes_through_one_dispatch.sh --self-test` (`m0`) | `crates/apr-cli/src/commands/**/*.rs`, `crates/aprender-serve/src/{infer,api,gguf}/**/*.rs` | `none` |
| `scripts/check_mutants_apply.sh --self-test` (`m0`) | `scripts/release/*.sh` (+ synthetic mutant script) | `none` |
| `scripts/check_mutants_debt_ratchet.sh --self-test` (`m0`) | `ci/mutants-debt.tsv` (+ synthetic git repo) | `none` |
| `scripts/check_mutants_memory_cap.sh --self-test` (`m9`) | `.github/workflows/*.yml`, `ci/sections.yml`, `scripts/mutants_{diff_gate,table_shard}.sh` | `none` |
| `scripts/check_mutants_pool.sh --self-test` (`m11`) | `.github/workflows/nightly-quality.yml`, `scripts/mutants_weekly_stop.sh` | `ci.yml` `prl` (`pull_request`), `x86m` |
| `scripts/check_nextest_ci_profile_no_fail_fast.sh --self-test` (`m0`) | `.config/nextest.toml`, `scripts/lib/python_fleet_state.sh` | `none` |
| `scripts/check_nightly_retired.sh --self-test` (`m0`) | `.github/workflows/**`, `scripts/release/**`, `ci/explicit-test-commands.d/**` | `none` |
| `scripts/check_no_hosted_runners.sh --self-test` (`m0`) | `.github/workflows/*.{yml,yaml}`, `scripts/hosted_runner_baseline.txt` | `ci.yml` `prl` (`pull_request`), `x86m` |
| `scripts/check_no_literal_thread_count.sh --self-test` (`m0`) | `ci/sections.yml`, `.github/workflows/*.yml` | `none` |
| `scripts/check_no_pipe_into_grep_q.sh --self-test` (`m0`) | `**/*.sh`, `scripts/pipe_grep_q_baseline.txt` | `none` |
| `scripts/check_one_gate_parity.sh --self-test` (`m0`) | `.github/workflows/*.{yml,yaml}`, `.github/one-gate-allow.txt` | `ci.yml` `prl` (`pull_request`); `wts` (`891-one-gate-parity.cmd`) |
| `scripts/check_one_pr_per_ticket.sh --self-test` (`m0`) | `scripts/check_one_pr_per_ticket.sh` (+ synthetic PR JSON fixtures) | `none` |
| `scripts/check_ont_complete_gate_selftest.sh --self-test` (`m0`) | `scripts/release/ont_complete_gate.sh`, `scripts/check_*.sh` | `none` |
| `scripts/check_ont_ratchet.sh --self-test` (`m0`) | `contracts/lint-baseline.json`, `contracts/*.yaml`, `contracts/ontology.yaml`, `scripts/{lib/resolve_base.sh,pv_bin.sh}` | `none` |
| `scripts/check_parity_block_refusals.sh --self-test` (`m0`) | `scripts/lib/{parity_block.py,parity_block_selftest.sh,bench_receipt.py}` | `none` |
| `scripts/check_perf_gate_selftest_scoped.sh --self-test` (`m0`) | `scripts/perf_gate.sh` (+ synthetic git repo) | `none` |
| `scripts/check_perf_receipt_fields_have_producers.sh --self-test` (`m0`) | `scripts/{perf-receipt-fields.yaml,perf-matrix.yaml,perf_gate.sh}`, `scripts/lib/*.py`, `crates/aprender-test-lib/src/{llm,perf_gate}/**`, `crates/apr-cli/src/commands/**` | `none` |
| `scripts/check_pr_closes_issue.sh --self-test` (`wrap`) | `scripts/check_pr_closes_issue.sh` (+ synthetic body cases) | `none` |
| `scripts/check_pr_main_job_parity.sh --self-test` (`m0`) | `.github/workflows/*.{yml,yaml}`, `ci/push-only-jobs.txt` | `none` |
| `scripts/check_pr_review_counts.sh --self-test` (`m0`) | `tests/fixtures/pr-review/**`, `tests/pr-review*.bats`, `contracts/{pr-review-skill-v2,binding}.yaml`, `docs/specifications/PR-REVIEW-SKILL-002-v2.md`, `.claude/skills/pr-review/SKILL.md`, `ci/sections.yml`, `.github/workflows/nightly-quality.yml`, `scripts/check_pr_review_wiring.sh` | `none` |
| `scripts/check_pr_review_wiring.sh --self-test` (`m36`) | `.github/workflows/ci.yml`, `ci/sections.yml`, `scripts/check_*.sh` | `ci.yml` `prl` (`pull_request`), `x86m`; `ops-maintenance.yml` `x86-main-shadow` (`workflow_dispatch`) |
| `scripts/check_pre_push_tags.sh --self-test` (`m0`) | `scripts/hooks/{pre-push-tags,pre-push-dispatch}.sh` | `none` |
| `scripts/check_queue_merge_plain.sh --self-test` (`m0`) | `scripts/**/*.sh`, `.claude/skills/**/*.md`, `docs/specifications/*.md`, `scripts/release/rehearse.sh` | `wts` (`814-queue-merge-plain-5794.cmd`) |
| `scripts/check_receipt_gate_base_owned.sh --self-test` (`m0`,`m41`) | `.github/workflows/*.{yml,yaml}`, `scripts/{check_pr_review_arm4,review_receipts_nightly}.sh` | `none` |
| `scripts/check_reconcile.sh --self-test` (`m37`) | `scripts/check_reconcile.sh`, `scripts/check_pr_closes_issue.sh` (+ synthetic git repo/gh shim) | `nightly.yml` `reconcile` (`schedule`, `workflow_dispatch`) |
| `scripts/check_release_policy_selftest.sh --self-test` (`m0`) | `scripts/lib/release_policy.sh`, `scripts/lib/release_policy_*.awk`, `contracts/model-capability-ladder-v1.yaml` | `none` |
| `scripts/check_release_scripts_derive_identity.sh --self-test` (`m0`) | `scripts/release/*` (+ synthetic release scripts) | `none` |
| `scripts/check_review_tier.sh --self-test` (`m0`) | `scripts/review_tier.sh`, `tools/review-tiers.yaml`, `.github/workflows/*.yml`, `ci/sections.yml`, `ci/explicit-test-commands.d/*.cmd`, `Makefile` | `wts` (`846-review-tier.cmd`) |
| `scripts/check_roadmap_completion_is_cited.sh --self-test` (`m0`) | `docs/roadmaps/{roadmap,roadmap-base}.yaml`, `scripts/{roadmap_uncited_completion_baseline.txt,lib_baseline_ratchet.sh}` | `none` |
| `scripts/check_roadmap_fragment_required.sh --self-test` (`m0`) | `docs/roadmaps/{roadmap,roadmap-base}.yaml`, `docs/roadmaps/entries/**`, `scripts/lib/{roadmap_fragments.py,resolve_base.sh}` | `none` |
| `scripts/check_roadmap_ids_unique.sh --self-test` (`m0`) | `docs/roadmaps/roadmap.yaml`, `scripts/lib/python_fleet_state.sh` | `none` |
| `scripts/check_roadmap_sorted.sh --self-test` (`m0`) | `docs/roadmaps/roadmap.yaml` (+ synthetic roadmaps) | `none` |
| `scripts/check_selftest_fetch_confined.sh --self-test` (`m0`) | `scripts/**/*.sh` | `none` |
| `scripts/check_serve_backend_record.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_serve_probe_evidence.sh --self-test` (`m0`) | `scripts/model_ladder.sh` | `none` |
| `scripts/check_shard_union.sh --self-test` (`m0`) | `ci/sections.yml`, `ci/explicit-test-commands.d/*.cmd`, `scripts/ci_run_explicit_test_commands.sh` | `wts` (`838-shard-union-selftest.cmd`) |
| `scripts/check_ship006_gate_registry.sh --self-test` (`m0`) | `scripts/ship-discharges/ship-006-discharge.sh` | `none` |
| `scripts/check_silicon_coverage.sh --self-test` (`m0`) | `.github/silicon-coverage.txt`, `.github/workflows/*.{yml,yaml}` | `gcs` (`ci/sections.yml` `guard-cargo-steps`); `nightly-gpu.yml` `coverage` (`schedule`, `workflow_dispatch`) |
| `scripts/check_sovereign_release_assets.sh --self-test` (`m0`) | `scripts/check_sovereign_release_assets.sh` (+ inline asset-name fixtures) | `none` |
| `scripts/check_src_test_files_wired.sh --self-test` (`m0`) | `crates/*/src/**/*.rs`, `scripts/{src_test_files_unwired_baseline.txt,lib_baseline_ratchet.sh}` | `none` |
| `scripts/check_t2_preflight_verdict.sh --self-test` (`m0`) | `scripts/release/t2_preflight.sh` | `none` |
| `scripts/check_tag_coverage_gated.sh --self-test` (`m0`) | `scripts/release/tag_coverage_gate.sh` | `none` |
| `scripts/check_tag_step_gated.sh --self-test` (`m0`) | `scripts/release/autopilot.sh`, `scripts/lib/release_policy*`, `contracts/{model-capability-ladder,release-ready}-v1.yaml` | `none` |
| `scripts/check_test_fixture_paths.sh --self-test` (`m30`) | `scripts/lib/fixture_path_selftest_{bad,good}.rs.txt`, `scripts/{test_fixture_path_baseline.txt,lib_baseline_ratchet.sh}`, `crates/**/tests/**` | `none` |
| `scripts/check_vendored_schemas.sh --self-test` (`m0`) | `schemas/{MANIFEST.sha256,sources.json,*.json}`, `tests/fixtures/schemas/**` | `ci.yml` `guards`/`x86m` run `vendored-schemas` (live + mutant, no `--self-test`) |
| `scripts/ci/pin_build_base.sh --self-test` (`wrap`) | `scripts/lib/{resolve_base.sh,../lib_baseline_ratchet.sh}` (+ synthetic git repos) | `none` |
| `scripts/ci_queue_steward.sh --selftest` (`m5`) | `tests/fixtures/ci_queue_steward/**` | `none` |
| `scripts/ci_resolve_dirty.sh --selftest` (`m5`) | `scripts/lib/roadmap_merge.py` (+ synthetic git repo & PR JSON) | `none` |
| `scripts/derive_model_manifest.sh --self-test` (`m21`) | `evidence/models/supported.yaml`, `README.md`, `docs/BEATS.md`, `book/src/**/*.md`, `evidence/dogfood/*/*.json`, `scripts/perf-matrix.yaml` | `none` |
| `scripts/fleet_history.sh --selftest` (`m5`) | `scripts/fleet_history.sh` (+ inline JSON fixture) | `none` |
| `scripts/fleet_utilization.sh --selftest` (`m5`) | `scripts/fleet_utilization.sh` (+ inline JSON fixture) | `none` |
| `scripts/lib/perf_receipt.py --selftest` (`m28`) | `scripts/{perf_gate.sh,perf-receipt-fields.yaml}`, `scripts/lib/{bench_receipt,parity_block,receipt_sig}.py`, `evidence/parity-http/bands/**` | `none` |
| `scripts/lib/roadmap_merge.py --selftest` (`m5`) | `scripts/lib/roadmap_diff.py`, `scripts/check_roadmap_sorted.sh` | `none` |
| `scripts/make_sharded_safetensors.py --self-test` (`m25`) | `scripts/make_sharded_safetensors.py` (+ temp toy safetensors) | `none` |
| `scripts/measure_bandwidth.sh --selftest` (`m27`) | `scripts/lib/bandwidth_d2d.cu` (+ synthetic producer) | `none` |
| `scripts/mutate_pr_review_wiring_guard.sh` (`m43`) | `scripts/check_pr_review_wiring.sh`, `.github/workflows/ci.yml`, `ci/sections.yml` | `none` |
| `scripts/nightly_gate_retry.sh --self-test` (`m5`) | `scripts/nightly_gate_retry.sh` (+ inline stub sequence) | `nightly.yml` `gate` (`schedule`, `workflow_dispatch`) |
| `scripts/nightly_manifest.py --self-test` (`m5`) | `scripts/nightly_manifest.py` (+ synthetic cargo metadata/manifest fixtures) | `nightly.yml` `gate` (`schedule`, `workflow_dispatch`) |
| `scripts/nightly_prune_release.sh --self-test` (`m5`) | `scripts/nightly_manifest.py` (+ synthetic release asset JSON) | `nightly.yml` `gate` (`schedule`, `workflow_dispatch`) |
| `scripts/parity_receipt_denominator.sh --self-test` (`m24`) | `evidence/parity/EXPECTED_RECEIPTS`, `evidence/parity/**/*.json` | `none` |
| `scripts/perf_receipt_sign.sh --selftest` (`m13`) | `scripts/lib/receipt_sig.py` (+ throwaway keyring/JSON) | `none` |
| `scripts/release_criteria.sh --self-test` (`m20`) | `scripts/release_criteria.sh`, `docs/specifications/{PP-066-release-spec.md,pp-066-dag.yaml}`, `Cargo.toml` | `none` |
| `scripts/spec_conformance.sh --selftest` (`m15`) | `docs/specifications/PP-LLAMA-001-MASTER.md`, `scripts/perf_gate.sh`, `evidence/parity/{LEDGER.md,*.json}` | `none` |
| `scripts/test_tier_ledger.sh --selftest` (`m5`) | `scripts/lib/test_tier.py` (+ synthetic git crate fixture) | `none` |
| `scripts/tests/guard_tree_parallel_test.sh` (`m3`) | `scripts/guard_tree.sh` (+ synthetic parallel check dir) | `none` |
| `scripts/tests/guard_tree_test.sh` (`m2`) | `scripts/{guard_tree.sh,ci_guards.sh,lib/ci_guard_steps.sh,unwired_guards_baseline.txt}`, `ci/sections.yml`, `.github/workflows/**` | `ci.yml` `prl` (`pull_request`), `x86m`; `ops-maintenance.yml` `x86-main-shadow` (`workflow_dispatch`); `scripts/pr_light.sh` |
| `scripts/tests/make_contracts_propagates.sh` (`m4`) | `Makefile`, `scripts/{pv_bin.sh,contracts_gate.sh}`, `crates/aprender-contracts-cli/Cargo.toml` | `none` |
| `tests/spec/pp066_v16_defects.sh` + `--v15-red` (`m16`) | `docs/specifications/{PP-066-release-spec.md,PP-LLAMA-001-MASTER.md}`, `docs/audits/pp-066-{s0-ledger,plan-quorum}.md`, `evidence/parity/LEDGER.md`, `crates/apr-cli/src/error.rs`, `crates/aprender-serve/src/api/handlers.rs` | `none` |

*Note on the remaining 74 `m0` `[run]`-only guards & explicit live checks (`m7,m8,m10,m12,m14,m17..m19,m22,m29,m32,m33,m35,m38,m40,m42,m44`, `check_pr_ont_delta.sh`):* these run live checks without `--self-test` in `guard-tree` (only 3 guards with explicit `.cmd` self-tests under `workspace-test-shard` lack `--self-test` in `guard-tree` because their `--help` probe does not print `self-test`: `check_{ci_draft_skip,ci_required_x64,shard_count_single_source}.sh`; the other 7 — `check_{chown_loud,ci_no_pr_shadow,laya_train_rules,one_gate_parity,queue_merge_plain,review_tier,shard_union}.sh` — run `--self-test` in `m0` and appear in the table above). Their inputs add `Cargo.lock`, `crates/facades/Cargo.lock`, `fuzz/Cargo.toml`, `tools.toml`, `tools/**/Cargo.toml`, `tools/review-tiers.yaml`, `CHANGELOG.md`, `crates/*/docs/**`, `crates/*/docs/roadmaps/*.yaml`, `**/roadmap*.yaml`, `crates/**/.githooks/**`, `.cargo/**`, `.config/nextest.toml`, `.pmat*`, `deny.toml`, `rust-toolchain.toml`, `.gitignore`, `**/.gitignore` (incl. `crates/**/.gitignore`), `.github/silicon-coverage.txt`, `scripts/release/**`, `crates/**/*.py`, non-`scripts/` shell/make files (`**/*.sh`, `**/*.mk`, `crates/*/Makefile`), plus source scans of `crates/**/*.rs` / `src/**/*.rs`.

## 3. Proposed Path Filter for `BP-37` (`#8497`: Guard or Its Inputs)

```yaml
guard_tree:
  - 'scripts/**'
  - 'tests/**'
  - '**/*.sh'
  - '**/*.mk'
  - '.github/**'
  - 'ci/**'
  - 'Makefile'
  - 'crates/*/Makefile'
  - 'contracts/**'
  - 'schemas/**'
  - 'evidence/**'
  - 'docs/**'
  - 'book/**'
  - 'crates/*/docs/**'
  - 'crates/*/docs/roadmaps/*.yaml'
  - '**/roadmap*.yaml'
  - '**/ROADMAP*.yaml'
  - 'README.md'
  - 'CLAUDE.md'
  - 'CHANGELOG.md'
  - 'Cargo.toml'
  - 'Cargo.lock'
  - 'crates/facades/Cargo.lock'
  - 'crates/**/Cargo.toml'
  - 'tools/**/Cargo.toml'
  - 'fuzz/Cargo.toml'
  - 'tools/review-tiers.yaml'
  - 'tools.toml'
  - 'crates/aprender-contracts-staging/lean/**'
  - 'crates/**/.githooks/**'
  - 'crates/**/*.py'
  - 'deny.toml'
  - 'rust-toolchain.toml'
  - '.gitattributes'
  - '.gitignore'
  - 'crates/**/.gitignore'
  - '**/.gitignore'
  - '.cargo/**'
  - '.config/**'
  - '.claude/**'
  - '.pmat*'
  - 'pmat.toml'
```

1. **Why self-tests remain gated before `main`:** `ci.yml` `guards` (`merge_group`, required by `gate` before merge) runs the full `guard-tree` section unconditionally. Outside `guard-tree`, `ci.yml` `pr-light` (`pull_request`) + `x86-main` (`push` unless `mg-reuse` skips, `schedule`) directly run 7 of `guard-tree`'s self-tests (`check_{no_hosted_runners,mutants_pool,coverage_has_producers,hardcoded_paths,pr_review_wiring}.sh`, `bump-version.sh`, `guard_tree_test.sh`) alongside other wired guard self-tests (`check_{guards_are_wired,workflow_path_filters,ci_fat_secrets_plumbed}.sh`, `check_no_claim_literals.sh`, `workflow-budget-guard.sh`, etc.), while `check_one_gate_parity.sh --self-test` runs directly in `pr-light` only.
2. **Must split `pr-review-sign` first:** `ci.yml` currently pairs `guard-tree` and `pr-review-sign` in one step (`PR-only sections (guard-tree, pr-review-sign)`). `check_pr_review_wiring.sh` refuses path-filtering PR review receipt signing, and `check_pr_closes_issue.sh` / `check_pr_ont_delta.sh` judge every PR body, so `BP-37` must run `pr-review-sign` + PR-body checks unconditionally while path-filtering only `guard-tree`.
3. **Why only `crates/**/*.rs` / `src/**/*.rs` (plus `tools/**/*.rs` / `fuzz/**/*.rs`) are omitted (product PR savings trade-off):** All explicitly targeted active non-`.rs` inputs (`tools.toml`, `fuzz/Cargo.toml`, `tools/**/Cargo.toml`, `tools/review-tiers.yaml`, `CHANGELOG.md`, `crates/*/docs/**`, `crates/*/docs/roadmaps/*.yaml`, `**/roadmap*.yaml`, `**/ROADMAP*.yaml`, `crates/**/.githooks/**`, `crates/aprender-contracts-staging/lean/**`, `crates/facades/Cargo.lock`, `crates/**/*.py`, `crates/**/.gitignore` / `**/.gitignore`, `**/*.sh`, `**/*.mk`, `crates/*/Makefile`) are kept in `guard_tree` above. General Rust sources (`crates/**/*.rs`, `src/**/*.rs`, `tools/**/*.rs`, `fuzz/**/*.rs`) are omitted so product PRs skip `guard-tree`; that defers `.rs`-scanning `[run]` guards (`check_assertions_exclude.sh`, `check_src_test_files_wired.sh`, `check_test_fixture_paths.sh`, `check_unwired_capabilities.sh`, `check_moe_routes_through_one_dispatch.sh`, `check_include_files.sh`, `check_pathonly_devdeps_unused_in_src.sh`, `check_hardcoded_paths.sh --full-if-capable`, `check_mcp_no_bare_apr_literal.sh`, `check_arch_constraints_contract_covers_fallback.sh`, `check_one_ggml_type_enum.sh`, `check_perf_receipt_fields_have_producers.sh`, `check_crux_*`) from `pr-light` to `guards` (`merge_group`), unless `BP-37` splits those `.rs`-scanning `[run]` checks into their own lightweight step. Note also that several `m0` `[run]` guards perform repo-wide catch-all scans over non-`.rs` files (`check_comparator_pin_citations.sh` scans every file in `git ls-files -z --cached --others --exclude-standard`; `check_pass_grep_anchored.sh` greps all non-pruned files under `crates/`; `check_exclude_anchored.sh` scans `git ls-files '*Cargo.toml'`; `check_no_tracked_ignored_files.sh` checks all tracked files against `**/.gitignore`): any non-`.rs` file at an unlisted path (e.g., a new data/config file outside the globs above) is likewise deferred from `pr-light` to `guards` (`merge_group`). Finally, `check_row_pr_write_set.sh` (`m19`) only renders a verdict on `pull_request` (its targets `docs/specifications/pp-066-dag.yaml`, `PP-066-release-spec.md`, `docs/roadmaps/roadmap.yaml`, `README.md` are all covered above).
