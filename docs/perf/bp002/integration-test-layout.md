# BP-05: Integration Test Layout & Explicit `--test` Audit

- **Ticket**: `paiml/aprender#8482` (`BUILD-PERF-002` / `BP-05`)
- **Measured on `origin/main`**: `ede5bad99c6b5730bb327192dfbf4df0c7fd4959` (`2026-12-14`)
- **Scope**: Read-only measurement across all workspace crates (no Rust, manifest, script, or workflow edits).

## 1. Workspace Totals & Reconciliation

| Metric | Count | Reproducible command |
| --- | --- | --- |
| Top-level `crates/*/tests/*.rs` files | `737` | `git ls-files ':(glob)crates/*/tests/*.rs' \| wc -l` |
| Crates with top-level `crates/*/tests/*.rs` | `65` | `git ls-files ':(glob)crates/*/tests/*.rs' \| cut -d/ -f2 \| sort -u \| wc -l` |
| Nested `crates/*/tests/*/main.rs` harnesses | `32` | `git ls-files ':(glob)crates/*/tests/*/main.rs' \| wc -l` |
| Root facade `tests/*.rs` files | `3` | `git ls-files ':(glob)tests/*.rs' \| wc -l` |
| `cargo metadata` `kind == "test"` targets | `768` | `cargo metadata --offline --no-deps --format-version 1 \| jq '[.packages[].targets[] \| select(.kind \| index("test"))] \| length'` |
| Workspace packages with `kind == "test"` | `64` | `cargo metadata --offline --no-deps --format-version 1 \| jq '[.packages[] \| select(.targets \| any(.kind \| index("test")))] \| length'` |
| Required-check `--test` wired vs zero-wired crates | `39` / `25` | `comm -23` of `64` test packages vs `ci/explicit-test-commands.d/*.cmd` + workflows + `ci/sections.yml` |

- **Target reconciliation (`737 -> 768`)**: `737` top-level `crates/*/tests/*.rs` + `32` `tests/*/main.rs` (`aprender-cbtop` 12, `aprender-gpu` 9, `aprender-compute` 8, `aprender-explain` 1, `aprender-profile` `tests/it/main.rs` 1, `aprender-ptx-debug` 1) + `3` root `tests/*.rs` (`aprender`) `- 6` non-workspace files (`crates/aprender-present/tests/*.rs` [3] and `crates/aprender-viz-ttop/tests/*.rs` [3], excluded in root `Cargo.toml`) `+ 2` `[[test]]` `tests/book/mod.rs` targets (`aprender-core`, `aprender-verify-ml`) `= 768` integration-test binaries across `64` packages.
- **Why `#8482` showed `1,611` / `674`**: unquoted `git ls-files 'crates/*/tests/*.rs'` (without `:(glob)`) allows `*` to cross `/`, matching `src/**/tests/*.rs` unit-test modules and `tests/*/*.rs` submodules (`2,173` files at pinned SHA: `aprender-serve` 686, `aprender-core` 331, `aprender-compute` 251, `aprender-train` 145, `aprender-gpu` 123).
- **`BP-31` (`#8759`, merged `2026-12-14`)**: `aprender-profile` consolidated `59` of `60` integration test files into `crates/aprender-profile/tests/it/` (`1` `tests/it/main.rs` + `59` submodules), leaving only `sprint40_lamport_clock_tests.rs` top-level (`2` metadata targets total; fragments `490-*`, `740-*`, `827-*` updated to `--test it`).

## 2. Reproducible Commands per Table Column

1. **Col 1 (Top-level count & targets)**:
   `git ls-files ':(glob)crates/*/tests/*.rs' | cut -d/ -f2 | sort | uniq -c | sort -rn` and `cargo metadata --offline --no-deps --format-version 1 | jq -r '.packages[] | select(.targets | any(.kind | index("test"))) | [.name, ([.targets[] | select(.kind | index("test"))] | length)] | @tsv' | sort -k2,2nr`
2. **Col 2 (Named `--test <name>` references)**:
   Inspect `.github/workflows/*.yml`, `ci/sections.yml`, `ci/explicit-test-commands.d/*.cmd`, `scripts/*.sh`, `scripts/ci/*.sh`, and `bash scripts/check_tree_reader_tests.sh --print` via `jq -Rr 'select(contains("--test"))'`. Note: `pr-fast` (`scripts/ci/pr_fast_plan.sh` + `pr_fast_cargo.sh`) in `SOME` mode dynamically selects every non-feature-gated `--test <name>` of changed direct crates from `cargo metadata` (not statically named).
3. **Col 3 (`#[path]`, `harness = false`, `[[test]]`)**:
   - `#[path]`: `jq -Rr 'if test("#\\s*\\[\\s*path\\s*=") then "\(input_filename): \(.)" else empty end' crates/*/tests/*.rs crates/*/tests/*/*.rs crates/*/tests/*/*/*.rs crates/*/tests/*/*/*/*.rs`
   - `harness = false` on `[[test]]`: `cargo metadata --offline --no-deps --format-version 1 | jq -r '.packages[].targets[] | select((.kind | index("test")) and (.test == false)) | .name'` (workspace-wide result: **0**; all `harness = false` in `Cargo.toml` are `[[bench]]`).
   - `[[test]]` & `required-features`: `jq -Rr 'if contains("[[test]]") then "\(input_filename): \(.)" else empty end' Cargo.toml crates/*/Cargo.toml` and `cargo metadata` `.["required-features"]`.

## 3. Twelve Largest Crates (plus Tie & `BP-31`/`aprender-compute` Context)

Ranked by strict top-level `crates/*/tests/*.rs` count at `ede5bad99c6b5730bb327192dfbf4df0c7fd4959`:

| # | Crate | Top-level (`cargo` targets / subdirs) | Named `--test <name>` in workflows, `scripts/ci`, `ci/explicit-test-commands.d/` | `#[path]` / `harness=false` / `[[test]]` |
| --- | --- | --- | --- | --- |
| 1 | `aprender-serve` | `196` (`196`; `+7` `tests/modality_matrix/*`) | **Required `.cmd` (9)**: `beat_fail_closed_garbage`, `beat_fail_closed_structural`, `beat_ollama_decode_throughput_speed`, `cli_entrypoint_dispatch`, `ollama_http_compat`, `qwen35_load_failclosed_5678`, `qwen4_exp_attn_parity`, `qwen4_exp_embed_parity`, `qwen4_exp_refusal`. **Non-req**: `nightly-gpu.yml` (`falsify_stream_ordering_2767`, `falsify_cb008_no_frozen_slots_2753`, `beat_ollama_decode_throughput_speed`), `scripts/check_tokenizer_nonascii_parity.sh` (`tokenizer_nonascii_4005`). | `0` `#[path]`; `0` `harness=false`; `1` `[[test]]` (`benchmark_parity_safetensors`, `required-features = ["bench-gates"]`). |
| 2 | `aprender-core` | `92` (`93`; `+tests/{book,contracts,includes,readme_snippets,setfit_conformance}`) | **Required (13 + 1 path-gated)**: `guard-cargo` (`falsification_spec_v10_tests --features model-tests`); `ci.yml` `book-contracts` (`book_contracts`); `.cmd` (`12`: `beat_pytorch_autograd_grad`, 6 `beat_sklearn_*`, `contract_tests`, `legacy_codec_model_files`, `monorepo_invariants`, `readme_contract`, `setfit_conformance --features setfit,conformance-fixtures`). **Non-req**: `nightly-quality.yml` (`12`), `scripts/check_book_examples_compile.sh` (`book_examples_compile`). | `6` `#[path]` in `tests/setfit_conformance.rs`; `0` `harness=false`; `1` `[[test]]` (`book` -> `tests/book/mod.rs`). |
| 3 | `apr-cli` | `76` (`76`; `+4` `tests/includes/*`) | **Required `.cmd` (67)**: `43` in `475-apr-cli-kept-cli-tests.cmd` + `24` individual `.cmd` fragments (incl. `476` `--no-default-features --test rerank_refuses_gguf_without_inference`, `440` `--features cuda --test devices_reports_its_own_build`). **Non-req**: `nightly-gpu.yml` (`qwen3_moe_apr_run_live_falsifier`). | `0` / `0` / `0`. |
| 4 | `aprender-contracts-cli` | `47` (`47`; `+7` `tests/includes/*`) | **Required `.cmd` (46)**: all except `book_coverage` (`tree_reader_unwired_baseline.txt`). `check_tree_reader_tests.sh --print` names `42`. | `0` / `0` / `0`. |
| 5 | `aprender-train` | `33` (`33`) | **Required `.cmd` (3)**: `execute_plan_guards_5674` (`816`), `b2_response_only_loss` (`902`), `qwen4_hybrid_fd_grad` (`903`). **Non-req**: `nightly-quality.yml` (`beat_unsloth_coldstart_speed`). | `0` / `0` / `0`. |
| 6 | `aprender-present-terminal` | `22` (`22`; `+10` `tests/widgets/*`) | **Required `.cmd` (1)**: `cli_surface_gate` (`730`, `--features ptop`). | `0` `#[path]`; `0` `harness=false`; `1` `[[test]]` (`cli_surface_gate`, `required-features = ["ptop"]`). |
| 7 | `aprender-cbtop` | `20` (`32`; `+12` `tests/*/main.rs`) | **0** in workflows / `scripts/ci` / `.cmd` (`Makefile` local recipes only). | `0` / `0` / `0`. |
| 8 | `aprender-contracts` | `19` (`19`; `+tests/{common,includes}`) | **Required (8)**: `mg-reuse-self-test` (`falsification_pr_spot_labels`), `guard-cargo` (`validate_contracts`, `kani_harness_generation`, `probar_test_generation`), `.cmd` (`4`: `apr_serve_api_key_auth_contract`, `forjar_extract_tests`, `gate_contract_extract_tests`, `pvshacl_d0_audit_fixtures`). | `0` / `0` / `0`. |
| 9 | `aprender-gpu` | `16` (`25`; `+9` `tests/*/main.rs`) | **0** in workflows / `scripts/ci` / `.cmd` (excluded from `--workspace --lib` in `workspace-test-shard` & `pr-fast`). | `0` / `0` / `0`. |
| 10 | `aprender-mcp` | `15` (`15`; `+1` `tests/common/*`) | **0** in workflows / `scripts/ci` / `.cmd` (`3` entries in unwired baselines only). | `0` / `0` / `0`. |
| 11 | `aprender-data` | `14` (`14`) | **Required `.cmd` (2)**: `cli_surface_gate` (`670`), `cli_output` (`671`). | `0` / `0` / `0`. |
| 12 | `aprender-rag` | `13` (`13`) | **0** in workflows / `scripts/ci` / `.cmd`. | `0` / `0` / `0`. |
| Tie | `aprender-db` | `13` (`13`) | **Required `.cmd` (1)**: `cli_surface_gate` (`700`). | `0` `#[path]`; `0` `harness=false`; `1` `[[test]]` (`cli_surface_gate`, `required-features = ["server"]`). |
| Ctx | `aprender-compute` | `9` (`17`; `+8` `tests/*/main.rs`) | **Required `.cmd` (1)**: `registry_case_table` (`380`). | `0` / `0` / `0`. |
| Ctx | `aprender-profile` | `1` (`2`; `+tests/it/main.rs` [59 mods]) | **Required `.cmd` (1)**: `it` (`490`, `740 -- cli_surface_gate::`, `827 -- run_config_errors_5713::`). | `1` `#[path = "../utils/mod.rs"]` in `tests/it/sprint34_integration_tests.rs`; `0` `harness=false`; `0` `[[test]]`. |

*(Other workspace `[[test]]` / `#[path]` outside top 12: root `aprender` [`e2e_cli_t`, `e2e_http_serve_t`, `e2e_mcp_stdio_t`, `required-features = ["cli"]`], `aprender-simulate-webgl` [`probar_webgl_e2e`, `required-features = ["browser-e2e"]`], `aprender-verify-ml` [`book` -> `tests/book/mod.rs`]; `aprender-present-lib` has `3` `#[path]` in `map9_cfg_form.rs` / `map9/plants/gated_path_mod.rs`.)*

## 4. Zero-Wired Crates (Two-Way `tests/it/` Candidates) & `BP-38` / `BP-39`

Across `64` test-carrying workspace crates, **`25` crates** have **zero** targets named by `--test` in any required check (`pr-fast` static defs, `pr-light`, `guards`, `ci.yml`, `ci/sections.yml`, `ci/explicit-test-commands.d/`, `check_tree_reader_tests.sh --print`), totaling **`144` metadata test targets** (`123` top-level `tests/*.rs` + `21` `tests/*/main.rs` in `aprender-cbtop` / `aprender-gpu`):

- **>= 5 targets (8 crates, `109` targets)**: `aprender-cbtop` (`32`: `20+12`), `aprender-gpu` (`25`: `16+9`), `aprender-mcp` (`15`^), `aprender-rag` (`13`), `aprender-registry` (`7`), `aprender-contrastive-data` (`6`*), `aprender-simbake` (`6`), `aprender-train-protocol` (`5`).
- **2-4 targets (9 crates, `27` targets)**: `aprender-distribute` (`4`), `aprender-present-yaml` (`4`*), `aprender-zram` (`4`), `aprender-graph` (`3`), `aprender-simulate-webgl` (`3`, has `[[test]]`), `aprender-verify` (`3`), `aprender-cuda-edge` (`2`), `aprender-test-js-gen` (`2`), `aprender-tsp` (`2`).
- **1 target (8 crates, `8` targets)**: `aprender-contracts-macros`, `aprender-present-core`, `aprender-present-layout`, `aprender-present-test`, `aprender-present-test-macros`, `aprender-present-widgets`, `aprender-test-cli`^, `aprender-zram-core`.

*\* `aprender-contrastive-data` (`4` targets) & `aprender-present-yaml` (`2` targets) appear in `scripts/tree_reader_unwired_baseline.txt`; ^ `aprender-mcp` (`1` tree-reader, `2` bin-cli) & `aprender-test-cli` (`1` bin-cli) appear in `scripts/*_unwired_baseline.txt`. Consolidating those updates or preserves their baseline names.*

- **`BP-38` (`#8498`, `aprender-train`)**: **33** targets; **not** zero-wired (`3` targets in `.cmd` `816`/`902`/`903`, `1` in `nightly-quality.yml`, `1` in `tree_reader_unwired_baseline.txt`). `tests/it/` consolidation must either keep those named targets separate (`BP-31` pattern) or update `.cmd`/nightly/baseline references to `--test it -- <mod>::`.
- **`BP-39` (`#8499`, `aprender-core`)**: **93** targets; **not** zero-wired (`12` in `.cmd`, `falsification_spec_v10_tests --features model-tests` in `guard-cargo`, `book_contracts` in `ci.yml`, `12` in `nightly-quality.yml`, `book_examples_compile` in `scripts/check_book_examples_compile.sh`, `11` in `tree_reader_unwired_baseline.txt`, `setfit_conformance.rs` with `6` `#[path]`, and `[[test]]` `book`). Keep feature-gated/named targets separate or update refs, and consolidate remaining plain `tests/*.rs` into `tests/it/`.
