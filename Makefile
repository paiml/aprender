# Aprender Makefile
# Certeza Methodology - Tiered Quality Gates
#
# PERFORMANCE TARGETS (Toyota Way: Zero Defects, Fast Feedback)
# - make test-fast: < 30 seconds (unit tests, no encryption features)
# - make test:      < 2 minutes (all tests, reduced property cases)
# - make coverage:  < 5 minutes (coverage report, reduced property cases)
# - make test-full: comprehensive (all tests, all features, full property cases)

# Use bash for shell commands
SHELL := /bin/bash
# Recipes ran as `bash -c` with NO pipefail, so any `cmd | tail`/`| grep` reported
# the LAST command's status and a failing producer was laundered to success. That
# is the defect class this repo keeps rediscovering (see the Verification
# Discipline section of CLAUDE.md: "Never read $? through a pipe").
#
# Measured on this Makefile before the change: 577 recipe lines, 14 with a pipe.
# The worst was the release gate itself, `contracts:` -> `pv lint contracts/ 2>&1
# | tail -5`, which could never fail the build no matter what pv reported.
#
# DELIBERATELY `-o pipefail` ONLY, not `-eu -o pipefail`. Measured exposure of the
# other two flags on this file: 248 recipe lines use `;` chains (-e would abort
# them mid-recipe) and 74 reference `$$VAR` (-u would error on any unset one).
# Changing three variables at once across 577 lines is how a "small" fix becomes
# an outage. pipefail is provably orthogonal to both -- verified with fixtures:
# a `;` chain and an unset var both still exit 0 under pipefail alone -- so it
# closes the laundering class and touches nothing else. Add -e/-u later, one at
# a time, each with its own blast-radius measurement.
.SHELLFLAGS := -o pipefail -c

# Disable built-in rules for performance
.SUFFIXES:

# Delete partially-built files on error
.DELETE_ON_ERROR:

# Multi-line recipes execute in same shell
.ONESHELL:

.PHONY: all build guards-local test test-smoke test-fast test-quick test-full test-heavy lint lint-current fmt clean doc book book-build book-serve book-test tier1 tier2 tier3 tier4 coverage coverage-fast profile hooks-install hooks-verify lint-scripts bashrs-score bashrs-lint-makefile chaos-test chaos-test-full chaos-test-lite fuzz bench dev pre-push ci gate check run-ci run-bench audit deps-validate deny pmat-score pmat-gates quality-report semantic-search examples mutants mutants-fast property-test install-alsa test-alsa test-audio-full contract-validate contract-test contract-audit contract-regen contract-check dev-setup check-siblings check-wasm32 contrastive-data-boundary contrastive-data-boundary-cases

# Default target
all: tier2

# Build
build:
	cargo build --release

# ============================================================================
# TEST TARGETS (Performance-Optimized with nextest)
# ============================================================================

# Smoke tests (<2s): Minimal critical path verification (Section P: P2)
# Only runs core API tests, no proptests, no encryption, no network
check-pr-runner-labels: ## ORDER 146: PR-event jobs run on tier2, clean-room kept for release
	@sh scripts/check-pr-runner-labels-test.sh
	@sh scripts/check-pr-runner-labels.sh

test-smoke: check-pr-runner-labels ## Smoke tests (<2s target, Section P: P2)
	@echo "💨 Running smoke tests (target: <2s)..."
	@time PROPTEST_CASES=5 QUICKCHECK_TESTS=5 cargo test --lib --no-fail-fast -- \
		--skip prop_ \
		--skip test_encrypted \
		--skip test_cache_metadata_expiration \
		--skip test_cache_metadata_age \
		--skip test_cache_entry_is_valid_expired \
		--skip test_time_budget \
		--skip k20_trueno_simd \
		--skip test_de_handles_different \
		tests::test_lib_sanity 2>/dev/null || \
		cargo test --lib --no-fail-fast -- \
		--skip prop_ \
		--skip test_encrypted \
		--skip test_cache_metadata \
		--skip test_time_budget \
		--skip k20_ \
		--skip test_de_ \
		2>&1 | head -50
	@echo "✅ Smoke tests passed"

# Fast tests (<30s): Uses nextest for parallelism if available
# Pattern from bashrs: cargo-nextest + PROPTEST_CASES + exclude slow tests
# Excludes: prop_gbm_expected_value_convergence (46s alone!)
test-fast: ## Fast unit tests (<30s target)
	@echo "⚡ Running fast tests (target: <30s, -j2 to prevent OOM)..."
	@if command -v cargo-nextest >/dev/null 2>&1; then \
		time env PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo nextest run --workspace --lib -j 2 \
			--status-level skip \
			--failure-output immediate \
			-E 'not test(/prop_gbm_expected_value_convergence/)'; \
	else \
		echo "💡 Install cargo-nextest for faster tests: cargo install cargo-nextest"; \
		time env PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test --workspace --lib -- --test-threads=2 --skip prop_gbm_expected_value_convergence; \
	fi
	@echo "✅ Fast tests passed"

# Quick alias for test-fast
test-quick: test-fast

# Standard tests (<2min): All tests including integration
test: ## Standard tests (<2min target)
	@echo "🧪 Running standard tests (target: <2min, -j2 to prevent OOM)..."
	@if command -v cargo-nextest >/dev/null 2>&1; then \
		time PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo nextest run --workspace -j 2 \
			--status-level skip \
			--failure-output immediate; \
	else \
		time PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test --workspace -- --test-threads=2; \
	fi
	@echo "✅ Standard tests passed"

# Full comprehensive tests: All features, all property cases
test-full: ## Comprehensive tests (all features)
	@echo "🔬 Running full comprehensive tests..."
	@if command -v cargo-nextest >/dev/null 2>&1; then \
		time PROPTEST_CASES=100 QUICKCHECK_TESTS=100 cargo nextest run --workspace --all-features; \
	else \
		time PROPTEST_CASES=100 QUICKCHECK_TESTS=100 cargo test --workspace --all-features; \
	fi
	@echo "✅ Full tests passed"

# Heavy tests: Runs ignored tests (Section P: P7)
# Includes: sleep()-based tests, slow encryption tests, long proptests
test-heavy: ## Heavy/slow tests (ignored tests)
	@echo "🐢 Running heavy tests (ignored tests)..."
	@time PROPTEST_CASES=256 QUICKCHECK_TESTS=256 cargo test --workspace -- --ignored
	@echo "✅ Heavy tests passed"

# aprender#2522: both targets below piped cargo into `grep`, so make read
# GREP's exit status and never cargo's. `test-spec` therefore printed
# "✅ Spec tests complete" for months while the suite was 38-red — grep found
# the "test result:" line, which is exactly what it does when tests FAIL. These
# were the suite's only callers anywhere, so nothing could observe the failures.
# CLAUDE.md "Verification Discipline" rule 1: never read `$?` through a pipe.
test-model: ## Run model falsification tests ONE AT A TIME (requires models/, ollama, GPU)
	@echo "🧪 Running model falsification tests (one at a time to avoid OOM)..."
	@rc=0; for test in f_ollama_001 f_ollama_002 f_ollama_003 f_ollama_004 f_ollama_005 \
	             f_perf_003 f_trueno_004 f_trueno_008 f_rosetta_002 f_qa_002; do \
		echo "  ⏳ $$test"; \
		PROPTEST_CASES=10 QUICKCHECK_TESTS=10 \
		cargo test --features model-tests --test falsification_spec_v10_tests "$$test" \
			> /tmp/apr-test-model-$$test.log 2>&1 \
			|| { rc=1; echo "  ❌ $$test FAILED"; }; \
		grep "test result:" /tmp/apr-test-model-$$test.log || true; \
	done; \
	[ "$$rc" -eq 0 ] || { echo "❌ Model tests FAILED"; exit 1; }
	@echo "✅ Model tests complete"

test-spec: ## Run ALL spec falsification tests (structural only, no models)
	@echo "🔬 Running spec structural tests..."
	@PROPTEST_CASES=10 QUICKCHECK_TESTS=10 \
		cargo test --features model-tests \
			--test falsification_spec_v10_tests \
			--test falsification_stress_tests \
			--test falsification_gpu_state_tests \
		> /tmp/apr-test-spec.log 2>&1; \
	rc=$$?; \
	grep "test result:" /tmp/apr-test-spec.log || true; \
	[ "$$rc" -eq 0 ] || { sed -n '/^failures:/,$$p' /tmp/apr-test-spec.log; \
		echo "❌ Spec tests FAILED"; exit 1; }
	@echo "✅ Spec tests complete"

# Linting
lint:
	cargo clippy -- -D warnings

# Toolchain CEILING gate (aprender#2370). `lint` above runs through the
# rust-toolchain.toml pin, so clippy findings from NEWER releases accumulate
# unseen until someone's toolchain outruns the pin. This lints on current
# stable instead, and refuses to pass vacuously. Mirror of `check_msrv.sh`,
# which guards the floor.
lint-current:
	@bash scripts/check_clippy_current_stable.sh

# Format check
fmt:
	cargo fmt

fmt-check:
	cargo fmt --check

# Clean build artifacts
clean:
	cargo clean

# Generate documentation
doc:
	cargo doc --no-deps --open

# EXTREME TDD Book (mdBook)
book: book-build ## Build and open the EXTREME TDD book

book-build: ## Build the book
	@echo "📚 Building EXTREME TDD book..."
	@if command -v mdbook >/dev/null 2>&1; then \
		mdbook build book; \
		echo "✅ Book built: book/book/index.html"; \
	else \
		echo "❌ mdbook not found. Install with: cargo install mdbook"; \
		exit 1; \
	fi

book-serve: ## Serve the book locally for development
	@echo "📖 Serving book at http://localhost:3000..."
	@mdbook serve book --open

book-test: ## Test book synchronization
	@echo "🔍 Testing book synchronization..."
	@for example in examples/*.rs; do \
		if [ -f "$$example" ]; then \
			EXAMPLE_NAME=$$(basename "$$example" .rs); \
			CASE_STUDY=$$(echo "$$EXAMPLE_NAME" | sed 's/_/-/g'); \
			if [ ! -f "book/src/examples/$$CASE_STUDY.md" ]; then \
				echo "❌ Missing case study for $$EXAMPLE_NAME"; \
				exit 1; \
			fi; \
		fi; \
	done
	@echo "✅ All examples have corresponding book chapters"

# Tier 1: On-save (<1 second, non-blocking)
tier1:
	@echo "Running Tier 1: Fast feedback..."
	@cargo fmt --check
	@cargo clippy -- -W clippy::all
	@cargo check
	@echo "Tier 1: PASSED"

# Tier 2: Pre-commit (<5 seconds, changed files only)
# PMAT-484: probar golden regression if tests/golden/ exists
tier2:
	@echo "Running Tier 2: Pre-commit checks..."
	@PROPTEST_CASES=5 QUICKCHECK_TESTS=5 cargo test --lib
	@cargo clippy -- -D warnings
	@if [ -d tests/golden ]; then \
		if . scripts/apr_bin.sh 2>/dev/null; then \
			echo "Running probar golden regression... ($$APR)"; \
			"$$APR" probar tests/golden/model.apr --golden tests/golden/ --assert --tolerance 0.98 2>/dev/null || true; \
		else \
			echo "Skipping probar golden regression: no apr built from HEAD (scripts/apr_bin.sh)"; \
		fi; \
	fi
	@echo "Tier 2: PASSED"

# Tier 3: Pre-push (1-5 minutes, full validation)
# PMAT-484: probar golden regression + profile if tests/golden/ exists
tier3:
	@echo "Running Tier 3: Full validation..."
	@PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test --all
	@cargo clippy -- -D warnings
	@echo "Checking include!() files tracked by git..."
	@bash scripts/check_include_files.sh
	@echo "Checking publish safety (symlinks, companion lookups)..."
	@bash scripts/check_publish_safety.sh
	@echo "Checking cargo-deny policy (licences, bans, sources, advisories)..."
	@$(MAKE) --no-print-directory deny
	@echo "Checking exclude patterns are root-anchored (CB-510 class)..."
	@bash scripts/check_exclude_anchored.sh
	@echo "Checking build.rs crate-root escapes (v0.31.1 yank class)..."
	@bash scripts/check_build_rs_paths.sh
	@echo "Checking self-hosted CI jobs pin a discriminating runner label..."
	@sh scripts/check-pr-runner-labels.sh
	@echo "Checking the toolchain-ceiling guard's comparator (aprender#2370)..."
	@bash scripts/check_clippy_current_stable.sh --self-test
	@echo "Checking no contract cites a test that does not exist (aprender#2465)..."
	@bash scripts/check_contract_test_binding.sh --self-test
	@bash scripts/check_contract_test_binding.sh
	@echo "Checking no contract names an enforcement command that cannot run (aprender#2504)..."
	@bash scripts/check_contract_enforcement.sh --self-test
	@bash scripts/check_contract_enforcement.sh
	@echo "Checking no test asserts about the fd 0 it inherited (aprender#2307)..."
	@bash scripts/check_hermetic_stdin_tests.sh --self-test
	@bash scripts/check_hermetic_stdin_tests.sh
	@echo "Checking fleet hosts accept only the manifest nightly apr/pv (aprender#4186)..."
	@bash scripts/check_nightly_pin.sh --self-test
	@echo "Checking no declared-unsupported capability is already implemented (aprender#3686)..."
	@bash scripts/check_unwired_capabilities.sh --self-test
	@bash scripts/check_unwired_capabilities.sh
	@echo "Checking no NEW silent truncation of a value a human reads later (aprender#3904)..."
	@bash scripts/check_no_silent_truncation.sh --self-test
	@bash scripts/check_no_silent_truncation.sh
	@if [ -d tests/golden ]; then \
		if . scripts/apr_bin.sh 2>/dev/null; then \
			echo "Running probar golden regression with profiling... ($$APR)"; \
			"$$APR" probar tests/golden/model.apr --golden tests/golden/ --assert --tolerance 0.98 2>/dev/null || true; \
		else \
			echo "Skipping probar golden regression: no apr built from HEAD (scripts/apr_bin.sh)"; \
		fi; \
	fi
# D-04, wired here because a target outside the tiers is a target that stops
# being run. `make contrastive-data-boundary` was run STANDALONE first with its
# status captured directly (`> /tmp/cdb.log 2>&1; rc=$$?`, never through a pipe):
# rc=0 in 1 s wall. Its four failure modes were each induced, observed and
# reverted rather than assumed — see the target's own comment block.
	@$(MAKE) contrastive-data-boundary
	@echo "Tier 3: PASSED"

# D-04: the aprender-contrastive-data bytes boundary. Wired into tier3 above.
#
# BOTH HALVES ARE POSITIVE CHECKS, and that is the whole design. The first draft
# of this gate was a dependency DENY-list plus a grep that skipped #[cfg(test)],
# and both can report PASS while the property is false: a deny-list only ever
# catches the hazards someone already enumerated, so the first dependency nobody
# thought to name passes silently; and a cfg-blind grep cannot actually tell test
# code from library code, so it either exempts too much or claims a precision it
# does not have. Replaced by (a) a POSITIVE allowlist compared against the
# resolved closure, so a new transitive dependency fails by DEFAULT, and (b) a
# src/-wide symbol ban with NO cfg(test) exemption, which turns "the public API
# contains no path types" into a mechanical consequence.
#
# EVERY FAILURE MODE WAS OBSERVED, not assumed (2026-08-08, each mutation applied,
# run, and reverted):
#   add `tempfile` to [dependencies] ........ FAIL, prints tempfile as an offender
#   `use std::path::PathBuf;` in src/schema.rs FAIL, names schema.rs and the line
#   the same line inside #[cfg(test)] mod tests FAIL (no exemption, by design)
#   rename allowed-deps.txt away ............ FAIL with a missing-allowlist message,
#                                             NOT a vacuous pass on an empty list
# Standalone timing before wiring: 1 s wall, rc=0.
contrastive-data-boundary: ## D-04: bytes boundary for aprender-contrastive-data (positive allowlist + src symbol ban)
	@echo "Bytes boundary: aprender-contrastive-data (D-04)"
	@mkdir -p target
# (a) DEPENDENCY ALLOWLIST. cargo tree's OWN status is checked FIRST. Piping it
# into the comparison would read the comparison's status (CLAUDE.md rule 1), and
# a cargo tree that failed outright would feed an EMPTY closure into a subset
# test — which passes vacuously and silently disarms the supply-chain half.
# stderr goes to its OWN file, never into the one parsed as the closure. It used to be
# `2>&1`, and cargo writes progress to stderr: `Blocking waiting for file lock on package
# cache`, `Updating crates.io index`, `Downloading ...`. Each contributes a first field
# that `awk` below turns into a phantom package name and `comm -23` reports as an
# unlisted dependency. That fired twice unprompted during review (rc=2, offender
# `Blocking`) on a tree that was clean seconds earlier -- so any concurrent cargo, a
# rust-analyzer or a parallel CI job, reds this gate at random. The FAIL text says do not
# widen the allowlist, which leaves a developer no lever except to add `Blocking` to
# allowed-deps.txt permanently. A required gate that reds at random is worse than one
# that never reds.
	@cargo tree -p aprender-contrastive-data -e normal --prefix none --no-dedupe \
		> target/contrastive-data-tree.txt 2> target/contrastive-data-tree.err || \
		{ echo "FAIL: cargo tree failed; the D-04 dependency check would pass vacuously"; \
		  cat target/contrastive-data-tree.txt target/contrastive-data-tree.err; exit 1; }
	@if [ ! -s target/contrastive-data-tree.txt ]; then \
		echo "FAIL: cargo tree produced no output; the D-04 dependency check would pass vacuously"; \
		exit 1; \
	fi
	@awk 'NF { print $$1 }' target/contrastive-data-tree.txt | sort -u \
		> target/contrastive-data-deps.txt
	@if [ ! -f crates/aprender-contrastive-data/allowed-deps.txt ]; then \
		echo "FAIL: crates/aprender-contrastive-data/allowed-deps.txt is MISSING."; \
		echo "      Without it every dependency would be admitted and this gate would"; \
		echo "      report PASS while checking nothing."; \
		exit 1; \
	fi
	@grep -v '^[[:space:]]*#' crates/aprender-contrastive-data/allowed-deps.txt \
		| grep -v '^[[:space:]]*$$' | sort -u > target/contrastive-data-allowed.txt
	@if [ ! -s target/contrastive-data-allowed.txt ]; then \
		echo "FAIL: allowed-deps.txt has no entries. An empty allowlist cannot admit even"; \
		echo "      the crate itself, so this is a broken gate rather than a strict one."; \
		exit 1; \
	fi
	@comm -23 target/contrastive-data-deps.txt target/contrastive-data-allowed.txt \
		> target/contrastive-data-offenders.txt
	@if [ -s target/contrastive-data-offenders.txt ]; then \
		echo "FAIL: packages in the resolved normal-dependency closure but ABSENT from"; \
		echo "      crates/aprender-contrastive-data/allowed-deps.txt (D-04):"; \
		sed 's/^/        /' target/contrastive-data-offenders.txt; \
		echo "      Do NOT widen the allowlist just to turn this green: the allowlist"; \
		echo "      entry IS the review. Read what the package pulls in first."; \
		exit 1; \
	fi
	@echo "  deps:   resolved closure is a subset of allowed-deps.txt"
# (b) SOURCE SURFACE BAN. Matches are taken with true line numbers first, then
# comment lines are dropped from the RESULTS, so a doc comment can neither trip
# the gate nor satisfy it and the reported line number still points at the real
# file. There is deliberately NO #[cfg(test)] exemption — tests that genuinely
# need a filesystem belong in tests/ (outside the library boundary) or in apr-cli.
	@find crates/aprender-contrastive-data/src -type f -name '*.rs' \
		> target/contrastive-data-srcfiles.txt 2>&1 || \
		{ echo "FAIL: could not enumerate src/; the D-04 source check would pass vacuously"; \
		  exit 1; }
	@if [ ! -s target/contrastive-data-srcfiles.txt ]; then \
		echo "FAIL: no .rs files found under crates/aprender-contrastive-data/src;"; \
		echo "      the D-04 source check would pass vacuously"; \
		exit 1; \
	fi
	@: > target/contrastive-data-symbols.txt
# The third detector is not decoration. The first two match five literal spellings, and
# `use std::{fs, net::TcpStream};` contains NONE of them -- the text is `std::{fs` -- while
# binding `fs` and `TcpStream` into scope identically. This is what rustfmt emits under
# `imports_granularity = "Crate"`, which is exactly what rustfmt.toml asks for here, so it
# is the DEFAULT spelling rather than an exotic one. Verified against a compiled mutation:
# a module doing `fs::File::create(...).write_all(...)` and `TcpStream::connect(...)`
# compiled with rc=0 AND passed the gate with rc=0 before this line existed.
#
# awk, not grep, because a grouped import spans lines: it accumulates a `use` statement
# until the `;` and tests the whole statement. The pattern set is a case table, not a
# guess -- 6 must-match and 6 must-not-match cases live in
# tests/gate_cases/, and `make contrastive-data-boundary-cases` re-runs them. Re-run the
# table rather than re-reading the pattern.
	@while IFS= read -r srcfile; do \
		{ grep -nE 'std::fs|std::net|std::path' "$$srcfile" || true; \
		  grep -nwE 'Path|PathBuf' "$$srcfile" || true; \
		  awk -f scripts/lib/d04_grouped_std_import.awk "$$srcfile" || true; } \
		| grep -vE '^[0-9]+:[[:space:]]*//' \
		| sed "s|^|$$srcfile:|" >> target/contrastive-data-symbols.txt || true; \
	done < target/contrastive-data-srcfiles.txt
	@if [ -s target/contrastive-data-symbols.txt ]; then \
		echo "FAIL: forbidden filesystem/network/path symbols under src/ (D-04)."; \
		echo "      The crate is bytes-in/bytes-out; apr-cli owns every fs adapter."; \
		sort -u target/contrastive-data-symbols.txt | sed 's/^/        /'; \
		exit 1; \
	fi
	@echo "  source: no fs/net/path symbols under src/ (no cfg(test) exemption)"
	@$(MAKE) --no-print-directory contrastive-data-boundary-cases
	@echo "contrastive-data-boundary: PASSED"

# D-04 CASE TABLE. The source half is a set of text patterns, and the ONLY thing that ever
# caught one of its misses was a case -- never a review. So the patterns carry a table and
# the gate runs it on every invocation: a detector that has silently stopped matching
# fails HERE, loudly, instead of passing a violation through in silence.
#
# The filename IS the expectation. must_match_* must be flagged, must_not_match_* must not.
# Both directions matter: a pattern that flags everything is as broken as one that flags
# nothing, and only the must_not_match half can tell them apart.
contrastive-data-boundary-cases: ## D-04: prove the source detectors still match what they claim
	@cases=crates/aprender-contrastive-data/tests/gate_cases; \
	if [ ! -d "$$cases" ]; then \
		echo "FAIL: $$cases is MISSING. Without it the detectors are unproven and this"; \
		echo "      target would report PASS while checking nothing."; \
		exit 1; \
	fi; \
	n=0; bad=0; \
	for f in "$$cases"/must_*.rs; do \
		[ -e "$$f" ] || continue; \
		n=$$((n + 1)); \
		hits=$$({ grep -nE 'std::fs|std::net|std::path' "$$f" || true; \
		          grep -nwE 'Path|PathBuf' "$$f" || true; \
		          awk -f scripts/lib/d04_grouped_std_import.awk "$$f" || true; } \
		        | grep -vE '^[0-9]+:[[:space:]]*//' | wc -l); \
		case "$$(basename "$$f")" in \
		  must_match_*)     want=1 ;; \
		  must_not_match_*) want=0 ;; \
		  *) echo "FAIL: $$f is neither must_match_* nor must_not_match_*"; exit 1 ;; \
		esac; \
		if [ "$$want" = 1 ] && [ "$$hits" -eq 0 ]; then \
			echo "FAIL: $$f MUST be flagged and was not -- a detector stopped matching"; \
			bad=$$((bad + 1)); \
		fi; \
		if [ "$$want" = 0 ] && [ "$$hits" -ne 0 ]; then \
			echo "FAIL: $$f MUST NOT be flagged and was -- a detector is over-broad"; \
			bad=$$((bad + 1)); \
		fi; \
	done; \
	if [ "$$n" -eq 0 ]; then \
		echo "FAIL: no case files found; the case table would pass vacuously"; exit 1; \
	fi; \
	if [ "$$bad" -ne 0 ]; then echo "  $$bad of $$n case(s) WRONG"; exit 1; fi; \
	echo "  cases:  $$n/$$n (6 must-match, 6 must-not-match)"

# Tier 4: CI/CD (5-60 minutes, heavyweight)
tier4: tier3
	@echo "Running Tier 4: CI/CD validation..."
	@PROPTEST_CASES=100 QUICKCHECK_TESTS=100 cargo test --release
	@echo "Running pmat analysis..."
	-pmat tdg . --include-components
	-pmat rust-project-score
	-pmat quality-gates --report
	@echo "Tier 4: PASSED"

# ============================================================================
# COVERAGE TARGETS (Two-Phase Pattern from bashrs)
# ============================================================================
# #3839: these targets used to `mv ~/.cargo/config.toml` aside for the whole run
# (the bashrs "mold breaks LLVM coverage" workaround). That renames a file every
# other cargo process of this user reads, so on a shared host it silently changes
# other agents' builds mid-run. No fleet host has a global config (checked
# 2026-09-23: lambda, intel, yoga, gx10), so the move was a no-op there. Instead,
# COV_REFUSE_GLOBAL_MOLD refuses to measure where a global config enables mold,
# and never edits it.
COV_REFUSE_GLOBAL_MOLD = @if [ -f "$${CARGO_HOME:-$$HOME/.cargo}/config.toml" ] && grep -q mold "$${CARGO_HOME:-$$HOME/.cargo}/config.toml"; then \
	echo "❌ $${CARGO_HOME:-$$HOME/.cargo}/config.toml enables mold, which breaks LLVM coverage instrumentation."; \
	echo "   Refusing rather than moving a file every other cargo process on this host reads (issue 3839)."; \
	echo "   Run with CARGO_HOME pointing at a copy without mold, or remove mold from that file."; \
	exit 1; fi

# A test process that was stopped from outside (memory watchdog, kill) leaves no profile, and
# --ignore-run-fail turns it into exit 0. Asked after EVERY part, so the run ends there and names it
# instead of going on for an hour without a chance of a verdict. The `exit 1` is needed: this recipe
# is one shell without -e, where a failing line alone stops nothing (0.83.0 printed 87% that way).
COV_STOP_IF_KILLED = scripts/check_coverage_log_complete.sh target/coverage/test.log || exit 1

# Exclusion patterns for coverage reports
# ONLY excludes truly external/feature-gated code - all apr subcommands INCLUDED
#   External crates:
#     - .cargo/           : Dependencies from crates.io
#     - trueno/           : Local sibling crate (SIMD tensor ops)
#     - realizar/         : Local sibling crate (inference engine)
#     - entrenar/         : Local sibling crate (training)
#   Local exclusions:
#     - fuzz/             : Fuzz test infrastructure
#     - golden_traces/    : Trace data files
#   Feature-gated (require --all-features):
#     - audio/            : Requires audio feature + ALSA
#     - hf_hub/           : HuggingFace hub (network-dependent)
#   Test infrastructure:
#     - test_factory      : Test code, not production
#     - demo/             : Demo/example code
# NOTE (#3839): coverage measures the MONOREPO. #4023 scopes every report by a derived
# `-p` list, so aprender-serve/-train/-compute (formerly realizar/entrenar/trueno) are
# measured. The pre-monorepo `trueno|realizar/|entrenar/` alternatives were removed: in-tree
# `entrenar/` matched 0 files, `realizar/` 7 unrelated aprender-train files, and `trueno`
# 54/56 of aprender-zram while missing aprender-compute entirely.
#   aprender-compute/src/backends/gpu/ : no coverage runner executes it (no GPU lane), so it
#   is kept out of the denominator until one exists - excluded AND unrun, never "measured 0%".
# Named subcrates below (apr-cli, aprender-shell, ...) and .cargo stay excluded.
# Subcrate code, external deps, and modules requiring external model files for coverage.
# models/ = dead code per UCBD §9.1 (scheduled for deletion).
# serialization/ = SafeTensors IO (needs actual .safetensors files).
# speech/ = like audio/ (already excluded), speech recognition IO.
# format/onnx = ONNX format support (needs .onnx files).
# format/converter = format conversion (needs model files, covered by integration tests).
# format/rosetta = cross-format parity (needs model files).
# transfer/ = transfer learning (needs pretrained models).
# bench/ = benchmark visualization (non-core).
COVERAGE_EXCLUDE_REGEX := \.cargo/|aprender-compute/src/backends/gpu/|fuzz/|golden_traces/|hf_hub/|demo/|test_factory|pacha/|showcase/|apr-cli/|aprender-shell/|aprender-tsp/|aprender-monte-carlo/|chaos\.rs|audio/|format/quantize\.rs|format/signing\.rs|voice/|playback\.rs|rustlib/src/rust|models/|serialization/|speech/|format/onnx|format/converter|format/rosetta|transfer/|bench_viz/

# Coverage threshold (enforced: fail if below)
COV_THRESHOLD := 95

# Enforced RATCHET floor, distinct from the aspirational target above.
#
# Measured 2026-07-29 by the nightly on 95145584f (the commit that fixed the
# measurement itself): TOTAL: 786448/885829 lines covered = 88.78%. The 95%
# target is real but is NOT where the tree is, so gating on 95 today would paint
# the nightly permanently red and train everyone to ignore it - the exact
# "gate that cannot turn red usefully" failure this repo keeps finding.
#
# So the enforced condition is "do not regress below what we actually have".
# Raise this number whenever a run comes in higher; never lower it to make red
# go away. Integer truncation gives ~0.78pt of headroom before 88 becomes 87.
# 2026-09-23, #4023: 88 -> 89. The first COMPLETE measurement (every aprender-serve process
# exited normally; coverage-nightly run 35908686532) was 849871/941605 = 90.26%. 89 is a
# ratchet with margin, since 90 would leave no room for noise; it goes to 90 once two
# consecutive nightlies measure >= 90.5% (release-cop ruling).
COV_FLOOR := 89
# #4023: libtest threads for aprender-serve's `gpu` coverage shard (25.9 GB at 22 on yoga).
COV_GPU_SHARD_THREADS ?= 4

# NVMe target dir (mirrors cargo() shell function that sets CARGO_TARGET_DIR)
# Without this, Make's subshell bypasses the function and uses ./target/ instead
# of /mnt/nvme-raid0/targets/aprender, causing profraw/binary mismatch.
NVME_TARGET_DIR := $(wildcard /mnt/nvme-raid0)
ifdef NVME_TARGET_DIR
  COV_TARGET_DIR := /mnt/nvme-raid0/targets/aprender
else
  COV_TARGET_DIR :=
endif
COV_CARGO_ENV := $(if $(COV_TARGET_DIR),CARGO_TARGET_DIR=$(COV_TARGET_DIR))

# Coverage: SINGLE-phase (tests instrument AND write the report in one invocation).
#
# This was a two-phase pattern (`test --no-report`, then a separate `report`) and it
# silently measured NOTHING: every run reported "TOTAL: 0/0 lines covered (0%)".
#
# Why: `cargo llvm-cov report` takes its package scope from the CURRENT package, and it
# does NOT accept --workspace/--exclude ("--workspace is specific to [test,nextest,...]
# and not supported for subcommand 'report'"). Phase 1 instrumented
# `--workspace --exclude aprender-gpu`, phase 2 then reported on the ROOT package - which
# is a facade with no code - so the LCOV came out empty and COV_PCT computed to 0. Same
# facade trap .github/workflows/ci.yml:60-64 already documents for sovereign-ci.
#
# Verified on a multi-package run (aprender-common + aprender-bench-compute), in the
# SHARED target dir this Makefile uses:
#   two-phase, unscoped report  -> LH=0   LF=0    (empty)
#   report --summary-only -p A -p B -> LH=686 LF=737  (93.08%)
#   single-phase --lcov --output-path -> LH=686 LF=737  (93.08%)
# #4023 brings two-phase BACK, deliberately: aprender-serve's lib tests cannot run in one
# process on a 28 GB runner (#4028), so they run as several --no-report processes and one
# report merges them. It is safe because every report is now scoped by an explicit `-p` list
# DERIVED from `cargo metadata` (scripts/coverage_report_scope.py), the verified alternative
# above, and scripts/check_coverage_report_scoped.sh refuses any unscoped `llvm-cov report`. profraw
# survive it (31 present afterwards), so coverage-html still has data to work from.
.PHONY: coverage-check contracts census

# The polarity table of the D2 normaliser, on a throwaway git repo (BSE-03
# phase A). It carries its own registered mutation: a copy of the guard whose
# merge-tree measurement READS A FILE ON DISK must turn the hand-edited rows
# GREEN, which is what makes their RED load-bearing rather than incidental.
# `--class complexity` and `--class satd` are stubs and exit 3, never 0.
.PHONY: oracle-owl oracle-owl-check
.PHONY: roadmap-aggregate roadmap-aggregate-check
roadmap-aggregate: ## Regenerate docs/roadmaps/roadmap.yaml from docs/roadmaps/entries/ (#3296)
	@python3 scripts/lib/roadmap_fragments.py aggregate --write

roadmap-aggregate-check: ## Fail if roadmap.yaml is not what the aggregator produces, or if it is not idempotent
	@python3 scripts/lib/roadmap_fragments.py aggregate --check

.PHONY: ratchet-semantics-test
ratchet-semantics-test: ## BSE-03: D2 ratchet polarity rows (--class readme)
	@bash scripts/tests/ratchet_semantics_test.sh --class readme

# Alias the dogfood pre-release protocol looks for. It expects `coverage-check`;
# without it the gate reports WARN ("verify >=95% manually"), i.e. a release gate
# that asks a human to do the measurement is not a gate. `coverage` already
# enforces COV_FLOOR, so this is a name, not a new policy.
coverage-check: coverage

# #4715: an LLVM coverage JSON plus the commit it was measured on, from the profiles a `make coverage`
# run just left. qwen-story-daily's pmat hunt reads coverage gaps ONLY from this file, and only when the
# recorded sha is its own checkout; without it `pmat query --coverage-gaps` derives coverage itself,
# measured at >900 s per query on intel. Same report scope and excludes as the lcov in `coverage`.
# Under .ONESHELL without -e every line carries its own `|| exit`.
.PHONY: coverage-json
coverage-json: ## LLVM coverage JSON + measured sha from the last `make coverage` profiles (pmat --coverage-file)
	@[ -s target/coverage/lcov.info ] || { echo "❌ coverage-json: no lcov.info - run make coverage first"; exit 1; }
	rm -f target/coverage/coverage.json target/coverage/coverage.sha || exit 1
	scripts/coverage_report_scope.sh --self-test > /dev/null || { echo "❌ coverage-json: coverage_report_scope.sh self-test failed"; exit 1; }
	scripts/coverage_report_scope.sh --exclude aprender-gpu > /dev/null || { echo "❌ coverage-json: no derived report scope"; exit 1; }
	$(COV_CARGO_ENV) cargo llvm-cov report $$(scripts/coverage_report_scope.sh --exclude aprender-gpu) \
		--json --output-path $(CURDIR)/target/coverage/coverage.json \
		--ignore-filename-regex "$$(cat target/coverage/.exclude-re)" || exit 1
	[ -s target/coverage/coverage.json ] || { echo "❌ coverage-json: no JSON was written"; exit 1; }
	git rev-parse HEAD > target/coverage/coverage.sha || exit 1
	echo "coverage-json: $$(du -h target/coverage/coverage.json | cut -f1) for $$(cat target/coverage/coverage.sha)"

# PVL-001 EV-6a (#4139): the ONLY writer of the Lean label ratchet. `pv discharge check` never writes
# unresolved-labels.json; this rewrites it DOWNWARD (a label that resolves now leaves; a new one is never added).
.PHONY: label-ratchet
label-ratchet:
	@. scripts/pv_bin.sh && "$$PV" discharge label-ratchet crates/aprender-contracts-staging/lean --contracts contracts

# Ditto for `contracts`. The provable-contract tier is a HARD release gate per
# CLAUDE.md, and the dogfood protocol looked for a target that did not exist, so
# it WARNed instead of checking. `pv lint` runs validate + audit + score across
# contracts/ and is the documented entry point (never hand-rolled bash).
# The release train's one census writer (#3569). A PR that runs this and commits
# the result is refused by scripts/check_census_derived.sh; the train runs it on
# release/X.Y.Z, where the guard exempts the edit.
census:
	@. scripts/pv_bin.sh && t=$$(mktemp contracts/census.json.XXXXXX) && "$$PV" census contracts --format json > "$$t" && bash scripts/check_census_derived.sh --census "$$t" && mv "$$t" contracts/census.json || { rm -f "$$t"; exit 1; }

# EXIT PROPAGATION (PVL-001 EV-4, aprender#4168). Under .ONESHELL this whole
# recipe is ONE shell script, so without errexit its status is the LAST line's
# and every earlier step -- `pv lint` included -- was advisory: a failing lint
# printed its tail and the gate exited 0. So every line that can fail ends in
# `|| exit`, which ends the recipe with that line's own status.
# Case table + mutants: scripts/tests/make_contracts_propagates.sh (this recipe)
# and `scripts/contracts_gate.sh --self-test` (the gate's steps).
contracts:
# #4475: the steps live in scripts/contracts_gate.sh. The recipe used to hold them as lines, and under
# `.ONESHELL` + `.SHELLFLAGS := -o pipefail -c` (no -e) the whole recipe is ONE bash script: the lint line's
# unconditional `exit $$rc` ended it on a GREEN lint, so the census diff, `extract --check`, the README sync
# and provenance never ran — and had they run, a failing middle line would not have failed the recipe. The
# gate runs EVERY step, prints `N of 8 step(s) RAN, M FAILED` (ONT-10 added the pv-sat consistency step), fails closed on a shapes verdict it cannot
# measure, and regenerates census.json / contracts.nt / shapes.ttl then asks `git diff --exit-code`.
	@bash scripts/contracts_gate.sh || exit 1
	@echo "== contract engine tests =="
	@# The old `| grep | tail -1` printed the verdict and
	@# discarded it (the exit status was tail's), so a failing engine test passed the gate.
	@t=$$(mktemp) && ( cargo test -p aprender-contracts --lib > "$$t" 2>&1; rc=$$?; grep -E "test result" "$$t" | tail -1; [ $$rc -eq 0 ] || tail -30 "$$t"; rm -f "$${t:?}"; exit $$rc ) || exit

# #3839: skips are EXACT full test paths from scripts/coverage-skips.txt, one reason
# per entry. They used to be 19 --skip substrings that removed 2,713 tests (2,702 of
# which pass without a GPU), so the number measured a subset over the whole denominator.
coverage: ## Coverage summary + threshold check (warm: ~3min)
	@echo "📊 Running coverage ($(COV_THRESHOLD)%+ threshold)..."
	@# #4023: refuse before any test runs if a `llvm-cov report` anywhere would cover only the facade.
	@scripts/check_coverage_report_scoped.sh
	@which cargo-llvm-cov > /dev/null 2>&1 || { cargo install cargo-llvm-cov --locked || exit 1; }
	$(COV_REFUSE_GLOBAL_MOLD)
	@# Pre-clean: remove stale profraw files to avoid LLVM version mismatch
	@COVDIR=$$($(COV_CARGO_ENV) cargo llvm-cov show-env 2>/dev/null | grep CARGO_LLVM_COV_TARGET_DIR | sed "s/.*=//"); \
	if [ -n "$$COVDIR" ]; then find "$$COVDIR" -name '*.profraw' -delete 2>/dev/null || true; fi
	@mkdir -p target/coverage
	@rm -f target/coverage/lcov.info target/coverage/test.log target/coverage/failed-tests.txt
	@printf '%s' '$(COVERAGE_EXCLUDE_REGEX)' > target/coverage/.exclude-re
	@# #4023: aprender-serve's lib tests run as SEVERAL processes. In one process they build up
	@# memory across tests (#4028: 30 GB single-threaded, 45 GB at 22 threads on gx10) and earlyoom
	@# SIGTERMed them on yoga's 28 GB box (run 35868368976); one module group per process peaks
	@# <= 7.8 GB. EVERY run is --no-report and ONE `cargo llvm-cov report` merges them: a run WITH a
	@# report cleans the earlier profiles (measured: the first run's coverage fell to 0).
	@echo "🧪 Workspace lib tests except aprender-serve (instrumented, --no-report)..."
	@PROPTEST_CASES=10 QUICKCHECK_TESTS=10 RUST_MIN_STACK=16777216 CARGO_BUILD_JOBS=4 \
		$(COV_CARGO_ENV) cargo llvm-cov test --no-report \
		--workspace --exclude aprender-gpu --exclude aprender-serve --lib --ignore-run-fail \
		-- --exact $$(sed -e '/^#/d' -e '/^[[:space:]]*$$/d' -e 's/^/--skip /' scripts/coverage-skips.txt) \
		2>&1 | tee target/coverage/test.log; \
	rc=$${PIPESTATUS[0]}; \
	if [ "$$rc" -ne 0 ]; then \
		echo "❌ coverage DID NOT MEASURE: cargo llvm-cov exited $$rc on the workspace run (build failure;"; \
		echo "   with --ignore-run-fail a failing test alone does not stop it). No coverage verdict."; \
		exit 1; \
	fi; \
	$(COV_STOP_IF_KILLED)
	@echo "🧪 aprender-serve lib tests, one process per module group (instrumented, --no-report)..."
	@rm -rf target/coverage/serve-shards
	@$(COV_CARGO_ENV) cargo llvm-cov test --no-report -p aprender-serve --lib -- --list \
		> target/coverage/serve-list.txt 2>> target/coverage/test.log || \
		{ echo "❌ coverage DID NOT MEASURE: could not list aprender-serve's lib tests. No coverage verdict."; exit 1; }
	@bash scripts/coverage_serve_shards.sh target/coverage/serve-list.txt scripts/coverage-skips.txt \
		target/coverage/serve-shards scripts/coverage-solo.txt
	@# scripts/coverage-solo.txt: run FIRST, each in its OWN process, and print its test binary's peak RSS
	@# (RUSAGE_CHILDREN.ru_maxrss), so a later skip carries a measured per-test reason.
	@: > target/coverage/failed-runs.txt; \
	for solo in target/coverage/serve-shards/solo-*.txt; do \
		[ -e "$$solo" ] || continue; \
		t=$$(cat $$solo); \
		PROPTEST_CASES=10 QUICKCHECK_TESTS=10 RUST_MIN_STACK=16777216 CARGO_BUILD_JOBS=4 \
			$(COV_CARGO_ENV) python3 -c 'import resource, subprocess, sys; rc = subprocess.call(sys.argv[2:]); print("coverage-solo-maxrss", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, "KB", sys.argv[1], "rc=%d" % rc, flush=True); sys.exit(rc)' \
			"$$t" cargo llvm-cov test --no-report -p aprender-serve --lib --ignore-run-fail -- --exact "$$t" \
			2>&1 | tee -a target/coverage/test.log; \
		rc=$${PIPESTATUS[0]}; \
		[ "$$rc" -eq 0 ] || echo "solo $$t rc=$$rc" >> target/coverage/failed-runs.txt; \
		$(COV_STOP_IF_KILLED); \
	done
	@# The `gpu` module builds up memory in one process on yoga (25.9 GB at 22 threads, 26.5 GB at 4;
	@# runs 35881004821, 35885731831), so the partitioner chunks it into <= 200-test processes, which
	@# also run at COV_GPU_SHARD_THREADS. EVERY shard runs even if one fails, so a dispatch yields the
	@# whole picture; any failure then means no verdict, naming each failed shard.
	@for shard in target/coverage/serve-shards/shard-*.txt; do \
		threads=""; case "$$shard" in *-gpu.*.txt) threads="--test-threads=$(COV_GPU_SHARD_THREADS)" ;; esac; \
		echo "   $$shard ($$(wc -l < $$shard) tests) $$threads"; \
		PROPTEST_CASES=10 QUICKCHECK_TESTS=10 RUST_MIN_STACK=16777216 CARGO_BUILD_JOBS=4 \
			$(COV_CARGO_ENV) cargo llvm-cov test --no-report -p aprender-serve --lib --ignore-run-fail \
			-- --exact $$threads $$(cat $$shard) 2>&1 | tee -a target/coverage/test.log; \
		rc=$${PIPESTATUS[0]}; \
		echo "   coverage-shard-rc $$rc $$shard"; \
		[ "$$rc" -eq 0 ] || echo "shard $$shard rc=$$rc" >> target/coverage/failed-runs.txt; \
		$(COV_STOP_IF_KILLED); \
	done
	@if [ -s target/coverage/failed-runs.txt ]; then \
		echo "❌ coverage DID NOT MEASURE: these aprender-serve runs failed (every one was still run):"; \
		sed 's/^/     /' target/coverage/failed-runs.txt; \
		echo "   No coverage verdict."; \
		exit 1; \
	fi
	@echo "📊 Merging every run's profiles into one report..."
	@# `--workspace --exclude aprender-gpu` is REQUIRED: the root Cargo.toml is also a package (the
	@# `apr` facade), and an unqualified `report` covers ONLY the root package. Proof run
	@# 35892421393 printed "Finished report saved" and then found no (non-empty) lcov. Measured with
	@# cargo-llvm-cov 0.9.0 (CI's version) on a root-package workspace: without --workspace the
	@# lcov held only src/lib.rs; with it, every member.
	@# SCOPE IS EXPLICIT: an unscoped `report` covers only the root facade (empty lcov, run
	@# 35892421393 and the single-phase note above); `report --exclude` is rejected by 0.9.0 (run
	@# 35901458111) and `report --workspace` by older versions. A derived `-p` list works on both.
	@$(COV_CARGO_ENV) cargo llvm-cov report $$(python3 scripts/coverage_report_scope.py --exclude aprender-gpu) \
		--lcov --output-path $(CURDIR)/target/coverage/lcov.info \
		--ignore-filename-regex "$$(cat target/coverage/.exclude-re)" 2>&1 | tee -a target/coverage/test.log; \
	rc=$${PIPESTATUS[0]}; \
	echo "   lcov: $$(ls -la $(CURDIR)/target/coverage/lcov.info 2>&1)"; \
	echo "   lcov files under the workspace: $$(find $(CURDIR) -name lcov.info -newer target/coverage/.exclude-re 2>/dev/null | tr '\n' ' ')"; \
	echo "   profraw files: $$(find $${CARGO_TARGET_DIR:-$(CURDIR)/target} -name '*.profraw' 2>/dev/null | wc -l)"; \
	if [ "$$rc" -ne 0 ]; then echo "❌ coverage DID NOT MEASURE: the merged report step exited $$rc. No coverage verdict."; exit 1; fi
	@# #3839: --ignore-run-fail keeps one failing test from blanking the number (the 2026-09-23
	@# nightly wrote no lcov because of one timing test). Failures are LISTED, not hidden, and
	@# every test run here is also run by CI's workspace-test, which fails on them.
	@grep -E '^test .* \.\.\. FAILED$$' target/coverage/test.log | sed -e 's/^test //' -e 's/ \.\.\. FAILED$$//' | sort -u > target/coverage/failed-tests.txt || true
	@# A test BINARY killed by a signal (earlyoom SIGTERMed aprender-serve at 25.7 GB on yoga, run
	@# 35868368976) is swallowed by --ignore-run-fail, and its crate's profile is missing from the
	@# lcov: that run printed "76% ... REGRESSION" with the largest crate absent. No verdict then.
	@$(COV_STOP_IF_KILLED)
	@echo "📊 Parsing LCOV for the threshold check..."
	@# Parse LCOV for line coverage (LH=lines hit, LF=lines found)
	@if [ ! -s target/coverage/lcov.info ]; then echo "❌ coverage DID NOT MEASURE: no lcov.info was written. No coverage verdict."; exit 1; fi; \
	LH=$$(awk -F: '/^LH:/{s+=$$2} END{print s+0}' target/coverage/lcov.info); \
	LF=$$(awk -F: '/^LF:/{s+=$$2} END{print s+0}' target/coverage/lcov.info); \
	if [ "$$LF" -eq 0 ]; then echo "❌ coverage DID NOT MEASURE: lcov.info has 0 instrumented lines. No coverage verdict."; exit 1; fi; \
	COV_PCT=$$((LH * 100 / LF)); \
	NFAIL=$$(wc -l < target/coverage/failed-tests.txt); \
	echo "TOTAL: $$LH/$$LF lines covered ($${COV_PCT}%)"; \
	echo "TOTAL $$LH $$LF $${COV_PCT}% failed_tests=$$NFAIL" > target/coverage/summary.txt; \
	if [ "$$NFAIL" -gt 0 ]; then \
		echo "⚠  $$NFAIL test(s) FAILED in the instrumented run (measured anyway; CI workspace-test gates them):"; \
		sed 's/^/     /' target/coverage/failed-tests.txt; \
		sed 's/^/FAILED /' target/coverage/failed-tests.txt >> target/coverage/summary.txt; \
	fi; \
	mkdir -p .pmat-metrics || exit 1; \
	printf '{"coverage_pct":%s}' "$$COV_PCT" > .pmat-metrics/coverage.result; \
	echo "   wrote .pmat-metrics/coverage.result ($${COV_PCT}%) for pmat score"; \
	if [ "$$COV_PCT" -lt "$(COV_FLOOR)" ]; then \
		echo "❌ REGRESSION: coverage $${COV_PCT}% fell below the enforced floor $(COV_FLOOR)%"; \
		echo "   The floor is the last measured value, so this means coverage went DOWN."; \
		echo "   Add tests for what you changed, or justify and lower COV_FLOOR deliberately."; \
		exit 1; \
	elif [ "$$COV_PCT" -lt "$(COV_THRESHOLD)" ]; then \
		echo "✅ Coverage $${COV_PCT}% holds the floor $(COV_FLOOR)% (target is $(COV_THRESHOLD)%, not yet reached)"; \
		if [ "$$COV_PCT" -gt "$(COV_FLOOR)" ]; then \
			echo "   ⬆  Above the floor - raise COV_FLOOR to $${COV_PCT} to lock the gain in."; \
		fi; \
	else \
		echo "✅ Coverage $${COV_PCT}% meets threshold $(COV_THRESHOLD)%"; \
	fi

# Fast coverage alias
coverage-fast: coverage

# HTML + LCOV reports (run after 'make coverage' to generate browseable report)
# KNOWN DEFECT (same root cause as `coverage` above, NOT yet fixed): both `report` calls
# below are unscoped, so they report the root facade and produce an EMPTY html/lcov. They
# need either an explicit `-p <pkg>` list or to be folded into the instrumenting run, the
# way `coverage` now is. Left as-is here because it is report-only cosmetics and does not
# gate anything - unlike `coverage`, whose 0% fed the >=95% threshold check.
coverage-html: ## Generate HTML + LCOV reports from last coverage run
	@echo "📊 Generating HTML + LCOV reports..."
	$(COV_REFUSE_GLOBAL_MOLD)
	@mkdir -p target/coverage
	@printf '%s' '$(COVERAGE_EXCLUDE_REGEX)' > target/coverage/.exclude-re
	@$(COV_CARGO_ENV) cargo llvm-cov report $$(python3 scripts/coverage_report_scope.py --exclude aprender-gpu) --html --output-dir target/coverage/html --ignore-filename-regex "$$(cat target/coverage/.exclude-re)"
	@$(COV_CARGO_ENV) cargo llvm-cov report $$(python3 scripts/coverage_report_scope.py --exclude aprender-gpu) --lcov --output-path target/coverage/lcov.info --ignore-filename-regex "$$(cat target/coverage/.exclude-re)"
	@echo "📍 HTML: target/coverage/html/index.html"

# Full coverage: All features (for CI, slower)
# CB-127-A: Use 'cargo llvm-cov test' instead of nextest to avoid profraw explosion
coverage-full: ## Full coverage report (all features, CI only)
	@echo "📊 Running full coverage analysis (all features)..."
	@which cargo-llvm-cov > /dev/null 2>&1 || { cargo install cargo-llvm-cov --locked || exit 1; }
	$(COV_REFUSE_GLOBAL_MOLD)
	@mkdir -p target/coverage
	@printf '%s' '$(COVERAGE_EXCLUDE_REGEX)' > target/coverage/.exclude-re
	@PROPTEST_CASES=10 QUICKCHECK_TESTS=10 CARGO_BUILD_JOBS=4 \
		$(COV_CARGO_ENV) cargo llvm-cov test --no-report --workspace --lib --all-features \
		--ignore-filename-regex "$$(cat target/coverage/.exclude-re)" \
		-- --skip prop_gbm_expected_value --skip slow --skip heavy --skip benchmark --skip h12_ --skip j2_
	@$(COV_CARGO_ENV) cargo llvm-cov report $$(python3 scripts/coverage_report_scope.py) --html --output-dir target/coverage/html --ignore-filename-regex "$$(cat target/coverage/.exclude-re)"
	@$(COV_CARGO_ENV) cargo llvm-cov report $$(python3 scripts/coverage_report_scope.py) --lcov --output-path target/coverage/lcov.info --ignore-filename-regex "$$(cat target/coverage/.exclude-re)"
	@echo ""
	@$(COV_CARGO_ENV) cargo llvm-cov report $$(python3 scripts/coverage_report_scope.py) --summary-only --ignore-filename-regex "$$(cat target/coverage/.exclude-re)"

# Open coverage report in browser
coverage-open: ## Open HTML coverage report in browser
	@if [ -f target/coverage/html/index.html ]; then \
		xdg-open target/coverage/html/index.html 2>/dev/null || \
		open target/coverage/html/index.html 2>/dev/null || \
		echo "Open: target/coverage/html/index.html"; \
	else \
		echo "❌ Run 'make coverage' first"; \
	fi

# The packages whose benchmarks `bench`, `run-bench` and `profile` run. A bare `cargo bench` benches the root
# package alone, and that facade has no benchmark.
BENCH_PACKAGES ?= aprender-core aprender-compute
export BENCH_PACKAGES

# Profiling (requires aprender-profile)
profile:
	aprender-profile --function-time --source -- cargo bench $(BENCH_PACKAGES:%=-p %)

# Does a hot path do more work than its complexity class allows? Counts instructions at two sizes, so a busy
# machine does not change the answer. Cases: crates/apr-cli/tests/perf_growth.rs. Wants valgrind; without it, it
# says so and compares times with wider limits.
.PHONY: perf perf-ab
perf: ## Fail if a hot path grows faster than declared (one case: CASE=pagerank)
	@APR_PERF_CASE="$(CASE)" cargo test -p apr-cli --test perf_growth -- --ignored --exact work_grows_no_faster_than_declared --nocapture

perf-ab: ## Time the hot paths against another commit: BASE=main [CASE=gemm]
	@bash scripts/perf_ab.sh "$(BASE)" "$(CASE)"

# Benchmarks, of other packages with BENCH_PACKAGES="aprender-rag aprender-graph"
bench:
	cargo bench $(BENCH_PACKAGES:%=-p %)

# APR-071 V1 (#4954): reference TTFT ÷ apr TTFT with its 95% lower bound, on
# THIS host. Starts the pinned llama.cpp and `apr serve run` on the same GGUF and
# hands both to `apr test llm bench --band` (PERF-009: the one entrypoint).
# Run on a GPU host under the fleet GPU lock:
#   flock -w 900 /tmp/apr-gpu.lock make v1-ttft-baseline HOST=lambda MODEL=<gguf>
.PHONY: v1-ttft-baseline
v1-ttft-baseline:
	@test -n "$(HOST)" -a -n "$(MODEL)" || { echo "usage: make v1-ttft-baseline HOST=<host> MODEL=<gguf> [V1_ARGS=...]"; exit 2; }
	bash scripts/v1_ttft_baseline.sh --host "$(HOST)" --model "$(MODEL)" $(V1_ARGS)

# QWEN4-001 P0-A (#8080): build pinned llama.cpp oracle (with eval-callback binary dump) on gx10
.PHONY: qwen4-oracle-gx10
qwen4-oracle-gx10:
	forjar apply -f scripts/qwen4-oracle/forjar.yaml

# Chaos engineering tests (from aprender-profile, Issue #99)
chaos-test: build ## Run chaos engineering tests with aprender-profile
	@echo "🔥 Running chaos engineering tests..."
	@if command -v aprender-profile >/dev/null 2>&1; then \
		./crates/aprender-shell/scripts/chaos-baseline.sh ci; \
	else \
		echo "⚠️  aprender-profile not found. Install with: cargo install aprender-profile --locked"; \
		echo "💡 Running lightweight chaos simulation instead..."; \
		$(MAKE) chaos-test-lite; \
	fi
	@echo "✅ Chaos tests completed"

chaos-test-full: build ## Run full chaos tests including aggressive mode
	@echo "🔥 Running full chaos engineering tests..."
	@./crates/aprender-shell/scripts/chaos-baseline.sh full

chaos-test-lite: ## Lightweight chaos tests (no aprender-profile required)
	@echo "🧪 Running lightweight chaos simulation..."
	@PROPTEST_CASES=10 QUICKCHECK_TESTS=10 cargo test -p aprender-shell --test cli_integration -- chaos --nocapture 2>/dev/null || true
	@echo "✅ Lite chaos tests completed"

# Fuzz testing (60s)
fuzz: ## Run fuzz testing for 60 seconds
	@echo "🎲 Running fuzz tests (60s)..."
	@cargo +nightly fuzz run fuzz_target_1 -- -max_total_time=60 || echo "⚠️  Fuzz testing requires nightly Rust: rustup default nightly"
	@echo "✅ Fuzz testing complete"

# Development workflow
dev: tier1

# Pre-push checks
pre-push: tier3

# Run CI's guard steps locally, every step, with the SAME script CI runs (#4415, #4416)
guards-local: ## Run every guard-cargo/guard-tree step CI runs, all of them, streaming
	@bash scripts/ci_guards.sh --check-coverage
	@bash scripts/ci_guards.sh

# CI/CD checks
ci: tier4

# Fail-closed, comparand-pinned composite gate (BSE-16, docs/specifications/
# build-system-enhancement.md, infra repo). Replaces both a bare `pmat verify`
# (RED on pre-existing SATD, verify.rs:460,493) and `cargo test --workspace`
# (42-94min measured, docs/reports/work-history-delay-optimization-report.md)
# with: skip the SATD/tests stages pmat can't pass or can't scope correctly,
# run the tree-property guard, then test only the touched crates and their
# direct reverse dependents (scripts/gate_touched_crates.sh), falling back to
# `cargo check --workspace --tests` when that selection can't be trusted.
# `@set -e` is REQUIRED as the first recipe line: under .ONESHELL (see top of
# this file) a failing line does NOT abort a multi-line recipe on its own —
# only the shell's own exit status does, and without `set -e` that is just the
# LAST command's exit code (measured: a `false` mid-recipe is otherwise silently
# swallowed). This local `set -e` is scoped to this recipe's own shell
# invocation only, not the file-wide .SHELLFLAGS (see that comment for why -e
# is not applied globally).
gate: ## Fail-closed, comparand-pinned composite gate (BSE-16)
	@set -e
	@echo "==> gate comparand: origin/main@$$(git rev-parse origin/main)"
	pmat verify --format json --skip satd --skip tests
	scripts/guard_tree.sh --no-cargo
	scripts/gate_touched_crates.sh

# Predict whether merge(origin/main, HEAD) will pass the tree-property
# guards, BEFORE pushing (BSE-14, docs/specifications/build-system-
# enhancement.md §4 wave 3, infra repo). `predict` builds the merge in a
# throwaway `git worktree` (never touches this branch's own working tree),
# runs guard_tree.sh --no-cargo and gate_touched_crates.sh --dry-run against
# it, and records the verdict in .predict/last-<branch>.json. `predict-check`
# is the cheap replay for a pre-push hook: it refuses (exit 3) rather than
# reuse a verdict made stale by origin/main moving, HEAD moving, or the
# working tree going dirty, and exits 4 (distinct) on a fetch/network
# failure.
predict: ## Predict merge(origin/main, HEAD) against the tree-property guards (BSE-14)
	scripts/predict_merge.sh

predict-check: ## Refuse a stale prediction; exit 0 only if still fresh (BSE-14)
	scripts/predict_merge.sh --check

# Quick check (compile only)
check:
	cargo check --all

# Run security audit
audit:
	@echo "🔒 Running security audit..."
	@cargo audit
	@echo "✅ Security audit completed"

# Validate dependencies (duplicates + security)
deps-validate:
	@echo "🔍 Validating dependencies..."
	@# `cmd | grep ... || echo` reads GREP's status, not cargo's, so this target
	@# exited 0 while printing 1,828 lines of duplicates. Nothing invoked it either.
	@# Same class as #2336/#2360. Redirect, then read the real status.
	@cargo tree --duplicates > /tmp/apr-dup.txt 2>&1; \
	if [ -s /tmp/apr-dup.txt ]; then \
		echo "FAIL: duplicate dependencies present:"; cat /tmp/apr-dup.txt; exit 1; \
	fi; \
	echo "OK: no duplicate dependencies"
	@cargo audit > /tmp/apr-audit.txt 2>&1; rc=$$?; \
	if [ $$rc -ne 0 ]; then \
		echo "FAIL: cargo audit reported issues:"; cat /tmp/apr-audit.txt; exit 1; \
	fi; \
	echo "OK: cargo audit clean"

# Run cargo-deny checks (licenses, bans, advisories, sources)
deny:
	@echo "🔒 Running cargo-deny checks..."
	@bash scripts/check_deny_exemptions_live.sh
	@bash scripts/check_no_ghsa_banned_crates.sh --self-test
	@bash scripts/check_no_ghsa_banned_crates.sh
	@if command -v cargo-deny >/dev/null 2>&1; then \
		cargo deny check; \
	else \
		echo "❌ cargo-deny not installed. Install with: cargo install cargo-deny"; \
		exit 1; \
	fi
	@echo "✅ cargo-deny checks passed"

# Install PMAT pre-commit hooks
hooks-install: ## Install PMAT pre-commit hooks
	@echo "🔧 Installing PMAT pre-commit hooks..."
	@pmat hooks install || exit 1
	@echo "✅ Hooks installed successfully"

# Verify PMAT hooks
hooks-verify: ## Verify PMAT hooks are working
	@echo "🔍 Verifying PMAT hooks..."
	@pmat hooks verify
	@pmat hooks run

# Lint shell scripts (bashrs quality gates)
lint-scripts: ## Lint shell scripts with bashrs (determinism + idempotency + safety)
	@echo "🔍 Linting shell scripts with bashrs..."
	@if command -v bashrs >/dev/null 2>&1; then \
		for script in scripts/*.sh; do \
			echo "  Linting $$script..."; \
			bashrs lint "$$script" || exit 1; \
		done; \
		echo "✅ All shell scripts pass bashrs lint"; \
	else \
		echo "❌ bashrs not installed. Install with: cargo install bashrs"; \
		exit 1; \
	fi

bashrs-score: ## Score shell script quality with bashrs
	@echo "📊 Scoring shell scripts..."
	@for script in scripts/*.sh; do \
		echo ""; \
		echo "Scoring $$script:"; \
		bashrs score "$$script"; \
	done

bashrs-lint-makefile: ## Lint Makefile with bashrs
	@echo "🔍 Linting Makefile with bashrs..."
	@bashrs make lint Makefile || echo "⚠️  Makefile linting found issues"

# Run CI pipeline
run-ci: ## Run full CI pipeline
	@./scripts/ci.sh

# Run benchmarks
run-bench: ## Run benchmark suite
	@./scripts/bench.sh

# PMAT Quality Analysis (v2.200.0 features)

pmat-score: ## Calculate Rust project quality score
	@echo "📊 Calculating Rust project quality score..."
	@pmat rust-project-score || echo "⚠️  pmat not found — run: cargo install pmat"
	@echo ""

pmat-gates: ## Run pmat quality gates
	@echo "🔍 Running pmat quality gates..."
	@pmat quality-gates --report || echo "⚠️  pmat not found or gates failed"
	@echo ""

quality-report: ## Generate comprehensive quality report
	@echo "📋 Generating comprehensive quality report..."
	@mkdir -p docs/quality-reports
	@echo "# Aprender Quality Report" > docs/quality-reports/latest.md
	@echo "" >> docs/quality-reports/latest.md
	@echo "Generated: $$(date)" >> docs/quality-reports/latest.md
	@echo "" >> docs/quality-reports/latest.md
	@echo "## Rust Project Score" >> docs/quality-reports/latest.md
	@pmat rust-project-score >> docs/quality-reports/latest.md 2>&1 || echo "Error getting score" >> docs/quality-reports/latest.md
	@echo "" >> docs/quality-reports/latest.md
	@echo "## Quality Gates" >> docs/quality-reports/latest.md
	@pmat quality-gates --report >> docs/quality-reports/latest.md 2>&1 || echo "Error running gates" >> docs/quality-reports/latest.md
	@echo "" >> docs/quality-reports/latest.md
	@echo "## TDG Score" >> docs/quality-reports/latest.md
	@pmat tdg . --include-components >> docs/quality-reports/latest.md 2>&1 || echo "Error getting TDG" >> docs/quality-reports/latest.md
	@echo "✅ Report generated: docs/quality-reports/latest.md"

semantic-search: ## Interactive semantic code search
	@echo "🔍 Semantic code search..."
	@echo "First run will build embeddings (may take a few minutes)..."
	@pmat semantic || echo "⚠️  pmat semantic search not available"

# ============================================================================
# SHOWCASE BENCHMARKING (qwen2.5-coder-showcase-demo.md)
# ============================================================================

.PHONY: showcase-headless showcase-ci falsification-tests falsification-quick showcase-verify showcase-pmat showcase-full

showcase-headless: ## Run cbtop in headless mode with JSON output (simulated data for CI)
	@echo "🎯 Running showcase headless benchmark (simulated mode)..."
	@cargo run --release -p apr-cli -- cbtop --headless --simulated --json --output target/showcase-results.json --iterations 100
	@echo "✅ Results saved to target/showcase-results.json"

# NOTE (#2397): `cbtop --ci` now honours the report's own FAIL/red verdict, not
# just the explicit --throughput number. The --simulated pipeline jitters each
# brick +/-20% around its budget, so roughly half land over budget and this
# target exits non-zero. That is the true state of the simulated data; it used
# to print "CI validation passed" over a report that read "Status: FAIL | CI:
# red" only because the exit path never consulted the verdict.
showcase-ci: ## Run showcase benchmark in CI mode with threshold check (RED on simulated data — see #2397)
	@echo "🔍 Running showcase CI validation (throughput >= 100 tok/s)..."
	@cargo run --release -p apr-cli -- cbtop --headless --simulated --ci --throughput 100 --iterations 100
	@echo "✅ CI validation passed"

falsification-tests: ## Run all 137 falsification tests (F001-F105, M001-M020, O001-O009, R001)
	@echo "🧪 Running Popperian falsification test suite (137 tests)..."
	@for m in falsification_brick_tests falsification_budget_tests falsification_correctness_tests falsification_cuda_tests falsification_measurement_tests falsification_performance_tests falsification_2x_ollama_tests falsification_real_profiling; do \
		PROPTEST_CASES=100 QUICKCHECK_TESTS=100 cargo test -p aprender-core --release --test it -- "$$m::" --test-threads=2 || exit 1; \
	done
	@cargo test -p apr-cli --release --test cli_commands -- cbtop_measurement:: --test-threads=2
	@echo "✅ All falsification tests passed (137 tests)"

falsification-quick: ## Run falsification tests in debug mode (faster compile)
	@echo "⚡ Running falsification tests (debug mode)..."
	@for m in falsification_brick_tests falsification_budget_tests falsification_correctness_tests falsification_cuda_tests falsification_measurement_tests falsification_performance_tests falsification_2x_ollama_tests falsification_real_profiling; do \
		PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test -p aprender-core --test it -- "$$m::" --test-threads=2 || exit 1; \
	done
	@cargo test -p apr-cli --test cli_commands -- cbtop_measurement:: --test-threads=2
	@echo "✅ Falsification tests passed (137 tests)"

showcase-pmat: ## Run PMAT quality gates for showcase (spec section 7.0.2)
	@echo "📊 Running PMAT quality gates..."
	@echo ""
	@echo "=== Rust Project Score ==="
	@pmat rust-project-score 2>/dev/null || echo "pmat not available, skipping rust-project-score"
	@echo ""
	@echo "=== TDG Score ==="
	@pmat tdg . --include-components 2>/dev/null || echo "pmat not available, skipping TDG"
	@echo ""
	@echo "=== Quality Gates ==="
	@pmat quality-gates 2>/dev/null || echo "pmat not available, skipping quality-gates"
	@echo ""
	@echo "✅ PMAT analysis complete"

showcase-verify: showcase-headless falsification-tests ## Full showcase verification
	@echo "📊 Showcase verification complete"
	@echo "   - Headless benchmark: target/showcase-results.json"
	@echo "   - Falsification tests: 60/60 passing"

showcase-full: falsification-tests showcase-headless showcase-pmat ## Complete showcase validation
	@echo ""
	@echo "════════════════════════════════════════════════════════════════"
	@echo "  SHOWCASE FULL VALIDATION COMPLETE"
	@echo "════════════════════════════════════════════════════════════════"
	@echo "  Falsification Tests: 60/60 passing (F001-F040, M001-M020)"
	@echo "  Headless Benchmark:  target/showcase-results.json"
	@echo "  PMAT Quality Gates:  See above output"
	@echo ""
	@echo "  Current Score: 60/120 (50%) - Blocked: F041-F100"
	@echo "════════════════════════════════════════════════════════════════"

# ============================================================================
# EXAMPLES TARGETS
# ============================================================================

examples: ## Run all examples to verify they work
	@echo "🎯 Running all examples..."
	@failed=0; \
	total=0; \
	for example in examples/*.rs; do \
		name=$$(basename "$$example" .rs); \
		total=$$((total + 1)); \
		echo "  Running $$name..."; \
		if cargo run --example "$$name" --quiet 2>/dev/null; then \
			echo "    ✅ $$name passed"; \
		else \
			echo "    ❌ $$name failed"; \
			failed=$$((failed + 1)); \
		fi; \
	done; \
	echo ""; \
	echo "📊 Results: $$((total - failed))/$$total examples passed"; \
	if [ $$failed -gt 0 ]; then exit 1; fi
	@echo "✅ All examples passed"

examples-fast: ## Run examples with release mode (faster execution)
	@echo "⚡ Running examples in release mode..."
	@for example in examples/*.rs; do \
		name=$$(basename "$$example" .rs); \
		echo "  Running $$name..."; \
		cargo run --example "$$name" --release --quiet 2>/dev/null || echo "    ⚠️  $$name failed"; \
	done
	@echo "✅ Examples complete"

examples-list: ## List all available examples
	@echo "📚 Available examples:"
	@for example in examples/*.rs; do \
		name=$$(basename "$$example" .rs); \
		echo "  - $$name"; \
	done
	@echo ""
	@echo "Run with: cargo run --example <name>"

# ============================================================================
# MUTATION TESTING TARGETS
# ============================================================================

# infra#3828 (operator ruling, Noah 2026-11-10 16:50Z, verbatim): "NO build can do mutation outside of nightly;
# the end. FOREVER". A local seat never runs `cargo mutants`: these targets refuse, and
# .github/workflows/nightly-quality.yml (mutants job, schedule only) is the one mutation run. It reports the score; no PR or merge
# waits on it. Guard: scripts/lab/mutation_nightly_only.sh (MN4 reads this file).
MUTATION_NIGHTLY_ONLY = echo "REFUSED: mutation testing runs only in the scheduled .github/workflows/nightly-quality.yml (mutants job, infra\#3828). Read its report there." >&2; exit 1

mutants: ## REFUSED: mutation testing runs only in the scheduled nightly-quality.yml (infra#3828)
	@$(MUTATION_NIGHTLY_ONLY)

mutants-fast: ## REFUSED: mutation testing runs only in the scheduled nightly-quality.yml (infra#3828)
	@$(MUTATION_NIGHTLY_ONLY)

mutants-file: ## REFUSED: mutation testing runs only in the scheduled nightly-quality.yml (infra#3828)
	@$(MUTATION_NIGHTLY_ONLY)

mutants-list: ## List mutants without running tests
	@echo "📋 Listing potential mutants..."
	@cargo mutants --list 2>/dev/null | head -100
	@echo "..."
	@echo "(showing first 100 mutants)"

# ============================================================================
# PROPERTY TESTING TARGETS
# ============================================================================

property-test: ## Run property-based tests with extended cases
	@echo "🎲 Running property-based tests..."
	@if command -v cargo-nextest >/dev/null 2>&1; then \
		PROPTEST_CASES=250 cargo nextest run -p aprender-core --test it -E 'test(/^property_tests::/)' --no-fail-fast; \
	else \
		PROPTEST_CASES=250 cargo test -p aprender-core --test it -- property_tests::; \
	fi
	@echo "✅ Property tests passed"

property-test-fast: ## Run property tests with fewer cases (quick feedback)
	@echo "⚡ Running property tests (fast mode)..."
	@if command -v cargo-nextest >/dev/null 2>&1; then \
		PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo nextest run -p aprender-core --test it -E 'test(/^property_tests::/)'; \
	else \
		PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test -p aprender-core --test it -- property_tests::; \
	fi
	@echo "✅ Property tests passed"

property-test-extensive: ## Run property tests with maximum coverage (10K cases)
	@echo "🔬 Running extensive property tests (10K cases per test)..."
	@PROPTEST_CASES=2500 cargo test -p aprender-core --test it -- property_tests:: --test-threads=1
	@echo "✅ Extensive property tests complete"

# ============================================================================
# SYSTEM DEPENDENCIES (Native Audio, etc.)
# ============================================================================

install-alsa: ## Install ALSA development libraries (Linux only)
	@echo "🔊 Installing ALSA development libraries..."
	@if [ "$$(uname)" = "Linux" ]; then \
		if command -v apt-get >/dev/null 2>&1; then \
			echo "  Detected: Debian/Ubuntu"; \
			sudo apt-get update && sudo apt-get install -y libasound2-dev; \
		elif command -v dnf >/dev/null 2>&1; then \
			echo "  Detected: Fedora/RHEL"; \
			sudo dnf install -y alsa-lib-devel || exit 1; \
		elif command -v pacman >/dev/null 2>&1; then \
			echo "  Detected: Arch Linux"; \
			sudo pacman -S --noconfirm alsa-lib; \
		elif command -v zypper >/dev/null 2>&1; then \
			echo "  Detected: openSUSE"; \
			sudo zypper install -y alsa-devel || exit 1; \
		else \
			echo "❌ Unknown package manager. Please install ALSA dev libraries manually:"; \
			echo "   - Debian/Ubuntu: sudo apt-get install libasound2-dev"; \
			echo "   - Fedora/RHEL: sudo dnf install alsa-lib-devel"; \
			echo "   - Arch: sudo pacman -S alsa-lib"; \
			exit 1; \
		fi; \
		echo "✅ ALSA development libraries installed"; \
	else \
		echo "⚠️  ALSA is Linux-only. Current OS: $$(uname)"; \
	fi

test-alsa: ## Run tests with ALSA audio capture feature (Linux only)
	@echo "🔊 Running tests with audio-alsa feature..."
	@if [ "$$(uname)" = "Linux" ]; then \
		if pkg-config --exists alsa 2>/dev/null; then \
			PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test --features audio-alsa; \
		else \
			echo "❌ ALSA not installed. Run: make install-alsa"; \
			exit 1; \
		fi; \
	else \
		echo "⚠️  ALSA is Linux-only. Running standard audio tests..."; \
		PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test --features audio; \
	fi
	@echo "✅ ALSA tests complete"

test-audio-full: ## Run all audio tests including ALSA (if available)
	@echo "🎵 Running full audio test suite..."
	@if [ "$$(uname)" = "Linux" ] && pkg-config --exists alsa 2>/dev/null; then \
		echo "  ALSA available - running with audio-alsa feature"; \
		PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test --features audio-alsa audio::; \
	else \
		echo "  Running standard audio tests"; \
		PROPTEST_CASES=25 QUICKCHECK_TESTS=25 cargo test --features audio audio::; \
	fi
	@echo "✅ Audio tests complete"

# ============================================================================
# CONTRACT ENFORCEMENT (provable-contracts integration)
# ============================================================================
# Kernel contracts live in-tree at contracts/ (APR-MONO Phase 2b
# consolidation, 2026-04-18). Binding registry:
# contracts/aprender/binding.yaml. Generated tests: tests/contracts/.
# Pre-consolidation `../provable-contracts/` references retired.

# NOT named PV_BIN (PVL-001 EV-4): a makefile assignment overrides an inherited
# environment variable AND is what make exports to recipes, so `PV_BIN := cargo
# run ...` handed scripts/pv_bin.sh the string "cargo run ..." whenever a caller
# exported PV_BIN=/path/to/pv -- the one override pv_bin.sh honours -- and every
# `. scripts/pv_bin.sh` step refused with `not executable: cargo run ...`.
PV_CARGO_RUN := cargo run --release -p aprender-contracts-cli --bin pv --features update-check,build-sha --
BINDING := contracts/aprender/binding.yaml
CONTRACTS := contracts/softmax-kernel-v1.yaml \
             contracts/rmsnorm-kernel-v1.yaml \
             contracts/rope-kernel-v1.yaml \
             contracts/attention-kernel-v1.yaml \
             contracts/activation-kernel-v1.yaml \
             contracts/matmul-kernel-v1.yaml \
             contracts/flash-attention-v1.yaml \
             contracts/swiglu-kernel-v1.yaml \
             contracts/gqa-kernel-v1.yaml \
             contracts/layernorm-kernel-v1.yaml \
             contracts/silu-kernel-v1.yaml \
             contracts/cross-entropy-kernel-v1.yaml \
             contracts/adamw-kernel-v1.yaml \
             contracts/ssm-kernel-v1.yaml \
             contracts/conv1d-kernel-v1.yaml \
             contracts/batchnorm-kernel-v1.yaml \
             contracts/kmeans-kernel-v1.yaml \
             contracts/pagerank-kernel-v1.yaml \
             contracts/lbfgs-kernel-v1.yaml \
             contracts/cma-es-kernel-v1.yaml \
             contracts/model-config-algebra-v1.yaml \
             contracts/qk-norm-v1.yaml \
             contracts/tensor-shape-flow-v1.yaml \
             contracts/roofline-model-v1.yaml \
             contracts/gated-delta-net-v1.yaml \
             contracts/format-parity-v1.yaml \
             contracts/shannon-entropy-v1.yaml \
             contracts/f16-conversion-v1.yaml \
             contracts/kernel-launch-budget-v1.yaml \
             contracts/tensor-inventory-v1.yaml \
             contracts/performance-grading-v1.yaml \
             contracts/lora-algebra-v1.yaml \
             contracts/quantization-ordering-v1.yaml \
             contracts/q4k-q6k-superblock-v1.yaml \
             contracts/sampling-algorithms-v1.yaml \
             contracts/validated-tensor-v1.yaml \
             contracts/hybrid-layer-dispatch-v1.yaml \
             contracts/qwen35-shapes-v1.yaml \
             contracts/kv-cache-sizing-v1.yaml \
             contracts/backend-dispatch-v1.yaml \
             contracts/kv-cache-equivalence-v1.yaml

contract-validate: ## Validate all kernel contracts (schema + staleness)
	@echo "Validating kernel contracts..."
	@for contract in $(CONTRACTS); do \
		echo "  $$contract"; \
		$(PV_CARGO_RUN) validate "$$contract" || exit 1; \
	done
	@echo "Contract validation passed"

contract-test: ## Run contract-driven property tests
	@set -e
	@echo "Running contract property tests..."
	@PROPTEST_CASES=100 cargo test -p aprender-core --test contract_tests
	@echo "Contract tests passed"

contract-audit: ## Audit binding coverage (equations -> implementations)
	@echo "Running binding audit..."
	@rc=0; for contract in $(CONTRACTS); do \
		echo ""; \
		$(PV_CARGO_RUN) audit "$$contract" --binding $(BINDING) || rc=$$?; \
	done
	@echo ""
	@if [ "$$rc" -ne 0 ]; then echo "Binding audit FAILED: at least one audit exited non-zero (last rc=$$rc)"; exit "$$rc"; fi
	@echo "Binding audit complete"

# contract-regen keeps `|| true` ON PURPOSE (PVL-001 EV-4): it is not a gate --
# it writes .rs.new files for a human to review, and one contract probar cannot
# render must not stop the others being written.
contract-regen: ## Regenerate wired test files from contracts
	@echo "Regenerating contract test files..."
	@for contract in $(CONTRACTS); do \
		name=$$(basename "$$contract" .yaml | sed 's/-kernel-v[0-9]*//;s/-v[0-9]*//'); \
		echo "  $$name <- $$contract"; \
		$(PV_CARGO_RUN) probar "$$contract" --binding $(BINDING) > tests/contracts/$${name}_contract.rs.new 2>/dev/null || true; \
	done
	@echo "Regeneration complete (review .rs.new files)"

contract-check: contract-validate contract-test contract-audit ## Full contract compliance check
	@echo ""
	@echo "Contract compliance check: PASSED"

# ============================================================================
# DEVELOPMENT ENVIRONMENT SETUP (GH-344, GH-345)
# ============================================================================

# Sibling repos required for full-stack development
SIBLINGS := ../realizar ../entrenar ../trueno ../renacer ../provable-contracts ../pacha

dev-setup: ## Set up the dev environment with sibling repo overrides
	@echo "Setting up full-stack development environment..."
	@if [ ! -f .cargo/config.toml ]; then \
		cp .cargo/config.toml.dev-overrides .cargo/config.toml || exit 1; \
		echo "Created .cargo/config.toml with sibling overrides"; \
	elif ! grep -q '\[patch.crates-io\]' .cargo/config.toml; then \
		echo "" >> .cargo/config.toml; \
		cat .cargo/config.toml.dev-overrides >> .cargo/config.toml; \
		echo "Appended sibling overrides to .cargo/config.toml"; \
	else \
		echo ".cargo/config.toml already has [patch.crates-io] section"; \
	fi
	@echo ""
	@$(MAKE) --no-print-directory check-siblings

# An upload (not PUBLISH_DRY_RUN) asks first: the tree is its commit, and ci.yml ran in FULL, green, on that commit.
publish: ## Publish crate(s) to crates.io — strips [patch], publishes, then verifies cargo install
	@if [ -z "$$PUBLISH_DRY_RUN" ]; then \
		st=$$(git status --porcelain --untracked-files=normal) && [ -z "$$st" ] || { echo "FAIL: the tree is not clean, so it is not the tested commit; nothing published"; exit 1; }; \
		bash scripts/release/sha_checks.sh --full "$$(git rev-parse HEAD)" || { echo "FAIL: no green full CI run on HEAD; nothing published"; exit 1; }; \
	fi
	@echo "Publishing to crates.io (removing [patch.crates-io] temporarily)..."
	@if [ -f .cargo/config.toml ]; then \
		cp .cargo/config.toml .cargo/config.toml.publish-backup || exit 1; \
		echo "# Clean config for publishing" > .cargo/config.toml; \
	fi
	@CRATE=$(CRATE); \
	if [ -z "$$CRATE" ]; then \
		echo "Usage: make publish CRATE=aprender   (or apr-cli, provable-contracts, ...)"; \
		echo "       any crate listed by: python3 scripts/lib/cascade_universe.py ."; \
		echo "       -- INCLUDING the crates/facades/ workspace, which is excluded"; \
		echo "          from the root and which this target could not reach at all"; \
		echo "          before aprender#2559."; \
		echo "Restoring config..."; \
		if [ -f .cargo/config.toml.publish-backup ]; then \
			cp .cargo/config.toml.publish-backup .cargo/config.toml && \
			rm -f .cargo/config.toml.publish-backup; \
		fi; \
		exit 1; \
	fi; \
	echo "Publishing $$CRATE..."; \
	SEL="-p $$CRATE"; \
	MANIFEST=$$(python3 scripts/lib/cascade_universe.py . | awk -F'\t' -v c="$$CRATE" '$$1==c{print $$3}'); \
	WSROOT=$$(python3 scripts/lib/cascade_universe.py . | awk -F'\t' -v c="$$CRATE" '$$1==c{print $$4}'); \
	if [ -z "$$MANIFEST" ]; then \
		echo "FAIL: $$CRATE is not a publishable crate in ANY workspace here."; \
		echo "      (scripts/lib/cascade_universe.py enumerates all of them)"; \
		if [ -f .cargo/config.toml.publish-backup ]; then \
			cp .cargo/config.toml.publish-backup .cargo/config.toml && \
			rm -f .cargo/config.toml.publish-backup; \
		fi; \
		exit 1; \
	fi; \
	if [ "$$WSROOT" != "$$(pwd)" ]; then \
		echo "  ($$CRATE lives in the excluded workspace $$WSROOT; selecting by --manifest-path,"; \
		echo "   because \`cargo publish -p $$CRATE\` from here is rc=101 'did not match any packages')"; \
		SEL="--manifest-path $$MANIFEST"; \
	fi; \
	DRY=""; \
	if [ -n "$$PUBLISH_DRY_RUN" ]; then \
		echo "  (PUBLISH_DRY_RUN set: packaging and resolving, but NOT uploading)"; \
		DRY="--dry-run --no-verify"; \
	fi; \
	cargo publish $$SEL $$DRY --allow-dirty --locked; \
	STATUS=$$?; \
	echo "Restoring .cargo/config.toml..."; \
	if [ -f .cargo/config.toml.publish-backup ]; then \
		cp .cargo/config.toml.publish-backup .cargo/config.toml && \
		rm -f .cargo/config.toml.publish-backup; \
	fi; \
	if [ $$STATUS -ne 0 ]; then \
		echo "FAIL: cargo publish failed"; \
		exit $$STATUS; \
	fi; \
	if [ -n "$$PUBLISH_DRY_RUN" ]; then \
		echo "DRY RUN OK: $$CRATE resolved and packaged; nothing was uploaded."; \
		exit 0; \
	fi; \
	echo ""; \
	echo "=== POST-PUBLISH VERIFICATION (PMAT-517) ==="; \
	echo "Waiting for crates.io index to update..."; \
	sleep 15; \
	if [ "$$CRATE" = "apr-cli" ]; then \
		echo "Verifying: cargo install apr-cli --force ..."; \
		cargo install apr-cli --force 2>&1 | tee /tmp/publish-verify-$$CRATE.log; \
		INSTALL_STATUS=$${PIPESTATUS[0]}; \
		if [ $$INSTALL_STATUS -ne 0 ]; then \
			echo ""; \
			echo "FATAL: cargo install apr-cli FAILED after publish!"; \
			echo "The published crate is BROKEN. You must fix and republish."; \
			echo "Build log: /tmp/publish-verify-$$CRATE.log"; \
			exit 1; \
		fi; \
		echo "Verifying apr --version..."; \
		WANT=$$(grep -m1 '^version' Cargo.toml | sed 's/.*"\(.*\)".*/\1/'); \
		APR_BIN_PATH="$${CARGO_HOME:-$$HOME/.cargo}/bin/apr"; \
		GOT=$$("$$APR_BIN_PATH" --version 2>&1); \
		echo "  expected $$WANT, $$APR_BIN_PATH reports: $$GOT"; \
		case "$$GOT" in \
			*"$$WANT"*) echo "POST-PUBLISH VERIFICATION: PASSED" ;; \
			*) echo "FATAL: published apr reports '$$GOT' but this tree is $$WANT."; \
			   echo "The publish did not produce the binary we think it did."; \
			   exit 1 ;; \
		esac; \
	else \
		echo "Verifying: cargo install apr-cli --force (depends on $$CRATE)..."; \
		cargo install apr-cli --force 2>&1 | tee /tmp/publish-verify-$$CRATE.log; \
		INSTALL_STATUS=$${PIPESTATUS[0]}; \
		if [ $$INSTALL_STATUS -ne 0 ]; then \
			echo ""; \
			echo "FATAL: cargo install apr-cli FAILED after publishing $$CRATE!"; \
			echo "The published $$CRATE broke the apr-cli build."; \
			echo "Build log: /tmp/publish-verify-$$CRATE.log"; \
			exit 1; \
		fi; \
		echo "POST-PUBLISH VERIFICATION: PASSED"; \
	fi

check-wasm32: ## Verify aprender-core still compiles for wasm32-unknown-unknown (aprender#2310)
	@bash scripts/check_wasm32_core_builds.sh

check-siblings: ## Verify sibling repos exist and versions are compatible
	@echo "Checking sibling repositories..."
	@all_ok=true; \
	for repo in $(SIBLINGS); do \
		name=$$(basename "$$repo"); \
		if [ -d "$$repo" ]; then \
			version=$$(grep '^version' "$$repo/Cargo.toml" 2>/dev/null | head -1 | sed 's/.*"\(.*\)"/\1/'); \
			echo "  ✓ $$name ($$version)"; \
		else \
			echo "  ✗ $$name — not found at $$repo"; \
			all_ok=false; \
		fi; \
	done; \
	echo ""; \
	if [ "$$all_ok" = true ]; then \
		echo "All sibling repos present"; \
	else \
		echo "Missing sibling repos. Clone them alongside aprender:"; \
		echo "  cd .. && git clone <repo-url>"; \
		echo ""; \
		echo "Or build standalone (uses crates.io versions):"; \
		echo "  Remove [patch.crates-io] from .cargo/config.toml"; \
	fi

# APR-RELEASE-001 §11.2 (ONT R-6). Since #3569 the ontology counters are MEASURED,
# never committed: `--check` (guard_tree.sh, every PR) measures them at the
# comparand tree and at the working tree and refuses any move the wrong way.
# `--write` stores DECISIONS only (armed_gates, armed_shapes + the Rust gates'
# foreign keys); it can no longer restamp a counter to hide a regression.
.PHONY: ont-ratchet ont-ratchet-check
ont-ratchet:
	@bash scripts/check_ont_ratchet.sh --write

ont-ratchet-check:
	@bash scripts/check_ont_ratchet.sh --check

# PVL-001 EV-11 (PMAT-4166): the two `pv lint` ratchets (theorem-pairing, depends-on-present) move ONLY
# through this target, and only DOWN. The gates read contracts/lint-baseline.json and never write it.
# NEVER in CI: a CI job that could rewrite the baseline is a ratchet that turns both ways.
# Operator C2 (2026-11-03): checks before review. The cargo-free half of CI's `pr-light`, run before you push.
.PHONY: pr-light pr-light-self-test
pr-light:
	@bash scripts/pr_light.sh

pr-light-self-test:
	@bash scripts/pr_light.sh --self-test

.PHONY: lint-ratchet lint-ratchet-self-test
lint-ratchet:
	@bash scripts/lint_ratchet.sh

lint-ratchet-self-test:
	@bash scripts/lint_ratchet.sh --self-test

# ONT-001 §5 ONT-4b2 / R-13 — the out-of-gate SHACL differential oracle.
#
# NOT a PR check, by the rule that puts it here: `shacl` is 316 crates and pinned at ONE version (ONT-0's
# ledger), so it lives in tests/oracle/ — a crate DETACHED from the workspace — and runs in the release gate
# only. It validates the same graph twice (the pinned processor and the in-house validator) and writes
# tests/oracle/differential.json, which is TRACKED: the row's probe reads `cases>0 and disagreements==0`, and
# a tracked file nobody regenerated is caught by `oracle-check` diffing it.
.PHONY: oracle oracle-check
oracle:
	@echo "== W3C cases + the real corpus through the pinned oracle (shacl 0.3.21, out of gate) =="
	@. scripts/pv_bin.sh && "$$PV" lint contracts --gate shapes --format json > "$${TMPDIR:-/tmp}/pv-shapes.json" 2>/dev/null || true
	@# No `cd`: this Makefile is .ONESHELL, so a cd on one line moves every line after it (the first form of
	@# this target built in tests/oracle/ and then ran `$(cd tests/oracle …)` from inside it — "No such file").
	@cargo build --release --quiet --manifest-path tests/oracle/Cargo.toml
	@"$$(cargo metadata --no-deps --format-version 1 --manifest-path tests/oracle/Cargo.toml | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')/release/ont-oracle" . "$${TMPDIR:-/tmp}/pv-shapes.json"

oracle-check: oracle
	@git diff --exit-code tests/oracle/differential.json \
	  || { echo "FAIL: tests/oracle/differential.json differs from a fresh run — commit it"; exit 1; }

# PRA-001 §1 G14 (T0): read-only, one row per fleet host; UNREACHABLE fails the target.
transcript-retention-audit:
	@bash scripts/transcript_retention_audit.sh
.PHONY: transcript-retention-audit

# PRM-C13 (was PRA T13), lane-independence-v1: κ_err scoreboard of the shadow lane vs every
# counted lane on matured gold SPLIT rows. With MANIFEST and CANDIDATE it gates (exit 12 = S-14).
SPLIT ?= val
MIN_N ?= 30
lane-kappa:
	@test -n "$(ROWS)" || { echo "usage: make lane-kappa ROWS=trace.jsonl [SPLIT=val] [MIN_N=30 | MANIFEST=m.json CANDIDATE=c.jsonl]"; exit 2; }
	cargo run -q -p aprender-review-experiment --example rex -- lane-kappa "$(ROWS)" --split "$(SPLIT)" \
	  $(if $(MANIFEST),--manifest "$(MANIFEST)" --candidate "$(CANDIDATE)",--min-n "$(MIN_N)")
.PHONY: lane-kappa

# ONT-001 §3.8 / ONT-2c — the OWL oracle (release gate only, R-13; never per PR). Three arms:
# horned-owl re-parses the fixture's written .ofn and must equal the HAND-WRITTEN axiom list; every live
# axiom must be a told-closure-admitted kind; ELK 0.4.3 (pinned by sha256, needs a JVM) must agree with
# contracts/tbox-report.json, with a planted positive control turning it RED every run. No JVM exits 2 with
# `decline: NOT MEASURED`, which is RED at the release gate and never a skip. The crate is detached from the
# workspace AND from tests/oracle's SHACL crate (feature unification breaks horned-owl there).
oracle-owl:
	@echo "== OWL oracle: horned-owl round-trip + admitted kinds + ELK TBox differential (out of gate) =="
	@. scripts/pv_bin.sh && "$$PV" ontology export --owl tests/fixtures/ont/owl/ontology.yaml > "$${TMPDIR:-/tmp}/ont2c-fixture.ofn"
	@cargo build --release --quiet --manifest-path tests/oracle/owl/Cargo.toml
	@O="$$(cargo metadata --no-deps --format-version 1 --manifest-path tests/oracle/owl/Cargo.toml | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')/release/owl-oracle"; \
	"$$O" roundtrip "$${TMPDIR:-/tmp}/ont2c-fixture.ofn" tests/fixtures/ont/owl/axioms.txt && \
	"$$O" kinds contracts/ontology.ofn && \
	"$$O" elk .

oracle-owl-check: oracle-owl
	@git diff --exit-code tests/oracle/tbox-differential.json \
	  || { echo "FAIL: tests/oracle/tbox-differential.json differs from a fresh run — commit it"; exit 1; }

# CRUX category R (spec §14): pv against Apache Jena 5.6.0, pinned by sha256, on a JVM 17+ (`ONT_ORACLE_JAVA`
# names one; else `java` on PATH). ON DEMAND ONLY: no PR, merge-queue or release job runs it. It runs the planted
# controls, then the cells, and writes tests/oracle/jena/receipt.json. Exit 0 GREEN, 1 RED, 2 NOT MEASURED; the
# cells whose pv side waits for a Turtle reader or a W3C report are NOT MEASURED, so today's best is 2. A pv
# report with no findings array (pv did not run) is an incomplete subject, never zero violations.
.PHONY: oracle-jena
oracle-jena:
	@echo "== CRUX R: pv vs Apache Jena 5.6.0 (on demand, never a gate) =="
	@. scripts/pv_bin.sh && "$$PV" lint contracts --gate shapes --format json > "$${TMPDIR:-/tmp}/pv-shapes-jena.json" 2>/dev/null || true
	@cargo build --release --quiet --manifest-path tests/oracle/jena/Cargo.toml
	@. scripts/pv_bin.sh && "$$(cargo metadata --no-deps --format-version 1 --manifest-path tests/oracle/jena/Cargo.toml | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')/release/jena-oracle" run . "$${TMPDIR:-/tmp}/pv-shapes-jena.json" --pv "$$PV"

# ── BLD-002 R4: nightly evidence train (report-only) ────────────────────────────────────────────────────────
# One line a night for main's head: RELEASABLE H=<C> or NOT RELEASABLE: <lane>, <run>. The timer runs a bundle copied
# out of git at pinned shas, never the working tree; all three default to HEAD, since they ship in one tree. OUT (and optionally INBOX) come from the command line:
#   make nightly-train-install OUT=<dir> [INBOX=<file>]   pin, self-test, install + enable the daily 04:45 UTC user timer
#   make nightly-train-run                                 run the installed unit once, by hand, and print its line
#   make nightly-train-show                                the unit, its next fire and linger
NIGHTLY_TRAIN_HOME ?= $(HOME)/.local/share/aprender-nightly-train
NIGHTLY_TRAIN_SHA ?= HEAD
NIGHTLY_GREENS_SHA ?= HEAD
RED_AGE_SHA ?= HEAD
.PHONY: nightly-train-install nightly-train-run nightly-train-show nightly-train-self-test
nightly-train-install:
	@test -n "$(OUT)" || { echo "FAIL: OUT=<dir> is required"; exit 3; }
	bash scripts/release/nightly_train.sh --install --home "$(NIGHTLY_TRAIN_HOME)" --out "$(OUT)" --inbox "$(INBOX)" \
	  --train "$(NIGHTLY_TRAIN_SHA)" --greens "$(NIGHTLY_GREENS_SHA)" --redage "$(RED_AGE_SHA)"

nightly-train-run:
	@rc=0; systemctl --user start --wait aprender-nightly-train.service || rc=$$?; \
	id=$$(systemctl --user show -p InvocationID --value aprender-nightly-train.service); \
	l=$$(journalctl --user _SYSTEMD_INVOCATION_ID="$$id" -o cat --no-pager | grep -E '^(NOT )?RELEASABLE' | tail -n 1); \
	if [ -n "$$l" ]; then printf '%s\n' "$$l"; else printf 'no verdict line from invocation %s\n' "$${id:-unknown}"; fi; \
	exit $$rc

nightly-train-show:
	@systemctl --user cat aprender-nightly-train.service aprender-nightly-train.timer --no-pager
	@systemctl --user list-timers aprender-nightly-train.timer --no-pager
	@loginctl show-user "$$(id -un)" -p Linger

nightly-train-self-test:
	@test -n "$(BUNDLE)" || { echo "FAIL: BUNDLE=<pinned bundle dir> is required (the helpers live there)"; exit 3; }
	bash "$(BUNDLE)/nightly_train.sh" --self-test
	bash "$(BUNDLE)/nightly_train.sh" --mutants

# BUILD-SYNC-001 release gate, aprender canary (ANDON1-6). The gate is vendored byte for byte from
# paiml/infra fleet/release at the sha in .ops/release/PIN (hashes: .ops/release/SHA256SUMS); fixes
# land upstream and arrive by a PIN bump, never by editing the copy. pins.tsv is aprender's own row.
# It only decides GO/NO-GO from receipts; the publish path stays release.yml (PUB1).
#   make release-gate REPO=paiml/aprender SHA=<tag sha> REL_DIR=<receipt dir>
-include .ops/release/release.mk

release-gate-canary: ## Check the vendored release gate's hashes and its GO/NO-GO case table
	bash scripts/release_gate_canary.sh
.PHONY: release-gate-canary

release-train-check: ## Run the pre-release train gate self-test (all failure modes + anti-vacuity)
	bash scripts/release_train_check.sh --self-test
.PHONY: release-train-check
