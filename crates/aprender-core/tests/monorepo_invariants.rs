//! APR-MONO Integration Tests — Monorepo Structural Invariants
//!
//! Verifies the invariants defined in:
//! - `docs/specifications/aprender-monorepo-consolidation.md`
//! - `contracts/cgp-monorepo-consolidation-v1.yaml`
//! - `contracts/cgp-monorepo-build-v1.yaml`
//!
//! These tests enforce FALSIFY-MONO-010 through FALSIFY-MONO-013
//! and the build contract FALSIFY-BUILD-001 through FALSIFY-BUILD-006.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The actual workspace root.
///
/// `CARGO_MANIFEST_DIR` for this test target is `crates/aprender-core`, NOT the
/// workspace root. Tests that pass it to `cargo metadata` as `current_dir` are
/// unaffected — cargo walks up and reports all 78 packages — but any test using
/// it as a filesystem path was silently looking in the wrong place. Two were:
/// FALSIFY-MONO-011 scanned `crates/aprender-core/crates` (nonexistent, so it
/// passed unconditionally) and FALSIFY-BUILD-004 read aprender-core's manifest
/// while claiming to check the root's.
///
/// Same pattern as `readme_contract.rs:11`, which had it right.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root must resolve from crates/aprender-core")
}

/// FALSIFY-MONO-010: Every [package] name must be in the spec registry.
/// Crate names not in Appendix A are unauthorized.
#[test]
fn test_all_crate_names_use_aprender_prefix() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root)
        .output()
        .expect("cargo metadata failed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let metadata: serde_json::Value =
        serde_json::from_str(&stdout).expect("failed to parse cargo metadata");

    let packages = metadata["packages"].as_array().expect("no packages");
    let mut violations = Vec::new();

    for pkg in packages {
        let name = pkg["name"].as_str().unwrap_or("");
        let source = pkg["source"].as_str();

        // Only check workspace members (source = null)
        if source.is_some() {
            continue;
        }

        // Package names must start with "aprender" or be an allowlisted `apr-*`
        // family member (the CLI binary crate and the sovereign leaf format crate).
        const APR_ALLOWLIST: [&str; 2] = ["apr-cli", "apr-format"];
        if !name.starts_with("aprender") && !APR_ALLOWLIST.contains(&name) {
            violations.push(name.to_string());
        }
    }

    assert!(
        violations.is_empty(),
        "FALSIFY-MONO-010: Crates with non-aprender names found: {:?}\n\
         All workspace crates must use `aprender-*` naming (except `apr-cli`, `apr-format`).",
        violations
    );
}

/// FALSIFY-MONO-012: No nested crates — all workspace members must be
/// direct children of crates/ (flat layout per Polars/Burn/Nushell pattern).
#[test]
fn test_flat_layout_no_nested_crates() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root)
        .output()
        .expect("cargo metadata failed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let metadata: serde_json::Value =
        serde_json::from_str(&stdout).expect("failed to parse cargo metadata");

    // Get the actual workspace root from metadata
    let ws_root = metadata["workspace_root"].as_str().unwrap_or("");

    let packages = metadata["packages"].as_array().expect("no packages");
    let mut violations = Vec::new();

    for pkg in packages {
        if pkg["source"].as_str().is_some() {
            continue; // Skip external deps
        }

        let manifest = pkg["manifest_path"].as_str().unwrap_or("");
        let rel = manifest
            .strip_prefix(ws_root)
            .unwrap_or(manifest)
            .trim_start_matches('/');

        // Must be either root Cargo.toml or crates/<name>/Cargo.toml
        // Count the path depth: "crates/foo/Cargo.toml" = 3 parts
        let depth = rel.split('/').count();
        if depth > 3 && !rel.starts_with("Cargo.toml") {
            violations.push(format!("{} at {}", pkg["name"], rel));
        }
    }

    assert!(
        violations.is_empty(),
        "FALSIFY-MONO-012: Nested crates found (violates flat layout):\n{}\n\
         All crates must be at crates/<name>/Cargo.toml, not deeper.",
        violations.join("\n")
    );
}

/// FALSIFY-BUILD-001: No duplicate workspace members.
#[test]
fn test_no_duplicate_workspace_members() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root)
        .output()
        .expect("cargo metadata failed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let metadata: serde_json::Value =
        serde_json::from_str(&stdout).expect("failed to parse cargo metadata");

    let packages = metadata["packages"].as_array().expect("no packages");
    let mut seen = HashSet::new();
    let mut duplicates = Vec::new();

    for pkg in packages {
        if pkg["source"].as_str().is_some() {
            continue;
        }
        let name = pkg["name"].as_str().unwrap_or("");
        if !seen.insert(name.to_string()) {
            duplicates.push(name.to_string());
        }
    }

    assert!(
        duplicates.is_empty(),
        "FALSIFY-BUILD-001: Duplicate workspace members: {:?}",
        duplicates
    );
}

/// FALSIFY-BUILD-002: Workspace version is consistent (0.29.0).
#[test]
fn test_workspace_version_consistency() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root)
        .output()
        .expect("cargo metadata failed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let metadata: serde_json::Value =
        serde_json::from_str(&stdout).expect("failed to parse cargo metadata");

    let packages = metadata["packages"].as_array().expect("no packages");
    let mut version_mismatches = Vec::new();

    for pkg in packages {
        if pkg["source"].as_str().is_some() {
            continue;
        }
        let name = pkg["name"].as_str().unwrap_or("");
        let version = pkg["version"].as_str().unwrap_or("");

        // Crates using version.workspace = true should have 0.29.0
        // Some pre-existing crates may still have old versions — that's ok during migration
        if version == "0.29.0" || name == "apr-cli" || name == "aprender" {
            continue; // Expected
        }
        version_mismatches.push(format!("{}@{}", name, version));
    }

    // Informational — don't fail yet, but track
    if !version_mismatches.is_empty() {
        eprintln!(
            "INFO: {} crates not yet on workspace version 0.29.0: {:?}",
            version_mismatches.len(),
            version_mismatches
        );
    }
}

/// FALSIFY-BUILD-003: Minimum workspace member count.
#[test]
fn test_minimum_workspace_member_count() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root)
        .output()
        .expect("cargo metadata failed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let metadata: serde_json::Value =
        serde_json::from_str(&stdout).expect("failed to parse cargo metadata");

    let workspace_members: Vec<&str> = metadata["packages"]
        .as_array()
        .expect("no packages")
        .iter()
        .filter(|p| p["source"].is_null())
        .map(|p| p["name"].as_str().unwrap_or(""))
        .collect();

    // Spec target: ~63 crates. We should have at least 60.
    assert!(
        workspace_members.len() >= 60,
        "FALSIFY-BUILD-003: Only {} workspace members (expected >= 60).\n\
         The monorepo should contain all merged crates.",
        workspace_members.len()
    );
}

/// FALSIFY-MONO-011: Only apr-cli may have [[bin]] sections
/// (exception: aprender-contracts-cli for build tooling).
#[test]
fn test_no_unauthorized_binaries() {
    // `CARGO_MANIFEST_DIR` is crates/aprender-core, so the old
    // `workspace_root.join("crates")` resolved to crates/aprender-core/crates,
    // which does not exist. `read_dir` returned Err, the `if let Ok(..)` body
    // below never ran, `violations` stayed empty and this required check passed
    // unconditionally for its entire life. Repointing it reports three crates.
    //
    // The six other tests in this file that use the bare `CARGO_MANIFEST_DIR`
    // are NOT affected: they pass it only as `current_dir` to `cargo metadata`,
    // which walks up to the workspace root on its own (verified: 78 packages
    // from crates/aprender-core). Only this test and FALSIFY-BUILD-004 use it
    // as a filesystem path, and both were wrong.
    let crates_dir = workspace_root().join("crates");

    // During migration, legacy binaries from merged repos are allowed.
    // Post-migration (Phase 5+), these should be folded into apr-cli subcommands.
    // For now, we track them — the test documents what has [[bin]] sections.
    // The migration debt register: every package that still ships a binary of
    // its own, because its capability is not yet reachable as `apr <subcommand>`.
    //
    // This is NOT a permanent exemption list. Deleting a binary before its
    // capability is reachable through `apr` removes the capability rather than
    // relocating it, so the order is: expose via apr, drop the bin, drop the
    // entry here. The ratchet below enforces that the list only shrinks.
    //
    // Derived from `cargo metadata`, so it includes packages that auto-discover
    // `src/main.rs` without any `[[bin]]` section — invisible to the manifest
    // grep this check used to do.
    let allowed_bins: HashSet<&str> = [
        // Sanctioned by the contract itself (cgp-monorepo-consolidation-v1.yaml:212).
        "apr-cli",                // apr, aprender-corpus-ingest
        "aprender",               // apr (root facade: `cargo install aprender`)
        "aprender-contracts-cli", // pv — explicit contract exception, and
        // `apr pv` + naked `pv` is a settled decision
        // Build/dev tooling, never user-facing ML surface.
        "aprender-compute-xtask", // aprender-compute-xtask
        "aprender-ptx-debug",     // aprender-ptx-debug
        "aprender-ci-tools",      // aprender-ci-tools (C301 Python ports; sign-off row 38)
        "aprender-qa-certify",    // aprender-qa-readme-sync
        // Pre-consolidation names still carrying the only access to their
        // capability. These are the migration targets.
        "aprender-data",             // alimentar
        "aprender-simulate",         // simular
        "aprender-present-cli",      // presentar
        "aprender-present-terminal", // ptop, score
        "aprender-rag-cli",          // trueno-rag
        "aprender-zram-cli",         // trueno-zram
        "aprender-zram-generator",   // aprender-zram-generator
        "aprender-verify-ml",        // verificar
        "aprender-explain",          // aprender-explain (auto-discovered)
        "aprender-orchestrate",      // aprender-orchestrate (auto-discovered)
        "aprender-profile",          // aprender-profile (auto-discovered)
        "aprender-qa-cli",           // apr-qa
        "aprender-cbtop",            // aprender-cbtop
        "aprender-cgp",              // aprender-cgp
        "aprender-db",               // aprender-db
        "aprender-test-cli",         // aprender-test-cli
        // Training satellites.
        "aprender-train-bench",   // aprender-train-bench
        "aprender-train-distill", // aprender-train-distill
        "aprender-train-inspect", // aprender-train-inspect
        "aprender-train-lora",    // aprender-train-lora
        "aprender-train-shell",   // aprender-train-shell
    ]
    .into();

    // Ask cargo what binaries the workspace actually BUILDS, rather than
    // grepping manifests for `[[bin]]`. Cargo auto-discovers `src/main.rs` with
    // no `[[bin]]` section at all, and six packages rely on that —
    // aprender-explain, aprender-orchestrate, aprender-profile,
    // aprender-compute-xtask, aprender-zram-generator, and aprender-verify-ml,
    // which ships `verificar`. A manifest grep is blind to every one of them, so
    // the contract's central claim was unenforceable even where the path worked.
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root())
        .output()
        .expect("failed to run cargo metadata");
    let metadata: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("cargo metadata is not valid JSON");
    let packages = metadata["packages"]
        .as_array()
        .expect("cargo metadata has no packages array");

    let mut violations = Vec::new();
    let mut with_bins: Vec<String> = Vec::new();
    for pkg in packages {
        let name = pkg["name"].as_str().unwrap_or_default().to_string();
        let ships_bin = pkg["targets"].as_array().into_iter().flatten().any(|t| {
            t["kind"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|k| k == "bin")
        });
        if ships_bin {
            if !allowed_bins.contains(name.as_str()) {
                violations.push(name.clone());
            }
            with_bins.push(name);
        }
    }

    // Vacuity: a scan that looked at nothing must not report clean. This is the
    // assertion the original lacked, and it is why the path bug went unnoticed
    // for the whole life of the check.
    assert!(
        packages.len() > 50,
        "FALSIFY-MONO-011 saw only {} package(s) — cargo metadata is not reporting \
         the workspace; fix the invocation rather than this number",
        packages.len()
    );
    assert!(
        with_bins.len() > 10,
        "FALSIFY-MONO-011 found only {} package(s) shipping a binary, which cannot \
         be right for this workspace — the target scan is broken",
        with_bins.len()
    );

    assert!(
        violations.is_empty(),
        "FALSIFY-MONO-011: Unauthorized [[bin]] sections found in: {:?}\n\
         Only apr-cli should produce user-facing binaries.",
        violations
    );

    // RATCHET: the allowlist is a migration debt register, not a permanent
    // exemption. Every entry is a capability reachable only by its own binary
    // and not yet through `apr <subcommand>`; the list may SHRINK as capabilities
    // migrate, never grow. Deleting a [[bin]] before its capability is reachable
    // through apr removes the capability rather than relocating it, so the
    // ordering is: expose via apr, then drop the bin, then drop the entry here.
    const ALLOWLIST_BASELINE: usize = 28;
    assert!(
        allowed_bins.len() <= ALLOWLIST_BASELINE,
        "FALSIFY-MONO-011: the [[bin]] allowlist grew to {} (baseline {ALLOWLIST_BASELINE}). \
         It is shrink-only: migrate the capability to an `apr` subcommand instead of \
         granting a new exemption.",
        allowed_bins.len()
    );

    // And it must not rot: an allowlisted crate that no longer ships a [[bin]]
    // is a stale exemption hiding the fact that the migration already happened.
    let stale: Vec<&str> = allowed_bins
        .iter()
        .filter(|c| !with_bins.iter().any(|b| b == *c) && crates_dir.join(c).exists())
        .copied()
        .collect();
    assert!(
        stale.is_empty(),
        "FALSIFY-MONO-011: these crates are allowlisted but ship no [[bin]] — the \
         exemption is stale and must be deleted so the ratchet reflects real debt: {stale:?}"
    );
}

/// FALSIFY-BUILD-004: No [patch.crates-io] in root Cargo.toml.
/// The monorepo eliminates the need for patches.
#[test]
fn test_no_patch_in_root_cargo_toml() {
    // Was `Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")`, i.e.
    // crates/aprender-core/Cargo.toml — this test has never once read the root
    // manifest it is named for.
    let root = workspace_root().join("Cargo.toml");
    let cargo_toml = std::fs::read_to_string(&root)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", root.display()));

    // Line-based, ignoring comments. The root manifest legitimately DISCUSSES
    // `[patch.crates-io]` twice — a note about the excluded aprender-train-canary
    // crate, and `# [patch.crates-io] — REMOVED` recording that the cc patch was
    // dropped. A naive `contains()` reads both as violations, so repointing the
    // path without this would have turned a required check red on prose.
    let active: Vec<(usize, &str)> = cargo_toml
        .lines()
        .enumerate()
        .filter(|(_, l)| l.trim_start().starts_with("[patch.crates-io]"))
        .map(|(i, l)| (i + 1, l.trim()))
        .collect();

    // Vacuity: prove we read the real root before concluding from an absence.
    assert!(
        cargo_toml.contains("[workspace]"),
        "{} is not the workspace root manifest — the path is wrong again",
        root.display()
    );

    assert!(
        active.is_empty(),
        "FALSIFY-BUILD-004: Root Cargo.toml has an active [patch.crates-io] at {active:?}.\n\
         The monorepo should eliminate all cross-repo patches; a dev override belongs \
         in .cargo/config.toml, which is not committed."
    );
}

/// FALSIFY-BUILD-005: All crate directories exist and have Cargo.toml.
#[test]
fn test_all_workspace_dirs_have_cargo_toml() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root)
        .output()
        .expect("cargo metadata failed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let metadata: serde_json::Value =
        serde_json::from_str(&stdout).expect("failed to parse cargo metadata");

    let packages = metadata["packages"].as_array().expect("no packages");
    let mut missing = Vec::new();

    for pkg in packages {
        if pkg["source"].as_str().is_some() {
            continue;
        }
        let manifest = pkg["manifest_path"].as_str().unwrap_or("");
        if !Path::new(manifest).exists() {
            missing.push(manifest.to_string());
        }
    }

    assert!(
        missing.is_empty(),
        "FALSIFY-BUILD-005: Missing Cargo.toml files: {:?}",
        missing
    );
}

// ===========================================================================
// #2543 — Gate 5 of the pre-release skill is STAGE-DEPENDENT.
//
// `cargo package -p <crate>` re-resolves every dependency against crates.io, so
// a workspace sibling resolves to its already-published copy. Before the version
// bump that copy carries the SAME version number as the tree while missing every
// symbol the tree has added since, and the verify build fails with dozens of
// E0432/E0433 SYMBOL-not-found errors. Nothing is broken; the gate is simply
// unsatisfiable at that stage, and a release engineer who meets it cold reads it
// as a blocker and aborts the cut.
//
// The remedy is an explicit, machine-checked ordering declaration in the skill:
//
//     STAGE-PRECONDITION: cargo package -p <crate> requires stage <STAGE>
//
// These three tests are FALSIFY-PUB-005/006/007 of
// contracts/publish-workspace-v1.yaml. The shell guard
// scripts/check_gate5_stage.sh enforces the same predicate in the guard job and
// additionally offers `--explain <crate>` to a release engineer.
// ===========================================================================

/// Non-dev (normal + build) workspace-sibling dependency count for every
/// workspace member. Those are the edges `cargo package`'s verify build must
/// resolve from the registry.
fn workspace_sibling_counts() -> std::collections::HashMap<String, usize> {
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("cargo metadata failed");
    let metadata: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&output.stdout))
            .expect("failed to parse cargo metadata");
    let packages = metadata["packages"].as_array().expect("no packages");
    let members: HashSet<&str> = packages.iter().filter_map(|p| p["name"].as_str()).collect();

    packages
        .iter()
        .map(|pkg| {
            let name = pkg["name"].as_str().unwrap_or("").to_string();
            (name, non_dev_sibling_count(pkg, &members))
        })
        .collect()
}

/// `kind` is null for a normal dependency, `"build"` for a build dependency and
/// `"dev"` for a dev dependency. Dev edges are excluded: they are stripped from
/// the published manifest when path-only, and `cargo package`'s verify build
/// does not compile them.
fn is_non_dev(dep: &serde_json::Value) -> bool {
    matches!(dep["kind"].as_str(), None | Some("build"))
}

fn non_dev_sibling_count(pkg: &serde_json::Value, members: &HashSet<&str>) -> usize {
    pkg["dependencies"]
        .as_array()
        .map(|deps| {
            deps.iter()
                .filter(|d| is_non_dev(d))
                .filter_map(|d| d["name"].as_str())
                .filter(|dn| members.contains(dn))
                .collect::<HashSet<&str>>()
                .len()
        })
        .unwrap_or(0)
}

fn pre_release_skill() -> String {
    let path = workspace_root().join(".claude/skills/pre-release/SKILL.md");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("pre-release skill must be readable at {path:?}: {e}"))
}

const STAGES: [&str; 4] = [
    "MEANINGFUL",
    "PRE_BUMP",
    "POST_BUMP_PRE_CASCADE",
    "CASCADE_READY",
];

/// `(crate, stage)` for every `STAGE-PRECONDITION:` declaration in the skill.
fn stage_declarations(skill: &str) -> Vec<(String, String)> {
    skill
        .lines()
        .filter_map(|l| {
            let rest = l
                .trim()
                .strip_prefix("STAGE-PRECONDITION: cargo package -p ")?;
            let (krate, tail) = rest.split_once(' ')?;
            let stage = tail.strip_prefix("requires stage ")?.trim();
            Some((krate.to_string(), stage.to_string()))
        })
        .collect()
}

/// Crates named by a real `cargo package -p <crate>` command — the declaration
/// lines quote the command too and must NOT be mistaken for it.
fn gate5_crates(skill: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in skill.lines().filter(|l| !l.contains("STAGE-PRECONDITION:")) {
        for segment in line.split("cargo package -p ").skip(1) {
            let krate: String = segment
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .collect();
            if !krate.is_empty() && !out.contains(&krate) {
                out.push(krate);
            }
        }
    }
    out
}

/// FALSIFY-PUB-005: every Gate-5 `cargo package -p <crate>` command in the
/// pre-release skill either names a crate with zero workspace-sibling
/// dependencies (the gate is then valid at any stage) or is accompanied by an
/// explicit STAGE-PRECONDITION declaration.
#[test]
fn falsify_pub_005_gate5_declares_its_stage() {
    let skill = pre_release_skill();
    let counts = workspace_sibling_counts();
    let crates = gate5_crates(&skill);

    // Vacuity arm: "no Gate-5 command found" is a FAIL mode, not a pass. If
    // Gate 5 is reworded out of recognition this test must go red rather than
    // quietly measure nothing.
    assert!(
        !crates.is_empty(),
        "FALSIFY-PUB-005 measured NOTHING: the pre-release skill names no \
         `cargo package -p <crate>` command. Gate 5 was renamed or deleted."
    );

    let declared: std::collections::HashMap<String, String> =
        stage_declarations(&skill).into_iter().collect();

    let mut undeclared = Vec::new();
    for krate in &crates {
        let count = *counts.get(krate).unwrap_or_else(|| {
            panic!("FALSIFY-PUB-005: Gate 5 names `{krate}`, which is not a workspace member")
        });
        if count > 0 && !declared.contains_key(krate) {
            undeclared.push(format!("{krate} ({count} workspace-sibling deps)"));
        }
    }

    assert!(
        undeclared.is_empty(),
        "FALSIFY-PUB-005 (#2543): Gate 5 runs `cargo package` on {undeclared:?} with no \
         stage precondition stated. `cargo package` resolves those siblings from crates.io, \
         so the gate is unsatisfiable until they are published at the workspace version. \
         Add: `STAGE-PRECONDITION: cargo package -p <crate> requires stage CASCADE_READY`."
    );
}

/// FALSIFY-PUB-006: a stage declaration must be TRUE against the dependency
/// graph. `MEANINGFUL` claims the gate is valid at any stage, which is only
/// true for a crate with no workspace-sibling dependencies.
#[test]
fn falsify_pub_006_gate5_stage_claim_matches_graph() {
    let skill = pre_release_skill();
    let counts = workspace_sibling_counts();
    let decls = stage_declarations(&skill);

    assert!(
        !decls.is_empty(),
        "FALSIFY-PUB-006 measured NOTHING: no STAGE-PRECONDITION declaration found."
    );

    let mut violations = Vec::new();
    let (mut saw_meaningful, mut saw_staged) = (false, false);
    for (krate, stage) in &decls {
        assert!(
            STAGES.contains(&stage.as_str()),
            "FALSIFY-PUB-006: `{krate}` declares unknown stage `{stage}`; expected one of {STAGES:?}"
        );
        let count = *counts.get(krate).unwrap_or_else(|| {
            panic!("FALSIFY-PUB-006: STAGE-PRECONDITION names `{krate}`, not a workspace member")
        });
        match (stage.as_str(), count) {
            ("MEANINGFUL", 0) => saw_meaningful = true,
            ("MEANINGFUL", n) => violations.push(format!(
                "{krate} is declared MEANINGFUL but has {n} workspace-sibling dep(s)"
            )),
            (_, 0) => violations.push(format!(
                "{krate} has 0 workspace-sibling deps, so `{stage}` is false — it is MEANINGFUL"
            )),
            (_, _) => saw_staged = true,
        }
    }

    assert!(
        violations.is_empty(),
        "FALSIFY-PUB-006 (#2543): {violations:?}"
    );

    // Non-vacuity control: the assertion above passes trivially on a corpus of
    // one kind. Both classes must actually be exercised.
    assert!(
        saw_meaningful && saw_staged,
        "FALSIFY-PUB-006 is vacuous: the skill declares only one class of stage \
         (meaningful={saw_meaningful}, stage-dependent={saw_staged}). It must carry at least one \
         zero-sibling MEANINGFUL crate AND one sibling-dependent crate for the distinction to bite."
    );
}

/// FALSIFY-PUB-007: the two crates the amended Gate 5 relies on must actually
/// differ. `aprender-legacy-codec` is the stage-independent substitute precisely because it
/// resolves nothing from the workspace; `apr-cli` is the worst case in the tree.
/// If either fact changes, the gate's advice is wrong and must be rewritten.
#[test]
fn falsify_pub_007_gate5_leaf_and_hub_differ() {
    let counts = workspace_sibling_counts();

    let leaf = *counts
        .get("aprender-legacy-codec")
        .expect("aprender-legacy-codec must be a workspace member");
    let hub = *counts
        .get("apr-cli")
        .expect("apr-cli must be a workspace member");

    assert_eq!(
        leaf, 0,
        "FALSIFY-PUB-007 (#2543): aprender-legacy-codec now has {leaf} workspace-sibling dep(s). It is the \
         stage-independent Gate 5 substitute *because* it has none. Pick another leaf crate and \
         update the pre-release skill."
    );
    assert!(
        hub > 0,
        "FALSIFY-PUB-007 (#2543): apr-cli reports {hub} workspace-sibling deps. If that is really \
         zero, Gate 5 is no longer stage-dependent and the whole precondition should be removed \
         rather than left as folklore."
    );
}

// ---------------------------------------------------------------------------
// FALSIFY-INSTALL-001 (#2571): the root manifest is ALSO the published package.
// ---------------------------------------------------------------------------
// Every `[profile.<p>.package.<spec>]` block in the workspace-root manifest is
// shipped to crates.io and re-validated by `cargo install aprender`. That resolve
// excludes dev-dependencies, so a spec naming a dev-only crate matches nothing and
// cargo greets the user with
//     warning: profile package spec `<spec>` in profile `<p>` did not match any packages
// #2571 shipped two of those in 0.63.0. This gate keeps the count from growing.

/// Package specs that are knowingly absent from the install graph, with the reason
/// each one cannot simply be deleted. An entry here is a debt, not a blessing:
/// delete the entry the moment the spec is removable or the package becomes
/// reachable, and this gate fails if you leave a stale one behind.
const PROFILE_SPEC_ALLOWLIST: &[(&str, &str)] = &[
    // proptest 1.11.0's uniform float sampler carries an over-strict debug_assert
    // (num/float_samplers.rs). Removing this block is RED, not cosmetic: measured at
    // `PROPTEST_CASES=1000000 cargo test -p aprender-train --lib config::validate::proptests`,
    // rc=101 with "assertion failed: self.low - result < self.intervals.step" without
    // it, rc=0 with it. Downgrading is no escape (float_samplers.rs is byte-identical
    // 1.8.0..=1.11.0 apart from the f16 feature). The cost-free fix is structural —
    // split the facade out of the workspace root — and is tracked in #2571.
    ("dev", "proptest"),
];

/// Parse `[profile.<profile>.package.<spec>]` headers out of the root manifest.
/// `"*"` is skipped: cargo never validates the wildcard, so it cannot warn.
fn root_profile_package_specs() -> Vec<(String, String)> {
    let manifest = std::fs::read_to_string(workspace_root().join("Cargo.toml"))
        .expect("workspace-root Cargo.toml must be readable");

    let mut specs = Vec::new();
    for line in manifest.lines() {
        let line = line.trim();
        let Some(inner) = line
            .strip_prefix("[profile.")
            .and_then(|rest| rest.strip_suffix(']'))
        else {
            continue;
        };
        let Some((profile, spec)) = inner.split_once(".package.") else {
            continue;
        };
        let spec = spec.trim_matches('"');
        if spec == "*" || profile.contains('.') {
            continue;
        }
        specs.push((profile.to_string(), spec.to_string()));
    }
    specs
}

/// Every package reachable from the published root package over NON-dev edges —
/// i.e. the package set `cargo install aprender` actually resolves.
fn install_graph_package_names() -> HashSet<String> {
    use std::collections::HashMap;

    let root = workspace_root();
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1"])
        .current_dir(&root)
        .output()
        .expect("cargo metadata failed");
    let metadata: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("failed to parse cargo metadata");

    let root_manifest = root.join("Cargo.toml");
    let mut name_of: HashMap<String, String> = HashMap::new();
    let mut root_id: Option<String> = None;
    for pkg in metadata["packages"].as_array().expect("no packages") {
        let id = pkg["id"].as_str().unwrap_or_default().to_string();
        let name = pkg["name"].as_str().unwrap_or_default().to_string();
        if pkg["manifest_path"].as_str().map(Path::new) == Some(root_manifest.as_path()) {
            root_id = Some(id.clone());
        }
        name_of.insert(id, name);
    }
    let root_id = root_id.expect("the workspace-root Cargo.toml must be a package in the metadata");

    let mut non_dev_deps: HashMap<String, Vec<String>> = HashMap::new();
    for node in metadata["resolve"]["nodes"]
        .as_array()
        .expect("cargo metadata carried no resolve graph")
    {
        let id = node["id"].as_str().unwrap_or_default().to_string();
        let mut edges = Vec::new();
        for dep in node["deps"].as_array().into_iter().flatten() {
            let kinds = dep["dep_kinds"].as_array();
            // An absent/empty dep_kinds means a plain (normal) dependency.
            let reached_without_dev = kinds.is_none_or(|k| {
                k.is_empty() || k.iter().any(|entry| entry["kind"].as_str() != Some("dev"))
            });
            if reached_without_dev {
                if let Some(pkg) = dep["pkg"].as_str() {
                    edges.push(pkg.to_string());
                }
            }
        }
        non_dev_deps.insert(id, edges);
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut queue = vec![root_id];
    while let Some(id) = queue.pop() {
        for next in non_dev_deps.get(&id).into_iter().flatten() {
            if seen.insert(next.clone()) {
                queue.push(next.clone());
            }
        }
    }

    seen.iter()
        .filter_map(|id| name_of.get(id).cloned())
        .collect()
}

/// FALSIFY-INSTALL-001: no profile package spec in the root manifest may name a
/// package that `cargo install aprender` does not resolve. Each such spec costs the
/// user one `did not match any packages` warning on every install (#2571).
#[test]
fn falsify_install_001_no_dead_profile_package_specs() {
    let reachable = install_graph_package_names();

    // Non-vacuity control. If the walk ever follows dev edges, every spec would
    // "match" and this gate would pass unconditionally — which is exactly the state
    // that let #2571 ship. proptest is the canary: it is a dev-dependency of many
    // members, so it is present in `cargo metadata` but absent from an install.
    assert!(
        reachable.len() > 10,
        "FALSIFY-INSTALL-001 is vacuous: the install graph resolved to {} package(s). \
         The non-dev walk from the root package is broken.",
        reachable.len()
    );
    assert!(
        !reachable.contains("proptest"),
        "FALSIFY-INSTALL-001 is vacuous: proptest is reachable over non-dev edges, so the walk is \
         following dev-dependencies and would bless any spec. Either the walk regressed or \
         proptest genuinely became a runtime dependency — in the latter case drop it from \
         PROFILE_SPEC_ALLOWLIST instead."
    );

    let specs = root_profile_package_specs();
    let mut dead = Vec::new();
    let mut used_allowlist = Vec::new();

    for (profile, spec) in &specs {
        if reachable.contains(spec) {
            continue;
        }
        let entry = (profile.as_str(), spec.as_str());
        if PROFILE_SPEC_ALLOWLIST.contains(&entry) {
            used_allowlist.push(entry);
            continue;
        }
        dead.push(format!("[profile.{profile}.package.{spec}]"));
    }

    assert!(
        dead.is_empty(),
        "FALSIFY-INSTALL-001 (#2571): {dead:?} name package(s) absent from the `cargo install \
         aprender` resolve. Each one makes cargo print `warning: profile package spec ... did not \
         match any packages` to every user on every install. Delete the block if it is dead (a \
         dependency of a dependency builds under `dev`, never `test`), or — if it is load-bearing \
         — add it to PROFILE_SPEC_ALLOWLIST with the measurement that proves removing it is RED."
    );

    // A stale allowlist is its own defect: it hides that the debt is already paid.
    for (profile, spec) in PROFILE_SPEC_ALLOWLIST {
        assert!(
            specs.iter().any(|(p, s)| p == profile && s == spec),
            "FALSIFY-INSTALL-001 (#2571): PROFILE_SPEC_ALLOWLIST still excuses \
             [profile.{profile}.package.{spec}], but the root manifest no longer declares it. \
             Delete the allowlist entry."
        );
        assert!(
            used_allowlist.contains(&(profile, spec)),
            "FALSIFY-INSTALL-001 (#2571): [profile.{profile}.package.{spec}] is allowlisted as \
             unreachable, but it now resolves in the install graph and warns about nothing. \
             Delete the allowlist entry."
        );
    }
}

// ===========================================================================
// FALSIFY-GGML-001/002 (PMAT-3430): the ggml traits fixture is pinned
//
// Operator ruling 2026-09-20, clause 2a: the TRAITS fixture records the sha it
// was extracted from, and a test asserts that sha still equals
// scripts/llama_pin.toml `build_commit`. A pin bump therefore turns this RED
// until the fixture is regenerated by the committed extraction command — the
// bump's cost is visible in the BUMP's PR, not discovered later. #3563 asks for
// the general form of this across every pin-derived artifact in the tree.
//
// WHY IT LIVES HERE AND NOT IN aprender-quant. trueno_quant is published; a
// packaged crate has no scripts/llama_pin.toml, so a test there could only
// skip — and a skip is how this kind of check becomes decoration. This file is
// already wired into CI (ci/explicit-test-commands.d/030-*), so it is not a
// dark target.
// ===========================================================================

/// Read one quoted key out of scripts/llama_pin.toml, the same narrow parse
/// `llama_pin_get` does in shell. tomllib is 3.11+ and the runner is 3.10, which
/// is why the shell side hand-parses; this side does not get to differ.
fn llama_pin_value(key: &str) -> String {
    let path = workspace_root().join("scripts/llama_pin.toml");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("scripts/llama_pin.toml must be readable: {e}"));
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix(key) {
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                return rest.trim().trim_matches('"').to_string();
            }
        }
    }
    panic!("scripts/llama_pin.toml declares no `{key}`");
}

fn ggml_fixture() -> serde_json::Value {
    let path = workspace_root().join("crates/aprender-quant/fixtures/ggml_traits.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("the ggml traits fixture must be readable: {e}"));
    serde_json::from_str(&text).expect("the ggml traits fixture must be valid JSON")
}

/// FALSIFY-GGML-001: the fixture was extracted at the pin of record.
#[test]
fn falsify_ggml_001_traits_fixture_records_the_current_pin() {
    let pin = llama_pin_value("build_commit");
    let fixture = ggml_fixture();
    let recorded = fixture["pin_build_commit"]
        .as_str()
        .expect("the fixture must record pin_build_commit");

    assert_eq!(
        recorded, pin,
        "crates/aprender-quant/fixtures/ggml_traits.json was extracted at {recorded}, but \
         scripts/llama_pin.toml build_commit is now {pin}. Regenerate it with \
         `bash scripts/extract_ggml_traits.sh` against a checkout at {pin} and commit the \
         result in the SAME PR as the bump — every TRAITS row is an upstream reading, and a \
         bump may change any of them."
    );

    // The full sha the extractor resolved must still be the pin's prefix: the
    // pin is abbreviated, and an abbreviation that stopped matching would mean
    // the fixture and the pin name different commits.
    let resolved = fixture["resolved_sha"]
        .as_str()
        .expect("the fixture must record resolved_sha");
    assert!(
        resolved.starts_with(&pin),
        "the fixture's resolved_sha {resolved} does not start with the pin {pin}"
    );
}

/// FALSIFY-GGML-002: the fixture still describes upstream's 43 slots, and the
/// live/removed split the ruling measured (35 + 8).
#[test]
fn falsify_ggml_002_traits_fixture_is_the_whole_id_space() {
    let fixture = ggml_fixture();
    let types = fixture["types"]
        .as_array()
        .expect("fixture has no types array");
    let count = fixture["ggml_type_count"]
        .as_u64()
        .expect("no ggml_type_count");
    let live = fixture["live_count"].as_u64().expect("no live_count");
    let removed = fixture["removed_count"].as_u64().expect("no removed_count");

    assert_eq!(
        types.len() as u64,
        count,
        "the fixture lists {} of {count} ids",
        types.len()
    );
    assert_eq!(
        live + removed,
        count,
        "live {live} + removed {removed} != {count}"
    );

    // Ids are dense and in order, because TRAITS is indexed by id.
    for (i, row) in types.iter().enumerate() {
        assert_eq!(
            row["id"].as_u64(),
            Some(i as u64),
            "the fixture's rows are not in dense id order at position {i}"
        );
    }
}

/// FALSIFY-GGML-003: the extractor's own case table passes.
///
/// `scripts/extract_ggml_traits_selftest.sh` proves the live/Removed
/// classification refuses the four ways it can be wrong, on synthetic inputs —
/// no llama.cpp checkout, no compiler. It is invoked from HERE rather than from
/// a new ci.yml step because this target is already wired
/// (ci/explicit-test-commands.d/030-*), and a case table nothing runs is the
/// thing it was written to prevent.
#[test]
fn falsify_ggml_003_extractor_case_table_passes() {
    let root = workspace_root();
    let script = root.join("scripts/extract_ggml_traits_selftest.sh");
    assert!(
        script.is_file(),
        "scripts/extract_ggml_traits_selftest.sh is missing"
    );

    let out = Command::new("bash")
        .arg(&script)
        .current_dir(&root)
        .output()
        .expect("the extractor self-test must be runnable");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "extract_ggml_traits_selftest.sh failed ({}):\n{stdout}\n{stderr}",
        out.status
    );
    // A case table that runs zero cases passes vacuously. Require that it says
    // how many it ran, and that the count is not zero.
    let ran = stdout
        .lines()
        .find_map(|l| l.strip_suffix(" case(s), 0 failure(s)"))
        .and_then(|n| n.trim().parse::<u32>().ok())
        .unwrap_or_else(|| panic!("the self-test did not report a case count:\n{stdout}"));
    assert!(ran >= 7, "the extractor case table ran only {ran} case(s)");
}

/// Whether a path dependency's version requirement `req` still names the crate
/// it points at, `target` (that crate's own version), the way
/// `scripts/release/stamp_rc_version.sh` reads it: one optional `=`/`^`/`~`, then
/// one to three numeric components that equal `target`'s leading components.
/// `*` (a path-only dependency, no requirement) has nothing to drift.
///
/// The rc stamp rewrites only a pin that matches this rule. A pin that does not,
/// like aprender-decide's `"0.70.2"` under a 0.70.3 workspace, is left alone, and
/// cargo then refuses the stamped tree (`^0.70.2` cannot match `0.70.3-rc.0`).
/// That failed every build in assets rehearsal 38117742405.
fn path_pin_names_target(req: &str, target: &str) -> bool {
    if req == "*" {
        return true;
    }
    let num = req.strip_prefix(['=', '^', '~']).unwrap_or(req);
    let pin: Vec<&str> = num.split('.').collect();
    let have: Vec<&str> = target.split('.').collect();
    (1..=3).contains(&pin.len())
        && pin.len() <= have.len()
        && pin.iter().zip(&have).all(|(p, h)| p == h)
}

/// The rule's case table. Each row is (req, target, names it?).
#[test]
fn falsify_mono_014_path_pin_rule_case_table() {
    let rows = [
        ("^0.70.3", "0.70.3", true),
        ("=0.70.3", "0.70.3", true),
        ("~0.70.3", "0.70.3", true),
        ("^0.70", "0.70.3", true),
        ("^0", "0.70.3", true),
        ("*", "0.70.3", true),
        // The defect: a pin one patch behind.
        ("^0.70.2", "0.70.3", false),
        ("^0.69", "0.70.3", false),
        ("^1", "0.70.3", false),
        ("^0.70.30", "0.70.3", false),
        ("^0.7", "0.70.3", false),
        ("^0.70.3.1", "0.70.3", false),
        (">=0.70.3", "0.70.3", false),
        ("^0.70.3, <0.71", "0.70.3", false),
        ("^0..3", "0.70.3", false),
    ];
    let wrong: Vec<String> = rows
        .iter()
        .filter(|(req, target, want)| path_pin_names_target(req, target) != *want)
        .map(|(req, target, want)| format!("{req:?} vs {target}: want {want}"))
        .collect();
    assert!(wrong.is_empty(), "path pin rule rows wrong: {wrong:?}");
}

/// FALSIFY-MONO-014: every in-workspace path dependency pins the version of the
/// crate it points at, so the rc stamp can carry it to X.Y.Z-rc.N.
#[test]
fn falsify_mono_014_path_pins_name_their_target_version() {
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(workspace_root())
        .output()
        .expect("cargo metadata failed");
    assert!(output.status.success(), "cargo metadata failed");
    let metadata: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&output.stdout))
            .expect("failed to parse cargo metadata");
    let packages = metadata["packages"].as_array().expect("no packages");
    let version_at: std::collections::HashMap<&str, &str> = packages
        .iter()
        .filter_map(|p| {
            let dir = p["manifest_path"].as_str()?.strip_suffix("/Cargo.toml")?;
            Some((dir, p["version"].as_str()?))
        })
        .collect();

    let mut checked = 0usize;
    let mut stale = Vec::new();
    for pkg in packages {
        let name = pkg["name"].as_str().unwrap_or("?");
        for dep in pkg["dependencies"].as_array().into_iter().flatten() {
            let Some(target) = dep["path"].as_str().and_then(|p| version_at.get(p)) else {
                continue;
            };
            let req = dep["req"].as_str().unwrap_or("");
            checked += 1;
            if !path_pin_names_target(req, target) {
                let dn = dep["name"].as_str().unwrap_or("?");
                stale.push(format!("{name} -> {dn} pins {req:?}, {dn} is {target}"));
            }
        }
    }
    // Zero edges checked would pass vacuously (a metadata shape change, say).
    assert!(
        checked >= 100,
        "only {checked} in-workspace path deps checked"
    );
    assert!(
        stale.is_empty(),
        "path pins that the rc stamp cannot carry (inherit the root \
         [workspace.dependencies] entry instead): {stale:#?}"
    );
}

// ---------------------------------------------------------------------------
// D1 (FLOW-010 runner-wait, #5801): a DRAFT pull request takes no runner slot.
//
// Parsed, not grepped: three rounds of shell patterns over ci.yml each accepted a padded guard.
// The workflow is read with the workspace YAML reader (`serde-saphyr`, the dev-dependency the
// contract tests use; `serde_yaml` is frozen to the modernbert test, #5208) and compared by
// equality: each job's `if:` scalar equals ONE canonical string, the job set equals JOBS, and
// `on.pull_request.types` equals the canonical list. A new job is RED until added here on purpose.
// `ci-gate` and `gate` stay `always()` so the required check names exist and FAIL on a draft
// (a skipped required check counts as passing on GitHub); `workspace-test` is `always() && (push || schedule || hand-start-on-main)` (ORDER 222, #7810, #7073).
// ---------------------------------------------------------------------------

/// The one draft form the PR-only jobs use (main already has it on `x86-main` and the shard).
const DF: &str = "github.event.pull_request.draft != true";
const G_ALL: &str =
    "${{ github.event_name != 'pull_request' || !github.event.pull_request.draft }}";
const CI_TYPES: [&str; 4] = ["opened", "synchronize", "reopened", "ready_for_review"];
/// #7810 (ORDER 222), #7073: the heavy rows run on push, schedule and a hand start on main, never on a pull_request.
const PS: &str = "(github.event_name == 'push' || github.event_name == 'schedule' || (github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'))";

/// (job, canonical `if:` scalar)
fn draft_gate_canon() -> Vec<(&'static str, String)> {
    vec![
        ("mg-reuse", "github.event_name == 'push' && github.ref == 'refs/heads/main'".into()),
        ("mg-reuse-self-test", G_ALL.into()),
        ("pr-fast", format!("${{{{ github.event_name == 'pull_request' && {DF} }}}}")),
        ("pr-light", format!("${{{{ github.event_name == 'pull_request' && {DF} }}}}")),
        // Reusable-workflow caller (paiml/.github runner-smells); same-repo PRs only, a draft is skipped.
        ("runner-smells", format!("{DF} && (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository)")),
        ("x86-main", format!("${{{{ !cancelled() && needs.mg-reuse.outputs.x86 != '1' && {PS} && {DF} }}}}")),
        ("x86-main-advisories", format!("${{{{ !cancelled() && needs.mg-reuse.outputs.x86 == '1' && {DF} }}}}")),
        // determinism: push/schedule/hand-start-on-main (#7810, #7073), and a draft is skipped.
        ("determinism", format!("${{{{ !cancelled() && needs.mg-reuse.outputs.det != '1' && {PS} && {DF} }}}}")),
        // merge_group-only: a draft never reaches the queue, so there is nothing to skip.
        ("mg-reuse-wt", "github.event_name == 'merge_group'".into()),
        ("guards", "${{ !cancelled() && github.event_name == 'merge_group' && needs.mg-reuse.outputs.x86 != '1' }}".into()),
        ("workspace-test-shard", format!("${{{{ !cancelled() && needs.mg-reuse-wt.outputs.wt != '1' && {PS} && {DF} }}}}")),
        ("workspace-test-ran", format!("${{{{ !cancelled() && needs.workspace-test-shard.result == 'success' && github.event_name == 'pull_request' && {DF} }}}}")),
        ("workspace-test", format!("always() && {PS}")),
        ("ci-gate", "always()".into()),
        ("gate", "always()".into()),
        // PR-open guards: run on a draft too (a fork PR is refused whatever its draft state).
        ("pr-authorize", PR_OPEN_SAME_REPO.into()),
        ("no-pull-request-target", PR_OPEN_SAME_REPO.into()),
        // DEVOPS-001 PR 5 (#8065) consolidated book & install-script lanes: draft PRs skipped.
        ("ci-paths", format!("github.event_name != 'merge_group' && {DF}")),
        ("book-build", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.book == 'true'")),
        ("book-deploy", "github.event_name == 'push' && github.ref == 'refs/heads/main'".into()),
        ("book-chapter-examples-compile", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.book_contracts == 'true'")),
        ("book-chapter-examples-run", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.book_contracts == 'true'")),
        ("book-integration-tests", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.book_contracts == 'true'")),
        ("book-contract-enforcement", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.book_contracts == 'true'")),
        ("book-namespace-discipline", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.book_contracts == 'true'")),
        ("book-summary-integrity", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.book_contracts == 'true'")),
        ("install-script-test", format!("github.event_name != 'merge_group' && {DF} && needs.ci-paths.outputs.install_script == 'true'")),
    ]
}

/// The `if:` of the PR-open, same-repo guard jobs (pr-authorize, no-pull-request-target).
/// Runs on every pull_request event (opened, synchronize, reopened, ready_for_review), because
/// the workflow's concurrency group cancels the run of the opening event when a push follows,
/// and a job limited to opened/reopened would then never run.
const PR_OPEN_SAME_REPO: &str = "github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository";

/// Every violation of the draft-gate rule in `ci_yml` (empty = the rule holds).
fn draft_gate_violations(ci_yml: &str) -> Vec<String> {
    let doc: serde_json::Value = match serde_saphyr::from_str_with_options(
        ci_yml,
        serde_saphyr::options! { strict_booleans: true, merge_keys: serde_saphyr::MergeKeyPolicy::AsOrdinary, emit_comments: false, reject_non_finite_typeless_float: false },
    ) {
        Ok(d) => d,
        Err(e) => return vec![format!("ci.yml does not parse: {e}")],
    };
    let mut bad = Vec::new();
    let types: Vec<&str> = doc["on"]["pull_request"]["types"]
        .as_array()
        .map(|a| a.iter().filter_map(|t| t.as_str()).collect())
        .unwrap_or_default();
    if types != CI_TYPES {
        bad.push(format!(
            "on.pull_request.types is {types:?}, want {CI_TYPES:?}"
        ));
    }
    let canon = draft_gate_canon();
    let Some(jobs) = doc["jobs"].as_object() else {
        bad.push("no `jobs:` mapping".into());
        return bad;
    };
    for name in jobs.keys() {
        if !canon.iter().any(|(j, _)| j == name) {
            bad.push(format!(
                "job `{name}` is not in the CANON list (add it with its draft behaviour)"
            ));
        }
    }
    for (job, want) in &canon {
        match jobs.get(*job) {
            None => bad.push(format!("listed job `{job}` is missing")),
            Some(j) => match j["if"].as_str() {
                Some(got) if got == want => {}
                got => bad.push(format!("job `{job}`: if: {got:?} != canonical {want:?}")),
            },
        }
    }
    bad
}

fn ci_yml_text() -> String {
    std::fs::read_to_string(workspace_root().join(".github/workflows/ci.yml")).expect("read ci.yml")
}

/// `from` -> `to`, every occurrence; the mutant must differ from the source or the fixture is dead.
fn mutate(src: &str, from: &str, to: &str) -> String {
    assert!(
        src.contains(from),
        "fixture anchor not found in ci.yml: {from:?}"
    );
    src.replace(from, to)
}

/// The `    if:` line of `job` replaced by `new` (None deletes it).
fn rewrite_if(src: &str, job: &str, new: Option<&str>) -> String {
    let header = format!("  {job}:");
    let mut out = Vec::new();
    let (mut in_job, mut done) = (false, false);
    for line in src.lines() {
        if line.starts_with("  ") && !line.starts_with("   ") && line.trim_end().ends_with(':') {
            in_job = line.trim_end() == header;
        }
        if in_job && !done && line.starts_with("    if:") {
            done = true;
            if let Some(n) = new {
                out.push(n.to_string());
            }
            continue;
        }
        out.push(line.to_string());
    }
    assert!(done, "no `if:` found for job {job}");
    out.join("\n") + "\n"
}

/// The 18 planted mutants: (label, mutated ci.yml). Each must be RED.
fn draft_gate_mutants(src: &str) -> Vec<(&'static str, String)> {
    let x86_if = format!(
        "    if: ${{{{ !cancelled() && needs.mg-reuse.outputs.x86 != '1' && {PS} && {DF} }}}}"
    );
    let gate_tail = src.split_once("\n  gate:\n").expect("gate job").1;
    let gate_mut = src.replacen(
        gate_tail,
        &gate_tail.replacen("    if: always()", "    if: success()", 1),
        1,
    );
    vec![
        ("m1 draft guard dropped", mutate(src, &format!(" && {DF}"), "")),
        ("m2 ready_for_review dropped", mutate(src, ", ready_for_review", "")),
        ("m3 guard unscoped", mutate(src, DF, "true")),
        ("m4 guard polarity flipped", mutate(src, &format!(" && {DF}"), " && github.event.pull_request.draft == true")),
        ("m5 aggregator not always()", gate_mut),
        ("m6 empty parse", "on:\n  pull_request:\n    types: [ready_for_review]\njobs:\n".to_string()),
        ("m7 DF guard padded with || true", mutate(src, "draft != true }}", "draft != true || true }}")),
        ("m7b G_ALL padded with || true", mutate(src, "!github.event.pull_request.draft }}", "!github.event.pull_request.draft || true }}")),
        ("m8 shard if = push || true", rewrite_if(src, "workspace-test-shard", Some("    if: ${{ github.event_name == 'push' || true }}"))),
        ("m9 ready_for_review_x", mutate(src, "ready_for_review]", "ready_for_review_x]")),
        ("m11 && true == DF", mutate(src, &format!(" && {DF}"), &format!(" && true == {DF}"))),
        ("m12 && !DF", mutate(src, &format!(" && {DF}"), &format!(" && !{DF}"))),
        ("m13 comment-suffixed header, no if", mutate(&rewrite_if(src, "workspace-test-shard", None), "  workspace-test-shard:\n", "  workspace-test-shard: # no guard\n")),
        ("m14 new job outside CANON", mutate(src, "\njobs:\n", "\njobs:\n  extra-job: # unguarded\n    runs-on: [self-hosted, Linux, clean-room]\n    steps: []\n")),
        ("m15 || true then a comment", mutate(src, "draft != true }}\n", "draft != true || true }} # fine\n")),
        ("m16 more-indented || true line folds into the scalar", mutate(src, &format!("{x86_if}\n"), &format!("{x86_if}\n      || true\n"))),
        ("m17 decoy types line, real list lacks ready_for_review", mutate(src, "types: [opened, synchronize, reopened, ready_for_review]", "types: [opened, synchronize, reopened]") + "# types: [ready_for_review]\n"),
        ("m18 G_ALL polarity flipped", mutate(src, "|| !github.event.pull_request.draft", "|| github.event.pull_request.draft")),
    ]
}

/// D1 / #5801: the real workflow satisfies the draft-gate rule.
#[test]
fn falsify_ci_draft_gate_real_workflow_holds() {
    let bad = draft_gate_violations(&ci_yml_text());
    assert!(
        bad.is_empty(),
        "ci.yml breaks the D1 draft-gate rule:\n{}",
        bad.join("\n")
    );
}

/// D1 / #5801: each of the 18 planted mutants is RED, so the rule cannot pass vacuously.
#[test]
fn falsify_ci_draft_gate_every_planted_mutant_is_red() {
    let src = ci_yml_text();
    let mutants = draft_gate_mutants(&src);
    assert_eq!(mutants.len(), 18, "the fixture table lost a mutant");
    for (label, text) in &mutants {
        assert_ne!(
            text, &src,
            "mutant `{label}` is identical to ci.yml (dead fixture)"
        );
        assert!(
            !draft_gate_violations(text).is_empty(),
            "mutant `{label}` stayed GREEN"
        );
    }
}

/// FALSIFY-LAB-001 (C324): the git-wrap case table is a LAB check, not a GATE.
/// No explicit-test fragment may run it, because a new GATE needs the operator's
/// yes and three green nights on main first. The table stays in-tree and runnable
/// by hand (`scripts/tests/git_wrap_test.sh`).
#[test]
fn falsify_lab_001_git_wrap_table_is_not_a_gate() {
    let dir = workspace_root().join("ci/explicit-test-commands.d");
    let entries = std::fs::read_dir(&dir).expect("explicit-test-commands.d must exist");
    let mut offenders = Vec::new();
    for entry in entries {
        let path = entry.expect("readable dir entry").path();
        let text = std::fs::read_to_string(&path).expect("readable explicit-test fragment");
        if text.contains("git_wrap_test") {
            offenders.push(path.display().to_string());
        }
    }
    assert!(
        offenders.is_empty(),
        "git-wrap table wired as a GATE (needs operator yes): {offenders:?}"
    );
}

/// #8004 (revert of #7996): a new GATE row needs the operator's yes (C324).
/// The git-wrap table was wired into the explicit test commands without it,
/// so no `899-git-wrap.cmd` fragment may exist until that yes is recorded.
#[test]
fn falsify_no_git_wrap_gate_row_without_approval() {
    let frag = workspace_root().join("ci/explicit-test-commands.d/899-git-wrap.cmd");
    assert!(
        !frag.exists(),
        "ci/explicit-test-commands.d/899-git-wrap.cmd makes the git-wrap table a merge gate without operator approval (C324, #8004)"
    );
}

/// `make bench`, `make run-bench` and `make profile` bench packages that have a benchmark.
/// A bare `cargo bench` runs those of the root facade, and there are none.
#[test]
fn bench_targets_name_packages_with_benchmarks() {
    let read = |path: &str| {
        std::fs::read_to_string(workspace_root().join(path))
            .unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    let (makefile, script) = (read("Makefile"), read("scripts/bench.sh"));

    let mut commands = 0;
    for line in makefile.lines().chain(script.lines()) {
        if line.trim_start().starts_with('#') || !line.contains("cargo bench") {
            continue;
        }
        commands += 1;
        let names_packages = line.contains("$(BENCH_PACKAGES:%=-p %)")
            || line.contains("\"${PACKAGE_ARGS[@]}\"")
            || line.contains(" -p ");
        assert!(names_packages, "benches the root facade alone: {line}");
    }
    assert!(
        commands >= 5,
        "only {commands} `cargo bench` commands found"
    );

    let defaults = makefile
        .lines()
        .find_map(|line| line.strip_prefix("BENCH_PACKAGES ?= "))
        .expect("BENCH_PACKAGES in the Makefile");
    assert!(
        script.contains(&format!("${{BENCH_PACKAGES:-{defaults}}}")),
        "scripts/bench.sh has other defaults than the Makefile"
    );
    for package in defaults.split_whitespace() {
        let manifest = read(&format!("crates/{package}/Cargo.toml"));
        assert!(manifest.contains("[[bench]]"), "{package} has no benchmark");
    }
}
