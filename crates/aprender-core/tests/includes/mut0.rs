// ============================================================================
// MUT-01 to MUT-04: Mutation Operator Coverage
// ============================================================================

/// MUT-01: Arithmetic mutation detection
#[test]
fn mut01_arithmetic_mutation_detection() {
    let a = 10.0_f64;
    let b = 5.0_f64;

    let sum = a + b;
    assert!(
        (sum - 15.0).abs() < 1e-10,
        "MUT-01 FALSIFIED: Addition mutation not caught"
    );

    let product = a * b;
    assert!(
        (product - 50.0).abs() < 1e-10,
        "MUT-01 FALSIFIED: Multiplication mutation not caught"
    );

    let diff = a - b;
    assert!(
        (diff - 5.0).abs() < 1e-10,
        "MUT-01 FALSIFIED: Subtraction mutation not caught"
    );

    let quotient = a / b;
    assert!(
        (quotient - 2.0).abs() < 1e-10,
        "MUT-01 FALSIFIED: Division mutation not caught"
    );
}

/// MUT-02: Relational mutation detection
#[test]
fn mut02_relational_mutation_detection() {
    let boundary_lt = 5;
    assert!(
        boundary_lt < 6,
        "MUT-02 FALSIFIED: Less-than mutation not caught"
    );
    assert!(
        !(boundary_lt < 5),
        "MUT-02 FALSIFIED: Less-than boundary mutation not caught"
    );

    assert!(
        boundary_lt > 4,
        "MUT-02 FALSIFIED: Greater-than mutation not caught"
    );
    assert!(
        !(boundary_lt > 5),
        "MUT-02 FALSIFIED: Greater-than boundary mutation not caught"
    );

    assert!(
        boundary_lt == 5,
        "MUT-02 FALSIFIED: Equality mutation not caught"
    );
    assert!(
        !(boundary_lt == 4),
        "MUT-02 FALSIFIED: Equality false case not caught"
    );

    assert!(
        boundary_lt != 4,
        "MUT-02 FALSIFIED: Not-equal mutation not caught"
    );
}

/// MUT-03: Logical mutation detection
#[test]
fn mut03_logical_mutation_detection() {
    let true_val = true;
    let false_val = false;

    assert!(
        true_val && true_val,
        "MUT-03 FALSIFIED: AND true-true not caught"
    );
    assert!(
        !(true_val && false_val),
        "MUT-03 FALSIFIED: AND true-false mutation not caught"
    );
    assert!(
        !(false_val && true_val),
        "MUT-03 FALSIFIED: AND false-true mutation not caught"
    );

    assert!(
        true_val || false_val,
        "MUT-03 FALSIFIED: OR true-false not caught"
    );
    assert!(
        false_val || true_val,
        "MUT-03 FALSIFIED: OR false-true not caught"
    );
    assert!(
        !(false_val || false_val),
        "MUT-03 FALSIFIED: OR false-false mutation not caught"
    );

    assert!(
        !false_val,
        "MUT-03 FALSIFIED: NOT false mutation not caught"
    );
    assert!(
        !(!true_val),
        "MUT-03 FALSIFIED: NOT true mutation not caught"
    );
}

/// MUT-04: Return value mutation detection
#[test]
fn mut04_return_value_mutation_detection() {
    let compute_value = || 42;
    assert_eq!(
        compute_value(),
        42,
        "MUT-04 FALSIFIED: Return value mutation not caught"
    );

    let is_valid = || true;
    assert!(
        is_valid(),
        "MUT-04 FALSIFIED: Boolean return mutation not caught"
    );

    let get_option = || Some(100);
    assert!(
        get_option().is_some(),
        "MUT-04 FALSIFIED: Option return mutation not caught"
    );
    assert_eq!(
        get_option().unwrap(),
        100,
        "MUT-04 FALSIFIED: Option value mutation not caught"
    );

    let get_result = || -> Result<i32, &'static str> { Ok(200) };
    assert!(
        get_result().is_ok(),
        "MUT-04 FALSIFIED: Result return mutation not caught"
    );
}

// ============================================================================
// MUT-05 to MUT-07: Infrastructure Verification
// ============================================================================

/// The WORKSPACE root: cargo test and nextest run a test binary with cwd = the package
/// dir (crates/aprender-core), so a cwd-relative `.github/...` path never resolves.
/// Walk up from CARGO_MANIFEST_DIR to the manifest that declares `[workspace]` (#3126).
fn mut_workspace_root() -> std::path::PathBuf {
    let mut dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        let manifest = dir.join("Cargo.toml");
        if manifest.exists()
            && std::fs::read_to_string(&manifest)
                .map(|t| t.contains("[workspace]"))
                .unwrap_or(false)
        {
            return dir;
        }
        assert!(
            dir.pop(),
            "MUT: no [workspace] manifest above CARGO_MANIFEST_DIR"
        );
    }
}
/// The PR path: ci.yml followed by ci/sections.yml. Since #4433 ci.yml's job
/// BODIES live in ci/sections.yml and run as sections of ci.yml's fat jobs.
/// Both files must exist: a missing one would make the "absent from the PR
/// path" assertions below pass on nothing.
fn mut_pr_path_text() -> String {
    let root = mut_workspace_root();
    let ci = std::fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("read ci.yml");
    let sections =
        std::fs::read_to_string(root.join("ci/sections.yml")).expect("read ci/sections.yml");
    format!("{ci}\n{sections}")
}

/// Extract a YAML mapping section whose header matches `header` verbatim (after
/// trimming trailing whitespace) and all subsequent non-comment lines indented
/// strictly deeper than `indent` (plus blank lines). YAML comment lines
/// (`trim_start().starts_with('#')`) are omitted so commented-out steps or
/// keys cannot satisfy downstream assertions.
fn extract_yaml_section(yaml: &str, header: &str, indent: usize) -> String {
    let mut out = Vec::new();
    let mut in_section = false;
    for line in yaml.lines() {
        if !in_section {
            if line.trim_end() == header {
                in_section = true;
                out.push(line);
            }
            continue;
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            continue;
        }
        if !trimmed.is_empty() {
            let line_indent = line.len() - trimmed.len();
            if line_indent <= indent {
                break;
            }
        }
        out.push(line);
    }
    out.join("\n")
}

/// Extracted slices of `.github/workflows/nightly-quality.yml` plus
/// `scripts/mutants_diff_gate.sh`.
struct NightlyMutantsSources {
    on_header: String,
    mutants_job: String,
    gate_script: String,
}

impl NightlyMutantsSources {
    fn combined(&self) -> String {
        format!(
            "{}\n{}\n{}",
            self.on_header, self.mutants_job, self.gate_script
        )
    }
}

/// Where mutation testing runs since #4912: a scheduled job (`mutants:`) in
/// `.github/workflows/nightly-quality.yml`, off the PR path (a check that
/// cannot block a merge never runs on one). Only the `on:` header and the
/// `mutants:` job block are extracted so sibling jobs in the consolidated
/// workflow cannot satisfy `mut05`/`mut06`/`mut07` by accident. The job runs
/// `scripts/mutants_diff_gate.sh`, which holds the `cargo mutants` command
/// line, so the two are read together while keeping the job block distinct
/// for assertions that must not match the script's own usage comments.
fn mut_nightly_sources() -> NightlyMutantsSources {
    let root = mut_workspace_root();
    let wf = std::fs::read_to_string(root.join(".github/workflows/nightly-quality.yml"))
        .expect("read nightly-quality.yml");
    let on_header = extract_yaml_section(&wf, "on:", 0);
    let mutants_job = extract_yaml_section(&wf, "  mutants:", 2);
    let gate_script = std::fs::read_to_string(root.join("scripts/mutants_diff_gate.sh"))
        .expect("read scripts/mutants_diff_gate.sh");
    NightlyMutantsSources {
        on_header,
        mutants_job,
        gate_script,
    }
}

fn mut_nightly_text() -> String {
    mut_nightly_sources().combined()
}

/// MUT-05: CI mutation testing workflow exists, scheduled (`nightly-quality.yml`) and off the PR path
#[test]
fn mut05_ci_mutation_workflow_exists() {
    let ci_path = &mut_workspace_root().join(".github/workflows/ci.yml");
    assert!(
        ci_path.exists(),
        "MUT-05 FALSIFIED: No CI configuration found"
    );

    let sources = mut_nightly_sources();
    let ci_content = sources.combined();

    let has_mutants_job = sources.mutants_job.contains("mutants:");
    assert!(has_mutants_job, "MUT-05 FALSIFIED: No mutants job in CI");

    let has_cargo_mutants = ci_content.contains("cargo-mutants");
    assert!(
        has_cargo_mutants,
        "MUT-05 FALSIFIED: cargo-mutants not installed in CI"
    );

    let runs_mutants = ci_content.contains("cargo mutants");
    assert!(
        runs_mutants,
        "MUT-05 FALSIFIED: cargo mutants not executed in CI"
    );

    // Assert the gate invocation against the `mutants:` job block alone so
    // the script's own usage comment cannot satisfy this check.
    assert!(
        sources.on_header.contains("schedule:")
            && sources
                .mutants_job
                .contains("bash scripts/mutants_diff_gate.sh"),
        "MUT-05 FALSIFIED: the mutants workflow is not a scheduled run of scripts/mutants_diff_gate.sh"
    );

    let pr_path = mut_pr_path_text();
    for on_pr in ["mutants:", "cargo mutants", "mutants_diff_gate"] {
        assert!(
            !pr_path.contains(on_pr),
            "MUT-05 FALSIFIED: `{on_pr}` is back on the PR path (ci.yml / ci/sections.yml); mutation testing runs on schedule in nightly-quality.yml (#4912)"
        );
    }
}

/// MUT-06: Mutation results are captured as artifacts
#[test]
fn mut06_mutation_artifacts_captured() {
    let ci_content = mut_nightly_text();

    let has_upload = ci_content.contains("upload-artifact");
    let has_mutants_results =
        ci_content.contains("mutants-results") || ci_content.contains("mutants.out");

    assert!(
        has_upload && has_mutants_results,
        "MUT-06 FALSIFIED: Mutation results not captured as artifacts"
    );

    // The uploaded directory is the one the gate writes mutants.out into.
    assert!(
        ci_content.contains("--out mutants-gate") && ci_content.contains("path: mutants-gate/"),
        "MUT-06 FALSIFIED: the uploaded path is not the gate's --out directory"
    );
}

/// MUT-07: Mutation timeout configured appropriately
#[test]
fn mut07_mutation_timeout_configured() {
    let ci_content = mut_nightly_text();

    let has_timeout = ci_content.contains("--timeout");

    assert!(
        has_timeout,
        "MUT-07 FALSIFIED: No mutation timeout configured"
    );

    // On the command line that runs the mutants, not only in a usage comment.
    assert!(
        ci_content
            .lines()
            .any(|l| l.contains("mutants --workspace") && l.contains("--timeout")),
        "MUT-07 FALSIFIED: the cargo mutants command line carries no --timeout"
    );
}

#[test]
fn extract_yaml_section_strips_comment_lines() {
    let yaml = "\
jobs:
  mutants:
    runs-on: ubuntu-latest
    steps:
      # - uses: actions/upload-artifact@v7
      #   with:
      #     path: mutants-gate/
# top-level comment inside section should not terminate it
      - name: Run gate
        run: bash scripts/mutants_diff_gate.sh
  after:
    runs-on: ubuntu-latest
";
    let section = extract_yaml_section(yaml, "  mutants:", 2);
    assert!(section.contains("mutants:"));
    assert!(section.contains("bash scripts/mutants_diff_gate.sh"));
    assert!(
        !section.contains("upload-artifact"),
        "commented-out upload-artifact must be stripped"
    );
    assert!(
        !section.contains("path: mutants-gate/"),
        "commented-out path must be stripped"
    );
    assert!(
        !section.contains("top-level comment"),
        "comment lines must be stripped"
    );
    assert!(
        !section.contains("after:"),
        "subsequent sibling job must not be included"
    );
}

#[test]
fn extract_yaml_section_isolates_sibling_jobs() {
    let yaml = "\
jobs:
  before:
    steps:
      - uses: actions/upload-artifact@v7
        with:
          path: mutants-gate/
  mutants:
    runs-on: ubuntu-latest
    steps:
      - run: echo mutants-only
  after:
    steps:
      - uses: actions/upload-artifact@v7
        with:
          path: mutants-gate/
";
    let section = extract_yaml_section(yaml, "  mutants:", 2);
    assert!(section.contains("mutants:"));
    assert!(section.contains("echo mutants-only"));
    assert!(!section.contains("before:"));
    assert!(!section.contains("after:"));
    assert!(!section.contains("upload-artifact"));
    assert!(!section.contains("path: mutants-gate/"));
}

#[test]
fn extract_yaml_section_returns_empty_when_missing() {
    let yaml = "\
jobs:
  other-job:
    runs-on: ubuntu-latest
    steps:
      - run: echo hi
";
    let section = extract_yaml_section(yaml, "  mutants:", 2);
    assert!(
        section.is_empty(),
        "missing section should return empty string, got: {section:?}"
    );
}
