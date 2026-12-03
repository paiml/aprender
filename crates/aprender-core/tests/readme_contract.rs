//! Published-docs Contract Enforcement — README.md, docs/BEATS.md, CLAUDE.md
//!
//! Enforces: contracts/apr-docs-v1.yaml
//! FALSIFY-README-001..007 + 012..013 + FALSIFY-SVG-002/003
//! FALSIFY-DOCS-BEATS-001..003, FALSIFY-DOCS-CLAUDE-001
//!
//! These tests prevent our *published* claims from drifting away from the tree
//! and from `contracts/`. A doc claim nobody re-measures is a claim nobody can
//! trust — see the withdrawn 1.371x Ollama beat in docs/BEATS.md.
//!
//! WHY ALL THREE DOCS SHARE ONE TEST TARGET. `.github/workflows/ci.yml` runs
//! `--lib` across the workspace, and gates integration targets by *explicit name*:
//! one fragment file per command under `ci/explicit-test-commands.d/` (PMAT-3313;
//! it was one physical ci.yml line when this was written). A brand-new
//! `tests/*.rs` file therefore never runs until a fragment names it (547 of 573
//! integration targets in this repo were dark for exactly this reason).
//! `readme_contract` already has one, so the doc gates live here.

use std::path::Path;

fn workspace_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root (crates/aprender-core/../..) must resolve")
}

fn read_readme() -> String {
    std::fs::read_to_string(workspace_root().join("README.md"))
        .expect("README.md must exist at workspace root")
}

/// FALSIFY-README-001: README contains `cargo install aprender`
#[test]
fn test_readme_has_install_command() {
    let readme = read_readme();
    assert!(
        readme.contains("cargo install aprender"),
        "FALSIFY-README-001: README.md must contain 'cargo install aprender'"
    );
}

/// FALSIFY-README-002: README contains `apr run` example
#[test]
fn test_readme_has_apr_run_example() {
    let readme = read_readme();
    assert!(
        readme.contains("apr run"),
        "FALSIFY-README-002: README.md must contain 'apr run' usage example"
    );
}

/// FALSIFY-README-003: README does NOT reference `cargo install apr-cli`
#[test]
fn test_readme_no_apr_cli_install() {
    let readme = read_readme();
    assert!(
        !readme.contains("cargo install apr-cli"),
        "FALSIFY-README-003: README.md must not contain 'cargo install apr-cli'"
    );
}

/// FALSIFY-README-004: README does NOT reference old repos as installable
#[test]
fn test_readme_no_stale_install_refs() {
    let readme = read_readme();
    for old in &[
        "cargo install trueno",
        "cargo install realizar",
        "cargo install entrenar",
        "cargo install batuta",
    ] {
        assert!(
            !readme.contains(old),
            "FALSIFY-README-004: README.md must not contain '{old}'"
        );
    }
}

/// FALSIFY-README-005: the README's workspace-crate count matches CARGO.
///
/// PREVIOUSLY THIS GATE PROVED THE WRONG PROPOSITION. It counted directory
/// entries under `crates/` (82) and asserted the README contained `**82**`.
/// The README duly said "82 workspace crates" and the gate went green — while
/// `cargo metadata --no-deps` reports **78** packages. Four `crates/` entries
/// are `exclude`d in the root Cargo.toml (old workspace-root shells
/// aprender-viz-ttop / aprender-present / aprender-test, plus the dev-only
/// aprender-train-canary), and a fifth (aprender-contracts-staging) has no
/// Cargo.toml at all. A directory is not a workspace crate.
///
/// The old comment justified the choice as "not `cargo metadata`, which returns
/// MORE packages than directories" — the opposite of the truth.
///
/// Hand-rolled counting cannot be made to agree with cargo. Four methods, four
/// answers, measured 2026-07-27:
///     ls crates/                    -> 82   (directories, incl. a non-crate)
///     members + root                -> 84
///     members - exclude + root      -> 81
///     cargo metadata --no-deps      -> 78   <- the only authoritative one
/// So this asks cargo, via the $CARGO the harness already sets for us.
///
/// It also now asserts the SPECIFIC claims-table row rather than a bare
/// `**78**` occurring anywhere in the file: the old form would have been
/// satisfied by any unrelated bold number.
#[test]
fn test_readme_crate_count_matches_workspace() {
    let readme = read_readme();

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::process::Command::new(cargo)
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(workspace_root())
        .output()
        .expect("run cargo metadata");
    assert!(
        out.status.success(),
        "FALSIFY-README-005: `cargo metadata` failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = String::from_utf8_lossy(&out.stdout);

    // Count `"name":` keys inside the top-level "packages" array. --no-deps
    // means packages == workspace members exactly.
    let packages_start = json.find("\"packages\":").expect("metadata has packages");
    let crate_count = json[packages_start..].matches("\"manifest_path\":").count();
    assert!(
        crate_count > 1,
        "FALSIFY-README-005: parsed {crate_count} packages from cargo metadata — parser is wrong"
    );

    // G-11 (PMAT-1062): the README's counts are a RATCHET, not an equality. A row PR
    // that adds a crate may leave the README LAGGING (claimed < measured); it may never
    // OVERSTATE. The orchestrator docs commit regenerates the counts after each merge
    // and verifies them exactly with `scripts/check_readme_claims.sh --exact`.
    let claimed = number_before(&readme, "** workspace crates |")
        .expect("FALSIFY-README-005: README claims-table row `| Workspace crates | **N** workspace crates |` is missing");
    assert!(
        claimed <= crate_count,
        "FALSIFY-README-005: README claims {claimed} workspace crates but `cargo metadata --no-deps`\n\
         reports {crate_count} — the README may lag, never overstate. Note that `ls crates/` is NOT\n\
         the same number — some crates/ entries are `exclude`d in the root Cargo.toml and one has\n\
         no Cargo.toml at all. A directory is not a crate."
    );
}

/// The number immediately before `suffix` in `text` (digits only; markdown bold `**`
/// between the digits and the suffix is part of the suffix the caller passes).
fn number_before(text: &str, suffix: &str) -> Option<usize> {
    let idx = text.find(suffix)?;
    let digits: String = text[..idx]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.chars().rev().collect::<String>().parse().ok()
}

/// FALSIFY-README-007: Contract count in README matches `find contracts/ -name '*.yaml'`.
///
/// The "**M** provable contracts" claim was previously checked ONLY by
/// `scripts/check_readme_claims.sh`, which is executable but wired into NO
/// workflow (`grep -rn check_readme_claims .github/workflows` = 0 hits). So the
/// count drifted freely: README said **1331** while the tree held **1766**
/// (Fable rank-7, PMAT-DRIFT-GATES-001). This test rides the already-wired
/// `cargo test` job, so the claim can no longer drift without failing a PR.
/// Counts `*.yaml` recursively to match the canonical script method.
#[test]
fn test_readme_contract_count_matches_workspace() {
    let readme = read_readme();
    let contracts_dir = workspace_root().join("contracts");

    fn count_yaml(dir: &Path) -> usize {
        let mut n = 0;
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    n += count_yaml(&path);
                } else if path.extension().is_some_and(|ext| ext == "yaml") {
                    n += 1;
                }
            }
        }
        n
    }

    let contract_count = count_yaml(&contracts_dir);
    // G-11 (PMAT-1062): lag allowed, overstatement RED (see FALSIFY-README-005 above).
    // BSE-03 phase A (PMAT-1068): the number is DERIVED and sits inside the
    // generated CONTRACT_COUNT block, so the claim reads
    // `**<!-- CONTRACT_COUNT_START -->N<!-- CONTRACT_COUNT_END -->** provable contracts`.
    // Strip the markers before parsing; the universe below is the generator's
    // (`find contracts/ -name '*.yaml'`), unchanged.
    let readme = readme
        .replace("<!-- CONTRACT_COUNT_START -->", "")
        .replace("<!-- CONTRACT_COUNT_END -->", "");
    let claimed = number_before(&readme, "** provable contracts")
        .expect("FALSIFY-README-007: README lacks a `**M** provable contracts` claim");
    assert!(
        claimed <= contract_count,
        "FALSIFY-README-007: README claims {claimed} provable contracts but `find contracts/ -name '*.yaml'` \
         counts {contract_count} — the README may lag, never overstate; the orchestrator docs commit regenerates it"
    );
}

/// FALSIFY-SVG-002: Hero SVG is accessible
#[test]
fn test_hero_svg_accessible() {
    let svg = std::fs::read_to_string(workspace_root().join("docs/hero.svg"))
        .expect("docs/hero.svg must exist");
    assert!(
        svg.contains(r#"role="img""#),
        "FALSIFY-SVG-002: hero.svg missing role=img"
    );
    assert!(
        svg.contains("aria-label"),
        "FALSIFY-SVG-002: hero.svg missing aria-label"
    );
    assert!(
        svg.contains("<title>"),
        "FALSIFY-SVG-002: hero.svg missing <title>"
    );
}

/// FALSIFY-README-006: README cites upstream POC benchmark repos.
///
/// The Performance section must cite `candle-vs-apr` and
/// `ground-truth-apr-ludwig` so readers can reproduce the performance
/// claims. Hard-coded token/s numbers are NOT asserted here — those
/// drift with tuning runs and should be re-derived from the POC repos
/// at review time, not frozen into a regression test (which is how the
/// pre-rewrite version got stuck on 369.9/3,220 long after those numbers
/// stopped reflecting the best-known configuration).
#[test]
fn test_readme_has_framework_comparison() {
    let readme = read_readme();
    assert!(
        readme.contains("candle-vs-apr"),
        "README must cite paiml/candle-vs-apr for reproducible inference benchmarks"
    );
    assert!(
        readme.contains("ground-truth-apr-ludwig"),
        "README must cite paiml/ground-truth-apr-ludwig for reproducible training benchmarks"
    );
}

/// FALSIFY-SVG-003: Hero SVG is valid XML
#[test]
fn test_hero_svg_valid() {
    let svg_path = workspace_root().join("docs/hero.svg");
    let content = std::fs::read_to_string(&svg_path).expect("read hero.svg");
    // Basic XML validation — starts with <svg, ends with </svg>
    assert!(
        content.trim().starts_with("<svg"),
        "FALSIFY-SVG-003: not valid SVG"
    );
    assert!(
        content.trim().ends_with("</svg>"),
        "FALSIFY-SVG-003: not valid SVG"
    );
}

/// FALSIFY-README-CRATE-001: Every crate has README.md
#[test]
fn test_every_crate_has_readme() {
    let ws_root = workspace_root();
    let crates_dir = ws_root.join("crates");
    let mut missing = Vec::new();

    if let Ok(entries) = std::fs::read_dir(&crates_dir) {
        for entry in entries.flatten() {
            if !entry.path().join("Cargo.toml").exists() {
                continue; // Not a crate
            }
            if !entry.path().join("README.md").exists() {
                missing.push(entry.file_name().to_string_lossy().to_string());
            }
        }
    }

    assert!(
        missing.is_empty(),
        "FALSIFY-README-CRATE-001: Crates missing README.md: {:?}",
        missing
    );
}

/// FALSIFY-README-CRATE-002: Every README links to monorepo
#[test]
fn test_every_readme_links_monorepo() {
    let ws_root = workspace_root();
    let crates_dir = ws_root.join("crates");
    let mut no_link = Vec::new();

    if let Ok(entries) = std::fs::read_dir(&crates_dir) {
        for entry in entries.flatten() {
            let readme = entry.path().join("README.md");
            if !readme.exists() {
                continue;
            }
            let content = std::fs::read_to_string(&readme).unwrap_or_default();
            if !content.contains("paiml/aprender") {
                no_link.push(entry.file_name().to_string_lossy().to_string());
            }
        }
    }

    assert!(
        no_link.is_empty(),
        "FALSIFY-README-CRATE-002: READMEs without monorepo link: {:?}",
        no_link
    );
}

// ---------------------------------------------------------------------------
// docs/BEATS.md — the public scoreboard must match contracts/
// ---------------------------------------------------------------------------
//
// #2349 carve-out. docs/BEATS.md published "apr 1.371x faster than Ollama" as a
// WON headline beat with "gate >=1.10x" long after the claim was withdrawn. The
// contract had already been corrected to `beat_threshold: 0.9000` (a NO-COLLAPSE
// FLOOR) and the harness to `ENFORCED_THRESHOLD: f64 = 0.90`; only the
// scoreboard still said "win". Nothing failed, because nothing compared the two.

const OLLAMA_BEAT_CONTRACT: &str = "contracts/beat-ollama-decode-throughput-speed-v1.yaml";

fn read_doc(rel: &str) -> String {
    let path = workspace_root().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{rel} must be readable: {e}"))
}

/// Parse `beat_threshold:` out of a beat contract.
///
/// Deliberately reads the CONTRACT rather than a constant duplicated here — a
/// gate that hardcodes the number it is checking proves only that someone typed
/// the same digits twice.
fn contract_beat_threshold(yaml: &str) -> f64 {
    for line in yaml.lines() {
        if let Some(rest) = line.trim_start().strip_prefix("beat_threshold:") {
            let value = rest.split('#').next().unwrap_or("").trim();
            return value
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("beat_threshold {value:?} is not a number: {e}"));
        }
    }
    panic!("{OLLAMA_BEAT_CONTRACT} has no `beat_threshold:` key");
}

/// Every `<date> apr <tps> ollama <tps> <ratio>x` row recorded in the contract
/// description, as the literal strings a reader would look for.
fn contract_measurement_figures(yaml: &str) -> Vec<String> {
    let mut figures = Vec::new();
    for line in yaml.lines() {
        let t = line.trim();
        if !t.starts_with("20") || !t.contains(" apr ") || !t.contains(" ollama ") {
            continue;
        }
        // 2026-06-15  apr 412.3  ollama 300.7  1.371x  <note...>
        let fields: Vec<&str> = t.split_whitespace().collect();
        if fields.len() < 6 {
            continue;
        }
        figures.push(fields[2].to_string()); // apr tok/s
        figures.push(fields[4].to_string()); // ollama tok/s
        figures.push(fields[5].trim_end_matches('x').to_string()); // ratio
    }
    figures
}

/// FALSIFY-DOCS-BEATS-001: docs/BEATS.md states the Ollama gate exactly as the
/// contract carries it, and never restates the withdrawn 1.10x gate as live.
#[test]
fn test_beats_md_ollama_gate_matches_contract() {
    let beats = read_doc("docs/BEATS.md");
    let threshold = contract_beat_threshold(&read_doc(OLLAMA_BEAT_CONTRACT));

    let rendered = format!("beat_threshold: {threshold:.4}");
    assert!(
        beats.contains(&rendered),
        "FALSIFY-DOCS-BEATS-001: docs/BEATS.md must publish the Ollama gate as the \
         contract carries it (`{rendered}`, from {OLLAMA_BEAT_CONTRACT}). The scoreboard \
         is public; a gate figure it invents is a false claim about what CI enforces."
    );

    // The withdrawn gate, in the exact forms BEATS.md used to publish it.
    const WITHDRAWN_GATE_PHRASES: [&str; 3] = [
        "gate \u{2265}1.10\u{d7}",     // "gate ≥1.10×"
        "\u{2265} ollama \u{d7} 1.10", // "≥ ollama × 1.10"
        "ollama median x 1.10",
    ];
    let restated: Vec<&str> = WITHDRAWN_GATE_PHRASES
        .into_iter()
        .filter(|p| beats.contains(p))
        .collect();
    assert!(
        restated.is_empty(),
        "FALSIFY-DOCS-BEATS-001: docs/BEATS.md restates the WITHDRAWN 1.10x Ollama gate as \
         live: {restated:?}. The contract enforces {threshold:.4}."
    );
}

/// FALSIFY-DOCS-BEATS-002: while the contract's threshold is a floor
/// (`beat_threshold < 1.0`), no Ollama-decode row in docs/BEATS.md may be marked
/// WON. A floor proves apr did not collapse; it cannot prove a win.
#[test]
fn test_beats_md_ollama_decode_is_not_marked_won_under_a_floor() {
    let beats = read_doc("docs/BEATS.md");
    let threshold = contract_beat_threshold(&read_doc(OLLAMA_BEAT_CONTRACT));

    assert!(
        threshold < 1.0,
        "FALSIFY-DOCS-BEATS-002: {OLLAMA_BEAT_CONTRACT} now carries \
         beat_threshold={threshold:.4} >= 1.0, i.e. it asserts a WIN again. That is a \
         scoreboard promotion, not a doc edit: re-measure, then update docs/BEATS.md and \
         this test together."
    );

    let mut won_rows: Vec<String> = Vec::new();
    for line in beats.lines() {
        let lower = line.to_lowercase();
        if lower.contains("ollama") && lower.contains("decode") && line.contains("**WON**") {
            won_rows.push(line.trim().chars().take(120).collect());
        }
    }
    assert!(
        won_rows.is_empty(),
        "FALSIFY-DOCS-BEATS-002: docs/BEATS.md marks an Ollama-decode row **WON** while the \
         contract gate is a no-collapse floor (beat_threshold={threshold:.4}). \
         Offending line(s): {won_rows:?}"
    );
}

/// FALSIFY-DOCS-BEATS-003: docs/BEATS.md publishes EVERY measurement the contract
/// records — including the ones that killed the claim.
///
/// This is the under-claiming guard. Deleting the retracted numbers would let the
/// scoreboard pass FALSIFY-DOCS-BEATS-001/002 while telling the reader less than
/// we know. A withdrawal has to cite what replaced the claim.
#[test]
fn test_beats_md_publishes_every_contract_measurement() {
    let beats = read_doc("docs/BEATS.md");
    let figures = contract_measurement_figures(&read_doc(OLLAMA_BEAT_CONTRACT));

    assert!(
        figures.len() >= 12,
        "FALSIFY-DOCS-BEATS-003: parsed only {} figures from {OLLAMA_BEAT_CONTRACT} — the \
         parser is wrong, or the contract's measurement table changed shape. Fix the parser \
         before trusting this gate.",
        figures.len()
    );

    let missing: Vec<&String> = figures.iter().filter(|f| !beats.contains(*f)).collect();
    assert!(
        missing.is_empty(),
        "FALSIFY-DOCS-BEATS-003: docs/BEATS.md omits measurement(s) the contract records: \
         {missing:?}. Under-claiming is a reporting failure too — publish the numbers that \
         replaced the withdrawn claim, do not just delete the claim."
    );
}

// ---------------------------------------------------------------------------
// CLAUDE.md / docs/BEATS.md — every path they cite must exist
// ---------------------------------------------------------------------------

/// FALSIFY-DOCS-CLAUDE-001: every repo-relative source path cited in CLAUDE.md
/// (and docs/BEATS.md, and docs/specifications/06x-release-schedule.md) resolves on disk.
///
/// CLAUDE.md advertised six pre-monorepo paths for months —
/// `realizar/src/inference_trace.rs`, `realizar/src/quantize/fused_gate_up.rs`,
/// `quantize/fused_gate_up.rs`, `src/format/layout_contract.rs`,
/// `src/format/converter/write.rs`, `src/format/converter/mod.rs` — none of which
/// have existed since APR-MONO moved everything under `crates/`. Nothing checked
/// them, so nothing complained.
///
/// Scope is deliberately narrow so the gate cannot cry wolf: a token counts only
/// if it sits inside backticks, contains `/`, carries no shell/glob
/// metacharacters, and ends in a source extension. A path that legitimately is
/// not in the tree (e.g. the gitignored `.cargo/config.toml`) is marked
/// `[gitignored]` on the same line — information the reader wants anyway.
const DOCS_WITH_PATHS: [&str; 3] = [
    "CLAUDE.md",
    "docs/BEATS.md",
    // PMAT-1097: the 06x release schedule cites the workflows, scripts and
    // contracts its rows act on; an owed (not yet existing) artifact is written
    // WITHOUT backticks there, so a backticked path is a claim this gate checks.
    "docs/specifications/06x-release-schedule.md",
];

/// Does this backticked token look like a repo-relative source path we can check?
fn looks_like_repo_path(token: &str) -> bool {
    const EXTENSIONS: [&str; 6] = [".rs", ".yaml", ".yml", ".toml", ".sh", ".md"];
    const SKIP_PREFIXES: [&str; 5] = ["http", "hf://", "~", "/", "target/"];
    const METACHARACTERS: [char; 12] = [' ', '*', '<', '>', '|', '(', ')', '[', ']', '{', '}', '?'];

    token.contains('/')
        && !token.contains("..")
        && !token.contains(METACHARACTERS)
        && !SKIP_PREFIXES.iter().any(|p| token.starts_with(p))
        && EXTENSIONS.iter().any(|e| token.ends_with(e))
}

/// Every `(1-based line, path)` a document cites, skipping lines that mark the
/// reference as historical (`DELETED`) or deliberately absent (`[gitignored]`).
fn cited_paths(doc: &str) -> Vec<(usize, String)> {
    read_doc(doc)
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.contains("DELETED") && !line.contains("[gitignored]"))
        // Odd-indexed `split('`')` fragments are the backticked spans.
        .flat_map(|(i, line)| {
            line.split('`')
                .skip(1)
                .step_by(2)
                .filter(|t| looks_like_repo_path(t))
                .map(move |t| (i + 1, t.to_string()))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn test_documented_paths_exist() {
    let ws_root = workspace_root();
    let cited: Vec<(&str, usize, String)> = DOCS_WITH_PATHS
        .iter()
        .flat_map(|doc| {
            cited_paths(doc)
                .into_iter()
                .map(move |(line, path)| (*doc, line, path))
        })
        .collect();

    assert!(
        cited.len() >= 20,
        "FALSIFY-DOCS-CLAUDE-001: only {} paths extracted from {DOCS_WITH_PATHS:?} — the \
         extractor stopped matching. A gate that checks nothing is worse than no gate.",
        cited.len()
    );

    let missing: Vec<String> = cited
        .iter()
        .filter(|(_, _, path)| !ws_root.join(path).exists())
        .map(|(doc, line, path)| format!("{doc}:{line}: {path}"))
        .collect();
    assert!(
        missing.is_empty(),
        "FALSIFY-DOCS-CLAUDE-001: documented path(s) do not exist: {missing:#?}\n\
         Fix the doc (APR-MONO moved everything under crates/), or mark a deliberately \
         absent path `[gitignored]` on the same line."
    );
}
// ============================================================================
// FALSIFY-DOCS-VALIDATE-SCORE-001 (#3935)

/// Every published surface that tells a user what `apr validate --quality`
/// scores. A file listed here must not describe the RETIRED 100-point
/// denominator anywhere in it.
const DOCS_DESCRIBING_VALIDATE_QUALITY: [&str; 9] = [
    "README.md",
    "book/src/cli-reference/apr-validate.md",
    "book/src/tools/apr-cli.md",
    "book/src/examples/apr-cli-commands.md",
    "docs/specifications/aprender-spec.md",
    "docs/specifications/components/cli.md",
    "docs/specifications/components/inspection.md",
    "docs/specifications/components/merge.md",
    // The flag's own help text, transcribed into the book above. It is listed
    // as a SOURCE file because the two must not drift apart again: the book
    // page is a copy of what this line makes clap print.
    "crates/apr-cli/src/commands_enum.rs",
];

/// Spellings of the retired denominator, as they were actually found in the
/// tree on 2026-09-23 — not a guess at what someone might write.
const RETIRED_SCORE_WORDINGS: [&str; 4] = ["100-point", "100-pt", "100 point", "/100 points"];

/// FALSIFY-DOCS-VALIDATE-SCORE-001: no published doc advertises the 100-point
/// denominator that #1870 (closing #1866) and #2394 finding 12 retired.
///
/// **The producer was guarded; the docs were not, and that is the whole
/// defect.** `apr validate --quality` stopped scoring out of 100 because the
/// report declares 26 checks of which 5 run on the `.apr` path — `✓ VALID
/// 3/100 points` put a green badge next to what reads as 3%, against a
/// denominator nothing was measured on. It now prints `SCORE: 80% of the
/// checks that ran`, and TWO tests hold that line
/// (`apr-cli/tests/cli_integration.rs::test_qa_016_validate_quality_score` and
/// `apr-cli/tests/command_coverage.rs::test_coverage_validate_quality_rich`,
/// both asserting `/100 points` is ABSENT from the output).
///
/// Neither reads a document, and neither reads `--help`. So the retired scale
/// survived in 13 places across 9 files — including the `--quality` help string
/// itself, the book page transcribing it, and README's `# 100-pt structural
/// audit`, which is what #3935 was filed about. The fix a guard has to prevent
/// re-acquiring is the DOCUMENTED claim, not the printed one.
///
/// ## Deliberately NOT in scope, because both are real
///
/// * `book/src/examples/apr-scoring.md` and `book/src/examples/model-zoo.md`
///   describe a DIFFERENT 100-point rubric — the six-dimension model scorer in
///   `crates/aprender-core/examples/apr_scoring.rs`, which has its own enforced
///   contract (`contracts/apr-page-examples-apr-scoring-v1.yaml`). Its 100
///   points are real and it is not `apr validate`.
/// * `docs/specifications/archive/**` is history and is left as written.
/// * `book/src/tools/apr-spec.md` is the APR spec's own checklist design text.
#[test]
fn test_no_doc_advertises_the_retired_100_point_validate_score() {
    let mut checked = 0usize;
    let mut violations: Vec<String> = Vec::new();

    for rel in DOCS_DESCRIBING_VALIDATE_QUALITY {
        let body = read_doc(rel);
        assert!(
            !body.trim().is_empty(),
            "FALSIFY-DOCS-VALIDATE-SCORE-001: {rel} is empty — a guard that reads \
             nothing cannot fail. Fix the path or drop it from the list."
        );
        checked += 1;

        for (i, line) in body.lines().enumerate() {
            for wording in RETIRED_SCORE_WORDINGS {
                if line.contains(wording) {
                    violations.push(format!("{rel}:{}: {}", i + 1, line.trim()));
                }
            }
        }
    }

    assert_eq!(
        checked,
        DOCS_DESCRIBING_VALIDATE_QUALITY.len(),
        "FALSIFY-DOCS-VALIDATE-SCORE-001: vacuity floor — only {checked} of {} listed \
         documents were read",
        DOCS_DESCRIBING_VALIDATE_QUALITY.len()
    );

    assert!(
        violations.is_empty(),
        "FALSIFY-DOCS-VALIDATE-SCORE-001: {} document line(s) still advertise the \
         retired 100-point score for `apr validate --quality`:\n{}\n\n\
         The command scores the checks that RAN (5 of 26 declared, on the .apr path). \
         Describe that, e.g. \"structural quality score over the checks that ran\". \
         If the line is about the SEPARATE `apr_scoring` example's 100-point rubric, \
         it does not belong in DOCS_DESCRIBING_VALIDATE_QUALITY.",
        violations.len(),
        violations.join("\n")
    );
}

/// PVL-001 EV-3 (PMAT-4081): every copy of the verification-ladder doc carries the block
/// generated from `ProofLevel`, and pairs no level with the wrong tool outside it.
///
/// Lives here, not in `aprender-contracts`'s lib tests, because it reads files outside that
/// crate, and the infra clean-room copies the tree with `tar --exclude=book`, which drops
/// the `book/` copy. A crate test that reads outside its crate fails there; this one runs
/// where the whole tree is (the `readme_contract` fragment in `ci/explicit-test-commands.d/`).
#[test]
fn ladder_doc_copies_carry_the_enum_block() {
    use provable_contracts::levels::{ladder_block, stale_level_pairings};
    const LADDER_COPIES: [&str; 3] = [
        "crates/aprender-contracts-staging/docs/specifications/sub/verification-ladder.md",
        "crates/aprender-contracts-staging/book/src/verification-ladder.md",
        "docs/specifications/aprender-contracts-staging/sub/verification-ladder.md",
    ];
    let root = workspace_root();
    let block = ladder_block();
    for path in LADDER_COPIES {
        let text = std::fs::read_to_string(root.join(path))
            .unwrap_or_else(|e| panic!("{path}: {e} (PVL-001 EV-3 reads all three copies)"));
        let stale = stale_level_pairings(&text);
        assert!(
            stale.is_empty(),
            "{path} still pairs a level with the wrong tool outside the generated block \
             (Kani is L3, Lean alone is L4):\n{}",
            stale.join("\n")
        );
        assert!(
            text.contains(&block),
            "{path} does not carry the block generated from ProofLevel. Replace its \
             proof-level table with:\n{block}"
        );
    }
}

/// Pull the integer in the README claims-table row whose text contains `needle`
/// (after stripping the generated-block markers and `**`).
fn claims_row_number(readme: &str, needle: &str) -> usize {
    let clean = readme
        .replace("<!-- CONTRACT_COUNT_START -->", "")
        .replace("<!-- CONTRACT_COUNT_END -->", "");
    let idx = clean
        .find(needle)
        .unwrap_or_else(|| panic!("README claims row `{needle}` missing"));
    let digits: String = clean[..idx]
        .trim_end()
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect();
    digits
        .chars()
        .rev()
        .collect::<String>()
        .parse()
        .unwrap_or_else(|_| panic!("no number before `{needle}`"))
}

fn count_md(rel: &str) -> usize {
    std::fs::read_dir(workspace_root().join(rel))
        .unwrap_or_else(|e| panic!("{rel}: {e}"))
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "md"))
        .count()
}

/// FALSIFY-README-012: the CLI-command and book-chapter rows EQUAL what the tree
/// holds (the contract count is gated by `scripts/check_readme_claims.sh`;
/// `contracts/census.json` is a stale release snapshot, #3569, so it is not used).
#[test]
fn test_readme_claims_table_equals_derived_counts() {
    let readme = read_readme();
    let root = workspace_root();

    let yaml = std::fs::read_to_string(root.join("contracts/apr-cli-commands-v1.yaml"))
        .expect("apr-cli-commands-v1.yaml");
    let section = yaml
        .split("\ncommands:\n")
        .nth(1)
        .and_then(|s| s.split("\nfalsification:").next())
        .expect("commands section");
    let cmds = section
        .lines()
        .filter(|l| l.starts_with("  - name:"))
        .count();
    assert_eq!(
        claims_row_number(&readme, "** CLI commands"),
        cmds,
        "FALSIFY-README-012: CLI commands row != commands registry"
    );

    assert_eq!(
        claims_row_number(&readme, "** chapters | `ls book/src/cli"),
        count_md("book/src/cli"),
        "FALSIFY-README-012: Book CLI chapters row != book/src/cli/*.md"
    );
}

/// `major.minor[.patch]` at the start of `s` (a missing patch reads as 0).
/// `None` when `s` does not start with a dotted version.
fn leading_version(s: &str) -> Option<(u32, u32, u32)> {
    let token: String = s
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let mut parts = token.split('.').filter(|p| !p.is_empty());
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
    Some((major, minor, patch))
}

/// The phrases that promise a future release. Each is followed by a version.
const PROMISE_PHRASES: [&str; 2] = ["planned for ", "lands in "];

/// Every `(line number, phrase, promised version)` in `text` whose promised
/// version is at or below `current`. A promise for a version that already
/// shipped is either kept (say so, with evidence) or broken (say so): it is
/// never still a promise.
fn overdue_promises(text: &str, current: (u32, u32, u32)) -> Vec<(usize, &'static str, String)> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        for phrase in PROMISE_PHRASES {
            for rest in line.split(phrase).skip(1) {
                let rest = rest.trim_start_matches('v');
                if let Some(v) = leading_version(rest) {
                    if v <= current {
                        out.push((i + 1, phrase, format!("{}.{}.{}", v.0, v.1, v.2)));
                    }
                }
            }
        }
    }
    out
}

/// The workspace version, read from `[workspace.package]` in the root
/// `Cargo.toml` (never a typed constant: the guard must move with the release).
fn workspace_version() -> (u32, u32, u32) {
    let manifest =
        std::fs::read_to_string(workspace_root().join("Cargo.toml")).expect("Cargo.toml");
    let raw = manifest
        .lines()
        .skip_while(|l| !l.starts_with("[workspace.package]"))
        .skip(1)
        .take_while(|l| !l.starts_with('['))
        .find_map(|l| l.strip_prefix("version = \""))
        .expect("[workspace.package] version");
    let v = leading_version(raw).expect("workspace version is major.minor.patch");
    assert!(v > (0, 0, 0), "workspace version parsed as 0.0.0");
    v
}

/// FALSIFY-README-013 (detector): planted promises. A detector never shown
/// capable of failing is not evidence, so every form the README has used is
/// planted here, next to the forms that must NOT fire.
#[test]
fn test_overdue_promise_detector_fires_on_planted_promises() {
    let cur = (0, 75, 0);
    let hits = |s: &str| overdue_promises(s, cur).len();

    // Overdue: at or below the current version.
    assert_eq!(hits("not claimed; planned for 0.1.0 (#1)."), 1);
    assert_eq!(hits("> unbatched; planned for 0.70.1 (#4590).**"), 1);
    assert_eq!(hits("is [#3714](https://x/3714) and lands in 0.70.0."), 1);
    assert_eq!(
        hits("planned for 0.75.0"),
        1,
        "the current version is overdue"
    );
    assert_eq!(hits("planned for 0.75"), 1, "a missing patch reads as .0");
    assert_eq!(
        hits("lands in v0.70.0"),
        1,
        "a `v` prefix is still a version"
    );
    assert_eq!(
        hits("planned for 0.70.1 and lands in 0.70.0"),
        2,
        "both on one line"
    );
    assert_eq!(hits("a\nb\nplanned for 0.2.0\n"), 1);
    assert_eq!(overdue_promises("a\nb\nplanned for 0.2.0\n", cur)[0].0, 3);

    // Not overdue, or not a promise.
    assert_eq!(hits("planned for 0.75.1"), 0, "a later patch is the future");
    assert_eq!(hits("planned for 0.76.0"), 0);
    assert_eq!(hits("planned for 1.0.0"), 0, "a later major is the future");
    assert_eq!(hits("lands in the next release"), 0, "no version named");
    assert_eq!(
        hits("closed 2026-10-31; shipped in 0.70.0"),
        0,
        "a fact, not a promise"
    );
    assert_eq!(hits(""), 0);

    // A major below the current one is overdue whatever its minor says.
    assert_eq!(overdue_promises("planned for 0.99.0", (1, 0, 0)).len(), 1);
}

/// FALSIFY-README-013: the README makes no promise ("planned for X", "lands in
/// X") for a version at or below the workspace version. A dated promise that
/// nobody re-reads is how "planned for 0.70.1" outlived five releases (#7435).
/// Zero promises is a pass: the README is not required to promise anything, and
/// the detector's ability to fire is proven by the planted test above.
#[test]
fn test_readme_has_no_overdue_release_promise() {
    let current = workspace_version();
    let overdue = overdue_promises(&read_readme(), current);
    assert!(
        overdue.is_empty(),
        "FALSIFY-README-013: README promises a release at or below the workspace version {}.{}.{}: {:?}",
        current.0,
        current.1,
        current.2,
        overdue
    );
}

/// Compiled witness for the README "## Library usage" snippet (F-FR-U00-010).
/// The mirror file is compiled into this test target, so the snippet is
/// type-checked here, and the test below calls `readme_library_snippet`, so its
/// runtime assertions run too.
#[allow(dead_code)]
mod readme_library_snippet_witness {
    include!("readme_snippets/library_usage.rs");
}

/// F-FR-U00-010: the README library snippet compiles and runs. The mirror file
/// must contain the README's `## Library usage` rust block as a run of whole,
/// identical lines (a raw substring match can pass inside a comment), and the
/// mirror's `readme_library_snippet` must then execute. A planted wrong module
/// path in the README (or in the witness) turns this RED.
#[test]
fn readme_library_usage_snippet_compiles() {
    let readme = read_readme();
    let heading = readme
        .find("\n## Library usage")
        .expect("README must have a '## Library usage' section");
    let after = &readme[heading..];
    let open = after
        .find("\n```rust\n")
        .expect("'## Library usage' must contain a ```rust block");
    let body_start = open + "\n```rust\n".len();
    let body_len = after[body_start..]
        .find("\n```\n")
        .expect("```rust block must be closed");
    let block = &after[body_start..body_start + body_len];
    let witness = include_str!("readme_snippets/library_usage.rs");
    let block_lines: Vec<&str> = block.lines().collect();
    let witness_lines: Vec<&str> = witness.lines().collect();
    let verbatim = !block_lines.is_empty()
        && witness_lines
            .windows(block_lines.len())
            .any(|run| run == block_lines.as_slice());
    assert!(
        verbatim,
        "F-FR-U00-010: README '## Library usage' rust block is not a run of whole lines in \
         the compiled witness (crates/aprender-core/tests/readme_snippets/library_usage.rs)"
    );
    // Run the snippet, not only compile it: its own assertions must hold.
    readme_library_snippet_witness::readme_library_snippet();
}

/// #7805: the release matrix and its known-issue blocks live in a linked doc,
/// not inline on the root README. The page links to the doc, and the doc exists.
#[test]
fn readme_release_matrix_moved_to_linked_doc() {
    let readme = read_readme();
    assert!(
        !readme.contains("RELEASE_MATRIX_START") && !readme.contains("### Verified this release"),
        "#7805: the root README must not inline the release matrix; move it to docs/release-matrix.md"
    );
    assert!(
        readme.contains("(docs/release-matrix.md)"),
        "#7805: the root README must link to docs/release-matrix.md"
    );
    assert!(
        workspace_root().join("docs/release-matrix.md").is_file(),
        "#7805: docs/release-matrix.md must exist"
    );
}
