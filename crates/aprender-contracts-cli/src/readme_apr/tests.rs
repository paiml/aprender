//! README-001 §3: golden fixture plus one planted defect per `comply` rule.

use super::*;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ont/readme-golden")
}

fn copy_into(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("mkdir");
    for e in std::fs::read_dir(from).expect("read fixture") {
        let e = e.expect("entry");
        // stored under inert names so no tree scanner reads the fixture as a real project
        let name = match e.file_name().to_string_lossy().as_ref() {
            "Cargo.toml.fixture" => "Cargo.toml".to_string(),
            "github" => ".github".to_string(),
            other => other.to_string(),
        };
        if e.path().is_dir() {
            copy_into(&e.path(), &to.join(name));
        } else {
            std::fs::copy(e.path(), to.join(name)).expect("copy");
        }
    }
}

fn golden() -> tempfile::TempDir {
    let d = tempfile::tempdir().expect("tempdir");
    copy_into(&fixture(), d.path());
    d
}

fn read(d: &Path, rel: &str) -> String {
    std::fs::read_to_string(d.join(rel)).expect("read")
}

fn write(d: &Path, rel: &str, text: &str) {
    std::fs::write(d.join(rel), text).expect("write");
}

fn edit(d: &Path, rel: &str, from: &str, to: &str) {
    let t = read(d, rel);
    assert!(t.contains(from), "{rel} lacks {from:?}:\n{t}");
    write(d, rel, &t.replacen(from, to, 1));
}

/// The golden tree, locked and rendered.
fn rendered() -> tempfile::TempDir {
    let d = golden();
    render(d.path(), Mode::Lock).expect("render");
    d
}

fn rules(d: &Path) -> Vec<&'static str> {
    comply(d)
        .expect("measured")
        .iter()
        .map(|v| v.rule)
        .collect()
}

#[test]
fn golden_render_matches_the_committed_bytes() {
    let d = golden();
    render(d.path(), Mode::Write).expect("render with the committed lock");
    for f in ["README.md", "docs/readme/crate.md"] {
        let want = std::fs::read_to_string(fixture().join(f)).expect("golden");
        assert_eq!(read(d.path(), f), want, "{f}");
    }
}

#[test]
fn golden_complies() {
    let d = golden();
    let v = comply(d.path()).expect("measured");
    assert!(v.is_empty(), "{v:?}");
    assert_eq!(run(&Action::Comply, d.path()).0, 0);
    assert_eq!(
        run(
            &Action::Render {
                check: true,
                lock: false
            },
            d.path()
        )
        .0,
        0
    );
}

#[test]
fn crate_md_is_the_readme_without_frontmatter() {
    let d = rendered();
    let all = read(d.path(), "README.md");
    let krate = read(d.path(), "docs/readme/crate.md");
    assert!(all.starts_with("---\n"));
    assert!(krate.starts_with("# gold\n"), "{krate}");
    assert!(all.ends_with(&krate));
}

#[test]
fn every_generator_derives_from_its_input() {
    let t = read(rendered().path(), "README.md");
    for want in [
        "contract_count: 1\n",
        "A golden fixture crate.",
        "actions/workflows/ci.yml/badge.svg",
        "img.shields.io/crates/v/gold.svg",
        "cargo install gold  # CPU build",
        "The `gold` commands:",
        "| `gold stamp` | Stamp a file with a very long description |",
        "```rust\nfn main() {}\n```",
        "Workspace crates:",
        "| `gold` | A golden fixture crate. |",
        "| `make build` | Build \\| all |",
        "```bash\ncargo test\nmake lint\n```",
        "<!-- CONTRACT_COUNT_START -->1<!-- CONTRACT_COUNT_END -->** provable contracts",
        "MIT. See [LICENSE](https://github.com/example/gold/blob/HEAD/LICENSE).",
    ] {
        assert!(t.contains(want), "missing {want:?} in:\n{t}");
    }
    assert!(
        !t.contains("make quiet"),
        "an uncommented target is not listed"
    );
}

/// True when a number stands directly before `noun` (`**3** commands`, `3 commands`).
fn states_count(text: &str, noun: &str) -> bool {
    text.match_indices(noun).any(|(i, _)| {
        text[..i]
            .trim_end_matches(' ')
            .trim_end_matches('*')
            .ends_with(|c: char| c.is_ascii_digit())
    })
}

#[test]
fn cli_help_block_states_no_count() {
    let t = read(rendered().path(), "README.md");
    assert!(t.contains("| `gold stamp` |"), "{t}");
    assert!(!states_count(&t, " commands"), "{t}");
}

#[test]
fn workspace_block_states_no_count() {
    let t = read(rendered().path(), "README.md");
    assert!(t.contains("| `gold` |"), "{t}");
    assert!(!states_count(&t, " workspace crates"), "{t}");
}

#[test]
fn plant_stale_readme() {
    let d = rendered();
    edit(d.path(), "README.md", "# gold", "# Gold");
    assert_eq!(rules(d.path()), vec!["stale-readme"]);
    assert_eq!(run(&Action::Comply, d.path()).0, 1);
    assert_eq!(
        run(
            &Action::Render {
                check: true,
                lock: false
            },
            d.path()
        )
        .0,
        1
    );
}

#[test]
fn plant_stale_crate_md() {
    let d = rendered();
    edit(d.path(), "docs/readme/crate.md", "# gold", "# Gold");
    assert_eq!(rules(d.path()), vec!["stale-crate-md"]);
}

#[test]
fn plant_unlocked_prose() {
    let d = rendered();
    edit(
        d.path(),
        "docs/readme/prose/01-what.md",
        "fixture",
        "sample",
    );
    assert!(rules(d.path()).contains(&"prose-unlocked"));
    let e = render(d.path(), Mode::Write).expect_err("render refuses");
    assert_eq!(e.code, 1);
    assert!(e.what.contains("01-what.md"), "{}", e.what);
    render(d.path(), Mode::Lock).expect("relock");
    assert!(rules(d.path()).is_empty());
}

#[test]
fn plant_banned_prose() {
    let mail = format!("Mail a.b{}example.org today.", '@');
    for bad in [
        "Blazing fast.",
        "A world-class tool.",
        "Ship it \u{1F680}",
        mail.as_str(),
        "Streaming lands by Q3 2027.",
    ] {
        let d = golden();
        edit(
            d.path(),
            "docs/readme/prose/02-contributing.md",
            "Open a pull request.",
            bad,
        );
        render(d.path(), Mode::Lock).expect("render");
        assert_eq!(rules(d.path()), vec!["prose-banned"], "{bad}");
    }
}

#[test]
fn plant_prose_over_the_word_cap() {
    let d = golden();
    edit(
        d.path(),
        "docs/readme/prose/02-contributing.md",
        "Open",
        &"word ".repeat(90),
    );
    render(d.path(), Mode::Lock).expect("render");
    assert_eq!(rules(d.path()), vec!["prose-words"]);
}

#[test]
fn plant_unrun_ci_command() {
    let d = rendered();
    edit(
        d.path(),
        "docs/readme/README.spec.yaml",
        "\"make lint\"",
        "\"make nope\"",
    );
    let v = comply(d.path()).expect("measured");
    assert_eq!(v.len(), 1, "{v:?}");
    assert_eq!(v[0].rule, "generator");
    assert!(v[0].what.contains("make nope"), "{}", v[0].what);
}

#[test]
fn plant_shape_violation_is_reported_with_the_other_violations() {
    let d = golden();
    edit(
        d.path(),
        "docs/readme/README.spec.yaml",
        "entrypoints: [src]",
        "entrypoints: [gone]",
    );
    edit(
        d.path(),
        "docs/readme/prose/02-contributing.md",
        "Open",
        "Blazing. Open",
    );
    render(d.path(), Mode::Lock).expect("render");
    let got = rules(d.path());
    assert!(got.contains(&"shape"), "{got:?}");
    assert!(
        got.contains(&"prose-banned"),
        "all violations at once: {got:?}"
    );
}

/// A help snapshot listing only `help` must refuse to render, not silently emit a
/// "lists 1 commands (0 excluding help)" table. Reverting the emptiness check in
/// `cli_help` (generators.rs) to run on the unfiltered verb list, before `help` is
/// stripped, turns this RED because that table would then render successfully.
#[test]
fn plant_help_snapshot_with_only_help_command() {
    let d = golden();
    write(
        d.path(),
        "docs/readme/help/gold.txt",
        "A tool.\n\nUsage: gold <COMMAND>\n\nCommands:\n  help     Print this message\n\nOptions:\n  -h, --help  Print help\n",
    );
    let e = render(d.path(), Mode::Lock).expect_err("render refuses");
    assert!(e.what.contains("besides `help`"), "{}", e.what);
}

#[test]
fn every_generator_error_is_listed_at_once() {
    let d = rendered();
    std::fs::remove_file(d.path().join("docs/readme/help/gold.txt")).expect("rm");
    std::fs::remove_file(d.path().join("Makefile")).expect("rm");
    let v = comply(d.path()).expect("measured");
    assert_eq!(
        v.iter().filter(|v| v.rule == "generator").count(),
        2,
        "{v:?}"
    );
}

#[test]
fn generator_inputs_that_are_wrong_are_refused_by_name() {
    for (from, to, want) in [
        ("field: title", "field: nope", "field"),
        ("workflows: [ci.yml]", "workflows: [no.yml]", "no.yml"),
        ("bin: gold", "bin: absent", "absent"),
        (
            "path: examples/hello.rs",
            "path: examples/none.rs",
            "none.rs",
        ),
        ("path: examples/hello.rs", "path: ../escape", "escape"),
        ("lang: rust", "region: NOPE", "NOPE"),
        (
            "generator: license, license_file: LICENSE",
            "generator: license, license_file: NOLIC",
            "NOLIC",
        ),
        (
            "select: [\"cargo test\", \"make lint\"]",
            "select: []",
            "select",
        ),
        (
            "generator: make-targets",
            "generator: make-targets, select: [ghost]",
            "ghost",
        ),
    ] {
        let d = rendered();
        edit(d.path(), "docs/readme/README.spec.yaml", from, to);
        let v = comply(d.path()).expect("measured");
        assert!(
            v.iter()
                .any(|v| v.rule == "generator" && v.what.contains(want)),
            "{to}: {v:?}"
        );
        assert_eq!(
            run(
                &Action::Render {
                    check: false,
                    lock: false
                },
                d.path()
            )
            .0,
            1
        );
    }
}

#[test]
fn a_region_block_carries_the_marked_bytes_of_the_named_file() {
    let d = golden();
    write(
        d.path(),
        "notes.md",
        "x\n<!-- M_START -->\nkept\n<!-- M_END -->\ny\n",
    );
    edit(
        d.path(),
        "docs/readme/README.spec.yaml",
        "path: examples/hello.rs, lang: rust",
        "path: notes.md, region: M",
    );
    render(d.path(), Mode::Lock).expect("render");
    assert!(read(d.path(), "README.md").contains("<!-- M_START -->\nkept\n<!-- M_END -->"));
}

#[test]
fn make_targets_select_keeps_the_named_ones() {
    let d = golden();
    edit(
        d.path(),
        "docs/readme/README.spec.yaml",
        "generator: make-targets",
        "generator: make-targets, select: [lint]",
    );
    render(d.path(), Mode::Lock).expect("render");
    let t = read(d.path(), "README.md");
    assert!(t.contains("| `make lint` |") && !t.contains("| `make build` |"));
}

#[test]
fn workspace_versions_are_printed_when_asked() {
    let d = golden();
    edit(
        d.path(),
        "docs/readme/README.spec.yaml",
        "generator: workspace-members",
        "generator: workspace-members, versions: true",
    );
    render(d.path(), Mode::Lock).expect("render");
    assert!(read(d.path(), "README.md").contains("| `gold` | 1.2.3 | A golden fixture crate. |"));
}

#[test]
fn a_contract_count_may_lag_but_never_overstate() {
    let d = rendered();
    write(d.path(), "contracts/extra-v1.yaml", "name: extra\n");
    assert!(
        rules(d.path()).is_empty(),
        "lag is the existing README ratchet's rule"
    );
    std::fs::remove_file(d.path().join("contracts/extra-v1.yaml")).expect("rm");
    edit(d.path(), "README.md", "START -->1<", "START -->9<");
    assert_eq!(rules(d.path()), vec!["stale-readme"]);
}

#[test]
fn no_spec_or_a_bad_spec_is_unmeasured() {
    let d = tempfile::tempdir().expect("tempdir");
    assert_eq!(run(&Action::Comply, d.path()).0, 2);
    assert_eq!(run(&Action::Score, d.path()).0, 2);
    let d = golden();
    edit(
        d.path(),
        "docs/readme/README.spec.yaml",
        "schema: 1",
        "schema: 9",
    );
    assert_eq!(run(&Action::Comply, d.path()).0, 2);
    let d = golden();
    edit(
        d.path(),
        "docs/readme/README.spec.yaml",
        "field: title",
        "feild: title",
    );
    assert_eq!(run(&Action::Comply, d.path()).0, 2);
    let d = golden();
    write(d.path(), "docs/readme/README.lock.json", "not json");
    assert_eq!(run(&Action::Comply, d.path()).0, 2);
}

#[test]
fn a_block_that_is_neither_derived_nor_prose_complete_is_unmeasured() {
    for (from, to) in [
        ("generator: license, ", ""),
        ("file: docs/readme/prose/01-what.md, ", ""),
        ("reviewed: \"2026-11-01\"", "reviewed: \"soon\""),
    ] {
        let d = golden();
        edit(d.path(), "docs/readme/README.spec.yaml", from, to);
        assert_eq!(run(&Action::Comply, d.path()).0, 2, "{from} -> {to}");
    }
}

#[test]
fn a_corpus_without_the_readme_shape_is_unmeasured() {
    let d = rendered();
    std::fs::remove_file(d.path().join("contracts/readme-root.yaml")).expect("rm");
    assert_eq!(run(&Action::Comply, d.path()).0, 2);
}

#[test]
fn score_weighs_derived_bytes_shape_and_prose_age() {
    let d = rendered();
    let day = day_number("2026-11-15").expect("date");
    let fresh = score(d.path(), day).expect("score");
    assert!(fresh.total >= 80 && fresh.total <= 100, "{fresh:?}");
    assert_eq!((fresh.shape, fresh.freshness), (30, 20));
    let old = score(d.path(), day + 400).expect("score");
    assert_eq!(old.freshness, 0);
    let mid = score(d.path(), day + 214).expect("score");
    assert!(mid.freshness > 0 && mid.freshness < 20, "{mid:?}");
    edit(d.path(), "README.md", "kind: library", "kind: nonsense");
    assert_eq!(score(d.path(), day).expect("score").shape, 0);
    let (code, out) = run(&Action::Score, d.path());
    assert_eq!(code, 0);
    assert!(out.contains("score"), "{out}");
}

#[test]
fn day_numbers_count_calendar_days() {
    assert_eq!(day_number("1970-01-01"), Some(0));
    assert_eq!(
        day_number("2024-03-01")
            .zip(day_number("2024-02-28"))
            .map(|(a, b)| a - b),
        Some(2)
    );
    for bad in [
        "",
        "2026-13-01",
        "2026-00-10",
        "2026-01-32",
        "x-y-z",
        "2026-01",
    ] {
        assert_eq!(day_number(bad), None, "{bad}");
    }
}

/// Golden plus one committed defect per rule: exactly that rule fires.
#[test]
fn each_committed_plant_fires_exactly_its_rule() {
    for rule in [
        "stale-readme",
        "stale-crate-md",
        "prose-unlocked",
        "prose-banned",
        "prose-words",
        "generator",
        "shape",
    ] {
        let d = golden();
        let plant = fixture().with_file_name(format!("readme-{rule}"));
        assert!(plant.is_dir(), "no plant for {rule}");
        copy_into(&plant, d.path());
        let mut got = rules(d.path());
        got.dedup();
        assert_eq!(got, vec![rule]);
    }
}
