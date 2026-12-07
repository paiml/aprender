//! ORDER 146 / aprender#7781: red-first tests for the PR runner-label judge.
//!
//! Every fixture under `scripts/tests/runner-labels/` has an expected outcome (the same table as
//! `scripts/check-pr-runner-labels-test.sh`). The `agy*` fixtures are the blocking examples of the agy
//! review at 11dd39600f, one directory per example, YAML verbatim. Each was RED-first against the old awk
//! judge (git HEAD:scripts/check-pr-runner-labels.awk) and is GREEN against `pr_runner_labels`.

use provable_contracts::pr_runner_labels::{judge_dir, judge_text};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/tests/runner-labels")
        .join(name)
}

fn assert_red(name: &str) {
    match judge_dir(&fixture(name)) {
        Ok(n) => panic!("{name}: expected RED, judged {n} file(s) PASS"),
        Err(lines) => assert!(
            lines.iter().any(|l| l.starts_with("FAIL ")),
            "{name}: RED without a FAIL line: {lines:?}"
        ),
    }
}

fn assert_pass(name: &str) {
    if let Err(lines) = judge_dir(&fixture(name)) {
        panic!("{name}: expected PASS, got RED: {lines:#?}");
    }
}

/// (fixture directory, expected to pass). Mirrors scripts/check-pr-runner-labels-test.sh.
const FIXTURES: &[(&str, bool)] = &[
    ("good", true),
    ("bad-mixed", false),
    ("bad-list-on", false),
    ("bad-flowmap-on", false),
    ("bad-quoted-on", false),
    ("bad-single-quoted-on", false),
    ("bad-flow-next-line", false),
    ("bad-unparseable-on", false),
    ("bad-pull-request-target", false),
    ("bad-reusable", false),
    ("bad-reusable-unconditional", false),
    ("bad-release", false),
    ("bad-release-unnamed", false),
    ("bad-release-named-job-on-pr", false),
    ("bad-release-substring-cratepublish", false),
    ("bad-release-substring-codesign", false),
    ("bad-release-substring-prerelease-notes", false),
    ("bad-release-spaced-colon", false),
    ("bad-pushonly-or-draft", false),
    ("bad-pushonly-or-always", false),
    ("bad-pr-matrix-clean-room", false),
    ("bad-pr-matrix-clean-room-inline", false),
    ("bad-pr-matrix-clean-room-inline-multiline", false),
    ("bad-pr-matrix-clean-room-nextline-brace", false),
    ("bad-pr-matrix-clean-room-splitbrace", false),
    ("good-pushonly-or-schedule", true),
    ("bad-clean-room-case", false),
    ("bad-release-display-name", false),
    ("bad-release-named-job-callee-only", false),
    ("good-release-matrix-gpu", true),
    ("bad-release-matrix-spot", false),
    ("bad-release-matrix-expr-spot", false),
    ("bad-release-matrix-pool-key", false),
    ("bad-release-matrix-flowmap-row", false),
    ("bad-release-matrix-fallback-key", false),
    ("bad-release-matrix-flow-list-literal", false),
    ("bad-release-matrix-block-list-literal", false),
    ("bad-release-matrix-indirect", false),
    ("bad-release-matrix-indirect-step-with", false),
    ("bad-release-matrix-multiline-flow", false),
    ("bad-release-matrix-space-before-colon", false),
    ("bad-release-matrix-burst-uppercase", false),
    ("bad-release-matrix-quoted-key-space", false),
    ("bad-tags-block", false),
    ("bad-callee", false),
    ("bad-publish-named", false),
    ("bad-release-matrix-tier2-cuda", false),
    ("bad-release-matrix-ffmpeg-cuda", false),
    ("bad-release-matrix-spot-cuda-flow", false),
    ("bad-release-uses-delegate", false),
    ("bad-release-extra-generic-label", false),
    ("good-release-label", true),
    ("good-release-no-x64", true),
    ("bad-release-unknown-label", false),
    ("bad-agy10-matrix-expr-row", false),
    ("bad-agy10-matrix-case-dup-key", false),
    ("bad-agy10-tags-ignore", false),
    ("bad-agy10-reusable-workflow-run", false),
    ("bad-agy10-probe-release-name", false),
    ("bad-runner-labels-nondiscrim", false),
    ("good-runner-labels-tier2", true),
    ("good-dispatch-operator-label", true),
    ("bad-dispatch-operator-label-push", false),
];

/// Every fixture directory on disk is named by a harness: this table, an assert in this file, or the shell
/// harness. A directory no harness names is never run, so it is an orphan.
#[test]
fn every_fixture_directory_is_wired() {
    let rust = include_str!("pr_runner_labels.rs");
    let shell = include_str!("../../../scripts/check-pr-runner-labels-test.sh");
    let mut orphans = Vec::new();
    for entry in std::fs::read_dir(fixture("")).expect("fixture root") {
        let entry = entry.expect("fixture entry");
        if !entry.path().is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let quoted = format!("\"{name}\"");
        if !rust.contains(&quoted) && !shell.contains(&name) {
            orphans.push(name);
        }
    }
    orphans.sort();
    assert!(orphans.is_empty(), "fixture dirs never run: {orphans:?}");
}

#[test]
fn every_fixture_matches_its_expected_outcome() {
    let mut bad = Vec::new();
    for (name, want_pass) in FIXTURES {
        let got_pass = judge_dir(&fixture(name)).is_ok();
        if got_pass != *want_pass {
            bad.push(format!(
                "{name}: want pass={want_pass}, got pass={got_pass}"
            ));
        }
    }
    assert!(bad.is_empty(), "fixture mismatches:\n{}", bad.join("\n"));
}

#[test]
fn real_workflows_pass() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows");
    if let Err(lines) = judge_dir(&dir) {
        panic!("real workflows RED: {lines:#?}");
    }
}

#[test]
fn empty_directory_is_red_not_vacuous() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(
        judge_dir(dir.path()).is_err(),
        "a directory with no workflows must be RED"
    );
}

#[test]
fn unparseable_yaml_fails_closed() {
    assert!(!judge_text("ci.yml", "on: [pull_request\njobs: {").is_empty());
}

#[test]
fn missing_on_block_fails_closed() {
    let text = "jobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n";
    assert!(!judge_text("ci.yml", text).is_empty());
}

#[test]
fn unknown_trigger_fails_closed() {
    let text = "on: ${{ DYN }}\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n";
    assert!(!judge_text("ci.yml", text).is_empty());
}

// --- agy example 1: unstripped YAML comments on runs-on / if ---

#[test]
fn agy1_comment_after_runs_on_does_not_hide_clean_room() {
    // `runs-on: [...clean-room] # not intel` matched is_intel on the comment and exited 0.
    assert_red("agy1-comment-intel");
}

#[test]
fn agy1_comment_on_runs_on_with_block_list_still_judged() {
    // `runs-on: # comment` then a block list left the old judge reading no labels and exiting 0.
    assert_red("agy1-comment-blocklist");
}

#[test]
fn agy1_comment_in_if_does_not_make_job_push_only() {
    // `if: ... # unlike event_name == 'push'` matched the push-only test on the comment.
    assert_red("agy1-if-comment");
}

#[test]
fn agy1_comment_on_release_runs_on_is_clean() {
    // `runs-on: [...clean-room] # pinned release runner` failed the old clean-room test and exited 1.
    assert_pass("agy1-release-comment");
}

// --- agy example 2: `on:` scanning and inline tags ---

#[test]
fn agy2_branch_list_item_is_not_a_release_trigger() {
    // a `branches:` list item `- release` was read as a trigger, so every tier2 PR job went RED.
    assert_pass("agy2-branches-release");
}

#[test]
fn agy2_input_option_is_not_a_trigger() {
    // a workflow_call input option `- schedule` cleared callee_only and skipped the PR-path checks.
    assert_red("agy2-callee-schedule-option");
}

#[test]
fn agy2_inline_tags_release_on_tier2_is_red() {
    // `on: {push: {tags: ['v*']}}` must be detected as a tag/release trigger; the release job is off clean-room.
    assert_red("agy2-inline-tags-release");
}

#[test]
fn agy2_inline_tags_release_on_clean_room_is_green() {
    assert_pass("agy2-inline-tags-clean");
}

// --- agy example 3: case and quoting of the matrix and runs_on keys ---

#[test]
fn agy3_capitalised_labels_key_in_release_matrix_is_judged() {
    // `Labels:` beside a valid `labels:` row left jlab_bad at 0 and passed.
    assert_red("agy3-labels-caps");
}

#[test]
fn agy3_quoted_runs_on_key_in_reusable_caller_is_judged() {
    // `"runs_on" :` (quoted key, space before colon) left target empty and passed.
    assert_red("agy3-runsOn-quoted");
}

// --- agy example 4: Rust spot-judge bypasses, mirrored in the judge where they apply ---

#[test]
fn agy4_release_named_matrix_tier2_job_is_not_exempt() {
    assert_red("agy4-matrix-tier2-release");
}

#[test]
fn agy4_tier2_substring_in_matrix_key_does_not_exempt_clean_room() {
    assert_red("agy4-matrix-tier2-token");
}

#[test]
fn agy4_clean_room_label_is_case_insensitive() {
    assert_red("agy4-clean-uppercase");
}

#[test]
fn agy4_sequence_runs_on_with_matrix_expression_is_judged() {
    assert_red("agy4-seq-matrix-clean");
}

// --- agy round 6: a judge passes only on POSITIVE evidence. An empty outcome set is fail closed. ---
/// The judge must refuse `text` as `wf`, with a FAIL line.
fn judged_red(wf: &str, text: &str) -> Vec<String> {
    let lines = judge_text(wf, text);
    assert!(
        lines.iter().any(|l| l.starts_with("FAIL ")),
        "{wf}: expected RED, got {lines:#?}"
    );
    lines
}

#[test]
fn agy6_pull_request_falsy_expression_element_is_red() {
    // `"${{ '' }}"` names no runner on every path: the clean-room label beside it must not be waved through.
    let text = "on: pull_request\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room, \"${{ '' }}\"]\n    steps: []\n";
    judged_red("ci.yml", text);
}

#[test]
fn agy6_release_falsy_expression_element_is_red() {
    // a release job whose only path is falsy has no label set to check: an empty outcome set passed vacuously.
    let text = "on: release\njobs:\n  publish:\n    runs-on: [self-hosted, burst-x64, burst-public, \"${{ '' }}\"]\n    steps: []\n";
    judged_red("release.yml", text);
}

#[test]
fn agy6_release_falsy_scalar_expression_on_tag_push_is_red() {
    // a scalar runs-on that is falsy on every tag push names no runner: `all_clean` was left true over zero outcomes.
    let text = "on:\n  push:\n    tags: ['v*']\njobs:\n  publish:\n    runs-on: ${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}\n    steps: []\n";
    judged_red("release.yml", text);
}

#[test]
fn agy6_matrix_json_string_clean_room_is_red() {
    // `fromJSON(matrix.labels)` decodes the JSON string `"\u0063lean-room"` to clean-room; the judge read the escape literally.
    let text = "on: pull_request\njobs:\n  t:\n    strategy:\n      matrix:\n        labels: ['\"\\u0063lean-room\"']\n    runs-on: ${{ fromJSON(matrix.labels) }}\n    steps: []\n";
    judged_red("ci.yml", text);
}

// F5 (Opus sign FAIL, comment 7399232340): a runs-on falsy on every path yields no outcomes; the job must be
// refused, not counted clean. Mutation that turns this red: drop the `!any_outcome` refusal in `release_fails`.
#[test]
fn f5_release_job_with_no_outcomes_is_red() {
    let wf = "on:\n  push:\n    tags: ['v*']\njobs:\n  ship:\n    runs-on: ${{ false && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}\n    steps:\n      - run: echo hi\n";
    let out = judge_text("release.yml", wf);
    assert!(out.iter().any(|l| l.starts_with("FAIL ")), "{out:?}");
}

// --- agy round 9 (aprender#7781): the lane examples, each a fixture under scripts/tests/runner-labels. ---

/// The judge must refuse `name` with a shape refusal (the `job_shape` allowlist), not merely with some FAIL.
fn shape_red(name: &str) {
    match judge_dir(&fixture(name)) {
        Ok(n) => panic!("{name}: expected RED, judged {n} file(s) PASS"),
        Err(lines) => assert!(
            lines.iter().any(|l| l.contains("shape refused")),
            "{name}: expected a shape refusal: {lines:#?}"
        ),
    }
}

#[test]
fn agy9_workflow_call_release_job_is_judged_under_every_caller_event() {
    // the callee's github.event_name is the caller's event: `release` must be judged, not only `workflow_call`
    assert_red("bad-agy9-workflow-call-release-caller-event");
}

#[test]
fn agy9_workflow_call_publish_job_is_judged_under_a_push_caller() {
    assert_red("bad-agy9-workflow-call-push-caller");
}

#[test]
fn agy9_reusable_literal_on_a_workflow_call_push_path_is_red() {
    assert_red("bad-agy9-reusable-workflow-call-push");
}

#[test]
fn agy9_padded_json_clean_room_label_is_trimmed_and_judged() {
    assert_red("bad-agy9-pr-padded-clean-room");
}

#[test]
fn agy9_padded_matrix_row_clean_room_label_is_trimmed_and_judged() {
    assert_red("bad-agy9-pr-padded-matrix-row");
}

#[test]
fn agy9_blank_json_label_is_red() {
    assert_red("bad-agy9-pr-blank-json-label");
}

#[test]
fn agy9_uses_sequence_with_expression_element_is_shape_refused() {
    shape_red("bad-agy9-uses-sequence-expression");
}

#[test]
fn agy9_uses_empty_sequence_is_shape_refused() {
    shape_red("bad-agy9-uses-empty-sequence");
}

#[test]
fn agy9_uses_blank_string_is_shape_refused() {
    shape_red("bad-agy9-uses-blank-string");
}

// agy10 (aprender#7781, round 10): each lane example is a fixture, RED first.
#[test]
fn agy10_matrix_row_with_expression_is_red() {
    assert_red("bad-agy10-matrix-expr-row");
}

#[test]
fn agy10_case_variant_matrix_keys_are_red() {
    assert_red("bad-agy10-matrix-case-dup-key");
}

#[test]
fn agy10_tags_ignore_is_a_tag_trigger_and_release_is_red() {
    assert_red("bad-agy10-tags-ignore");
}

#[test]
fn agy10_reusable_literal_on_workflow_run_is_red() {
    assert_red("bad-agy10-reusable-workflow-run");
}

#[test]
fn agy10_mini_probe_release_words_after_expression_are_red() {
    assert_red("bad-agy10-probe-release-name");
}

#[test]
fn agy10_unlisted_event_is_undecided_not_clean_room() {
    use provable_contracts::pr_runner_labels::{runs_on_outcomes, ANY_OTHER_EVENT};
    let expr = "${{ github.event_name == 'unlisted-event' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') }}";
    let ro = serde_yaml::Value::String(expr.to_string());
    assert!(
        runs_on_outcomes(&ro, ANY_OTHER_EVENT, &Ok(None)).is_err(),
        "a literal no listed event names is undecided for the unlisted event"
    );
    assert!(
        runs_on_outcomes(&ro, "unlisted-event", &Ok(None)).is_err(),
        "the sentinel string itself is the same undecided event"
    );
}

// agy13 (aprender#7781, round 13): every label is judged AFTER decoding, never the raw text before it.
fn agy13_matrix(row: &str) -> String {
    format!(
        "on: push\njobs:\n  t:\n    runs-on: ${{{{ fromJSON(matrix.labels) }}}}\n    strategy:\n      matrix:\n        include:\n          - labels: '{row}'\n    steps: []\n"
    )
}

#[test]
fn agy13_json_escape_array_row_non_ascii_guard() {
    let wf = agy13_matrix(r#"["self-hosted","Linux","X64","cl\u00e9an"]"#);
    let errs = judge_text("x.yml", &wf);
    assert!(
        errs.iter()
            .any(|e| e.contains("non-ASCII") || e.contains("ASCII")),
        "a \\u-escaped non-ASCII label must be refused after decoding: {errs:?}"
    );
}

#[test]
fn agy13_scalar_that_splits_into_several_labels_is_red() {
    let wf = agy13_matrix("self-hosted burst-x64");
    let errs = judge_text("x.yml", &wf);
    assert!(
        !errs.is_empty(),
        "a scalar is exactly one label; whitespace splitting into two must be refused"
    );
}

#[test]
fn agy13_scalar_with_whitespace_in_quoted_label_is_red() {
    let wf = agy13_matrix(r#""burst x64""#);
    assert!(
        !judge_text("x.yml", &wf).is_empty(),
        "a quoted scalar label containing whitespace is one invalid label"
    );
}

// agy13: a workflow_call callee that is reached from a pull_request caller is judged with the caller's PR events,
// even when the callee itself triggers on push (the lib judge refused nothing here before this fix).
#[test]
fn agy13_callee_with_push_trigger_called_from_pr_is_red() {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(
        d.path().join("caller.yml"),
        "on: pull_request\njobs:\n  c:\n    uses: ./.github/workflows/callee.yml\n",
    )
    .unwrap();
    std::fs::write(
        d.path().join("callee.yml"),
        "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: ${{ fromJSON(matrix.labels) }}\n    strategy:\n      matrix:\n        include:\n          - labels: '[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]'\n    steps: []\n",
    )
    .unwrap();
    match judge_dir(d.path()) {
        Ok(n) => panic!(
            "a clean-room callee reached from a pull_request caller was accepted ({n} files)"
        ),
        Err(w) => assert!(
            w.iter().any(|x| x.contains("clean-room")),
            "refused for the wrong reason: {w:?}"
        ),
    }
}

// ORDER 146 round 14 (aprender#7781): the lane examples of the AGY14 review, red first. A PR event reaches a
// callee with the caller's event set, a local `uses:` names exactly ./.github/workflows/<file>, and a scalar or list
// element is exactly one label.
const CLEAN_TERNARY: &str = "${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}";

fn refused_dir(files: &[(&str, &str)]) -> Vec<String> {
    let d = tempfile::tempdir().expect("tempdir");
    for (n, t) in files {
        std::fs::write(d.path().join(n), t).expect("write");
    }
    match judge_dir(d.path()) {
        Ok(n) => panic!("accepted ({n} files): {files:?}"),
        Err(w) => w,
    }
}

#[test]
fn agy14_pull_request_target_caller_judges_callee_on_its_event() {
    let caller = "on: pull_request_target\njobs:\n  c:\n    uses: ./.github/workflows/callee.yml\n";
    let callee = format!(
        "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: {CLEAN_TERNARY}\n    steps: []\n"
    );
    let w = refused_dir(&[("caller.yml", caller), ("callee.yml", &callee)]);
    assert!(w.iter().any(|x| x.starts_with("FAIL callee.yml")), "{w:?}");
}

#[test]
fn agy14_pull_request_caller_judges_release_callee_as_pr_job() {
    let caller = "on: pull_request\njobs:\n  c:\n    uses: ./.github/workflows/callee.yml\n";
    let callee = "on: [workflow_call, release]\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";
    let w = refused_dir(&[("caller.yml", caller), ("callee.yml", callee)]);
    assert!(w.iter().any(|x| x.starts_with("FAIL callee.yml")), "{w:?}");
}

#[test]
fn agy14_workflow_call_with_no_caller_is_judged_on_every_pr_event() {
    let callee =
        format!("on: workflow_call\njobs:\n  t:\n    runs-on: {CLEAN_TERNARY}\n    steps: []\n");
    let w = refused_dir(&[("callee.yml", &callee)]);
    assert!(w.iter().any(|x| x.starts_with("FAIL callee.yml")), "{w:?}");
}

#[test]
fn agy14_dot_segment_local_uses_is_refused() {
    let caller = "on: pull_request\njobs:\n  c:\n    uses: ./.github/workflows/./callee.yml\n";
    let callee = "on: [workflow_call, push]\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";
    let w = refused_dir(&[("caller.yml", caller), ("callee.yml", callee)]);
    assert!(
        w.iter()
            .any(|x| x.contains("./.github/workflows/./callee.yml")),
        "{w:?}"
    );
}

#[test]
fn agy14_release_scalar_is_one_label_not_split_words() {
    let release = "on:\n  release:\n    types: [published]\njobs:\n  publish:\n    runs-on: \"self-hosted Linux X64 clean-room\"\n    steps: []\n";
    let w = refused_dir(&[("release.yml", release)]);
    assert!(w.iter().any(|x| x.starts_with("FAIL release.yml")), "{w:?}");
}

#[test]
fn agy14_pr_list_element_is_one_label_not_split_words() {
    let pr = "on: pull_request\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, clean-room, \"not intel\"]\n    steps: []\n";
    let w = refused_dir(&[("ci.yml", pr)]);
    assert!(w.iter().any(|x| x.starts_with("FAIL ci.yml")), "{w:?}");
}

// ORDER 146 round 15 (aprender#7781): the judge binary answers --version and --help (the snapshot records both).
#[test]
fn bin_answers_version_and_help_and_refuses_unknown_flags() {
    let bin = env!("CARGO_BIN_EXE_aprender-pr-runner-labels");
    for flag in ["--version", "-V", "--help", "-h"] {
        let out = std::process::Command::new(bin)
            .arg(flag)
            .output()
            .expect("run judge binary");
        assert!(out.status.success(), "{flag}: exit {:?}", out.status);
        assert!(!out.stdout.is_empty(), "{flag}: empty stdout");
    }
    let v = std::process::Command::new(bin)
        .arg("--version")
        .output()
        .expect("run judge binary");
    let line = String::from_utf8_lossy(&v.stdout).to_string();
    assert!(line.starts_with("aprender-pr-runner-labels "), "{line}");
    let bad = std::process::Command::new(bin)
        .arg("--nope")
        .output()
        .expect("run judge binary");
    assert_eq!(bad.status.code(), Some(2), "unknown flag must exit 2");
}

// ORDER 146 round 15 (aprender#7781), defect (c): release reach propagates to local callees, and being called
// from release does not disable the uncalled-workflow_call check (that check is keyed on PR reach).
const RELEASE_CALLER: &str = "on:\n  push:\n    tags: ['v*']\njobs:\n  ship:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n  c:\n    uses: ./.github/workflows/callee.yml\n    with:\n      runs_on: [self-hosted, Linux, X64, clean-room]\n";

#[test]
fn agy15_release_called_callee_keeps_the_uncalled_pr_check() {
    // callee.yml is called ONLY from release; on PR it is uncalled, so every PR event is judged. The clean-room
    // array with no intel is red on pull_request.
    let callee = "on: workflow_call\njobs:\n  j:\n    runs-on: [self-hosted, Linux, X64, clean-room]\n    steps: []\n";
    let w = refused_dir(&[("release.yml", RELEASE_CALLER), ("callee.yml", callee)]);
    assert!(
        w.iter()
            .any(|l| l.contains("callee.yml") && l.contains("clean-room")),
        "release-only caller disabled the uncalled PR check: {w:?}"
    );
}

#[test]
fn agy15_release_called_callee_is_judged_as_a_release_job() {
    // A job a release calls must run on the exact clean-room array; ubuntu-latest is red as a release job.
    let callee = "on: workflow_call\njobs:\n  j:\n    runs-on: ubuntu-latest\n    steps: []\n";
    let w = refused_dir(&[("release.yml", RELEASE_CALLER), ("callee.yml", callee)]);
    assert!(
        w.iter().any(|l| l.contains("callee.yml")),
        "release reach did not reach the callee: {w:?}"
    );
}

// ORDER 146 round 16 (aprender#7781), defect (B): release reach is per job. A release-named job in a file that is
// not a release file (here ci.yml's `publish`, on pull_request) makes its local callee release-reached, and release
// reach is transitive through local callees.
#[test]
fn agy16_release_named_job_in_a_pr_file_reaches_its_callee() {
    let ci = "on: pull_request\njobs:\n  publish:\n    uses: ./.github/workflows/callee.yml\n";
    let callee = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    let w = refused_dir(&[("ci.yml", ci), ("callee.yml", callee)]);
    assert!(w.iter().any(|x| x.starts_with("FAIL callee.yml")), "{w:?}");
}

#[test]
fn agy16_release_reach_is_transitive_through_local_callees() {
    let ci = "on: pull_request\njobs:\n  publish:\n    uses: ./.github/workflows/mid.yml\n";
    let mid = "on: workflow_call\njobs:\n  m:\n    uses: ./.github/workflows/leaf.yml\n";
    let leaf = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    let w = refused_dir(&[("ci.yml", ci), ("mid.yml", mid), ("leaf.yml", leaf)]);
    assert!(w.iter().any(|x| x.starts_with("FAIL leaf.yml")), "{w:?}");
}

// ORDER 146 round 16, defect (C): a delegating caller's with.runs_on is discriminated like any runs-on.
#[test]
fn agy16_delegated_with_runs_on_without_discriminating_label_is_red() {
    let caller = "on: pull_request\njobs:\n  c:\n    uses: ./.github/workflows/callee.yml\n    with:\n      runs_on: [self-hosted, Linux, X64]\n";
    let callee = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, tier2]\n    steps: []\n";
    let w = refused_dir(&[("ci.yml", caller), ("callee.yml", callee)]);
    assert!(
        w.iter()
            .any(|x| x.starts_with("FAIL ci.yml") && x.contains("discriminating")),
        "{w:?}"
    );
}

// ORDER 146 round 16, defect (C): an operator input satisfies discrimination only as a workflow_dispatch choice
// whose every option is a discriminating label. A choice with a non-discriminating option is red.
#[test]
fn agy16_dispatch_choice_with_non_discriminating_option_is_red() {
    let dispatch = "on:\n  workflow_dispatch:\n    inputs:\n      pool:\n        type: choice\n        options: [self-hosted, Linux]\njobs:\n  t:\n    runs-on: [self-hosted, \"${{ inputs.pool }}\"]\n    steps: []\n";
    let w = refused_dir(&[("dispatch.yml", dispatch)]);
    assert!(w.iter().any(|x| x.contains("dispatch.yml")), "{w:?}");
}

#[test]
fn agy16_dispatch_choice_with_only_discriminating_options_passes() {
    let dispatch = "on:\n  workflow_dispatch:\n    inputs:\n      pool:\n        type: choice\n        required: true\n        options: [clean-room, tier2]\njobs:\n  t:\n    runs-on: [self-hosted, \"${{ inputs.pool }}\"]\n    steps: []\n";
    let d = tempfile::tempdir().expect("tempdir");
    std::fs::write(d.path().join("dispatch.yml"), dispatch).expect("write");
    if let Err(w) = judge_dir(d.path()) {
        panic!("discriminating dispatch choice refused: {w:#?}");
    }
}

// ORDER 146 round 16, defect (E-class, fail closed): a workflow_call file with no known caller is judged as a
// release job and under every PR event by judge_text too (no reach supplied).
#[test]
fn agy16_judge_text_uncalled_workflow_call_is_release_and_pr_judged() {
    let callee = "on: workflow_call\njobs:\n  t:\n    runs-on: [self-hosted, Linux, X64, pr-x64]\n    steps: []\n";
    let w = judge_text("callee.yml", callee);
    assert!(
        !w.is_empty(),
        "uncalled workflow_call accepted by judge_text"
    );
}

// ORDER 146 round 17, item 2: a workflow_dispatch choice counts as discriminating only when it is required, or its
// default is one of its options and a discriminating label. Options fold ASCII-only, so KELVIN SIGN never reads as 'k'.
fn agy17_choice_file(choice: &str) -> String {
    format!(
        "on:\n  workflow_dispatch:\n    inputs:\n      pool:\n        type: choice\n{choice}jobs:\n  t:\n    runs-on: [self-hosted, \"${{{{ inputs.pool }}}}\"]\n    steps: []\n"
    )
}

#[test]
fn agy17_dispatch_unrequired_choice_without_discriminating_default_is_red() {
    let text = agy17_choice_file("        options: [clean-room, tier2]\n");
    let w = refused_dir(&[("dispatch.yml", &text)]);
    assert!(w.iter().any(|x| x.contains("dispatch.yml")), "{w:?}");
}

#[test]
fn agy17_dispatch_default_outside_the_options_is_red() {
    let text = agy17_choice_file("        options: [clean-room, tier2]\n        default: Linux\n");
    let w = refused_dir(&[("dispatch.yml", &text)]);
    assert!(w.iter().any(|x| x.contains("dispatch.yml")), "{w:?}");
}

#[test]
fn agy17_dispatch_default_that_is_a_discriminating_option_passes() {
    let text = agy17_choice_file("        options: [clean-room, tier2]\n        default: tier2\n");
    let d = tempfile::tempdir().expect("tempdir");
    std::fs::write(d.path().join("dispatch.yml"), text).expect("write");
    if let Err(w) = judge_dir(d.path()) {
        panic!("discriminating default refused: {w:#?}");
    }
}

#[test]
fn agy17_dispatch_non_ascii_option_folding_to_a_label_is_red() {
    // "\u{212A}focus" lower-cases to "kfocus" under Unicode folding; the judge folds ASCII only, so it is refused.
    let text = agy17_choice_file("        required: true\n        options: [\"\u{212A}focus\"]\n");
    let w = refused_dir(&[("dispatch.yml", &text)]);
    assert!(w.iter().any(|x| x.contains("dispatch.yml")), "{w:?}");
}

// ORDER 146 round 17, item 3: only a runs-on item that is exactly `${{ inputs.K }}` is an operator input. Any other
// expression that reads an input is evaluated like any other runs-on.
#[test]
fn agy17_selector_expression_with_discriminating_branches_passes() {
    let text = "on:\n  workflow_dispatch:\n    inputs:\n      use_gpu:\n        type: boolean\n        default: false\njobs:\n  t:\n    runs-on: ${{ inputs.use_gpu == 'true' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"cuda\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}\n    steps: []\n";
    let d = tempfile::tempdir().expect("tempdir");
    std::fs::write(d.path().join("selector.yml"), text).expect("write");
    if let Err(w) = judge_dir(d.path()) {
        panic!("discriminating selector refused: {w:#?}");
    }
}

#[test]
fn agy17_selector_expression_with_a_non_discriminating_branch_is_red() {
    let text = "on:\n  workflow_dispatch:\n    inputs:\n      use_gpu:\n        type: boolean\n        default: false\njobs:\n  t:\n    runs-on: ${{ inputs.use_gpu == 'true' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"cuda\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\"]') }}\n    steps: []\n";
    let w = refused_dir(&[("selector.yml", text)]);
    assert!(
        w.iter().any(|x| x.starts_with("FAIL selector.yml")
            && x.contains("names no discriminating label on")),
        "{w:?}"
    );
}

// ORDER 146 round 18, item 2: a required choice still needs its default, when given, to be a discriminating option.
#[test]
fn agy18_required_choice_with_non_discriminating_default_is_red() {
    let text = agy17_choice_file(
        "        required: true\n        options: [clean-room, tier2]\n        default: Linux\n",
    );
    let w = refused_dir(&[("dispatch.yml", &text)]);
    assert!(w.iter().any(|x| x.contains("dispatch.yml")), "{w:?}");
}

#[test]
fn agy18_required_choice_with_non_ascii_default_is_red() {
    // a default that does not fold to ASCII is never a discriminating option: it fails closed
    let text = agy17_choice_file(
        "        required: true\n        options: [clean-room, tier2]\n        default: \"\u{212A}ier2\"\n",
    );
    let w = refused_dir(&[("dispatch.yml", &text)]);
    assert!(w.iter().any(|x| x.contains("dispatch.yml")), "{w:?}");
}

// ORDER 146 round 19, item 1: the rows of the retired `scripts/check_runner_labels.sh --self-test` block, ported
// verbatim against the lib discrimination judge. `true` = the row must match (judged discriminating, PASS);
// `false` = the row must not match (judged non-discriminating, RED). A trailing `# comment` is never a label: the
// YAML parser drops it, so a label named only in a comment cannot satisfy the rule.
fn discrim_row_judged_pass(row: &str) -> bool {
    let text = format!("on: workflow_dispatch\njobs:\n  t:\n    {row}\n    steps: []\n");
    let d = tempfile::tempdir().expect("tempdir");
    std::fs::write(d.path().join("ci.yml"), text).expect("write");
    judge_dir(d.path()).is_ok()
}

#[test]
fn round19_discrim_self_test_rows_match_the_lib_judge() {
    const MATCH: &[&str] = &[
        "runs-on: [self-hosted, Linux, X64, clean-room]",
        "runs-on: [self-hosted, Linux, X64, mq]",
        "runs-on: [self-hosted, Linux, X64, mq]  # kfocus host",
        "runs-on: [self-hosted, Linux, X64, perf-solo]",
        "runs-on: [self-hosted, Linux, X64, pr-x64, aprender]",
        // tier2 is the dedicated tier-2 pool label; main's line grep never saw the 19 tier2 jobs, ruling usf-cop ORDER 146 r19
        "runs-on: [self-hosted, Linux, X64, tier2]",
        // R326b: gx10 drops generic clean-room; ARM64 CPU/build jobs opt into gx10 directly
        "runs-on: [self-hosted, Linux, ARM64, gx10, build, docker, ephemeral]",
    ];
    const NOMATCH: &[&str] = &[
        "runs-on: [self-hosted, Linux, X64, aprender]  # pr-x64",
        "runs-on: [self-hosted, Linux, X64]",
        "runs-on: [self-hosted, Linux, X64]  # kfocus, mq, clean-room",
        // burst-public is not in DISCRIM: no real-tree job needs it (burst-x64 alone discriminates the three ci.yml jobs)
        "runs-on: [self-hosted, Linux, X64, burst-public]",
    ];
    for row in MATCH {
        assert!(
            discrim_row_judged_pass(row),
            "want match, judged RED: {row}"
        );
    }
    for row in NOMATCH {
        assert!(
            !discrim_row_judged_pass(row),
            "want nomatch, judged PASS: {row}"
        );
    }
}
