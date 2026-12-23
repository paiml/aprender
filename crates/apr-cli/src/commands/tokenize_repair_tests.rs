use tempfile::TempDir;

use super::{run_apply, run_train};

const CHILD_ENV: &str = "APR_TOKENIZE_REPAIR_CHILD";
const CORPUS_ENV: &str = "APR_TOKENIZE_REPAIR_CORPUS";
const OUT_ENV: &str = "APR_TOKENIZE_REPAIR_OUT";
const BEGIN: &str = "<<<APR-TOK-SHORTFALL-BEGIN>>>";
const END: &str = "<<<APR-TOK-SHORTFALL-END>>>";
const TEST_PATH: &str = "commands::tokenize::tokenize_repair_tests::run_apply_and_run_train_report_shortfall_in_text_and_single_json_stdout";

#[test]
fn run_apply_refuses_vocab_size_below_floor_without_writing_files() {
    let dir = TempDir::new().expect("tempdir");
    let corpus = dir.path().join("chars.txt");
    std::fs::write(&corpus, "abcdefghijklmno\n").expect("write corpus");

    // BPE base floor is 260 (4 specials + 256 bytes); asking for 10 must refuse before writing.
    let out_bpe = dir.path().join("bpe_too_small");
    let err = run_apply(&corpus, 10, "bpe", &out_bpe, 0, false)
        .expect_err("BPE vocab_size below 260 must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("10") && msg.contains("260"),
        "error must name requested 10 and minimum 260: {msg}"
    );
    assert!(
        !out_bpe.exists(),
        "no output directory or files may be written on refusal"
    );

    // WordPiece base floor here is 5 specials + 15 chars (1 initial + 14 ##continuations) = 20.
    let out_wp = dir.path().join("wp_too_small");
    let err = run_apply(&corpus, 10, "wordpiece", &out_wp, 0, true)
        .expect_err("WordPiece vocab_size below base alphabet floor must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("10") && msg.contains("20"),
        "error must name requested 10 and minimum 20: {msg}"
    );
    assert!(
        !out_wp.exists(),
        "no output directory or files may be written on refusal"
    );
}

#[test]
fn run_train_refuses_vocab_size_below_floor_without_writing_files() {
    let dir = TempDir::new().expect("tempdir");
    let corpus = dir.path().join("train.jsonl");
    std::fs::write(&corpus, "{\"content\":\"hello world\"}\n").expect("write jsonl");

    let out = dir.path().join("train_too_small");
    let err = run_train(&corpus, 10, 2, &out, "nfc", true)
        .expect_err("run_train vocab_size below BPE floor must be refused");
    let msg = err.to_string();
    let expected_min = if cfg!(feature = "training") {
        "261"
    } else {
        "260"
    };
    assert!(
        msg.contains("10") && msg.contains(expected_min),
        "error must name requested 10 and minimum {expected_min}: {msg}"
    );
    assert!(
        !out.exists(),
        "no output directory or files may be written on refusal"
    );
}

#[test]
fn run_apply_and_run_train_tiny_vocab_size_name_true_minimum_floor() {
    let dir = TempDir::new().expect("tempdir");
    let text_corpus = dir.path().join("chars.txt");
    std::fs::write(&text_corpus, "abcdefghijklmno\n").expect("write corpus");
    let jsonl_corpus = dir.path().join("train.jsonl");
    std::fs::write(&jsonl_corpus, "{\"content\":\"abc\"}\n").expect("write jsonl");

    // Asking for 5 (< 10) must still name the real algorithm floor (260), not 10.
    let err = run_apply(&text_corpus, 5, "bpe", &dir.path().join("bpe_5"), 0, true)
        .expect_err("bpe vocab_size 5 must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("260"),
        "refusal for bpe --vocab-size 5 must name true minimum 260, not 10: {msg}"
    );

    // WordPiece base floor for 15 distinct chars is 20; asking for 5 must name 20, not 10.
    let err = run_apply(
        &text_corpus,
        5,
        "wordpiece",
        &dir.path().join("wp_5"),
        0,
        true,
    )
    .expect_err("wordpiece vocab_size 5 must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("20"),
        "refusal for wordpiece --vocab-size 5 must name true minimum 20, not 10: {msg}"
    );

    let expected_train_min = if cfg!(feature = "training") {
        "261"
    } else {
        "260"
    };
    let err = run_train(
        &jsonl_corpus,
        5,
        2,
        &dir.path().join("train_5"),
        "nfc",
        true,
    )
    .expect_err("train vocab_size 5 must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains(expected_train_min),
        "refusal for train --vocab-size 5 must name true minimum {expected_train_min}, not 10: {msg}"
    );
}

#[test]
fn run_apply_is_byte_identical_across_runs_for_all_algorithms() {
    let dir = TempDir::new().expect("tempdir");
    let corpus = dir.path().join("ties.txt");
    std::fs::write(
        &corpus,
        "ab cd ef gh ij kl mn op\nqr st uv wx yz 01 23 45\n67 89 alpha beta gamma delta\n",
    )
    .expect("write corpus");

    for (algorithm, vocab_size) in [("bpe", 272usize), ("wordpiece", 80), ("unigram", 20)] {
        let first_dir = dir.path().join(format!("{algorithm}_0"));
        run_apply(&corpus, vocab_size, algorithm, &first_dir, 0, true)
            .expect("initial apply succeeds");
        let first_vocab = std::fs::read(first_dir.join("vocab.json")).expect("read vocab");
        let first_merges = std::fs::read(first_dir.join("merges.txt")).expect("read merges");

        for run in 1..6 {
            let next_dir = dir.path().join(format!("{algorithm}_{run}"));
            run_apply(&corpus, vocab_size, algorithm, &next_dir, 0, true)
                .expect("repeat apply succeeds");
            assert_eq!(
                std::fs::read(next_dir.join("vocab.json")).expect("read vocab"),
                first_vocab,
                "{algorithm} vocab.json differed on run {run}"
            );
            assert_eq!(
                std::fs::read(next_dir.join("merges.txt")).expect("read merges"),
                first_merges,
                "{algorithm} merges.txt differed on run {run}"
            );
        }
    }
}

fn run_shortfall_child(
    mode: &str,
    corpus: &std::path::Path,
    out_dir: &std::path::Path,
) -> (String, String) {
    let exe = std::env::current_exe().expect("current test binary");
    let output = std::process::Command::new(exe)
        .args(["--exact", TEST_PATH, "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, mode)
        .env(CORPUS_ENV, corpus)
        .env(OUT_ENV, out_dir)
        .output()
        .expect("spawn child test binary");
    assert!(
        output.status.success(),
        "child ({mode}) failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let start = stdout
        .find(BEGIN)
        .map(|i| i + BEGIN.len())
        .unwrap_or_else(|| panic!("child ({mode}) missing BEGIN marker:\n{stdout}"));
    let end = stdout[start..]
        .find(END)
        .unwrap_or_else(|| panic!("child ({mode}) missing END marker:\n{stdout}"));
    (
        stdout[start..start + end].trim().to_string(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn execute_shortfall_child(mode: &str) {
    let corpus = std::path::PathBuf::from(std::env::var(CORPUS_ENV).expect("CORPUS_ENV"));
    let out = std::path::PathBuf::from(std::env::var(OUT_ENV).expect("OUT_ENV"));
    let exact_train_vocab = if cfg!(feature = "training") { 261 } else { 260 };
    ::std::println!("{BEGIN}");
    match mode {
        "apply_bpe_json" => run_apply(&corpus, 1000, "bpe", &out, 0, true).expect("bpe json"),
        "apply_bpe_text" => run_apply(&corpus, 1000, "bpe", &out, 0, false).expect("bpe text"),
        "apply_bpe_exact_json" => {
            run_apply(&corpus, 260, "bpe", &out, 0, true).expect("bpe exact json")
        }
        "apply_bpe_refuse_text" => {
            assert!(run_apply(&corpus, 10, "bpe", &out, 0, false).is_err());
        }
        "apply_wp_json" => {
            run_apply(&corpus, 1000, "wordpiece", &out, 0, true).expect("wordpiece json")
        }
        "apply_unigram_json" => {
            run_apply(&corpus, 1000, "unigram", &out, 0, true).expect("unigram json")
        }
        "train_json" => run_train(&corpus, 1000, 2, &out, "nfc", true).expect("train json"),
        "train_text" => run_train(&corpus, 1000, 2, &out, "nfc", false).expect("train text"),
        "train_exact_json" => {
            run_train(&corpus, exact_train_vocab, 2, &out, "nfc", true).expect("train exact json")
        }
        "train_refuse_text" => {
            assert!(run_train(&corpus, 10, 2, &out, "nfc", false).is_err());
        }
        other => panic!("unknown child mode: {other}"),
    }
    ::std::println!("{END}");
}

#[test]
fn run_apply_and_run_train_report_shortfall_in_text_and_single_json_stdout() {
    if let Ok(mode) = std::env::var(CHILD_ENV) {
        execute_shortfall_child(&mode);
        return;
    }

    let dir = TempDir::new().expect("tempdir");
    let text_corpus = dir.path().join("single.txt");
    std::fs::write(&text_corpus, "a\n").expect("write text corpus");
    let jsonl_corpus = dir.path().join("single.jsonl");
    std::fs::write(&jsonl_corpus, "{\"content\":\"a\"}\n").expect("write jsonl corpus");

    // JSON modes: stdout must parse as ONE JSON object carrying requested_vocab_size and warning.
    for (mode, corpus) in [
        ("apply_bpe_json", &text_corpus),
        ("apply_wp_json", &text_corpus),
        ("apply_unigram_json", &text_corpus),
        ("train_json", &jsonl_corpus),
    ] {
        let out = dir.path().join(mode);
        let (stdout, _) = run_shortfall_child(mode, corpus, &out);
        let parsed: serde_json::Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{mode} stdout is not one valid JSON value: {e}\n{stdout}"));
        assert_eq!(
            parsed["requested_vocab_size"].as_u64(),
            Some(1000),
            "{mode} JSON must include requested_vocab_size: {stdout}"
        );
        let actual = parsed["vocab_size"]
            .as_u64()
            .expect("vocab_size in JSON output");
        assert!(actual < 1000, "{mode} expected shortfall below 1000");
        let warning = parsed["warning"]
            .as_str()
            .unwrap_or_else(|| panic!("{mode} JSON must carry warning on shortfall: {stdout}"));
        assert!(
            warning.contains("fewer") && warning.contains("1000"),
            "{mode} warning should explain shortfall: {warning}"
        );
        if mode == "train_json" {
            assert!(
                warning.contains("--min-frequency"),
                "{mode} warning should also mention --min-frequency: {warning}"
            );
        }
    }

    // Exact-size JSON modes: warning must be omitted when actual == requested.
    for (mode, corpus) in [
        ("apply_bpe_exact_json", &text_corpus),
        ("train_exact_json", &jsonl_corpus),
    ] {
        let out = dir.path().join(mode);
        let (stdout, _) = run_shortfall_child(mode, corpus, &out);
        let parsed: serde_json::Value =
            serde_json::from_str(&stdout).expect("exact JSON output must parse");
        assert_eq!(parsed["vocab_size"], parsed["requested_vocab_size"]);
        assert!(
            parsed.get("warning").is_none(),
            "{mode} must omit warning when vocab_size == requested_vocab_size: {stdout}"
        );
    }

    // Refusal before header/training: no Training Tokenizer header or [bpe] DONE emitted.
    for (mode, corpus) in [
        ("apply_bpe_refuse_text", &text_corpus),
        ("train_refuse_text", &jsonl_corpus),
    ] {
        let out = dir.path().join(mode);
        let (stdout, stderr) = run_shortfall_child(mode, corpus, &out);
        assert!(
            !stdout.contains("Training Tokenizer"),
            "{mode} must refuse before printing header:\n{stdout}"
        );
        assert!(
            !stderr.contains("[bpe] DONE"),
            "{mode} must refuse before running BPE training:\n{stderr}"
        );
    }

    // Text modes: stdout must openly report the shortfall with a warning.
    for (mode, corpus) in [
        ("apply_bpe_text", &text_corpus),
        ("train_text", &jsonl_corpus),
    ] {
        let out = dir.path().join(mode);
        let (stdout, _) = run_shortfall_child(mode, corpus, &out);
        assert!(
            stdout.contains("WARN") && stdout.contains("fewer") && stdout.contains("1000"),
            "{mode} text output must warn about shortfall:\n{stdout}"
        );
        if mode == "train_text" {
            assert!(
                stdout.contains("--min-frequency"),
                "{mode} text warning should also mention --min-frequency:\n{stdout}"
            );
        }
    }
}
