use std::fs;
use std::path::Path;

use super::envelope::{
    emit_receipt_nt, emit_report_nt, parse_diff_post_image_lines, parse_wire_envelope,
    validate_repo_relative_path, validate_report_semantics, CheckpointReceiptInput,
};
use super::mutator::{
    generate_mutation_rows, mutate_rust_source, weaken_shacl_ttl, RustMutationKind,
};
use super::orchestrate::{acquire_gpu_lock, run_orchestrate, OrchestrateConfig};
use super::review::{evaluate_pass_completion, should_fail_exit, ReviewOutcome};
use super::verifier::{
    aggregate_finding_rewards_milli, build_bwrap_command, classify_cargo_test_outcome,
    export_rest_sft_rows, extract_compiled_test_executable, normalize_and_filter_groups,
    scan_rust_test_ast, score_batch_bounded, score_single_rollout, CandidateFinding, RolloutItem,
    ScoredRollout,
};

const FIXTURE_VALID_BLOCK: &str =
    include_str!("../../../tests/fixtures/critic/valid_block_report.txt");
const FIXTURE_VALID_PASS: &str =
    include_str!("../../../tests/fixtures/critic/valid_pass_report.txt");
const FIXTURE_INVALID_SPRAY: &str =
    include_str!("../../../tests/fixtures/critic/invalid_spray_report.txt");
const FIXTURE_INVALID_TRAVERSAL: &str =
    include_str!("../../../tests/fixtures/critic/invalid_path_traversal.txt");
const FIXTURE_INVALID_EMPTY_THINK: &str =
    include_str!("../../../tests/fixtures/critic/invalid_empty_think.txt");
const FIXTURE_SAMPLE_RECEIPT: &str =
    include_str!("../../../tests/fixtures/critic/sample_receipt.json");

#[test]
fn envelope_parses_valid_block_and_pass_fixtures_and_emits_sorted_nt() {
    let (toks_b, rep_b) = parse_wire_envelope(FIXTURE_VALID_BLOCK, true).expect("valid block");
    assert!(toks_b > 0);
    assert!(validate_report_semantics(&rep_b, None).is_ok());
    let nt_b = emit_report_nt(
        &rep_b,
        "0123456789abcdef",
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        toks_b,
    )
    .expect("emit block nt");
    assert!(nt_b.contains("<https://aprender.dev/critic#ReviewReport>"));
    assert!(nt_b.contains("<https://aprender.dev/critic#Finding>"));

    // Provenance IRI injection rejected
    assert!(emit_report_nt(
        &rep_b,
        "deadbeef> <evil",
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        toks_b,
    )
    .is_err());

    let (toks_p, rep_p) = parse_wire_envelope(FIXTURE_VALID_PASS, true).expect("valid pass");
    assert!(toks_p > 0);
    assert!(validate_report_semantics(&rep_p, None).is_ok());
    let nt_p = emit_report_nt(
        &rep_p,
        "0123456789abcdef",
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        toks_p,
    )
    .expect("emit pass nt");
    assert!(!nt_p.contains("hasFinding"));

    let receipt: CheckpointReceiptInput =
        serde_json::from_str(FIXTURE_SAMPLE_RECEIPT).expect("valid receipt json");
    let nt_r = emit_receipt_nt(&receipt).expect("emit receipt nt");
    assert!(nt_r.contains("<https://aprender.dev/critic#CheckpointReceipt>"));
    assert!(nt_r.contains("<https://aprender.dev/critic#embeddedVocabSize> \"248320\""));
    assert!(nt_r.contains("<https://aprender.dev/critic#kldVsBaseMicro> \"4100\""));

    let mut bad_vocab = receipt.clone();
    bad_vocab.embedded_vocab_size = 151_936;
    assert!(emit_receipt_nt(&bad_vocab).is_err());

    let mut bad_latency = receipt.clone();
    bad_latency.p95_latency_ms = 45_000;
    assert!(emit_receipt_nt(&bad_latency).is_err());

    let mut bad_delta = receipt.clone();
    bad_delta.delta_survival_bps = 10_001;
    assert!(emit_receipt_nt(&bad_delta).is_err());

    let mut bad_ram = receipt.clone();
    bad_ram.peak_ram_mib = 0;
    assert!(emit_receipt_nt(&bad_ram).is_err());

    let mut bad_kld = receipt;
    bad_kld.kld_vs_base_micro = 50_001;
    assert!(emit_receipt_nt(&bad_kld).is_err());
}

#[test]
fn envelope_rejects_spray_traversal_empty_think_and_non_intersecting_diff() {
    let (_, spray) = parse_wire_envelope(FIXTURE_INVALID_SPRAY, true).expect("json parses");
    assert!(validate_report_semantics(&spray, None).is_err());

    let (_, trav) = parse_wire_envelope(FIXTURE_INVALID_TRAVERSAL, true).expect("json parses");
    assert!(validate_report_semantics(&trav, None).is_err());

    assert!(parse_wire_envelope(FIXTURE_INVALID_EMPTY_THINK, true).is_err());
    assert!(parse_wire_envelope(FIXTURE_INVALID_EMPTY_THINK, false).is_ok());

    assert!(validate_repo_relative_path("../etc/passwd").is_err());
    assert!(validate_repo_relative_path("/abs/path.rs").is_err());
    assert!(validate_repo_relative_path("crates/a\\b.rs").is_err());
    assert!(validate_repo_relative_path("crates/./apr-cli/src/lib.rs").is_err());
    assert!(validate_repo_relative_path("crates//apr-cli/src/lib.rs").is_err());
    assert!(validate_repo_relative_path("crates/apr-cli/").is_err());
    assert!(validate_repo_relative_path("crates/apr-cli/src/lib.rs").is_ok());

    let diff = "\
diff --git a/crates/aprender-core/src/kv_cache.rs b/crates/aprender-core/src/kv_cache.rs
--- a/crates/aprender-core/src/kv_cache.rs\t2026-12-31 00:00:00 +0000
+++ b/crates/aprender-core/src/kv_cache.rs\t2026-12-31 00:00:00 +0000
@@ -10,2 +10,3 @@
-let a = 1;
+let a = 2;
+++comment_like_plus_line
+++ /dev/null
+++ b/fake.rs
+let after_plus = 3;
diff --git \"a/crates/quoted_file.rs\" \"b/crates/quoted_file.rs\"
--- \"a/crates/quoted_file.rs\"
+++ \"b/crates/quoted_file.rs\"
@@ -1,1 +1,1 @@
+let q = 1;
diff --git a/crates/deleted.rs b/crates/deleted.rs
--- a/crates/deleted.rs
+++ /dev/null
@@ -1,1 +0,0 @@
-deleted
";
    let diff_lines = parse_diff_post_image_lines(diff);
    let kv_lines = diff_lines
        .get("crates/aprender-core/src/kv_cache.rs")
        .expect("kv_cache present");
    assert!(kv_lines.contains(&10));
    assert!(kv_lines.contains(&11));
    assert!(kv_lines.contains(&12));
    assert!(kv_lines.contains(&13));
    assert!(kv_lines.contains(&14));
    assert!(!diff_lines.contains_key("fake.rs"));
    assert!(diff_lines
        .get("crates/quoted_file.rs")
        .is_some_and(|s| s.contains(&1)));
    assert!(!diff_lines.contains_key("crates/deleted.rs"));

    let (_, mut rep_b) = parse_wire_envelope(FIXTURE_VALID_BLOCK, true).expect("valid block");
    assert!(validate_report_semantics(&rep_b, Some(&diff_lines)).is_err());

    // Strict report field validation
    rep_b.findings[0].severity = "low".to_string();
    assert!(validate_report_semantics(&rep_b, None).is_err());
    rep_b.findings[0].severity = "critical".to_string();
    rep_b.findings[0].invariant_violated = "bad".to_string();
    assert!(validate_report_semantics(&rep_b, None).is_err());
    rep_b.findings[0].invariant_violated = "PV-MEM-014".to_string();
    rep_b.findings[0].claim = "                ".to_string();
    assert!(validate_report_semantics(&rep_b, None).is_err());
}

#[test]
fn mutator_applies_all_four_rust_mutations_surgically_and_weakens_shacl() {
    let src = r#"use std::sync::atomic::{AtomicUsize, Ordering};

fn demo(xs: &[u8], i: usize, flag: &AtomicUsize) -> Result<u8, &'static str> {
    if i < xs.len() {
        let _ = flag.load(Ordering::Acquire);
        let v = xs.get(i).ok_or("oob")?;
        debug_assert!(i < xs.len());
        let _val = unsafe { *xs.as_ptr().add(i) };
        return Ok(*v);
    }
    Err("oob")
}
"#;

    let m1 = mutate_rust_source(src, RustMutationKind::BoundsLessToLessEq, 0)
        .expect("mut1")
        .expect("applied");
    assert!(m1.contains("if i <= xs.len()"));
    assert_eq!(m1.lines().count(), src.lines().count());

    let m2 = mutate_rust_source(src, RustMutationKind::TryToUnwrap, 0)
        .expect("mut2")
        .expect("applied");
    assert!(m2.contains(".ok_or(\"oob\").unwrap()"));

    let m3 = mutate_rust_source(src, RustMutationKind::AtomicOrderingRelaxed, 0)
        .expect("mut3")
        .expect("applied");
    assert!(m3.contains("Ordering::Relaxed"));

    let m4 = mutate_rust_source(src, RustMutationKind::StripUnsafePrecond, 0)
        .expect("mut4")
        .expect("applied");
    assert!(!m4.contains("debug_assert!"));
    assert!(m4.contains("let _val = unsafe"));

    let rows = generate_mutation_rows(src, false, 42).expect("rows");
    assert_eq!(rows.len(), 4);

    // Ensure `sh:minCount 10` is NOT corrupted to `sh:minCount 00`, while `sh:minCount 1` IS weakened.
    let ttl = "critic:S a sh:NodeShape ; sh:property [ sh:minCount 10 ] ; sh:property [ sh:minCount 1 ] .";
    let weakened = weaken_shacl_ttl(ttl).expect("weakened");
    assert!(weakened.contains("sh:minCount 10"));
    assert!(weakened.contains("sh:minCount 0 ]"));
}

#[test]
fn ast_security_blocks_host_escapes_and_allows_pure_unit_tests() {
    let safe = "#[test]\nfn ok() { assert_eq!(2 + 2, 4); }";
    assert!(scan_rust_test_ast(safe).is_ok());

    let blocked_cases = [
        "#[path = \"/etc/passwd\"]\nmod leak;",
        "#[cfg_attr(all(), path = \"/etc/passwd\")]\nmod leak;",
        "const S: &str = include_str!(\"../../secret.txt\");",
        "const S: &str = core::include_str!(\"/etc/passwd\");",
        "use std::process::Command;\nfn f() { let _ = Command::new(\"sh\"); }",
        "extern crate std as s;\nfn f() {}",
        "macro_rules! m { () => { 1 }; }",
        "extern \"C\" { fn exit(code: i32); }",
        "fn f() { let _ = std::net::TcpStream::connect(\"1.1.1.1:80\"); }",
        "fn f() { let _ = std::process::Command::new(\"sh\"); }",
        "fn f() { let _ = std::fs::write(\"/tmp/x\", b\"1\"); }",
        "use std::fs;\n#[test] fn t() { let _ = fs::write(\"/tmp/x\", b\"1\"); }",
        "use std::fs as f;\n#[test] fn t() { let _ = f::remove_file(\"/tmp/x\"); }",
        "use std::process as p;\n#[test] fn t() { p::exit(0); }",
        "#[test] fn t() { let _ = std::os::unix::net::UnixStream::connect(\"/tmp/sock\"); }",
        "#[test] fn t() { let _ = reexport::File::open(\"/etc/passwd\"); }",
        "#[test] fn t() { macro_rules! m { () => { 1 }; } let _ = m!(); }",
        "#[test] fn t() { unsafe { std::hint::unreachable_unchecked(); } }",
        "unsafe fn bad() {}",
    ];
    for case in blocked_cases {
        assert!(
            scan_rust_test_ast(case).is_err(),
            "expected AST security rejection for: {case}"
        );
    }
}

#[test]
fn dual_worktree_ephemeral_test_injection_shares_stem_and_cleans_up_on_drop() {
    let safe = "#[test]\nfn ok() { assert_eq!(2 + 2, 4); }";
    let pid = std::process::id();
    let dir_a = std::env::temp_dir().join(format!("q4c-inj-a-{pid}"));
    let dir_b = std::env::temp_dir().join(format!("q4c-inj-b-{pid}"));
    let _ = fs::create_dir_all(dir_a.join("src"));
    let _ = fs::create_dir_all(dir_b.join("src"));
    let _ = fs::write(dir_a.join("Cargo.toml"), "[package]\nname=\"a\"\n");
    let _ = fs::write(dir_b.join("Cargo.toml"), "[package]\nname=\"b\"\n");
    let stem = "critic_repro_F_001_r0_shared";
    {
        let (_ga, _ma) = super::verifier::inject_ephemeral_test(&dir_a, "src/lib.rs", stem, safe)
            .expect("inject a");
        let (_gb, _mb) = super::verifier::inject_ephemeral_test(&dir_b, "src/lib.rs", stem, safe)
            .expect("inject b");
        assert!(dir_a.join(format!("tests/{stem}.rs")).is_file());
        assert!(dir_b.join(format!("tests/{stem}.rs")).is_file());
    }
    assert!(!dir_a.join(format!("tests/{stem}.rs")).exists());
    assert!(!dir_b.join(format!("tests/{stem}.rs")).exists());
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn reward_math_enforces_anti_spray_and_libtest_classification() {
    // True-positive failing rust test writes FAILED to stdout and exits 101
    assert_eq!(
        classify_cargo_test_outcome(
            Some(101),
            "running 1 test\ntest repro ... FAILED\ntest result: FAILED. 0 passed; 1 failed",
            ""
        ),
        (true, false)
    );
    assert_eq!(
        classify_cargo_test_outcome(Some(0), "test result: ok.", ""),
        (true, true)
    );
    assert_eq!(
        classify_cargo_test_outcome(
            Some(101),
            "",
            "error[E0425]: cannot find value\nerror: could not compile"
        ),
        (false, false)
    );

    // Timeout / killed process (exit_code = None) must fail closed even if libtest printed "running 1 test"
    assert_eq!(
        classify_cargo_test_outcome(None, "running 1 test\n", ""),
        (false, false)
    );

    assert_eq!(aggregate_finding_rewards_milli(&[1000]), 1000);
    // 1 splitter (+1000) + 1 compiling non-splitter (+150) => div_euclid(1150, 2) = 575 - 150 = 425
    assert_eq!(aggregate_finding_rewards_milli(&[1000, 150]), 425);
    // Negative sum uses Euclidean floor division: (-250 - 250 + 150) = -350 => div_euclid(3) = -117 - 450 = -567
    assert_eq!(aggregate_finding_rewards_milli(&[-250, -250, 150]), -567);
    assert_eq!(aggregate_finding_rewards_milli(&[]), -1000);

    // Verify bwrap command sets CARGO_HOME, HOME, --dir /tmp/home, persistent target bind, and --ro-bind /work
    let cmd_compile = build_bwrap_command(
        Path::new("/tmp/wt"),
        Path::new("/srv/cargo-vendor"),
        Path::new("/tmp/tdir"),
        false,
        &["cargo".to_string(), "test".to_string()],
    );
    let args: Vec<String> = cmd_compile
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(args
        .windows(3)
        .any(|w| w == ["--setenv", "CARGO_HOME", "/cargo-vendor"]));
    assert!(args
        .windows(3)
        .any(|w| w == ["--setenv", "HOME", "/tmp/home"]));
    assert!(args.windows(2).any(|w| w == ["--dir", "/tmp/home"]));
    assert!(args
        .windows(3)
        .any(|w| w == ["--bind", "/tmp/tdir", "/tmp/target"]));
    assert!(args
        .windows(3)
        .any(|w| w == ["--ro-bind", "/tmp/wt", "/work"]));

    // Step 2b mounts /tmp/target read-only
    let cmd_exec = build_bwrap_command(
        Path::new("/tmp/wt"),
        Path::new("/srv/cargo-vendor"),
        Path::new("/tmp/tdir"),
        true,
        &["/tmp/target/debug/deps/repro".to_string()],
    );
    let exec_args: Vec<String> = cmd_exec
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(exec_args
        .windows(3)
        .any(|w| w == ["--ro-bind", "/tmp/tdir", "/tmp/target"]));

    // Verify JSON compiler-artifact executable extraction for Step 2a -> Step 2b
    let json_stdout = r#"{"reason":"compiler-artifact","target":{"name":"critic_repro_F_001"},"executable":"/tmp/target/debug/deps/critic_repro_F_001-abc"}"#;
    assert_eq!(
        extract_compiled_test_executable(json_stdout, "critic_repro_F_001").as_deref(),
        Some("/tmp/target/debug/deps/critic_repro_F_001-abc")
    );

    let clean_pass = RolloutItem {
        diff_id: "clean-1".to_string(),
        base_worktree: ".".to_string(),
        mutant_worktree: ".".to_string(),
        is_clean_control: true,
        pass: "contracts".to_string(),
        reasoning_effort: "high".to_string(),
        rollout_idx: 0,
        verdict: "PASS".to_string(),
        stage0_valid: true,
        think_tokens: 12,
        prompt: "p".to_string(),
        raw_completion: "r".to_string(),
        findings: Vec::new(),
    };
    let s_clean = score_single_rollout(&clean_pass, Path::new("/nonexistent"), 5);
    assert_eq!(s_clean.reward_milli, 500);

    let mut clean_fp = clean_pass.clone();
    clean_fp.verdict = "BLOCK".to_string();
    let s_fp = score_single_rollout(&clean_fp, Path::new("/nonexistent"), 5);
    assert_eq!(s_fp.reward_milli, -1000);

    // Mutant false negative PASS scores -150 milli so recall beats abstention
    let mut mutant_fn = clean_pass.clone();
    mutant_fn.is_clean_control = false;
    let s_fn = score_single_rollout(&mutant_fn, Path::new("/nonexistent"), 5);
    assert_eq!(s_fn.reward_milli, -150);

    // Multi-worker score_batch_bounded preserves exact deterministic input ordering
    let batch = vec![clean_pass.clone(), clean_fp, mutant_fn.clone()];
    let batch_out = score_batch_bounded(batch, Path::new("/nonexistent"), 3, 5);
    assert_eq!(batch_out.len(), 3);
    assert_eq!(batch_out[0].reward_milli, 500);
    assert_eq!(batch_out[1].reward_milli, -1000);
    assert_eq!(batch_out[2].reward_milli, -150);

    // Path traversal rejected inside score_single_rollout even if stage0_valid == true
    let mut bad_path = mutant_fn.clone();
    bad_path.verdict = "BLOCK".to_string();
    bad_path.findings = vec![CandidateFinding {
        id: "F-001".to_string(),
        file: "../../etc/passwd".to_string(),
        artifact_kind: "rust_test".to_string(),
        artifact_code: "#[test] fn t() { assert!(true); }".to_string(),
    }];
    let s_path = score_single_rollout(&bad_path, Path::new("/nonexistent"), 5);
    assert_eq!(s_path.reward_milli, -1000);

    let mut ast_violation = mutant_fn;
    ast_violation.verdict = "BLOCK".to_string();
    ast_violation.findings = vec![CandidateFinding {
        id: "F-001".to_string(),
        file: "src/lib.rs".to_string(),
        artifact_kind: "rust_test".to_string(),
        artifact_code: "use std::process::Command;\nfn x() { let _ = Command::new(\"id\"); }"
            .to_string(),
    }];
    let s_ast = score_single_rollout(&ast_violation, Path::new("/nonexistent"), 5);
    assert_eq!(s_ast.reward_milli, -1000);
}

#[test]
fn group_filter_and_rest_export_drop_zero_signal_groups() {
    let mk = |diff_id: &str, idx: u32, reward_milli: i32, is_clean_control: bool| ScoredRollout {
        diff_id: diff_id.to_string(),
        rollout_idx: idx,
        reward_milli,
        advantage: 0.0,
        think_tokens: 10,
        is_clean_control,
        prompt: "diff".to_string(),
        raw_completion: format!("<think>\nok\n</think>\n{{\"idx\":{idx}}}"),
        finding_receipts: Vec::new(),
    };

    let scored = vec![
        mk("flat", 0, 500, true),
        mk("flat", 1, 500, true),
        mk("signal", 0, 1000, false),
        mk("signal", 1, -150, false),
    ];

    let (kept, dropped) = normalize_and_filter_groups(scored.clone());
    assert_eq!(dropped, 1);
    assert_eq!(kept.len(), 2);
    assert!(kept[0].advantage > 0.0);
    assert!(kept[1].advantage < 0.0);

    // ReST-SFT retains BOTH verified mutant splitter (1000) AND verified clean-control PASS (500).
    let sft = export_rest_sft_rows(&scored, 990);
    assert_eq!(sft.len(), 3);
}

#[test]
fn review_shadow_and_enforce_ignore_block_text_inside_think() {
    let sneaky_pass = "<think>\nConsidering whether \"verdict\":\"BLOCK\" applies; it does not.\n</think>\n{\"pass\":\"contracts\",\"verdict\":\"PASS\",\"findings\":[]}";
    let p_pass = evaluate_pass_completion("contracts", sneaky_pass, None);
    assert!(p_pass.envelope_valid);
    assert!(!p_pass.blocked);
    assert_eq!(p_pass.verdict, "PASS");

    let p_block = evaluate_pass_completion("concurrency", FIXTURE_VALID_BLOCK, None);
    assert!(p_block.envelope_valid);
    assert!(p_block.blocked);

    let outcome = ReviewOutcome {
        passes: vec![p_pass, p_block],
        any_validated_block: true,
    };
    assert!(!should_fail_exit(&outcome, false));
    assert!(should_fail_exit(&outcome, true));
}

#[test]
fn orchestrator_dry_run_and_atomic_gpu_lock() {
    let unique_lock = std::env::temp_dir().join(format!(
        "qwen4-critic-lock-test-{}.lock",
        std::process::id()
    ));
    let _ = fs::remove_file(&unique_lock);

    let cfg = OrchestrateConfig {
        epoch_id: "20261231T010000Z".to_string(),
        model_path: "/var/lib/qwen4-critic/models/qwen3.5-9b.apr".to_string(),
        corpus_jsonl: "/var/lib/qwen4-critic/corpus/nightly.jsonl".to_string(),
        work_dir: "/var/lib/qwen4-critic/work".to_string(),
        gpu_lock_path: unique_lock.display().to_string(),
        vendor_dir: "/srv/cargo-vendor".to_string(),
        max_workers: 4,
        min_reward: 0.99,
        lora_rank: 32,
        shapes_ttl: "contracts/qwen4-critic.shapes.ttl".to_string(),
        receipt_json: None,
    };
    let stages = run_orchestrate(&cfg, true).expect("dry run");
    assert_eq!(stages.len(), 6);
    assert_eq!(stages[0].name, "gpu-lock-acquire");
    assert!(stages[1].stdout_redirect.is_some());
    assert_eq!(stages[5].name, "graduation-shacl-validate");

    // Traversal epoch_id rejected
    let mut bad_cfg = cfg;
    bad_cfg.epoch_id = "../escape".to_string();
    assert!(run_orchestrate(&bad_cfg, true).is_err());

    // Atomic O_CREAT|O_EXCL lock succeeds first time, fails second time
    let acquired = acquire_gpu_lock(&unique_lock).expect("first lock");
    assert!(acquire_gpu_lock(&unique_lock).is_err());
    let _ = fs::remove_file(acquired);
}
