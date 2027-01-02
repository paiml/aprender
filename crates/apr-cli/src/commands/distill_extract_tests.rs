use super::*;
use clap::Parser;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Mutex;

struct MockTransport {
    responses: Mutex<Vec<Result<Value>>>,
    seen_bodies: Mutex<Vec<Value>>,
    seen_api_keys: Mutex<Vec<Option<String>>>,
}

impl MockTransport {
    fn new(responses: Vec<Result<Value>>) -> Self {
        Self {
            responses: Mutex::new(responses),
            seen_bodies: Mutex::new(Vec::new()),
            seen_api_keys: Mutex::new(Vec::new()),
        }
    }

    fn calls(&self) -> usize {
        self.seen_bodies.lock().expect("lock").len()
    }
}

impl TeacherTransport for MockTransport {
    fn post_json(
        &self,
        _endpoint: &url::Url,
        _protocol: WireProtocol,
        api_key: Option<&str>,
        body: &Value,
    ) -> Result<Value> {
        self.seen_bodies.lock().expect("lock").push(body.clone());
        self.seen_api_keys
            .lock()
            .expect("lock")
            .push(api_key.map(String::from));
        let mut guard = self.responses.lock().expect("lock");
        if guard.is_empty() {
            return Err(CliError::ValidationFailed(
                "mock transport exhausted".to_string(),
            ));
        }
        guard.remove(0)
    }
}

fn chat_ok(model: &str, text: &str) -> Result<Value> {
    Ok(json!({
        "model": model,
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": text
            }
        }]
    }))
}

fn make_args(prompts: &Path, output: &Path) -> DistillExtractArgs {
    DistillExtractArgs {
        prompts: InputFile::from(prompts.to_path_buf()),
        output: OutputPath::from(output.to_path_buf()),
        endpoint: FreeText::from("http://127.0.0.1:8080/v1/chat/completions".to_string()),
        model: FreeText::from("teacher-7b".to_string()),
        protocol: FreeText::from("chat_completions".to_string()),
        system: Some(FreeText::from("You are a concise teacher.".to_string())),
        api_key_env: None,
        spdx_license: FreeText::from("Apache-2.0".to_string()),
        allow_remote: false,
        resume: false,
        timeout_secs: 30,
        max_retries: 0,
        plan: false,
    }
}

// ==================== Wire Compiler & Parser Tests ====================

#[test]
fn distill_extract_wire_compilers_all_three_protocols() {
    // 1. OpenAI Chat Completions
    let chat_target = TargetModel::new(WireProtocol::ChatCompletions, "gpt-4o-mini").expect("tm");
    let chat_req = compile_teacher_request(
        WireProtocol::ChatCompletions,
        &chat_target,
        Some("Be brief."),
        "Explain ownership.",
    )
    .expect("compile chat");
    assert_eq!(chat_req["model"], "gpt-4o-mini");
    assert_eq!(chat_req["messages"][0]["role"], "system");
    assert_eq!(chat_req["messages"][1]["role"], "user");
    assert_eq!(chat_req["messages"][1]["content"], "Explain ownership.");

    let chat_resp = json!({
        "model": "gpt-4o-mini-2025-01-01",
        "choices": [{
            "finish_reason": "stop",
            "message": { "role": "assistant", "content": "Ownership ensures memory safety." }
        }]
    });
    let parsed_chat =
        parse_teacher_response(WireProtocol::ChatCompletions, &chat_resp).expect("parse chat");
    assert_eq!(parsed_chat.text, "Ownership ensures memory safety.");
    assert_eq!(parsed_chat.resolved_model_id, "gpt-4o-mini-2025-01-01");
    assert_eq!(parsed_chat.stop_reason, WireStopReason::EndTurn);

    // 2. OpenAI Responses
    let resp_target = TargetModel::new(WireProtocol::OpenAiResponses, "o3-mini").expect("tm");
    let resp_req = compile_teacher_request(
        WireProtocol::OpenAiResponses,
        &resp_target,
        Some("Be brief."),
        "Explain borrowing.",
    )
    .expect("compile responses");
    assert_eq!(resp_req["model"], "o3-mini");
    assert_eq!(resp_req["instructions"], "Be brief.");
    assert_eq!(resp_req["input"][0]["role"], "user");

    let resp_raw = json!({
        "model": "o3-mini-2025-01-31",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "Borrowing creates references." }]
        }]
    });
    let parsed_resp =
        parse_teacher_response(WireProtocol::OpenAiResponses, &resp_raw).expect("parse responses");
    assert_eq!(parsed_resp.text, "Borrowing creates references.");
    assert_eq!(parsed_resp.resolved_model_id, "o3-mini-2025-01-31");

    // 3. Anthropic Messages
    let anth_target =
        TargetModel::new(WireProtocol::AnthropicMessages, "claude-sonnet-4-20250514").expect("tm");
    let anth_req = compile_teacher_request(
        WireProtocol::AnthropicMessages,
        &anth_target,
        Some("Be brief."),
        "Explain lifetimes.",
    )
    .expect("compile anthropic");
    assert_eq!(anth_req["model"], "claude-sonnet-4-20250514");
    assert_eq!(anth_req["system"], "Be brief.");
    assert_eq!(anth_req["messages"][0]["role"], "user");

    let anth_raw = json!({
        "model": "claude-sonnet-4-20250514",
        "stop_reason": "end_turn",
        "content": [
            { "type": "text", "text": "Lifetimes track " },
            { "type": "text", "text": "reference validity." }
        ]
    });
    let parsed_anth = parse_teacher_response(WireProtocol::AnthropicMessages, &anth_raw)
        .expect("parse anthropic");
    assert_eq!(parsed_anth.text, "Lifetimes track reference validity.");
    assert_eq!(parsed_anth.resolved_model_id, "claude-sonnet-4-20250514");
}

#[test]
fn distill_extract_rejects_non_completion_stop_reasons_and_empty_text() {
    let cases = [
        (
            WireProtocol::ChatCompletions,
            json!({
                "model": "m",
                "choices": [{ "finish_reason": "length", "message": { "content": "cut" } }]
            }),
        ),
        (
            WireProtocol::ChatCompletions,
            json!({
                "model": "m",
                "choices": [{ "finish_reason": "content_filter", "message": { "content": "x" } }]
            }),
        ),
        (
            WireProtocol::AnthropicMessages,
            json!({
                "model": "m",
                "stop_reason": "refusal",
                "content": [{ "type": "text", "text": "no" }]
            }),
        ),
        (
            WireProtocol::AnthropicMessages,
            json!({
                "model": "m",
                "stop_reason": "tool_use",
                "content": [{ "type": "tool_use", "id": "t1", "name": "read", "input": {} }]
            }),
        ),
        (
            WireProtocol::ChatCompletions,
            json!({
                "model": "m",
                "choices": [{ "finish_reason": "stop", "message": { "content": "   " } }]
            }),
        ),
    ];

    for (proto, payload) in cases {
        assert!(
            parse_teacher_response(proto, &payload).is_err(),
            "expected failure for proto={proto:?} payload={payload}"
        );
    }
}

// ==================== Loopback & Redirect Guard Tests ====================

#[test]
fn distill_extract_loopback_guard_policy() {
    // Allowed loopback URLs when allow_remote == false
    for ok in [
        "http://127.0.0.1:8080/v1/chat/completions",
        "http://127.0.0.2:9000/v1/responses",
        "http://localhost:11434/v1/chat/completions",
        "http://[::1]:8080/v1/messages",
        "https://127.0.0.1:8443/v1/chat/completions",
    ] {
        assert!(
            validate_teacher_endpoint(ok, false).is_ok(),
            "loopback URL should be allowed: {ok}"
        );
    }

    // Rejected non-loopback / unsafe URLs when allow_remote == false
    for bad in [
        "http://0.0.0.0:8080/v1/chat/completions",
        "http://[::]:8080/v1/chat/completions",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1:8080/v1/chat/completions",
        "https://api.example.com/v1/chat/completions",
        "http://user:pass@127.0.0.1:8080/v1/chat/completions",
        "file:///etc/passwd",
        "http://127.0.0.1:8080/v1\n/chat",
    ] {
        assert!(
            validate_teacher_endpoint(bad, false).is_err(),
            "URL should be rejected with allow_remote=false: {bad}"
        );
    }

    // allow_remote == true permits remote HTTPS, rejects remote plaintext HTTP & credentials
    assert!(validate_teacher_endpoint("https://api.example.com/v1/messages", true).is_ok());
    assert!(validate_teacher_endpoint("http://api.example.com/v1/messages", true).is_err());
    assert!(validate_teacher_endpoint("http://169.254.169.254/latest/meta-data/", true).is_err());
    assert!(validate_teacher_endpoint("https://u:p@api.example.com/v1/messages", true).is_err());
}

#[test]
fn distill_extract_ureq_transport_refuses_http_302_redirect() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");
    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let resp = "HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest/meta-data/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let url = validate_teacher_endpoint(&format!("http://{addr}/v1/chat/completions"), false)
        .expect("loopback url");
    let transport = UreqTeacherTransport::new(5).expect("transport");
    let err = transport
        .post_json(
            &url,
            WireProtocol::ChatCompletions,
            None,
            &json!({"model": "m", "messages": []}),
        )
        .expect_err("302 redirect must be refused");
    handle.join().expect("server thread");
    let msg = err.to_string();
    assert!(
        msg.to_lowercase().contains("redirect") || msg.contains("302"),
        "error should explain redirect refusal: {msg}"
    );
}

// ==================== Single-Writer Lock Test ====================

#[test]
fn distill_extract_single_writer_lock_contention() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("corpus.jsonl");
    let lock1 = ExtractLock::acquire(&out).expect("first lock succeeds");
    let err = ExtractLock::acquire(&out).expect_err("second concurrent lock must fail");
    assert!(
        err.to_string().contains("already held"),
        "unexpected error: {err}"
    );
    drop(lock1);
    let _lock2 = ExtractLock::acquire(&out).expect("lock succeeds after release");
}

// ==================== Prompt Loader & SPDX Validation Tests ====================

#[test]
fn distill_extract_load_prompts_supports_three_shapes_and_rejects_bad() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompts_path = dir.path().join("prompts.jsonl");
    std::fs::write(
        &prompts_path,
        concat!(
            r#"{"prompt":"first prompt"}"#,
            "\n",
            r#"{"instruction":"second instruction"}"#,
            "\n",
            r#"{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"third message"}]}"#,
            "\n"
        ),
    )
    .expect("write prompts");

    let ds = load_prompts(&prompts_path).expect("load prompts");
    assert_eq!(ds.prompts.len(), 3);
    assert_eq!(ds.prompts[0].ordinal, 0);
    assert_eq!(ds.prompts[0].prompt, "first prompt");
    assert_eq!(ds.prompts[1].ordinal, 1);
    assert_eq!(ds.prompts[1].prompt, "second instruction");
    assert_eq!(ds.prompts[2].ordinal, 2);
    assert_eq!(ds.prompts[2].prompt, "third message");

    let empty_path = dir.path().join("empty.jsonl");
    std::fs::write(&empty_path, "\n  \n").expect("write empty");
    assert!(load_prompts(&empty_path).is_err());

    let bad_path = dir.path().join("bad.jsonl");
    std::fs::write(&bad_path, "{not-json}\n").expect("write bad");
    assert!(load_prompts(&bad_path).is_err());

    assert!(validate_spdx_license("Apache-2.0").is_ok());
    assert!(validate_spdx_license("Apache-2.0 OR MIT").is_ok());
    assert!(validate_spdx_license("NOT-VALID-!!").is_err());
    assert!(validate_spdx_license("   ").is_err());
}

// ==================== Crash, Resume, Ordering & Tamper Tests ====================

#[test]
fn distill_extract_crash_and_resume_skips_completed_and_sorts_ordinals() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompts_path = dir.path().join("prompts.jsonl");
    let output_path = dir.path().join("out.jsonl");
    std::fs::write(
        &prompts_path,
        concat!(
            r#"{"prompt":"p0"}"#,
            "\n",
            r#"{"prompt":"p1"}"#,
            "\n",
            r#"{"prompt":"p2"}"#,
            "\n",
            r#"{"prompt":"p3"}"#,
            "\n"
        ),
    )
    .expect("write prompts");

    // Run 1: succeeds on ordinals 0 and 1, fails on ordinal 2
    let args1 = make_args(&prompts_path, &output_path);
    let t1 = MockTransport::new(vec![
        chat_ok("teacher-7b-v1", "answer-0"),
        chat_ok("teacher-7b-v1", "answer-1"),
        Err(CliError::NetworkError(
            "simulated mid-run crash".to_string(),
        )),
    ]);
    let err = extract_with_transport(&args1, &t1).expect_err("mid-run failure");
    assert!(err.to_string().contains("simulated mid-run crash"));
    assert_eq!(t1.calls(), 3);
    assert!(
        !output_path.exists(),
        "output must not be published on crash"
    );

    // Re-running without --resume must fail closed
    let t_no_resume = MockTransport::new(vec![]);
    assert!(extract_with_transport(&args1, &t_no_resume).is_err());
    assert_eq!(t_no_resume.calls(), 0);

    // Run 2: --resume must NOT re-query ordinals 0 and 1, only 2 and 3
    let mut args2 = make_args(&prompts_path, &output_path);
    args2.resume = true;
    let t2 = MockTransport::new(vec![
        chat_ok("teacher-7b-v1", "answer-2"),
        chat_ok("teacher-7b-v1", "answer-3"),
    ]);
    let summary = extract_with_transport(&args2, &t2).expect("resume succeeds");
    assert_eq!(t2.calls(), 2, "must only query remaining 2 ordinals");
    assert_eq!(summary.total_prompts, 4);
    assert_eq!(summary.resumed_records, 2);
    assert_eq!(summary.extracted_records, 2);

    let out_text = std::fs::read_to_string(&output_path).expect("read output");
    let records: Vec<CanonicalExtractRecord> = out_text
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse record"))
        .collect();
    assert_eq!(records.len(), 4);
    for (idx, rec) in records.iter().enumerate() {
        assert_eq!(rec.ordinal, idx);
        assert_eq!(
            rec.messages.last().expect("assistant").content,
            format!("answer-{idx}")
        );
    }
}

#[test]
fn distill_extract_out_of_order_partial_journal_emits_strict_ordinal_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompts_path = dir.path().join("prompts.jsonl");
    let output_path = dir.path().join("ordered.jsonl");
    std::fs::write(
        &prompts_path,
        concat!(
            r#"{"prompt":"alpha"}"#,
            "\n",
            r#"{"prompt":"beta"}"#,
            "\n",
            r#"{"prompt":"gamma"}"#,
            "\n"
        ),
    )
    .expect("write prompts");

    let dataset = load_prompts(&prompts_path).expect("ds");
    let target = TargetModel::new(WireProtocol::ChatCompletions, "teacher-7b").expect("tm");
    let manifest = build_expected_manifest(
        &dataset,
        WireProtocol::ChatCompletions,
        &target,
        Some("You are a concise teacher."),
    );
    let manifest_path = sidecar_path(&output_path, ".manifest.json");
    let partial_path = sidecar_path(&output_path, ".partial.jsonl");
    write_atomic_nofollow(
        &manifest_path,
        &serde_json::to_vec_pretty(&manifest).expect("ser"),
    )
    .expect("write manifest");

    // Pre-populate partial journal out of order: ordinal 2 before ordinal 0
    for (ord, resp) in [(2usize, "resp-gamma"), (0usize, "resp-alpha")] {
        let rec = PartialRecord {
            ordinal: ord,
            prompt_sha256: dataset.prompts[ord].prompt_sha256.clone(),
            response_text: resp.to_string(),
            response_sha256: sha256_hex(resp.as_bytes()),
            model: "teacher-7b".to_string(),
            resolved_model_id: "teacher-7b-snap".to_string(),
            protocol: "chat_completions".to_string(),
        };
        append_partial_record(&partial_path, &rec).expect("append");
    }

    let mut args = make_args(&prompts_path, &output_path);
    args.resume = true;
    let transport = MockTransport::new(vec![chat_ok("teacher-7b-snap", "resp-beta")]);
    let summary = extract_with_transport(&args, &transport).expect("resume");
    assert_eq!(transport.calls(), 1);
    assert_eq!(summary.resumed_records, 2);
    assert_eq!(summary.extracted_records, 1);

    let out_text = std::fs::read_to_string(&output_path).expect("read");
    let records: Vec<CanonicalExtractRecord> = out_text
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse"))
        .collect();
    assert_eq!(
        records.iter().map(|r| r.ordinal).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(records[0].messages[2].content, "resp-alpha");
    assert_eq!(records[1].messages[2].content, "resp-beta");
    assert_eq!(records[2].messages[2].content, "resp-gamma");
}

#[test]
fn distill_extract_tampered_manifest_or_partial_fails_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompts_path = dir.path().join("prompts.jsonl");
    let output_path = dir.path().join("tamper.jsonl");
    std::fs::write(&prompts_path, "{\"prompt\":\"p0\"}\n{\"prompt\":\"p1\"}\n").expect("write");

    let args1 = make_args(&prompts_path, &output_path);
    let t1 = MockTransport::new(vec![
        chat_ok("teacher-7b", "r0"),
        Err(CliError::NetworkError("stop".to_string())),
    ]);
    assert!(extract_with_transport(&args1, &t1).is_err());

    // Case 1: Modified prompt file on --resume fails closed
    std::fs::write(
        &prompts_path,
        "{\"prompt\":\"p0\"}\n{\"prompt\":\"p1-modified\"}\n",
    )
    .expect("modify prompt");
    let mut resume_args = make_args(&prompts_path, &output_path);
    resume_args.resume = true;
    let err = extract_with_transport(&resume_args, &MockTransport::new(vec![]))
        .expect_err("modified prompt must fail closed");
    assert!(err.to_string().contains("mismatch"), "{err}");

    // Restore original prompt file, then tamper partial journal prompt_sha256
    std::fs::write(&prompts_path, "{\"prompt\":\"p0\"}\n{\"prompt\":\"p1\"}\n").expect("restore");
    let partial_path = sidecar_path(&output_path, ".partial.jsonl");
    let tampered = PartialRecord {
        ordinal: 0,
        prompt_sha256: "0".repeat(64),
        response_text: "r0".to_string(),
        response_sha256: sha256_hex(b"r0"),
        model: "teacher-7b".to_string(),
        resolved_model_id: "teacher-7b".to_string(),
        protocol: "chat_completions".to_string(),
    };
    std::fs::write(
        &partial_path,
        format!("{}\n", serde_json::to_string(&tampered).expect("ser")),
    )
    .expect("tamper partial");
    let err2 = extract_with_transport(&resume_args, &MockTransport::new(vec![]))
        .expect_err("mismatched (ordinal, prompt_sha256) must fail closed");
    assert!(
        err2.to_string().contains("prompt_sha256 mismatch"),
        "{err2}"
    );
}

// ==================== SPDX 2.3 Receipt & Zero-Secret Leakage Test ====================

#[test]
fn distill_extract_spdx_receipt_matches_hashes_and_leaks_zero_secrets() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompts_path = dir.path().join("prompts.jsonl");
    let output_path = dir.path().join("corpus.jsonl");
    let prompts_bytes = b"{\"prompt\":\"hello world\"}\n";
    std::fs::write(&prompts_path, prompts_bytes).expect("write prompts");

    let secret_env = "APR_TEST_DISTILL_EXTRACT_SECRET_KEY";
    let secret_val = "sk-super-secret-do-not-leak-987654321";
    std::env::set_var(secret_env, secret_val);

    let mut args = make_args(&prompts_path, &output_path);
    args.api_key_env = Some(FreeText::from(secret_env.to_string()));
    let transport = MockTransport::new(vec![chat_ok("teacher-7b-2026", "hello back")]);

    let summary = extract_with_transport(&args, &transport).expect("extract");
    std::env::remove_var(secret_env);

    let seen_keys = transport.seen_api_keys.lock().expect("lock");
    assert_eq!(seen_keys.as_slice(), &[Some(secret_val.to_string())]);

    let output_bytes = std::fs::read(&output_path).expect("read output");
    let expected_output_sha = sha256_hex(&output_bytes);
    let expected_prompts_sha = sha256_hex(prompts_bytes);
    assert_eq!(
        summary.output_sha256.as_deref(),
        Some(expected_output_sha.as_str())
    );

    let spdx_path = sidecar_path(&output_path, ".spdx.json");
    let spdx_text = std::fs::read_to_string(&spdx_path).expect("read spdx");
    let spdx: Value = serde_json::from_str(&spdx_text).expect("parse spdx");
    assert_eq!(spdx["spdxVersion"], "SPDX-2.3");
    assert_eq!(spdx["dataLicense"], "CC0-1.0");
    assert_eq!(spdx["SPDXID"], "SPDXRef-DOCUMENT");
    assert_eq!(spdx["packages"][0]["licenseConcluded"], "Apache-2.0");
    assert_eq!(spdx["packages"][0]["licenseDeclared"], "Apache-2.0");
    assert_eq!(
        spdx["packages"][0]["checksums"][0]["checksumValue"],
        expected_output_sha
    );
    assert_eq!(
        spdx["packages"][1]["checksums"][0]["checksumValue"],
        expected_prompts_sha
    );

    // Ensure secret never appears in output, manifest, partial journal, or SPDX receipt
    for path in [
        output_path,
        spdx_path,
        sidecar_path(args.output.as_path(), ".manifest.json"),
        sidecar_path(args.output.as_path(), ".partial.jsonl"),
    ] {
        let content = std::fs::read_to_string(&path).expect("read artifact");
        assert!(
            !content.contains(secret_val),
            "API key leaked into {}",
            path.display()
        );
    }
}

#[test]
fn distill_extract_plan_mode_validates_without_calling_teacher() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompts_path = dir.path().join("prompts.jsonl");
    let output_path = dir.path().join("plan.jsonl");
    std::fs::write(&prompts_path, "{\"prompt\":\"hello\"}\n").expect("write");

    let mut args = make_args(&prompts_path, &output_path);
    args.plan = true;
    let transport = MockTransport::new(vec![]);
    let summary = extract_with_transport(&args, &transport).expect("plan succeeds");
    assert!(summary.plan_only);
    assert_eq!(summary.total_prompts, 1);
    assert_eq!(transport.calls(), 0);
    assert!(!output_path.exists());
}

// ==================== CLI Parsing & Backwards Compatibility Tests ====================

#[test]
fn distill_extract_cli_parse_and_backwards_compat() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            // 1. New `apr distill extract ...` subcommand
            let cli_extract = crate::Cli::try_parse_from([
                "apr",
                "distill",
                "extract",
                "--prompts",
                "prompts.jsonl",
                "-o",
                "out.jsonl",
                "--endpoint",
                "http://127.0.0.1:8080/v1/chat/completions",
                "--model",
                "qwen2.5-7b",
                "--protocol",
                "chat_completions",
                "--resume",
            ])
            .expect("extract subcommand must parse");
            match cli_extract.command.as_ref() {
                crate::Commands::ModelOps(crate::ModelOpsCommands::Distill {
                    action: Some(crate::DistillAction::Extract(a)),
                    ..
                }) => {
                    assert_eq!(a.model.as_str(), "qwen2.5-7b");
                    assert!(a.resume);
                }
                other => panic!("expected Distill::Extract, got {other:?}"),
            }
            // Validate gate must not require a .apr teacher file for `extract`
            assert!(
                crate::extract_model_paths(cli_extract.command.as_ref()).is_empty(),
                "distill extract must not trigger .apr teacher contract validation"
            );

            // 2. Existing `apr distill teacher.apr --student s.apr` remains 100% backwards-compatible
            let cli_legacy =
                crate::Cli::try_parse_from(["apr", "distill", "teacher.apr", "--student", "s.apr"])
                    .expect("legacy distill syntax must parse");
            match cli_legacy.command.as_ref() {
                crate::Commands::ModelOps(crate::ModelOpsCommands::Distill {
                    action: None,
                    teacher: Some(t),
                    student: Some(s),
                    ..
                }) => {
                    assert_eq!(t.as_path(), Path::new("teacher.apr"));
                    assert_eq!(s.as_path(), Path::new("s.apr"));
                }
                other => panic!("expected legacy Distill, got {other:?}"),
            }
            assert_eq!(
                crate::extract_model_paths(cli_legacy.command.as_ref()),
                vec![PathBuf::from("teacher.apr")]
            );
        })
        .expect("spawn")
        .join()
        .expect("cli parse test panicked");
}

#[test]
fn distill_extract_endpoint_and_resolved_ip_block_ssrf_and_dns_rebinding() {
    // Disallowed IPs rejected even with --allow-remote + https://
    for bad in [
        "https://169.254.169.254/latest/meta-data/",
        "https://[::ffff:169.254.169.254]/v1/chat/completions",
        "https://[fe80::1]/v1/chat/completions",
        "https://[fd00:ec2::254]/latest/meta-data/",
        "https://0.0.0.0:8443/v1/chat/completions",
        "https://[::]:8443/v1/chat/completions",
        "https://[::ffff:0.0.0.0]:8443/v1/chat/completions",
        "https://0.0.0.1:8443/v1/chat/completions",
        "https://100.100.100.200/latest/meta-data/",
        "https://[64:ff9b::169.254.169.254]/v1/chat/completions",
        "http://127.0.0.1:0/v1/chat/completions",
    ] {
        assert!(
            validate_teacher_endpoint(bad, true).is_err(),
            "expected SSRF/port-0 rejection for {bad}"
        );
    }

    // Connect-time IP policy: remote hostname rebinding to loopback & off-host localhost must fail closed
    assert!(validate_resolved_ip("127.0.0.1".parse().unwrap(), true, false).is_err());
    assert!(validate_resolved_ip("::1".parse().unwrap(), true, false).is_err());
    assert!(validate_resolved_ip("::ffff:127.0.0.1".parse().unwrap(), true, false).is_err());
    assert!(validate_resolved_ip("169.254.169.254".parse().unwrap(), true, false).is_err());
    assert!(validate_resolved_ip("10.0.0.5".parse().unwrap(), true, true).is_err());
    assert!(validate_resolved_ip("1.1.1.1".parse().unwrap(), true, true).is_err());
    assert!(validate_resolved_ip("1.1.1.1".parse().unwrap(), false, true).is_err());
    assert!(validate_resolved_ip("127.0.0.1".parse().unwrap(), false, true).is_ok());
    assert!(validate_resolved_ip("1.1.1.1".parse().unwrap(), true, false).is_ok());

    // Parenthesized SPDX 2.3 compound license expression accepted
    assert!(validate_spdx_license("(Apache-2.0 OR MIT)").is_ok());
}

#[cfg(unix)]
#[test]
fn distill_extract_rejects_dangling_sidecar_symlinks_and_dir_target_upfront() {
    use std::os::unix::fs::symlink;

    let tmp = tempfile::tempdir().expect("tempdir");
    let prompts = tmp.path().join("prompts.jsonl");
    std::fs::write(&prompts, "{\"prompt\":\"hello\"}\n").expect("write prompts");

    // 1. Dangling symlink on <output>.spdx.json must fail BEFORE any teacher call
    let out = tmp.path().join("corpus.jsonl");
    let spdx = sidecar_path(&out, ".spdx.json");
    symlink(tmp.path().join("does-not-exist"), &spdx).expect("symlink spdx");

    let args = DistillExtractArgs {
        prompts: InputFile::from(prompts.clone()),
        output: OutputPath::from(out.clone()),
        endpoint: FreeText::from("http://127.0.0.1:8080/v1/chat/completions"),
        model: FreeText::from("qwen2.5-7b"),
        protocol: FreeText::from("chat_completions"),
        system: None,
        api_key_env: None,
        spdx_license: FreeText::from("Apache-2.0"),
        allow_remote: false,
        resume: false,
        timeout_secs: 5,
        max_retries: 0,
        plan: false,
    };

    let transport = MockTransport::new(vec![chat_ok("qwen2.5-7b", "hi")]);
    let err =
        extract_with_transport(&args, &transport).expect_err("must reject dangling spdx symlink");
    assert!(
        format!("{err}").contains("symlink"),
        "unexpected error: {err}"
    );
    assert_eq!(
        transport.calls(),
        0,
        "must fail before calling teacher transport"
    );
    assert!(
        !out.exists(),
        "must not publish corpus when spdx sidecar is a symlink"
    );

    // 2. Directory output target rejected upfront
    let out_dir = tmp.path().join("out_is_dir");
    std::fs::create_dir(&out_dir).expect("mkdir");
    let mut dir_args = args;
    dir_args.output = OutputPath::from(out_dir);
    let err_dir =
        extract_with_transport(&dir_args, &transport).expect_err("must reject directory target");
    assert!(
        format!("{err_dir}").contains("directory"),
        "unexpected error: {err_dir}"
    );
}
