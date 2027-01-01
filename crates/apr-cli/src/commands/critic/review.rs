//! 3-pass shadow quorum review client (`contracts`, `concurrency`, `security`)
//! over `ureq 3.4`.
//!
//! Parses every completion strictly through `envelope::parse_wire_envelope` and
//! `envelope::validate_report_semantics` (never substring matching), logs
//! structured audit rows to `shadow-ledger.jsonl`, and defaults to zero-weight
//! shadow mode (exit `0` unless `--enforce` is passed).

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::envelope::{
    parse_diff_post_image_lines, parse_wire_envelope, validate_report_semantics,
};

const REVIEW_PASSES: [&str; 3] = ["contracts", "concurrency", "security"];

#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    temperature: f32,
    max_tokens: u32,
    messages: Vec<ChatMessage>,
}

#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: AssistantMsg,
}

#[derive(Debug, Deserialize)]
struct AssistantMsg {
    content: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PassOutcome {
    pub pass: String,
    pub verdict: String,
    pub blocked: bool,
    pub envelope_valid: bool,
    pub think_tokens: usize,
    pub finding_count: usize,
    pub parse_error: Option<String>,
    pub raw_completion: String,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ReviewOutcome {
    pub passes: Vec<PassOutcome>,
    pub any_validated_block: bool,
}

/// Evaluate a raw completion string for one pass using the Stage-0 wire-envelope
/// parser and semantic validator (never substring matching).
pub fn evaluate_pass_completion(
    pass: &str,
    raw_completion: &str,
    diff_context: Option<&str>,
) -> PassOutcome {
    let diff_map = diff_context.map(parse_diff_post_image_lines);
    match parse_wire_envelope(raw_completion, true) {
        Ok((think_tokens, report)) => {
            if report.pass != pass {
                return PassOutcome {
                    pass: pass.to_string(),
                    verdict: "INVALID".to_string(),
                    blocked: false,
                    envelope_valid: false,
                    think_tokens,
                    finding_count: report.findings.len(),
                    parse_error: Some(format!(
                        "mismatched pass '{}' (expected '{pass}')",
                        report.pass
                    )),
                    raw_completion: raw_completion.to_string(),
                };
            }
            match validate_report_semantics(&report, diff_map.as_ref()) {
                Ok(()) => {
                    let blocked = report.verdict == "BLOCK";
                    PassOutcome {
                        pass: pass.to_string(),
                        verdict: report.verdict,
                        blocked,
                        envelope_valid: true,
                        think_tokens,
                        finding_count: report.findings.len(),
                        parse_error: None,
                        raw_completion: raw_completion.to_string(),
                    }
                }
                Err(err) => PassOutcome {
                    pass: pass.to_string(),
                    verdict: "INVALID".to_string(),
                    blocked: false,
                    envelope_valid: false,
                    think_tokens,
                    finding_count: report.findings.len(),
                    parse_error: Some(err),
                    raw_completion: raw_completion.to_string(),
                },
            }
        }
        Err(err) => PassOutcome {
            pass: pass.to_string(),
            verdict: "INVALID".to_string(),
            blocked: false,
            envelope_valid: false,
            think_tokens: 0,
            finding_count: 0,
            parse_error: Some(err),
            raw_completion: raw_completion.to_string(),
        },
    }
}

/// Shadow mode always returns `false` (exit 0); `--enforce` fails only when at
/// least one pass produced a Stage-0-validated `BLOCK` verdict.
pub fn should_fail_exit(outcome: &ReviewOutcome, enforce: bool) -> bool {
    enforce && outcome.any_validated_block
}

fn call_chat_pass(
    agent: &ureq::Agent,
    endpoint: &str,
    model: &str,
    pass: &str,
    diff_context: &str,
) -> Result<String, String> {
    let req = ChatRequest {
        model: model.to_string(),
        temperature: 0.0,
        max_tokens: 2048,
        messages: vec![
            ChatMessage {
                role: "system".to_string(),
                content: format!(
                    "You are QWEN4-CRITIC-001 executing pass={pass}. Reasoning effort is set to high. Output <think>\\n...\\n</think>\\n followed strictly by CriticReviewReport JSON."
                ),
            },
            ChatMessage {
                role: "user".to_string(),
                content: diff_context.to_string(),
            },
        ],
    };

    let mut resp = agent
        .post(endpoint)
        .send_json(&req)
        .map_err(|e| format!("{pass} HTTP error: {e}"))?;
    let parsed: ChatResponse = resp
        .body_mut()
        .read_json()
        .map_err(|e| format!("{pass} JSON decode error: {e}"))?;

    parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .ok_or_else(|| format!("{pass} returned empty choices or null content"))
}

/// Dispatch all three review passes (`contracts`, `concurrency`, `security`),
/// validate each completion, and optionally append audit lines to `ledger_path`.
/// In shadow mode (`!enforce`), transient transport errors are recorded as
/// `NOT_RUN` pass rows instead of aborting the quorum.
pub fn run_three_pass_review(
    endpoint: &str,
    model: &str,
    diff_context: &str,
    ledger_path: Option<&Path>,
    enforce: bool,
) -> Result<ReviewOutcome, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(45)))
        .build()
        .into();

    let mut passes = Vec::with_capacity(REVIEW_PASSES.len());
    let mut any_validated_block = false;

    for pass in REVIEW_PASSES {
        let outcome = match call_chat_pass(&agent, endpoint, model, pass, diff_context) {
            Ok(raw) => evaluate_pass_completion(pass, &raw, Some(diff_context)),
            Err(err) if !enforce => PassOutcome {
                pass: pass.to_string(),
                verdict: "NOT_RUN".to_string(),
                blocked: false,
                envelope_valid: false,
                think_tokens: 0,
                finding_count: 0,
                parse_error: Some(err),
                raw_completion: String::new(),
            },
            Err(err) => return Err(err),
        };
        if outcome.envelope_valid && outcome.blocked {
            any_validated_block = true;
        }
        if let Some(lp) = ledger_path {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(lp)
                .map_err(|e| format!("open ledger {}: {e}", lp.display()))?;
            let line = serde_json::to_string(&outcome)
                .map_err(|e| format!("serialize ledger row: {e}"))?;
            writeln!(file, "{line}").map_err(|e| format!("write ledger: {e}"))?;
        }
        passes.push(outcome);
    }

    Ok(ReviewOutcome {
        passes,
        any_validated_block,
    })
}
