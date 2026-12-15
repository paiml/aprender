//! Instruction-following corpus loader for generative fine-tuning (GH-371)
//!
//! Loads JSONL files with `{"instruction": "...", "response": "..."}` format
//! for causal language model fine-tuning.
//!
//! # Contract
//!
//! - F-INST-001: Each sample must have non-empty instruction and response
//! - F-INST-002: Total token count (prompt + response) must fit max_seq_len

use crate::finetune::format_messages::sample_from_messages;
use crate::finetune::format_sharegpt::sample_from_sharegpt;
use serde::Deserialize;
use std::path::Path;

/// A single instruction-response training sample.
#[derive(Debug, Clone, Deserialize)]
pub struct InstructSample {
    /// The instruction/prompt text
    pub instruction: String,
    /// The expected response/completion
    pub response: String,
    /// Optional system prompt override
    #[serde(default)]
    pub system: Option<String>,
    /// Optional metadata (source corpus, complexity, etc.)
    #[serde(default)]
    pub metadata: Option<InstructMetadata>,
}

/// Optional metadata for an instruction sample.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct InstructMetadata {
    /// Source corpus name
    #[serde(default)]
    pub source: Option<String>,
    /// Libraries used in the response
    #[serde(default)]
    pub libraries: Vec<String>,
    /// Estimated complexity (1-10)
    #[serde(default)]
    pub complexity: Option<u32>,
}

/// Name of the chat template that [`format_chat_prompt`] applies. The training
/// startup line prints it, so change it only together with that format.
pub const CHAT_TEMPLATE_NAME: &str = "chatml";

/// Chat template (`ChatMl` or `Qwen4Exp`) for response-only masking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstructChatTemplate {
    ChatMl,
    Qwen4Exp,
}

impl InstructChatTemplate {
    /// Infer template from HF `model_type` or `architectures`.
    #[must_use]
    pub fn from_model_metadata(mt: Option<&str>, arch: Option<&str>) -> Self {
        let q = matches!(mt, Some("qwen4_exp" | "qwen4_exp_text"))
            || arch == Some("Qwen4ExpForConditionalGeneration");
        [Self::ChatMl, Self::Qwen4Exp][usize::from(q)]
    }
    /// Format `s`; fails on malformed `Qwen4Exp` spans or render errors.
    pub fn format(self, s: &InstructSample) -> crate::Result<(String, String)> {
        if self == Self::ChatMl {
            return Ok(format_chat_prompt(s));
        }
        aprender::text::chat_template::qwen4_turn(s.system.as_deref(), &s.instruction, &s.response)
            .map_err(|e| crate::Error::Validation(format!("qwen4_exp: {e}")))
    }
}

/// Format an instruction sample as a Qwen chat prompt.
///
/// Uses the `<|im_start|>` / `<|im_end|>` template that Qwen2.5 models expect.
///
/// Returns (prompt_text, response_text) where:
/// - prompt_text includes an optional `<|im_start|>system` turn (only when
///   `sample.system` is non-empty) + user + assistant prefix
/// - response_text is the completion + `<|im_end|>`
#[must_use]
pub fn format_chat_prompt(sample: &InstructSample) -> (String, String) {
    let prompt = match sample.system.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(system) => format!(
            "<|im_start|>system\n{system}<|im_end|>\n\
             <|im_start|>user\n{}<|im_end|>\n\
             <|im_start|>assistant\n",
            sample.instruction
        ),
        None => format!(
            "<|im_start|>user\n{}<|im_end|>\n\
             <|im_start|>assistant\n",
            sample.instruction
        ),
    };

    let response = format!("{}<|im_end|>", sample.response);

    (prompt, response)
}

/// Corpus statistics for instruction samples.
#[derive(Debug, Clone)]
pub struct InstructCorpusStats {
    /// Total number of samples
    pub total: usize,
    /// Average instruction length (chars)
    pub avg_instruction_len: usize,
    /// Average response length (chars)
    pub avg_response_len: usize,
    /// Samples with system prompt override
    pub with_system: usize,
    /// Unique source corpora
    pub sources: Vec<String>,
}

/// Load instruction corpus from JSONL file.
///
/// Each line is `{"instruction": "...", "response": "..."}`.
///
/// # Contract (F-INST-001)
/// All samples must have non-empty instruction and response.
///
/// # Errors
/// Returns error if file cannot be read or contains invalid samples.
pub fn load_instruct_corpus(path: &Path) -> crate::Result<Vec<InstructSample>> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| crate::Error::Io(format!("Corpus file not found: {}: {e}", path.display())))?;

    let mut samples = Vec::new();
    for (line_num, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let sample = parse_instruct_line(line).map_err(|e| {
            crate::Error::ConfigError(format!("Invalid JSONL at line {}: {e}", line_num + 1))
        })?;

        // F-INST-001: non-empty validation
        if sample.instruction.trim().is_empty() {
            return Err(crate::Error::ConfigError(format!(
                "F-INST-001: empty instruction at line {}",
                line_num + 1,
            )));
        }
        if sample.response.trim().is_empty() {
            return Err(crate::Error::ConfigError(format!(
                "F-INST-001: empty response at line {}",
                line_num + 1,
            )));
        }

        samples.push(sample);
    }

    Ok(samples)
}

/// Compute corpus statistics.
pub fn instruct_corpus_stats(samples: &[InstructSample]) -> InstructCorpusStats {
    if samples.is_empty() {
        return InstructCorpusStats {
            total: 0,
            avg_instruction_len: 0,
            avg_response_len: 0,
            with_system: 0,
            sources: Vec::new(),
        };
    }

    let total_inst_len: usize = samples.iter().map(|s| s.instruction.len()).sum();
    let total_resp_len: usize = samples.iter().map(|s| s.response.len()).sum();
    let with_system = samples.iter().filter(|s| s.system.is_some()).count();

    let mut sources: Vec<String> =
        samples.iter().filter_map(|s| s.metadata.as_ref()?.source.clone()).collect();
    sources.sort();
    sources.dedup();

    InstructCorpusStats {
        total: samples.len(),
        avg_instruction_len: total_inst_len / samples.len(),
        avg_response_len: total_resp_len / samples.len(),
        with_system,
        sources,
    }
}

/// Parses one instruct JSONL line (FT-11a). A row with `response` parses as it always
/// has. A row with `output` and no `response` is Alpaca: the output is the response, and
/// a non-empty `input` is appended to the instruction after a blank line. A row with
/// neither is an error. A row with `conversations` is ShareGPT and a row with `messages` is
/// OpenAI chat; both go through their converters (`format_sharegpt`, `format_messages`).
pub fn parse_instruct_line(line: &str) -> Result<InstructSample, String> {
    // Derived deserializers refuse duplicate keys; a `serde_json::Value` keeps the last one.
    // So every shape is parsed through a typed struct, never through `Value`.
    #[derive(Deserialize)]
    struct Probe {
        response: Option<serde_json::Value>,
        output: Option<serde_json::Value>,
        conversations: Option<serde_json::Value>,
        messages: Option<serde_json::Value>,
    }
    let probe: Probe = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if probe.response.is_some() {
        return serde_json::from_str(line).map_err(|e| e.to_string());
    }
    // Chat routing only for rows with no `output`: an Alpaca row may carry extra
    // `messages` / `conversations` metadata and must keep loading as Alpaca.
    if probe.output.is_none() {
        if probe.conversations.is_some() {
            return sample_from_sharegpt(line);
        }
        if probe.messages.is_some() {
            return sample_from_messages(line);
        }
    }

    #[derive(Deserialize)]
    struct AlpacaRow {
        instruction: String,
        #[serde(default)]
        input: Option<String>,
        output: Option<String>,
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        metadata: Option<InstructMetadata>,
    }
    let row: AlpacaRow = serde_json::from_str(line).map_err(|e| format!("alpaca row: {e}"))?;
    let output = row.output.ok_or("row has neither response nor output")?;
    let input = row.input.unwrap_or_default();
    let instruction = if input.trim().is_empty() {
        row.instruction
    } else {
        format!("{}\n\n{input}", row.instruction)
    };
    Ok(InstructSample { instruction, response: output, system: row.system, metadata: row.metadata })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_load_instruct_corpus() {
        let mut f = NamedTempFile::new().expect("valid");
        writeln!(
            f,
            r#"{{"instruction": "Write hello world", "response": "print('hello world')"}}"#
        )
        .expect("valid");
        writeln!(f, r#"{{"instruction": "Sort a list", "response": "sorted(lst)"}}"#)
            .expect("valid");

        let samples = load_instruct_corpus(f.path()).expect("valid");
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].instruction, "Write hello world");
        assert_eq!(samples[1].response, "sorted(lst)");
    }

    #[test]
    fn test_empty_instruction_rejected() {
        let mut f = NamedTempFile::new().expect("valid");
        writeln!(f, r#"{{"instruction": "", "response": "some code"}}"#).expect("valid");

        let result = load_instruct_corpus(f.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("F-INST-001"));
    }

    #[test]
    fn test_empty_response_rejected() {
        let mut f = NamedTempFile::new().expect("valid");
        writeln!(f, r#"{{"instruction": "Do something", "response": "  "}}"#).expect("valid");

        let result = load_instruct_corpus(f.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("F-INST-001"));
    }

    #[test]
    fn test_format_chat_prompt() {
        let sample = InstructSample {
            instruction: "Write a sort function".to_string(),
            response: "def sort(lst):\n    return sorted(lst)".to_string(),
            system: None,
            metadata: None,
        };

        let (prompt, response) = format_chat_prompt(&sample);
        assert!(!prompt.contains("<|im_start|>system"));
        assert!(prompt.starts_with("<|im_start|>user\n"));
        assert!(prompt.contains("Write a sort function"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
        assert!(response.contains("def sort(lst)"));
        assert!(response.ends_with("<|im_end|>"));
    }

    #[test]
    fn test_format_chat_prompt_custom_system() {
        let sample = InstructSample {
            instruction: "test".to_string(),
            response: "ok".to_string(),
            system: Some("You are a Python expert.".to_string()),
            metadata: None,
        };

        let (prompt, _) = format_chat_prompt(&sample);
        assert!(prompt.starts_with("<|im_start|>system\nYou are a Python expert.<|im_end|>\n"));
    }

    #[test]
    fn falsify_8542_format_chat_prompt_omits_default_system() {
        for sys in [None, Some(String::new()), Some("   ".to_string())] {
            let sample = InstructSample {
                instruction: "What is 2+2?".to_string(),
                response: "4".to_string(),
                system: sys,
                metadata: None,
            };
            let (prompt, response) = format_chat_prompt(&sample);
            assert!(
                !prompt.contains("<|im_start|>system"),
                "must not inject default system turn: {prompt:?}"
            );
            assert!(
                !prompt.contains("programming assistant"),
                "must not inject hardcoded programming assistant prompt: {prompt:?}"
            );
            assert_eq!(prompt, "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n");
            assert_eq!(response, "4<|im_end|>");
        }
    }

    #[test]
    fn test_instruct_corpus_stats() {
        let samples = vec![
            InstructSample {
                instruction: "hello".to_string(),
                response: "world".to_string(),
                system: Some("sys".to_string()),
                metadata: Some(InstructMetadata {
                    source: Some("test".to_string()),
                    ..Default::default()
                }),
            },
            InstructSample {
                instruction: "foo".to_string(),
                response: "bar".to_string(),
                system: None,
                metadata: None,
            },
        ];

        let stats = instruct_corpus_stats(&samples);
        assert_eq!(stats.total, 2);
        assert_eq!(stats.with_system, 1);
        assert_eq!(stats.sources, vec!["test".to_string()]);
    }

    #[test]
    fn test_skip_empty_lines() {
        let mut f = NamedTempFile::new().expect("valid");
        writeln!(f, r#"{{"instruction": "a", "response": "b"}}"#).expect("valid");
        writeln!(f).expect("valid"); // empty line
        writeln!(f, r#"{{"instruction": "c", "response": "d"}}"#).expect("valid");

        let samples = load_instruct_corpus(f.path()).expect("valid");
        assert_eq!(samples.len(), 2);
    }

    #[test]
    fn test_invalid_json_rejected() {
        let mut f = NamedTempFile::new().expect("valid");
        writeln!(f, "not json").expect("valid");

        let result = load_instruct_corpus(f.path());
        assert!(result.is_err());
    }

    #[test]
    fn test_corpus_stats_empty() {
        let stats = instruct_corpus_stats(&[]);
        assert_eq!(stats.total, 0);
        assert_eq!(stats.avg_instruction_len, 0);
    }
}

/// A DPO preference training sample (prompt + chosen + rejected).
/// Contract: dpo-alignment-v1 / preference_data_valid
#[derive(Debug, Clone, serde::Deserialize)]
pub struct PreferenceSample {
    /// The prompt/instruction text
    pub prompt: String,
    /// The preferred (chosen) response
    pub chosen: String,
    /// The rejected response
    pub rejected: String,
}

/// Load preference pairs from JSONL file.
pub fn load_preference_pairs(path: &std::path::Path) -> Result<Vec<PreferenceSample>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let reader = std::io::BufReader::new(file);
    let mut samples = Vec::new();
    for (i, line) in std::io::BufRead::lines(reader).enumerate() {
        let line = line.map_err(|e| format!("Line {i}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let sample: PreferenceSample =
            serde_json::from_str(&line).map_err(|e| format!("Line {i}: {e}"))?;
        // FALSIFY-DPO-002: validate non-empty fields
        if sample.prompt.is_empty() || sample.chosen.is_empty() || sample.rejected.is_empty() {
            return Err(format!("Line {i}: empty prompt/chosen/rejected"));
        }
        samples.push(sample);
    }
    Ok(samples)
}

/// FT-11a: ShareGPT and OpenAI `messages` rows load through `load_instruct_corpus` and
/// yield the same sample as their converter.
#[cfg(test)]
mod sharegpt_messages_tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    const SHAREGPT: &str = r#"{"conversations":[{"from":"system","value":"S"},{"from":"human","value":"Q"},{"from":"gpt","value":"A"}]}"#;
    const MESSAGES: &str = r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}"#;

    #[test]
    fn sharegpt_and_messages_rows_load_as_their_converters() {
        let mut f = NamedTempFile::new().expect("tempfile");
        writeln!(f, "{SHAREGPT}").expect("write");
        writeln!(f, "{MESSAGES}").expect("write");

        let loaded = load_instruct_corpus(f.path()).expect("both shapes must load");
        assert_eq!(loaded.len(), 2);

        let want_sharegpt = sample_from_sharegpt(SHAREGPT).expect("converter");
        let want_messages = sample_from_messages(MESSAGES).expect("converter");
        for (got, want) in loaded.iter().zip([&want_sharegpt, &want_messages]) {
            assert_eq!(got.instruction, want.instruction);
            assert_eq!(got.response, want.response);
            assert_eq!(got.system, want.system);
            assert!(got.metadata.is_none());
        }
        assert_eq!(loaded[0].instruction, "Q");
        assert_eq!(loaded[1].response, "A");
        assert_eq!(loaded[1].system.as_deref(), Some("S"));
    }

    #[test]
    fn malformed_sharegpt_and_messages_rows_are_refused() {
        // gpt before human, and a messages row with no assistant turn.
        let bad_sharegpt =
            r#"{"conversations":[{"from":"gpt","value":"A"},{"from":"human","value":"Q"}]}"#;
        let bad_messages = r#"{"messages":[{"role":"user","content":"Q"}]}"#;
        assert!(parse_instruct_line(bad_sharegpt).is_err());
        assert!(parse_instruct_line(bad_messages).is_err());
    }
}

/// FT-11a: Alpaca rows (`output`, optional `input`) load alongside `response` rows.
#[cfg(test)]
mod alpaca_tests {
    use super::*;

    #[test]
    fn alpaca_row_loads_with_input_appended() {
        let s = parse_instruct_line(r#"{"instruction":"Add","input":"1 2","output":"3"}"#)
            .expect("alpaca row must parse");
        assert_eq!(s.instruction, "Add\n\n1 2");
        assert_eq!(s.response, "3");

        let no_input = parse_instruct_line(r#"{"instruction":"Hi","input":"","output":"Hello"}"#)
            .expect("empty input is not appended");
        assert_eq!(no_input.instruction, "Hi");

        assert!(parse_instruct_line(r#"{"instruction":"Hi"}"#).is_err());
    }

    #[test]
    fn alpaca_row_keeps_system_and_metadata() {
        let s = parse_instruct_line(
            r#"{"instruction":"Hi","output":"Yo","system":"Answer in French","metadata":{"source":"alp","complexity":2}}"#,
        )
        .expect("alpaca row must parse");
        assert_eq!(s.system.as_deref(), Some("Answer in French"));
        let meta = s.metadata.expect("metadata must be kept");
        assert_eq!(meta.source.as_deref(), Some("alp"));
        assert_eq!(meta.complexity, Some(2));
    }

    #[test]
    fn alpaca_row_refuses_non_string_input() {
        let err = parse_instruct_line(r#"{"instruction":"Add","input":[1,2],"output":"3"}"#)
            .expect_err("non-string input must be refused, not dropped");
        assert!(err.contains("expected a string"), "unclear error: {err}");
    }

    #[test]
    fn alpaca_row_with_chat_key_loads_as_alpaca() {
        // Extra `messages` / `conversations` metadata on an Alpaca row must not re-route it.
        for line in [
            r#"{"instruction":"Add","output":"3","messages":[]}"#,
            r#"{"instruction":"Add","output":"3","conversations":[]}"#,
        ] {
            let s = parse_instruct_line(line).expect("alpaca row with chat metadata must load");
            assert_eq!(s.instruction, "Add", "row: {line}");
            assert_eq!(s.response, "3", "row: {line}");
        }
    }

    #[test]
    fn alpaca_row_null_input_is_absent() {
        let s = parse_instruct_line(r#"{"instruction":"Hi","input":null,"output":"Yo"}"#)
            .expect("null input reads as absent");
        assert_eq!(s.instruction, "Hi");
    }

    #[test]
    fn duplicate_keys_are_refused() {
        assert!(
            parse_instruct_line(r#"{"instruction":"a","response":"b","response":"c"}"#).is_err(),
            "duplicate response must be refused"
        );
        assert!(
            parse_instruct_line(r#"{"instruction":"a","output":"b","output":"c"}"#).is_err(),
            "duplicate output must be refused"
        );
        assert!(
            parse_instruct_line(r#"{"instruction":"a","input":"x","input":"y","output":"b"}"#)
                .is_err(),
            "duplicate input must be refused"
        );
    }
}
