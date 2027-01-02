// #10159: Constrained (--json-schema / --grammar) and --thinking batch inference helpers.
// Included into `batch.rs` to keep file size and per-function complexity bounded.

impl BatchModel {
    fn generate_constrained(
        &mut self,
        input_tokens: &[u32],
        config: &crate::gguf::QuantizedGenerateConfig,
        constraint: &mut dyn crate::constrain::TokenConstraint,
    ) -> std::result::Result<(Vec<u32>, bool, crate::session::ConstrainedStop), RealizarError> {
        #[cfg(feature = "cuda")]
        if let Some(ref mut gpu) = self.gpu {
            let (turn, stop) = gpu.generate_constrained(input_tokens, config, constraint)?;
            return Ok((turn.tokens, turn.used_gpu, stop));
        }

        if let Some(ref mut cpu) = self.cpu {
            let (turn, stop) = cpu.generate_constrained(input_tokens, config, constraint)?;
            return Ok((turn.tokens, false, stop));
        }

        Err(RealizarError::InferenceError(
            "No model available".to_string(),
        ))
    }

    fn generate_until_think_close(
        &mut self,
        input_tokens: &[u32],
        config: &crate::gguf::QuantizedGenerateConfig,
        decode: &dyn Fn(&[u32]) -> String,
    ) -> std::result::Result<(Vec<u32>, bool, bool), RealizarError> {
        let mut gen_tokens = Vec::new();
        let mut found_close = false;
        let mut on_token = |tok: u32| -> bool {
            gen_tokens.push(tok);
            if decode(&gen_tokens).contains("</think>") {
                found_close = true;
                false
            } else {
                true
            }
        };

        #[cfg(feature = "cuda")]
        if let Some(ref mut gpu) = self.gpu {
            let turn = gpu.generate(input_tokens, config, &mut on_token)?;
            return Ok((turn.tokens, turn.used_gpu, found_close));
        }

        if let Some(ref mut cpu) = self.cpu {
            let turn = cpu.generate(input_tokens, config, &mut on_token)?;
            return Ok((turn.tokens, false, found_close));
        }

        Err(RealizarError::InferenceError(
            "No model available".to_string(),
        ))
    }
}

fn batch_chatml_prompt(prompt: &str) -> Result<String> {
    Ok(format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    ))
}

fn extract_think_body(raw_seg1: &str) -> String {
    let before_close = raw_seg1.split("</think>").next().unwrap_or("");
    let stripped = before_close
        .trim_start()
        .strip_prefix("<think>")
        .unwrap_or(before_close);
    stripped.trim().to_string()
}

fn validate_constrained_output(
    req: &crate::constrain::ConstraintRequest,
    text: &str,
    stop: crate::session::ConstrainedStop,
    max_tokens: usize,
) -> std::result::Result<(), String> {
    use crate::constrain::{second_reader, ConstraintError, ConstraintRequest};
    use crate::session::ConstrainedStop;

    if stop == ConstrainedStop::Length {
        return Err(ConstraintError::Truncated { max_tokens }.to_string());
    }
    if let ConstraintRequest::JsonSchema(schema) = req {
        second_reader(schema, text).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_two_segment_constrained_prompt<D>(
    batch_model: &mut BatchModel,
    input_tokens: &[u32],
    gen_config: &crate::gguf::QuantizedGenerateConfig,
    req: &crate::constrain::ConstraintRequest,
    env: &crate::constrain::ConstraintEnv,
    decode: &D,
) -> std::result::Result<(String, usize, bool), String>
where
    D: Fn(&[u32]) -> String,
{
    use crate::constrain::ConstraintError;

    let max_tokens = gen_config.max_tokens;
    let (seg1_tokens, used_gpu1, found_close) = batch_model
        .generate_until_think_close(input_tokens, gen_config, &|toks| decode(toks))
        .map_err(|e| e.to_string())?;
    let seg1_gen = &seg1_tokens[input_tokens.len()..];
    if !found_close {
        if seg1_gen.len() >= max_tokens {
            return Err(ConstraintError::Truncated { max_tokens }.to_string());
        }
        return Err(ConstraintError::Violation(
            "thinking segment ended without </think> before constrained tail".to_string(),
        )
        .to_string());
    }

    let remaining = max_tokens.saturating_sub(seg1_gen.len());
    if remaining == 0 {
        return Err(ConstraintError::Truncated { max_tokens }.to_string());
    }

    let think_body = extract_think_body(&decode(seg1_gen));
    let mut seg2_config = gen_config.clone();
    seg2_config.max_tokens = remaining;
    let mut constraint = req.compile(env).map_err(|e| e.to_string())?;
    let (seg2_tokens, used_gpu2, stop) = batch_model
        .generate_constrained(&seg1_tokens, &seg2_config, constraint.as_mut())
        .map_err(|e| e.to_string())?;
    let seg2_gen = &seg2_tokens[seg1_tokens.len()..];
    let json_tail = decode(seg2_gen);
    let trimmed_tail = json_tail.trim();
    validate_constrained_output(req, trimmed_tail, stop, remaining)?;

    let combined = format!("<think>\n{think_body}\n</think>\n{trimmed_tail}");
    Ok((
        combined,
        seg1_gen.len() + seg2_gen.len(),
        used_gpu1 || used_gpu2,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_constrained_batch_prompt<D>(
    batch_model: &mut BatchModel,
    config: &BatchInferenceConfig,
    chat_prompt: &str,
    input_tokens: &[u32],
    gen_config: &crate::gguf::QuantizedGenerateConfig,
    req: &crate::constrain::ConstraintRequest,
    env: &crate::constrain::ConstraintEnv,
    decode: &D,
) -> std::result::Result<(String, usize, bool), String>
where
    D: Fn(&[u32]) -> String,
{
    let two_segment = config.thinking == Some(true) || prompt_opens_thinking(chat_prompt);
    if two_segment {
        return run_two_segment_constrained_prompt(
            batch_model,
            input_tokens,
            gen_config,
            req,
            env,
            decode,
        );
    }

    let mut constraint = req.compile(env).map_err(|e| e.to_string())?;
    let (tokens, used_gpu, stop) = batch_model
        .generate_constrained(input_tokens, gen_config, constraint.as_mut())
        .map_err(|e| e.to_string())?;
    let generated = &tokens[input_tokens.len()..];
    let text = decode(generated);
    validate_constrained_output(req, &text, stop, gen_config.max_tokens)?;
    Ok((text, generated.len(), used_gpu))
}

fn load_apr_chat_template(model_path: &std::path::Path) -> (String, Option<String>) {
    if !model_path.extension().is_some_and(|e| e == "apr") {
        return (String::new(), None);
    }
    match crate::apr::AprV2Model::load(model_path) {
        Ok(model) => {
            let meta = model.metadata();
            let arch = meta.architecture.clone().unwrap_or_default();
            let tmpl = meta
                .extra
                .get("tokenizer.chat_template")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            (arch, tmpl)
        },
        Err(_) => (String::new(), None),
    }
}

fn format_apr_batch_prompt(
    model_name: &str,
    apr_arch: &str,
    own_template: Option<&str>,
    prompt: &str,
    thinking: Option<bool>,
) -> Result<String> {
    use crate::chat_template::{format_messages, official_or_legacy, render_official, ChatMessage};

    let has_chat_template = own_template.is_some();
    let lower = model_name.to_lowercase();
    let filename_instruct = lower.contains("instruct") || lower.contains("-chat");
    if has_chat_template || filename_instruct {
        let hint = apr_arch_to_template_hint(apr_arch, model_name);
        let messages = [ChatMessage::user(prompt)];
        let msgs = &messages;
        let own = own_template
            .map(|tpl| move |t: Option<bool>| render_official(tpl, None, None, msgs, true, t));
        return official_or_legacy(
            own,
            || format_messages(msgs, Some(hint)).unwrap_or_else(|_| prompt.to_string()),
            thinking,
        );
    }
    crate::chat_template::apply_thinking_mode(prompt, thinking)
}

fn write_batch_result<W: std::io::Write>(
    writer: &mut W,
    result: &BatchResult,
    flush: bool,
) -> Result<()> {
    writeln!(
        writer,
        "{}",
        serde_json::to_string(result).unwrap_or_default()
    )
    .map_err(|e| RealizarError::IoError {
        message: format!("Write error: {e}"),
    })?;
    if flush {
        writer.flush().map_err(|e| RealizarError::IoError {
            message: format!("Flush error: {e}"),
        })?;
    }
    Ok(())
}

fn batch_error_result(task_id: Option<String>, error: String, inference_ms: f64) -> BatchResult {
    BatchResult {
        task_id,
        text: String::new(),
        tokens_generated: 0,
        tok_per_sec: 0.0,
        inference_ms: (inference_ms * 100.0).round() / 100.0,
        used_gpu: false,
        error: Some(error),
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_batch_prompt<D>(
    batch_model: &mut BatchModel,
    config: &BatchInferenceConfig,
    chat_prompt: &str,
    input_tokens: &[u32],
    gen_config: &crate::gguf::QuantizedGenerateConfig,
    constraint_env: Option<&crate::constrain::ConstraintEnv>,
    decode: &D,
) -> std::result::Result<(String, usize, bool), String>
where
    D: Fn(&[u32]) -> String,
{
    match (config.constraint.as_ref(), constraint_env) {
        (Some(req), Some(env)) => {
            return run_constrained_batch_prompt(
                batch_model,
                config,
                chat_prompt,
                input_tokens,
                gen_config,
                req,
                env,
                decode,
            );
        },
        (Some(_), None) => {
            return Err(crate::constrain::ConstraintError::UnsupportedPath {
                path: "batch-no-constraint-env".to_string(),
                removed_by: "compiled ConstraintEnv missing for constrained batch prompt"
                    .to_string(),
            }
            .to_string());
        },
        (None, _) => {},
    }
    let input_token_count = input_tokens.len();
    batch_model
        .generate(input_tokens, gen_config)
        .map(|(tokens, used_gpu)| {
            let generated = &tokens[input_token_count..];
            let raw_text = decode(generated);
            let text = clean_model_output(&raw_text);
            (text, generated.len(), used_gpu)
        })
        .map_err(|e| format!("{e}"))
}

fn record_batch_outcome(
    stats: &mut BatchStats,
    task_id: Option<String>,
    outcome: std::result::Result<(String, usize, bool), String>,
    inference_ms: f64,
) -> BatchResult {
    match outcome {
        Ok((text, generated_count, used_gpu)) => {
            let tps = tok_per_sec(generated_count, inference_ms);
            stats.successful += 1;
            stats.total_tokens_generated += generated_count;
            stats.total_inference_ms += inference_ms;
            BatchResult {
                task_id,
                text,
                tokens_generated: generated_count,
                tok_per_sec: (tps * 10.0).round() / 10.0,
                inference_ms: (inference_ms * 100.0).round() / 100.0,
                used_gpu,
                error: None,
            }
        },
        Err(error) => {
            stats.failed += 1;
            batch_error_result(task_id, error, inference_ms)
        },
    }
}
