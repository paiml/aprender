/// APR-TRACE-001's prompt-token dump. Extracted from `generate_gguf_with_prompt`
/// (#3844) to bring its cognitive complexity under the ratchet's ceiling of 25: a
/// two-`eprintln!` debug block with its own slice arithmetic, inside a function whose
/// job is generation. A no-op unless `--trace` is on.
fn trace_prompt_tokens(trace: bool, model: &realizar::gguf::GGUFModel, prompt_tokens: &[u32]) {
    if !trace {
        return;
    }
    let prompt_len = prompt_tokens.len();
    eprintln!(
        "[APR-TRACE] Prompt tokens ({} tokens): {:?}",
        prompt_len,
        &prompt_tokens[..prompt_len.min(50)]
    );
    let decoded = model.decode(prompt_tokens);
    eprintln!(
        "[APR-TRACE] Decoded: {:?}",
        crate::commands::log_head(&decoded, 200)
    );
}

/// APR-TRACE-001's generated-token dump. Extracted from `generate_gguf_with_prompt`
/// (#3844): a `for` nested inside an `if`, purely for tracing, in the middle of the
/// generation path. A no-op unless `--trace` is on.
fn trace_generated_tokens(trace: bool, model: &realizar::gguf::GGUFModel, new_tokens: &[u32]) {
    if !trace {
        return;
    }
    eprintln!(
        "[APR-TRACE] Generated {} new tokens: {:?}",
        new_tokens.len(),
        &new_tokens[..new_tokens.len().min(50)]
    );
    for (i, &tok) in new_tokens.iter().take(20).enumerate() {
        let decoded = model.decode(&[tok]);
        eprintln!("[APR-TRACE] Token {}: {} -> {:?}", i, tok, decoded);
    }
}

impl ChatSession {

        pub(super) fn generate(&mut self, user_input: &str, config: &ChatConfig) -> String {
            let start = Instant::now();
            // #4609: `generated_on_gpu` is THIS turn's backend. Only a branch that ran on
            // the accelerator sets it, so a CPU turn after a GPU turn must not inherit it.
            self.generated_on_gpu = false;

            let formatted_prompt = match self.build_formatted_prompt(user_input, config) {
                Ok(prompt) => prompt,
                // #3367: a template failure produced no model output either. The turn is
                // printed exactly as before (`[Template error: ...]`, already formatted by
                // `build_formatted_prompt`); only the session's verdict changes.
                Err(e) => {
                    self.had_generate_error = true;
                    return e;
                }
            };

            // For GGUF, use embedded tokenizer directly (correct special token IDs)
            if self.format == ModelFormat::Gguf {
                return self.generate_gguf_response(&formatted_prompt, config, start);
            }

            let prompt_tokens = self.tokenize_prompt(&formatted_prompt, config);

            let result = match self.format {
                ModelFormat::Apr => self.generate_apr(&prompt_tokens, config),
                ModelFormat::SafeTensors | ModelFormat::ShardedSafeTensors => {
                    self.generate_safetensors(&prompt_tokens, config)
                }
                ModelFormat::Demo => Ok(vec![]),
                ModelFormat::Gguf => unreachable!(), // handled above
            };

            let gen_time = start.elapsed();

            match result {
                Ok(output_tokens) => {
                    let new_tokens = Self::strip_prompt_tokens(&output_tokens, &prompt_tokens);
                    self.print_token_stats(new_tokens, gen_time);
                    self.debug_inspect_tokens(new_tokens, config);
                    let raw_response = self.decode_tokens(new_tokens);
                    clean_chat_response(&raw_response)
                }
                Err(e) => render_assistant_turn(Err(e), &mut self.had_generate_error),
            }
        }

        /// The control marks of the loaded file, read once.
        pub(super) fn control_marks(&self) -> &realizar::control_marks::ControlMarks {
            use realizar::control_marks::ControlMarks;

            self.marks.get_or_init(|| {
                self.cached_gguf_mapped.as_ref().map_or_else(
                    || ControlMarks::from_model_file(&self.model_path),
                    |m| ControlMarks::from_gguf(&m.model),
                )
            })
        }

        /// Message text is encoded as text: why this turn cannot be rendered, if the system
        /// prompt, the history or the input spells a control mark of the model.
        pub(super) fn refuse_marked_turn(
            &mut self,
            input: &str,
            config: &ChatConfig,
        ) -> Option<String> {
            use realizar::control_marks::{as_written, refuse_control_marks};

            let own = self
                .cached_gguf_mapped
                .as_ref()
                .is_some_and(|m| m.model.metadata.contains_key("tokenizer.chat_template"));
            let marks = self.control_marks();
            let system = config.system.as_deref().map(|text| ("system", text));
            let history = self.history.iter().map(|m| (&*m.role, &*m.content));
            let turns: Vec<_> = system
                .into_iter()
                .chain(history)
                .chain(std::iter::once(("user", input)))
                .map(|(role, text)| (role, as_written(text, own)))
                .collect();
            let turns = turns.iter().map(|(role, text)| vec![*role, text]);
            let error = refuse_control_marks(marks, &turns.collect::<Vec<_>>(), "").err()?;
            self.had_generate_error = true;
            Some(error)
        }

        /// Build the formatted prompt from conversation history and user input.
        ///
        /// Returns Ok(prompt) or Err(error_string) for template failures.
        fn build_formatted_prompt(
            &self,
            user_input: &str,
            config: &ChatConfig,
        ) -> Result<String, String> {
            let mut messages: Vec<ChatMessage> = Vec::new();

            if let Some(ref system) = config.system {
                messages.push(ChatMessage::system(system));
            }
            messages.extend(self.history.iter().cloned());
            messages.push(ChatMessage::user(user_input));

            // #3990: a GGUF carrying its OWN tokenizer.chat_template is rendered with it -- the same
            // renderer and fallback rule `apr run` uses (realizar::chat_template::official_or_legacy).
            // #3723: `--thinking` is its `enable_thinking`; `on` with no thinking mode is refused.
            let own = self
                .cached_gguf_mapped
                .as_ref()
                .filter(|m| m.model.metadata.contains_key("tokenizer.chat_template"))
                .map(|m| {
                    let msgs = &messages;
                    move |t: Option<bool>| {
                        realizar::chat_template::render_official_for_model(&m.model, msgs, t)
                    }
                });
            let legacy_err = std::cell::RefCell::new(None);
            let formatted_prompt = realizar::chat_template::official_or_legacy(
                own,
                || match self.chat_template.format_conversation(&messages) {
                    Ok(p) => p,
                    Err(e) => {
                        *legacy_err.borrow_mut() = Some(e.to_string());
                        String::new()
                    }
                },
                config.thinking,
            )
            .map_err(|e| format!("[Template error: {}]", e))?;
            if let Some(e) = legacy_err.into_inner() {
                return Err(format!("[Template error: {}]", e));
            }

            if config.trace {
                eprintln!(
                    "[APR-TRACE] Formatted prompt ({} chars):",
                    formatted_prompt.len()
                );
                eprintln!(
                    "[APR-TRACE] {:?}",
                    crate::commands::log_head(&formatted_prompt, 500)
                );
            }

            Ok(formatted_prompt)
        }

        /// Handle the GGUF generation path, returning a cleaned response string.
        fn generate_gguf_response(
            &mut self,
            formatted_prompt: &str,
            config: &ChatConfig,
            start: Instant,
        ) -> String {
            match self.generate_gguf_with_prompt(formatted_prompt, config) {
                Ok(response) => {
                    let gen_time = start.elapsed();
                    let approx_tokens = response.split_whitespace().count().max(1) * 4 / 3;
                    let tps = approx_tokens as f32 / gen_time.as_secs_f32();
                    println!(
                        "{}",
                        format!("[{:.1}s, ~{:.0} tok/s]", gen_time.as_secs_f32(), tps).dimmed()
                    );
                    clean_chat_response(&response)
                }
                Err(e) => render_assistant_turn(Err(e), &mut self.had_generate_error),
            }
        }

        /// Tokenize the formatted prompt using the available tokenizer.
        fn tokenize_prompt(&self, formatted_prompt: &str, config: &ChatConfig) -> Vec<u32> {
            let prompt_tokens: Vec<u32> = if let Some(ref tokenizer) = self.llama_tokenizer {
                tokenizer.encode_with_bos(formatted_prompt)
            } else if let Some(ref tokenizer) = self.qwen_tokenizer {
                tokenizer.encode(formatted_prompt)
            } else {
                formatted_prompt.chars().map(|c| c as u32).collect()
            };

            if config.trace {
                eprintln!(
                    "[APR-TRACE] Prompt tokens ({} tokens): {:?}",
                    prompt_tokens.len(),
                    &prompt_tokens[..prompt_tokens.len().min(50)]
                );
            }

            prompt_tokens
        }

        /// Strip prompt tokens from output, returning only newly generated tokens.
        fn strip_prompt_tokens<'a>(output_tokens: &'a [u32], prompt_tokens: &[u32]) -> &'a [u32] {
            if output_tokens.len() > prompt_tokens.len() {
                &output_tokens[prompt_tokens.len()..]
            } else {
                output_tokens
            }
        }

        /// Print token generation performance stats (GH-262).
        #[allow(clippy::unused_self)]
        fn print_token_stats(&self, new_tokens: &[u32], gen_time: std::time::Duration) {
            let tps = new_tokens.len() as f32 / gen_time.as_secs_f32();
            println!(
                "{}",
                format!(
                    "[{} tokens in {:.1}s = {:.1} tok/s]",
                    new_tokens.len(),
                    gen_time.as_secs_f32(),
                    tps,
                )
                .dimmed()
            );
        }

        /// Print debug token inspection output (only with --inspect flag).
        fn debug_inspect_tokens(&self, new_tokens: &[u32], config: &ChatConfig) {
            if config.inspect {
                if let Some(ref tok) = self.llama_tokenizer {
                    println!(
                        "[DEBUG: first 10 new tokens: {:?}]",
                        &new_tokens[..new_tokens.len().min(10)]
                    );
                    for &id in new_tokens.iter().take(10) {
                        println!("[DEBUG: {} -> {:?}]", id, tok.id_to_token(id));
                    }
                }
            }
        }

        /// Decode token IDs to a string using the available tokenizer.
        fn decode_tokens(&self, tokens: &[u32]) -> String {
            if let Some(ref tokenizer) = self.llama_tokenizer {
                tokenizer.decode(tokens)
            } else if let Some(ref tokenizer) = self.qwen_tokenizer {
                tokenizer.decode(tokens)
            } else {
                tokens
                    .iter()
                    .filter_map(|&t| char::from_u32(t))
                    .collect()
            }
        }

        /// Generate response for GGUF models using the embedded tokenizer
        ///
        /// GGUF models have their own tokenizer with correct special token IDs.
        /// Using LlamaTokenizer/Qwen2BpeTokenizer causes wrong token IDs for:
        /// - `<|im_start|>` (source of truth: `SpecialTokens::qwen2().im_start_id`)
        /// - `<|im_end|>` (source of truth: `SpecialTokens::qwen2().im_end_id`)
        /// - `<|endoftext|>` (source of truth: `SpecialTokens::qwen2().bos_id`)
        ///
        /// GH-224: Uses cached MappedGGUFModel and OwnedQuantizedModelCuda to avoid
        /// re-mmapping and re-uploading weights to VRAM on every message.
        fn generate_gguf_with_prompt(
            &mut self,
            prompt: &str,
            config: &ChatConfig,
        ) -> Result<String, String> {
            use realizar::gguf::{MappedGGUFModel, OwnedQuantizedModel, QuantizedGenerateConfig};

            // GH-224: Use cached MappedGGUFModel for tokenizer, fall back to fresh mmap
            let fresh_mapped;
            let mapped = if let Some(ref m) = self.cached_gguf_mapped {
                m
            } else {
                fresh_mapped = MappedGGUFModel::from_path(&self.model_path)
                    .map_err(|e| format!("Failed to mmap GGUF: {e}"))?;
                &fresh_mapped
            };

            // Encode prompt using GGUF's embedded tokenizer (correct special token IDs)
            let prompt_tokens = mapped
                .model
                .encode(prompt)
                .ok_or_else(|| "Failed to encode prompt with GGUF tokenizer".to_string())?;
            let prompt_len = prompt_tokens.len();

            // APR-TRACE-001: Debug token IDs
            trace_prompt_tokens(config.trace, &mapped.model, &prompt_tokens);

            // C-06 (Meyer DbC): EOS from GGUF metadata, not hardcoded.
            let stop_tokens = mapped
                .model
                .eos_token_id()
                .map(|id| vec![id])
                .unwrap_or_default();

            let gen_config = QuantizedGenerateConfig {
                max_tokens: config.max_tokens,
                temperature: config.temperature,
                top_k: realizar::infer::sampling_top_k(config.temperature, None),
                stop_tokens,
                trace: config.trace,
                ..Default::default()
            };

            // #3595: the Qwen3.5 hybrid is resident — built, uploaded and validated once
            // at load, its decode state carried from the last turn, so a turn prefills
            // only what the history added since.
            if let Some(session) = self.qwen35_session.as_mut() {
                let turn = session
                    .generate(&prompt_tokens, &gen_config, &mut |_| true)
                    .map_err(|e| format!("Qwen3.5 generate failed: {e}"))?;
                // #4609: record the backend that answered, as the moe and dense branches do.
                // Without it every CUDA Qwen3.5 turn reported `ran: cpu, fell_back: true`.
                self.generated_on_gpu = turn.used_gpu;
                if config.trace {
                    eprintln!(
                        "[APR-TRACE] qwen35 session: {} prompt tokens reused, {} prefilled, {} generated on the {}",
                        turn.reused,
                        prompt_len - turn.reused,
                        turn.tokens.len() - prompt_len,
                        if turn.used_gpu { "GPU" } else { "CPU" }
                    );
                }
                if turn.context_capped {
                    eprintln!(
                        "[the reply stopped at the model's declared context of {} tokens; /clear starts a new conversation]",
                        session.context_length()
                    );
                }
                return Ok(mapped.model.decode(&turn.tokens[prompt_len..]));
            }

            // #3987: qwen3moe is served by the ONE dispatch `apr run` uses (#3714), never the
            // dense model (it has no dense FFN). The dispatch tries CUDA unless --no-gpu, prints
            // its reason if the GPU cannot serve, and reports which backend ran -- which is what
            // the chat envelope then says. Per turn it reprocesses the whole history: correct,
            // not fast (no cross-turn KV reuse), accepted for 0.69.1.
            if is_qwen3_moe_gguf(mapped) {
                let model = OwnedQuantizedModel::from_mapped(mapped)
                    .map_err(|e| format!("Failed to create GGUF model: {e}"))?;
                let (output_tokens, used_gpu) =
                    realizar::infer::qwen3_moe_dispatch::run_qwen3_moe_generate_dispatch(
                        mapped,
                        &model,
                        &prompt_tokens,
                        &gen_config,
                        config.force_cpu,
                    )
                    .map_err(|e| format!("qwen3moe generate failed: {e}"))?;
                self.generated_on_gpu = used_gpu;
                let new_tokens = output_tokens.get(prompt_len..).unwrap_or(&[]);
                trace_generated_tokens(config.trace, &mapped.model, new_tokens);
                return Ok(mapped.model.decode(new_tokens));
            }

            // #4268: a dense turn is the one engine: the CUDA session built at load
            // (GH-224), else a CPU session built on the first turn. Either keeps its
            // decode state, so a turn prefills only what the history added. `--trace`
            // with no session yet keeps the instrumented CPU loop below.
            if self.gguf_session.is_some() || !config.trace {
                if self.gguf_session.is_none() {
                    let model = OwnedQuantizedModel::from_mapped(mapped)
                        .map_err(|e| format!("Failed to create GGUF model: {e}"))?;
                    self.gguf_session = Some(realizar::gguf::dense_session::DenseSession::new(
                        realizar::gguf::dense_session::DenseForward::cpu(std::sync::Arc::new(
                            model,
                        )),
                    ));
                }
                let session = self
                    .gguf_session
                    .as_mut()
                    .expect("the dense session was built above");
                let (output_tokens, used_gpu) =
                    realizar::gguf::dense_session::dense_turn(session, &prompt_tokens, &gen_config)
                        .map_err(|e| format!("GGUF generate failed: {e}"))?;
                // #3794: record the backend that actually answered.
                self.generated_on_gpu = used_gpu;
                let new_tokens = output_tokens.get(prompt_len..).unwrap_or(&[]);
                trace_generated_tokens(config.trace, &mapped.model, new_tokens);
                return Ok(mapped.model.decode(new_tokens));
            }

            let output_tokens =
                Self::generate_gguf_cpu_tokens(mapped, &prompt_tokens, &gen_config, config)?;

            let new_tokens = if output_tokens.len() > prompt_len {
                &output_tokens[prompt_len..]
            } else {
                &output_tokens[..]
            };

            let decoded = mapped.model.decode(new_tokens);
            Ok(decoded)
        }

        /// Generation for one dense GGUF chat turn that the cached dense CUDA model did not
        /// serve. Returns the prompt followed by the generated tokens.
        ///
        /// The Qwen3.5 hybrid never reaches here: it is served by the session built at load
        /// (#3595). It used to be served HERE, by `run_qwen35_generate_dispatch` — which
        /// builds, uploads and validates the model for one call — on every turn.
        fn generate_gguf_cpu_tokens(
            mapped: &realizar::gguf::MappedGGUFModel,
            prompt_tokens: &[u32],
            gen_config: &realizar::gguf::QuantizedGenerateConfig,
            config: &ChatConfig,
        ) -> Result<Vec<u32>, String> {
            use realizar::gguf::OwnedQuantizedModel;

                // CPU path — create fresh OwnedQuantizedModel from cached or fresh mapped
                let model = OwnedQuantizedModel::from_mapped(mapped)
                    .map_err(|e| format!("Failed to create GGUF model: {e}"))?;

                // APR-TRACE-001: Use traced generation when --trace is enabled
                if config.trace {
                    use realizar::{InferenceTracer, ModelInfo, TraceConfig};

                    let trace_config = TraceConfig {
                        enabled: true,
                        verbose: false,
                        output: config.trace_output.clone(),
                        ..Default::default()
                    };

                    let mut tracer = InferenceTracer::new(trace_config);
                    tracer.set_model_info(ModelInfo {
                        name: "GGUF Model (CPU)".to_string(),
                        num_layers: model.config().num_layers,
                        hidden_dim: model.config().hidden_dim,
                        vocab_size: model.config().vocab_size,
                        num_heads: model.config().num_heads,
                        quant_type: None,
                    });

                    eprintln!("Warning: CPU traced generation not implemented, using non-traced path");

                    let result = model
                        .generate_with_cache(prompt_tokens, gen_config)
                        .map_err(|e| format!("GGUF generate failed: {e}"))?;

                    if let Err(e) = tracer.write_output() {
                        eprintln!("Warning: Failed to write trace output: {e}");
                    }

                    Ok(result)
                } else {
                    model
                        .generate_with_cache(prompt_tokens, gen_config)
                        .map_err(|e| format!("GGUF generate failed: {e}"))
                }
        }

        fn generate_apr(
            &mut self,
            prompt: &[u32],
            config: &ChatConfig,
        ) -> Result<Vec<u32>, String> {
            // C-04 (Meyer DbC): EOS from model metadata — no hardcoded fallback.
            // If model has no EOS metadata, use 0 (no token matches → rely on max_tokens).
            let eos_token_id = self.extract_apr_eos_token().unwrap_or(0);

            // GH-224 / #4268: the CUDA session built at load (no re-upload per message).
            // #3922: the fused path `run` and `bench` use. Since #4268 the session keeps
            // its decode state, so a turn prefills only what the history added.
            if let Some(session) = self.apr_session.as_mut().filter(|s| s.on_gpu()) {
                let gen_config = realizar::gguf::QuantizedGenerateConfig {
                    max_tokens: config.max_tokens,
                    stop_tokens: if eos_token_id == 0 { vec![] } else { vec![eos_token_id] },
                    ..Default::default()
                };
                let (tokens, used_gpu) =
                    realizar::gguf::dense_session::dense_turn(session, prompt, &gen_config)
                        .map_err(|e| format!("APR CUDA generate failed: {e}"))?;
                // #3794: record the backend that actually answered.
                self.generated_on_gpu = used_gpu;
                return Ok(tokens);
            }

            // GH-479: CPU path now loads via MappedAprModel + OwnedQuantizedModel
            // (per-tensor scratch dequant from GH-478) instead of eager F32 AprTransformer.
            use realizar::apr::MappedAprModel;
            use realizar::gguf::{OwnedQuantizedModel, QuantizedGenerateConfig};

            let gen_config = QuantizedGenerateConfig {
                max_tokens: config.max_tokens,
                temperature: config.temperature,
                top_p: config.top_p,
                top_k: realizar::infer::sampling_top_k(config.temperature, None),
                trace: config.trace,
                ..Default::default()
            };

            // #4268: the CPU turn is the one engine too, built on the first turn and
            // kept (a CUDA session that fell back is already on the CPU, and serves
            // the same way). `--trace` keeps the instrumented loop.
            if self.apr_session.is_none() {
                let mapped = MappedAprModel::from_path(&self.model_path)
                    .map_err(|e| format!("Failed to mmap APR: {e}"))?;
                let model = OwnedQuantizedModel::from_apr(&mapped)
                    .map_err(|e| format!("Failed to load APR model: {e}"))?;
                if config.trace {
                    return model
                        .generate_with_cache(prompt, &gen_config)
                        .map_err(|e| format!("APR generate failed: {e}"));
                }
                self.apr_session = Some(realizar::gguf::dense_session::DenseSession::new(
                    realizar::gguf::dense_session::DenseForward::cpu(std::sync::Arc::new(model)),
                ));
            }
            let session = self
                .apr_session
                .as_mut()
                .expect("the dense session was built above");
            realizar::gguf::dense_session::dense_turn(session, prompt, &gen_config)
                .map(|(tokens, _)| tokens)
                .map_err(|e| format!("APR generate failed: {e}"))
        }

        /// PMAT-181: Extract EOS token ID from APR metadata (fixes GH-170)
        ///
        /// Five-Whys Root Cause: Different Qwen2 model sizes may have different EOS tokens
        /// in their metadata. The 1.5B model's EOS token was being mismatched with a hardcoded
        /// value, causing generation to terminate immediately or hang.
        ///
        /// Toyota Way: Genchi Genbutsu - Go and see the actual model metadata
        fn extract_apr_eos_token(&self) -> Option<u32> {
            // Parse APR metadata from model bytes
            let reader = AprReader::from_bytes(self.model_bytes.clone()).ok()?;

            // Try common metadata keys for EOS token (in order of specificity)
            // 1. tokenizer.eos_token_id (GGUF-style)
            // 2. eos_token_id (direct)
            // 3. tokenizer_config.eos_token_id (nested)
            let keys = [
                "tokenizer.eos_token_id",
                "eos_token_id",
                "tokenizer.ggml.eos_token_id",
            ];

            for key in keys {
                if let Some(value) = reader.get_metadata(key) {
                    if let Some(id) = value.as_u64() {
                        return Some(id as u32);
                    }
                }
            }

            // Try nested tokenizer_config
            if let Some(config) = reader.get_metadata("tokenizer_config") {
                if let Some(obj) = config.as_object() {
                    if let Some(value) = obj.get("eos_token_id") {
                        if let Some(id) = value.as_u64() {
                            return Some(id as u32);
                        }
                    }
                }
            }

            None
        }
}
