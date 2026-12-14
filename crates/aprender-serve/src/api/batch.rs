
/// Sampling knobs the quantized engine actually reads, resolved from the
/// documented request fields.
pub(super) struct QuantizedSampling {
    pub(super) top_k: usize,
    pub(super) top_p: f32,
}

/// Refuse a `top_p` the request cannot honour with 400, before generation
/// (aprender#8794, aprender#8808). `top_p` must be finite and in `[0, 1]` under every
/// strategy, and `0` (or `-0.0`) is also refused under `strategy: "top_p"`, because the
/// dense `sample_top_p` rejects `p = 0` at generation.
///
/// Called at the top of the three handlers that take `top_p` on these routes:
/// `generate_handler` (`POST /generate`), `stream_generate_handler` (`POST /stream/generate`
/// and `/realize/generate`) and `batch_generate_handler` (`POST /batch/generate` and
/// `/realize/batch`). Not covered: `/v1/chat/completions`, `/v1/completions`, and the
/// Ollama and Anthropic routes.
pub(super) fn check_top_p(strategy: &str, top_p: f32) -> Result<(), ApiErr> {
    if !super::types::top_p_is_servable(top_p) {
        return Err(api_err(
            StatusCode::BAD_REQUEST,
            format!("top_p must be a finite number in [0, 1], got {top_p}"),
        ));
    }
    if strategy == "top_p" && top_p <= 0.0 {
        return Err(api_err(
            StatusCode::BAD_REQUEST,
            format!("top_p must be in (0, 1] under strategy \"top_p\", got {top_p}"),
        ));
    }
    Ok(())
}

/// Resolve `strategy` / `top_k` / `top_p` / `temperature` onto the engine's knobs.
///
/// aprender#2376(2) and (4): `strategy`, `top_p` and `seed` are documented public
/// fields of [`GenerateRequest`] with documented defaults, and the quantized path
/// built its config from `max_tokens`/`temperature`/`top_k` only. The observable
/// consequences were that `strategy:"greedy"` still sampled, `top_p:0.01` was
/// byte-identical to no `top_p` at all, and negative temperatures were accepted
/// with HTTP 200 while inverting the softmax into multilingual garbage.
///
/// The `(0, 1]` bound applies only on the nucleus branch, so a `top_p` of `0` alongside
/// `strategy:"greedy"` is still accepted here. A `top_p` outside `[0, 1]` is refused
/// earlier, by `check_top_p` in the handler, whatever the strategy.
///
/// # Errors
///
/// 400 for a `temperature` outside `[0, inf)` finite (negative, NaN or infinite),
/// an unknown `strategy`, or a `top_p` outside `(0, 1]` when nucleus sampling was
/// requested.
pub(super) fn resolve_quantized_sampling(
    strategy: &str,
    top_k: usize,
    top_p: f32,
    temperature: f32,
) -> Result<QuantizedSampling, ApiErr> {
    // NaN and ±inf are rejected alongside negatives. A negative temperature divides
    // the logits by a negative number, which inverts the distribution: the model then
    // emits its LEAST likely tokens and the client cannot tell that from a bad model.
    // `is_nan() || < 0.0` used to let `+inf` through, and `+inf` is rejected by the
    // dense sampler with HTTP 500 and flattens every logit to 0.0 on the quantized
    // one — so the whole non-finite class is refused here, not just NaN.
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(api_err(
            StatusCode::BAD_REQUEST,
            format!("temperature must be a finite number >= 0, got {temperature}"),
        ));
    }

    // temperature == 0 means greedy on every surface; honour it before strategy.
    if temperature == 0.0 {
        return Ok(QuantizedSampling {
            top_k: 1,
            top_p: 1.0,
        });
    }

    match strategy {
        // top_k == 1 IS argmax in this engine (generate_quantized.rs), and
        // top_p == 1.0 skips the nucleus branch entirely.
        "greedy" => Ok(QuantizedSampling {
            top_k: 1,
            top_p: 1.0,
        }),
        "top_k" => Ok(QuantizedSampling {
            top_k,
            top_p: 1.0,
        }),
        "top_p" => {
            if top_p.is_nan() || top_p <= 0.0 || top_p > 1.0 {
                return Err(api_err(
                    StatusCode::BAD_REQUEST,
                    format!("top_p must be in (0, 1], got {top_p}"),
                ));
            }
            // top_k == 0 disables the top-k cut so the nucleus is the only filter.
            Ok(QuantizedSampling { top_k: 0, top_p })
        },
        other => Err(api_err(
            StatusCode::BAD_REQUEST,
            format!("Invalid strategy: {other}"),
        )),
    }
}

/// Map a generation failure onto an HTTP status.
///
/// A prompt or `max_tokens` that does not fit the context window is a client
/// error: it is fully determined by the request, so 500 ("the server failed")
/// misattributes it (aprender#2376 findings 9 and 11).
fn generation_err(e: &crate::error::RealizarError) -> ApiErr {
    let status = super::generation_error_status(e);
    if status == StatusCode::BAD_REQUEST {
        api_err(status, e)
    } else {
        api_err(status, format!("CPU generation failed: {e}"))
    }
}

/// D5: refuse a prompt that fills the serving context (model context capped by
/// the device KV cache) with a 400 before a CUDA path takes the model lock, the
/// same pre-flight chat and completions run through `fit_serving_context`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn preflight_serving_context(state: &AppState, prompt_tokens: usize) -> Result<(), ApiErr> {
    preflight_context(state.serving_context(), prompt_tokens)
}

/// D5: the 400 "context exceeds N" refusal against an explicit context, for a
/// route whose model is not the one `AppState::serving_context` describes.
#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
pub(crate) fn preflight_context(context: Option<usize>, prompt_tokens: usize) -> Result<(), ApiErr> {
    match context.and_then(|ctx| super::serve_context_refusal(prompt_tokens, ctx)) {
        Some(msg) => Err(api_err(StatusCode::BAD_REQUEST, msg)),
        None => Ok(()),
    }
}

/// The token ids a native generate route stops on (aprender#4345).
///
/// The model's EOS, or the vocabulary's fallback for it, plus every
/// end-of-generation marker the vocabulary has. A Qwen instruct GGUF declares
/// `<|im_end|>` as EOS, yet a raw prompt ends with `<|endoftext|>`, so a route
/// that stopped on the EOS alone ran past the answer to `max_tokens`. One
/// function, so the quantized and the CUDA backends cannot drift apart again.
pub(crate) fn generate_stop_tokens(tokenizer: &BPETokenizer, model_eos: Option<u32>) -> Vec<u32> {
    crate::api::realize_handlers::completion_stop_tokens(
        tokenizer,
        Some(eos_id(tokenizer, model_eos)),
    )
}

/// Build the quantized engine config shared by `/generate` and `/batch/generate`.
///
/// `cancel` is the request's [`CancelToken`] (aprender#2376(3)). It is a required
/// parameter rather than an `Option` so that a new call site cannot silently
/// produce a config whose decode loop runs on after the client hangs up.
fn quantized_config(
    state: &AppState,
    tokenizer: &BPETokenizer,
    max_tokens: usize,
    temperature: f32,
    sampling: &QuantizedSampling,
    seed: Option<u64>,
    cancel: &CancelToken,
) -> crate::gguf::QuantizedGenerateConfig {
    use crate::gguf::QuantizedGenerateConfig;

    let mut config = QuantizedGenerateConfig {
        max_tokens,
        temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        stop_tokens: generate_stop_tokens(tokenizer, state.model_eos_token_id()),
        trace: state.is_trace_enabled(),
        cancel: cancel.clone(),
        ..Default::default()
    };
    // Leave the default seed alone when the client did not ask for one, so an
    // unseeded request keeps its current output.
    if let Some(seed) = seed {
        config.seed = seed;
    }
    config
}

/// Decode a native route's `text` — the completion only (#3991) — cut at the
/// first special-token marker it spells out (aprender#4344). Before this, a
/// model that wrote `<|im_end|>` as ordinary tokens returned
/// `"<answer>7</answer><|im_end|>"` on `/generate` and `/batch/generate`.
fn decode_generated(
    tokenizer: &BPETokenizer,
    token_ids: &[u32],
    prompt_tokens: usize,
) -> Result<String, ApiErr> {
    let text = tokenizer
        .decode(completion(token_ids, prompt_tokens))
        .map_err(|e| api_err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    // No prompt echo to skip: `text` is already the completion alone.
    Ok(crate::api::realize_handlers::cut_completion_at_marker(
        text, "",
    ))
}

fn try_quantized_generate(
    state: &AppState,
    request: &GenerateRequest,
    cancel: &CancelToken,
) -> Result<Option<GenerateResponse>, ApiErr> {
    let quantized_model = match state.quantized_model() {
        Some(m) => m,
        None => return Ok(None),
    };
    let tokenizer = require_tok(state)?;
    let prompt_ids = tokenize_prompt(&tokenizer, &request.prompt)?;
    let prompt_tokens = prompt_ids.len();

    let sampling = resolve_quantized_sampling(
        &request.strategy,
        request.top_k,
        request.top_p,
        request.temperature,
    )?;
    let q_config = quantized_config(
        state,
        &tokenizer,
        request.max_tokens,
        request.temperature,
        &sampling,
        request.seed,
        cancel,
    );

    // GH-95: Use generate_with_cache for O(n) autoregressive generation.
    // The previous .generate() call was O(n²) — it reprocessed the entire
    // token sequence on every step. With KV cache, only the new token is
    // processed each step. Contract: gguf-cpu-cache-v1.yaml
    let generated = quantized_model
        .generate_with_cache(&prompt_ids, &q_config)
        .map_err(|e| generation_err(&e))?;
    let text = decode_generated(&tokenizer, &generated, prompt_tokens)?;

    Ok(Some(GenerateResponse {
        num_generated: generated.len().saturating_sub(prompt_tokens),
        token_ids: generated,
        text,
    }))
}

/// aprender#2465(1): the THIRD Q4K submission site, alongside the chat and
/// completions backends. `cancel` is required for the same reason — the scheduler
/// decodes on its own thread. See `api/apr_q4k_scheduler.rs`.
#[cfg(feature = "cuda")]
async fn try_apr_q4k_generate(
    state: &AppState,
    request: &GenerateRequest,
    cancel: &CancelToken,
) -> Result<Option<GenerateResponse>, ApiErr> {
    use super::apr_q4k_scheduler::AprQ4kRequest;

    let q4k_tx = match state.apr_q4k_tx() {
        Some(tx) => tx,
        None => return Ok(None),
    };
    let tokenizer = require_tok(state)?;
    let prompt_ids = tokenize_prompt(&tokenizer, &request.prompt)?;
    let prompt_ids_copy = prompt_ids.clone();

    let (response_tx, response_rx) = tokio::sync::oneshot::channel();

    // ALB-109: Get EOS token IDs from model config or tokenizer.
    // Qwen3 uses 151643 (<|endoftext|>), not the default 0/2. aprender#4345:
    // plus every EOG marker the vocabulary has.
    let eos_ids =
        crate::api::realize_handlers::eos_ids_with_eog(&tokenizer, state.model_eos_ids());

    q4k_tx
        .send(AprQ4kRequest {
            prompt_ids,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            // #3786: the request seed reaches the APR Q4K sampler.
            seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
            eos_ids,
            cancel: cancel.clone(),
            logprobs: None,
            response_tx,
        })
        .await
        .map_err(|_| {
            api_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Q4K inference thread not available",
            )
        })?;

    let result = response_rx.await.map_err(|_| {
        api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Q4K inference thread dropped response",
        )
    })?;

    let resp = result.map_err(|e| {
        api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Q4K generation failed: {e}"),
        )
    })?;

    // Build full token sequence (prompt + generated) and decode
    let mut all_tokens = prompt_ids_copy;
    all_tokens.extend_from_slice(&resp.output_tokens);
    let text = decode_generated(&tokenizer, &resp.output_tokens, 0)?;

    Ok(Some(GenerateResponse {
        num_generated: resp.tokens_generated,
        token_ids: all_tokens,
        text,
    }))
}

fn try_apr_generate(
    state: &AppState,
    request: &GenerateRequest,
    cancel: &CancelToken,
) -> Result<Option<GenerateResponse>, ApiErr> {
    use crate::apr_transformer::GenerateConfig;

    let apr_transformer = match state.apr_transformer() {
        Some(m) => m,
        None => return Ok(None),
    };
    let tokenizer = require_tok(state)?;
    let prompt_ids = tokenize_prompt(&tokenizer, &request.prompt)?;
    let prompt_tokens = prompt_ids.len();

    let gen_config = GenerateConfig {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        cancel: cancel.clone(),
        ..Default::default()
    };

    let generated = apr_transformer
        .generate_with_cache(&prompt_ids, &gen_config)
        .map_err(|e| {
            api_err(
                crate::api::generation_error_status(&e),
                format!("APR generation failed: {e}"),
            )
        })?;
    let text = decode_generated(&tokenizer, &generated, prompt_tokens)?;

    Ok(Some(GenerateResponse {
        num_generated: generated.len().saturating_sub(prompt_tokens),
        token_ids: generated,
        text,
    }))
}

fn registry_generate(
    state: &AppState,
    request: &GenerateRequest,
    cancel: &CancelToken,
) -> Result<GenerateResponse, ApiErr> {
    let (model, tokenizer) = state
        .get_model(request.model_id.as_deref())
        .map_err(|e| api_err(super::model_resolution_status(&e), e))?;

    let prompt_ids = tokenize_prompt(&tokenizer, &request.prompt)?;
    let prompt: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();

    let strategy = match request.strategy.as_str() {
        "greedy" => SamplingStrategy::Greedy,
        "top_k" => SamplingStrategy::TopK { k: request.top_k },
        "top_p" => SamplingStrategy::TopP { p: request.top_p },
        other => {
            return Err(api_err(
                StatusCode::BAD_REQUEST,
                format!("Invalid strategy: {other}"),
            ))
        },
    };

    let mut config = GenerationConfig::default()
        .with_max_tokens(request.max_tokens)
        .with_temperature(request.temperature)
        .with_cancel(cancel.clone());
    config.strategy = strategy;
    if let Some(seed) = request.seed {
        config = config.with_seed(seed);
    }

    let generated = model
        .generate(&prompt, &config)
        .map_err(|e| api_err(crate::api::generation_error_status(&e), e))?;

    let token_ids: Vec<u32> = generated
        .iter()
        .map(|&id| {
            u32::try_from(id).map_err(|_| {
                api_err(
                    StatusCode::BAD_REQUEST,
                    format!("Token ID {id} exceeds u32 range"),
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let text = decode_generated(&tokenizer, &token_ids, prompt.len())?;

    Ok(GenerateResponse {
        num_generated: generated.len() - prompt.len(),
        token_ids,
        text,
    })
}

/// #3991: the generated tokens after the prompt. `text` in every `/generate`-family
/// response is decoded from THIS, never from prompt + completion: a client reading
/// `text` got the prompt back first, and a grader found the prompt's own answer
/// template before the model's answer. `token_ids` still carries the full sequence
/// and `num_generated` its generated length. Clamped: a backend that stops on its
/// first sampled token returns the prompt alone.
fn completion(sequence: &[u32], prompt_len: usize) -> &[u32] {
    &sequence[prompt_len.min(sequence.len())..]
}

/// `POST /generate`.
///
/// `cancel` (aprender#2376(3)) is minted per request by `cancel_on_disconnect` and
/// reaches every backend's decode loop. When the client goes away, axum drops that
/// middleware's future, the guard fires, and the loop breaks at its next token
/// instead of running to `max_tokens` for nobody.
pub async fn generate_handler(
    State(state): State<AppState>,
    Extension(cancel): Extension<CancelToken>,
    Json(request): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, ApiErr> {
    use std::time::Instant;
    let start = Instant::now();

    if state.is_verbose() {
        eprintln!(
            "[VERBOSE] POST /generate prompt={:?} max_tokens={}",
            request.prompt.chars().take(50).collect::<String>(),
            request.max_tokens
        );
    }

    check_top_p(&request.strategy, request.top_p)?;

    #[cfg(feature = "cuda")]
    if let Some(resp) = try_cuda_generate(&state, &request, &cancel)? {
        state
            .metrics
            .record_success(resp.num_generated, start.elapsed());
        return Ok(Json(resp));
    }

    if let Some(resp) = try_quantized_generate(&state, &request, &cancel)? {
        state
            .metrics
            .record_success(resp.num_generated, start.elapsed());
        return Ok(Json(resp));
    }

    #[cfg(feature = "cuda")]
    if let Some(resp) = try_apr_q4k_generate(&state, &request, &cancel).await? {
        state
            .metrics
            .record_success(resp.num_generated, start.elapsed());
        return Ok(Json(resp));
    }

    if let Some(resp) = try_apr_generate(&state, &request, &cancel)? {
        state
            .metrics
            .record_success(resp.num_generated, start.elapsed());
        return Ok(Json(resp));
    }

    // Qwen3.5 holds no dense or quantized model for the arms above (see qwen35_raw_generate.rs).
    if let Some(resp) = try_qwen35_generate(&state, &request, &cancel)? {
        state
            .metrics
            .record_success(resp.num_generated, start.elapsed());
        return Ok(Json(resp));
    }

    let resp = registry_generate(&state, &request, &cancel)?;
    state
        .metrics
        .record_success(resp.num_generated, start.elapsed());
    Ok(Json(resp))
}

/// Batch tokenize handler
pub async fn batch_tokenize_handler(
    State(state): State<AppState>,
    Json(request): Json<BatchTokenizeRequest>,
) -> Result<Json<BatchTokenizeResponse>, (StatusCode, Json<ErrorResponse>)> {
    if request.texts.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Texts array cannot be empty".to_string(),
            }),
        ));
    }

    // aprender#2376(1): tokenizer-only resolution — see tokenize_handler.
    let tokenizer = state.get_tokenizer(None).map_err(|e| {
        (
            super::model_resolution_status(&e),
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
    })?;

    // Tokenize all texts
    let results: Vec<TokenizeResponse> = request
        .texts
        .iter()
        .map(|text| {
            let token_ids = tokenizer.encode(text);
            let num_tokens = token_ids.len();
            TokenizeResponse {
                token_ids,
                num_tokens,
            }
        })
        .collect();

    Ok(Json(BatchTokenizeResponse { results }))
}

// ── batch_generate_handler backend dispatch ─────────────────────────

/// Batch generate handler
#[cfg(feature = "cuda")]
fn try_cuda_batch_generate(
    state: &AppState,
    request: &BatchGenerateRequest,
    cancel: &CancelToken,
) -> Result<Option<Vec<GenerateResponse>>, ApiErr> {
    use crate::gguf::QuantizedGenerateConfig;

    let cuda_model_lock = match state.cuda_model() {
        Some(l) => l,
        None => return Ok(None),
    };
    let tokenizer = require_tok(state)?;

    let q_config = QuantizedGenerateConfig {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        top_k: if request.temperature == 0.0 {
            1
        } else {
            request.top_k
        },
        stop_tokens: crate::api::realize_handlers::completion_stop_tokens(
            &tokenizer,
            Some(eos_id(&tokenizer, state.model_eos_token_id())),
        ), // aprender#4345
        trace: state.is_trace_enabled(),
        cancel: cancel.clone(),
        ..Default::default()
    };

    // D5: tokenize and pre-flight every prompt before the write lock, so an
    // over-context prompt is a 400 with the model untouched and no GPU work spent.
    let mut encoded = Vec::with_capacity(request.prompts.len());
    for prompt_text in &request.prompts {
        let prompt_ids = tokenizer.encode(prompt_text);
        if prompt_ids.is_empty() {
            return Err(api_err(
                StatusCode::BAD_REQUEST,
                format!("Prompt '{prompt_text}' tokenizes to empty sequence"),
            ));
        }
        preflight_serving_context(state, prompt_ids.len())?;
        encoded.push(prompt_ids);
    }

    let mut results = Vec::with_capacity(encoded.len());
    let mut cuda_model = cuda_model_lock.write().map_err(|_| {
        api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to acquire CUDA model lock",
        )
    })?;

    for prompt_ids in &encoded {
        let prompt_tokens = prompt_ids.len();
        let generated = cuda_model
            .generate_gpu_resident(prompt_ids, &q_config)
            .map_err(|e| {
                api_err(
                    crate::api::generation_error_status(&e),
                    format!("CUDA generation failed: {e}"),
                )
            })?;
        let text = decode_generated(&tokenizer, &generated, prompt_tokens)?;
        results.push(GenerateResponse {
            num_generated: generated.len().saturating_sub(prompt_tokens),
            token_ids: generated,
            text,
        });
    }

    Ok(Some(results))
}

/// Quantized (GGUF / APR Q4_K) backend for `POST /batch/generate` and `/realize/batch`.
///
/// aprender#2376(1, 10): `batch_generate_handler` dispatched to CUDA, then to the
/// APR f32 transformer, then fell through to `registry_generate`, which resolves
/// the dense `Model` — always `None` for a GGUF server. So a route printed in the
/// server's own startup banner answered `"No model available"` on every
/// `apr serve run model.gguf`, while `/generate` on the same process worked,
/// because only `/generate` had this backend.
fn try_quantized_batch_generate(
    state: &AppState,
    request: &BatchGenerateRequest,
    cancel: &CancelToken,
) -> Result<Option<Vec<GenerateResponse>>, ApiErr> {
    let quantized_model = match state.quantized_model() {
        Some(m) => m,
        None => return Ok(None),
    };
    let tokenizer = require_tok(state)?;

    let sampling = resolve_quantized_sampling(
        &request.strategy,
        request.top_k,
        request.top_p,
        request.temperature,
    )?;
    let q_config = quantized_config(
        state,
        &tokenizer,
        request.max_tokens,
        request.temperature,
        &sampling,
        request.seed,
        cancel,
    );

    let mut results = Vec::with_capacity(request.prompts.len());
    for prompt_text in &request.prompts {
        let prompt_ids = tokenize_prompt(&tokenizer, prompt_text)?;
        let prompt_tokens = prompt_ids.len();
        let generated = quantized_model
            .generate_with_cache(&prompt_ids, &q_config)
            .map_err(|e| generation_err(&e))?;
        let text = decode_generated(&tokenizer, &generated, prompt_tokens)?;
        results.push(GenerateResponse {
            num_generated: generated.len().saturating_sub(prompt_tokens),
            token_ids: generated,
            text,
        });
    }

    Ok(Some(results))
}

fn try_apr_batch_generate(
    state: &AppState,
    request: &BatchGenerateRequest,
    cancel: &CancelToken,
) -> Result<Option<Vec<GenerateResponse>>, ApiErr> {
    use crate::apr_transformer::GenerateConfig;

    let apr_transformer = match state.apr_transformer() {
        Some(m) => m,
        None => return Ok(None),
    };
    let tokenizer = require_tok(state)?;

    let gen_config = GenerateConfig {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        cancel: cancel.clone(),
        ..Default::default()
    };

    let mut results = Vec::with_capacity(request.prompts.len());

    for prompt_text in &request.prompts {
        let prompt_ids = tokenizer.encode(prompt_text);
        if prompt_ids.is_empty() {
            return Err(api_err(
                StatusCode::BAD_REQUEST,
                format!("Prompt '{prompt_text}' tokenizes to empty sequence"),
            ));
        }
        let prompt_tokens = prompt_ids.len();
        let generated = apr_transformer
            .generate_with_cache(&prompt_ids, &gen_config)
            .map_err(|e| {
                api_err(
                    crate::api::generation_error_status(&e),
                    format!("APR generation failed: {e}"),
                )
            })?;
        let text = decode_generated(&tokenizer, &generated, prompt_tokens)?;
        results.push(GenerateResponse {
            num_generated: generated.len().saturating_sub(prompt_tokens),
            token_ids: generated,
            text,
        });
    }

    Ok(Some(results))
}

fn registry_batch_generate(
    state: &AppState,
    request: &BatchGenerateRequest,
    cancel: &CancelToken,
) -> Result<Vec<GenerateResponse>, ApiErr> {
    let (model, tokenizer) = state
        .get_model(None)
        .map_err(|e| api_err(super::model_resolution_status(&e), e))?;

    let strategy = match request.strategy.as_str() {
        "greedy" => SamplingStrategy::Greedy,
        "top_k" => SamplingStrategy::TopK { k: request.top_k },
        "top_p" => SamplingStrategy::TopP { p: request.top_p },
        other => {
            return Err(api_err(
                StatusCode::BAD_REQUEST,
                format!("Invalid strategy: {other}"),
            ))
        },
    };

    let mut config = GenerationConfig::default()
        .with_max_tokens(request.max_tokens)
        .with_temperature(request.temperature)
        .with_cancel(cancel.clone());
    config.strategy = strategy;
    if let Some(seed) = request.seed {
        config = config.with_seed(seed);
    }

    let mut results = Vec::with_capacity(request.prompts.len());

    for prompt_text in &request.prompts {
        let prompt_ids = tokenizer.encode(prompt_text);
        if prompt_ids.is_empty() {
            return Err(api_err(
                StatusCode::BAD_REQUEST,
                format!("Prompt '{prompt_text}' tokenizes to empty sequence"),
            ));
        }
        let prompt: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();
        let generated = model
            .generate(&prompt, &config)
            .map_err(|e| api_err(crate::api::generation_error_status(&e), e))?;
        let token_ids: Vec<u32> = generated
            .iter()
            .map(|&id| {
                u32::try_from(id).map_err(|_| {
                    api_err(
                        StatusCode::BAD_REQUEST,
                        format!("Token ID {id} exceeds u32 range"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let text = decode_generated(&tokenizer, &token_ids, prompt.len())?;
        results.push(GenerateResponse {
            num_generated: generated.len() - prompt.len(),
            token_ids,
            text,
        });
    }

    Ok(results)
}

/// `POST /batch/generate` and `/realize/batch`. See [`generate_handler`] for how
/// `cancel` reaches the decode loops (aprender#2376(3)).
pub async fn batch_generate_handler(
    State(state): State<AppState>,
    Extension(cancel): Extension<CancelToken>,
    Json(request): Json<BatchGenerateRequest>,
) -> Result<Json<BatchGenerateResponse>, ApiErr> {
    if request.prompts.is_empty() {
        return Err(api_err(
            StatusCode::BAD_REQUEST,
            "Prompts array cannot be empty",
        ));
    }
    check_top_p(&request.strategy, request.top_p)?;

    #[cfg(feature = "cuda")]
    if let Some(results) = try_cuda_batch_generate(&state, &request, &cancel)? {
        return Ok(Json(BatchGenerateResponse { results }));
    }

    if let Some(results) = try_quantized_batch_generate(&state, &request, &cancel)? {
        return Ok(Json(BatchGenerateResponse { results }));
    }

    if let Some(results) = try_apr_batch_generate(&state, &request, &cancel)? {
        return Ok(Json(BatchGenerateResponse { results }));
    }

    if let Some(results) = try_qwen35_batch_generate(&state, &request, &cancel)? {
        return Ok(Json(BatchGenerateResponse { results }));
    }

    let results = registry_batch_generate(&state, &request, &cancel)?;
    Ok(Json(BatchGenerateResponse { results }))
}
