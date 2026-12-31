// PMAT-795's `completion_finish_reason` lived here: a fourth copy of "a matched stop
// beats the token budget", alongside `finalize_chat_text`, `completion_resp` and
// `FinishReason::from_generation`. #2465(2) deleted it — every completion backend now
// gets text AND finish_reason from `apply_stop_sequences`, so the two surfaces cannot
// drift by one of them being updated and the others not. Its falsifiers survive,
// retargeted onto the shared function (`pmat795_finish_reason_tests`).

/// GPU model backend.
#[cfg(feature = "gpu")]
fn try_gpu_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<Option<CompletionResponse>, RErr> {
    use crate::gpu::GpuGenerateConfig;

    let gpu_model_lock = match state.gpu_model() {
        Some(l) => l,
        None => return Ok(None),
    };
    reject_unsupported_completion_logprobs(state, request, "GPU")?;
    let tokenizer = state.tokenizer.clone().ok_or_else(|| {
        rerr(
            state,
            StatusCode::INTERNAL_SERVER_ERROR,
            "No tokenizer available",
        )
    })?;
    let prompt_ids = tokenizer.encode(&request.prompt);
    if prompt_ids.is_empty() {
        return Err(rerr(
            state,
            StatusCode::BAD_REQUEST,
            "Prompt cannot be empty",
        ));
    }
    let prompt_tokens = prompt_ids.len();
    let prompt: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();

    let gpu_config = GpuGenerateConfig {
        max_tokens,
        temperature,
        // #3760: this was `top_k: 1`, which every loop reads as greedy, so a request
        // `temperature` did nothing on the GpuModel completions path. The same rule
        // the CPU completions handlers use; the request carries no top_k or seed.
        top_k: if temperature == 0.0 { 1 } else { 40 },
        seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
        // aprender#4345: EOS + every EOG marker, as #4339 does on CPU; this
        // path ran to `max_tokens` on every request.
        stop_tokens: crate::api::realize_handlers::completion_stop_tokens(
            &tokenizer,
            state.model_eos_token_id(),
        )
        .into_iter()
        .map(|id| id as usize)
        .collect(),
        trace: state.is_trace_enabled(),
        cancel: cancel.clone(),
    };

    let mut gpu_model = gpu_model_lock.write().map_err(|e| {
        rerr(
            state,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("GPU lock: {e}"),
        )
    })?;
    let generated = gpu_model
        .generate(&prompt, &gpu_config)
        .map_err(|e| rerr(state, crate::api::generation_error_status(&e), e))?;

    let token_ids: Vec<u32> = generated
        .iter()
        .skip(prompt_tokens)
        .filter_map(|&id| u32::try_from(id).ok())
        .collect();
    let completion_tokens = token_ids.len();
    let text = tokenizer
        .decode(&token_ids)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    // PMAT-755: apply OpenAI stop sequences (this GPU backend previously ignored them).
    // PMAT-795: and compute finish_reason instead of hardcoding "stop" — this backend
    // used to pass an empty `stop_tokens` to `generate` (aprender#4345 gave it the
    // EOS + EOG set), and every token-limited completion was mislabeled "stop".
    // #2465(2): both halves now come from the shared `apply_stop_sequences`, the same
    // one `completion_resp` and the chat path use.
    let (text, finish_reason) =
        apply_stop_sequences(text, request.stop.as_deref(), completion_tokens, max_tokens);
    let finish_reason = finish_reason.as_str();
    state
        .metrics
        .record_success(completion_tokens, start.elapsed());

    let response_id = format!("cmpl-{}", &uuid::Uuid::new_v4().to_string()[..8]);
    Ok(Some(CompletionResponse {
        id: response_id,
        object: "text_completion".to_string(),
        created: epoch_secs(),
        model: request.model.clone(),
        choices: vec![CompletionChoice {
            text,
            index: 0,
            logprobs: None,
            finish_reason: finish_reason.to_string(),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
        // This arm records no backend (#3894).
        used_gpu: None,
    }))
}

/// `AprTransformer` (f32 APR / SafeTensors CPU) backend for `POST /v1/completions`.
///
/// aprender#2609, second pass: the first pass gave `/stream/generate`,
/// `/v1/chat/completions{,/stream}` and `/v1/embeddings` an APR arm and left
/// `/v1/completions` walking straight into [`registry_completions`], which
/// resolves the dense f32 [`Model`](crate::layers::Model) — `None` on an
/// `AprTransformer` server. So the ONE route the `apr serve` startup banner
/// prints by name was still answering `"No model available"` on a server whose
/// `/generate` returned 200. Same class, same backend, one route later.
///
/// Mirrors `try_apr_transformer_backend` in `cuda_chat_backend.rs`: the completion
/// and chat surfaces must be alive on exactly the same set of resident models, so
/// they walk the same chain over the same state.
///
/// Returns `None` when no `AprTransformer` is resident, leaving the dense
/// fallback unchanged.
fn try_apr_transformer_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<Option<CompletionResponse>, RErr> {
    use crate::apr_transformer::GenerateConfig;

    let apr_transformer = match state.apr_transformer() {
        Some(m) => m,
        None => return Ok(None),
    };
    let tokenizer = state.tokenizer.clone().ok_or_else(|| {
        rerr(
            state,
            StatusCode::INTERNAL_SERVER_ERROR,
            "No tokenizer available",
        )
    })?;
    let prompt_ids = tokenizer.encode(&request.prompt);
    if prompt_ids.is_empty() {
        return Err(rerr(
            state,
            StatusCode::BAD_REQUEST,
            "Prompt cannot be empty",
        ));
    }
    let prompt_tokens = prompt_ids.len();
    let (ctx, max_tokens) = if apr_transformer.config.context_length > 0 {
        (apr_transformer.config.context_length, max_tokens)
    } else {
        (8192, clamp_cuda_max_tokens(max_tokens))
    };
    if let Some(msg) = completion_context_refusal(prompt_tokens, max_tokens, ctx) {
        return Err(rerr(state, StatusCode::BAD_REQUEST, msg));
    }
    if let Some(top_n) = request
        .validated_logprobs()
        .map_err(|e| rerr(state, StatusCode::BAD_REQUEST, e))?
    {
        let (d, mut session) = (
            GenerateConfig::default(),
            crate::session::Session::new(
                crate::apr_transformer::AprCpuForward::from_arc_for_positions(
                    std::sync::Arc::clone(apr_transformer),
                    prompt_tokens.saturating_add(max_tokens),
                ),
            ),
        );
        let q_config = crate::gguf::QuantizedGenerateConfig {
            max_tokens,
            temperature,
            top_k: d.top_k,
            top_p: d.top_p,
            seed: request.seed.unwrap_or(d.seed),
            repeat_penalty: d.repetition_penalty,
            stop_tokens: d.stop_tokens,
            trace: d.trace,
            cancel: cancel.clone(),
            ..Default::default()
        };
        return session_completion_resp(
            state,
            &mut session,
            &tokenizer,
            "cmpl",
            request,
            &prompt_ids,
            &q_config,
            max_tokens,
            top_n,
            start,
        )
        .map(Some);
    }

    let gen_config = GenerateConfig {
        max_tokens,
        temperature,
        seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
        cancel: cancel.clone(),
        ..Default::default()
    };

    // aprender#2376 finding 9 / #2609: a caller-supplied prompt longer than the
    // context window is fully determined by the request, so it is 400 — not the
    // 500 that invites a retry of the identical body.
    let generated = apr_transformer
        .generate_with_cache(&prompt_ids, &gen_config)
        .map_err(|e| {
            rerr(
                state,
                super::generation_error_status(&e),
                format!("APR generation failed: {e}"),
            )
        })?;

    let token_ids: Vec<u32> = generated.iter().skip(prompt_tokens).copied().collect();
    let completion_tokens = token_ids.len();
    let text = tokenizer
        .decode(&token_ids)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    state
        .metrics
        .record_success(completion_tokens, start.elapsed());

    // #2465(2): stops and finish_reason come from the shared `apply_stop_sequences`
    // inside `completion_resp`, so this backend cannot drift from the others.
    Ok(Some(completion_resp(
        "cmpl",
        request.model.clone(),
        text,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        request.stop.as_deref(),
        // The APR transformer arm reports no backend: nothing in its path records
        // whether the generation ran on the accelerator (#3894).
        None,
    )))
}

/// CPU model fallback.
fn registry_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<CompletionResponse, RErr> {
    let model_id = if request.model == "default" || request.model.is_empty() {
        None
    } else {
        Some(request.model.as_str())
    };

    // aprender#2609: hardcoded 404 — "route not found" — for a condition that has
    // nothing to do with routing. `/v1/completions` is mounted and advertised, and
    // the identical `RegistryError("No model available")` came back as 503 from
    // `/generate`, `/stream/generate` and `/batch/generate`. `model_resolution_status`
    // keeps 404 for the case that IS a client error: an unknown `model` in registry
    // mode (`ModelNotFound`).
    let (model, tokenizer) = state
        .get_model(model_id)
        .map_err(|e| rerr(state, super::model_resolution_status(&e), e))?;
    reject_unsupported_completion_logprobs(state, request, "dense registry")?;
    let prompt_ids = tokenizer.encode(&request.prompt);
    if prompt_ids.is_empty() {
        return Err(rerr(
            state,
            StatusCode::BAD_REQUEST,
            "Prompt cannot be empty",
        ));
    }
    let prompt_tokens = prompt_ids.len();
    let prompt: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();

    // #2375: `temperature: 0` used to reach `apply_temperature` unchanged and
    // answer HTTP 500 for the OpenAI-canonical deterministic request.
    let config =
        resolve_dense_generation_config(temperature, request.top_p.map(|p| p as f32), max_tokens)
            .with_cancel(cancel.clone());

    let generated = model
        .generate(&prompt, &config)
        .map_err(|e| rerr(state, crate::api::generation_error_status(&e), e))?;
    let token_ids: Vec<u32> = generated
        .iter()
        .skip(prompt_tokens)
        .filter_map(|&id| u32::try_from(id).ok())
        .collect();
    let completion_tokens = token_ids.len();
    let text = tokenizer
        .decode(&token_ids)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    state
        .metrics
        .record_success(completion_tokens, start.elapsed());

    // aprender#2465 finding 2: THE defect. This backend — the CPU dense path that
    // answers `/v1/completions` for every .apr / .safetensors / registry model — never
    // looked at `request.stop`. `{"stop":["\n"]}` was accepted, the generation ran the
    // full `max_tokens` past it, and the stop string came back inside `choices[0].text`
    // with `finish_reason: "length"`. `completion_resp` now applies the stops.
    Ok(completion_resp(
        "cmpl",
        request.model.clone(),
        text,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        request.stop.as_deref(),
        // The registry arm is the CPU fallback of last resort and records nothing.
        None,
    ))
}

/// ALB-098: Q4K GPU completions via dedicated inference thread.
///
/// aprender#2465(1): `cancel` is required, not optional — the Q4K scheduler decodes
/// on its own thread, which neither the dropped response future nor a failed
/// per-token send can reach. See `api/apr_q4k_scheduler.rs`.
#[cfg(feature = "cuda")]
async fn try_apr_q4k_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<Option<CompletionResponse>, RErr> {
    use crate::api::apr_q4k_scheduler::AprQ4kRequest;

    let q4k_tx = match state.apr_q4k_tx() {
        Some(tx) => tx,
        None => return Ok(None),
    };
    let tokenizer = state.tokenizer.clone().ok_or_else(|| {
        rerr(
            state,
            StatusCode::INTERNAL_SERVER_ERROR,
            "No tokenizer available",
        )
    })?;
    let prompt_ids = tokenizer.encode(&request.prompt);
    if prompt_ids.is_empty() {
        return Err(rerr(
            state,
            StatusCode::BAD_REQUEST,
            "Prompt cannot be empty",
        ));
    }
    let prompt_tokens = prompt_ids.len();
    let logprobs = request
        .validated_logprobs()
        .map_err(|e| rerr(state, StatusCode::BAD_REQUEST, e))?
        .map(|n| (n, request.echo));
    if let Some(msg) = state
        .serving_context()
        .and_then(|ctx| completion_context_refusal(prompt_tokens, max_tokens, ctx))
    {
        return Err(rerr(state, StatusCode::BAD_REQUEST, msg));
    }

    let (response_tx, response_rx) = tokio::sync::oneshot::channel();
    // ALB-109: Get EOS token IDs from model config or tokenizer, plus every
    // EOG marker the vocabulary has (aprender#4345).
    let eos_ids = crate::api::realize_handlers::eos_ids_with_eog(&tokenizer, state.model_eos_ids());

    q4k_tx
        .send(AprQ4kRequest {
            prompt_ids,
            max_tokens,
            temperature,
            // #3786 / #9983: the request seed reaches the APR Q4K sampler.
            seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
            eos_ids,
            cancel: cancel.clone(),
            logprobs,
            response_tx,
        })
        .await
        .map_err(|_| {
            rerr(
                state,
                StatusCode::INTERNAL_SERVER_ERROR,
                "Q4K thread unavailable",
            )
        })?;

    let result = response_rx.await.map_err(|_| {
        rerr(
            state,
            StatusCode::INTERNAL_SERVER_ERROR,
            "Q4K thread dropped response",
        )
    })?;

    let resp = result.map_err(|e| {
        rerr(
            state,
            if e.contains("Context limit exceeded") || e.contains("cannot fit with room to answer")
            {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            },
            format!("Q4K generation failed: {e}"),
        )
    })?;

    let text = tokenizer
        .decode(&resp.output_tokens)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let completion_tokens = resp.tokens_generated;
    state
        .metrics
        .record_success(completion_tokens, start.elapsed());

    // PMAT-755 / #2465(2): stops are applied by `completion_resp`.
    let mut completion = completion_resp(
        "cmpl",
        request.model.clone(),
        text,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        request.stop.as_deref(),
        // `AprQ4kResponse` carries output_tokens/tokens_generated/timings and NO
        // backend flag, so this arm cannot report what ran (#3894).
        None,
    );
    if let Some(entries) = resp.logprob_entries {
        completion.choices[0].logprobs = Some(
            completion_logprobs_json(&tokenizer, &entries)
                .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?,
        );
    }
    Ok(Some(completion))
}

/// realizar#184 / ALB-136: CUDA GGUF completions via batch scheduler.
///
/// Root cause: `with_cuda_model_and_vocab()` sets `model: None` so the registry
/// fallback fails with "No model available". The CUDA GGUF model is only reachable
/// via `cuda_batch_tx` (the batch scheduler channel). This function bridges the gap
/// for non-streaming /v1/completions requests.
#[cfg(feature = "cuda")]
async fn try_cuda_gguf_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
) -> Result<Option<CompletionResponse>, RErr> {
    use crate::api::cuda_batch_scheduler::CudaBatchRequest;
    use crate::gguf::QuantizedGenerateConfig;

    let batch_tx = match state.cuda_batch_tx() {
        Some(tx) => tx,
        None => return Ok(None),
    };
    if request.logprobs.is_some() && state.cuda_model().is_some() {
        return Ok(None);
    }
    reject_unsupported_completion_logprobs(state, request, "CUDA batch")?;
    let tokenizer = state.tokenizer.clone().ok_or_else(|| {
        rerr(
            state,
            StatusCode::INTERNAL_SERVER_ERROR,
            "No tokenizer available",
        )
    })?;
    let prompt_ids = tokenizer.encode(&request.prompt);
    if prompt_ids.is_empty() {
        return Err(rerr(
            state,
            StatusCode::BAD_REQUEST,
            "Prompt cannot be empty",
        ));
    }
    let prompt_tokens = prompt_ids.len();
    // D5: a 400 before the batch scheduler sees it (its errors come back as strings).
    if let Some(msg) = state
        .serving_context()
        .and_then(|ctx| super::serve_context_refusal(prompt_tokens, ctx))
    {
        return Err(rerr(state, StatusCode::BAD_REQUEST, msg));
    }

    let eos = state.cached_eos_token_id.unwrap_or(151643);
    let q_config = QuantizedGenerateConfig {
        max_tokens,
        temperature,
        seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
        // aprender#4345: a Qwen instruct GGUF declares <|im_end|> as EOS, and a
        // raw completion ends with <|endoftext|>; stop on both, as #4339 does.
        stop_tokens: crate::api::realize_handlers::completion_stop_tokens(&tokenizer, Some(eos)),
        ..Default::default()
    };

    // realizr#212: non_streaming flag tells scheduler to accumulate + bulk-send.
    let (token_tx, mut token_rx) =
        tokio::sync::mpsc::channel::<Result<u32, String>>(max_tokens + 1);

    let batch_req = CudaBatchRequest {
        prompt_ids,
        config: q_config,
        token_tx,
        non_streaming: true,
        enqueue_time: std::time::Instant::now(),
        // §3: `/v1/completions` has no `timings` field on its response shape,
        // so there is nothing for the engine's measurement to reach. Dropped
        // rather than measured-and-discarded.
        timing_tx: None,
        // #4971: `/v1/completions` serves no logprobs.
        logprobs: None,
    };

    batch_tx.try_send(batch_req).map_err(|_| {
        // §5.2: counted at the refusal — `/v1/completions` shares the scheduler
        // with `/v1/chat/completions`, so a rejection here is a rejection the
        // `kv.admission_rejected` figure has to include.
        state.record_admission_rejected();
        rerr(
            state,
            StatusCode::SERVICE_UNAVAILABLE,
            "CUDA batch queue full",
        )
    })?;

    // Collect all generated tokens
    let mut output_tokens = Vec::with_capacity(max_tokens);
    while let Some(result) = token_rx.recv().await {
        match result {
            Ok(token_id) => output_tokens.push(token_id),
            Err(e) => {
                return Err(rerr(
                    state,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("CUDA generation: {e}"),
                ));
            },
        }
    }

    let completion_tokens = output_tokens.len();
    let text = tokenizer
        .decode(&output_tokens)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;

    state
        .metrics
        .record_success(completion_tokens, start.elapsed());

    // PMAT-761: truncate at the EARLIEST stop POSITION via the shared helper. The previous
    // inline loop cut at the first-LISTED stop that matched, not the earliest-position one —
    // e.g. stop=["world","hello"] on "hello world" wrongly kept "hello ". #2465(2) moved the
    // call into `completion_resp`, which every completion backend already goes through.
    Ok(Some(completion_resp(
        "cmpl",
        request.model.clone(),
        text,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        request.stop.as_deref(),
        // The CUDA GGUF batch arm records no backend flag on its response.
        None,
    )))
}

/// Turn a finished completion into the SSE frames an OpenAI streaming client reads.
///
/// The deltas are `content_fragments` of the SAME text the non-streaming body
/// carries, so `"".join(chunk.choices[0].text for chunk in stream)` equals the
/// non-streamed `choices[0].text` byte for byte. The terminal chunk carries the
/// `finish_reason` the backend computed — it is not a literal, so a completion
/// truncated at `max_tokens` streams `"length"` exactly as the non-streaming
/// response reports it.
pub(crate) fn completion_sse_response(response: &CompletionResponse) -> axum::response::Response {
    use axum::response::sse::{Event, Sse};
    use axum::response::IntoResponse;

    let choice = response.choices.first();
    let text = choice.map(|c| c.text.as_str()).unwrap_or_default();
    let finish_reason = choice.map_or_else(
        || FinishReason::Stop.as_str().to_string(),
        |c| c.finish_reason.clone(),
    );

    let envelope =
        |text: String, finish_reason: Option<String>, usage: Option<Usage>| CompletionChunk {
            id: response.id.clone(),
            object: response.object.clone(),
            created: response.created,
            model: response.model.clone(),
            choices: vec![CompletionChunkChoice {
                text,
                index: 0,
                logprobs: None,
                finish_reason,
            }],
            usage,
        };

    let mut chunks: Vec<CompletionChunk> = crate::api::ollama_handlers::content_fragments(text)
        .into_iter()
        .map(|fragment| envelope(fragment, None, None))
        .collect();
    // #4272: the terminal chunk carries the usage the body carries.
    chunks.push(envelope(
        String::new(),
        Some(finish_reason),
        Some(response.usage.clone()),
    ));

    let stream = tokio_stream::iter(
        chunks
            .into_iter()
            .filter_map(|chunk| serde_json::to_string(&chunk).ok())
            .chain(std::iter::once("[DONE]".to_string()))
            .map(|data| Ok::<Event, std::convert::Infallible>(Event::default().data(data))),
    );

    Sse::new(stream).into_response()
}

/// `POST /v1/completions`.
///
/// Dogfood 0.63.0 (#2375 findings 3/5): this handler returned
/// `Result<Json<CompletionResponse>, RErr>` — a type that cannot carry an SSE
/// body — and `CompletionRequest` had no `stream` field at all, so `stream:true`
/// was dropped by serde and answered with `content-type: application/json`.
///
/// The generation itself lives in [`completions_inner`]; this wrapper is the ONE
/// place that turns a completion into an HTTP body, so no backend return path can
/// forget the streaming decision (all of them return a `CompletionResponse`).
pub async fn openai_completions_handler(
    State(state): State<AppState>,
    Extension(cancel): Extension<CancelToken>,
    Json(mut request): Json<CompletionRequest>,
) -> Result<axum::response::Response, RErr> {
    // aprender#8824: refuse an out-of-range top_p before any backend, checked in f64.
    if let Some(msg) = request.top_p.and_then(super::types::top_p_refusal) {
        return Err(rerr(&state, StatusCode::BAD_REQUEST, msg));
    }
    if let Err((status, msg)) = state.apply_request_model(&mut request.model) {
        return Err(rerr(&state, status, msg));
    }
    use axum::response::IntoResponse;

    if let Err(reason) = request.validated_logprobs() {
        return Err(rerr(&state, StatusCode::BAD_REQUEST, reason));
    }
    let stream = request.stream;
    if stream && (request.echo || request.logprobs.is_some()) {
        return Err(rerr(
            &state,
            StatusCode::BAD_REQUEST,
            "streaming /v1/completions does not support `echo` or `logprobs`",
        ));
    }
    let echo_prompt = request.echo.then(|| request.prompt.clone());
    // #4272: a Qwen3.5 session streams LIVE from its `on_token`; every other
    // backend still buffers and slices (below).
    if stream {
        if let Some(live) = try_qwen35_completions_stream(&state, &request, &cancel)? {
            return Ok(live);
        }
    }
    let mut completion = completions_inner(state, request, cancel).await?;
    if let Some(prompt) = echo_prompt {
        if let Some(choice) = completion.choices.first_mut() {
            choice.text = format!("{prompt}{}", choice.text);
        }
    }
    Ok(if stream {
        completion_sse_response(&completion)
    } else {
        Json(completion).into_response()
    })
}

async fn completions_inner(
    state: AppState,
    request: CompletionRequest,
    cancel: CancelToken,
) -> Result<CompletionResponse, RErr> {
    let start = std::time::Instant::now();
    let max_tokens = request.max_tokens.unwrap_or(256);
    let temperature = request.temperature.unwrap_or(0.7) as f32;

    #[cfg(feature = "gpu")]
    if let Some(r) =
        try_cached_completions(&state, &request, max_tokens, temperature, start, &cancel).await?
    {
        return Ok(r);
    }

    // #3874 + the quantized arm, behind ONE branch. Both are ungated and both answer
    // from a model already resident in `AppState`, so they belong together; folding
    // them gives back the cognitive level the Qwen3.5 arm added to this function
    // rather than leaving the chain one deeper than the ratchet's ceiling.
    if let Some(r) =
        try_resident_completions(&state, &request, max_tokens, temperature, start, &cancel).await?
    {
        return Ok(r);
    }

    #[cfg(feature = "gpu")]
    if let Some(r) = try_gpu_completions(&state, &request, max_tokens, temperature, start, &cancel)?
    {
        return Ok(r);
    }

    #[cfg(feature = "cuda")]
    if let Some(r) =
        try_apr_q4k_completions(&state, &request, max_tokens, temperature, start, &cancel).await?
    {
        return Ok(r);
    }

    // realizar#184 / ALB-136: CUDA GGUF models via batch scheduler
    #[cfg(feature = "cuda")]
    if let Some(r) =
        try_cuda_gguf_completions(&state, &request, max_tokens, temperature, start).await?
    {
        return Ok(r);
    }

    #[cfg(feature = "cuda")]
    if let Some(r) =
        try_cuda_direct_completions(&state, &request, max_tokens, temperature, start, &cancel)
            .await?
    {
        return Ok(r);
    }

    // aprender#2609: the f32 APR / SafeTensors CPU backend, in the same position
    // the chat chain puts it — after quantized, before the dense registry.
    if let Some(r) =
        try_apr_transformer_completions(&state, &request, max_tokens, temperature, start, &cancel)?
    {
        return Ok(r);
    }

    registry_completions(&state, &request, max_tokens, temperature, start, &cancel)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn clamp_cuda_max_tokens(n: usize) -> usize {
    n.min(4096)
}

#[cfg(feature = "cuda")]
async fn acquire_cuda_write<'a>(
    state: &AppState,
    lock: &'a std::sync::RwLock<crate::gguf::OwnedQuantizedModelCuda>,
    cancel: &CancelToken,
) -> Result<std::sync::RwLockWriteGuard<'a, crate::gguf::OwnedQuantizedModelCuda>, RErr> {
    while !cancel.peek_cancelled() {
        match lock.try_write() {
            Ok(g) => return Ok(g),
            Err(std::sync::TryLockError::WouldBlock) => {},
            Err(e) => {
                return Err(rerr(
                    state,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("CUDA lock: {e}"),
                ))
            },
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    Err(rerr(
        state,
        StatusCode::REQUEST_TIMEOUT,
        "Request cancelled",
    ))
}

/// GH-627/637/670: Direct CUDA model fallback for APR GPU path.
/// with_cuda_model_and_vocab sets cuda_model but NOT model,
/// so registry_completions fails with "No model available".
#[cfg(feature = "cuda")]
async fn try_cuda_direct_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<Option<CompletionResponse>, RErr> {
    if let Some(cuda_lock) = state.cuda_model() {
        use crate::gguf::QuantizedGenerateConfig;
        let tokenizer = state
            .tokenizer
            .clone()
            .ok_or_else(|| rerr(&state, StatusCode::INTERNAL_SERVER_ERROR, "No tokenizer"))?;
        let prompt_ids = tokenizer.encode(&request.prompt);
        if prompt_ids.is_empty() {
            return Err(rerr(
                &state,
                StatusCode::BAD_REQUEST,
                "Prompt cannot be empty",
            ));
        }
        let max_tokens = clamp_cuda_max_tokens(max_tokens);
        let eos = state.cached_eos_token_id.unwrap_or(151643);
        let config = QuantizedGenerateConfig {
            max_tokens,
            temperature,
            top_k: crate::infer::sampling_top_k(temperature, None),
            seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
            stop_tokens: crate::api::realize_handlers::completion_stop_tokens(
                &tokenizer,
                Some(eos),
            ), // aprender#4345
            cancel: cancel.clone(),
            ..Default::default()
        };
        if let Some(top_n) = request
            .validated_logprobs()
            .map_err(|e| rerr(state, StatusCode::BAD_REQUEST, e))?
        {
            if let Some(msg) = state.serving_context().and_then(|ctx| {
                completion_context_refusal(
                    prompt_ids.len(),
                    if request.echo {
                        max_tokens
                    } else {
                        max_tokens.max(1)
                    },
                    ctx,
                )
            }) {
                return Err(rerr(state, StatusCode::BAD_REQUEST, msg));
            }
            let mut model = acquire_cuda_write(state, cuda_lock, cancel).await?;
            return session_completion_resp(
                state,
                &mut crate::session::Session::new(
                    crate::gguf::dense_session_borrowed::BorrowedCudaForward::new(&mut model),
                ),
                &tokenizer,
                "cmpl-cuda",
                request,
                &prompt_ids,
                &config,
                max_tokens,
                top_n,
                start,
            )
            .map(Some);
        }
        let result = {
            let mut model = acquire_cuda_write(state, cuda_lock, cancel).await?;
            model
                .generate_gpu_resident_logprobs(
                    &prompt_ids.iter().map(|&id| id as u32).collect::<Vec<_>>(),
                    &config,
                )
                .map_err(|e| rerr(&state, super::generation_error_status(&e), e))?
        };
        let prompt_len = prompt_ids.len();
        let gen_tokens: Vec<u32> = result.tokens[prompt_len..].to_vec();
        let text: String = gen_tokens
            .iter()
            .map(|&t| tokenizer.decode(&[t]).unwrap_or_else(|_| format!("<{t}>")))
            .collect();
        let elapsed = start.elapsed();
        let completion_tokens = gen_tokens.len();
        // #2465(2): this inline backend ignored `request.stop` too.
        let (text, finish_reason) =
            apply_stop_sequences(text, request.stop.as_deref(), completion_tokens, max_tokens);
        return Ok(Some(CompletionResponse {
            id: format!("cmpl-cuda-{}", elapsed.as_millis()),
            object: "text_completion".to_string(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            model: request.model.clone(),
            choices: vec![CompletionChoice {
                text,
                index: 0,
                logprobs: None,
                finish_reason: finish_reason.as_str().to_string(),
            }],
            usage: Usage {
                prompt_tokens: prompt_ids.len(),
                completion_tokens,
                total_tokens: prompt_ids.len() + completion_tokens,
            },
            // The inline CUDA block records no backend flag either (#3894).
            used_gpu: None,
        }));
    }
    Ok(None)
}

/// The `/v1/logprobs` generation config: greedy, logprobs on, and stopping on
/// the EOS plus every end-of-generation marker (aprender#4345). It stopped on
/// the EOS alone, so a Qwen instruct GGUF (EOS `<|im_end|>`) generated past
/// `<|endoftext|>` and folded those tokens into the perplexity. Split out of the
/// CUDA-only handler so the stop set is tested without a GPU.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn logprobs_config(
    tokenizer: &crate::tokenizer::BPETokenizer,
    cached_eos: Option<u32>,
    max_tokens: usize,
) -> crate::gguf::QuantizedGenerateConfig {
    crate::gguf::QuantizedGenerateConfig {
        max_tokens,
        temperature: 0.0, // greedy for perplexity
        top_k: 1,
        stop_tokens: completion_stop_tokens(tokenizer, Some(cached_eos.unwrap_or(151643))),
        logprobs: true,
        ..Default::default()
    }
}

/// realizr#191: Logprobs endpoint for perplexity measurement (F-QUALITY-01).
///
/// Returns per-token log probabilities for the generated sequence.
/// Uses the direct CUDA path (not batch scheduler) to access logits.
///
/// POST /v1/logprobs { "prompt": "...", "max_tokens": 256 }
/// Returns { "tokens": [...], "logprobs": [...], "perplexity": ... }
#[cfg(feature = "cuda")]
pub async fn logprobs_handler(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> Result<Json<serde_json::Value>, RErr> {
    let cuda_model_lock = state.cuda_model().ok_or_else(|| {
        rerr(
            &state,
            StatusCode::SERVICE_UNAVAILABLE,
            "No CUDA model loaded",
        )
    })?;
    let tokenizer = state
        .tokenizer
        .clone()
        .ok_or_else(|| rerr(&state, StatusCode::INTERNAL_SERVER_ERROR, "No tokenizer"))?;

    let prompt_ids = tokenizer.encode(&request.prompt);
    if prompt_ids.is_empty() {
        return Err(rerr(&state, StatusCode::BAD_REQUEST, "Empty prompt"));
    }

    let config = logprobs_config(
        &tokenizer,
        state.cached_eos_token_id,
        request.max_tokens.unwrap_or(256),
    );

    let result = {
        let mut model = cuda_model_lock.write().expect("CUDA model lock");
        model
            .generate_gpu_resident_logprobs(
                &prompt_ids.iter().map(|&x| x as u32).collect::<Vec<_>>(),
                &config,
            )
            .map_err(|e| rerr(&state, crate::api::generation_error_status(&e), e))?
    };

    let prompt_len = prompt_ids.len();
    let gen_tokens: Vec<u32> = result.tokens[prompt_len..].to_vec();
    let gen_text: Vec<String> = gen_tokens
        .iter()
        .map(|&t| tokenizer.decode(&[t]).unwrap_or_else(|_| format!("<{t}>")))
        .collect();

    // Compute perplexity: exp(-1/N * sum(logprobs))
    let n = result.logprobs.len() as f64;
    let sum_logprob: f64 = result.logprobs.iter().map(|lp| f64::from(lp.logprob)).sum();
    let perplexity = if n > 0.0 {
        (-sum_logprob / n).exp()
    } else {
        0.0
    };

    let logprobs_json: Vec<serde_json::Value> = result
        .logprobs
        .iter()
        .zip(gen_text.iter())
        .map(|(lp, text)| {
            serde_json::json!({
                "token": text,
                "token_id": lp.token_id,
                "logprob": lp.logprob,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "prompt_tokens": prompt_len,
        "completion_tokens": gen_tokens.len(),
        "tokens": gen_text,
        "logprobs": logprobs_json,
        "perplexity": perplexity,
        "sum_logprob": sum_logprob,
    })))
}

/// realizr#191: Teacher-forcing perplexity endpoint (F-QUALITY-01).
///
/// Feeds ground-truth tokens through the model and measures how well
/// the model predicts each next token. Standard PPL methodology
/// matching llama-perplexity.
///
/// POST /v1/perplexity { "prompt": "<text>", "model": "default" }
/// Returns { "perplexity": 15.8, "num_tokens": 512 }
#[cfg(feature = "cuda")]
pub async fn perplexity_handler(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> Result<Json<serde_json::Value>, RErr> {
    let cuda_model_lock = state.cuda_model().ok_or_else(|| {
        rerr(
            &state,
            StatusCode::SERVICE_UNAVAILABLE,
            "No CUDA model loaded",
        )
    })?;
    let tokenizer = state
        .tokenizer
        .clone()
        .ok_or_else(|| rerr(&state, StatusCode::INTERNAL_SERVER_ERROR, "No tokenizer"))?;

    let token_ids: Vec<u32> = tokenizer
        .encode(&request.prompt)
        .iter()
        .map(|&x| x as u32)
        .collect();
    if token_ids.len() < 2 {
        return Err(rerr(
            &state,
            StatusCode::BAD_REQUEST,
            "Need at least 2 tokens",
        ));
    }

    let start = std::time::Instant::now();
    let mut model = cuda_model_lock.write().expect("CUDA model lock");

    // realizr#203: Run BOTH paths for comparison during development
    let ppl_sequential = model
        .perplexity_gpu_resident(&token_ids)
        .map_err(|e| rerr(&state, crate::api::generation_error_status(&e), e))?;
    let ppl_batched = model.perplexity_gpu_batched(&token_ids).ok();

    drop(model);
    let elapsed = start.elapsed();

    Ok(Json(serde_json::json!({
        "perplexity": ppl_batched.unwrap_or(ppl_sequential),
        "ppl_sequential": ppl_sequential,
        "ppl_batched": ppl_batched,
        "num_tokens": token_ids.len(),
        "elapsed_ms": elapsed.as_millis(),
        "tokens_per_sec": token_ids.len() as f64 / elapsed.as_secs_f64(),
    })))
}

/// OpenAI-compatible embeddings handler (/v1/embeddings)
pub async fn openai_embeddings_handler(
    State(state): State<AppState>,
    Json(request): Json<EmbeddingRequest>,
) -> Result<Json<EmbeddingResponse>, (StatusCode, Json<ErrorResponse>)> {
    // Same body as /realize/embed, but named as the route the client called
    // (aprender#2609).
    crate::api::realize_handlers::embed_for_route(state, request, "/v1/embeddings")
}

#[cfg(test)]
mod pmat795_finish_reason_tests {
    use super::apply_stop_sequences;

    /// The reason a completion of `text` with `stops` ended, at the given budget.
    ///
    /// #2465(2): retargeted from the deleted `completion_finish_reason` onto
    /// `apply_stop_sequences`, the function the backends actually call — so these
    /// assertions now die if the real path stops honouring stop-over-length.
    fn reason(
        text: &str,
        stops: Option<&[String]>,
        completion_tokens: usize,
        max: usize,
    ) -> String {
        apply_stop_sequences(text.to_string(), stops, completion_tokens, max)
            .1
            .as_str()
            .to_string()
    }

    /// FALSIFIER (PMAT-795): a GPU `/v1/completions` request that no stop token
    /// ends runs to `max_tokens`.
    /// The handler previously HARDCODED `finish_reason: "stop"` for this case — wrong.
    /// OpenAI requires "length" when the token budget is exhausted with no stop match.
    #[test]
    fn max_tokens_hit_with_no_stop_is_length() {
        // completion_tokens == max_tokens, nothing truncated => "length" (was wrongly "stop").
        assert_eq!(reason("abc", None, 256, 256), "length");
        // Over budget (defensive) is also "length".
        assert_eq!(reason("abc", None, 300, 256), "length");
    }

    #[test]
    fn natural_termination_before_budget_is_stop() {
        // Model emitted fewer than max_tokens (e.g. hit EOS) => "stop".
        assert_eq!(reason("abc", None, 10, 256), "stop");
    }

    #[test]
    fn stop_string_match_beats_length() {
        // A matched stop string truncated the text: "stop" takes precedence over "length"
        // even when the token budget was also reached (OpenAI semantics, matches chat path).
        let stops = vec!["X".to_string()];
        assert_eq!(reason("abXc", Some(&stops), 256, 256), "stop");
        assert_eq!(reason("abXc", Some(&stops), 10, 256), "stop");
    }

    /// A stop that does NOT occur must not fake a stop finish: the budget still decides.
    #[test]
    fn unmatched_stop_does_not_beat_length() {
        let stops = vec!["ZZZ".to_string()];
        assert_eq!(reason("abXc", Some(&stops), 256, 256), "length");
    }
}

include!("qwen35_completions_backend.rs");

/// The two arms that answer from a model already resident in `AppState`, in order:
/// the Qwen3.5 session (#3874), then the quantized dense model.
///
/// They are one function because they are one question — "is the model already
/// loaded here?" — and because `completions_inner` is at the cognitive ceiling, so a
/// seventh sibling `if let` there costs a level this does not.
///
/// `Ok(None)` when neither owns the request, so the caller's chain is unchanged.
async fn try_resident_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<Option<CompletionResponse>, RErr> {
    if let Some(r) =
        try_qwen35_completions(state, request, max_tokens, temperature, start, cancel).await?
    {
        return Ok(Some(r));
    }
    try_quantized_completions(state, request, max_tokens, temperature, start, cancel)
}
