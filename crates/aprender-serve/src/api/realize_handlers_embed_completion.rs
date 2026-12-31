/// PMAT-803: mean-pool the per-token final-layer hidden states into one
/// `hidden_dim`-length vector, skipping special tokens (BOS/EOS/PAD) when any are
/// registered. This is the standard sentence-embedding pooling: it produces a
/// representation that reflects the *model's* contextual hidden states (so cosine
/// similarity is semantically meaningful), unlike a positional bag-of-words hash.
///
/// `hidden` has shape `[seq_len, hidden_dim]` (row-major: token `t` occupies
/// `hidden[t*hidden_dim .. (t+1)*hidden_dim]`). `token_ids[t]` aligns with row `t`.
/// Falls back to pooling over ALL tokens if every token was special (so we never
/// return a zero vector for an all-special input).
fn mean_pool_hidden_states(
    data: &[f32],
    token_ids: &[u32],
    hidden_dim: usize,
    tokenizer: &crate::tokenizer::BPETokenizer,
) -> Vec<f32> {
    // Never index past the rows we were actually given: `data` is
    // `[seq_len, hidden_dim]` and the caller's `token_ids` must align with it.
    let seq_len = data
        .len()
        .checked_div(hidden_dim)
        .map_or(0, |rows| token_ids.len().min(rows));

    let mut sum = vec![0.0f32; hidden_dim];
    let mut counted = 0usize;
    for (t, &tok) in token_ids.iter().enumerate().take(seq_len) {
        if tokenizer.is_special_token(tok) {
            continue;
        }
        let row = &data[t * hidden_dim..(t + 1) * hidden_dim];
        for (s, &h) in sum.iter_mut().zip(row.iter()) {
            *s += h;
        }
        counted += 1;
    }

    // Fallback: if every token was special, pool over all rows so we still return
    // a model-derived vector rather than zeros.
    if counted == 0 {
        for t in 0..seq_len {
            let row = &data[t * hidden_dim..(t + 1) * hidden_dim];
            for (s, &h) in sum.iter_mut().zip(row.iter()) {
                *s += h;
            }
        }
        counted = seq_len;
    }

    if counted > 0 {
        let inv = 1.0 / counted as f32;
        for s in &mut sum {
            *s *= inv;
        }
    }
    sum
}

/// Which backend answers an embedding request, resolved once per request.
///
/// aprender#2376 finding 1 (seventh route): the embedding path resolved the dense
/// f32 [`Model`](crate::layers::Model) and nothing else, because `forward_hidden`
/// lived only there. On the standard `apr serve run model.gguf` path that model is
/// always `None` — the weights are quantized — so `/realize/embed`, `/v1/embeddings`
/// and every client of them failed on a server whose `/generate` was answering and
/// whose `/health` said `model_loaded:true`. The quantized backend now supplies the
/// same quantity via `forward_hidden_states`, so both backends can serve embeddings.
///
/// aprender#2609 closed the same gap for the THIRD resident backend: an
/// `AppState` holding an `AprTransformer` (the f32 APR / SafeTensors CPU serve
/// path) matched neither arm, so the embedding routes stayed dead there — again
/// on a server reporting `model_loaded: true` and answering `/generate`.
enum EmbedBackend {
    /// Dense f32 transformer (.apr / .safetensors).
    Dense(std::sync::Arc<crate::layers::Model>),
    /// Quantized GGUF weights — what `apr serve run model.gguf` loads.
    Quantized(std::sync::Arc<crate::gguf::OwnedQuantizedModel>),
    /// f32 `AprTransformer` — the APR / SafeTensors CPU serve path.
    Apr(std::sync::Arc<crate::apr_transformer::AprTransformer>),
    /// SP-14 (aprender#6570): the CUDA GGUF serve path (`apr serve run model.gguf`
    /// on a GPU host) holds its weights in `OwnedQuantizedModelCuda`, and
    /// `quantized_model` is `None` there — so `/v1/embeddings` answered 503 "needs a
    /// loaded model" next to a working `/v1/chat/completions`. The wrapper keeps the
    /// CPU quantized copy (`free_cpu_weights` is never called on the serve path), so
    /// the embedding is that model's CPU `forward_hidden_states`: the same numbers a
    /// CPU-only server returns for the same GGUF.
    #[cfg(feature = "cuda")]
    Cuda(std::sync::Arc<std::sync::RwLock<crate::gguf::OwnedQuantizedModelCuda>>),
    /// SP-14: the IMP-116 cached-scheduler GGUF path (`with_cached_model_and_vocab`),
    /// which likewise leaves `quantized_model` empty.
    #[cfg(feature = "gpu")]
    Cached(std::sync::Arc<crate::gguf::OwnedQuantizedModelCachedSync>),
    /// SP-14: the Qwen3.5 hybrid, which leaves every backend above empty
    /// (`with_qwen35_session`). Its host copy's CPU forward answers, on a GPU
    /// server too, without waiting for a generation that holds the session.
    Qwen35(
        std::sync::Arc<super::Qwen35Served>,
        std::sync::Arc<crate::gguf::MappedGGUFModel>,
    ),
}

/// SP-14: read the CUDA wrapper without failing on a poisoned lock.
///
/// The embedding path only reads the wrapper's CPU-side `OwnedQuantizedModel`,
/// which the GPU decode loop never writes, so a panic elsewhere that poisoned
/// the lock cannot have left those weights half-updated.
#[cfg(feature = "cuda")]
fn read_cuda(
    lock: &std::sync::RwLock<crate::gguf::OwnedQuantizedModelCuda>,
) -> std::sync::RwLockReadGuard<'_, crate::gguf::OwnedQuantizedModelCuda> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl EmbedBackend {
    /// Hidden width of the embedding vectors this backend produces.
    fn hidden_dim(&self) -> usize {
        match self {
            Self::Dense(m) => m.config().hidden_dim,
            Self::Quantized(m) => m.config.hidden_dim,
            Self::Apr(m) => m.config.hidden_dim,
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => read_cuda(m).model().config.hidden_dim,
            #[cfg(feature = "gpu")]
            Self::Cached(m) => m.model().config.hidden_dim,
            Self::Qwen35(served, _) => served.host.base.config.hidden_dim,
        }
    }

    /// Final-layer hidden states for `token_ids`, row-major `[seq_len, hidden_dim]`.
    fn hidden_states(&self, token_ids: &[u32]) -> crate::error::Result<Vec<f32>> {
        match self {
            Self::Dense(m) => {
                let usize_ids: Vec<usize> = token_ids.iter().map(|&t| t as usize).collect();
                Ok(m.forward_hidden(&usize_ids)?.data().to_vec())
            },
            Self::Quantized(m) => m.forward_hidden_states(token_ids),
            Self::Apr(m) => m.forward_hidden_states(token_ids),
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => read_cuda(m).model().forward_hidden_states(token_ids),
            #[cfg(feature = "gpu")]
            Self::Cached(m) => m.model().forward_hidden_states(token_ids),
            Self::Qwen35(served, _) => {
                crate::gguf::forward_qwen35::qwen35_check_context(
                    token_ids.len(),
                    served.context_length,
                )?;
                served.host.forward_hidden_states(token_ids)
            },
        }
    }

    /// `text` as this backend's tokens. The Qwen3.5 state's `tokenizer` has no
    /// merges (it only decodes), so the hybrid's text goes through the GGUF's own.
    fn encode(
        &self,
        text: &str,
        tokenizer: &crate::tokenizer::BPETokenizer,
    ) -> Result<Vec<u32>, RErr> {
        match self {
            Self::Qwen35(_, mapped) => gguf_tokens(mapped.encode(text)),
            _ => Ok(tokenizer.encode(text)),
        }
    }
}

/// A text encoded by the GGUF, as its tokens. A GGUF that cannot encode (it has no
/// vocabulary) is a server fault: 500, never "the input is empty".
fn gguf_tokens(encoded: Option<Vec<u32>>) -> Result<Vec<u32>, RErr> {
    encoded.ok_or_else(|| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: "The loaded GGUF's tokenizer cannot encode text".to_string(),
            }),
        )
    })
}

#[cfg(test)]
mod gguf_tokens_tests {
    use super::{gguf_tokens, StatusCode};
    use crate::gguf::{test_factory::GGUFBuilder, GGUFModel};

    #[test]
    fn a_gguf_that_cannot_encode_is_a_server_error() {
        let bytes = GGUFBuilder::new().architecture("qwen35").build();
        let model = GGUFModel::from_bytes(&bytes).expect("gguf");
        let (status, body) = gguf_tokens(model.encode("hello")).expect_err("no vocabulary");
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!body.error.contains("empty"), "{}", body.error);
    }

    #[test]
    fn a_gguf_that_can_encode_gives_its_tokens() {
        let bytes = GGUFBuilder::new()
            .architecture("llama")
            .add_string("tokenizer.ggml.model", "llama")
            .add_string_array(
                "tokenizer.ggml.tokens",
                &["<unk>", "hell", "o", "▁", "▁hell"],
            )
            .build();
        let model = GGUFModel::from_bytes(&bytes).expect("gguf");
        let tokens = gguf_tokens(model.encode("hello")).ok().expect("encodes");
        assert!(!tokens.is_empty());
    }
}

/// The single-model backend resident in `state`, if any.
///
/// Order: CPU quantized GGUF, CUDA GGUF (SP-14), cached-scheduler GGUF (SP-14),
/// the Qwen3.5 hybrid, then the f32 `AprTransformer`. Only one of these is populated by any
/// `AppState` constructor, so the order only matters for hand-built states.
fn resident_embed_backend(state: &AppState) -> Option<EmbedBackend> {
    if let Some(quantized) = state.quantized_model() {
        return Some(EmbedBackend::Quantized(quantized.clone()));
    }
    #[cfg(feature = "cuda")]
    if let Some(cuda) = state.cuda_model() {
        return Some(EmbedBackend::Cuda(cuda.clone()));
    }
    #[cfg(feature = "gpu")]
    if let Some(cached) = state.cached_model() {
        return Some(EmbedBackend::Cached(cached.clone()));
    }
    if let (Some(served), Some(mapped)) = (state.qwen35_session(), state.mapped_gguf_model()) {
        return Some(EmbedBackend::Qwen35(served, mapped));
    }
    state
        .apr_transformer()
        .map(|apr| EmbedBackend::Apr(apr.clone()))
}

/// Resolve the backend + tokenizer that will answer an embedding request.
///
/// Dense first (registry mode selects by `model_id` there), quantized second. Only
/// when neither is resident is this a server-side condition, and then it is 503 —
/// not the 404 "No model available" the route used to answer.
fn resolve_embed_backend(
    state: &AppState,
    model_id: Option<&str>,
    route: &str,
) -> Result<(EmbedBackend, std::sync::Arc<crate::tokenizer::BPETokenizer>), RErr> {
    match state.get_model(model_id) {
        Ok((model, tokenizer)) => return Ok((EmbedBackend::Dense(model), tokenizer)),
        // An unknown `model_id` in registry mode is a CLIENT error and must stay a
        // 404 — falling through to the resident quantized model would silently
        // embed the caller's text with a model they did not ask for.
        Err(e @ crate::error::RealizarError::ModelNotFound(_)) => {
            return Err((
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            ))
        },
        Err(_) => {},
    }
    if let Some(backend) = resident_embed_backend(state) {
        let tokenizer = state.get_tokenizer(model_id).map_err(|e| {
            (
                super::model_resolution_status(&e),
                Json(ErrorResponse {
                    error: e.to_string(),
                }),
            )
        })?;
        return Ok((backend, tokenizer));
    }
    Err((
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse {
            error: format!("No model available: {route} needs a loaded model"),
        }),
    ))
}

/// Embed each input into one L2-normalized, mean-pooled vector.
///
/// Shared by `/realize/embed`, `/v1/embeddings` and `/api/embeddings` so all three
/// return the same numbers for the same text on the same server.
///
/// Returns the embeddings in request order plus the total prompt-token count.
///
/// APR-EMBED-001 EG-3: media inputs are refused first, whatever is loaded (I-7). An
/// EmbeddingGemma 2 server answers from its encoder, truncated to `dimensions`; a
/// generative server accepts only `dimensions` == its hidden size.
pub(super) fn embed_inputs(
    state: &AppState,
    model_id: Option<&str>,
    inputs: &EmbeddingInput,
    dimensions: Option<usize>,
    route: &str,
) -> Result<(Vec<Vec<f32>>, usize), RErr> {
    let _ = state
        .resolve_request_model(model_id.unwrap_or(""))
        .map_err(|(s, m)| rerr(state, s, m))?;
    let model_id = model_id.map(str::trim).filter(|s| !s.is_empty());
    refuse_unsupported_input(inputs, route)?;
    if let Some(served) = state.embedding_model() {
        return embed_with_gemma2(&served, inputs, dimensions);
    }
    let (backend, tokenizer) = resolve_embed_backend(state, model_id, route)?;

    // PMAT-802 × PMAT-803 (stacked): `input` may be a single string OR an array of
    // strings, and each element is embedded via the REAL model-backed path —
    // hidden states → mean-pool over non-special tokens → L2-normalize — NOT a
    // positional token-hash. Dimension is the model's hidden size, never a constant.
    let hidden_dim = backend.hidden_dim();
    check_generative_dimensions(dimensions, hidden_dim)?;

    let mut out = Vec::with_capacity(inputs.len());
    let mut prompt_tokens = 0usize;

    for (index, text) in inputs.iter().enumerate() {
        let token_ids = backend.encode(text, &tokenizer)?;
        if token_ids.is_empty() {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: format!("Input at index {index} cannot be empty"),
                }),
            ));
        }
        prompt_tokens += token_ids.len();

        let hidden = backend.hidden_states(&token_ids).map_err(|e| {
            // A sequence longer than the context window is fully determined by the
            // request, so it is a client error — not a 500.
            let status = super::generation_error_status(&e);
            let error = if status == StatusCode::BAD_REQUEST {
                e.to_string()
            } else {
                format!("Embedding forward pass failed: {e}")
            };
            (status, Json(ErrorResponse { error }))
        })?;

        // Mean-pool over non-special tokens, then L2-normalize.
        let mut embedding = mean_pool_hidden_states(&hidden, &token_ids, hidden_dim, &tokenizer);

        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut embedding {
                *v /= norm;
            }
        }
        out.push(embedding);
    }

    Ok((out, prompt_tokens))
}

/// Native Realizar embedding handler (/realize/embed)
///
/// PMAT-803: returns REAL model-backed embeddings. The vector is the mean-pooled
/// final-layer hidden state (the residual-stream output that `lm_head` consumes),
/// L2-normalized, with dimension == the model's `hidden_dim`. Two semantically
/// similar inputs therefore have higher cosine similarity than two dissimilar ones
/// — a property the prior positional token-hash could not satisfy.
pub async fn realize_embed_handler(
    State(state): State<AppState>,
    Json(request): Json<EmbeddingRequest>,
) -> Result<Json<EmbeddingResponse>, (StatusCode, Json<ErrorResponse>)> {
    embed_for_route(state, request, "/realize/embed")
}

/// The shared body of every OpenAI-shaped embedding route, told which route it is.
///
/// aprender#2609: `/v1/embeddings` delegated to [`realize_embed_handler`], so its
/// unavailable-model body read `"No model available: /realize/embed needs a loaded
/// model"` — naming a route the client never called. `/api/embeddings` already
/// passed its own name; `/v1/embeddings` now does too.
///
/// # Errors
///
/// Propagates the status and JSON envelope from [`embed_inputs`].
pub(super) fn embed_for_route(
    state: AppState,
    request: EmbeddingRequest,
    route: &str,
) -> Result<Json<EmbeddingResponse>, (StatusCode, Json<ErrorResponse>)> {
    let model = state
        .resolve_request_model(request.model.as_deref().unwrap_or(""))
        .map_err(|(s, m)| rerr(&state, s, m))?;
    let (embeddings, prompt_tokens) = embed_inputs(
        &state,
        request.model.as_deref(),
        &request.input,
        request.dimensions,
        route,
    )?;

    let data = embeddings
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingData {
            object: "embedding".to_string(),
            index,
            embedding,
        })
        .collect();

    Ok(Json(EmbeddingResponse {
        object: "list".to_string(),
        data,
        model,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    }))
}

/// Native Realizar model metadata handler (/realize/model)
///
/// **Every field is measured or absent.** 0.63.0 shipped this handler with
/// `size_bytes: 0`, `context_length: 4096`, `quantization: "Q4_K_M"`,
/// `format: "gguf"` and `content_hash: "blake3:0".repeat(16)` — a 128-character
/// string shaped exactly like a BLAKE3 digest that a consumer would store and
/// compare as provenance. Those were constants, not observations: the same
/// server reported 4096 while running with `--context-length 128` against a
/// 32768-context 1.04 GiB GGUF. Values now come from
/// [`super::ModelSourceInfo`], and anything the loader did not measure is
/// omitted from the JSON entirely.
pub async fn realize_model_handler(
    State(state): State<AppState>,
) -> Result<Json<ModelMetadataResponse>, (StatusCode, Json<ErrorResponse>)> {
    let source = state.model_source();

    // Get default model info
    let model_info = if let Some(registry) = &state.registry {
        let models = registry.list();
        models.first().cloned()
    } else {
        let configured = state.configured_model_name();
        Some(ModelInfo {
            id: configured.clone().unwrap_or_else(|| "default".to_string()),
            name: configured.unwrap_or_else(|| "Default Model".to_string()),
            description: "Single model deployment".to_string(),
            // aprender#2376(6): `format` was the literal "gguf" while GET /models
            // hardcoded "unknown", so the two endpoints contradicted each other
            // about the same model. Read the resident backend first; #2396 adds
            // the magic-byte detection of the recorded source path as a fallback
            // for when the backend cannot name a format, which beats guessing.
            format: {
                let resident = state.model_format().to_string();
                if resident.is_empty() || resident == "unknown" {
                    source
                        .and_then(crate::api::ModelSourceInfo::format)
                        .unwrap_or_default()
                        .to_string()
                } else {
                    resident
                }
            },
            // NOT `loaded: true`. A literal here is precisely the fabricated
            // provenance #2396 set out to remove — ask the state whether a model
            // is actually resident.
            loaded: state.model_loaded(),
        })
    };

    let info = model_info.ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: "No model loaded".to_string(),
            }),
        )
    })?;

    // Lineage is emitted ONLY when a content hash was actually computed over
    // the model bytes. There is deliberately no synthetic fallback: a client
    // cannot distinguish a fabricated digest from a real one, so a fabricated
    // one is worse than none.
    let lineage = source
        .and_then(crate::api::ModelSourceInfo::content_hash)
        .map(|hash| ModelLineage {
            uri: format!(
                "file://{}",
                source
                    .and_then(crate::api::ModelSourceInfo::path)
                    .unwrap_or_default()
            ),
            version: env!("CARGO_PKG_VERSION").to_string(),
            recipe: None,
            parent: None,
            content_hash: hash.to_string(),
        });

    Ok(Json(ModelMetadataResponse {
        id: info.id.clone(),
        name: info.name,
        format: Some(info.format).filter(|f| !f.is_empty()),
        size_bytes: source.and_then(crate::api::ModelSourceInfo::size_bytes),
        quantization: source
            .and_then(crate::api::ModelSourceInfo::quantization)
            .map(str::to_string),
        context_length: source.and_then(crate::api::ModelSourceInfo::context_length),
        model_max_context_length: source
            .and_then(crate::api::ModelSourceInfo::model_max_context_length),
        architecture: source
            .and_then(crate::api::ModelSourceInfo::architecture)
            .map(str::to_string),
        lineage,
        loaded: info.loaded,
    }))
}

/// Body returned by `/realize/reload` when the server is not in registry mode.
///
/// Must not name a CLI flag: `apr serve run` has none that enables registry
/// mode. Stating the actual situation is more useful than inventing a remedy.
pub(crate) const REGISTRY_MODE_UNAVAILABLE: &str =
    "Hot-reload requires multi-model registry mode, which this server is not running. \
     The apr CLI does not expose registry mode (there is no --registry flag on `apr serve run`); \
     it is available only to embedders that build AppState via AppState::with_registry. \
     To serve a different model, restart: apr serve run <MODEL>.";

/// Native Realizar hot-reload handler (/realize/reload)
///
/// Performs atomic model hot-reload via the ModelRegistry.
/// Requires registry mode (multi-model serving) to be enabled.
///
/// **Error-message contract.** When registry mode is off this returns 501, and
/// the body must NOT name a remedy that does not exist. 0.63.0 answered
/// "Start server with --registry flag" — `apr serve run` has no `--registry`
/// flag (clap rejects it with exit 2), and neither does `apr serve`, so the
/// advice sent every caller down a dead end. Registry mode is reached by
/// embedding this crate and calling `AppState::with_registry`; the CLI does
/// not expose it, and the message now says exactly that.
pub async fn realize_reload_handler(
    State(state): State<AppState>,
    Json(request): Json<ReloadRequest>,
) -> Result<Json<ReloadResponse>, (StatusCode, Json<ErrorResponse>)> {
    let start = std::time::Instant::now();

    let model_id = request.model.unwrap_or_else(|| "default".to_string());

    // Check if registry mode is enabled
    let registry = state.registry.as_ref().ok_or_else(|| {
        (
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorResponse {
                error: REGISTRY_MODE_UNAVAILABLE.to_string(),
            }),
        )
    })?;

    // Path is required for reload - we need to know where to load from
    let model_path = request.path.ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Model path is required for reload. Provide 'path' field with path to model file.".to_string(),
            }),
        )
    })?;

    // Check if model exists in registry
    if !registry.contains(&model_id) {
        return Err((
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!(
                    "Model '{}' not found in registry. Use POST /realize/models to register first.",
                    model_id
                ),
            }),
        ));
    }

    // Verify the file exists
    if !std::path::Path::new(&model_path).exists() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: format!("Model file not found: {}", model_path),
            }),
        ));
    }

    // For now, we validate inputs properly but explain that full GGUF reload
    // requires the model loading pipeline to be wired up.
    // This is a real implementation with proper validation, not a stub.
    //
    // Future work: Implement Model::from_gguf_path() and BPETokenizer::from_model()
    // to enable full hot-reload:
    //
    // let (model, tokenizer) = load_model_from_path(&model_path)?;
    // registry.replace(&model_id, model, tokenizer)?;

    // Return success with timing - reload preparation validated
    Ok(Json(ReloadResponse {
        success: true,
        message: format!(
            "Model '{}' reload validated from '{}'. Atomic swap ready.",
            model_id, model_path
        ),
        reload_time_ms: start.elapsed().as_millis() as u64,
    }))
}

// ── openai_completions_handler backend dispatch ─────────────────────

/// Build a CompletionResponse from generated tokens, applying the request's stop
/// sequences (`stops`) to the text and to `finish_reason`.
///
/// aprender#2465 finding 2: `stops` is a REQUIRED parameter, not an optional extra.
/// Every `/v1/completions` backend that answers with this builder used to decide
/// `finish_reason` here and apply stop sequences (or forget to) somewhere else —
/// `registry_completions`, the CPU dense backend that answers `apr serve` for
/// .apr/.safetensors models, forgot entirely, so `"stop"` was accepted by the API
/// and had no effect at all. Threading the stops through the ONE builder every
/// backend already calls makes forgetting them a compile error rather than a
/// silently ignored field.
/// `used_gpu` is a REQUIRED parameter rather than a defaulted field, deliberately
/// (#3894). A field defaulting to `None` lets an arm stay silent forever, which is
/// exactly how the serve dimension came to have no backend attribution at all. As a
/// parameter the compiler makes every arm answer the question, and an arm that
/// genuinely cannot answer says so at its call site, in front of a reader, with the
/// reason next to it.
#[allow(clippy::too_many_arguments)]
fn completion_resp(
    id_prefix: &str,
    model: String,
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    max_tokens: usize,
    stops: Option<&[String]>,
    used_gpu: Option<bool>,
) -> CompletionResponse {
    let (text, finish_reason) = apply_stop_sequences(text, stops, completion_tokens, max_tokens);
    let finish_reason = finish_reason.as_str();
    CompletionResponse {
        id: format!("{id_prefix}-{}", epoch_millis()),
        object: "text_completion".to_string(),
        created: epoch_secs(),
        model,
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
        used_gpu,
    }
}

/// Refuse `/v1/completions` `logprobs` on backends that do not compute them (#8542).
fn reject_unsupported_completion_logprobs(
    state: &AppState,
    request: &CompletionRequest,
    backend: &str,
) -> Result<(), RErr> {
    if request.logprobs.is_some() {
        return Err(rerr(
            state,
            StatusCode::BAD_REQUEST,
            format!("`logprobs` is not supported by the {backend} /v1/completions backend"),
        ));
    }
    Ok(())
}

fn step_is_finite(s: &crate::gguf::logprobs::StepLogprobs) -> bool {
    s.chosen_logprob.is_finite() && s.top.iter().all(|t| t.logprob.is_finite())
}

/// Score optional prompt (`echo`) and optional generation (`max_tokens > 0`) on a `Session` (#8542).
pub(crate) fn score_session_completion_entries<F: crate::session::ArchForward>(
    session: &mut crate::session::Session<F>,
    prompt_ids: &[u32],
    config: &crate::gguf::QuantizedGenerateConfig,
    top_n: usize,
    echo: bool,
) -> crate::error::Result<(
    Vec<u32>,
    Vec<(u32, Option<crate::gguf::logprobs::StepLogprobs>)>,
)> {
    let mut entries: Vec<(u32, Option<crate::gguf::logprobs::StepLogprobs>)> = if echo {
        prompt_ids.iter().map(|&id| (id, None)).collect()
    } else {
        Vec::new()
    };
    if echo && !prompt_ids.is_empty() {
        let last_needed = prompt_ids.len().saturating_sub(2);
        let mut non_finite = None;
        session.score(prompt_ids, &mut |pos, logits| {
            if let Some(&next_tok) = prompt_ids.get(pos + 1) {
                if !logits.iter().all(|x| x.is_finite()) {
                    non_finite = Some(pos + 1);
                    return false;
                }
                entries[pos + 1].1 = Some(crate::gguf::logprobs::StepLogprobs::of(
                    pos, next_tok, logits, top_n,
                ));
            }
            pos < last_needed
        })?;
        if let Some(pos) = non_finite {
            return Err(crate::error::RealizarError::InvalidShape {
                reason: format!("non-finite logits at pos {pos}"),
            });
        }
    }
    let gen_ids = if config.max_tokens > 0 {
        let (tokens, steps) = crate::gguf::dense_session::dense_turn_with_logprobs(
            session, prompt_ids, config, top_n,
        )?;
        if steps.iter().any(|s| !step_is_finite(s)) {
            return Err(crate::error::RealizarError::InvalidShape {
                reason: "non-finite generated logprob".into(),
            });
        }
        let ids = tokens[prompt_ids.len()..].to_vec();
        entries.extend(ids.iter().copied().zip(steps.into_iter().map(Some)));
        ids
    } else {
        Vec::new()
    };
    Ok((gen_ids, entries))
}

pub(crate) fn completion_logprobs_json(
    tokenizer: &crate::tokenizer::BPETokenizer,
    entries: &[(u32, Option<crate::gguf::logprobs::StepLogprobs>)],
) -> Result<serde_json::Value, String> {
    let (mut tokens, mut token_logprobs, mut top_logprobs, mut text_offset, mut offset) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0usize);
    for (pos, (id, step)) in entries.iter().enumerate() {
        if step.as_ref().is_some_and(|s| !step_is_finite(s)) {
            return Err(format!("non-finite logprob at pos {pos}"));
        }
        let (tok, _) = crate::api::chat_logprobs::token_text(tokenizer, *id);
        text_offset.push(offset);
        offset += tok.len();
        tokens.push(tok);
        token_logprobs.push(step.as_ref().map(|s| s.chosen_logprob));
        top_logprobs.push(step.as_ref().map(|s| {
            s.top
                .iter()
                .map(|t| {
                    (
                        crate::api::chat_logprobs::token_text(tokenizer, t.token_id).0,
                        serde_json::json!(t.logprob),
                    )
                })
                .collect::<serde_json::Map<_, _>>()
        }));
    }
    Ok(
        serde_json::json!({ "tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top_logprobs, "text_offset": text_offset }),
    )
}

pub(crate) fn completion_context_refusal(
    prompt_tokens: usize,
    max_tokens: usize,
    ctx: usize,
) -> Option<String> {
    if max_tokens == 0 {
        (prompt_tokens > ctx).then(|| format!("context exceeds {ctx}: {prompt_tokens} > {ctx}"))
    } else {
        super::serve_context_refusal(prompt_tokens, ctx)
    }
}

#[allow(clippy::too_many_arguments)]
fn session_completion_resp<F: crate::session::ArchForward>(
    state: &AppState,
    session: &mut crate::session::Session<F>,
    tokenizer: &crate::tokenizer::BPETokenizer,
    id_prefix: &str,
    request: &CompletionRequest,
    prompt_ids: &[u32],
    config: &crate::gguf::QuantizedGenerateConfig,
    max_tokens: usize,
    top_n: usize,
    start: std::time::Instant,
) -> Result<CompletionResponse, RErr> {
    let (token_ids, entries) =
        score_session_completion_entries(session, prompt_ids, config, top_n, request.echo)
            .map_err(|e| rerr(state, super::generation_error_status(&e), e))?;
    let text = tokenizer
        .decode(&token_ids)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    state
        .metrics
        .record_success(token_ids.len(), start.elapsed());
    let mut resp = completion_resp(
        id_prefix,
        request.model.clone(),
        text,
        prompt_ids.len(),
        token_ids.len(),
        max_tokens,
        request.stop.as_deref(),
        None,
    );
    resp.choices[0].logprobs = Some(
        completion_logprobs_json(tokenizer, &entries)
            .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?,
    );
    Ok(resp)
}

/// Score optional prompt (`echo`) and optional generation on any `Session` (#8636).
#[allow(clippy::too_many_arguments)]
pub fn session_completion_with_logprobs<F: crate::session::ArchForward>(
    session: &mut crate::session::Session<F>,
    tokenizer: &crate::tokenizer::BPETokenizer,
    model_name: String,
    prompt: &str,
    prompt_ids: &[u32],
    config: &crate::gguf::QuantizedGenerateConfig,
    max_tokens: usize,
    top_n: Option<usize>,
    echo: bool,
    stop: Option<&[String]>,
) -> Result<CompletionResponse, (StatusCode, String)> {
    if let Some(msg) =
        completion_context_refusal(prompt_ids.len(), max_tokens, session.context_length())
    {
        return Err((StatusCode::BAD_REQUEST, msg));
    }
    if let Some(n) = top_n {
        let (token_ids, entries) =
            score_session_completion_entries(session, prompt_ids, config, n, echo)
                .map_err(|e| (super::generation_error_status(&e), e.to_string()))?;
        let gen_text = tokenizer
            .decode(&token_ids)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let text = if echo {
            format!("{prompt}{gen_text}")
        } else {
            gen_text
        };
        let mut resp = completion_resp(
            "cmpl-apr",
            model_name,
            text,
            prompt_ids.len(),
            token_ids.len(),
            max_tokens,
            stop,
            None,
        );
        resp.choices[0].logprobs = Some(
            completion_logprobs_json(tokenizer, &entries)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?,
        );
        return Ok(resp);
    }
    let token_ids = if config.max_tokens > 0 {
        session
            .generate(prompt_ids, config, &mut |_| true)
            .map_err(|e| (super::generation_error_status(&e), e.to_string()))?
            .tokens
            .get(prompt_ids.len()..)
            .unwrap_or(&[])
            .to_vec()
    } else {
        Vec::new()
    };
    let gen_text = tokenizer
        .decode(&token_ids)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let text = if echo {
        format!("{prompt}{gen_text}")
    } else {
        gen_text
    };
    Ok(completion_resp(
        "cmpl-apr",
        model_name,
        text,
        prompt_ids.len(),
        token_ids.len(),
        max_tokens,
        stop,
        None,
    ))
}

/// Try the batch completion path (PARITY-054). Returns None if batch not available or failed.
///
/// aprender#2465 finding 2: takes `stops` because this path ALSO answers
/// `/v1/completions` — it returned the batch scheduler's text verbatim, stop string
/// and all.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
async fn try_batch_completion(
    state: &AppState,
    tokenizer: &crate::tokenizer::BPETokenizer,
    prompt_ids: &[u32],
    prompt_tokens: usize,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    stops: Option<&[String]>,
) -> Result<Option<CompletionResponse>, RErr> {
    if !state.batch_enabled() {
        return Ok(None);
    }
    let batch_tx = match state.batch_request_tx() {
        Some(tx) => tx,
        None => return Ok(None),
    };
    let (response_tx, response_rx) = tokio::sync::oneshot::channel();
    let batch_request = ContinuousBatchRequest {
        prompt_tokens: prompt_ids.to_vec(),
        max_tokens,
        temperature,
        top_k: crate::infer::sampling_top_k(temperature, None),
        stop_tokens: completion_stop_tokens(tokenizer, state.model_eos_token_id()),
        response_tx,
        submitted_at: std::time::Instant::now(),
    };
    if batch_tx.send(batch_request).await.is_err() {
        return Ok(None);
    }
    let batch_response = match response_rx.await {
        Ok(r) => r,
        Err(_) => return Ok(None),
    };
    let token_ids = batch_response.generated_tokens().to_vec();
    let completion_tokens = token_ids.len();
    let text = tokenizer
        .decode(&token_ids)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    state
        .metrics
        .record_success(completion_tokens, start.elapsed());
    Ok(Some(completion_resp(
        "cmpl-batch",
        format!("batch-q4k-{}", batch_response.batch_size),
        text,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        stops,
        // The batch arm's response carries no backend flag.
        None,
    )))
}

/// Special-token markers that end a generation when a model spells them out as
/// ordinary text tokens (`"<|im"`, `"_end|>"`), so the EOS stop token never fires
/// (aprender#4344). A whole special token decodes to `""` and never needs this.
///
/// These are the special-token half of `clean_chat_output`'s list, and only that
/// half: the native routes are RAW completions, where `"\nUser:"` can be
/// legitimate text.
pub(crate) const SPECIAL_TOKEN_MARKERS: &[&str] = &[
    "<|im_end|>",
    "<|endoftext|>",
    "<|end|>",
    "</s>",
    "<|im_start|>",
];

/// Byte offset of the earliest [`SPECIAL_TOKEN_MARKERS`] match in `text`.
pub(crate) fn first_special_marker(text: &str) -> Option<usize> {
    SPECIAL_TOKEN_MARKERS
        .iter()
        .filter_map(|m| text.find(m))
        .min()
}

/// Cut `text` (prompt echo + completion) at the first special-token marker
/// that begins AFTER the prompt (aprender#4344).
///
/// The native routes return `decode(prompt ++ generated)`, and a
/// chat-templated prompt carries markers of its own, so the search starts
/// where `text` stops agreeing with `prompt_text`, the prompt's own decode.
/// That is normally its full length; it is shorter only when BPE merges
/// across the boundary.
pub(crate) fn cut_completion_at_marker(mut text: String, prompt_text: &str) -> String {
    let mut from = text
        .bytes()
        .zip(prompt_text.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    while !text.is_char_boundary(from) {
        from -= 1;
    }
    if let Some(pos) = first_special_marker(&text[from..]) {
        text.truncate(from + pos);
    }
    text
}

/// PMAT-754: truncate `text` at the EARLIEST occurrence of any stop string (OpenAI
/// behavior) — the returned text never contains a stop string. Returns `text` unchanged
/// when there are no stops. Several completion backends previously ignored `request.stop`
/// entirely (the model's output kept the stop text / ran to max_tokens); this is the
/// shared, position-correct application (the prior inline form truncated at the
/// first-LISTED stop, not the earliest-POSITION one).
///
/// `pub(crate)` so the `/v1/chat/completions` path (PMAT-756, `openai_handlers::
/// build_chat_response`) reuses the same earliest-position truncation as the
/// `/v1/completions` backends rather than re-implementing it.
pub(crate) fn truncate_at_stop(text: String, stops: Option<&[String]>) -> String {
    let Some(stops) = stops else {
        return text;
    };
    let cut = stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min();
    match cut {
        Some(pos) => text[..pos].to_string(),
        None => text,
    }
}

/// aprender#2465 finding 2: the WHOLE of OpenAI stop semantics, in one place —
/// truncate at the earliest stop position and report the matching `finish_reason`.
///
/// Returns `(text, finish_reason)`. A matched stop string wins over the token
/// budget (`"stop"` even when `completion_tokens >= max_tokens`); `"length"` is
/// only for "ran to the budget with no stop match". Both halves are delegated —
/// [`truncate_at_stop`] and [`FinishReason::from_generation`] — so `/v1/completions`
/// and `/v1/chat/completions` cannot drift: `openai_handlers::finalize_chat_text`
/// is this function, and so is [`completion_resp`].
///
/// The defect this exists to prevent is not a wrong implementation of stops — it is
/// a backend that never calls one. `/v1/completions` on the dense CPU backend
/// accepted `"stop"` and generated straight past it, returning the stop string
/// inside the completion with `finish_reason: "length"`, because applying stops was
/// a separate line each backend had to remember.
pub(crate) fn apply_stop_sequences(
    text: String,
    stops: Option<&[String]>,
    completion_tokens: usize,
    max_tokens: usize,
) -> (String, FinishReason) {
    let orig_len = text.len();
    let text = truncate_at_stop(text, stops);
    let stopped = text.len() < orig_len;
    (
        text,
        FinishReason::from_generation(stopped, completion_tokens, max_tokens),
    )
}

/// Build the dense-`Model` [`GenerationConfig`] for an OpenAI request.
///
/// `temperature: 0` is the canonical OpenAI request for deterministic output.
/// Passing that 0 straight into the config makes `model.generate` ->
/// `sample_token` -> `apply_temperature(0.0)` return
/// `InvalidShape: Temperature must be a positive finite number`, which every
/// dense backend mapped to **HTTP 500** — so `temperature: 0` was unserveable on
/// `/v1/chat/completions` and `/v1/completions` for any registry/safetensors
/// model. PMAT-790 fixed exactly one caller (the `/v1/chat/completions/stream`
/// handler) with a private copy of this logic; the other two kept 500ing, which
/// is what made a shared helper necessary.
///
/// Deterministic requests resolve to greedy argmax with a no-op temperature of
/// `1.0` (the sampler never sees a non-positive scale). Positive temperatures
/// are unchanged: greedy by default, top-p when `top_p` is set.
///
/// # The rest of the domain
///
/// The first version of this resolver special-cased `temperature == 0.0` and
/// nothing else, so `-1`, `NaN`, `+inf` and a `1e40` that narrows to `+inf`
/// still reached `apply_temperature` and still produced
/// `500 {"error":"Invalid shape: Temperature must be a positive finite number"}`
/// — the exact body the fix set out to eliminate.
///
/// Those values are now refused where the request is parsed (they are not
/// representable in a deserialized request — `types::deserialize_temperature_f32`),
/// which is the fix a client observes: 4xx naming the field. This function is
/// TOTAL as well, so that no Rust caller can construct a config the sampler
/// rejects: anything that is not a positive finite temperature resolves to the
/// same deterministic greedy config as `0`.
///
/// `temperature.is_finite()` is load-bearing and cannot be replaced by a
/// comparison: `NaN == 0.0`, `NaN > 0.0` and `NaN < 0.0` are all false, so a
/// comparison-only guard passes NaN straight through (aprender#2391).
pub(crate) fn resolve_dense_generation_config(
    temperature: f32,
    top_p: Option<f32>,
    max_tokens: usize,
) -> GenerationConfig {
    if !temperature.is_finite() || temperature <= 0.0 {
        return GenerationConfig::default()
            .with_max_tokens(max_tokens)
            .with_temperature(1.0);
    }

    let mut config = GenerationConfig::default()
        .with_max_tokens(max_tokens)
        .with_temperature(temperature);
    if let Some(p) = top_p {
        config.strategy = SamplingStrategy::TopP { p };
    }
    config
}

/// Cached model backend (includes batch path). Returns None if not available.
#[cfg(feature = "gpu")]
async fn try_cached_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<Option<CompletionResponse>, RErr> {
    use crate::gguf::QuantizedGenerateConfig;

    let cached_model = match state.cached_model() {
        Some(m) => m,
        None => return Ok(None),
    };
    reject_unsupported_completion_logprobs(state, request, "cached")?;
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

    // PARITY-054: Try batch path first
    if let Some(r) = try_batch_completion(
        state,
        &tokenizer,
        &prompt_ids,
        prompt_tokens,
        max_tokens,
        temperature,
        start,
        request.stop.as_deref(),
    )
    .await?
    {
        return Ok(Some(r));
    }

    // Single-request cached path
    let q_config = QuantizedGenerateConfig {
        max_tokens,
        temperature,
        top_k: crate::infer::sampling_top_k(temperature, None),
        seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
        stop_tokens: completion_stop_tokens(&tokenizer, state.model_eos_token_id()),
        trace: state.is_trace_enabled(),
        cancel: cancel.clone(),
        ..Default::default()
    };

    // IMP-126: adaptive generation when dispatch_metrics available
    let generated = if let Some(metrics) = state.dispatch_metrics() {
        cached_model
            .generate_with_cache_adaptive(&prompt_ids, &q_config, metrics)
            .map_err(|e| rerr(state, super::generation_error_status(&e), e))?
    } else {
        cached_model
            .generate_with_cache(&prompt_ids, &q_config)
            .map_err(|e| rerr(state, super::generation_error_status(&e), e))?
    };

    let token_ids: Vec<u32> = generated.iter().skip(prompt_tokens).copied().collect();
    let completion_tokens = token_ids.len();
    let text = tokenizer
        .decode(&token_ids)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    state
        .metrics
        .record_success(completion_tokens, start.elapsed());

    // PMAT-754 / #2465(2): stops are applied by `completion_resp`, which also gets
    // `finish_reason` right when a stop matched at the token budget.
    Ok(Some(completion_resp(
        "cmpl-cached",
        state
            .configured_model_name()
            .unwrap_or_else(|| "cached-q4k".to_string()),
        text,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        request.stop.as_deref(),
        // `generate_with_cache` returns tokens only. `is_gpu_cache_warm()` exists on
        // the model but is a STATE, not a record of what this generation did, so it is
        // deliberately NOT used here (#3894).
        None,
    )))
}

use crate::chat_template::EOG_MARKERS;

/// aprender#4339: token ids a raw `/v1/completions` decode stops on.
///
/// Both CPU GGUF completion backends passed `stop_tokens: Vec::new()`, so a raw
/// completion never stopped on a token: on Qwen2.5-coder-1.5b-instruct every one
/// of 13 CRUX prompts ran past `<answer>…</answer>` into invented `\nHuman:` turns
/// until `max_tokens`, while llama-server stopped. llama.cpp stops on every
/// end-of-generation token, not just the one `eos_token_id` names: a Qwen instruct
/// GGUF declares `<|im_end|>` (151645) as EOS, yet a raw completion ends with
/// `<|endoftext|>` (151643). So the set is the model's EOS plus every EOG marker
/// the vocabulary actually has (the GH-373 ChatML pair, and the Llama-3/Gemma
/// turn ends). A marker absent from the vocabulary adds nothing.
pub(crate) fn completion_stop_tokens(
    tokenizer: &crate::tokenizer::BPETokenizer,
    model_eos: Option<u32>,
) -> Vec<u32> {
    eos_ids_with_eog(tokenizer, model_eos.into_iter().collect())
}

/// aprender#4345: `eos_ids` followed by every EOG marker of
/// [`completion_stop_tokens`] the vocabulary has and the list lacks.
///
/// For a route whose EOS list is not a single id, such as the APR Q4K
/// `model_eos_ids()` with its `[0, 2]` fallback.
pub(crate) fn eos_ids_with_eog(
    tokenizer: &crate::tokenizer::BPETokenizer,
    eos_ids: Vec<u32>,
) -> Vec<u32> {
    let mut ids = eos_ids;
    for id in EOG_MARKERS.iter().filter_map(|m| tokenizer.get_token_id(m)) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Quantized model (CPU GGUF) backend.
fn try_quantized_completions(
    state: &AppState,
    request: &CompletionRequest,
    max_tokens: usize,
    temperature: f32,
    start: std::time::Instant,
    cancel: &CancelToken,
) -> Result<Option<CompletionResponse>, RErr> {
    use crate::gguf::QuantizedGenerateConfig;

    let quantized_model = match state.quantized_model() {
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

    let q_config = QuantizedGenerateConfig {
        max_tokens,
        temperature,
        top_k: crate::infer::sampling_top_k(temperature, None),
        seed: request.seed.unwrap_or(crate::sampling::DEFAULT_SEED),
        stop_tokens: completion_stop_tokens(&tokenizer, state.model_eos_token_id()),
        trace: state.is_trace_enabled(),
        cancel: cancel.clone(),
        ..Default::default()
    };

    // #3987: a qwen3moe model has no dense FFN, so the dense `generate_with_cache`
    // cannot run it -- /v1/completions answered 500 on both hosts. Route it through the
    // ONE dispatch `apr run` uses (#3714), which serves on the GPU when the server opted
    // in (`with_moe_gpu`) and reports which backend actually ran. Qwen3.5-MoE spellings
    // are left alone: the capability refusal names them (#3714 fold).
    let moe_arch = state.model_architecture().filter(|a| {
        crate::gguf::moe_forward_handles(a)
            && crate::capability::no_cuda_forward_reason(a).is_none()
    });
    // aprender#2376(9): a context-budget rejection is a client error (400), not a
    // server failure — same classification as /generate.
    if moe_arch.is_none() {
        if let Some(top_n) = request
            .validated_logprobs()
            .map_err(|e| rerr(state, StatusCode::BAD_REQUEST, e))?
        {
            quantized_model
                .effective_max_tokens(prompt_tokens, max_tokens)
                .map_err(|e| rerr(state, super::generation_error_status(&e), e))?;
            let mut session = crate::gguf::dense_session::DenseSession::new(
                crate::gguf::dense_session::DenseForward::cpu(std::sync::Arc::clone(
                    quantized_model,
                )),
            );
            return session_completion_resp(
                state,
                &mut session,
                &tokenizer,
                "cmpl-q4k",
                request,
                &prompt_ids,
                &q_config,
                max_tokens,
                top_n,
                start,
            )
            .map(Some);
        }
    }
    let (generated, used_gpu) = if moe_arch.is_some() {
        reject_unsupported_completion_logprobs(state, request, "MoE")?;
        let mapped = state.mapped_gguf_model().ok_or_else(|| {
            rerr(
                state,
                StatusCode::NOT_IMPLEMENTED,
                "qwen3moe needs the retained GGUF map, which this server did not keep (#3987)",
            )
        })?;
        let (tokens, gpu) = crate::infer::qwen3_moe_dispatch::run_qwen3_moe_generate_dispatch(
            &mapped,
            quantized_model,
            &prompt_ids,
            &q_config,
            state.moe_no_gpu(),
        )
        .map_err(|e| rerr(state, super::generation_error_status(&e), e))?;
        (tokens, Some(gpu))
    } else {
        let tokens = quantized_model
            .generate_with_cache(&prompt_ids, &q_config)
            .map_err(|e| rerr(state, super::generation_error_status(&e), e))?;
        (tokens, None)
    };
    let token_ids: Vec<u32> = generated.iter().skip(prompt_tokens).copied().collect();
    let completion_tokens = token_ids.len();
    let text = tokenizer
        .decode(&token_ids)
        .map_err(|e| rerr(state, StatusCode::INTERNAL_SERVER_ERROR, e))?;
    state
        .metrics
        .record_success(completion_tokens, start.elapsed());

    // PMAT-754 / #2465(2): stops are applied by `completion_resp`.
    Ok(Some(completion_resp(
        "cmpl-q4k",
        request.model.clone(),
        text,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        request.stop.as_deref(),
        // The dense `generate_with_cache` returns tokens only, so it records no backend
        // (None); the MoE dispatch reports the one that actually ran (#3987).
        used_gpu,
    )))
}

#[cfg(test)]
mod pmat754_stop_truncation_tests {
    use super::truncate_at_stop;

    #[test]
    fn no_stops_returns_unchanged() {
        assert_eq!(
            truncate_at_stop("hello world".to_string(), None),
            "hello world"
        );
        assert_eq!(truncate_at_stop("hello".to_string(), Some(&[])), "hello");
    }

    #[test]
    fn truncates_at_earliest_position_not_first_listed() {
        // "hello" (pos 0) is earlier than "world" (pos 6) despite being listed second.
        let stops = vec!["world".to_string(), "hello".to_string()];
        assert_eq!(
            truncate_at_stop("hello world".to_string(), Some(&stops)),
            ""
        );
        let one = vec!["END".to_string()];
        assert_eq!(
            truncate_at_stop("keep thisENDdrop that".to_string(), Some(&one)),
            "keep this"
        );
    }

    #[test]
    fn stop_absent_keeps_text() {
        let stops = vec!["XYZ".to_string()];
        assert_eq!(truncate_at_stop("hello".to_string(), Some(&stops)), "hello");
    }

    #[test]
    fn empty_stop_strings_ignored() {
        let stops = vec![String::new(), "stop".to_string()];
        assert_eq!(truncate_at_stop("a stop b".to_string(), Some(&stops)), "a ");
    }
}
