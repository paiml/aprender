
/// The quantization actually present in the loaded weights.
///
/// Derived from the qtype of the projection tensors themselves — the ground
/// truth — not from GGUF's advisory `general.file_type`, which goes stale when
/// a file is requantized. Returns the modal qtype across every layer's
/// attention-output and FFN projections, or `None` when no layer carries a
/// qtype this build knows a name for. Never guesses "Q4_K_M".
#[cfg(feature = "inference")]
fn dominant_quantization(model: &realizar::gguf::OwnedQuantizedModel) -> Option<&'static str> {
    use std::collections::HashMap;

    let mut counts: HashMap<u32, usize> = HashMap::new();
    for layer in model.layers() {
        let mut tally = |qtype: u32| *counts.entry(qtype).or_insert(0) += 1;
        tally(layer.attn_output_weight.qtype);
        tally(layer.ffn_up_weight.qtype);
        tally(layer.ffn_down_weight.qtype);
        if let Some(gate) = layer.ffn_gate_weight.as_ref() {
            tally(gate.qtype);
        }
    }
    counts
        .into_iter()
        .filter_map(|(qtype, n)| realizar::api::gguf_qtype_name(qtype).map(|name| (name, n)))
        .max_by_key(|&(_, n)| n)
        .map(|(name, _)| name)
}

/// Everything this process actually knows about the model it just loaded.
///
/// Facts come from three places, all measured: the file (size, container
/// format from magic bytes), the loaded weights (architecture, quantization,
/// the model's own advertised context length) and the operator's flags
/// (`--context-length`). No field is defaulted — an unmeasured field is
/// reported as absent by the metadata handlers.
#[cfg(feature = "inference")]
fn measured_model_source(
    model: &realizar::gguf::OwnedQuantizedModel,
    mapped: Option<&realizar::gguf::MappedGGUFModel>,
    config: &ServerConfig,
) -> realizar::api::ModelSourceInfo {
    let base = config
        .model_path
        .as_deref()
        .map(realizar::api::ModelSourceInfo::from_path)
        .unwrap_or_default();

    let mut source = base
        .with_architecture(model.config().architecture.as_str())
        .with_model_max_context_length(model.config().context_length)
        .with_context_length(config.context_length);
    if let Some(name) = config.resolved_model_name() {
        source = source.with_name(name);
    }
    if let Some(quantization) = dominant_quantization(model) {
        source = source.with_quantization(quantization);
    }
    // #4254: counted from the file's own tensor table, which is the whole model. The
    // owned model is not: the Qwen3.5 hybrid reaches the servers as its BASE (#3571).
    if let Some(mapped) = mapped {
        source = source
            .with_parameter_count(gguf_parameter_count(&mapped.model))
            .with_quantization_mix(gguf_quantization_mix(&mapped.model));
    }
    source
}

/// #4254: [`dominant_quantization`]'s rule, read off the GGUF's own tensor table: the
/// modal qtype across every layer's attention-output and FFN projections. The Qwen3.5
/// hybrid has no owned model to ask, so the tensor table is the only measurement it has.
/// The embedding is left out on both paths — on a 0.8B model its Q6_K would outweigh
/// every Q4_K projection, and it is not what "the model's quantization" names.
#[cfg(feature = "inference")]
fn gguf_dominant_quantization(model: &realizar::gguf::GGUFModel) -> Option<&'static str> {
    use std::collections::HashMap;

    const PROJECTIONS: [&str; 4] = [
        ".attn_output.weight",
        ".ffn_up.weight",
        ".ffn_down.weight",
        ".ffn_gate.weight",
    ];
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for t in model
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("blk.") && PROJECTIONS.iter().any(|p| t.name.ends_with(p)))
    {
        *counts.entry(t.qtype).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .filter_map(|(qtype, n)| realizar::api::gguf_qtype_name(qtype).map(|name| (name, n)))
        .max_by_key(|&(_, n)| n)
        .map(|(name, _)| name)
}

/// SP-13 (#6570): the name of the quantization mix, where the tensors show one.
///
/// `Q4_K_M` and `Q4_K_S` share the modal qtype `Q4_K`; the medium mix is the one
/// that gives some layers' `attn_v` and `ffn_down` `Q6_K`. Read off the tensors
/// like the modal qtype, never off the advisory `general.file_type`.
#[cfg(feature = "inference")]
fn gguf_quantization_mix(model: &realizar::gguf::GGUFModel) -> Option<&'static str> {
    let medium = model.tensors.iter().any(|t| {
        t.name.starts_with("blk.")
            && (t.name.ends_with(".attn_v.weight") || t.name.ends_with(".ffn_down.weight"))
            && realizar::api::gguf_qtype_name(t.qtype) == Some("Q6_K")
    });
    (medium && gguf_dominant_quantization(model) == Some("Q4_K")).then_some("Q4_K_M")
}

/// #4254: every element of every tensor the GGUF declares.
#[cfg(feature = "inference")]
fn gguf_parameter_count(model: &realizar::gguf::GGUFModel) -> u64 {
    model.tensors.iter().map(|t| t.dims.iter().product::<u64>()).sum()
}

/// Run the CPU inference server
///
/// `mapped_model` is `None` for non-GGUF formats (APR / SafeTensors). For
/// GGUF this MUST be `Some(Arc<MappedGGUFModel>)` retained from the loader
/// — aprender#1789 Option B threads this into AppState so qwen3_moe chat
/// dispatch via `try_qwen3_moe_backend` can borrow per-expert tensors
/// directly from the mmap (the mapped model MUST outlive any inference
/// call). For non-MoE GGUF archs this is just an extra Arc reference.
#[cfg(feature = "inference")]
fn run_cpu_server(
    quantized_model: realizar::gguf::OwnedQuantizedModel,
    vocab: Vec<String>,
    mapped_model: Option<std::sync::Arc<realizar::gguf::MappedGGUFModel>>,
    config: &ServerConfig,
    offload: Option<realizar::api::OffloadReport>,
) -> Result<()> {
    let state = build_cpu_gguf_state(quantized_model, vocab, mapped_model, config, offload)?;
    serve_router(state, config)
}

/// The CPU serving state: the owned model, its measured source and the loader's
/// resolution — everything [`run_cpu_server`] serves, short of the socket.
#[cfg(feature = "inference")]
fn build_cpu_gguf_state(
    quantized_model: realizar::gguf::OwnedQuantizedModel,
    vocab: Vec<String>,
    mapped_model: Option<std::sync::Arc<realizar::gguf::MappedGGUFModel>>,
    config: &ServerConfig,
    offload: Option<realizar::api::OffloadReport>,
) -> Result<realizar::api::AppState> {
    use realizar::api::AppState;

    // Measure the model BEFORE it is moved into AppState. Anything not
    // measurable here stays absent — `/realize/model` no longer substitutes
    // `size_bytes: 0` / `context_length: 4096` / `quantization: "Q4_K_M"`.
    let model_source = measured_model_source(&quantized_model, mapped_model.as_deref(), config);

    let mut state = AppState::with_quantized_model_and_vocab(quantized_model, vocab)
        .map_err(|e| CliError::InferenceFailed(format!("Failed to create app state: {e}")))?
        .with_model_source(model_source);
    if let Some(mapped) = mapped_model {
        state = state.with_mapped_gguf_model(mapped);
    }
    let mut state = state.with_verbose(config.verbose); // GH-152: Pass verbose flag to handlers
    // PP-14/PP-15: the resolution the loader printed, retained so
    // `/v1/effective-config` reports it. `None` on the paths that do not know
    // the layer count — absent, never a fabricated zero.
    if let Some(offload) = offload {
        state = state.with_offload_report(offload);
    }
    Ok(state)
}

/// SP-13 (#6570): the batched-GPU serving state, its source measured BEFORE the
/// weights move into the cache.
///
/// [`start_gguf_server_gpu_batched`] used to build its state from the cached model
/// and vocab alone, so `/api/tags` on `--gpu --batch` named no quantization, family
/// or format — the one GGUF route where FALSIFY-SP077-007 could only read `null` —
/// while `/health` on the same process said `gpu`. The source is the same
/// [`measured_model_source`] every other dense route attaches.
///
/// `offload` is the loader's resolution, as in [`build_cpu_gguf_state`]: without it
/// `/v1/effective-config` on this route had no `server.build_commit` (#6570).
#[cfg(all(feature = "inference", any(test, feature = "cuda")))]
fn build_cached_gguf_state(
    quantized_model: realizar::gguf::OwnedQuantizedModel,
    vocab: Vec<String>,
    mapped_model: std::sync::Arc<realizar::gguf::MappedGGUFModel>,
    config: &ServerConfig,
    offload: Option<realizar::api::OffloadReport>,
) -> Result<realizar::api::AppState> {
    use realizar::api::AppState;
    use realizar::gguf::OwnedQuantizedModelCachedSync;

    let model_source = measured_model_source(&quantized_model, Some(&mapped_model), config);
    let cached_model = OwnedQuantizedModelCachedSync::new(quantized_model);
    let mut state = AppState::with_cached_model_and_vocab(cached_model, vocab)
        .map_err(|e| CliError::InferenceFailed(format!("Failed to create app state: {e}")))?
        .with_model_source(model_source)
        .with_mapped_gguf_model(mapped_model)
        .with_verbose(config.verbose); // GH-152: Pass verbose flag
    if let Some(offload) = offload {
        state = state.with_offload_report(offload);
    }
    Ok(state)
}

/// #3571: serve the Qwen3.5 hybrid from a resident session.
///
/// The dense servers cannot: the hybrid has no dense layers, and the base
/// `apr serve` used to hand them (#3608) was the embeddings, the final norm and
/// `lm_head` alone — HTTP 200 with 1024 tokens of `"\n"` on the CPU route, HTTP
/// 500 on the GPU one. The session is the one `apr chat` holds (#3595): built,
/// uploaded and F2-validated once, its decode state carried from one request to
/// the next.
///
/// The hybrid places every layer on one backend or none, so `--gpu-layers`
/// resolves to all of them or zero, and the line reports where they actually
/// are — a GPU that could not take the model is the printed fallback and
/// `resolved=0`, never a claim.
#[cfg(feature = "inference")]
fn start_qwen35_server(
    mapped_model: std::sync::Arc<realizar::gguf::MappedGGUFModel>,
    config: &ServerConfig,
) -> Result<()> {
    let state = build_qwen35_state(mapped_model, config)?;
    serve_router(state, config)
}

/// The serving state for the Qwen3.5 hybrid: the resident session, its resolution report
/// and its measured source — everything [`start_qwen35_server`] serves, short of the socket.
#[cfg(feature = "inference")]
fn build_qwen35_state(
    mapped_model: std::sync::Arc<realizar::gguf::MappedGGUFModel>,
    config: &ServerConfig,
) -> Result<realizar::api::AppState> {
    use realizar::api::AppState;
    use realizar::gguf::qwen35_session::Qwen35Session;

    let vocab = extract_gguf_vocab(&mapped_model)?;
    let (m, wbytes) = (&mapped_model.model, mapped_model.data().len() as u64);
    let layers_hint = u32::try_from(m.num_layers().unwrap_or(1)).unwrap_or(u32::MAX);
    let heads = m.num_heads().unwrap_or(16).max(1);
    let kv_heads = m.num_kv_heads().unwrap_or(heads).max(1);
    let head_dim = (m.embedding_dim().unwrap_or(2048) / heads).max(1);
    let served_ctx = config.context_length.min(m.context_length().unwrap_or(config.context_length).max(1));
    let profile = crate::vram_solver::ModelMemoryProfile::from_session_dims(layers_hint, wbytes, served_ctx, kv_heads, head_dim, 2, true);
    let req = crate::vram_solver::PlacementRequest { gpu: config.gpu, no_gpu: config.no_gpu, backend: config.backend.as_deref(), gpu_layers: config.gpu_layers };
    let dec = crate::vram_solver::resolve_serve_placement(&profile, &req)?;
    let force_cpu = !matches!(dec.mode, crate::vram_solver::PlacementMode::FullGpu);
    let session = Qwen35Session::load(&mapped_model, force_cpu)
        .map_err(|e| CliError::ModelLoadFailed(format!("Failed to load the Qwen3.5 hybrid: {e}")))?;
    let total_layers = u32::try_from(session.num_layers()).unwrap_or(u32::MAX);
    // Refuses a partial --gpu-layers before a request is ever served.
    config.resolve_layers(total_layers)?;
    let on_gpu = session.on_gpu();
    if config.wants_accelerator() && !on_gpu {
        let why = session.notices().join("; ");
        config.refuse_unengaged_accelerator(&why)?;
        eprintln!(
            "{}",
            format!("warning: the default GPU could not be used, serving on the CPU: {why}")
                .yellow()
        );
    }
    let resolved_layers = if on_gpu { total_layers } else { 0 };
    let context_length = session.context_length();
    println!(
        "{}",
        format!(
            "Model ready: Qwen3.5 hybrid, {total_layers} layers resident on the {}, declared context {context_length} tokens",
            if on_gpu { "GPU" } else { "CPU" }
        )
        .green()
    );
    // #3719 (apr code) reads a cell's thinking mode from this line. It reports what the chat
    // endpoint will render — the template the SHARED selection picks for this architecture
    // (`format_messages` -> `detect_format_from_name`, the path run and chat use too, never a
    // template named here: #3755 is replacing the one it picks today), and the thinking mode
    // read off that template's own rendering. It is the server's DEFAULT; #3723 lets a
    // request choose.
    let architecture = mapped_model.model.architecture().unwrap_or("qwen35");
    let template = realizar::chat_template::detect_format_from_name(architecture);
    println!(
        "chat template: {template:?} (thinking {})",
        rendered_thinking_mode(architecture)
    );
    println!(
        "gpu-layers: requested={} resolved={resolved_layers} total={total_layers} (backend={})",
        config
            .gpu_layers
            .map_or_else(|| "none".to_string(), |r| r.to_string()),
        if on_gpu { "cuda" } else { "cpu" }
    );
    let offload = super::offload_report(config, resolved_layers, total_layers);

    let model_source = config
        .model_path
        .as_deref()
        .map(realizar::api::ModelSourceInfo::from_path)
        .unwrap_or_default()
        .with_architecture("qwen35")
        .with_model_max_context_length(context_length)
        .with_context_length(config.context_length)
        .with_parameter_count(gguf_parameter_count(&mapped_model.model))
        .with_quantization_mix(gguf_quantization_mix(&mapped_model.model));
    // #4254: the v0.69.1 CPU asset served this model with `quantization: null`.
    let model_source = match gguf_dominant_quantization(&mapped_model.model) {
        Some(q) => model_source.with_quantization(q),
        None => model_source,
    };
    let model_source = match config.resolved_model_name() {
        Some(name) => model_source.with_name(name),
        None => model_source,
    };
    let state = AppState::with_qwen35_session(session, mapped_model, vocab)
        .map_err(|e| CliError::InferenceFailed(format!("Failed to create app state: {e}")))?
        .with_model_source(model_source)
        .with_verbose(config.verbose)
        .with_offload_report(offload);
    // #5293: on the GPU, concurrent chat requests decode as one batch; a lone
    // request is still one turn of the session. The batched step serves up to
    // 16 slots (#5279), the top of the serving-shape ladder.
    #[cfg(feature = "cuda")]
    let state = if on_gpu {
        let batch_config = realizar::api::cuda_batch_scheduler::CudaBatchConfig::from_env_or(16);
        println!(
            "  CONTINUOUS BATCHING: max_batch={}, window={}ms (#5293)",
            batch_config.max_batch, batch_config.window_ms
        );
        state.with_qwen35_batch_scheduler(batch_config)
    } else {
        state
    };
    Ok(state)
}

/// #3571 unit (2), the cop's condition (b): the hybrid's generic stack is legitimately zero
/// layers, so `apr serve` must route it to its resident session BEFORE the zero-layer refusal
/// of unit (1) — and must still refuse any other zero-layer stack.
/// The thinking mode a chat template actually renders for `architecture`: its assistant prefix
/// ending in a closed `</think>` pre-fills an empty think block (thinking off), an open
/// `<think>` forces one (on), anything else leaves it to the model. Read off the rendering, not
/// the template's name, so a replacement template reports itself (#3755).
#[cfg(feature = "inference")]
fn rendered_thinking_mode(architecture: &str) -> &'static str {
    // The render the chat endpoint does (`format_chat_messages` is this call).
    let probe = [realizar::chat_template::ChatMessage::new("user", "x")];
    let rendered =
        realizar::chat_template::format_messages(&probe, Some(architecture)).unwrap_or_default();
    let tail = rendered.trim_end();
    if tail.ends_with("</think>") {
        "off"
    } else if tail.ends_with("<think>") {
        "on"
    } else {
        "the model's choice"
    }
}

#[cfg(test)]
mod qwen35_serve_route_tests {
    use super::*;

    const MODEL: &str = "/home/noah/models/Qwen3.5-0.8B-Q4_K_M.gguf";

    #[test]
    fn qwen35_serve_passes_the_zero_layer_refusal_through_its_session() {
        if !Path::new(MODEL).exists() {
            eprintln!("SKIP: {MODEL} is absent");
            return;
        }
        let mapped = std::sync::Arc::new(
            realizar::gguf::MappedGGUFModel::from_path(MODEL).expect("map the GGUF"),
        );
        // start_gguf_server takes the hybrid branch first ...
        assert!(realizar::gguf::hybrid_forward_handles(
            mapped.model.architecture().unwrap_or_default()
        ));
        // ... because the dense loader would (rightly) refuse its zero-layer base,
        match build_serve_model(&mapped) {
            Err(CliError::ModelLoadFailed(msg)) => assert!(msg.contains("#3571"), "{msg}"),
            other => panic!("the dense loader must refuse the base: {:?}", other.map(|m| m.layers().len())),
        }
        // ... and the hybrid route builds a state that serves every layer from the session.
        let config = ServerConfig {
            no_gpu: true,
            ..ServerConfig::default()
        };
        let state = build_qwen35_state(mapped, &config).expect("qwen35 serve passes");
        let served = state.qwen35_session().expect("a resident session");
        let layers = served.session.lock().expect("lock").num_layers();
        assert!(layers > 0, "the session holds the hybrid's layers: {layers}");
    }

    /// #4254: the v0.69.1 CPU asset served Qwen3.5 with `quantization: null` and
    /// `parameter_count: null` in `/v1/effective-config` — the hybrid path built its
    /// source from the path alone. Both are now read off the GGUF's own tensor table.
    #[test]
    fn qwen35_serve_source_carries_quantization_and_parameter_count_4254() {
        if !Path::new(MODEL).exists() {
            eprintln!("SKIP: {MODEL} is absent");
            return;
        }
        let mapped = std::sync::Arc::new(
            realizar::gguf::MappedGGUFModel::from_path(MODEL).expect("map the GGUF"),
        );
        let config = ServerConfig {
            no_gpu: true,
            ..ServerConfig::default()
        };
        let state = build_qwen35_state(mapped, &config).expect("qwen35 serve passes");
        let body = realizar::api::effective_config(&state);
        // A Q4_K_M file holds most of its weight elements in Q4_K (some
        // projections are Q6_K); "Q4_K_M" is a file label, not a tensor type.
        assert_eq!(body.model.quantization.as_deref(), Some("Q4_K"));
        // ... and `/api/tags` names the label, as Ollama does (SP-13, #6570).
        let mix = state.model_source().and_then(|s| s.quantization_mix());
        assert_eq!(mix, Some("Q4_K_M"));
        // Qwen3.5-0.8B: a count, not a label — anything off by 10x is a wrong sum.
        let n = body.model.parameter_count.expect("parameter_count is measured");
        assert!((500_000_000..1_500_000_000).contains(&n), "parameter_count {n}");
        assert_eq!(body.compute_class, "cpu");
    }

    /// #4254: one process, two endpoints, one answer. `/v1/effective-config` on the
    /// hybrid named no backend (`backend_loaded: []`, `compute_class: unknown`), no
    /// quantization and no parameter count while `/health` said `cpu` — and listed a
    /// `gpu` feature this binary cannot dispatch to.
    #[test]
    fn qwen35_effective_config_agrees_with_health() {
        use axum::body::Body;
        use axum::http::Request;
        use tower::ServiceExt;

        if !Path::new(MODEL).exists() {
            eprintln!("SKIP: {MODEL} is absent");
            return;
        }
        let mapped = std::sync::Arc::new(
            realizar::gguf::MappedGGUFModel::from_path(MODEL).expect("map the GGUF"),
        );
        let want_params =
            realizar::gguf::forward_qwen35::qwen35_known_issue::gguf_param_count(&mapped.model);
        let config = ServerConfig {
            no_gpu: true,
            ..ServerConfig::default()
        };
        let state = build_qwen35_state(mapped, &config).expect("qwen35 state");
        let router = build_gguf_router(state, &config, super::super::auth::AuthGate::disabled());
        let get = |uri: &'static str| {
            let router = router.clone();
            async move {
                let req = Request::builder().uri(uri).body(Body::empty()).expect("request");
                let resp = router.oneshot(req).await.expect("route");
                let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                    .await
                    .expect("body");
                serde_json::from_slice::<serde_json::Value>(&bytes).expect("JSON")
            }
        };
        let (health, ec) = tokio::runtime::Runtime::new()
            .expect("runtime")
            .block_on(async { (get("/health").await, get("/v1/effective-config").await) });

        assert_eq!(health["compute_mode"], "cpu", "{health}");
        assert_eq!(ec["compute_class"], "cpu", "must agree with /health: {ec}");
        assert_eq!(ec["backend_loaded"], serde_json::json!(["cpu"]), "{ec}");
        let q = ec["model"]["quantization"].as_str().expect("quantization named");
        assert!(q.starts_with('Q'), "a GGUF qtype name, got {q:?}");
        assert_eq!(ec["model"]["parameter_count"], want_params, "{ec}");
        assert!(
            (600_000_000..1_000_000_000).contains(&want_params),
            "fixture: the 0.8B file counts {want_params}"
        );
        // The launcher's own set decides which accelerators are dispatchable.
        let features: Vec<&str> = ec["build_features"]
            .as_array()
            .expect("build_features")
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();
        assert_eq!(features.contains(&"gpu"), cfg!(feature = "wgpu"), "{features:?}");
        assert_eq!(features.contains(&"cuda"), cfg!(feature = "cuda"), "{features:?}");
        let commit = ec["server"]["build_commit"].as_str().expect("build_commit");
        assert_eq!(commit, env!("APR_GIT_SHA"));
        assert!(!commit.ends_with("+no-git"), "built from a checkout: {commit}");
    }

    /// The startup line's thinking mode is read off what the template renders.
    #[test]
    fn the_thinking_mode_is_read_off_the_rendered_template() {
        // Today's qwen35 selection pre-fills an empty think block; whichever template #3755
        // puts in its place, the line must report what that one renders.
        let rendered = realizar::chat_template::format_messages(
            &[realizar::chat_template::ChatMessage::new("user", "x")],
            Some("qwen35"),
        )
        .expect("the qwen35 template renders");
        let want = if rendered.trim_end().ends_with("</think>") {
            "off"
        } else if rendered.trim_end().ends_with("<think>") {
            "on"
        } else {
            "the model's choice"
        };
        assert_eq!(rendered_thinking_mode("qwen35"), want, "{rendered:?}");
        // A plain ChatML model pre-fills nothing: the choice is the model's.
        assert_eq!(rendered_thinking_mode("qwen2"), "the model's choice");
    }
}

/// FALSIFY-AUTH-001 for the GGUF router: `build_gguf_router` mounts realizar's REAL
/// router (`/v1/chat/completions`, `/v1/models`, `/health`, ...) behind the Bearer
/// gate, so these tests drive the same seam `serve_router` serves through. The state
/// is model-free (`AppState::demo_mock`): auth runs before any handler, so no weights
/// are needed to prove that a request without the key never reaches one.
#[cfg(all(test, feature = "inference"))]
mod gguf_router_auth_tests {
    #![allow(clippy::unwrap_used, clippy::disallowed_methods)]

    use super::super::auth::AuthGate;
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{header, HeaderMap, Method, Request, StatusCode};
    use serde_json::Value;
    use tower::ServiceExt as _;

    const CHAT_BODY: &str =
        r#"{"model":"x","messages":[{"role":"user","content":"Hi"}],"max_tokens":1}"#;

    /// FX-14: `build_gguf_router_from_config` wires `ServerConfig.api_key` into the GGUF router.
    #[tokio::test]
    async fn gguf_router_from_config_enforces_api_key_flag() {
        let state = realizar::api::AppState::demo_mock().expect("model-free state");
        let cfg = ServerConfig {
            api_key: Some("flag-secret".to_string()),
            ..Default::default()
        };
        let app = build_gguf_router_from_config(state, &cfg)
            .expect("valid api_key builds GGUF router");

        // Refusal path: empty config.api_key fails closed before server bind.
        let bad_cfg = ServerConfig {
            api_key: Some(String::new()),
            ..Default::default()
        };
        let bad_state = realizar::api::AppState::demo_mock().expect("model-free state");
        assert!(
            build_gguf_router_from_config(bad_state, &bad_cfg).is_err(),
            "build_gguf_router_from_config must refuse empty api_key"
        );

        // Missing auth -> 401
        let (st, _, _) = fire(app.clone(), Method::GET, "/health", None).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        // Wrong Bearer -> 401
        let (st, _, _) = fire(app.clone(), Method::GET, "/health", Some("Bearer wrong")).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        // Valid Bearer -> passes auth gate and reaches demo_mock /health (503, not 401/404)
        let (st, _, _) = fire(
            app.clone(),
            Method::GET,
            "/health",
            Some("Bearer flag-secret"),
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        // Valid x-api-key -> passes auth gate and reaches demo_mock /health (503, not 401/404)
        let req = Request::builder()
            .method(Method::GET)
            .uri("/health")
            .header("x-api-key", "flag-secret")
            .body(Body::empty())
            .expect("request builds");
        let resp = app.oneshot(req).await.expect("router answers");
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    fn router(gate: AuthGate) -> axum::Router {
        let state = realizar::api::AppState::demo_mock().expect("model-free state");
        build_gguf_router(state, &ServerConfig::default(), gate)
    }

    async fn fire(
        router: axum::Router,
        method: Method,
        path: &str,
        authorization: Option<&str>,
    ) -> (StatusCode, HeaderMap, Value) {
        let mut builder = Request::builder().method(method.clone()).uri(path);
        let body = if method == Method::POST {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(CHAT_BODY)
        } else {
            Body::empty()
        };
        if let Some(value) = authorization {
            builder = builder.header(header::AUTHORIZATION, value);
        }
        let resp = router
            .oneshot(builder.body(body).expect("request builds"))
            .await
            .expect("router answers");
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, headers, json)
    }

    #[tokio::test]
    async fn gguf_router_refuses_without_bearer() {
        for (method, path) in [
            (Method::POST, "/v1/chat/completions"),
            (Method::GET, "/health"),
            (Method::GET, "/v1/models"),
        ] {
            let (status, headers, body) = fire(
                router(AuthGate::from_plain_key("k")),
                method.clone(),
                path,
                None,
            )
            .await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}: {body}");
            assert_eq!(
                body["error"].as_str(),
                Some("unauthorized"),
                "{method} {path}: {body}"
            );
            assert_eq!(
                headers
                    .get(header::WWW_AUTHENTICATE)
                    .and_then(|v| v.to_str().ok()),
                Some("Bearer"),
                "{method} {path}: 401 must carry WWW-Authenticate: Bearer"
            );
        }
    }

    #[tokio::test]
    async fn gguf_router_refuses_a_wrong_bearer() {
        let (status, _, body) = fire(
            router(AuthGate::from_plain_key("k")),
            Method::POST,
            "/v1/chat/completions",
            Some("Bearer wrong"),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
        assert_eq!(body["error"].as_str(), Some("unauthorized"), "{body}");
    }

    #[tokio::test]
    async fn gguf_router_admits_the_right_bearer() {
        // The model-free state answers the chat route with its own "no model"
        // 503 "No model available" (a 200 needs real weights); that exact answer proves the
        // request reached the handler, so a missing route (404) or a gate refusal (401) fails.
        let (status, _, body) = fire(
            router(AuthGate::from_plain_key("k")),
            Method::POST,
            "/v1/chat/completions",
            Some("Bearer k"),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert!(body["error"].as_str().is_some_and(|e| e.contains("No model available")), "{body}");
        assert_ne!(status, StatusCode::UNAUTHORIZED, "{body}");
        let (status, _, body) = fire(
            router(AuthGate::from_plain_key("k")),
            Method::GET,
            "/health",
            Some("Bearer k"),
        )
        .await;
        // A model-free state reports itself as still loading (503); the point is that
        // the health handler answered, not the gate.
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["status"].as_str(), Some("loading"), "{body}");
    }

    /// `AuthGate::from_env()` yields a disabled gate when neither env var is set (this test uses
    /// `AuthGate::disabled()` directly; the `serve_router` env wiring itself is a one-line call, untested);
    /// the seam must not change behaviour in that case (documented upstream
    /// semantics: with no key, `from_env()` warns and serves open).
    #[tokio::test]
    async fn gguf_router_disabled_gate_is_open() {
        let (status, _, body) =
            fire(router(AuthGate::disabled()), Method::GET, "/health", None).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["status"].as_str(), Some("loading"), "{body}");
    }
}

/// Build realizar's full router over `state` behind the Bearer gate.
///
/// HELIX-IDEA-009 / FALSIFY-AUTH-001: every route on the returned router is gated
/// by `auth_gate` via `super::auth::layer`, `/health` included — the auth contract
/// says health and metrics are NOT exempt. Behind the AWS Lambda
/// Web Adapter that is fine (its readiness check treats any 100-499
/// status as ready), but an ALB or a k8s httpGet probe counts a 401 as unhealthy: pass
/// the probe the key, or `AuthGate::disabled()` to bypass.
///
/// The GGUF/Qwen3.5 CPU path (and every other caller of `serve_router`) was built straight from
/// `create_router_with_config`: `APR_API_KEY_HASH` was set and
/// ignored, and the server answered 200 without a key (observed on v0.70.3 and
/// v0.71.4). The GPU-batched, CUDA and APR/SafeTensors GPU starters build through this helper
/// too (#5478); `tests_router_auth_5478` refuses any router built outside `auth::layer`.
/// `serve_router` is a thin wrapper that supplies `AuthGate::from_env()`;
/// the seam exists so the wiring is testable without a socket or model weights.
#[cfg(feature = "inference")]
fn build_gguf_router(
    mut state: realizar::api::AppState,
    config: &ServerConfig,
    auth_gate: super::auth::AuthGate,
) -> axum::Router {
    let has_model_name = config
        .model_name
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    if state.configured_model_name().is_none() || has_model_name {
        if let Some(name) = config.resolved_model_name() {
            state = state.with_served_model_name(name);
        }
    }
    super::auth::layer(
        auth_gate,
        realizar::api::create_router_with_config(state, config.router_config()),
    )
}

/// FX-14: production GGUF router assembly deriving `AuthGate` from `config.api_key` / env.
/// Shared by all 6 GGUF/APR/SafeTensors-GPU startup sites and tested directly over HTTP.
/// Refuses to start on an invalid `config.api_key` or malformed `APR_API_KEY_HASH`,
/// matching `start_apr_server`, `gated_safetensors_app`, and `gated_wgpu_router`.
#[cfg(feature = "inference")]
fn build_gguf_router_from_config(
    state: realizar::api::AppState,
    config: &ServerConfig,
) -> Result<axum::Router> {
    let auth_gate = super::auth::AuthGate::try_from_config_and_env(config.api_key.as_deref())
        .map_err(|reason| CliError::ValidationFailed(format!("{reason}; refusing to start")))?;
    Ok(build_gguf_router(state, config, auth_gate))
}

/// Serve realizar's full router over `state` until Ctrl+C.
///
/// The half of [`run_cpu_server`] that does not depend on which model the
/// state holds — shared with [`start_qwen35_server`] (#3571), so the hybrid is
/// served by the same router, banner and shutdown as every other GGUF.
#[cfg(feature = "inference")]
fn serve_router(state: realizar::api::AppState, config: &ServerConfig) -> Result<()> {
    // aprender#2376(8): the banner is read from the router's own table, not restated.
    // The previous hand-written list named 11 of the 31 mounted routes and omitted
    // /tokenize, /realize/*, /models and the health probes entirely, while a
    // separate list printed before format detection named routes that 404.
    // #3991: read from the STATE the router is built with, before it moves.
    let endpoints = realizar::api::advertised_routes(&config.router_config(), &state);

    // Create realizar's full inference router (Ollama-parity endpoints).
    // --no-cors / --no-metrics must reach the router, not stop at the banner.
    // FALSIFY-AUTH-001: gated by --api-key / APR_API_KEY_HASH / APR_API_KEY like build_apr_cpu_router.
    let app = build_gguf_router_from_config(state, config)?;

    // Create tokio runtime and run server
    let runtime = tokio::runtime::Runtime::new()
        .map_err(|e| CliError::InferenceFailed(format!("Failed to create runtime: {e}")))?;

    let bind_addr = config.bind_addr();

    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| CliError::InferenceFailed(format!("Failed to bind: {e}")))?;

        println!();
        println!(
            "{}",
            format!("Inference server listening on http://{}", bind_addr)
                .green()
                .bold()
        );
        println!();
        println!("{}", "Endpoints:".cyan());
        for endpoint in &endpoints {
            println!("  {endpoint}");
        }
        println!();
        println!(
            "{}",
            "Performance targets: 100+ tok/s CPU, 500+ tok/s GPU".yellow()
        );
        println!("{}", "Press Ctrl+C to stop".dimmed());

        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .map_err(|e| CliError::InferenceFailed(format!("Server error: {e}")))?;

        println!();
        println!("{}", "Server stopped".yellow());
        Ok(())
    })
}

/// Start GGUF server with GPU batched inference (2X+ Ollama performance)
///
/// Uses OwnedQuantizedModelCachedSync with continuous batching scheduler
/// for maximum throughput on GPU. Measure it with `apr test llm bench`;
#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(all(feature = "inference", feature = "cuda"))]
fn start_gguf_server_gpu_batched(
    quantized_model: realizar::gguf::OwnedQuantizedModel,
    vocab: Vec<String>,
    mapped_model: std::sync::Arc<realizar::gguf::MappedGGUFModel>,
    config: &ServerConfig,
    offload: realizar::api::OffloadReport,
) -> Result<()> {
    use realizar::api::{spawn_batch_processor, BatchConfig};

    println!(
        "{}",
        "Enabling GPU batched inference (2X+ Ollama)...".cyan()
    );

    // Create tokio runtime FIRST (needed for batch processor spawn)
    let runtime = tokio::runtime::Runtime::new()
        .map_err(|e| CliError::InferenceFailed(format!("Failed to create runtime: {e}")))?;

    // Cached model for scheduler reuse, with its measured source (SP-13), real vocab and
    // the mapped GGUF (aprender#1789 Option B: qwen3_moe chat dispatch via
    // `try_qwen3_moe_backend` borrows per-expert tensors from it).
    // OwnedQuantizedModelCachedSync handles GPU caching internally via warmup_gpu_cache().
    let state =
        build_cached_gguf_state(quantized_model, vocab, mapped_model, config, Some(offload))?;

    // Get Arc'd model for batch processor
    let cached_model_arc = state
        .cached_model()
        .expect("cached_model should exist")
        .clone();

    // Warmup GPU cache
    println!("  Warming up GPU cache...");
    match cached_model_arc.warmup_gpu_cache() {
        Ok((memory_bytes, num_layers)) => {
            println!(
                "  GPU cache ready: {:.2} GB ({} layers)",
                memory_bytes as f64 / 1e9,
                num_layers
            );
        }
        Err(e) => {
            eprintln!("  Warning: GPU cache warmup failed: {e}");
        }
    }

    // Configure batch processing
    let batch_config = BatchConfig::default();
    println!("  Batch window: {}ms", batch_config.window_ms);
    println!("  Optimal batch: {}", batch_config.optimal_batch);
    println!("  GPU threshold: {}", batch_config.gpu_threshold);

    let bind_addr = config.bind_addr();

    // Run everything inside the runtime context
    runtime.block_on(async move {
        // Spawn batch processor task (requires Tokio runtime)
        let batch_tx = spawn_batch_processor(cached_model_arc, batch_config.clone());
        println!("  Batch processor: RUNNING");

        // Add batch support to state
        let state = state.with_batch_config(batch_tx, batch_config);

        // Create router
        let app = build_gguf_router_from_config(state, config)?; // #5478

        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .map_err(|e| CliError::InferenceFailed(format!("Failed to bind: {e}")))?;

        println!();
        println!(
            "{}",
            format!("GPU Batched Server listening on http://{}", bind_addr)
                .green()
                .bold()
        );
        println!();
        println!("{}", "2X Ollama Endpoints:".cyan());
        println!("  GET  /health              - Health check");
        println!("  GET  /v1/gpu/status       - GPU cache status");
        println!("  POST /v1/completions      - OpenAI-compatible (batched)");
        println!("  POST /v1/batch/completions - Explicit batch inference");
        println!();
        println!(
            "{}",
            // #2696: this printed "Performance: 800+ tok/s (2.8x Ollama)" —
            // a throughput comparison asserted by a server that had measured
            // nothing, on a path that in fact HANGS on four concurrent chat
            // requests. A claim a user reads as a result must come from a
            // measurement; there is none here, so there is no claim.
            "Batched inference enabled. Measure with `apr test llm bench`.".yellow()
        );
        println!("{}", "Press Ctrl+C to stop".dimmed());

        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .map_err(|e| CliError::InferenceFailed(format!("Server error: {e}")))?;

        println!();
        println!("{}", "Server stopped".yellow());
        Ok(())
    })
}

// ============================================================================
// Shutdown signal helper
// ============================================================================

/// Shutdown signal handler
#[cfg(feature = "inference")]
pub(crate) async fn shutdown_signal() {
    tokio::signal::ctrl_c()
        .await
        .expect("Failed to install Ctrl+C handler");
}

#[cfg(all(test, feature = "inference"))]
#[path = "tests_tags_health_sp13.rs"]
mod tests_tags_health_sp13;

/// The REAL GGUF router over the SP-13 Q4_K fixture, one per dense serving state
/// (`cpu` = [`build_cpu_gguf_state`], `batched` = [`build_cached_gguf_state`]).
///
/// SERVE-PARITY 0.77.0 (#6570) test seam for `tests_serve_parity_077`. Returned with
/// the model file the routers measured, which must outlive every request.
#[cfg(all(test, feature = "inference"))]
pub(super) struct ParityRouters {
    _fixture: tests_tags_health_sp13::Fixture,
    /// Size of the served file in bytes.
    pub(super) file_len: u64,
    /// `--context-length` the routers were configured with.
    pub(super) context_length: usize,
    /// `(label, router)` for every dense GGUF serving state.
    pub(super) routers: Vec<(&'static str, axum::Router)>,
}

#[cfg(all(test, feature = "inference"))]
pub(super) fn gguf_parity_routers_for_test(gate: &super::auth::AuthGate) -> ParityRouters {
    let f = tests_tags_health_sp13::fixture();
    let total_layers = u32::try_from(f.owned_model().layers().len()).expect("layer count");
    let offload = || Some(super::offload_report(&f.config, 0, total_layers));
    let cpu = build_cpu_gguf_state(
        f.owned_model(),
        f.vocab.clone(),
        Some(f.mapped.clone()),
        &f.config,
        offload(),
    )
    .expect("cpu state");
    let batched = build_cached_gguf_state(
        f.owned_model(),
        f.vocab.clone(),
        f.mapped.clone(),
        &f.config,
        offload(),
    )
    .expect("cached state");
    let path = f.config.model_path.as_ref().expect("fixture path");
    ParityRouters {
        file_len: std::fs::metadata(path).expect("stat").len(),
        context_length: f.config.context_length,
        routers: vec![
            ("cpu", build_gguf_router(cpu, &f.config, gate.clone())),
            ("batched", build_gguf_router(batched, &f.config, gate.clone())),
        ],
        _fixture: f,
    }
}

#[cfg(all(test, feature = "inference"))]
#[path = "tests/model_name_7484.rs"]
mod tests_model_name_7484;
