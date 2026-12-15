//! API Tests
//!
//! Split into parts for PMAT compliance (<2000 lines per file).
//!
//! Part organization:
//! - part_01: Unit tests, clean_chat_output, health/metrics endpoints (IMP-144-152)
//! - part_02: Generate endpoint tests, streaming tests
//! - part_03: Chat completion tests, OpenAI compatibility
//! - part_04: GPU inference tests (IMP-116+)
//! - part_05: Additional coverage tests
//! - part_06: Error response coverage (PMAT-803)
//! - part_07: Realize handlers coverage (Phase 37 - Scenario Blitz)
//! - part_08: OpenAI handlers coverage
//! - part_09: OpenAI handlers extended coverage
//! - part_10: Realize handlers extended coverage (ModelLineage, ReloadResponse, etc.)
//! - part_11: GPU handlers coverage (GpuBatchRequest, GpuBatchResponse, BatchConfig, etc.)
//! - part_12: OpenAI/Realize handlers - Request/Response type serialization
//! - part_13: OpenAI/Realize handlers - HTTP endpoint error paths and streaming
//! - part_14: Additional coverage tests
//! - part_15: T-COV-95 Directive 2: In-Process API Falsification (GPU/CUDA/quantized paths)
//! - part_16: T-COV-95 Popper Phase 2: Combinatorial API Sweep (stream/temp/max_tokens/invalid)

mod tests_01;
mod tests_02;
mod imp_134c;
mod chat_delta;
mod openai_models;
mod tests_06;
mod tests_07;
mod tests_08;
mod tests_09;
mod tests_10;
mod tests_11;
mod completion_request;
mod serve_context_d5;
mod completions_invalid;
mod chat_completion;
mod tests_15;
mod tests_16;
mod gpu_warmup;
mod serde; // T-COV-95 Coverage Bridge B2+B3 (GPU handlers, Realize/OpenAI handlers, AppState)
mod tests_19; // T-COV-95 Deep Coverage Bridge (BatchConfig, ContinuousBatchResponse, streaming types, endpoints)
mod context_window_serde; // T-COV-95 Deep Coverage Bridge (ContextWindow, format_chat, clean_chat, HTTP handlers, serde)
mod build_trace; // T-COV-95 Extended Coverage (build_trace_data, streaming types, request/response serde)
mod predict_request; // T-COV-95 APR handlers coverage (predict, explain, audit, serde, error paths)
mod tests_23; // T-COV-95 gpu_handlers + realize_handlers coverage (BatchConfig, ContextWindow, format_chat)
mod tests_24; // T-COV-95 Protocol Falsification: Potemkin Village GPU Mocks
mod tests_25; // T-COV-95 Chaotic Citizens: GPU Batch Resilience Falsification
mod tests_26; // T-COV-95 Interleaved Chaos: GPU Batch Processor Saturation
mod tests_27; // T-COV-95 Generative Falsification: Proptest API Request Assault
mod tests_28; // Coverage: realize_handlers pure functions, ContextWindow, clean_chat, build_trace_data, serde
mod chat_template_contract; // PMAT-187: chat-template-v1.yaml contract enforcement (FALSIFY-CT-002)
mod embeddings_pmat803; // PMAT-803: model-backed embeddings (semantic-similarity falsifier, dim==hidden_size)
mod sse_stream_whitespace; // Dogfood 0.63.0: SSE deltas must reassemble with whitespace intact
mod sse_stream_stop_markers_4340; // #4340: <|im_end|> must never reach a live SSE delta
mod native_im_end_4344; // #4344: /generate, /batch/generate, /stream/generate, /realize/* cut spelled-out <|im_end|>
mod serve_dead_routes_3991; // aprender#3991: every generation route GET / lists must generate; text is the completion
mod native_routes_2376; // aprender#2376: native routes on a quantized server, KV-cache budget, sampling fields
mod router_flags; // --no-cors / --no-metrics must change HTTP behaviour, not just the banner
mod ollama_compat_http; // Dogfood 0.63.0 (#2396/#2402): /api/tags|show|version routed, stream:true is NDJSON, /realize/* stops fabricating
mod embed_and_envelope_2376; // aprender#2376(1 seventh route, 7, 8) + #2396(2): embeddings on a quantized server, one error envelope, / and /ready
mod explain_2375; // aprender#2375(2): /v1/explain must not fabricate SHAP values and a 0.95 prediction
mod openai_compat_2375; // Dogfood 0.63.0 (#2375): /v1/completions streams, finish_reason is measured, `n` is honoured or refused, /v1/predict stops lying
mod panic_containment_2506; // SURF-7/R14: a handler panic must be a JSON 500, not a dropped connection
mod route_surface_2376; // aprender#2376(7,8): advertised surface == mounted surface; every error body is a JSON envelope
mod stream_and_metrics_2375; // aprender#2375(1 regression, 4, 7) + temperature:0 — streaming chat through the real router, /v1/metrics measures
mod completions_stop_2465; // aprender#2465(2): /v1/completions must END at a stop sequence
mod batch_completions_tokenizer_2465; // aprender#2465(3): /v1/batch/completions tokenized from UTF-8 byte values, not tokens
mod chat_stream_route_2375; // aprender#2375(4): POST /v1/chat/completions/stream is mounted — it must serve, and answer 503 (not 404) with no model
mod apr_model_routes_2609; // aprender#2609: routed endpoints on an AprTransformer server; one condition, one status
mod effective_config_route_pp2; // PP-LLAMA-001 §12 row 6 / PP-2 / PP-13 / PP-14 / PP-24 / PP-30: GET /v1/effective-config reports residency, not cfg!
mod stream_mode_pp27; // PP-LLAMA-001 PP-27 / §3: an SSE stream declares live vs replayed, and the terminal chunk carries usage + measured timings
mod ttft_phases_4954; // aprender#4954: TTFT split by phase (load, prefill, first token, decode); a planted delay moves only its own field
#[cfg(feature = "gpu")] // create_test_quantized_model is gpu-gated
mod usage_finish_3718; // aprender#3718: a context-clamped cut is "length", an unfittable prompt is 400
#[cfg(feature = "gpu")] // create_test_quantized_model is gpu-gated
mod completions_eog_stop_4339; // aprender#4339: raw /v1/completions stops on EOS and every EOG marker
#[cfg(feature = "gpu")]
mod completions_eog_stop_4345; // aprender#4345: the wgpu GpuModel /v1/completions path stops on EOS + EOG too
mod stream_tool_calls_4918; // aprender#4918: streamed tool calls arrive as delta.tool_calls, finish tool_calls (T1-T12)
#[cfg(feature = "gpu")] // create_test_quantized_model is gpu-gated
mod logprobs_4971; // aprender#4971: chat logprobs/top_logprobs honoured on the quantized CPU path, refused 4xx/501 elsewhere (ASOC-INV-021)
#[cfg(feature = "cuda")]
mod logprobs_cuda_4971; // aprender#4971: chat logprobs on the dense CUDA backend, direct, through the batch scheduler and on the iteration scheduler (needs a device + tinyllama; SKIP = not_measured)
mod embed_kind_eg3_4902; // APR-EMBED-001 EG-3 (#4902): embedding routes serve the CLI vector, generative routes name the kind, media refused (I-7)
mod apr_predict_5698; // #5698: apr_predict_handler branches, called directly
pub(crate) mod anthropic_messages_7484; // #7484 G-01: POST /v1/messages route tests
mod completions_prompt_logprobs; // #8542 Item 7: /v1/completions echo + prompt logprobs + max_tokens=0
mod openai_responses_keyset_7484; // #7484 G-02: /v1/responses body key set against a vendored fixture
mod model_name_7484; // #7484 G-03: served model name is store name; unknown model returns 404
mod top_p_router_8808; // aprender#8808: top_p 400s on every generate route, through the router
mod top_p_router_8824; // aprender#8824: top_p 400s on the chat, completions and Ollama routes
