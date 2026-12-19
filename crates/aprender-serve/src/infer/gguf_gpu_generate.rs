
/// FALSIFY-CPU-GPU-003 jidoka tag emitted on stderr when a GPU init/parity
/// rejection forces a fallback. Locked in by `tests::cuda_fallback_log_prefix_is_contract_tagged`
/// to prevent regression to the verbose-only behaviour that v6 fixed.
///
/// See `contracts/apr-cpu-vs-gpu-output-parity-v1.yaml` and
/// `evidence/ship-007-layer-0-oracle-bisection-2026-05-03/findings-v6-parity-gate-fires-but-fallback-is-silent.md`.
///
/// The tag is deliberately prose: it is read by users, not by ticket triage.
/// Until #2405 it read `[apr-cpu-vs-gpu-output-parity-v1] CUDA path rejected`,
/// which told the user a contract filename and nothing they could act on.
pub(crate) const CUDA_FALLBACK_LOG_PREFIX: &str = "warning: GPU (CUDA) path rejected";

/// FALSIFY-CPU-GPU-005 jidoka tag emitted on stderr when wgpu init/forward
/// rejection forces a fallback. Locked in by
/// `tests::wgpu_fallback_log_prefix_is_contract_tagged` to prevent the same
/// silent-fallback regression class that #1428 closed for CUDA — the v1.2.0
/// contract predicts this tag at `gguf_gpu_generate.rs:317`-style rejection
/// points so users always see which backend was rejected without --verbose.
///
/// See `contracts/apr-cpu-vs-gpu-output-parity-v1.yaml` § FALSIFY-CPU-GPU-005.
///
/// Prose, not a contract filename — see [`CUDA_FALLBACK_LOG_PREFIX`] and #2405.
pub(crate) const WGPU_FALLBACK_LOG_PREFIX: &str = "warning: GPU (wgpu) path rejected";

/// f64-accumulated cosine similarity for FALSIFY-CPU-GPU-005 part b.
///
/// Numerically-stable companion to `cuda::mod_parity_gate::cosine_similarity` (which
/// lives behind `cfg(feature = "cuda")`). Lifted to this module so the future wgpu
/// cosine gate (predicted by contract `apr-cpu-vs-gpu-output-parity-v1` v1.2.0
/// FALSIFY-CPU-GPU-005 part b) can compare a wgpu single-step decode against a
/// CPU reference forward at init without taking a `--features cuda` build dependency.
///
/// Returns 0.0 when either input is zero-norm or the inputs differ in length —
/// this is the conservative "fail-closed" default that triggers fallback to CPU.
///
/// See `contracts/apr-cpu-vs-gpu-output-parity-v1.yaml` § FALSIFY-CPU-GPU-005
/// implementation_evidence line 201 for the gate algorithm.
pub(crate) fn cpu_vs_gpu_cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot: f64 = 0.0;
    let mut norm_a: f64 = 0.0;
    let mut norm_b: f64 = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let x = f64::from(*x);
        let y = f64::from(*y);
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Printed when a sampled request skips a greedy-only wgpu decoder (#3760).
pub const WGPU_SAMPLING_NOTICE: &str = "[wgpu: the wgpu decoder is greedy-only; \
     sampling (--temperature > 0 with --top-k != 1) runs on the CPU (#3760)]";

/// Whether the greedy-only wgpu decoders may serve this request (#3760): a greedy one
/// yes; a sampled one no, with the notice printed, so the CPU loop that draws runs it.
#[cfg(feature = "gpu")]
fn wgpu_can_serve(temperature: f32, top_k: usize) -> bool {
    if crate::sampling::is_greedy(temperature, top_k) {
        return true;
    }
    eprintln!("{WGPU_SAMPLING_NOTICE}");
    false
}

/// #3757: may the GH-559 wgpu fallback be ATTEMPTED for this request?
///
/// Pure so the rule has a case table instead of living inline in two `if`s that
/// drifted. `FALSIFY-BACKEND-CUDA-HONESTY-001` covers `--backend cuda` on a
/// non-cuda build and asserts the run never prints `Backend: wgpu`; nothing
/// covered the BARE `apr run model.gguf`, which is the invocation that shipped
/// broken.
///
/// `accel_forced` is the decisive term and it is the same signal
/// `reconcile_accelerator` already consumes — the user explicitly asked for an
/// accelerator (`--gpu`, or `--backend cuda|wgpu|gpu`). Without it in this
/// predicate, `realizar`'s `default = [… "gpu"]` (which every
/// `cargo install aprender` gets, because apr-cli depends on realizar without
/// `default-features = false`) made the default path dequantize the model to
/// F32, fail wgpu's own cpu-parity gate, and fall back to CPU anyway.
#[cfg(feature = "gpu")]
#[must_use]
pub(crate) fn wgpu_fallback_allowed(
    no_gpu: bool,
    accel_forced: bool,
    has_legacy_quant: bool,
) -> bool {
    !no_gpu && accel_forced && !has_legacy_quant
}

/// GH-559: Try wgpu (Vulkan) generation as fallback when CUDA JIT fails.
/// Uses trueno's WgslForwardPass with dequantized F32 weights.
///
/// #3827: this said "Proven: cosine=0.999863 on Blackwell sm_121" and that is
/// WITHDRAWN, because #3757 measured the same path failing its own cpu-parity
/// gate on four GPUs including Blackwell — the architecture the claim named:
///
///   intel (Vulkan, no working driver)  0.955376
///   gx10  (GB10 — this IS Blackwell)   0.955046
///   mini  (Apple M4, Metal)            0.955169
///   RTX 4090 (sm_89)                   0.955376
///
/// The same value to four significant figures on four different GPUs and
/// drivers, so this is the wgpu path's own numerics rather than any one
/// driver — which also rules out "the proof holds and gx10 is special".
///
/// A proof comment that contradicts a measurement on the architecture it names
/// is worse than no comment, because it stops the next reader looking. Whether
/// 0.999863 was a different model, a different build, or a since-regressed
/// path is NOT known; #3827 owns deciding that, and whether wgpu is repaired or
/// removed. Until then the honest statement is the one above.
///
/// #3757 made this path opt-in (`accel_forced`), so a user no longer pays for
/// it unasked — that bounds the cost, it does not make the path correct.
/// The wgpu greedy loop over a KV-cached forward (#4264).
///
/// `forward(token, position)` runs one token through every layer at `position`,
/// writing that position's K/V, and returns its final hidden state; `pick` maps a
/// hidden state to the next token. Every prompt token before the last is
/// prefilled at its own position first. Before #4264 only the LAST prompt token
/// was fed, so decode attended over an empty cache and ignored the prompt.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn wgpu_greedy_decode<E>(
    prompt: &[u32],
    max_tokens: usize,
    stop_tokens: &[u32],
    mut forward: impl FnMut(u32, usize) -> std::result::Result<Vec<f32>, E>,
    mut pick: impl FnMut(&[f32]) -> u32,
) -> std::result::Result<Vec<u32>, E> {
    let mut output_tokens = prompt.to_vec();
    let Some((_, head)) = prompt.split_last().filter(|_| max_tokens > 0) else {
        return Ok(output_tokens);
    };
    for (position, &token) in head.iter().enumerate() {
        forward(token, position)?;
    }
    for _ in 0..max_tokens {
        let position = output_tokens.len() - 1;
        let hidden = forward(output_tokens[position], position)?;
        let next = pick(&hidden);
        output_tokens.push(next);
        if crate::sampling::is_stop(next, stop_tokens) {
            break;
        }
    }
    Ok(output_tokens)
}

/// The text of a [`wgpu_greedy_decode`] reply, and why it ended (#4984).
///
/// The loop keeps the stop token as its last token. It ends the reply and is
/// not part of it, so it is not decoded. An APR tokenizer holds only the base
/// vocabulary, so it rendered `<|im_end|>` as `[151645]`, which
/// `clean_model_output` cannot strip: "30.[151645]".
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn wgpu_reply(
    generated: &[u32],
    stop_tokens: &[u32],
    max_tokens: usize,
    decode: impl FnOnce(&[u32]) -> String,
) -> (String, run_report::FinishReason) {
    let text_tokens = match generated.split_last() {
        Some((&last, head)) if crate::sampling::is_stop(last, stop_tokens) => head,
        _ => generated,
    };
    let why = run_report::FinishReason::from_decode(generated, stop_tokens, max_tokens);
    (decode(text_tokens), why)
}

/// The CPU tail both wgpu paths share: the output RMSNorm with the model's gamma,
/// then the LM head. Split out of `try_wgpu_generate` and `try_apr_wgpu_inference`
/// (#3568 PR 3, the pre-commit complexity cap); the arithmetic is theirs, unchanged.
#[cfg(feature = "gpu")]
struct WgpuLmHead<'a> {
    output_norm: &'a [f32],
    lm_head: &'a [f32],
    hidden_dim: usize,
    vocab_size: usize,
    eps: f32,
}

#[cfg(feature = "gpu")]
impl<'a> WgpuLmHead<'a> {
    fn new(model: &'a crate::gguf::OwnedQuantizedModel, lm_head: &'a [f32]) -> Self {
        let config = model.config();
        Self {
            output_norm: model.output_norm_weight(),
            lm_head,
            hidden_dim: config.hidden_dim,
            vocab_size: config.vocab_size,
            eps: config.eps,
        }
    }

    fn normed(&self, hidden: &[f32]) -> Vec<f32> {
        let sq_sum: f32 = hidden.iter().map(|x| x * x).sum();
        let rms = (sq_sum / hidden.len() as f32 + self.eps).sqrt();
        hidden
            .iter()
            .zip(self.output_norm.iter())
            .map(|(x, g)| (x / rms) * g)
            .collect()
    }

    fn logit(&self, normed: &[f32], i: usize) -> f32 {
        let row = &self.lm_head[i * self.hidden_dim..(i + 1) * self.hidden_dim];
        row.iter().zip(normed.iter()).map(|(w, x)| w * x).sum()
    }

    /// Every vocab logit: what the parity probe compares with the CPU's.
    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let normed = self.normed(hidden);
        (0..self.vocab_size).map(|i| self.logit(&normed, i)).collect()
    }

    /// Greedy: the FIRST maximum wins.
    fn argmax(&self, hidden: &[f32]) -> u32 {
        let normed = self.normed(hidden);
        first_argmax((0..self.vocab_size).map(|i| self.logit(&normed, i)))
    }
}

/// The index of the FIRST maximum; a NaN never wins, and no values give 0.
#[cfg(feature = "gpu")]
fn first_argmax(values: impl Iterator<Item = f32>) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, v) in values.enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i as u32;
        }
    }
    best_idx
}

/// An empty (K, V) pair per layer, each with room for `max_seq` positions.
#[cfg(feature = "gpu")]
fn wgpu_kv_caches(
    model: &crate::gguf::OwnedQuantizedModel,
    max_seq: usize,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let config = model.config();
    let kv_dim = config.num_kv_heads * (config.hidden_dim / config.num_heads);
    (0..config.num_layers)
        .map(|_| (Vec::with_capacity(max_seq * kv_dim), Vec::with_capacity(max_seq * kv_dim)))
        .collect()
}

/// One token through every wgpu layer at `position`, from its embedding; the
/// final hidden state, or the layer that failed and why.
#[cfg(feature = "gpu")]
fn wgpu_forward_token(
    model: &crate::gguf::OwnedQuantizedModel,
    fwd: &trueno::backends::gpu::WgslForwardPass,
    kv_caches: &mut [(Vec<f32>, Vec<f32>)],
    token_id: u32,
    position: usize,
) -> std::result::Result<Vec<f32>, (usize, String)> {
    let mut hidden = model.embed(&[token_id]);
    for (layer_idx, (kv_k, kv_v)) in kv_caches.iter_mut().enumerate() {
        let prefix = format!("layer.{layer_idx}");
        fwd.forward_layer(&mut hidden, &prefix, position, kv_k, kv_v)
            .map_err(|e| (layer_idx, e))?;
    }
    Ok(hidden)
}

/// A wgpu forward pass sized from the model, its RMSNorm on the model's eps (#4056:
/// the WGSL RMSNorm hardcoded 1e-6).
#[cfg(feature = "gpu")]
fn wgpu_forward_pass(
    model: &crate::gguf::OwnedQuantizedModel,
    gpu: trueno::backends::gpu::GpuDevice,
) -> trueno::backends::gpu::WgslForwardPass {
    let config = model.config();
    let mut fwd = trueno::backends::gpu::WgslForwardPass::new(
        gpu.device,
        gpu.queue,
        config.hidden_dim,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim(),
        config.intermediate_dim,
    );
    fwd.set_rms_norm_eps(config.eps);
    fwd.set_rope_theta(f64::from(config.rope_theta));
    fwd.set_rope_type(config.rope_type);
    fwd
}

/// The dequantized `lm_head` among the uploaded weights; empty when there is none.
#[cfg(feature = "gpu")]
fn wgpu_lm_head_weight(weights: &[(String, Vec<f32>, usize, usize)]) -> Vec<f32> {
    weights
        .iter()
        .find(|(n, _, _, _)| n == "lm_head")
        .map(|(_, d, _, _)| d.clone())
        .unwrap_or_default()
}

/// FALSIFY-CPU-GPU-006 (#1864): the multi-step CPU vs wgpu parity gate both wgpu
/// paths run before the first user-visible token (each call site says why).
///
/// One CPU cache and one wgpu cache serve every probe step, so both paths see the
/// same autoregressive state. Each step cosine-compares the full vocab-size logit
/// vectors, then advances BOTH paths by the CPU argmax: wgpu's logits never steer
/// its own cache, so a divergence at step k cannot hide by steering the probe away
/// from the tokens that show it. Steps: APR_WGPU_PARITY_STEPS in [1, 16], else 3.
/// `Err` carries the reason, after the WGPU_FALLBACK_LOG_PREFIX line on stderr.
/// MHW-WGPU-01: parity predicate (`cosine >= 0.999` AND exact top-1 match).
#[must_use]
pub(crate) fn wgpu_parity_passes(cos: f32, cpu_top1: u32, wgpu_top1: u32) -> bool {
    cos.is_finite() && cos >= 0.999 && cpu_top1 == wgpu_top1
}

/// Pure step verdict for [`wgpu_parity_probe`], returning `Err` on parity failure.
pub(crate) fn wgpu_check_step_parity(
    cos: f32,
    cpu_top1: u32,
    wgpu_top1: u32,
    step: usize,
    steps: usize,
) -> std::result::Result<(), String> {
    if wgpu_parity_passes(cos, cpu_top1, wgpu_top1) {
        Ok(())
    } else {
        Err(format!(
            "wgpu parity gate: cosine={cos:.6} < 0.999 or top1 mismatch ({wgpu_top1} vs {cpu_top1}) at step {}/{}",
            step + 1,
            steps
        ))
    }
}

/// Execute `steps` parity probe iterations, returning early on the first failing step.
pub(crate) fn wgpu_run_parity_loop<F>(
    steps: usize,
    mut step_fn: F,
) -> std::result::Result<(), String>
where
    F: FnMut(usize) -> std::result::Result<(f32, u32, u32), String>,
{
    for step in 0..steps {
        let (cos, cpu_top1, wgpu_top1) = step_fn(step)?;
        wgpu_check_step_parity(cos, cpu_top1, wgpu_top1, step, steps)?;
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn wgpu_parity_probe(
    model: &crate::gguf::OwnedQuantizedModel,
    fwd: &trueno::backends::gpu::WgslForwardPass,
    head: &WgpuLmHead<'_>,
    first_token: u32,
) -> std::result::Result<(), String> {
    const MULTI_STEP_PROBE_DEFAULT: usize = 3;
    let steps: usize = std::env::var("APR_WGPU_PARITY_STEPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| (1..=16).contains(&n))
        .unwrap_or(MULTI_STEP_PROBE_DEFAULT);

    let probe_max_seq = steps + 1;
    let mut cpu_cache =
        crate::gguf::OwnedQuantizedKVCache::from_config(model.config(), probe_max_seq);
    let mut probe_kv_caches = wgpu_kv_caches(model, probe_max_seq);
    let mut probe_token = first_token;
    wgpu_run_parity_loop(steps, |step| {
        let cpu_logits = model
            .forward_single_with_cache(probe_token, &mut cpu_cache, step)
            .map_err(|e| {
                eprintln!(
                    "{}, attempting fallback: CPU probe step {} forward failed: {}",
                    WGPU_FALLBACK_LOG_PREFIX, step, e
                );
                format!("wgpu parity gate: CPU probe step {step} failed: {e}")
            })?;
        let hidden = wgpu_forward_token(model, fwd, &mut probe_kv_caches, probe_token, step)
            .map_err(|(layer_idx, e)| {
                eprintln!(
                    "{}, attempting fallback: wgpu probe step {} layer {} failed: {}",
                    WGPU_FALLBACK_LOG_PREFIX, step, layer_idx, e
                );
                format!("wgpu parity gate: step {step} layer {layer_idx} failed: {e}")
            })?;
        let wgpu_logits = head.logits(&hidden);
        let cos = cpu_vs_gpu_cosine_similarity(&cpu_logits, &wgpu_logits);
        let cpu_top1 = first_argmax(cpu_logits.iter().copied());
        let wgpu_top1 = first_argmax(wgpu_logits.iter().copied());
        probe_token = cpu_top1;
        Ok((cos, cpu_top1, wgpu_top1))
    })
    .map_err(|msg| {
        eprintln!("{WGPU_FALLBACK_LOG_PREFIX}, attempting fallback: {msg}");
        msg
    })
}

#[cfg(feature = "gpu")]
fn try_wgpu_generate(
    model: &crate::gguf::OwnedQuantizedModel,
    input_tokens: &[u32],
    gen_config: &crate::gguf::QuantizedGenerateConfig,
    verbose: bool,
) -> Result<(Vec<u32>, bool)> {
    use crate::gpu::adapters::wgpu_adapter;

    if !trueno::backends::gpu::GpuDevice::is_available() {
        return Err(RealizarError::InferenceError("wgpu not available".into()));
    }

    let gpu = trueno::backends::gpu::GpuDevice::new()
        .map_err(|e| RealizarError::InferenceError(format!("wgpu init: {e}")))?;

    // FALSIFY-CPU-GPU-005: wgpu lifecycle visible without --verbose so users
    // see which backend actually serves their tokens after CUDA fallback.
    let _ = verbose;
    eprintln!("Backend: wgpu (Vulkan)");

    let mut fwd = wgpu_forward_pass(model, gpu);

    // C-WGPU-Q4K-001: Upload raw Q4K bytes for projection weights.
    // encode_matmul() auto-selects Q4K GEMV when M=1 and Q4K weights exist.
    let raw_q4k = wgpu_adapter::raw_q4k_weights(model);
    let q4k_names: std::collections::HashSet<String> =
        raw_q4k.iter().map(|(n, _, _, _)| n.clone()).collect();
    for (name, data, _rows, _cols) in &raw_q4k {
        fwd.upload_q4k_weight(name, data);
    }

    // Upload F32 weights for norms, biases, and non-Q4K tensors.
    //
    // #2378 finding 8: this used to call `dequant_model_weights(model)` and then
    // skip the UPLOAD for names already sent as raw Q4K. The skip was too late --
    // an F32 Vec had already been materialized for every one of those tensors and
    // was then dropped. On a Q4_K model that is the bulk of the weights.
    // `_except` skips the dequantization itself, so the allocation never happens.
    let weights = wgpu_adapter::dequant_model_weights_except(model, &q4k_names)?;
    for (name, data, _rows, _cols) in &weights {
        fwd.upload_weight(name, data);
    }

    // Output norm and LM head weights.
    let lm_head_f32 = wgpu_lm_head_weight(&weights);
    let head = WgpuLmHead::new(model, &lm_head_f32);

    // FALSIFY-CPU-GPU-006 (#1864): multi-step CPU vs wgpu parity gate.
    //
    // The pre-#1864 GGUF wgpu path had NO parity gate at all — it loaded
    // weights, ran the autoregressive loop, and returned. Qwen2.5-7B Q4K
    // shipped "ampiezza"-style gibberish straight to the user with exit 0.
    // The .apr wgpu path had a single-step gate (FALSIFY-CPU-GPU-005) but
    // that's also insufficient: 7B's wgpu KV cache drifts each step even
    // when step 0 cosine ≥ 0.99.
    //
    // This gate runs CPU vs wgpu in lockstep for N steps (default 3, override
    // via APR_WGPU_PARITY_STEPS in [1, 16]). Both paths advance through the
    // same deterministic token sequence (CPU argmax), and we cosine-compare
    // the full vocab-size logit vectors at every step. ANY cosine < 0.99
    // aborts with the WGPU_FALLBACK_LOG_PREFIX tag so the caller falls back
    // to CPU rather than ship silent drift.
    //
    // Cost: N forward passes at init (~0.5-2s on 7B Q4K) — paid once per
    // `apr run`, not per token. See contracts/apr-cpu-vs-gpu-output-parity-v1.yaml.
    wgpu_parity_probe(model, &fwd, &head, *input_tokens.first().unwrap_or(&0))
        .map_err(RealizarError::InferenceError)?;

    // Prefill, then autoregressive generation (#4264). Output norm + LM head
    // run on the CPU (small cost).
    let mut kv_caches = wgpu_kv_caches(model, gen_config.max_tokens + input_tokens.len() + 16);
    let output_tokens = wgpu_greedy_decode::<RealizarError>(
        input_tokens,
        gen_config.max_tokens,
        &gen_config.stop_tokens,
        |token_id, position| {
            wgpu_forward_token(model, &fwd, &mut kv_caches, token_id, position).map_err(
                |(layer_idx, e)| {
                    RealizarError::InferenceError(format!("wgpu layer {layer_idx}: {e}"))
                },
            )
        },
        |hidden| head.argmax(hidden),
    )?;

    Ok((output_tokens, true)) // true = used GPU (wgpu)
}

/// Try GGUF GPU generation. Takes model by value to avoid expensive clone (~1GB).
/// Returns `Ok(result)` on GPU success, `Err(model)` to return model for CPU fallback.
#[cfg(feature = "cuda")]
fn try_gguf_gpu_generate(
    model: crate::gguf::OwnedQuantizedModel,
    input_tokens: &[u32],
    gen_config: &crate::gguf::QuantizedGenerateConfig,
    verbose: bool,
) -> std::result::Result<Result<(Vec<u32>, bool)>, Box<crate::gguf::OwnedQuantizedModel>> {
    let mut cuda_model = cuda_dense_model(model, input_tokens, gen_config, verbose)?;

    // Reuse existing CUDA model — generate_gpu_resident() creates fresh KV cache
    // and resets GPU KV positions internally, so validation doesn't "consume" it.
    mark_generation_start(); // #3981: setup (upload + F2) ends here
    if gen_config.trace {
        // #4268: `--trace` keeps the instrumented loop; the engine has no brick profiler.
        let result = cuda_model
            .generate_gpu_resident(input_tokens, gen_config)
            .map(|tokens| (tokens, true))
            .map_err(|e| RealizarError::InferenceError(format!("GPU generation failed: {}", e)));
        return Ok(result);
    }
    // #4268: the one engine. A forward failure no longer ends the run: the
    // session says so on stderr, moves to the CPU and replays the turn there,
    // and `used_gpu` comes back false.
    let mut session = crate::gguf::dense_session::DenseSession::new(
        crate::gguf::dense_session::DenseForward::cuda(cuda_model),
    );
    Ok(crate::gguf::dense_session::dense_turn(
        &mut session,
        input_tokens,
        gen_config,
    ))
}

/// #4977: the one stderr line for a dense GGUF whose CUDA init failed, so a CPU run is
/// never mistaken for a GPU one. Pure so it is testable without a device.
fn cuda_init_fallback_msg(err: &dyn std::fmt::Display) -> String {
    format!("{CUDA_FALLBACK_LOG_PREFIX}, falling back to CPU: CUDA init failed: {err}")
}

/// The dense model on the device, validated (#3568 PR 3: the unconstrained and the
/// constrained run share it): uploaded with a KV that holds the whole turn, then the F2
/// first-token check. `Err(model)` hands the model back for the CPU: the device could not
/// take it, or F2 measured a mismatch.
#[cfg(feature = "cuda")]
fn cuda_dense_model(
    model: crate::gguf::OwnedQuantizedModel,
    input_tokens: &[u32],
    gen_config: &crate::gguf::QuantizedGenerateConfig,
    verbose: bool,
) -> std::result::Result<crate::gguf::OwnedQuantizedModelCuda, Box<crate::gguf::OwnedQuantizedModel>>
{
    use crate::gguf::OwnedQuantizedModelCuda;

    // #4268: the device KV holds the whole turn. It was a flat 2048, and the
    // engine refuses to run past it on the device, so a longer turn would
    // leave the GPU for the CPU instead of being served.
    let kv_len = device_kv_len(&model, input_tokens.len(), gen_config.max_tokens);
    let mut cuda_model = match OwnedQuantizedModelCuda::with_max_seq_len(model, 0, kv_len) {
        Ok(m) => m,
        Err(e) => {
            // #4977: printed in text mode too, not only under `--verbose`.
            eprintln!("{}", cuda_init_fallback_msg(&e));
            // Model is preserved inside CudaInitError for CPU fallback.
            // Boxed to keep the `Err` variant small (clippy::result_large_err).
            return Err(Box::new(e.into_model()));
        },
    };

    if verbose {
        eprintln!(
            "Backend: GPU ({}, {} MB VRAM)",
            cuda_model.device_name(),
            cuda_model.vram_mb()
        );
    }

    // #3973: three states, each handled here. Routing is unchanged: only a MISMATCH
    // leaves the GPU. A not-measured probe proceeds, and says it is unvalidated.
    match validate_gpu_first_token(&mut cuda_model, gen_config, input_tokens) {
        F2Outcome::Mismatch => {
            // Validation failed — extract model back for CPU fallback
            return Err(Box::new(cuda_model.into_model()));
        },
        F2Outcome::NotMeasured { reason } => {
            eprintln!("[GH-480] F2 validation NOT MEASURED — {reason}. GPU output is UNVALIDATED (#3973)");
        },
        F2Outcome::Validated { .. } => {},
    }
    Ok(cuda_model)
}

/// #4268: the device KV length for a turn: the prompt plus its budget, held to
/// the model's context, and never below the 2048 every CUDA build used before.
#[cfg(feature = "cuda")]
fn device_kv_len(
    model: &crate::gguf::OwnedQuantizedModel,
    prompt_len: usize,
    max_tokens: usize,
) -> usize {
    prompt_len
        .saturating_add(max_tokens)
        .min(model.config.context_length)
        .max(2048)
}

/// Run GGUF generation with GPU or CPU
#[allow(unused_variables)] // config used only in CUDA feature
fn run_gguf_generate(
    model: crate::gguf::OwnedQuantizedModel,
    input_tokens: &[u32],
    gen_config: &crate::gguf::QuantizedGenerateConfig,
    config: &InferenceConfig,
) -> Result<(Vec<u32>, bool, bool)> {
    // #3826: the third element is `gpu_attempted` — whether a GPU backend was
    // ENTERED, whatever the outcome. `used_gpu` alone collapses "never tried"
    // and "tried and refused" into one `false`, which is how
    // `apr run --format json` reported `"fell_back": false` on a run whose own
    // stderr said `attempting fallback`.
    // M32c.2.1: short-circuit MoE forward attempts BEFORE any GPU/CPU
    // dispatch. M32c.2 made `from_gguf` succeed for qwen3_moe by routing
    // to `from_gguf_for_moe` (which leaves dense FFN tensor refs as
    // zero-byte placeholders). Without this guard, the wgpu/CUDA forward
    // path tries to bind those zero-byte buffers and panics deep in
    // `wgpu_core::create_bind_group` with `Buffer with 'layer.0.up_proj'
    // label binding size is zero`. M32c.2.2 will replace this guard with
    // an actual MoE forward via `moe_forward_token`. See
    // contracts/qwen3-moe-forward-v1.yaml § FALSIFY-QW3-MOE-FORWARD-003.
    let canonical_arch =
        crate::tensor_names::normalize_architecture(&model.config.architecture);
    if canonical_arch == "qwen3_moe" {
        return Err(RealizarError::UnsupportedOperation {
            operation: "moe_forward_dispatch".to_string(),
            reason: format!(
                "Architecture '{}' (canonical 'qwen3_moe') uses Mixture-of-Experts FFN. \
                 Load step succeeded via QuantizedGGUFTransformer::from_gguf_for_moe (M32c.2) \
                 with all 4 contract-declared MoE tensors per layer present, but the \
                 forward dispatch is not yet wired to moe_forward_token in \
                 gpu/scheduler/moe_dispatch.rs. Tracked under contract qwen3-moe-forward-v1 \
                 (M32 staged plan: M32a/b/c.1/c.2 SHIPPED; M32c.2.1 forward-refusal \
                 IN PROGRESS; M32c.2.2 forward-wiring + M32d numerical parity PENDING). \
                 See contracts/qwen3-moe-forward-v1.yaml.",
                model.config.architecture
            ),
        });
    }

    let has_legacy_quant = model_has_legacy_quant(&model);

    // GPU path: pass model by value (zero-clone) — model is returned on failure for CPU fallback
    // #3826: an ATTEMPT is recorded before the outcome is known. Both arms below
    // are attempts: `Ok` produced the tokens, `Err` had its result refused and
    // handed the model back for the CPU to redo. Only the second is a fallback,
    // and it is the one that reported nothing.
    #[allow(unused_mut)]
    let mut gpu_attempted = false;
    #[cfg(feature = "cuda")]
    let model = if !config.no_gpu && !has_legacy_quant {
        gpu_attempted = true;
        match try_gguf_gpu_generate(model, input_tokens, gen_config, config.verbose) {
            Ok(result) => return result.map(|(t, u)| (t, u, true)),
            Err(returned_model) => *returned_model, // GPU failed, use returned model for CPU
        }
    } else {
        model
    };

    // GH-559: wgpu fallback — try Vulkan compute before CPU.
    // #3827: the "Proven: wgpu cosine=0.999863 on Blackwell sm_121" claim that
    // stood here is WITHDRAWN — #3757 measured 0.955046 on gx10, which IS
    // Blackwell. See try_wgpu_generate's doc comment for the four-host table.
    // #3760: the wgpu decode loop is greedy-only (an inline argmax over the LM head);
    // a sampled request runs on the CPU loop, which draws, and says so.
    //
    // #3757: attempted ONLY when the user explicitly asked for an accelerator.
    // `realizar`'s own `default = ["server", "cli", "gpu"]` reaches every
    // `cargo install aprender`, because apr-cli depends on it without
    // `default-features = false` — so this block is compiled into the nominally
    // CPU-only default binary and, gated on `!no_gpu` alone, ran on the BARE
    // `apr run model.gguf`. It dequantized the model to F32 (1726.8 MB on
    // qwen2.5-coder-1.5b), failed wgpu's own cpu-parity gate at cosine 0.9554,
    // and fell back — 7607 ms against `--no-gpu`'s 3035 ms for the same answer
    // from the same CPU backend. The same cosine to four figures on intel, gx10,
    // mini and an RTX 4090, so it is the wgpu path's numerics, not a driver.
    //
    // `--gpu` on such a build already REFUSES ("no GPU backend compiled in") and
    // `--backend wgpu` already refuses to report a fallback as success. The bare
    // default was the only path that paid for wgpu silently.
    #[allow(unused_mut)]
    let mut wgpu_refusal: Option<String> = None;
    #[cfg(feature = "gpu")]
    if wgpu_fallback_allowed(config.no_gpu, config.accel_forced, has_legacy_quant)
        && wgpu_can_serve(gen_config.temperature, gen_config.top_k)
    {
        gpu_attempted = true;
        match try_wgpu_generate(&model, input_tokens, gen_config, config.verbose) {
            Ok((t, u)) => return Ok((t, u, true)),
            Err(e) => {
                wgpu_refusal = Some(e.to_string());
                if config.verbose {
                    eprintln!("Backend: CPU (wgpu unavailable: {})", e);
                }
            }
        }
    }

    // #4969: a FORCED accelerator whose attempt was refused is refused for good (R-0b, #3002).
    // The CPU generation below would be thrown away by the caller, so fail before it runs.
    // #6588: the refusal and the CPU loop meet in `cpu_unless_forced_gpu_refused`, so a test can
    // hand it a counting closure and prove the CPU forward is never entered.
    let tokens = cpu_unless_forced_gpu_refused(
        config,
        gpu_attempted,
        wgpu_refusal.as_deref(),
        || {
            log_cpu_backend(config.verbose, has_legacy_quant);
            mark_generation_start(); // #3981
            if gen_config.trace {
                // #4268: `--trace` keeps the instrumented loop; the engine has no brick profiler.
                model.generate_with_cache(input_tokens, gen_config)
            } else {
                let mut session = crate::gguf::dense_session::DenseSession::new(
                    crate::gguf::dense_session::DenseForward::cpu(std::sync::Arc::new(model)),
                );
                crate::gguf::dense_session::dense_turn(&mut session, input_tokens, gen_config)
                    .map(|(tokens, _)| tokens)
            }
            .map_err(|e| RealizarError::InferenceError(format!("CPU generation failed: {}", e)))
        },
    )?;
    // #3826: the CPU answered. `gpu_attempted` distinguishes "CPU because
    // nothing else was tried" from "CPU because the accelerator's result was
    // refused" — the second is the fallback a consumer needs to see.
    Ok((tokens, false, gpu_attempted))
}

/// #6588: run `cpu_forward` unless a forced accelerator's attempt was refused (#4969), in which
/// case return [`forced_gpu_refusal`] WITHOUT calling it (AGB-INV-006: zero CPU forward calls).
pub(crate) fn cpu_unless_forced_gpu_refused<T>(
    config: &InferenceConfig,
    gpu_attempted: bool,
    wgpu_refusal: Option<&str>,
    cpu_forward: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if forced_gpu_refused_before_cpu(config.no_gpu, config.accel_forced, gpu_attempted) {
        return Err(forced_gpu_refusal(wgpu_refusal));
    }
    cpu_forward()
}

/// `RealizarError::UnsupportedOperation::operation` of a forced-accelerator refusal (#4969);
/// `apr run` maps it to `BackendUnavailable` (exit 14).
pub const FORCED_GPU_REFUSED_OP: &str = "forced_gpu_refused";

/// #4969: true when the CPU loop must NOT run — the user forced an accelerator (`--gpu`,
/// `--backend <gpu>`), a GPU backend was entered, and it did not produce the answer.
/// `--no-gpu` wins (CPU was asked for); an unforced run falls back as before.
#[must_use]
pub(crate) fn forced_gpu_refused_before_cpu(
    no_gpu: bool,
    accel_forced: bool,
    gpu_attempted: bool,
) -> bool {
    !no_gpu && accel_forced && gpu_attempted
}

/// The refusal for [`forced_gpu_refused_before_cpu`]. CUDA's own reason (device error, or the
/// F2 cosine and position) is the `warning: GPU (CUDA) path rejected` line printed just before.
pub(crate) fn forced_gpu_refusal(wgpu_reason: Option<&str>) -> RealizarError {
    let detail = wgpu_reason.map_or_else(String::new, |r| format!(" wgpu: {r}."));
    RealizarError::UnsupportedOperation {
        operation: FORCED_GPU_REFUSED_OP.to_string(),
        reason: format!(
            "gpu was forced, but its runtime attempt on this model was refused (reason: the \"path rejected\" / F2 line above).{detail} \
             No CPU generation was run. Re-run with --no-gpu to run on CPU deliberately (R-0b, #3002; #4969)."
        ),
    }
}

/// Run APR model inference (PAR-302, PMAT-APR-CUDA-001)
///
/// Uses AprV2ModelCuda for GPU acceleration when available, falls back to
/// AprTransformer (CPU with proper RoPE and SwiGLU) otherwise.
/// PMAT-237: APR inference now uses PreparedTokens (compile-time enforced chat template).
/// Previously bypassed PreparedTokens entirely via prepare_apr_input_tokens().
/// #4984: only the wgpu path reports why it stopped; CUDA and CPU report `None`.
fn run_apr_inference(
    config: &InferenceConfig,
    prepared: &PreparedTokens,
) -> Result<(InferenceResult, run_report::RunReport)> {
    if config.verbose {
        eprintln!("Loading APR model: {}", config.model_path.display());
    }

    let load_start = Instant::now();
    let input_tokens = prepared.tokens();
    let input_token_count = prepared.input_count();

    // Try GPU path first
    #[cfg(feature = "cuda")]
    if !config.no_gpu {
        if let Some(result) =
            try_apr_cuda_inference(config, input_tokens, input_token_count, load_start)
        {
            return result.map(|r| (r, run_report::RunReport::default()));
        }
    }

    // GH-559: wgpu fallback for APR models — try Vulkan before CPU.
    // #3757: explicit accelerator request only — see the GGUF path above.
    #[cfg(feature = "gpu")]
    if wgpu_fallback_allowed(config.no_gpu, config.accel_forced, false)
        && wgpu_can_serve(config.temperature, config.top_k)
    {
        match try_apr_wgpu_inference(config, input_tokens, input_token_count, load_start) {
            Some(Ok(reported)) => return Ok(reported),
            Some(Err(e)) => {
                if config.verbose {
                    eprintln!("Backend: CPU (wgpu failed: {})", e);
                }
            }
            None => {
                if config.verbose {
                    eprintln!("Backend: CPU (wgpu not available)");
                }
            }
        }
    }

    // CPU fallback: AprTransformer with RoPE and SwiGLU
    run_apr_cpu_inference(config, input_tokens, input_token_count, load_start)
        .map(|r| (r, run_report::RunReport::default()))
}

/// The APR wgpu path's generate config: stop tokens from the model config plus the
/// sibling tokenizer, and every sampling parameter (PMAT-823: it was hardcoded greedy).
#[cfg(feature = "gpu")]
fn apr_wgpu_generate_config(
    config: &InferenceConfig,
    model: &crate::gguf::OwnedQuantizedModel,
) -> crate::gguf::QuantizedGenerateConfig {
    let cfg = model.config();
    let mut stop_toks: Vec<u32> = cfg.eos_token_id.into_iter().collect();
    let extra = crate::infer::resolve_apr_stop_tokens(cfg.eos_token_id, &[], &config.model_path);
    for t in &extra {
        if !stop_toks.contains(t) {
            stop_toks.push(*t);
        }
    }
    let mut gen_config = crate::gguf::QuantizedGenerateConfig {
        max_tokens: config.max_tokens,
        stop_tokens: stop_toks,
        trace: config.trace,
        ..Default::default()
    };
    config.apply_sampling_to(&mut gen_config);
    gen_config
}

/// GH-559: Try wgpu (Vulkan) inference for APR models.
/// Returns None if wgpu not available, Some(Result) if attempted.
#[cfg(feature = "gpu")]
fn try_apr_wgpu_inference(
    config: &InferenceConfig,
    input_tokens: &[u32],
    input_token_count: usize,
    load_start: Instant,
) -> Option<Result<(InferenceResult, run_report::RunReport)>> {
    use crate::apr::MappedAprModel;
    use crate::gpu::adapters::wgpu_adapter;
    use trueno::backends::gpu::GpuDevice;

    if !GpuDevice::is_available() {
        return None;
    }

    let gpu = match GpuDevice::new() {
        Ok(g) => g,
        Err(e) => {
            // FALSIFY-CPU-GPU-005: wgpu init failure is a backend-fallback decision —
            // user must see why this backend was rejected without --verbose.
            // Emit BOTH the contract-tagged prefix (greppable, locked in by
            // `wgpu_fallback_log_prefix_is_contract_tagged` test) AND the
            // existing [GH-559] tag (preserved for runbook continuity).
            eprintln!("{}, attempting fallback: {}", WGPU_FALLBACK_LOG_PREFIX, e);
            eprintln!("[GH-559] wgpu init failed: {}", e);
            return None;
        }
    };

    // FALSIFY-CPU-GPU-005: wgpu lifecycle visible without --verbose. Symmetric to
    // FALSIFY-CPU-GPU-003's CUDA-fallback log so users always know which backend
    // actually serves their tokens.
    eprintln!("Backend: wgpu (Vulkan)");

    // Load model
    let mapped = MappedAprModel::from_path(&config.model_path).ok()?;
    let model = crate::gguf::OwnedQuantizedModel::from_apr(&mapped).ok()?;
    let gen_config = apr_wgpu_generate_config(config, &model);

    // Dequantize and upload weights
    let weights = match wgpu_adapter::dequant_model_weights(&model) {
        Ok(w) => w,
        Err(e) => return Some(Err(e)),
    };
    let mut fwd = wgpu_forward_pass(&model, gpu);
    for (name, data, _rows, _cols) in &weights {
        fwd.upload_weight(name, data);
    }
    // KV cache initialized by caller (no init_kv_cache needed — API change)

    let lm_head_f32 = wgpu_lm_head_weight(&weights);
    let head = WgpuLmHead::new(&model, &lm_head_f32);

    // FALSIFY-CPU-GPU-005 part b: wgpu cosine parity gate.
    //
    // Symmetric to FALSIFY-CPU-GPU-003's CUDA parity_gate (cuda::mod_parity_gate).
    // Runs CPU vs wgpu side-by-side for MULTI_STEP_PROBE tokens, advancing both
    // KV caches in lockstep. Cosine-compares logits at every step. If any step
    // fails the 0.99 threshold, emit `WGPU_FALLBACK_LOG_PREFIX` and return None
    // so we fall back to CPU rather than ship silent wgpu gibberish.
    //
    // **Why multi-step?** Single-step (the pre-#1864 design) caught divergence
    // on the first forward but missed autoregressive drift in the KV cache.
    // Qwen2.5-7B Q4K shipped "ampiezza"-style gibberish via wgpu in the v0.34.0
    // window because the first-token cosine was ≥ 0.99 but every subsequent
    // step diverged as the KV cache accumulated error. The multi-step gate
    // catches that without paying for a full max-tokens probe.
    //
    // **Cost.** Each extra step ~ 5-50ms on a 1.5B Q4K, ~30-200ms on 7B Q4K.
    // MULTI_STEP_PROBE=3 keeps init overhead under 1s for the common case;
    // tunable via APR_WGPU_PARITY_STEPS env var (1..16) for diagnostic runs.
    //
    // See contracts/apr-cpu-vs-gpu-output-parity-v1.yaml § FALSIFY-CPU-GPU-006
    // (multi_step_parity_gate) for the formal invariant.
    wgpu_parity_probe(&model, &fwd, &head, *input_tokens.first().unwrap_or(&0)).ok()?;

    let model_load_ms = load_start.elapsed().as_millis() as f64;

    // Autoregressive generation
    let mut kv_caches = wgpu_kv_caches(&model, gen_config.max_tokens + input_tokens.len() + 16);
    let infer_start = Instant::now();
    // Prefill, then autoregressive generation (#4264). Output norm (RMSNorm with
    // output_norm gamma), then the LM head argmax on CPU.
    let decoded = wgpu_greedy_decode::<RealizarError>(
        input_tokens,
        gen_config.max_tokens,
        &gen_config.stop_tokens,
        |token_id, position| {
            wgpu_forward_token(&model, &fwd, &mut kv_caches, token_id, position).map_err(
                |(layer_idx, e)| {
                    RealizarError::InferenceError(format!("wgpu layer {layer_idx}: {e}"))
                },
            )
        },
        |hidden| head.argmax(hidden),
    );
    let output_tokens = match decoded {
        Ok(t) => t,
        Err(e) => return Some(Err(e)),
    };

    let inference_ms = infer_start.elapsed().as_millis() as f64;
    let tokens_generated = output_tokens.len() - input_token_count;

    // Decode the reply: the stop token ends it and is not text (#4984).
    let (text, why) = wgpu_reply(
        &output_tokens[input_token_count..],
        &gen_config.stop_tokens,
        gen_config.max_tokens,
        |t| crate::infer::decode_apr_tokens(&config.model_path, t),
    );

    let result = InferenceResult {
        text,
        tokens: output_tokens,
        input_token_count,
        generated_token_count: tokens_generated,
        inference_ms,
        load_ms: model_load_ms,
        tok_per_sec: if inference_ms > 0.0 { tokens_generated as f64 / (inference_ms / 1000.0) } else { 0.0 },
        generation_ms: Some(inference_ms), // #3981: this path starts its clock AFTER setup, right before generation
        format: "APR".to_string(),
        used_gpu: true,
        gpu_attempted: true,
    };
    // `context_length` stays `None`: this path never reads the model's window.
    let report = run_report::RunReport { finish_reason: Some(why), context_length: None };
    Some(Ok((result, report)))
}

/// GH-318: Map APR architecture string to chat template hint using contract.
///
/// Uses `normalize_architecture()` from tensor-names-v1.yaml — no fallback.
/// Unknown architectures default to "llama" (safest default per contract).
fn apr_arch_to_template_hint(apr_arch: &str, _model_name: &str) -> &'static str {
    crate::tensor_names::normalize_architecture(apr_arch)
}

/// Metadata captured from the model config before it is moved into CUDA.
#[cfg(feature = "cuda")]
struct AprCudaModelInfo {
    arch: String,
    num_layers: usize,
    vocab_size: usize,
    hidden_dim: usize,
}

/// The notice a CUDA decline owes the user when the model's quantization has no verified
/// GPU kernel — `None` when every inspected projection is GPU-eligible (#3908).
///
/// A FUNCTION rather than an inline `eprintln!` so the verdict and its wording can be
/// asserted without capturing stderr or owning a GPU.
///
/// WHY THIS EXIT NEEDS AN UNCONDITIONAL NOTICE AND THE TWO ABOVE IT DO NOT. The standard
/// its sibling carries — "CUDA init failure MUST be visible without --verbose … user saw
/// downstream wgpu gibberish without ever knowing CUDA was rejected" — applies where the
/// condition is CUDA-SPECIFIC, because then the other backends proceed and may SUCCEED and
/// the rejection becomes unobservable. Verified rather than assumed:
/// `run_apr_cpu_inference` delegates to `run_apr_quantized_cpu_inference`, which loads
/// through the SAME `OwnedQuantizedModel`, and `try_apr_wgpu_inference` re-reads the same
/// `MappedAprModel`. So a `from_path` or `from_apr` failure fails EVERY backend and
/// surfaces loudly on its own; only the quant whitelist is a CUDA-only verdict that leaves
/// the run going.
///
/// Measured cost of its absence: a bf16 `.apr` declines here, execution continues, wgpu
/// fails with "Unsupported quantization type 30 for WGPU dequant", and two readers
/// concluded the defect was wgpu routing. CUDA had already declined, correctly, silently.
#[cfg(feature = "cuda")]
fn apr_cuda_decline_notice(model: &crate::gguf::OwnedQuantizedModel) -> Option<String> {
    let qtype = model.first_gpu_unsupported_quant()?;
    Some(format!(
        "{CUDA_FALLBACK_LOG_PREFIX}: no verified GPU kernel for quantization type {qtype} — \
         CUDA declined this model before wgpu or CPU was tried. Any backend error after this \
         line is downstream of THIS decision, not its cause. Convert with \
         `apr convert --quantize fp16` (type 1 is GPU-eligible), or run with --no-gpu (#3908)."
    ))
}

/// Load an APR model and initialize it on CUDA, returning None on any failure.
#[cfg(feature = "cuda")]
fn load_apr_cuda_model(
    model_path: &std::path::Path,
    verbose: bool,
) -> Option<(crate::gguf::OwnedQuantizedModelCuda, AprCudaModelInfo)> {
    use crate::apr::MappedAprModel;
    use crate::gguf::{OwnedQuantizedModel, OwnedQuantizedModelCuda};

    let mapped = MappedAprModel::from_path(model_path).map_err(|e| {
        if verbose { eprintln!("[APR-CUDA] MappedAprModel::from_path failed: {}", e); }
    }).ok()?;

    let model = OwnedQuantizedModel::from_apr(&mapped).map_err(|e| {
        if verbose { eprintln!("[APR-CUDA] OwnedQuantizedModel::from_apr failed: {}", e); }
    }).ok()?;

    if let Some(notice) = apr_cuda_decline_notice(&model) {
        eprintln!("{notice}");
        return None;
    }

    let info = AprCudaModelInfo {
        arch: model.config.architecture.clone(),
        num_layers: model.config.num_layers,
        vocab_size: model.config.vocab_size,
        hidden_dim: model.config.hidden_dim,
    };

    // FALSIFY-CPU-GPU-003: CUDA init failure (e.g. parity_gate cosine < 0.99 on
    // a broken GPU build, or ILLEGAL_ADDRESS during the gate's GPU forward) MUST
    // be visible without --verbose. Silent fallback was the SHIP-007 jidoka gap:
    // user saw downstream wgpu gibberish without ever knowing CUDA was rejected.
    let cuda_model = OwnedQuantizedModelCuda::with_max_seq_len(model, 0, 2048).map_err(|e| {
        eprintln!("{}, attempting fallback: {}", CUDA_FALLBACK_LOG_PREFIX, e);
    }).ok()?;

    Some((cuda_model, info))
}

#[cfg(feature = "cuda")]
fn log_apr_cuda_info(
    info: &AprCudaModelInfo,
    cuda_model: &crate::gguf::OwnedQuantizedModelCuda,
    load_ms: f64,
) {
    eprintln!(
        "Architecture: {} ({} layers, vocab_size={})",
        info.arch, info.num_layers, info.vocab_size
    );
    // #4006: the loaded weights' qtypes, not a backend name in the quant field.
    let m = cuda_model.model();
    eprintln!(
        "Config: hidden_size={}, quant={}, backend=CUDA+KVCache, threads=1 (GPU)",
        info.hidden_dim,
        body_quant_label(&model_body_qtypes(m), m.lm_head_weight.qtype)
    );
    eprintln!("Model loaded in {:.1}ms", load_ms);
    eprintln!(
        "Backend: GPU ({}, {} MB VRAM)",
        cuda_model.device_name(),
        cuda_model.vram_mb()
    );
}

/// Try APR CUDA inference, returning None to fall through to CPU.
///
/// Converts APR Q4K model to `OwnedQuantizedModel` and uses the proven GGUF CUDA
/// pipeline (same path as `try_gguf_gpu_generate`). The previous wgpu path used
/// `AprF32ToGpuAdapter` which only reads F32 fields — empty for Q4K models → garbage.
#[cfg(feature = "cuda")]
fn try_apr_cuda_inference(
    config: &InferenceConfig,
    input_tokens: &[u32],
    input_token_count: usize,
    load_start: Instant,
) -> Option<Result<InferenceResult>> {
    use crate::gguf::QuantizedGenerateConfig;

    let (mut cuda_model, info) = load_apr_cuda_model(&config.model_path, config.verbose)?;

    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    if config.verbose {
        log_apr_cuda_info(&info, &cuda_model, load_ms);
    }
    eprintln!("[GH-480-TRACE] try_apr_cuda_inference: model loaded OK, about to resolve stop tokens");

    // GH-373: EOS from model config + caller stop tokens + sibling tokenizer
    let stop_tokens = resolve_apr_stop_tokens(
        cuda_model.model().config.eos_token_id,
        &config.stop_tokens,
        &config.model_path,
    );
    let mut gen_config = QuantizedGenerateConfig {
        max_tokens: config.max_tokens,
        stop_tokens,
        trace: config.trace,
        ..Default::default()
    };
    // PMAT-823: APR CUDA path — forward all sampling params (was hardcoded
    // greedy). The F2 validation probe below clones this then overrides
    // temperature/top_k/max_tokens for a greedy argmax probe, so the probe is
    // unaffected.
    config.apply_sampling_to(&mut gen_config);

    eprintln!("[GH-480] F2 validation starting...");
    // #3973: "PASSED" is printed ONLY for a comparison that ran and agreed, and it
    // now carries the measured cosine. It used to print for every non-failure,
    // including the two branches that compared nothing.
    let f2 = validate_gpu_first_token(&mut cuda_model, &gen_config, input_tokens);
    eprintln!("{}", f2_status_line(&f2));
    if f2 == F2Outcome::Mismatch {
        return None;
    }

    let infer_start = Instant::now();

    let tokens = match cuda_model.generate_gpu_resident(input_tokens, &gen_config) {
        Ok(t) => t,
        Err(e) => {
            let msg = e.to_string();
            eprintln!("[GH-480] generate_gpu_resident FAILED: {msg}");
            // GH-278: Fall back to CPU for unsupported architectures (GPT-2 has no SwiGLU/RMSNorm)
            if msg.contains("not supported") || msg.contains("architecture") {
                if config.verbose {
                    eprintln!("[APR-CUDA] GPU-resident not supported, falling back to CPU: {msg}");
                }
                return None;
            }
            return Some(Err(RealizarError::InferenceError(format!(
                "GPU generation failed: {}",
                e
            ))));
        },
    };

    let inference_ms = infer_start.elapsed().as_secs_f64() * 1000.0;
    let generated_tokens = &tokens[input_token_count..];
    let text = decode_apr_tokens(&config.model_path, generated_tokens);
    let generated_token_count = generated_tokens.len();

    Some(Ok(InferenceResult {
        text,
        tokens,
        input_token_count,
        generated_token_count,
        inference_ms,
        tok_per_sec: tok_per_sec(generated_token_count, inference_ms),
        generation_ms: Some(inference_ms), // #3981: this path starts its clock AFTER setup, right before generation
        load_ms,
        format: "APR".to_string(),
        used_gpu: true,
        gpu_attempted: true,
    }))
}

/// Run APR inference on CPU.
///
/// GH-479: Delegates unconditionally to `run_apr_quantized_cpu_inference`,
/// which uses `OwnedQuantizedModel` with per-tensor scratch dequant (GH-478).
/// The previous F32 `AprTransformer` path required eager dequant of the entire
/// model (peak memory ≈ file_size × 8) and has been removed.
fn run_apr_cpu_inference(
    config: &InferenceConfig,
    input_tokens: &[u32],
    input_token_count: usize,
    load_start: Instant,
) -> Result<InferenceResult> {
    run_apr_quantized_cpu_inference(config, input_tokens, input_token_count, load_start)
}

/// GH-278: CPU inference for APR models using OwnedQuantizedModel
///
/// Used for architectures not supported by AprTransformer (GPT-2, etc.).
/// AprTransformer only supports LLaMA-style (RoPE + SwiGLU).
fn run_apr_quantized_cpu_inference(
    config: &InferenceConfig,
    input_tokens: &[u32],
    input_token_count: usize,
    load_start: Instant,
) -> Result<InferenceResult> {
    use crate::apr::MappedAprModel;
    use crate::gguf::{OwnedQuantizedModel, QuantizedGenerateConfig};

    let mapped = MappedAprModel::from_path(&config.model_path)?;
    let model = OwnedQuantizedModel::from_apr(&mapped)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    if config.verbose {
        eprintln!(
            "Architecture: {} ({} layers, vocab_size={})",
            model.config.architecture, model.config.num_layers, model.config.vocab_size
        );
        eprintln!(
            "Config: hidden_size={}, quant={} (OwnedQuantizedModel CPU), threads={}",
            model.config.hidden_dim,
            // #4006: a BF16 .apr printed Q4_K here; name what loaded.
            body_quant_label(&model_body_qtypes(&model), model.lm_head_weight.qtype),
            rayon::current_num_threads()
        );
        eprintln!("Model loaded in {:.1}ms", load_ms);
        eprintln!("Backend: CPU (OwnedQuantizedModel fallback for non-LLaMA arch)");
    }

    // GH-373: Resolve stop tokens for quantized path
    let stop_tokens = resolve_apr_stop_tokens(
        model.config.eos_token_id,
        &config.stop_tokens,
        &config.model_path,
    );

    let mut gen_config = QuantizedGenerateConfig {
        max_tokens: config.max_tokens,
        stop_tokens,
        trace: config.trace,
        ..Default::default()
    };
    // PMAT-823: APR quantized CPU path — forward all sampling params (was only
    // temperature+top_k; top_p/seed/repeat_penalty/repeat_last_n were dropped).
    config.apply_sampling_to(&mut gen_config);

    let infer_start = Instant::now();
    let tokens = model.generate_with_cache(input_tokens, &gen_config)?;
    let inference_ms = infer_start.elapsed().as_secs_f64() * 1000.0;
    let generated_tokens = &tokens[input_token_count..];
    let text = decode_apr_tokens(&config.model_path, generated_tokens);
    let generated_token_count = generated_tokens.len();

    Ok(InferenceResult {
        text,
        tokens,
        input_token_count,
        generated_token_count,
        inference_ms,
        tok_per_sec: tok_per_sec(generated_token_count, inference_ms),
        generation_ms: Some(inference_ms), // #3981: this path starts its clock AFTER setup, right before generation
        load_ms,
        format: "APR".to_string(),
        used_gpu: false,
        gpu_attempted: false,
    })
}

/// GH-373: Resolve stop tokens from model config, caller, and sibling tokenizer.
///
/// Merges EOS tokens from three sources:
/// 1. Model config (`eos_token_id` from APR/GGUF metadata)
/// 2. Caller-provided stop tokens (`InferenceConfig.stop_tokens`)
/// 3. Sibling tokenizer (ChatML markers like `<|im_end|>`, `<|endoftext|>`)
fn resolve_apr_stop_tokens(
    model_eos: Option<u32>,
    caller_stop_tokens: &[u32],
    model_path: &std::path::Path,
) -> Vec<u32> {
    let mut tokens: Vec<u32> = model_eos.into_iter().collect();

    // Caller-provided stop tokens
    for &t in caller_stop_tokens {
        if !tokens.contains(&t) {
            tokens.push(t);
        }
    }

    // Sibling tokenizer fallback (GH-373)
    if tokens.is_empty() {
        tokens = resolve_stop_tokens_from_tokenizer(model_path);
    }

    tokens
}

/// Load stop tokens from sibling tokenizer.json (GH-373 helper)
fn resolve_stop_tokens_from_tokenizer(model_path: &std::path::Path) -> Vec<u32> {
    let tokenizer = match crate::apr::AprV2Model::load_tokenizer(model_path) {
        Some(t) => t,
        None => return Vec::new(),
    };

    let mut tokens: Vec<u32> = tokenizer.eos_id.into_iter().collect();

    // ChatML stop tokens for instruct models
    for marker in &["<|im_end|>", "<|endoftext|>"] {
        let id = tokenizer
            .special_tokens
            .get(*marker)
            .or_else(|| tokenizer.token_to_id.get(*marker));
        if let Some(&id) = id {
            if !tokens.contains(&id) {
                tokens.push(id);
            }
        }
    }

    tokens
}

/// Decode APR output tokens using available tokenizer (GH-156)
fn decode_apr_tokens(model_path: &std::path::Path, tokens: &[u32]) -> String {
    use crate::apr::AprV2Model;

    let text = if let Some(tokenizer) = AprV2Model::load_tokenizer(model_path) {
        tokenizer.decode(tokens)
    } else if let Some(tokenizer) = find_fallback_tokenizer(model_path) {
        tokenizer.decode(tokens)
    } else {
        format!("[{} tokens generated, tokenizer not found]", tokens.len())
    };
    clean_model_output(&text)
}

/// Compute tokens per second from count and elapsed milliseconds
fn tok_per_sec(count: usize, ms: f64) -> f64 {
    if ms > 0.0 {
        count as f64 / (ms / 1000.0)
    } else {
        0.0
    }
}

/// Run SafeTensors model inference (PAR-301, PMAT-129)
///
/// PMAT-236: Accepts `PreparedTokens` (compile-time enforced chat template).
/// Previously, this function raw-encoded prompts WITHOUT chat template,
/// producing garbage output for instruct models.
/// Printed when a sampled request skips the greedy-only SafeTensors CUDA decoder (#3760).
pub const SAFETENSORS_CUDA_SAMPLING_NOTICE: &str = "[safetensors: the CUDA decoder is greedy-only; \
     sampling (--temperature > 0 with --top-k != 1) runs on the CPU (#3760)]";

fn run_safetensors_inference(
    config: &InferenceConfig,
    prepared: &PreparedTokens,
) -> Result<InferenceResult> {
    if config.verbose {
        eprintln!("Loading SafeTensors model: {}", config.model_path.display());
    }

    // PMAT-236: Use PreparedTokens (chat template already applied by prepare_tokens)
    let input_tokens = prepared.tokens().to_vec();
    let input_token_count = prepared.input_count();

    // PMAT-129: Try GPU path first.
    //
    // #3760: `SafeTensorsCudaModel::generate(input, max_tokens, eos_id)` is greedy-only;
    // it takes no sampling parameters. A sampled request used to go there and silently
    // decode greedily. It now runs on the CPU loop, which draws, and says so.
    #[cfg(feature = "cuda")]
    if !config.no_gpu {
        if crate::sampling::is_greedy(config.temperature, config.top_k) {
            if let Some(result) =
                try_safetensors_cuda_inference(config, &input_tokens, input_token_count)
            {
                return result;
            }
        } else {
            eprintln!("{SAFETENSORS_CUDA_SAMPLING_NOTICE}");
        }
    }

    // CPU fallback: SafeTensors → AprTransformer conversion
    run_safetensors_cpu_inference(config, &input_tokens, input_token_count)
}

/// Try SafeTensors CUDA inference, returning None to fall through to CPU
#[cfg(feature = "cuda")]
fn try_safetensors_cuda_inference(
    config: &InferenceConfig,
    input_tokens: &[u32],
    input_token_count: usize,
) -> Option<Result<InferenceResult>> {
    use crate::safetensors_cuda::SafeTensorsCudaModel;

    let load_start = Instant::now();
    let mut cuda_model = match SafeTensorsCudaModel::load(&config.model_path, 0) {
        Ok(m) => m,
        Err(e) => {
            if config.verbose {
                eprintln!("Backend: CPU (GPU init failed: {})", e);
            }
            return None;
        },
    };

    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    if config.verbose {
        eprintln!(
            "Architecture: SafeTensors ({} layers, vocab_size={})",
            cuda_model.config().num_layers,
            cuda_model.config().vocab_size
        );
        eprintln!(
            "Config: hidden_size={}, context_length={}, quant={}, threads=1 (GPU)",
            cuda_model.config().hidden_dim,
            cuda_model.config().context_length,
            // #4006: read from the header, not an either/or guess.
            safetensors_quant_label(&config.model_path)
        );
        eprintln!("Model loaded in {:.1}ms", load_ms);
        eprintln!(
            "Backend: GPU ({}, {} MB VRAM)",
            cuda_model.device_name(),
            cuda_model.vram_mb()
        );
    }

    let infer_start = Instant::now();
    // GH-330: EOS from model config (Design by Contract)
    let eos_id = cuda_model.config().eos_token_id.unwrap_or(0);
    let tokens = match cuda_model.generate(input_tokens, config.max_tokens, eos_id) {
        Ok(t) => t,
        Err(e) => {
            return Some(Err(RealizarError::InferenceError(format!(
                "GPU generation failed: {}",
                e
            ))))
        },
    };

    let inference_ms = infer_start.elapsed().as_secs_f64() * 1000.0;
    let generated_tokens = &tokens[input_token_count..];
    let text = decode_apr_tokens(&config.model_path, generated_tokens);
    let generated_token_count = generated_tokens.len();

    Some(Ok(InferenceResult {
        text,
        tokens,
        input_token_count,
        generated_token_count,
        inference_ms,
        tok_per_sec: tok_per_sec(generated_token_count, inference_ms),
        generation_ms: Some(inference_ms), // #3981: this path starts its clock AFTER setup, right before generation
        load_ms,
        format: "SafeTensors".to_string(),
        used_gpu: true,
        gpu_attempted: true,
    }))
}

#[cfg(test)]
mod tests {
    use super::run_report::FinishReason;
    use super::{
        cuda_init_fallback_msg, wgpu_greedy_decode, wgpu_reply, CUDA_FALLBACK_LOG_PREFIX,
        WGPU_FALLBACK_LOG_PREFIX,
    };

    /// #4977: a dense GGUF whose CUDA init fails must say so in text mode, not only under
    /// `--verbose`; the line carries the shared prefix, the reason and the CPU destination.
    #[test]
    fn cuda_init_failure_names_the_cpu_fallback() {
        let msg = cuda_init_fallback_msg(&"CUDA_ERROR_NO_DEVICE");
        assert!(msg.starts_with(CUDA_FALLBACK_LOG_PREFIX), "{msg}");
        assert!(msg.contains("CUDA_ERROR_NO_DEVICE"), "{msg}");
        assert!(msg.contains("falling back to CPU"), "{msg}");
        assert!(!msg.contains('\n'), "one line: {msg}");
    }

    /// #4264: a fake KV-cached forward that records every (token, position) it
    /// is fed and returns the position as the "hidden state".
    fn decode_trace(prompt: &[u32], max_tokens: usize, stop: &[u32]) -> (Vec<u32>, Vec<(u32, usize)>) {
        let mut fed = Vec::new();
        let out = wgpu_greedy_decode::<()>(
            prompt,
            max_tokens,
            stop,
            |t, p| {
                fed.push((t, p));
                Ok(vec![p as f32])
            },
            |h| 100 + h[0] as u32,
        )
        .expect("the fake forward never fails");
        (out, fed)
    }

    #[test]
    fn wgpu_decode_prefills_every_prompt_position_before_decoding() {
        let (out, fed) = decode_trace(&[7, 8, 9], 2, &[]);
        assert_eq!(
            fed,
            [(7, 0), (8, 1), (9, 2), (102, 3)],
            "each prompt token enters the cache at its own position, then decode continues"
        );
        assert_eq!(out, [7, 8, 9, 102, 103]);
    }

    #[test]
    fn wgpu_decode_stops_and_handles_edges() {
        let (out, fed) = decode_trace(&[5], 4, &[101]);
        assert_eq!(out, [5, 100, 101], "the stop token is kept, then decode ends");
        assert_eq!(fed, [(5, 0), (100, 1)]);
        assert_eq!(decode_trace(&[], 4, &[]).0, Vec::<u32>::new(), "empty prompt");
        assert!(decode_trace(&[1, 2], 0, &[]).1.is_empty(), "max_tokens 0 runs no forward");
        let err = wgpu_greedy_decode(&[1, 2], 1, &[], |_, p| if p == 0 { Err("boom") } else { Ok(vec![]) }, |_| 0);
        assert_eq!(err, Err("boom"), "a prefill failure is returned, not skipped");
    }

    /// #4984: an APR model on wgpu printed "5x6 equals 30.[151645]" with no
    /// finish_reason. The loop keeps `<|im_end|>` as its last token, and the APR
    /// decode renders an id outside its base vocabulary as `[id]`.
    #[test]
    fn wgpu_reply_ends_at_the_stop_token_and_says_why() {
        const IM_END: u32 = 151_645;
        let vocab = ["30".to_string(), ".".to_string()];
        let decode = |t: &[u32]| crate::apr::AprV2Model::decode_tokens(&vocab, t);
        let mut picks = [0, 1, IM_END].into_iter();
        let out = wgpu_greedy_decode::<()>(&[9], 8, &[IM_END], |_, _| Ok(vec![]), |_| {
            picks.next().expect("the loop stops at the third pick")
        })
        .expect("the fake forward never fails");
        assert_eq!(out, [9, 0, 1, IM_END]);
        assert_eq!(
            wgpu_reply(&out[1..], &[IM_END], 8, decode),
            ("30.".to_string(), FinishReason::Stop),
            "the stop token ends the reply, it is not text"
        );
        assert_eq!(
            wgpu_reply(&[0, 1], &[IM_END], 2, decode),
            ("30.".to_string(), FinishReason::Length),
            "a spent budget cuts nothing and says so"
        );
    }

    /// A message the user can act on names the backend and says something went
    /// wrong. A contract filename does neither.
    fn assert_reads_as_a_warning_to_a_human(prefix: &str, backend: &str) {
        assert!(
            !prefix.contains("apr-cpu-vs-gpu-output-parity-v1"),
            "the fallback message addresses the user in a contract ID: {prefix}"
        );
        assert!(
            !prefix.starts_with('['),
            "the fallback message opens with a bracketed internal tag: {prefix}"
        );
        assert!(
            prefix.starts_with("warning:"),
            "the fallback message must announce itself as a warning: {prefix}"
        );
        assert!(
            prefix.contains(backend),
            "fallback message must say which backend was rejected; got: {prefix}"
        );
        assert!(
            prefix.ends_with("path rejected"),
            "fallback message must say the path was rejected; got: {prefix}"
        );
    }

    /// FALSIFY-CPU-GPU-003 (PR #1428) established that the CUDA fallback
    /// decision must reach the user WITHOUT `--verbose`, so a broken GPU can
    /// never ship silent gibberish. #1429 pinned that by asserting the tag was
    /// the contract ID `[apr-cpu-vs-gpu-output-parity-v1]` — which pinned the
    /// wrong half. Visibility is the property worth locking in; the contract
    /// filename was never something the user could act on, and the dogfood
    /// audit (#2405) recorded it leaking into ordinary `apr run` output.
    ///
    /// This test now asserts what #1428 actually bought: an unconditional,
    /// human-readable warning that names the rejected backend.
    #[test]
    fn cuda_fallback_log_prefix_warns_the_user_in_prose() {
        assert_reads_as_a_warning_to_a_human(CUDA_FALLBACK_LOG_PREFIX, "CUDA");
    }

    /// Same property for FALSIFY-CPU-GPU-005: when CUDA falls through to wgpu
    /// and wgpu is itself rejected, the user is told, in English, without
    /// `--verbose`. Reverting to verbose-only, or to a bare contract ID, is the
    /// regression this guards.
    #[test]
    fn wgpu_fallback_log_prefix_warns_the_user_in_prose() {
        assert_reads_as_a_warning_to_a_human(WGPU_FALLBACK_LOG_PREFIX, "wgpu");
    }

    /// Symmetry guard: both hops of the fallback chain must read the same way,
    /// so a user watching CUDA → wgpu → CPU sees one consistent shape rather
    /// than two dialects. Locks in the symmetry PR #1428 (CUDA) and #1442
    /// (wgpu) established, minus the ticket number.
    #[test]
    fn cuda_and_wgpu_fallback_log_prefixes_share_their_shape() {
        for prefix in [CUDA_FALLBACK_LOG_PREFIX, WGPU_FALLBACK_LOG_PREFIX] {
            assert!(prefix.starts_with("warning: GPU ("), "{prefix}");
            assert!(prefix.ends_with(") path rejected"), "{prefix}");
        }
        assert_ne!(
            CUDA_FALLBACK_LOG_PREFIX, WGPU_FALLBACK_LOG_PREFIX,
            "the two hops must remain distinguishable"
        );
    }

    /// FALSIFY-CPU-GPU-005 part b cosine helper — parallel vectors return 1.
    ///
    /// Locks in the gate's positive case: when wgpu produces logits identical
    /// to CPU, the gate must NOT trigger fallback (cosine = 1.0 ≥ 0.99 floor).
    #[test]
    fn cpu_vs_gpu_cosine_similarity_parallel_returns_one() {
        let a = vec![1.0_f32, 2.0, 3.0, 4.0];
        let b = a.clone();
        let cos = super::cpu_vs_gpu_cosine_similarity(&a, &b);
        assert!(
            (cos - 1.0).abs() < 1e-6,
            "parallel vectors must yield cosine 1.0, got {cos}"
        );
    }

    /// FALSIFY-CPU-GPU-005 part b cosine helper — orthogonal returns 0.
    ///
    /// Negative case: orthogonal vectors must yield cosine 0.0 which is well
    /// below the 0.99 gate floor → fallback triggers.
    #[test]
    fn cpu_vs_gpu_cosine_similarity_orthogonal_returns_zero() {
        let a = vec![1.0_f32, 0.0, 0.0, 0.0];
        let b = vec![0.0_f32, 1.0, 0.0, 0.0];
        let cos = super::cpu_vs_gpu_cosine_similarity(&a, &b);
        assert!(
            cos.abs() < 1e-6,
            "orthogonal vectors must yield cosine 0.0, got {cos}"
        );
    }

    /// FALSIFY-CPU-GPU-005 part b cosine helper — fail-closed on bad input.
    ///
    /// Zero-norm or mismatched-length inputs MUST return 0.0 so the future gate
    /// triggers fallback rather than dividing by zero or panicking. This is the
    /// "conservative default" that closes the silent-gibberish loophole even
    /// when the probe forward itself emits NaN/zeros.
    #[test]
    fn cpu_vs_gpu_cosine_similarity_fails_closed() {
        // Zero-norm input
        let zero = vec![0.0_f32; 4];
        let nonzero = vec![1.0_f32, 2.0, 3.0, 4.0];
        assert_eq!(
            super::cpu_vs_gpu_cosine_similarity(&zero, &nonzero),
            0.0,
            "zero-norm input must fail closed"
        );
        // Length mismatch
        let short = vec![1.0_f32, 2.0];
        let long = vec![1.0_f32, 2.0, 3.0, 4.0];
        assert_eq!(
            super::cpu_vs_gpu_cosine_similarity(&short, &long),
            0.0,
            "length mismatch must fail closed"
        );
        // Empty input
        let empty: Vec<f32> = Vec::new();
        assert_eq!(
            super::cpu_vs_gpu_cosine_similarity(&empty, &empty),
            0.0,
            "empty input must fail closed"
        );
    }
}

/// The CPU tail both wgpu paths share (#3568 PR 3 split it out of them): what the
/// parity probe compares, and the token the decode loop picks.
#[cfg(all(test, feature = "gpu"))]
mod wgpu_lm_head_tail {
    use super::{first_argmax, WgpuLmHead};

    #[test]
    fn first_argmax_takes_the_first_maximum_and_never_a_nan() {
        assert_eq!(first_argmax([1.0, 3.0, 3.0, 2.0].into_iter()), 1);
        assert_eq!(first_argmax([f32::NAN, 0.5, f32::NAN, 0.25].into_iter()), 1);
        assert_eq!(first_argmax([f32::NEG_INFINITY, -1.0].into_iter()), 1);
        assert_eq!(first_argmax(std::iter::empty()), 0);
    }

    #[test]
    fn the_head_norms_with_eps_and_gamma_then_projects_every_vocab_row() {
        let head = WgpuLmHead {
            output_norm: &[1.0, 2.0],
            lm_head: &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            hidden_dim: 2,
            vocab_size: 4,
            eps: 0.5,
        };
        // hidden [3, 4]: mean square 12.5, plus eps
        let rms = (25.0_f32 / 2.0 + 0.5).sqrt();
        let (n0, n1) = (3.0 / rms, (4.0 / rms) * 2.0);
        assert_eq!(head.logits(&[3.0, 4.0]), vec![n0, n1, n0 + n1, n1]);
        assert_eq!(head.argmax(&[3.0, 4.0]), 2);
        // rows 1 and 3 tie at the maximum when the sum row is gone: the first wins
        let tied = WgpuLmHead {
            lm_head: &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ..head
        };
        assert_eq!(tied.argmax(&[3.0, 4.0]), 1);
    }
}

/// #3757: the case table for `wgpu_fallback_allowed`.
///
/// The row that shipped broken is `bare_apr_run_does_not_attempt_wgpu`. Deleting
/// the `accel_forced` conjunct — the state `release/0.69.1-batch-2` @ `9f8836c71`
/// was in — turns it RED.
#[cfg(all(test, feature = "gpu"))]
mod pmat3757_wgpu_attempt_gate {
    use super::wgpu_fallback_allowed;

    /// `(no_gpu, accel_forced, has_legacy_quant, allowed, what this invocation is)`
    const CASES: &[(bool, bool, bool, bool, &str)] = &[
        (
            false, false, false, false,
            "bare `apr run model.gguf` — the #3757 defect: on a default \
             (non-cuda) install this dequantized 1726.8 MB to F32, failed wgpu's \
             cpu-parity gate at cosine 0.9554 and fell back to CPU, costing \
             7607 ms against --no-gpu's 3035 ms for the identical answer",
        ),
        (
            false, true, false, true,
            "`--backend wgpu` — an explicit request is still served, and still \
             refuses to report a fallback as success (rc=14)",
        ),
        (
            true, true, false, false,
            "`--no-gpu --backend wgpu` — an explicit opt-out wins over an \
             explicit request",
        ),
        (
            true, false, false, false,
            "`--no-gpu` — nothing to attempt",
        ),
        (
            false, true, true, false,
            "a legacy-quant model with `--gpu`: no GPU kernel exists for it, so \
             the attempt would dequantize and fail",
        ),
    ];

    #[test]
    fn bare_apr_run_does_not_attempt_wgpu() {
        let (no_gpu, accel_forced, legacy, _, why) = CASES[0];
        assert!(
            !wgpu_fallback_allowed(no_gpu, accel_forced, legacy),
            "#3757 REGRESSION: {why}"
        );
    }

    #[test]
    fn an_explicit_accelerator_request_is_still_served() {
        let (no_gpu, accel_forced, legacy, _, why) = CASES[1];
        assert!(
            wgpu_fallback_allowed(no_gpu, accel_forced, legacy),
            "#3757 OVER-CORRECTION: the fix removed the backend instead of \
             making it opt-in. {why}"
        );
    }

    /// Every row at once, so a regression names each invocation it broke rather
    /// than stopping at the first.
    #[test]
    fn the_whole_attempt_table_holds() {
        let wrong: Vec<String> = CASES
            .iter()
            .filter(|(n, a, l, want, _)| wgpu_fallback_allowed(*n, *a, *l) != *want)
            .map(|(n, a, l, want, why)| {
                format!(
                    "\n  - no_gpu={n} accel_forced={a} has_legacy_quant={l}: \
                     expected allowed={want}, got {}. {why}",
                    !*want
                )
            })
            .collect();
        assert!(
            wrong.is_empty(),
            "{} of {} wgpu-attempt cases are wrong:{}",
            wrong.len(),
            CASES.len(),
            wrong.join("")
        );
    }

    // ── #3908: a CUDA decline on the quant whitelist must ANNOUNCE itself ──────────

    /// The notice exists and NAMES THE TYPE, both directions.
    ///
    /// A verdict test alone would not have caught the defect this fixes: the old code's
    /// verdict was already correct — it declined bf16, rightly. What was missing was that
    /// it said so. Hence the emission test below as well.
    #[cfg(feature = "cuda")]
    #[test]
    fn apr_cuda_decline_names_the_type_and_is_silent_when_eligible() {
        // Built the same way the PMAT-785 whitelist tests build theirs.
        let cfg = crate::gguf::GGUFConfig {
            architecture: "test".to_string(),
            constraints: crate::gguf::ArchConstraints::from_architecture("test"),
            hidden_dim: 64,
            intermediate_dim: 128,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            vocab_size: 100,
            context_length: 256,
            rope_theta: 10000.0,
            eps: 1e-5,
            rope_type: 0,
            explicit_head_dim: None,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        };
        let eligible = crate::gguf::test_helpers::create_test_model_with_config(&cfg);

        // Was 30 (BF16), the type that produced #3908 - until #3908 gave BF16 a
        // measured kernel and admitted it. IQ1_M(29) still has none.
        let mut bad = crate::gguf::test_helpers::create_test_model_with_config(&cfg);
        bad.lm_head_weight.qtype = 29;
        let notice = super::apr_cuda_decline_notice(&bad)
            .expect("a model whose lm_head has no verified GPU kernel owes the user a notice");
        assert!(notice.contains("29"), "the notice must NAME the declining type: {notice}");
        assert!(
            notice.starts_with(super::CUDA_FALLBACK_LOG_PREFIX),
            "the notice must announce which backend was rejected: {notice}"
        );
        assert!(
            notice.contains("downstream of THIS decision"),
            "the notice must say later backend errors are downstream, since misattributing \
             them to wgpu is the defect it exists to prevent: {notice}"
        );

        assert!(
            super::apr_cuda_decline_notice(&eligible).is_none(),
            "a fully GPU-eligible model must produce no decline notice"
        );
    }

    /// MUST-RED (#4977): the CUDA-init fallback line is actually EMITTED in
    /// `cuda_dense_model`, not behind `--verbose`. The formatter test alone would pass on the
    /// old code, whose silence was the bug. Read from source: the path needs a GPU to run.
    #[test]
    fn the_cuda_init_fallback_line_is_emitted_unconditionally_not_behind_verbose() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/infer/gguf_gpu_generate.rs"
        ))
        .expect("own source readable");
        let call = "eprintln!(\"{}\", cuda_init_fallback_msg(&e))";
        let at = src
            .find(call)
            .expect("the CUDA-init failure arm must print cuda_init_fallback_msg");
        let head = &src[at.saturating_sub(160)..at];
        assert!(
            !head.contains("if verbose"),
            "the CUDA-init fallback line must not be behind --verbose: the user who needs it \
             is the one who did not pass it"
        );
        assert!(
            head.contains("Err(e) =>"),
            "the print must sit in the OwnedQuantizedModelCuda init-failure arm"
        );
    }

    /// MUST-RED: the notice is actually EMITTED at the exit, unconditionally.
    ///
    /// Read from source because the alternative is capturing stderr from a path that needs
    /// a GPU. Delete the `eprintln!` at that exit and this goes red — which is the point:
    /// the previous code's verdict was right and its silence was the bug, so a test that
    /// only checks the verdict would have passed on the broken version.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_decline_notice_is_emitted_unconditionally_not_behind_verbose() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/infer/gguf_gpu_generate.rs"
        ))
        .expect("own source readable");
        let at = src
            .find("if let Some(notice) = apr_cuda_decline_notice(&model)")
            .expect("the quant-whitelist exit must consult apr_cuda_decline_notice");
        let tail = &src[at..at + 220];
        assert!(
            tail.contains("eprintln!(\"{notice}\")"),
            "the quant-whitelist exit must PRINT the notice before returning None — a silent \
             decline here is #3908, and the sibling exit's own comment says a CUDA rejection \
             MUST be visible without --verbose"
        );
        assert!(
            !tail.contains("if verbose"),
            "the decline notice must not be behind --verbose: the user who needs it is the \
             one who did not pass it"
        );
    }
}

#[cfg(test)]
mod forced_gpu_refusal_4969_tests {
    use super::*;

    /// (no_gpu, accel_forced, gpu_attempted, refuse_before_cpu, what this invocation is)
    const CASES: [(bool, bool, bool, bool, &str); 6] = [
        (false, true, true, true, "forced --gpu, attempt refused: no CPU redo"),
        (false, true, false, false, "forced but nothing was entered (legacy quant): CPU as before"),
        (false, false, true, false, "unforced, attempt refused: falls back to CPU"),
        (false, false, false, false, "bare CPU run"),
        (true, true, true, false, "--no-gpu wins: CPU was asked for"),
        (true, false, false, false, "--no-gpu"),
    ];

    #[test]
    fn only_a_forced_refused_attempt_skips_the_cpu_loop() {
        for (no_gpu, forced, attempted, want, why) in CASES {
            assert_eq!(forced_gpu_refused_before_cpu(no_gpu, forced, attempted), want, "{why}");
        }
    }

    #[test]
    fn the_refusal_carries_the_marker_operation_and_the_wgpu_reason() {
        let RealizarError::UnsupportedOperation { operation, reason } =
            forced_gpu_refusal(Some("cosine=0.95 < 0.99 at step 3/8"))
        else {
            panic!("expected UnsupportedOperation");
        };
        assert_eq!(operation, FORCED_GPU_REFUSED_OP);
        assert!(reason.contains("cosine=0.95 < 0.99 at step 3/8"), "{reason}");
        assert!(reason.contains("No CPU generation was run"), "{reason}");
    }

    /// #6588: the CPU loop marks `mark_generation_start` right before its first forward and nowhere
    /// else, so an unset mark after a forced run proves zero CPU forward calls. Runs on any host:
    /// the wgpu attempt is refused (no adapter, or its parity gate) or serves on the GPU; the one
    /// outcome that must never happen is a CPU answer.
    #[cfg(feature = "gpu")]
    #[test]
    fn a_forced_gpu_run_never_runs_the_cpu_forward() {
        let cfg = crate::gguf::GGUFConfig {
            architecture: "test".to_string(),
            constraints: crate::gguf::ArchConstraints::from_architecture("test"),
            hidden_dim: 64,
            intermediate_dim: 128,
            num_heads: 4,
            num_kv_heads: 4,
            num_layers: 1,
            vocab_size: 100,
            rope_theta: 10000.0,
            context_length: 512,
            eps: 1e-5,
            rope_type: 0,
            explicit_head_dim: None,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        };
        let model = crate::gguf::test_helpers::create_test_model_with_config(&cfg);
        let gen = crate::gguf::QuantizedGenerateConfig {
            max_tokens: 2,
            temperature: 0.0,
            top_k: 1,
            ..Default::default()
        };
        let mut config = InferenceConfig::new("unused.gguf");
        config.accel_forced = true;
        config.no_gpu = false;
        assert!(!generation_started(), "a mark was already set on this thread");
        let result = run_gguf_generate(model, &[1, 2], &gen, &config);
        match result {
            Err(RealizarError::UnsupportedOperation { operation, .. }) => {
                assert_eq!(operation, FORCED_GPU_REFUSED_OP);
            }
            Ok((_, used_gpu, _)) => assert!(used_gpu, "forced GPU run answered from the CPU"),
            Err(other) => panic!("unexpected error: {other:?}"),
        }
        assert!(
            !generation_started(),
            "the CPU generation loop started on a forced GPU run"
        );
    }

    fn config_with(no_gpu: bool, accel_forced: bool) -> InferenceConfig {
        let mut c = InferenceConfig::new("unused.gguf");
        c.no_gpu = no_gpu;
        c.accel_forced = accel_forced;
        c
    }

    /// #6588 (AGB-INV-006): a forced, refused GPU attempt never enters the CPU forward.
    #[test]
    fn a_refused_forced_gpu_attempt_makes_zero_cpu_forward_calls() {
        let cpu_forward_calls = std::cell::Cell::new(0u32);
        let r = cpu_unless_forced_gpu_refused(&config_with(false, true), true, Some("cosine=0.95"), || {
            cpu_forward_calls.set(cpu_forward_calls.get() + 1);
            Ok(vec![1u32])
        });
        let Err(RealizarError::UnsupportedOperation { operation, .. }) = r else {
            panic!("expected the forced-GPU refusal");
        };
        assert_eq!(operation, FORCED_GPU_REFUSED_OP);
        assert_eq!(cpu_forward_calls.get(), 0, "CPU forward ran after a refused forced GPU");
    }

    /// Planted control: every other invocation DOES run the CPU forward exactly once.
    #[test]
    fn every_other_invocation_runs_the_cpu_forward_once() {
        for (no_gpu, forced, attempted, refused, why) in CASES {
            if refused {
                continue;
            }
            let calls = std::cell::Cell::new(0u32);
            let r = cpu_unless_forced_gpu_refused(&config_with(no_gpu, forced), attempted, None, || {
                calls.set(calls.get() + 1);
                Ok(7u32)
            });
            assert_eq!(r.ok(), Some(7), "{why}");
            assert_eq!(calls.get(), 1, "{why}");
        }
    }

    /// #6588: the F-GPU-GATE criteria line states its count again, and the count is the
    /// falsifier list's length, so a falsifier added or dropped without the line fails here.
    #[test]
    fn gpu_backend_contract_criteria_count_matches_falsifiers() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../contracts/aprender/apr-gpu-backend-v1.yaml");
        let c = provable_contracts::schema::parse_contract(&path).expect("parse apr-gpu-backend-v1");
        let criteria = c.qa_gate.and_then(|g| g.pass_criteria).expect("qa_gate.pass_criteria");
        let want = format!("All {} falsification tests pass", c.falsification_tests.len());
        assert_eq!(criteria, want, "{}", path.display());
    }

    #[test]
    fn mhw_wgpu_01_parity_predicate_requires_0999_and_top1_match() {
        assert!(!super::wgpu_parity_passes(0.99, 42, 42));
        assert!(!super::wgpu_parity_passes(0.9989, 42, 42));
        assert!(super::wgpu_parity_passes(0.999, 42, 42));
        assert!(!super::wgpu_parity_passes(0.9999, 42, 43));
        assert!(!super::wgpu_parity_passes(f32::NAN, 42, 42));
        assert!(super::wgpu_check_step_parity(0.999, 7, 7, 0, 3).is_ok());
        assert!(super::wgpu_check_step_parity(0.99, 7, 7, 0, 3).is_err());
        let step2_err = super::wgpu_check_step_parity(0.9999, 7, 8, 1, 3)
            .expect_err("top1 mismatch at step 1/0-indexed must fail");
        assert!(step2_err.contains("step 2/3"), "got: {step2_err}");

        // Early-return loop must stop at step 2 (1-indexed) and never execute step 3
        let mut ran = 0usize;
        let loop_err = super::wgpu_run_parity_loop(3, |step| {
            ran += 1;
            Ok(if step == 1 { (0.9999, 7, 8) } else { (0.9999, 5, 5) })
        })
        .expect_err("step 2 mismatch must stop loop early");
        assert_eq!(ran, 2);
        assert!(loop_err.contains("step 2/3"), "got: {loop_err}");
        assert!(super::wgpu_run_parity_loop(3, |_| Ok((0.9995, 5, 5))).is_ok());
    }
}
