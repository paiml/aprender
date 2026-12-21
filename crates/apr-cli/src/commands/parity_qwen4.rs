// #8079: Qwen4 (`qwen4exp`) CPU vs CUDA parity arm (`Qwen4CpuRunner::open_32k` vs `open_32k_cuda`).

/// Returns `true` iff `architecture` is an ASCII Qwen4 GGUF spelling handled by `Qwen4CpuRunner`.
#[cfg(feature = "inference")]
#[allow(dead_code)] // non-test callers are `parity_refusal_for` and `parity_arm` (`cuda`-gated)
pub(crate) fn is_qwen4_parity_arch(architecture: &str) -> bool {
    architecture.is_ascii() && realizar::gguf::qwen4exp_load::is_qwen4_gguf_arch(architecture)
}

/// Runs `cpu_step` and `gpu_step` across `tokens`, returning per-position SPC metrics.
#[cfg(feature = "inference")]
#[allow(dead_code)] // only non-test caller is `run_qwen4`, which is `cuda`-gated
fn measure_qwen4_steps<F, G>(
    tokens: &[u32],
    mut cpu_step: F,
    mut gpu_step: G,
    verbose: bool,
) -> Result<Vec<SpcMetrics>>
where
    F: FnMut(u32) -> std::result::Result<Vec<f32>, String>,
    G: FnMut(u32) -> std::result::Result<Vec<f32>, String>,
{
    if tokens.is_empty() {
        return Err(CliError::ValidationFailed(
            "Qwen4 parity requires at least 1 token".into(),
        ));
    }
    eprintln!();
    print_header();
    let mut metrics = Vec::with_capacity(tokens.len());
    for (pos, &token_id) in tokens.iter().enumerate() {
        let cpu = cpu_step(token_id).map_err(|e| {
            CliError::InferenceFailed(format!("Qwen4 CPU forward failed at pos {pos}: {e}"))
        })?;
        let gpu = gpu_step(token_id).map_err(|e| {
            CliError::InferenceFailed(format!("Qwen4 GPU forward failed at pos {pos}: {e}"))
        })?;
        let m = compute_metrics(&cpu, &gpu, pos, token_id);
        print_row(&m);
        #[cfg(feature = "cuda")]
        if verbose && m.verdict().is_fail() {
            print_verbose_failure(&m);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = verbose;
        metrics.push(m);
    }
    Ok(metrics)
}

/// Measures `Qwen4CpuRunner::open_32k` (CPU) vs `open_32k_cuda` (CUDA) and emits the shared report.
#[cfg(feature = "cuda")]
fn run_qwen4(file: &Path, tokens: &[u32], verbose: bool, json: bool) -> Result<()> {
    if tokens.is_empty() {
        return Err(CliError::ValidationFailed(
            "Qwen4 parity requires at least 1 token".into(),
        ));
    }
    let max_seq = tokens.len().saturating_add(1);
    let mut cpu = realizar::qwen4_cpu_runner::Qwen4CpuRunner::open_32k(file, max_seq)
        .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CPU load failed: {e}")))?;
    let mut gpu = realizar::qwen4_cpu_runner::Qwen4CpuRunner::open_32k_cuda(file, max_seq, 0)
        .map_err(|e| CliError::BackendUnavailable(format!("Qwen4 CUDA load failed: {e}")))?;
    let cfg = cpu.config();
    let (h, nh, nkv) = (
        cfg.layer.attn.indexer.hidden,
        cfg.layer.attn.n_heads,
        cfg.layer.attn.n_kv,
    );
    let (hd, _, gqa) = head_geometry(h, nh, nkv);
    eprintln!(
        "  {} hidden={h} heads={nh} kv_heads={nkv} head_dim={hd} GQA={gqa} layers={} vocab={}",
        "Arch:".white().bold(),
        cfg.meta.n_layer,
        cfg.meta.n_vocab,
    );
    let metrics = measure_qwen4_steps(
        tokens,
        |t| cpu.forward_token(t),
        |t| gpu.forward_token(t),
        verbose,
    )?;
    emit_parity_outcome(file, &metrics, h, nh, nkv, json)
}
