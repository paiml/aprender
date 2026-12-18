//! QWEN4-001 Q4-CLI (#8079): `apr run` and `apr qa` CPU wiring for `qwen4exp` split-GGUF models.
#[cfg(feature = "inference")]
use crate::error::{CliError, Result};
#[cfg(feature = "inference")]
use std::path::Path;

#[cfg(feature = "inference")]
pub(crate) fn is_qwen4_gguf_arch(arch: &str) -> bool {
    realizar::gguf::qwen4exp_load::is_qwen4_gguf_arch(arch)
}

#[cfg(feature = "inference")]
pub(crate) fn is_qwen4_gguf_path(path: &Path) -> bool {
    super::model_header::gguf_arch_and_tensors(path).is_some_and(|(a, _)| is_qwen4_gguf_arch(&a))
}

#[cfg(feature = "inference")]
pub(crate) const QWEN4_CPU_E2E_LABEL: &str = "CPU e2e (incl. prefill)";

#[cfg(feature = "inference")]
pub(crate) fn compute_e2e_tok_s(tokens: usize, elapsed_ms: f64) -> f64 {
    if elapsed_ms > 0.0 {
        tokens as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    }
}

#[cfg(feature = "inference")]
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct Qwen4RunTelemetry {
    pub(crate) backend: &'static str,
    pub(crate) mtp_enabled: bool,
    pub(crate) mtp_layer: Option<usize>,
    pub(crate) mtp_drafted_tokens: usize,
    pub(crate) mtp_accepted_tokens: usize,
    pub(crate) mtp_rollbacks: usize,
    pub(crate) ple_layer_ran: bool,
    pub(crate) cuda_graph_captured: bool,
    pub(crate) prompt_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) elapsed_ms: f64,
    /// End-to-end throughput (`completion_tokens / total_elapsed_secs`, including prefill).
    pub(crate) e2e_tok_s: f64,
}

#[cfg(feature = "inference")]
pub(crate) struct Qwen4CpuSession {
    runner: realizar::qwen4_cpu_runner::Qwen4CpuRunner,
    mtp: realizar::qwen4_mtp_spec::Qwen4MtpDecoder,
    gguf: realizar::gguf::GGUFModel,
    n_vocab: u32,
}

#[cfg(feature = "inference")]
impl Qwen4CpuSession {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        use realizar::gguf::{GGUFHeader, GGUFModel, GGUF_MAGIC};
        use realizar::{
            qwen4_cpu_runner::Qwen4CpuRunner, qwen4_mtp_spec::Qwen4MtpDecoder,
            qwen4_p1_state::MVP1_STATE_MAX_CTX,
        };
        let runner = Qwen4CpuRunner::open(path, MVP1_STATE_MAX_CTX)
            .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CPU load failed: {e}")))?;
        let mtp = Qwen4MtpDecoder::from_runner(&runner)
            .map_err(|e| CliError::ValidationFailed(format!("Qwen4 MTP init failed: {e}")))?;
        let n_vocab = u32::try_from(runner.config().meta.n_vocab)
            .map_err(|_| CliError::ValidationFailed("Qwen4 n_vocab overflows u32".into()))?;
        let gguf = GGUFModel {
            header: GGUFHeader {
                magic: GGUF_MAGIC,
                version: 3,
                tensor_count: 0,
                metadata_count: 0,
            },
            metadata: runner.reader().metadata().clone(),
            tensors: Vec::new(),
            tensor_data_start: 0,
        };
        Ok(Self {
            runner,
            mtp,
            gguf,
            n_vocab,
        })
    }

    pub(crate) fn mtp_enabled(&self) -> bool {
        self.mtp.is_enabled()
    }
    pub(crate) fn mtp_layer(&self) -> Option<usize> {
        self.mtp.mtp_layer()
    }
    pub(crate) fn ple_enabled(&self) -> bool {
        !self.runner.config().meta.ple_layers.is_empty()
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.gguf
            .encode(text)
            .filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < self.n_vocab))
            .ok_or_else(|| CliError::ValidationFailed("Qwen4 tokenizer encode failed".into()))
    }

    pub(crate) fn num_layers(&self) -> u64 {
        self.runner.config().meta.n_layer
    }
    pub(crate) fn vocab_size(&self) -> u32 {
        self.n_vocab
    }

    pub(crate) fn score_perplexity(&mut self, tokens: &[u32]) -> Result<(f32, f32)> {
        if tokens.len() < 2 {
            return Err(CliError::ValidationFailed("Need at least 2 tokens".into()));
        }
        self.runner.reset();
        let mut total_lp = 0.0f64;
        for w in tokens.windows(2) {
            let logits = self
                .runner
                .forward_token(w[0])
                .map_err(|e| CliError::ValidationFailed(format!("Qwen4 forward failed: {e}")))?;
            let target = *logits
                .get(w[1] as usize)
                .ok_or_else(|| CliError::ValidationFailed("target token out of vocab".into()))?;
            let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let lse = logits
                .iter()
                .map(|&l| f64::from(l - max).exp())
                .sum::<f64>()
                .ln()
                + f64::from(max);
            total_lp += f64::from(target) - lse;
        }
        let ce = (-total_lp / (tokens.len() - 1) as f64) as f32;
        Ok((ce.exp(), ce))
    }

    pub(crate) fn generate_with_telemetry(
        &mut self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, String, Qwen4RunTelemetry)> {
        use realizar::qwen4_p1_state::MVP1_STATE_MAX_CTX;
        if prompt.is_empty() {
            return Err(CliError::ValidationFailed(
                "Qwen4 prompt must not be empty".into(),
            ));
        }
        let prompt_tokens = self
            .gguf
            .encode(prompt)
            .filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < self.n_vocab))
            .ok_or_else(|| {
                CliError::ValidationFailed(
                    "Qwen4 tokenizer failed to encode prompt (missing tokenizer or token out of vocab)".into(),
                )
            })?;
        if prompt_tokens.len() >= MVP1_STATE_MAX_CTX {
            return Err(CliError::ValidationFailed(format!(
                "Qwen4 prompt length {} >= max context {MVP1_STATE_MAX_CTX}",
                prompt_tokens.len()
            )));
        }
        let eos = self.gguf.eos_token_id().filter(|&e| e < self.n_vocab);
        let budget = max_tokens.min(MVP1_STATE_MAX_CTX - prompt_tokens.len());
        let ((generated, mtp_tel), elapsed_ms) = timed_generate(|| {
            if self.mtp.is_enabled() {
                self.mtp
                    .generate_greedy_mtp(&mut self.runner, &prompt_tokens, budget, eos)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Qwen4 MTP generate failed: {e}"))
                    })
            } else {
                let toks = self
                    .runner
                    .generate_greedy(&prompt_tokens, budget, eos)
                    .map_err(|e| {
                        CliError::ValidationFailed(format!("Qwen4 CPU generate failed: {e}"))
                    })?;
                let mut tel = realizar::qwen4_mtp_spec::MtpDecodeTelemetry::default();
                tel.total_tokens_emitted = toks.len();
                Ok((toks, tel))
            }
        })?;
        let text = self.gguf.decode(&generated);
        let tel = build_run_telemetry(
            &mtp_tel,
            self.ple_enabled(),
            prompt_tokens.len(),
            generated.len(),
            elapsed_ms,
        );
        Ok((generated, text, tel))
    }

    pub(crate) fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, String, usize, f64)> {
        let (generated, text, tel) = self.generate_with_telemetry(prompt, max_tokens)?;
        Ok((generated, text, tel.prompt_tokens, tel.elapsed_ms))
    }
}

#[cfg(feature = "inference")]
pub(crate) fn timed_generate<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, f64)> {
    let start = std::time::Instant::now();
    let out = f()?;
    Ok((out, start.elapsed().as_secs_f64() * 1000.0))
}

#[cfg(feature = "inference")]
pub(crate) fn build_run_telemetry(
    mtp_tel: &realizar::qwen4_mtp_spec::MtpDecodeTelemetry,
    ple_layer_ran: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
    elapsed_ms: f64,
) -> Qwen4RunTelemetry {
    Qwen4RunTelemetry {
        backend: "cpu",
        mtp_enabled: mtp_tel.mtp_enabled,
        mtp_layer: mtp_tel.mtp_layer,
        mtp_drafted_tokens: mtp_tel.speculative_tokens_drafted,
        mtp_accepted_tokens: mtp_tel.speculative_tokens_accepted,
        mtp_rollbacks: mtp_tel.speculative_rollbacks,
        ple_layer_ran,
        cuda_graph_captured: false,
        prompt_tokens,
        completion_tokens,
        elapsed_ms,
        e2e_tok_s: compute_e2e_tok_s(completion_tokens, elapsed_ms),
    }
}

#[cfg(feature = "inference")]
pub(crate) fn run_qwen4_gguf_cpu(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
) -> Result<(Vec<u32>, String, usize, f64)> {
    Qwen4CpuSession::open(path)?.generate(prompt, max_tokens)
}

#[cfg(test)]
#[path = "qwen4_run_tests.rs"]
mod tests;
