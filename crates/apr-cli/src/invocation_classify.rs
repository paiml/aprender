//! Exhaustive command classification (`UMD-02`, zero wildcards).
use crate::{Commands, ExtendedCommands, ModelOpsCommands, ToolCommands};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerbCapability {
    Supported,
    RefusedByKind,
    PlannerOnly,
    NonModel,
}

impl VerbCapability {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "SUPPORTED",
            Self::RefusedByKind => "REFUSED_BY_KIND",
            Self::PlannerOnly => "PLANNER_ONLY",
            Self::NonModel => "NON_MODEL",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvocationClass {
    NoModel,
    ModelInspect,
    ModelExecute(VerbCapability),
}

impl InvocationClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoModel => "NoModel",
            Self::ModelInspect => "ModelInspect",
            Self::ModelExecute(_) => "ModelExecute",
        }
    }

    #[must_use]
    pub const fn capability(self) -> VerbCapability {
        match self {
            Self::NoModel => VerbCapability::NonModel,
            Self::ModelInspect => VerbCapability::Supported,
            Self::ModelExecute(c) => c,
        }
    }
}

/// Exhaustively classify every [`Commands`] variant (compile-time lock, zero wildcards).
#[must_use]
pub fn classify_invocation(cmd: &Commands) -> InvocationClass {
    use Commands as K;
    use InvocationClass as C;
    use ModelOpsCommands as M;
    use VerbCapability as V;
    match cmd {
        K::Run { .. } | K::Serve { .. } | K::Trace { .. } => C::ModelExecute(V::Supported),
        K::Mcp {} | K::Check { .. } | K::Code { .. } => C::ModelExecute(V::Supported),
        K::Export { .. } | K::Convert { .. } | K::Compile { .. } => C::ModelExecute(V::Supported),
        K::Merge { .. } | K::Quantize { .. } => C::ModelExecute(V::Supported),
        K::Inspect { .. } | K::Debug { .. } | K::Validate { .. } => C::ModelInspect,
        K::Diff { .. } | K::Tensors { .. } | K::Lint { .. } => C::ModelInspect,
        K::Explain { .. } | K::Canary { .. } | K::Import { .. } => C::ModelInspect,
        K::Pull { .. } | K::Rm { .. } | K::Stamp { .. } | K::Tui { .. } => C::ModelInspect,
        K::ValidateManifest { .. } | K::BeatRun { .. } | K::Manifest { .. } => C::NoModel,
        K::Registry { .. } | K::List | K::Gpu { .. } => C::NoModel,
        K::Rag(_) | K::Zram(_) | K::Sim(_) | K::Cgp(_) | K::Surface => C::NoModel,
        K::PtxDebug(_) | K::Pv(_) | K::Readme(_) | K::Bio(_) | K::Project(_) => C::NoModel,
        #[cfg(feature = "dev")]
        K::Mono(_) => C::NoModel,
        #[cfg(feature = "visualization")]
        K::Plot(_) | K::Map(_) => C::NoModel,
        K::ModelOps(M::Finetune { .. }) => C::ModelExecute(V::Supported),
        K::ModelOps(M::Prune { .. } | M::Distill { .. }) => C::ModelExecute(V::PlannerOnly),
        K::Extended(ext) => classify_extended(ext),
    }
}

fn classify_extended(ext: &ExtendedCommands) -> InvocationClass {
    use ExtendedCommands as E;
    use InvocationClass as C;
    use ToolCommands as T;
    use VerbCapability as V;
    match ext {
        E::Chat { .. } | E::Bench { .. } | E::Eval { .. } => C::ModelExecute(V::Supported),
        E::Profile { .. } | E::Qa { .. } | E::Parity { .. } => C::ModelExecute(V::Supported),
        E::Cbtop { .. } | E::CompareHf { .. } | E::Qualify { .. } => C::ModelExecute(V::Supported),
        E::Train { .. } | E::Pretrain { .. } | E::Tokenize { .. } => C::ModelExecute(V::Supported),
        E::Ppl { .. } | E::Tools(T::Showcase { .. }) => C::ModelExecute(V::Supported),
        E::Embed { .. } | E::Rerank { .. } => C::ModelExecute(V::RefusedByKind),
        E::Tune { .. } => C::ModelExecute(V::PlannerOnly),
        E::PtxMap { .. } | E::Ptx { .. } | E::Hex { .. } | E::Tree { .. } => C::ModelInspect,
        E::Capability { .. } | E::Flow { .. } | E::Shard { .. } => C::ModelInspect,
        E::Unshard { .. } | E::Kernel { .. } | E::Modelfile { .. } => C::ModelInspect,
        E::Test { .. } | E::Diagnose { .. } | E::QuantPreservationLint { .. } => C::ModelInspect,
        E::Tools(T::Rosetta { .. } | T::Publish { .. } | T::Oracle { .. }) => C::ModelInspect,
        E::Tools(T::Encrypt { .. } | T::Decrypt { .. }) => C::ModelInspect,
        E::Monitor { .. } | E::Runs { .. } | E::Experiment { .. } => C::NoModel,
        E::Devices { .. } | E::Data { .. } | E::Pipeline { .. } => C::NoModel,
        E::Dataset { .. } | E::GradNorm { .. } => C::NoModel,
        E::OllamaChatLint { .. } | E::OllamaToolsLint { .. } => C::NoModel,
        E::DrySamplingLint { .. } | E::AwqLint { .. } | E::Fp8Lint { .. } => C::NoModel,
        E::Nf4Lint { .. } | E::GptqLint { .. } | E::OomLint { .. } => C::NoModel,
        E::NcclDiagLint { .. } | E::ReactTraceLint { .. } => C::NoModel,
        E::HangTraceLint { .. } | E::DdpMetricsLint { .. } => C::NoModel,
        E::AudioInspectLint { .. } | E::AttnParityLint { .. } => C::NoModel,
        E::AttnVizLint { .. } | E::CheckFiniteLint { .. } => C::NoModel,
        E::EmbedVizLint { .. } | E::ExplainTokenLint { .. } => C::NoModel,
        E::GpuMemtraceLint { .. } | E::KvTimelineLint { .. } => C::NoModel,
        E::OtlpLint { .. } | E::PrometheusLint { .. } => C::NoModel,
        E::ToolUseLint { .. } | E::GbnfLint { .. } | E::TypicalPLint { .. } => C::NoModel,
        E::RegistryQuotaLint { .. } | E::ImatrixLint { .. } => C::NoModel,
        E::EmbeddingsLint { .. } | E::UnifiedSearchLint { .. } => C::NoModel,
        E::RmGcLint { .. } | E::SharedCacheLint { .. } => C::NoModel,
    }
}

const EXEC_SUPPORTED: &str = "run serve chat code mcp bench eval profile qa parity cbtop \
    compare-hf qualify trace check tokenize ppl finetune train pretrain export convert compile \
    merge quantize showcase";
const INSPECT_VERBS: &str = "inspect debug validate diff tensors lint explain canary import pull \
    rm stamp tui hex tree flow ptx ptx-map capability shard unshard kernel modelfile test \
    diagnose quant-preservation-lint rosetta publish oracle encrypt decrypt";
const NO_MODEL_VERBS: &str = "validate-manifest beat-run manifest registry list gpu surface bio \
    project mono plot map readme rag zram sim cgp ptx-debug pv monitor runs experiment devices \
    data pipeline dataset grad-norm \
    ollama-chat-lint ollama-tools-lint dry-sampling-lint awq-lint fp8-lint nf4-lint gptq-lint \
    oom-lint nccl-diag-lint react-trace-lint hang-trace-lint ddp-metrics-lint audio-inspect-lint \
    attn-parity-lint attn-viz-lint check-finite-lint embed-viz-lint explain-token-lint \
    gpu-memtrace-lint kv-timeline-lint otlp-lint prometheus-lint tool-use-lint gbnf-lint \
    typical-p-lint registry-quota-lint imatrix-lint embeddings-lint unified-search-lint \
    rm-gc-lint shared-cache-lint";

fn in_list(list: &str, needle: &str) -> bool {
    list.split_whitespace().any(|v| v == needle)
}

/// Zero-wildcard surface v1.2 classification aligned 1:1 with [`classify_invocation`].
#[must_use]
pub fn classify_surface_command(
    path: &[String],
    foreign: bool,
    has_model_arg: bool,
) -> (InvocationClass, bool) {
    use InvocationClass as C;
    use VerbCapability as V;
    if foreign {
        let c = if has_model_arg {
            C::ModelInspect
        } else {
            C::NoModel
        };
        return (c, false);
    }
    let top = path.first().map_or("", String::as_str);
    let resident = matches!(top, "chat" | "code" | "mcp" | "run" | "bench");
    let class = if in_list(EXEC_SUPPORTED, top) {
        C::ModelExecute(V::Supported)
    } else if matches!(top, "embed" | "rerank") {
        C::ModelExecute(V::RefusedByKind)
    } else if matches!(top, "tune" | "distill" | "prune") {
        C::ModelExecute(V::PlannerOnly)
    } else if in_list(INSPECT_VERBS, top) {
        C::ModelInspect
    } else if in_list(NO_MODEL_VERBS, top) {
        C::NoModel
    } else {
        panic!("unclassified non-foreign apr surface verb: {top}");
    };
    (class, resident)
}

#[cfg(test)]
#[path = "invocation_classify_tests.rs"]
mod tests;
