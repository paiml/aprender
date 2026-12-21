// PMAT-1098 — `apr parity` refuses, BEFORE any forward pass, the architectures
// its dense CPU-vs-GPU loop cannot route.
//
// Included from parity.rs.
//
// The 0.68.0 T-2 pre-publish dogfood (release commit 27f070324) read three C14
// rows as MODEL defects:
//
//   FAIL qwen3-coder-30b: … matmul weight has EMPTY data buffer (qtype=0)
//   FAIL qwen3-30b:       … same
//   FAIL qwen3.5-0.8b:    … Architecture 'qwen35' uses SSM/Gated Delta Net layers
//
// None of the three is a model defect. `apr parity` builds an
// `OwnedQuantizedModel::from_mapped` and drives `forward_single_with_cache`
// (CPU) against `forward_gpu_resident` (GPU) — the DENSE loop:
//
//   * For a MoE GGUF, `from_gguf_for_moe` deliberately leaves the dense FFN
//     tensor refs as 0-byte F32 placeholders, because `run`/`serve` route MoE
//     through `run_qwen3_moe_generate`. The dense loop reads the placeholder,
//     so "EMPTY data buffer" is the TOOL describing its own wrong turn. Real
//     MoE parity support is #3367 (`apr chat` had the identical defect,
//     #3368).
//   * For Qwen3.5 (Gated DeltaNet + gated full attention), no GPU forward
//     existed at all when this was written (#3090), so GPU==CPU was
//     unmeasurable BY CONSTRUCTION — no run of this command could produce a
//     number. #3477 (operator ruling 2026-09-19) built that GPU forward
//     (`Qwen35CudaModel`), so the ONE spelling the runtime dispatches is now
//     measured; the undispatched spellings still reach no forward and are
//     still refused.
//
// A tool that cannot measure something must say so. Falling through to the
// dense loop produced a red row that named the MODEL, which is the exact class
// `scripts/dogfood.sh`'s C14 comment warns about; the refusal below names the
// TOOL and carries the issue that will lift it.

// Every item here is `#[allow(dead_code)]`: the only NON-test caller is the
// `#[cfg(feature = "cuda")]` arm of `parity::run`, so a build without `cuda`
// (the default `cargo clippy -p apr-cli --lib`) sees the predicate used by the
// case table alone. The refusal is deliberately NOT cuda-gated itself — it must
// stay testable in the ordinary `cargo nextest run -p apr-cli --lib` a
// non-GPU host runs.

/// Exit code for an architecture refusal: `CliError::NotImplemented` → **12**.
///
/// Distinct from every other code `apr parity` can emit — 3 (`FileNotFound`),
/// 5 (`ValidationFailed`, a disproven parity), 8 (`InferenceFailed`, a forward
/// that actually ran and died), 9 (`FeatureDisabled`, a non-cuda build). That
/// distinctness is what lets `scripts/check_model_parity.sh` classify a refusal
/// as `UNMEASURED-TOOL` without laundering a genuine crash as one, and it is
/// asserted in the case table rather than assumed.
///
/// `NotImplemented` is the honest variant: parity for this architecture is an
/// advertised capability whose implementation does not exist yet (#2407's rule
/// — a stub must fail, not print something and exit 0).
#[cfg(feature = "inference")]
#[allow(dead_code)]
pub(crate) const PARITY_REFUSED_EXIT: u8 = 12;

/// One architecture `apr parity` will not measure, and why.
#[cfg(feature = "inference")]
#[allow(dead_code)]
pub(crate) struct ParityRefusal {
    /// The architecture as this refusal names it: the canonical key from
    /// `realizar`'s normalizer where that key is itself the refused one
    /// (`qwen3moe` → `qwen3_moe`), and otherwise the RAW GGUF tag.
    ///
    /// `tensor_names::normalize_architecture` folds `qwen35` → `qwen3` and
    /// `qwen3_5moe` → `llama`, both DENSE architectures that parity runs
    /// happily. A refusal that printed `architecture=qwen3` would send the
    /// reader to the wrong code, so the normalizer is never allowed to rename a
    /// refusal into an architecture that is not refused.
    pub(crate) architecture: String,
    /// Why parity cannot measure it.
    ///
    /// Owned, not `&'static str`: #3477's quant refusal names the offending
    /// tensor and its GGML type, which only the file knows. A refusal that
    /// could not quote the file would send the reader looking for a tensor the
    /// line did not name.
    pub(crate) reason: String,
    /// The issue that will lift the refusal.
    pub(crate) issue: &'static str,
    /// #3685: the GGML quant type the CUDA capability gate refused, when that is the
    /// reason. `Some` switches [`Self::line`] to the `quant=… reason=…` form.
    pub(crate) quant: Option<String>,
}

#[cfg(feature = "inference")]
#[allow(dead_code)]
impl ParityRefusal {
    /// The single stderr line. `scripts/check_model_parity.sh` greps the
    /// `parity: REFUSED architecture=` prefix; both case tables pin the shape.
    pub(crate) fn line(&self) -> String {
        match &self.quant {
            Some(quant) => format!(
                "parity: REFUSED architecture={} quant={} reason={}",
                self.architecture, quant, self.reason
            ),
            None => format!(
                "parity: REFUSED architecture={} — {} ({})",
                self.architecture, self.reason, self.issue
            ),
        }
    }

    /// `--json` form. Deliberately carries NO `metrics`/`parity` key: a refusal
    /// is not a parity result, and the C14 judge must not read it as one.
    pub(crate) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "refused": {
                "architecture": self.architecture,
                "quant": self.quant,
                "reason": self.reason,
                "issue": self.issue,
            }
        })
    }

    /// The error carrying [`PARITY_REFUSED_EXIT`].
    pub(crate) fn into_error(self) -> CliError {
        CliError::NotImplemented(self.line())
    }
}

/// The refusal predicate: `Some(_)` iff the dense parity loop would compute
/// something other than this model's forward pass.
///
/// Takes the raw `general.architecture` string and the tensor NAMES — both
/// readable from the GGUF header (`MappedGGUFModel`), so the refusal happens
/// before any weight is materialized, which is what keeps an 18 GB MoE from
/// being loaded only to be refused.
///
/// Both arms delegate to `realizar`'s existing single sources of truth rather
/// than re-deriving them here:
///   * `ArchConstraints::from_architecture(..).is_moe` — the same flag that
///     gates `CudaExecutor::build_indexed_weights` off the dense FFN tensor
///     names, and which matches the raw (`qwen3moe`) as well as the canonical
///     (`qwen3_moe`) spelling.
///   * `unsupported_architecture_reason(..)` — the predicate `apr check` and
///     `apr ptx-map` already share so they cannot drift (GH-704 / #2399).
///
/// The hybrid arm additionally matches the architecture TAG, because a
/// header-only read must refuse even if the tensor scan is inconclusive; the
/// spelling set is the one `ArchConstraints` uses
/// (`crates/aprender-serve/src/gguf/arch_constraints_fallback.rs`) MINUS the
/// one spelling the runtime actually dispatches, which #3477 admits.
#[cfg(feature = "inference")]
#[allow(dead_code)]
pub(crate) fn parity_refusal_for<'n>(
    architecture: &str,
    tensor_names: impl IntoIterator<Item = &'n str>,
) -> Option<ParityRefusal> {
    use realizar::gguf::{unsupported_architecture_reason, ArchConstraints};

    // #8079: Qwen4 (`qwen4exp`) has both CPU (`Qwen4CpuRunner::open_32k`) and
    // CUDA (`Qwen4CpuRunner::open_32k_cuda`) forwards, so parity measures it.
    if is_qwen4_parity_arch(architecture) {
        return None;
    }

    // #3714 R2: the spellings the runtime dispatches to the routed-expert
    // forward have BOTH forwards — CPU (#3367) and CUDA (`Qwen3MoeCudaModel`,
    // #3714) — so parity measures them (the MoE arm) and must stop refusing
    // them. `moe_forward_handles` is realizar's own dispatch predicate, the
    // same one `apr run` and `apr qa` ask. Every OTHER spelling `is_moe`
    // matches reaches no MoE forward and keeps the refusal below.
    if realizar::gguf::moe_forward_handles(architecture) {
        return None;
    }

    if ArchConstraints::from_architecture(architecture).is_moe {
        // `normalize_architecture` is not total over the MoE spellings
        // `ArchConstraints` accepts (`qwen3_5moe` hits its `_ => "llama"`
        // arm), so the canonical key is used only when it IS the MoE key;
        // otherwise the refusal reports the raw tag. A refusal must never
        // name a dense architecture.
        let canonical = realizar::tensor_names::normalize_architecture(architecture);
        return Some(ParityRefusal {
            architecture: if canonical == "qwen3_moe" {
                canonical.to_string()
            } else {
                architecture.to_string()
            },
            reason: "the dense parity loop would read the MoE placeholder tensors; \
                     run/serve route this architecture through the MoE forward and parity does not yet"
                .to_string(),
            issue: "#3367",
            quant: None,
        });
    }

    // #3477 (operator ruling 2026-09-19): the architecture the runtime
    // dispatches to the hybrid forward now HAS a GPU forward
    // (`Qwen35CudaModel`, #3090) as well as the CPU one (#3091), so parity can
    // compare the two and must stop refusing it. `hybrid_forward_handles` is
    // realizar's own dispatch predicate — the same one `apr qa` and
    // `apr ptx-map` ask — so this cannot drift from what `apr run` does.
    if realizar::gguf::hybrid_forward_handles(architecture) {
        return None;
    }

    let hybrid_tag = matches!(
        architecture.to_ascii_lowercase().as_str(),
        "qwen3_5" | "qwen3.5" | "qwen35"
    );
    if hybrid_tag || unsupported_architecture_reason(architecture, tensor_names).is_some() {
        return Some(ParityRefusal {
            architecture: architecture.to_string(),
            reason: "the GPU forward for this architecture is not implemented; \
                     GPU=CPU cannot be measured"
                .to_string(),
            issue: "#3090",
            quant: None,
        });
    }

    None
}

/// #3685: the refusal for a CUDA init that the capability gate (PMAT-785) turned down.
///
/// `apr parity` used to map EVERY `OwnedQuantizedModelCuda::new` error to
/// `ValidationFailed`, exit 5, "parity disproven". For a model whose quant type has no
/// verified GPU GEMV kernel (F16, Q5_1, the IQ family, …) nothing was compared: the GPU
/// side was refused before a single logit. So C14 read a TOOL limit as a MODEL defect.
/// A `CapabilityMismatch` is now a refusal (exit 12). Any other init error, such as an
/// OOM, is not a refusal, and keeps its old mapping.
///
/// `unsupported_qtype` is the type `OwnedQuantizedModel::first_gpu_unsupported_quant`
/// named before the model was handed to CUDA, or `None` if the gate refused for another
/// reason (a missing op, not a quant type).
#[cfg(feature = "inference")]
#[allow(dead_code)]
pub(crate) fn capability_refusal(
    architecture: &str,
    unsupported_qtype: Option<u32>,
    error: &realizar::error::RealizarError,
) -> Option<ParityRefusal> {
    if !matches!(error, realizar::error::RealizarError::CapabilityMismatch { .. }) {
        return None;
    }
    let quant = unsupported_qtype.map(|q| {
        realizar::api::gguf_qtype_name(q).map_or_else(|| format!("ggml type {q}"), str::to_string)
    });
    Some(ParityRefusal {
        architecture: architecture.to_string(),
        reason: error.to_string(),
        issue: "PMAT-785",
        quant,
    })
}

/// #3685: the error `apr parity` returns for a failed CUDA init. This is the decision
/// itself, CUDA-free so the case table can reach it; the `cuda` arm of `parity::run` only
/// calls it.
///
/// A capability refusal prints its ONE stderr line (plus the `--json` refusal object) and
/// becomes exit 12. Anything else stays `ValidationFailed`, exactly as before.
#[cfg(feature = "inference")]
#[allow(dead_code)]
pub(crate) fn cuda_init_error(
    architecture: &str,
    unsupported_qtype: Option<u32>,
    error: realizar::error::RealizarError,
    json: bool,
) -> CliError {
    match capability_refusal(architecture, unsupported_qtype, &error) {
        Some(refusal) => {
            eprintln!("{}", refusal.line());
            if json {
                println!("{}", serde_json::to_string_pretty(&refusal.json()).unwrap_or_default());
            }
            refusal.into_error()
        },
        None => CliError::ValidationFailed(format!("CUDA init failed: {error}")),
    }
}
