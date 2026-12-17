/// Check if model is GGUF format (for Ollama parity gate).
fn is_gguf_format(path: &Path) -> bool {
    #[cfg(feature = "inference")]
    {
        use realizar::format::{detect_format, ModelFormat};
        // #3750: the 8-byte magic, never the whole model
        let magic = super::model_header::read_prefix(path, 8)
            .ok()
            .filter(|b| b.len() >= 8);
        magic.and_then(|m| detect_format(&m).ok()) == Some(ModelFormat::Gguf)
    }
    #[cfg(not(feature = "inference"))]
    {
        let _ = path;
        false
    }
}

/// Skip reason for a gate that needs the GPU on an architecture the GPU declined.
///
/// #3477: the `(#3090)` citation is gone. #3090 is the Gated DeltaNet GPU
/// forward, which now EXISTS — citing it as the reason a GPU gate skipped
/// survived as a stale claim long after the refusal it named was lifted. This
/// arm is reached only when `is_cpu_only_architecture` finds a real (CPU runs,
/// GPU declines) pair, so it must speak for that pair and nothing else.
const GPU_DECLINED_SKIP: &str =
    "The GPU backend declined this architecture; the CPU forward carries the report";

/// Skip reason for a gate built on the dense GGUF loader
/// (`OwnedQuantizedModel::from_mapped`), which refuses Gated DeltaNet.
///
/// #3477: this string used to end "GPU declined (#3090)", which is now FALSE —
/// the hybrid has a GPU forward and the Golden Output and Throughput gates above
/// are measured on it. The reason a dense-loader gate still cannot run is the
/// loader, on BOTH rungs; saying anything about the GPU's capability here is the
/// withdrawn claim this ticket exists to delete.
const DENSE_LOADER_SKIP: &str =
    "Dense-loader gate: Gated DeltaNet runs on the CPU (#3091) and the GPU (#3090), but this \
     gate measures through OwnedQuantizedModel::from_mapped, which has no hybrid path";

/// Skip decision for a GPU-dependent gate (GPU speedup, PTX parity, GPU state
/// isolation).
///
/// #3477: on a CPU-only architecture these gates skip with the reason the GPU
/// declined, instead of the old "Skipped due to capability match failure" that
/// followed a FAILED Gate 0. A reasoned skip does not taint the report; the
/// FAIL did, and `apr qa` exited 5 on a model `apr run` serves correctly.
fn gpu_gate_skip(cpu_only: bool, skip: bool, reason: &'static str) -> (bool, &'static str) {
    if cpu_only {
        (true, GPU_DECLINED_SKIP)
    } else {
        (skip, reason)
    }
}

/// Skip decision for a gate that builds the model through the dense GGUF loader
/// (Ollama parity measures our side with it; cross-format parity compares it
/// against SafeTensors). That loader is exactly what raised the
/// "NEITHER the CPU nor the GPU backend implements ..." abort.
fn dense_gate_skip(cpu_only: bool, skip: bool, reason: &'static str) -> (bool, &'static str) {
    if cpu_only {
        (true, DENSE_LOADER_SKIP)
    } else {
        (skip, reason)
    }
}

/// Skip reason for a GPU gate whose measurement is taken through the dense
/// `OwnedQuantizedModelCuda`, which has no hybrid path.
///
/// #3477: NOT "the GPU declined" — the GPU runs this architecture (#3090) and
/// the Golden Output gate above judges its output. What is missing is this
/// gate's own instrument.
const HYBRID_DENSE_GPU_SKIP: &str =
    "Gated DeltaNet runs on the GPU (#3090), but this gate measures through the dense \
     OwnedQuantizedModelCuda, which has no hybrid path";

/// Skip reason for a gate measured through the dense `OwnedQuantizedModel` /
/// `OwnedQuantizedModelCuda` on a Qwen3-MoE file (#3714).
///
/// Not "the GPU declined": the routed-expert forward runs on CUDA (#3714) and
/// on the CPU (#3367), and the Golden Output gate judges it through the runtime
/// entry point. What this gate lacks is its own instrument: the dense loader
/// fills the MoE layers' FFN with a placeholder its forward cannot read.
const MOE_DENSE_SKIP: &str =
    "Dense-loader gate: qwen3moe runs through the routed-expert forward (CUDA #3714, CPU \
     #3367), but this gate measures through the dense OwnedQuantizedModel, whose FFN is the \
     MoE placeholder";

/// Skip decision for a dense-instrument gate on a Qwen3-MoE file.
fn moe_gate_skip(moe: bool, skip: bool, reason: &'static str) -> (bool, &'static str) {
    if moe {
        (true, MOE_DENSE_SKIP)
    } else {
        (skip, reason)
    }
}

/// Skip decision for a GPU gate on a hybrid file.
fn hybrid_gpu_gate_skip(hybrid: bool, skip: bool, reason: &'static str) -> (bool, &'static str) {
    if hybrid {
        (true, HYBRID_DENSE_GPU_SKIP)
    } else {
        (skip, reason)
    }
}

/// Golden output for this architecture: a file the dense loader refuses goes
/// through the runtime entry point — which since #3477 serves `qwen35` on the
/// GPU (#3090) when one is present, so this gate judges the GPU's output.
fn golden_gate_for(
    cpu_only: bool,
    hybrid: bool,
    path: &Path,
    config: &QaConfig,
) -> Result<GateResult> {
    #[cfg(feature = "inference")]
    if super::qwen4_run::is_qwen4_gguf_path(path) {
        return golden_output_qwen4_cpu(path, config, Instant::now());
    }
    if cpu_only || hybrid {
        run_golden_output_gate_runtime(path, config, cpu_only)
    } else {
        run_golden_output_gate(path, config)
    }
}

/// Throughput for this architecture, same split as `golden_gate_for`.
fn throughput_gate_for(
    cpu_only: bool,
    hybrid: bool,
    path: &Path,
    config: &QaConfig,
) -> Result<GateResult> {
    if cpu_only || hybrid {
        run_throughput_gate_runtime(path, config)
    } else {
        run_throughput_gate(path, config)
    }
}

/// Skip decision for the cross-format parity gate.
///
/// It loads the GGUF side with the dense loader, so a CPU-only architecture
/// skips for the same reason the Ollama parity gate does. An embedding model
/// (APR-EMBED-001 EG-5) and a MoE model skip by kind.
fn format_parity_skip(
    capability_match_failed: bool,
    (embedding, moe, cpu_only): (bool, bool, bool),
    config: &QaConfig,
) -> (bool, &str) {
    if capability_match_failed {
        return (true, "Skipped due to capability match failure");
    }
    if embedding {
        return (true, EMBEDDING_KIND_SKIP);
    }
    if moe {
        return (true, MOE_DENSE_SKIP);
    }
    if cpu_only {
        return (true, DENSE_LOADER_SKIP);
    }
    format_parity_skip_status(config)
}

fn run_qa(path: &Path, config: &QaConfig) -> Result<QaReport> {
    let start = Instant::now();
    let mut gates = Vec::new();

    if !config.json {
        output::header("APR Quality Assurance");
        let config_pairs = vec![
            ("Model", path.display().to_string()),
            // Report the threshold the gate will actually apply. The banner
            // used to print the raw `--assert-tps` value while the gate ran
            // against a tenth of it, so the header contradicted the gate
            // directly beneath it ("Min TPS 100 tok/s" over
            // "FAIL Throughput 4.5 tok/s < 10 tok/s threshold").
            (
                "Min TPS",
                match config.min_tps {
                    Some(asserted) => format!("{asserted:.0} tok/s (--assert-tps)"),
                    None => "10 tok/s (GGUF default)".to_string(),
                },
            ),
            ("Min Speedup", format!("{:.1}x Ollama", config.min_speedup)),
        ];
        println!("{}", output::kv_table(&config_pairs));
    }

    // GH-280: Gate 0 — Capability match (earliest gate)
    dispatch_gate(
        &mut gates,
        config.json,
        config.skip_capability,
        "capability_match",
        "Skipped by --skip-capability",
        || super::qa_capability::run_capability_gate(path, config),
    )?;
    dispatch_gate(
        &mut gates,
        config.json,
        config.skip_contract,
        "tensor_contract",
        "Skipped by --skip-contract",
        || run_tensor_contract_gate(path, config),
    )?;
    dispatch_gate(
        &mut gates,
        config.json,
        config.skip_metadata,
        "metadata_plausibility",
        "Skipped by --skip-metadata",
        || run_metadata_plausibility_gate(path, config),
    )?;
    // F-CLASS-004: Classifier head shape gate (opt-in via --assert-classifier-head)
    dispatch_gate(
        &mut gates,
        config.json,
        !config.assert_classifier_head,
        "classifier_head",
        "Not requested (use --assert-classifier-head)",
        || run_classifier_head_gate(path, config),
    )?;
    let capability_match_failed = gates
        .iter()
        .find(|g| g.name == "capability_match")
        // #3965: a skipped gate is not a FAILED one, now that skips are passed:false.
        .map_or(false, |g| !g.passed && !g.skipped);

    // #3477: an architecture the GPU declines (#3090) but the CPU forward runs
    // (qwen35, #3091) certifies on the CPU rung — the CPU gates run for real and
    // only the GPU/dense-loader gates skip, each with its own reason.
    let cpu_only = super::qa_capability::cpu_only_architecture(path);
    // #3477: and independently of which backend runs it — the dense loader has
    // no hybrid path, so every gate built on it skips with that reason.
    let hybrid = super::qa_capability::hybrid_loader_architecture(path);
    // #3714: a Qwen3-MoE file loads through the dense loader but only the
    // routed-expert forward can run it — the golden and throughput gates go
    // through the runtime entry point, and dense-instrument gates skip.
    let moe = super::qa_capability::moe_loader_architecture(path);

    // APR-EMBED-001 EG-5: an embedding model generates no text, so golden_embedding judges it
    // and every token-stream gate skips by kind.
    let embedding = super::model_kind_gate::is_embedding_path(path);

    let get_skip = |skip: bool, reason: &'static str| -> (bool, &'static str) {
        if capability_match_failed {
            (true, "Skipped due to capability match failure")
        } else {
            (skip, reason)
        }
    };

    // The CPU gates run for real on a CPU-only architecture — through the same
    // entry point `apr run` uses, because the dense loader refuses the model.
    let (s, r) = get_skip(config.skip_golden, "Skipped by --skip-golden");
    let (s, r) = embedding_gate_skip(embedding, s, r);
    dispatch_gate(&mut gates, config.json, s, "golden_output", r, || {
        golden_gate_for(cpu_only, hybrid || moe, path, config)
    })?;

    let (s, r) = get_skip(config.skip_golden, "Skipped by --skip-golden");
    let (s, r) = golden_embedding_skip(embedding, s, r);
    dispatch_gate(&mut gates, config.json, s, "golden_embedding", r, || {
        run_golden_embedding_gate(path, config)
    })?;

    let (s, r) = get_skip(config.skip_throughput, "Skipped by --skip-throughput");
    let (s, r) = embedding_gate_skip(embedding, s, r);
    dispatch_gate(&mut gates, config.json, s, "throughput", r, || {
        throughput_gate_for(cpu_only, hybrid || moe, path, config)
    })?;

    let is_ollama_fmt = is_gguf_format(path);
    let orig_skip_ollama = config.skip_ollama || !is_ollama_fmt;
    let orig_reason_ollama = if !is_ollama_fmt {
        "Non-GGUF format (F32/F16 lacks fused kernels for Ollama parity)"
    } else {
        "Skipped by --skip-ollama"
    };
    let (s, r) = get_skip(orig_skip_ollama, orig_reason_ollama);
    // #5254: against ollama on THIS file, the runtime entry point measures the
    // hybrid and MoE models the dense loader refuses. Against the size-matched
    // qwen2.5-coder tag they stay skipped: that tag is a different model.
    let runtime = config.ollama_from_file && (cpu_only || hybrid || moe);
    let (s, r) = if config.ollama_from_file {
        (s, r)
    } else {
        let (s, r) = dense_gate_skip(cpu_only || hybrid, s, r);
        moe_gate_skip(moe, s, r)
    };
    // An embedding file has no generation to compare on either route.
    let (s, r) = embedding_gate_skip(embedding, s, r);
    dispatch_gate(&mut gates, config.json, s, "ollama_parity", r, || {
        run_ollama_parity_gate(path, config, runtime)
    })?;

    let (s, r) = get_skip(config.skip_gpu_speedup, "Skipped by --skip-gpu-speedup");
    let (s, r) = gpu_gate_skip(cpu_only, s, r);
    let (s, r) = hybrid_gpu_gate_skip(hybrid, s, r);
    let (s, r) = moe_gate_skip(moe, s, r);
    let (s, r) = embedding_gate_skip(embedding, s, r);
    dispatch_gate(&mut gates, config.json, s, "gpu_speedup", r, || {
        run_gpu_speedup_gate(path, config)
    })?;

    // get_skip expects &'static str, but the format-parity reason is &str, so
    // the decision lives in its own function.
    let (s, r) = format_parity_skip(
        capability_match_failed,
        (embedding, moe, cpu_only || hybrid),
        config,
    );
    dispatch_gate(&mut gates, config.json, s, "format_parity", r, || {
        run_format_parity_gate(path, config)
    })?;

    // PTX parity reads the GGUF config only — no dense loader, so the hybrid
    // runs it for real (#3477).
    let (s, r) = get_skip(config.skip_ptx_parity, "Skipped by --skip-ptx-parity");
    let (s, r) = gpu_gate_skip(cpu_only, s, r);
    let (s, r) = embedding_gate_skip(embedding, s, r);
    dispatch_gate(&mut gates, config.json, s, "ptx_parity", r, || {
        run_ptx_parity_gate(path, config)
    })?;

    let (s, r) = get_skip(config.skip_gpu_state, "Skipped by --skip-gpu-state");
    let (s, r) = gpu_gate_skip(cpu_only, s, r);
    let (s, r) = hybrid_gpu_gate_skip(hybrid, s, r);
    let (s, r) = moe_gate_skip(moe, s, r);
    let (s, r) = embedding_gate_skip(embedding, s, r);
    dispatch_gate(&mut gates, config.json, s, "gpu_state_isolation", r, || {
        run_gpu_state_isolation_gate(path, config)
    })?;

    // Gate 9: Performance regression detection (auto-discovers previous report)
    dispatch_regression_gate(path, &mut gates, config)?;

    let report = finalize_qa_report(path, &start, gates, config)?;

    // P0-QA-001: Save report to cache for future regression comparison
    save_qa_report_to_cache(path, &report);

    Ok(report)
}

/// Determine skip status for format parity gate.
/// P0-QA-001: Gates must never silently skip. Only explicit --skip flags skip.
fn format_parity_skip_status(config: &QaConfig) -> (bool, &str) {
    if config.skip_format_parity {
        (true, "Skipped by --skip-format-parity")
    } else {
        (false, "")
    }
}

/// P0-QA-001: Auto-discover previous QA report for regression comparison.
///
/// Reports are saved to `~/.cache/apr/qa-reports/{model-basename}.json` after each run.
/// On subsequent runs, the previous report is auto-loaded for comparison.
fn auto_discover_previous_report(model_path: &Path) -> Option<std::path::PathBuf> {
    let cache_dir = dirs::home_dir()?.join(".cache/apr/qa-reports");
    let basename = model_path.file_stem()?.to_str()?;
    let report_path = cache_dir.join(format!("{basename}.json"));
    if report_path.exists() {
        Some(report_path)
    } else {
        None
    }
}

/// Save QA report to cache for future regression comparison.
fn save_qa_report_to_cache(model_path: &Path, report: &QaReport) {
    let Some(home) = dirs::home_dir() else {
        return;
    };
    let cache_dir = home.join(".cache/apr/qa-reports");
    if std::fs::create_dir_all(&cache_dir).is_err() {
        return;
    }
    let Some(basename) = model_path.file_stem().and_then(|s| s.to_str()) else {
        return;
    };
    let report_path = cache_dir.join(format!("{basename}.json"));
    if let Ok(json) = serde_json::to_string_pretty(report) {
        let _ = std::fs::write(&report_path, json);
    }
}

/// Run the performance regression gate (needs read access to existing gates).
/// P0-QA-001: Never skip — auto-discover previous report or establish baseline.
fn dispatch_regression_gate(
    model_path: &Path,
    gates: &mut Vec<GateResult>,
    config: &QaConfig,
) -> Result<()> {
    let regression_result = if let Some(ref _prev) = config.previous_report {
        run_performance_regression_gate(gates, config)?
    } else {
        // Auto-discover previous report from cache
        match auto_discover_previous_report(model_path) {
            Some(prev_path) => {
                if !config.json {
                    println!(
                        "  {} Auto-discovered previous report: {}",
                        "INFO".cyan(),
                        prev_path.display()
                    );
                }
                let auto_config = QaConfig {
                    previous_report: Some(prev_path),
                    ..config.clone()
                };
                run_performance_regression_gate(gates, &auto_config)?
            }
            None => {
                // First run — establish baseline (PASS, not skip)
                GateResult::passed(
                    "performance_regression",
                    "First run — baseline established (saved for future comparison)",
                    Some(0.0),
                    Some(config.regression_threshold),
                    Duration::from_millis(0),
                )
            }
        }
    };
    if !config.json {
        print_gate_result(&regression_result);
    }
    gates.push(regression_result);
    Ok(())
}

/// Finalize the QA report: count gates, check thresholds, print summary.
fn finalize_qa_report(
    path: &Path,
    start: &Instant,
    gates: Vec<GateResult>,
    config: &QaConfig,
) -> Result<QaReport> {
    let total_duration = start.elapsed();
    let gates_executed = gates.iter().filter(|g| !g.skipped).count();
    let gates_skipped = gates.iter().filter(|g| g.skipped).count();

    warn_excessive_skips(config.json, gates_executed, gates_skipped);

    // #3965: the pipeline must emit exactly the registry, or the report says so.
    let mut gates = gates;
    if let Some(why) = gate_registry_mismatch(&gates) {
        gates.push(GateResult::failed(
            "gate_registry",
            &why,
            None,
            None,
            std::time::Duration::ZERO,
        ));
    }
    let mut passed = gates_pass(&gates);
    if !check_min_executed(config, gates_executed, &mut passed) && !config.json {
        println!(
            "  {} Only {} gates executed, minimum required: {}",
            "FAIL".red().bold(),
            gates_executed,
            config.min_executed.unwrap_or(0),
        );
    }

    let summary = build_qa_summary(&gates, passed, gates_executed, gates_skipped, config);
    if !config.json {
        print_qa_summary(&gates, passed, total_duration);
    }

    Ok(QaReport {
        model: path.display().to_string(),
        passed,
        gates,
        gates_executed,
        gates_skipped,
        gates_registered: QA_GATES.iter().map(|g| (*g).to_string()).collect(),
        total_duration_ms: total_duration.as_millis() as u64,
        timestamp: chrono::Utc::now().to_rfc3339(),
        summary,
        system_info: Some(SystemInfo::capture()),
    })
}

/// JIDOKA: Warn when >50% gates are skipped.
fn warn_excessive_skips(json: bool, executed: usize, skipped: usize) {
    if !json && skipped > executed {
        println!(
            "  {} {} of {} gates SKIPPED — QA not rigorous",
            "WARN".yellow().bold(),
            skipped,
            skipped + executed
        );
    }
}

/// Check --min-executed constraint. Returns true if constraint is satisfied.
fn check_min_executed(config: &QaConfig, gates_executed: usize, passed: &mut bool) -> bool {
    let Some(min) = config.min_executed else {
        return true;
    };
    if gates_executed >= min {
        return true;
    }
    *passed = false;
    false
}

/// Build the QA summary message.
fn build_qa_summary(
    gates: &[GateResult],
    passed: bool,
    gates_executed: usize,
    gates_skipped: usize,
    config: &QaConfig,
) -> String {
    if passed {
        return format!(
            "All QA gates passed ({} executed, {} skipped)",
            gates_executed, gates_skipped
        );
    }

    let names: Vec<_> = gates
        .iter()
        .filter(|g| !g.passed && !g.skipped)
        .map(|g| g.name.as_str())
        .collect();

    if names.is_empty() {
        format!(
            "Insufficient gate execution: {} < {} minimum",
            gates_executed,
            config.min_executed.unwrap_or(0)
        )
    } else {
        format!("Failed gates: {}", names.join(", "))
    }
}

/// Gate 0: Tensor Contract Validation (PMAT-235)
///
/// Validates model tensors against the PMAT-235 data quality contract BEFORE
/// running any inference. This catches bad models early (density, NaN/Inf,
/// degenerate distributions) without expensive forward passes.
///
/// Toyota Way: Jidoka - Stop the line before producing defective output.
/// Poka-Yoke: Invalid tensor data is rejected before it can cause garbage inference.
fn run_tensor_contract_gate(path: &Path, config: &QaConfig) -> Result<GateResult> {
    let start = Instant::now();

    if !config.json && config.verbose {
        println!(
            "{}",
            "Running tensor contract validation (PMAT-235)...".yellow()
        );
    }

    let rosetta = aprender::format::rosetta::RosettaStone::new();
    let report = match rosetta.validate(path) {
        Ok(r) => r,
        Err(e) => {
            let duration = start.elapsed();
            return Ok(GateResult::failed(
                "tensor_contract",
                &format!("Failed to validate: {e}"),
                None,
                None,
                duration,
            ));
        }
    };

    let duration = start.elapsed();

    // Collect all contract violations (F-DATA-QUALITY-* rules)
    let contract_failures: Vec<String> = report
        .tensors
        .iter()
        .flat_map(|t| t.failures.iter().map(|f| format!("{}: {}", t.name, f)))
        .collect();

    if contract_failures.is_empty() {
        Ok(GateResult::passed(
            "tensor_contract",
            &format!(
                "{} tensors passed all PMAT-235 contract gates",
                report.tensor_count
            ),
            Some(report.tensor_count as f64),
            Some(0.0),
            duration,
        ))
    } else {
        let summary = if contract_failures.len() <= 3 {
            contract_failures.join("; ")
        } else {
            format!(
                "{}; ... and {} more",
                contract_failures[..3].join("; "),
                contract_failures.len() - 3
            )
        };
        Ok(GateResult::failed(
            "tensor_contract",
            &format!(
                "{} contract violations in {} tensors: {}",
                contract_failures.len(),
                report.failed_tensor_count,
                summary
            ),
            Some(contract_failures.len() as f64),
            Some(0.0),
            duration,
        ))
    }
}

/// F-CLASS-004: Validate classifier head tensor presence and shape.
///
/// A fine-tuned classification model should have a `score.weight` or
/// `classifier.weight` tensor with shape [num_classes, hidden_size].
/// This gate validates that the shape matches the contract:
///   weights.len() == hidden_size * num_classes, num_classes >= 2
fn run_classifier_head_gate(path: &Path, config: &QaConfig) -> Result<GateResult> {
    let start = Instant::now();

    if !config.json && config.verbose {
        println!(
            "{}",
            "Running classifier head validation (F-CLASS-004)...".yellow()
        );
    }

    let rosetta = aprender::format::rosetta::RosettaStone::new();
    let report = match rosetta.inspect(path) {
        Ok(r) => r,
        Err(e) => {
            let duration = start.elapsed();
            return Ok(GateResult::failed(
                "classifier_head",
                &format!("Failed to inspect model: {e}"),
                None,
                None,
                duration,
            ));
        }
    };

    // Look for classifier head tensor patterns
    let classifier_patterns = [
        "score.weight",
        "classifier.weight",
        "classification_head.weight",
    ];
    let classifier_tensor = report.tensors.iter().find(|t| {
        let name_lower = t.name.to_lowercase();
        classifier_patterns.iter().any(|p| name_lower.contains(p))
    });

    let duration = start.elapsed();

    match classifier_tensor {
        Some(tensor) => {
            // Validate shape: must be 2D [num_classes, hidden_size]
            if tensor.shape.len() != 2 {
                return Ok(GateResult::failed(
                    "classifier_head",
                    &format!(
                        "Classifier head '{}' has {}D shape {:?}, expected 2D [num_classes, hidden_size]",
                        tensor.name,
                        tensor.shape.len(),
                        tensor.shape
                    ),
                    None,
                    None,
                    duration,
                ));
            }

            let num_classes = tensor.shape[0];
            if num_classes < 2 {
                return Ok(GateResult::failed(
                    "classifier_head",
                    &format!(
                        "Classifier head '{}' has num_classes={}, minimum is 2",
                        tensor.name, num_classes
                    ),
                    Some(num_classes as f64),
                    Some(2.0),
                    duration,
                ));
            }

            Ok(GateResult::passed(
                "classifier_head",
                &format!(
                    "Classifier head '{}' shape {:?} (num_classes={}, hidden_size={})",
                    tensor.name, tensor.shape, tensor.shape[0], tensor.shape[1]
                ),
                Some(num_classes as f64),
                Some(2.0),
                duration,
            ))
        }
        None => Ok(GateResult::failed(
            "classifier_head",
            "No classifier head tensor found (expected score.weight or classifier.weight)",
            None,
            None,
            duration,
        )),
    }
}
