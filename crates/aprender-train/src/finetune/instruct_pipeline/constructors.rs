//! InstructPipeline constructors: `new`, `from_pretrained`, `from_apr`,
//! `build_lora_layers`, `inject_adapter_weights`.

#[allow(clippy::wildcard_imports)]
use super::*;
use provable_contracts_macros::{ensures, requires};

fn check_instruct_lora_targets(c: &TransformerConfig, ic: &InstructConfig) -> crate::Result<()> {
    LoraModule::check_supported(&ic.lora_target_modules)?;
    let n: Vec<String> = ic.lora_target_modules.iter().map(|m| m.name().into()).collect();
    crate::lora::LoRAConfig::validate_for(&n, c).map(|_| ())
}
impl InstructPipeline {
    /// Create a new pipeline with random weights.
    ///
    /// # Errors
    /// Refuses `lora_target_modules` other than the default q and v (see
    /// `LoraModule::check_supported`).
    pub fn new(
        model_config: &TransformerConfig,
        instruct_config: InstructConfig,
    ) -> crate::Result<Self> {
        check_instruct_lora_targets(model_config, &instruct_config)?;
        let model = Transformer::new(model_config);
        let mut lora_layers = Self::build_lora_layers(&model, model_config, &instruct_config);

        for lora in &mut lora_layers {
            for param in lora.trainable_params() {
                param.set_requires_grad(true);
            }
        }

        let optimizer = AdamW::default_params(instruct_config.learning_rate);

        #[allow(unused_mut)]
        let mut pipeline = Self {
            base_storage: BaseWeightStorage::cpu(model),
            lora_layers,
            config: instruct_config,
            optimizer,
            tokenizer: None,
            model_dir: None,
            profiler: StepProfiler::disabled(),
            #[cfg(feature = "cuda")]
            cuda_trainer: None,
            #[cfg(feature = "cuda")]
            cuda_blocks: None,
            #[cfg(feature = "cuda")]
            shared_scratch: None,
            #[cfg(feature = "cuda")]
            cuda_nan_count: 0,
            #[cfg(feature = "cuda")]
            gpu_training: None,
            #[cfg(feature = "cuda")]
            cuda_lora_grad_workspace: None,
            #[cfg(feature = "cuda")]
            lora_fused_clip: None,
            #[cfg(feature = "cuda")]
            cuda_lora_optimizer_states: None,
            #[cfg(feature = "cuda")]
            nf4_lora_step: 0,
            #[cfg(feature = "cuda")]
            vram_guard: None,
            #[cfg(feature = "gpu")]
            wgpu_training: None,
        };

        #[cfg(feature = "cuda")]
        if pipeline.config.quantize_nf4 {
            pipeline.init_cuda(model_config);
        }

        // Initialize wgpu training if CUDA is not available
        #[cfg(feature = "gpu")]
        if pipeline.wgpu_training.is_none() {
            #[cfg(feature = "cuda")]
            let cuda_active = pipeline.cuda_blocks.is_some();
            #[cfg(not(feature = "cuda"))]
            let cuda_active = false;

            if !cuda_active {
                pipeline.try_init_wgpu(model_config);
            }
        }

        Ok(pipeline)
    }

    /// Reject tokenizers whose vocab extent (`max_id + 1`) exceeds the model's `vocab_size`.
    fn validate_tokenizer_vocab(tok: &HfTokenizer, model_vocab_size: usize) -> crate::Result<()> {
        let extent = tok.vocab_extent();
        if model_vocab_size > 0 && extent > model_vocab_size {
            return Err(crate::Error::ConfigError(format!(
                "Tokenizer vocab_size ({extent}) exceeds model vocab_size ({model_vocab_size})",
            )));
        }
        Ok(())
    }

    /// Load a BPE tokenizer from `path` and enforce its vocab extent against `vocab`.
    fn load_bpe_tokenizer(path: &Path, vocab: usize) -> crate::Result<HfTokenizer> {
        let tok = HfTokenizer::from_file(path)
            .map_err(|e| crate::Error::ConfigError(format!("Failed to load tokenizer: {e}")))?;
        Self::validate_tokenizer_vocab(&tok, vocab)?;
        Ok(tok)
    }

    /// Create pipeline from pretrained model weights.
    ///
    /// Loads transformer from SafeTensors and optionally a BPE tokenizer.
    ///
    /// # Errors
    /// Returns error if model files cannot be loaded.
    pub fn from_pretrained(
        model_dir: &Path,
        model_config: &TransformerConfig,
        instruct_config: InstructConfig,
    ) -> crate::Result<Self> {
        check_instruct_lora_targets(model_config, &instruct_config)?;
        // CONTRACT: Training requires a BPE tokenizer — byte-fallback is not acceptable.
        let tok_path = model_dir.join("tokenizer.json");
        let early_tok = tok_path
            .exists()
            .then(|| Self::load_bpe_tokenizer(&tok_path, model_config.vocab_size))
            .transpose()?;
        let tokenizer = Some(early_tok.ok_or_else(|| {
            crate::Error::ConfigError(format!("No tokenizer.json in '{}'", model_dir.display()))
        })?);

        // #10234: True streaming layer-by-layer NF4 load on CUDA without materializing
        // full FP32 transformer layers in host RAM.
        #[cfg(feature = "cuda")]
        if instruct_config.quantize_nf4 && crate::autograd::cuda_training::cuda_training_available()
        {
            let reader = crate::transformer::weights::StreamingSafetensorsReader::open(
                model_dir,
                model_config,
            )?;
            if let Some(pipeline) = Self::from_streaming_source(
                &reader,
                Some(model_dir),
                model_config,
                instruct_config.clone(),
                tokenizer.clone(),
                Some(model_dir.to_path_buf()),
            )? {
                return Ok(pipeline);
            }
        }

        // Honest CPU fallback: fail fast if full FP32 host load exceeds memory budget (#10234).
        check_cpu_fp32_memory_budget(model_config)?;
        let model = Transformer::from_safetensors(model_dir, model_config)?;
        let mut lora_layers = Self::build_lora_layers(&model, model_config, &instruct_config);

        Self::load_trained_adapter(model_dir, &mut lora_layers, model_config.num_hidden_layers)?;

        for lora in &mut lora_layers {
            for param in lora.trainable_params() {
                param.set_requires_grad(true);
            }
        }

        let optimizer = AdamW::default_params(instruct_config.learning_rate);

        #[allow(unused_mut)]
        let mut pipeline = Self {
            base_storage: BaseWeightStorage::cpu(model),
            lora_layers,
            config: instruct_config,
            optimizer,
            tokenizer,
            model_dir: Some(model_dir.to_path_buf()),
            profiler: StepProfiler::disabled(),
            #[cfg(feature = "cuda")]
            cuda_trainer: None,
            #[cfg(feature = "cuda")]
            cuda_blocks: None,
            #[cfg(feature = "cuda")]
            shared_scratch: None,
            #[cfg(feature = "cuda")]
            cuda_nan_count: 0,
            #[cfg(feature = "cuda")]
            gpu_training: None,
            #[cfg(feature = "cuda")]
            cuda_lora_grad_workspace: None,
            #[cfg(feature = "cuda")]
            lora_fused_clip: None,
            #[cfg(feature = "cuda")]
            cuda_lora_optimizer_states: None,
            #[cfg(feature = "cuda")]
            nf4_lora_step: 0,
            #[cfg(feature = "cuda")]
            vram_guard: None,
            #[cfg(feature = "gpu")]
            wgpu_training: None,
        };

        #[cfg(feature = "cuda")]
        if pipeline.config.quantize_nf4 {
            pipeline.init_cuda(model_config);
        }

        Ok(pipeline)
    }

    /// Create pipeline from APR model file (.apr format).
    ///
    /// Loads transformer weights from the APR binary, dequantizing from any
    /// stored dtype (F16, Q4K, etc.) to F32. Loads sibling tokenizer if present
    /// (e.g., `model.tokenizer.json` next to `model.apr`).
    ///
    /// # Errors
    /// Returns error if APR file cannot be loaded or weights are invalid.
    /// CONTRACT L5: apr_tokenizer_embedding (model-format-conversion-v1.yaml)
    /// APR files are self-contained — tokenizer is extracted from embedded metadata.
    /// Sibling .tokenizer.json is a legacy fallback only.
    #[requires(apr_path.exists())]
    pub fn from_apr(
        apr_path: &Path,
        model_config: &TransformerConfig,
        instruct_config: InstructConfig,
    ) -> crate::Result<Self> {
        check_instruct_lora_targets(model_config, &instruct_config)?;

        // #10234: True streaming layer-by-layer NF4 load for uncompressed APR v2 on CUDA.
        // Compressed/encrypted APR fails closed with UnsupportedOperation.
        #[cfg(feature = "cuda")]
        if instruct_config.quantize_nf4 && crate::autograd::cuda_training::cuda_training_available()
        {
            let reader =
                crate::transformer::weights::StreamingAprReader::open(apr_path, model_config)?;
            let tokenizer = Self::resolve_apr_tokenizer(
                apr_path,
                model_config,
                reader.extract_embedded_tokenizer(),
            )?;
            if let Some(pipeline) = Self::from_streaming_source(
                &reader,
                None,
                model_config,
                instruct_config.clone(),
                Some(tokenizer),
                Some(apr_path.to_path_buf()),
            )? {
                return Ok(pipeline);
            }
        }

        // Honest CPU fallback: fail fast if full FP32 host load exceeds memory budget (#10234).
        check_cpu_fp32_memory_budget(model_config)?;
        let model = Transformer::from_apr(apr_path, model_config)?;
        let mut lora_layers = Self::build_lora_layers(&model, model_config, &instruct_config);

        for lora in &mut lora_layers {
            for param in lora.trainable_params() {
                param.set_requires_grad(true);
            }
        }

        let optimizer = AdamW::default_params(instruct_config.learning_rate);

        let tokenizer = Some(Self::resolve_apr_tokenizer(
            apr_path,
            model_config,
            Self::extract_embedded_tokenizer(apr_path),
        )?);

        #[allow(unused_mut)]
        let mut pipeline = Self {
            base_storage: BaseWeightStorage::cpu(model),
            lora_layers,
            config: instruct_config,
            optimizer,
            tokenizer,
            model_dir: Some(apr_path.to_path_buf()),
            profiler: StepProfiler::disabled(),
            #[cfg(feature = "cuda")]
            cuda_trainer: None,
            #[cfg(feature = "cuda")]
            cuda_blocks: None,
            #[cfg(feature = "cuda")]
            shared_scratch: None,
            #[cfg(feature = "cuda")]
            cuda_nan_count: 0,
            #[cfg(feature = "cuda")]
            gpu_training: None,
            #[cfg(feature = "cuda")]
            cuda_lora_grad_workspace: None,
            #[cfg(feature = "cuda")]
            lora_fused_clip: None,
            #[cfg(feature = "cuda")]
            cuda_lora_optimizer_states: None,
            #[cfg(feature = "cuda")]
            nf4_lora_step: 0,
            #[cfg(feature = "cuda")]
            vram_guard: None,
            #[cfg(feature = "gpu")]
            wgpu_training: None,
        };

        #[cfg(feature = "cuda")]
        if pipeline.config.quantize_nf4 {
            pipeline.init_cuda(model_config);
        }

        Ok(pipeline)
    }

    /// Resolve BPE tokenizer for an `.apr` file from embedded metadata or sibling file.
    fn resolve_apr_tokenizer(
        apr_path: &Path,
        model_config: &TransformerConfig,
        embedded: Option<HfTokenizer>,
    ) -> crate::Result<HfTokenizer> {
        let tok = if let Some(tok) = embedded {
            let extra = if tok.vocab_size() != model_config.vocab_size {
                format!(", model_vocab_size={}", model_config.vocab_size)
            } else {
                String::new()
            };
            eprintln!(
                concat!(
                    "[tokenizer] Loaded embedded BPE tokenizer from APR metadata ",
                    "(vocab_size={}{})"
                ),
                tok.vocab_size(),
                extra,
            );
            tok
        } else {
            let sibling = apr_path.file_stem().and_then(|stem| {
                apr_path
                    .parent()
                    .map(|p| p.join(format!("{}.tokenizer.json", stem.to_str().unwrap_or(""))))
            });
            match sibling {
                Some(ref path) if path.exists() => {
                    let tok = Self::load_bpe_tokenizer(path, model_config.vocab_size)?;
                    eprintln!(
                        "[tokenizer] Loaded BPE tokenizer from sibling {} (vocab_size={})",
                        path.display(),
                        tok.vocab_size(),
                    );
                    tok
                }
                _ => {
                    return Err(crate::Error::ConfigError(format!(
                        "No tokenizer found for '{}'. APR metadata has no embedded \
                         tokenizer, and no sibling '{}.tokenizer.json' found. \
                         Re-import with `apr import` to embed the tokenizer, or \
                         place a tokenizer.json file next to the .apr file.",
                        apr_path.display(),
                        apr_path.file_stem().unwrap_or_default().to_str().unwrap_or(""),
                    )));
                }
            }
        };
        Self::validate_tokenizer_vocab(&tok, model_config.vocab_size)?;
        Ok(tok)
    }

    /// Build adapter-only LoRA layers (zero host FP32 `base_weight` allocation, `#10234`).
    #[allow(dead_code)]
    pub(crate) fn build_adapter_only_lora_layers(
        model_config: &TransformerConfig,
        config: &InstructConfig,
    ) -> Vec<LoRALayer> {
        if config.lora_rank == 0 {
            return Vec::new();
        }
        let mut lora_layers = Vec::new();
        for _ in 0..model_config.num_hidden_layers {
            for module in
                LoraModule::ALL.into_iter().filter(|m| config.lora_target_modules.contains(m))
            {
                let (d_out, d_in) = module.dims(model_config);
                let seed = lora_layers.len() as u64 + 1;
                lora_layers.push(
                    LoRALayer::new_adapter_only(d_out, d_in, config.lora_rank, config.lora_alpha)
                        .with_dropout(config.lora_dropout)
                        .with_dropout_seed(seed)
                        .with_target(module),
                );
            }
        }
        lora_layers
    }

    /// Stream global + layer-by-layer NF4 weights directly to GPU (`#10234`).
    /// Returns `Ok(None)` if CUDA/VRAM guard declines so caller can fall back (with budget check).
    #[cfg(feature = "cuda")]
    fn from_streaming_source<S: crate::transformer::weights::StreamingWeightSource>(
        source: &S,
        adapter_dir: Option<&Path>,
        model_config: &TransformerConfig,
        instruct_config: InstructConfig,
        tokenizer: Option<HfTokenizer>,
        model_dir: Option<PathBuf>,
    ) -> crate::Result<Option<Self>> {
        let mut lora_layers = Self::build_adapter_only_lora_layers(model_config, &instruct_config);
        if let Some(dir) = adapter_dir {
            Self::load_trained_adapter(dir, &mut lora_layers, model_config.num_hidden_layers)?;
        }
        for lora in &mut lora_layers {
            for param in lora.trainable_params() {
                param.set_requires_grad(true);
            }
        }

        let Some((mut vram_guard, trainer, blocks, shared_scratch)) =
            Self::try_init_cuda_streaming(source, model_config, &instruct_config, &lora_layers)?
        else {
            return Ok(None);
        };

        let (embed_tokens, norm, lm_head) = source.load_global_tensors(model_config)?;
        let base_storage = BaseWeightStorage::CudaNf4Base {
            config: model_config.clone(),
            embed_tokens,
            norm,
            lm_head,
            source_path: model_dir.clone(),
        };

        let gpu_training = Self::try_init_gpu_training(
            &base_storage,
            model_config,
            instruct_config.max_seq_len,
            Some(&trainer),
            Some(&blocks),
        );
        let (grad_ws, opt_states) = Self::try_init_nf4_lora_training(
            Some(&trainer),
            Some(&blocks),
            model_config,
            &instruct_config,
        );
        if shared_scratch.is_none()
            || gpu_training.is_none()
            || grad_ws.is_none()
            || opt_states.is_none()
        {
            eprintln!(
                "[CUDA] Streaming NF4 training init incomplete \
                 (scratch={}, gpu_training={}, grad_ws={}, opt_states={}) — aborting streaming path",
                shared_scratch.is_some(),
                gpu_training.is_some(),
                grad_ws.is_some(),
                opt_states.is_some(),
            );
            return Ok(None);
        }
        let lora_fused_clip = grad_ws.as_ref().and_then(|ws| {
            super::super::fused_lora_clip::init_lora_fused_clip(ws, trainer.context())
        });

        let budget_mb = vram_guard.budget_mb();
        let _ = vram_guard.update_actual(budget_mb);

        let optimizer = AdamW::default_params(instruct_config.learning_rate);
        Ok(Some(Self {
            base_storage,
            lora_layers,
            config: instruct_config,
            optimizer,
            tokenizer,
            model_dir,
            profiler: StepProfiler::disabled(),
            cuda_trainer: Some(trainer),
            cuda_blocks: Some(blocks),
            shared_scratch,
            cuda_nan_count: 0,
            gpu_training,
            cuda_lora_grad_workspace: grad_ws,
            lora_fused_clip,
            cuda_lora_optimizer_states: opt_states,
            nf4_lora_step: 0,
            vram_guard: Some(vram_guard),
            #[cfg(feature = "gpu")]
            wgpu_training: None,
        }))
    }

    /// Extract BPE tokenizer from APR file's embedded metadata.
    ///
    /// CONTRACT: apr_tokenizer_embedding (model-format-conversion-v1.yaml, PMAT-154)
    /// APR files store tokenizer vocabulary and merges in the metadata section.
    /// This reconstructs a HuggingFace-compatible tokenizer.json from those fields.
    ///
    /// Returns None if the APR file lacks embedded tokenizer data (pre-PMAT-154 files).
    // CONTRACT L5: If tokenizer is extracted, it must have non-zero vocab
    #[ensures(ret.as_ref().is_none_or(|t| t.vocab_size() > 0))]
    fn extract_embedded_tokenizer(apr_path: &Path) -> Option<HfTokenizer> {
        use aprender::serialization::apr::AprReader;

        let reader = AprReader::open(apr_path).ok()?;
        let vocab_array = reader.metadata.get("tokenizer.vocabulary")?;
        let vocab: Vec<String> =
            vocab_array.as_array()?.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
        if vocab.is_empty() {
            return None;
        }
        let merges: Vec<(String, String)> = reader
            .metadata
            .get("tokenizer.merges")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str()?.split_once(' '))
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        HfTokenizer::from_vocab_merges(&vocab, &merges).ok()
    }

    /// Build one LoRA adapter per selected projection of each transformer layer.
    ///
    /// `config.lora_target_modules` picks the projections (default q and v). They are
    /// emitted per layer in the fixed order q, k, v, o, gate, up, down.
    pub(crate) fn build_lora_layers(
        model: &Transformer,
        model_config: &TransformerConfig,
        config: &InstructConfig,
    ) -> Vec<LoRALayer> {
        // rank=0 means no LoRA — return empty (no trainable adapters)
        if config.lora_rank == 0 {
            return Vec::new();
        }

        let mut lora_layers = Vec::new();
        for layer in &model.layers {
            for module in
                LoraModule::ALL.into_iter().filter(|m| config.lora_target_modules.contains(m))
            {
                let (d_out, d_in) = module.dims(model_config);
                let attn = &layer.self_attn;
                let weight = match module {
                    LoraModule::QProj => &attn.w_q,
                    LoraModule::KProj => &attn.w_k,
                    LoraModule::VProj => &attn.w_v,
                    LoraModule::OProj => &attn.w_o,
                    LoraModule::GateProj => &layer.ffn.w_gate,
                    LoraModule::UpProj => &layer.ffn.w_up,
                    LoraModule::DownProj => &layer.ffn.w_down,
                };
                let base = weight.detach();
                let seed = lora_layers.len() as u64 + 1;
                lora_layers.push(
                    LoRALayer::new(base, d_out, d_in, config.lora_rank, config.lora_alpha)
                        .with_dropout(config.lora_dropout)
                        .with_dropout_seed(seed)
                        .with_target(module),
                );
            }
        }
        lora_layers
    }

    /// ENT-269: load the trained LoRA adapter in `model_dir`, if there is one (#4698).
    ///
    /// No `adapter_model.safetensors` means fresh adapters. One that is there but cannot
    /// be read refuses the load: training fresh adapters over a trained one the caller
    /// asked for would silently throw it away.
    ///
    /// # Errors
    /// Returns `Error::ConfigError` naming the file when it cannot be read.
    fn load_trained_adapter(
        model_dir: &Path,
        lora_layers: &mut [LoRALayer],
        num_layers: usize,
    ) -> crate::Result<()> {
        let adapter_path = model_dir.join("adapter_model.safetensors");
        if !adapter_path.exists() {
            return Ok(());
        }
        let (config, weights) = crate::lora::load_adapter_peft(model_dir).map_err(|e| {
            crate::Error::ConfigError(format!(
                "trained adapter '{}' could not be read: {e}",
                adapter_path.display()
            ))
        })?;
        Self::check_adapter_scaling_fields(model_dir)?;
        Self::inject_adapter_weights(lora_layers, &config, &weights, num_layers)?;
        eprintln!(
            "[adapter] Loaded trained LoRA adapter ({} tensors) from {}",
            weights.len(),
            model_dir.display()
        );
        Ok(())
    }

    /// Refuse a closed list of PEFT fields that change how the adapter is applied and
    /// that `PeftAdapterConfig` drops on read (`alpha_pattern`, `rank_pattern`,
    /// `use_rslora`, `use_dora`, `alora_invocation_tokens`, non-bool `init_lora_weights`).
    /// A PEFT field not on this list is not checked.
    fn check_adapter_scaling_fields(model_dir: &Path) -> crate::Result<()> {
        let path = model_dir.join("adapter_config.json");
        let unreadable = |e: String| {
            crate::Error::ConfigError(format!("'{}' could not be read: {e}", path.display()))
        };
        let text = std::fs::read_to_string(&path).map_err(|e| unreadable(e.to_string()))?;
        let json: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| unreadable(e.to_string()))?;
        let set = |key: &str| match json.get(key) {
            None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => false,
            Some(serde_json::Value::Object(map)) => !map.is_empty(),
            Some(_) => true,
        };
        // PEFT writes `true` (or `false`) by default; a string (pissa, olora, loftq, ...)
        // means the factors are not the zero-B LoRA applied to the unmodified base.
        let init_set = !matches!(
            json.get("init_lora_weights"),
            None | Some(serde_json::Value::Null | serde_json::Value::Bool(_))
        );
        if init_set {
            return Err(crate::Error::ConfigError(
                "adapter sets init_lora_weights, which this pipeline cannot apply".to_string(),
            ));
        }
        let fields =
            ["alpha_pattern", "rank_pattern", "use_rslora", "use_dora", "alora_invocation_tokens"];
        match fields.into_iter().find(|key| set(key)) {
            Some(key) => Err(crate::Error::ConfigError(format!(
                "adapter sets {key}, which this pipeline cannot apply"
            ))),
            None => Ok(()),
        }
    }

    /// The `(lora layer index, is lora_A)` slot a PEFT tensor name addresses.
    ///
    /// `None` unless `...layers.{idx}.{self_attn,mlp}.{proj}.lora_{A,B}.weight` matches a configured slot.
    fn adapter_slot(
        name: &str,
        lora_layers: &[LoRALayer],
        num_layers: usize,
    ) -> Option<(usize, bool)> {
        let parts: Vec<&str> = name.split('.').collect();
        let [head @ .., "layers", idx, group, proj, matrix, "weight"] = parts.as_slice() else {
            return None;
        };
        if head.contains(&"layers") || num_layers == 0 {
            return None;
        }
        let module = match (*group, *proj) {
            ("self_attn", "q_proj") => LoraModule::QProj,
            ("self_attn", "k_proj") => LoraModule::KProj,
            ("self_attn", "v_proj") => LoraModule::VProj,
            ("self_attn", "o_proj") => LoraModule::OProj,
            ("mlp", "gate_proj") => LoraModule::GateProj,
            ("mlp", "up_proj") => LoraModule::UpProj,
            ("mlp", "down_proj") => LoraModule::DownProj,
            _ => return None,
        };
        let is_a = match *matrix {
            "lora_A" => true,
            "lora_B" => false,
            _ => return None,
        };
        let idx = idx.parse::<usize>().ok().filter(|&i| i < num_layers)?;
        let per_layer = lora_layers.len() / num_layers;
        let offset = idx * per_layer;
        let pos = lora_layers
            .get(offset..offset + per_layer)?
            .iter()
            .position(|l| l.target() == Some(module))?;
        Some((offset + pos, is_a))
    }

    /// Refuse an adapter targeting an unconfigured module, leaving a slot empty, filling an untargeted slot, or mismatching scale/rank.
    fn check_adapter_fit(
        config: &crate::lora::PeftAdapterConfig,
        lora_layers: &[LoRALayer],
        taken: &std::collections::HashSet<(usize, bool)>,
    ) -> crate::Result<()> {
        let foreign = config
            .target_modules
            .iter()
            .find(|t| !lora_layers.iter().any(|l| l.target().is_some_and(|m| m.name() == *t)));
        if let Some(module) = foreign {
            return Err(crate::Error::ConfigError(format!(
                "adapter targets {module}, which this pipeline cannot load"
            )));
        }
        let targets = |lora_idx: usize| {
            lora_layers
                .get(lora_idx)
                .and_then(LoRALayer::target)
                .is_some_and(|m| config.target_modules.iter().any(|t| t == m.name()))
        };
        let empty = (0..lora_layers.len())
            .filter(|&i| targets(i))
            .flat_map(|i| [(i, true), (i, false)])
            .filter(|slot| !taken.contains(slot))
            .count();
        if empty > 0 {
            return Err(crate::Error::ConfigError(format!(
                "adapter leaves {empty} configured slots empty"
            )));
        }
        let untargeted = taken.iter().filter(|(i, _)| !targets(*i)).count();
        if untargeted > 0 {
            return Err(crate::Error::ConfigError(format!(
                "adapter fills {untargeted} slots its config does not target"
            )));
        }
        let scale = config.lora_alpha / config.r as f32;
        // `r = 0` yields a NaN or infinite scale; NaN compares false against any bound.
        let differs = |l: &&LoRALayer| !scale.is_finite() || (l.scale() - scale).abs() > 1e-6;
        match lora_layers.iter().find(differs) {
            Some(layer) => Err(crate::Error::ConfigError(format!(
                "adapter scale {scale} does not match the layer scale {}",
                layer.scale()
            ))),
            None => Self::check_adapter_rank(config.r, lora_layers),
        }
    }

    /// Refuse a config rank the layers do not have: equal `alpha / r` can hide it.
    fn check_adapter_rank(r: usize, lora_layers: &[LoRALayer]) -> crate::Result<()> {
        match lora_layers.iter().find(|l| l.rank() != r) {
            Some(layer) => Err(crate::Error::ConfigError(format!(
                "adapter rank {r} does not match the layer rank {}",
                layer.rank()
            ))),
            None => Ok(()),
        }
    }

    /// Inject trained adapter weights from PEFT format into LoRA layers (ENT-269).
    ///
    /// Maps PEFT tensor names (e.g., `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`)
    /// to the corresponding LoRA layer index. Layers are ordered as [Q(0), V(0), Q(1), V(1), ...].
    ///
    /// # Errors
    /// Returns `Error::ConfigError` when the adapter has no tensors or when some of them
    /// do not fill their own q_proj/v_proj slot of this model at that slot's size
    /// (FT-21: a partial load is a refused load), leave a configured slot empty, or
    /// were trained at another `lora_alpha / r` scale.
    fn inject_adapter_weights(
        lora_layers: &mut [LoRALayer],
        config: &crate::lora::PeftAdapterConfig,
        weights: &[(String, Vec<f32>)],
        num_layers: usize,
    ) -> crate::Result<()> {
        let mut staged = Vec::with_capacity(weights.len());
        let mut taken = std::collections::HashSet::new();
        for (name, data) in weights {
            let Some((lora_idx, is_a)) = Self::adapter_slot(name, lora_layers, num_layers) else {
                continue;
            };
            let Some(layer) = lora_layers.get(lora_idx) else {
                continue;
            };
            let slot = if is_a { layer.lora_a() } else { layer.lora_b() };
            if data.len() == slot.len() && taken.insert((lora_idx, is_a)) {
                staged.push((lora_idx, is_a, data));
            }
        }
        // Every tensor is checked before any is written: a refusal changes nothing.
        let loaded = staged.len();
        if weights.is_empty() || loaded != weights.len() {
            return Err(crate::Error::ConfigError(format!(
                "injected {loaded}/{} adapter tensors",
                weights.len()
            )));
        }
        Self::check_adapter_fit(config, lora_layers, &taken)?;
        for (lora_idx, is_a, data) in staged {
            let tensor = Tensor::from_vec(data.clone(), true);
            if is_a {
                *lora_layers[lora_idx].lora_a_mut() = tensor;
            } else {
                *lora_layers[lora_idx].lora_b_mut() = tensor;
            }
        }
        eprintln!("[adapter] Injected {loaded}/{} weight tensors", weights.len());
        Ok(())
    }
}

#[cfg(test)]
#[path = "constructors_adapter_tests.rs"]
mod adapter_tests;
