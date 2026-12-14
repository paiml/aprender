//! LoRA target-module selection for the instruct pipeline.
//!
//! The default selection is `q_proj` and `v_proj`, which is what the pipeline has always
//! built. `all-linear` selects all seven projections of each transformer block.

use crate::lora::LoRALayer;
use crate::transformer::TransformerConfig;

/// Refuses a `lora_layers` set the training path cannot train. An empty set is only
/// valid at rank 0 (the no-adapter path); at rank > 0 it would train nothing and still
/// return a loss. A non-empty set must hold one adapter per configured `LoraModule` per
/// layer, in canonical `LoraModule::ALL` order (`q, k, v, o, gate, up, down`).
///
/// Each adapter must carry the role of its slot (set by `build_lora_layers`), and its
/// `(d_out, d_in)` must match that projection's shape in the model config. The role is
/// what tells projections apart when they share a shape (e.g. MHA q/k/v/o). Each must
/// also be in a trainable state (`check_adapter_factors`).
///
/// # Errors
/// Returns `ConfigError` for an empty set at rank > 0, for an empty target list, for a
/// count other than `targets.len()` per layer, or for the first adapter whose role, shape
/// or state does not fit its slot.
pub(super) fn check_trainable_layers(
    layers: &[LoRALayer],
    cfg: &TransformerConfig,
    lora_rank: usize,
    targets: &[LoraModule],
) -> crate::Result<()> {
    let roles: Vec<LoraModule> =
        LoraModule::ALL.into_iter().filter(|m| targets.contains(m)).collect();
    if layers.is_empty() {
        if lora_rank > 0 {
            return Err(crate::Error::ConfigError(format!(
                "lora_layers is empty but lora_rank is {lora_rank}: the training path would \
                 train no adapters (expected {} adapters across {} layer(s))",
                roles.len() * cfg.num_hidden_layers,
                cfg.num_hidden_layers
            )));
        }
        return Ok(());
    }
    if roles.is_empty() {
        return Err(crate::Error::ConfigError(
            "LoRA target modules [(empty list)] are not supported: specify at least one target"
                .to_string(),
        ));
    }
    let per_layer = roles.len();
    let expected = per_layer * cfg.num_hidden_layers;
    if layers.len() != expected {
        return Err(crate::Error::ConfigError(format!(
            "lora_layers holds {} adapters, the training path trains {expected} \
             ({per_layer} per layer)",
            layers.len()
        )));
    }
    for (index, layer) in layers.iter().enumerate() {
        let role = roles[index % per_layer];
        let name = role.name();
        if layer.target() != Some(role) {
            return Err(crate::Error::ConfigError(format!(
                "lora_layers[{index}] must be the {name} adapter, got {:?}",
                layer.target()
            )));
        }
        let (want_out, want_in) = role.dims(cfg);
        let (d_out, d_in) = layer.dims();
        if (d_out, d_in) != (want_out, want_in) {
            return Err(crate::Error::ConfigError(format!(
                "lora_layers[{index}] must be the {name} adapter ({want_out}x{want_in}), \
                 got {d_out}x{d_in}"
            )));
        }
        check_adapter_factors(index, name, layer)?;
    }
    Ok(())
}

/// The state behind a well-shaped adapter that training needs: unmerged, and
/// `lora_a`/`lora_b` of the sizes the rank implies, both taking gradients. The factors and
/// the merge flag are reachable through `&mut` accessors, apart from the shape.
fn check_adapter_factors(index: usize, name: &str, layer: &LoRALayer) -> crate::Result<()> {
    let (d_out, d_in) = layer.dims();
    let rank = layer.rank();
    let (a, b) = (layer.lora_a(), layer.lora_b());
    let fault = if layer.is_merged() {
        "is merged: training would not update it".to_string()
    } else if (a.len(), b.len()) != (rank * d_in, d_out * rank) {
        format!(
            "holds lora_a/lora_b of {}/{} elements, rank {rank} needs {}/{}",
            a.len(),
            b.len(),
            rank * d_in,
            d_out * rank
        )
    } else if !a.requires_grad() || !b.requires_grad() {
        "has a factor without gradient: training would not update it".to_string()
    } else {
        return Ok(());
    };
    Err(crate::Error::ConfigError(format!("lora_layers[{index}] ({name}) {fault}")))
}

/// One projection of a transformer block that can carry a LoRA adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraModule {
    QProj,
    KProj,
    VProj,
    OProj,
    GateProj,
    UpProj,
    DownProj,
}

impl LoraModule {
    /// Every projection, in the order adapters are emitted within a layer.
    pub const ALL: [LoraModule; 7] = [
        LoraModule::QProj,
        LoraModule::KProj,
        LoraModule::VProj,
        LoraModule::OProj,
        LoraModule::GateProj,
        LoraModule::UpProj,
        LoraModule::DownProj,
    ];

    /// The default selection: q and v, as the pipeline has always built them.
    pub fn default_targets() -> Vec<LoraModule> {
        vec![LoraModule::QProj, LoraModule::VProj]
    }

    /// Refuses an empty target set. All seven projections (`q_proj`, `k_proj`, `v_proj`,
    /// `o_proj`, `gate_proj`, `up_proj`, `down_proj`) and any non-empty subset (including
    /// `all-linear`) are supported end-to-end across forward, backward, checkpoint, and CUDA.
    ///
    /// # Errors
    /// Returns `ConfigError` when `targets` is empty.
    pub fn check_supported(targets: &[LoraModule]) -> crate::Result<()> {
        if Self::ALL.into_iter().any(|m| targets.contains(&m)) {
            return Ok(());
        }
        Err(crate::Error::ConfigError(
            "LoRA target modules [(empty list)] are not supported: specify at least one target"
                .to_string(),
        ))
    }

    /// PEFT module name of this projection.
    pub fn name(self) -> &'static str {
        match self {
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::VProj => "v_proj",
            Self::OProj => "o_proj",
            Self::GateProj => "gate_proj",
            Self::UpProj => "up_proj",
            Self::DownProj => "down_proj",
        }
    }

    /// Parse target names (case-insensitive, duplicates folded). `all-linear` selects all seven.
    ///
    /// # Errors
    /// Refuses an empty list, and any name that is not a projection or `all-linear`.
    pub fn parse_list(names: &[&str]) -> crate::Result<Vec<LoraModule>> {
        if names.is_empty() {
            return Err(crate::Error::ConfigError("LoRA target module list is empty".to_string()));
        }
        let mut selected = [false; 7];
        for name in names {
            if crate::transformer::weights::is_mtp_target_name(name) {
                return Err(crate::transformer::weights::refuse_mtp_training(name));
            }
            let key = name.trim().to_ascii_lowercase();
            if matches!(key.as_str(), "all-linear" | "all_linear") {
                selected = [true; 7];
                continue;
            }
            let idx = Self::ALL.iter().position(|m| m.name() == key).ok_or_else(|| {
                crate::Error::ConfigError(format!("unknown LoRA target module '{name}'"))
            })?;
            selected[idx] = true;
        }
        Ok(Self::ALL.iter().copied().zip(selected).filter_map(|(m, on)| on.then_some(m)).collect())
    }

    /// The `(d_out, d_in)` shape of this projection's base weight in `cfg`.
    pub(super) fn dims(self, cfg: &TransformerConfig) -> (usize, usize) {
        let hidden = cfg.hidden_size;
        let head_dim = cfg.head_dim_override.unwrap_or(hidden / cfg.num_attention_heads);
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_kv_heads * head_dim;
        match self {
            Self::QProj => (q_dim, hidden),
            Self::KProj | Self::VProj => (kv_dim, hidden),
            Self::OProj => (hidden, q_dim),
            Self::GateProj | Self::UpProj => (cfg.intermediate_size, hidden),
            Self::DownProj => (hidden, cfg.intermediate_size),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{InstructConfig, InstructPipeline};
    use super::LoraModule;
    use crate::transformer::{Transformer, TransformerConfig};

    /// Builds LoRA layers (rank 4) for a tiny model with the given target set.
    fn build_with(targets: Vec<LoraModule>) -> (usize, usize) {
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let model = Transformer::new(&model_config);
        let config = InstructConfig {
            lora_rank: 4,
            lora_target_modules: targets,
            ..InstructConfig::default()
        };
        let layers = InstructPipeline::build_lora_layers(&model, &model_config, &config);
        (layers.len(), model_config.num_hidden_layers)
    }

    #[test]
    fn build_lora_layers_all_linear_emits_seven_per_layer() {
        let (count, num_layers) = build_with(LoraModule::ALL.to_vec());
        assert_eq!(count, 7 * num_layers, "all-linear must emit 7 adapters per layer");
    }

    #[test]
    fn build_lora_layers_default_is_q_and_v() {
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let model = Transformer::new(&model_config);
        let config = InstructConfig { lora_rank: 4, ..InstructConfig::default() };
        let layers = InstructPipeline::build_lora_layers(&model, &model_config, &config);
        assert_eq!(layers.len(), 2 * model_config.num_hidden_layers, "default must emit q and v");
    }

    #[test]
    fn lora_target_all_linear_selects_seven_projections() {
        let parsed = LoraModule::parse_list(&["all-linear"]).expect("all-linear must parse");
        assert_eq!(parsed, LoraModule::ALL.to_vec());
        let alias = LoraModule::parse_list(&["all_linear"]).expect("all_linear must parse");
        assert_eq!(alias, LoraModule::ALL.to_vec());
    }

    #[test]
    fn lora_target_names_are_case_insensitive_and_deduped_in_canonical_order() {
        let parsed = LoraModule::parse_list(&["V_proj", "Q_PROJ", "q_proj"])
            .expect("case and duplicates must be accepted");
        assert_eq!(parsed, vec![LoraModule::QProj, LoraModule::VProj]);
    }

    #[test]
    fn lora_target_empty_list_is_refused() {
        let err = LoraModule::parse_list(&[]).expect_err("an empty target list must be refused");
        assert!(err.to_string().contains("empty"), "wrong refusal, got: {err}");
    }

    #[test]
    fn lora_target_unknown_module_is_refused_naming_it() {
        let err = LoraModule::parse_list(&["q_proj", "bogus_proj"])
            .expect_err("an unknown module must be refused");
        assert!(err.to_string().contains("bogus_proj"), "must name the module, got: {err}");
    }

    #[test]
    fn pipeline_new_refuses_empty_targets_and_accepts_all_linear_and_subsets() {
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let empty_cfg = InstructConfig {
            lora_rank: 4,
            lora_target_modules: Vec::new(),
            ..InstructConfig::default()
        };
        let err = InstructPipeline::new(&model_config, empty_cfg)
            .err()
            .expect("empty targets must be refused");
        assert!(err.to_string().contains("empty"), "wrong refusal, got: {err}");

        for (targets, per_layer) in [
            (LoraModule::default_targets(), 2),
            (vec![LoraModule::QProj, LoraModule::KProj], 2),
            (vec![LoraModule::GateProj, LoraModule::UpProj, LoraModule::DownProj], 3),
            (LoraModule::ALL.to_vec(), 7),
        ] {
            let config = InstructConfig {
                lora_rank: 4,
                lora_target_modules: targets.clone(),
                ..InstructConfig::default()
            };
            let pipeline = InstructPipeline::new(&model_config, config)
                .unwrap_or_else(|e| panic!("{targets:?} must build: {e}"));
            assert_eq!(
                pipeline.lora_layers.len(),
                per_layer * model_config.num_hidden_layers,
                "{targets:?}"
            );
        }
    }

    #[test]
    fn default_targets_are_q_then_v() {
        assert_eq!(LoraModule::default_targets(), vec![LoraModule::QProj, LoraModule::VProj]);
    }

    #[test]
    fn check_supported_accepts_default_subsets_and_all_linear() {
        assert!(LoraModule::check_supported(&LoraModule::default_targets()).is_ok());
        let shuffled = [LoraModule::VProj, LoraModule::QProj, LoraModule::QProj];
        assert!(LoraModule::check_supported(&shuffled).is_ok());
        assert!(LoraModule::check_supported(&LoraModule::ALL).is_ok());
        assert!(LoraModule::check_supported(&[LoraModule::QProj, LoraModule::KProj]).is_ok());
        assert!(LoraModule::check_supported(&[LoraModule::DownProj]).is_ok());
    }

    #[test]
    fn check_supported_refuses_empty_list() {
        let err =
            LoraModule::check_supported(&[]).expect_err("an empty target list must be refused");
        assert!(err.to_string().contains("not supported"), "wrong refusal, got: {err}");
        assert!(err.to_string().contains("empty"), "must name empty, got: {err}");
    }

    #[test]
    fn train_step_all_linear_updates_all_seven_projections() {
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let config = InstructConfig {
            lora_rank: 4,
            lora_alpha: 8.0,
            learning_rate: 1e-2,
            max_seq_len: 64,
            gradient_clip_norm: None,
            lora_target_modules: LoraModule::ALL.to_vec(),
            ..InstructConfig::default()
        };
        let mut pipeline = InstructPipeline::new(&model_config, config).expect("all-linear");
        assert_eq!(pipeline.lora_layers.len(), 7 * model_config.num_hidden_layers);

        let first = pipeline.train_step(&[1, 2, 3], &[4, 5, 6]).expect("step 1");
        let mut last = first.loss;
        for _ in 0..8 {
            last = pipeline.train_step(&[1, 2, 3], &[4, 5, 6]).expect("step").loss;
        }
        assert!(last < first.loss, "loss did not drop: {} -> {}", first.loss, last);
        for (i, layer) in pipeline.lora_layers.iter().enumerate() {
            let max_b = layer.lora_b().data().iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_b > 1e-5, "adapter {i} ({:?}) lora_b stayed zero", layer.target());
        }
    }

    #[test]
    fn build_lora_layers_dedupes_and_emits_q_then_v_per_layer() {
        let model_config = TransformerConfig {
            hidden_size: 64,
            num_attention_heads: 4,
            num_kv_heads: 1,
            intermediate_size: 128,
            num_hidden_layers: 2,
            vocab_size: 64,
            max_position_embeddings: 16,
            rms_norm_eps: 1e-6,
            use_bias: false,
            ..TransformerConfig::tiny()
        };
        let model = Transformer::new(&model_config);
        let config = InstructConfig {
            lora_rank: 4,
            lora_target_modules: vec![LoraModule::VProj, LoraModule::QProj, LoraModule::QProj],
            ..InstructConfig::default()
        };
        let layers = InstructPipeline::build_lora_layers(&model, &model_config, &config);
        let (q_out, q_in) = LoraModule::QProj.dims(&model_config);
        let (v_out, v_in) = LoraModule::VProj.dims(&model_config);
        assert_ne!(q_out * q_in, v_out * v_in, "test needs q and v of different sizes");
        assert_eq!(layers.len(), 2 * model_config.num_hidden_layers, "duplicates fold to two");
        for pair in layers.chunks(2) {
            assert_eq!(pair[0].base_weight().len(), q_out * q_in, "q is emitted first");
            assert_eq!(pair[1].base_weight().len(), v_out * v_in, "v follows q");
        }
    }

    fn pipeline_with_rank4(model_config: &TransformerConfig) -> InstructPipeline {
        let config = InstructConfig { lora_rank: 4, max_seq_len: 64, ..InstructConfig::default() };
        InstructPipeline::new(model_config, config).expect("default targets must build")
    }

    #[test]
    fn train_step_refuses_hand_assigned_all_linear_adapters() {
        // MHA (kv heads == attention heads): the failing input from the #8608 review.
        let base = TransformerConfig::tiny();
        let model_config = TransformerConfig { num_kv_heads: base.num_attention_heads, ..base };
        let mut pipeline = pipeline_with_rank4(&model_config);
        let all = InstructConfig {
            lora_rank: 4,
            lora_target_modules: LoraModule::ALL.to_vec(),
            ..InstructConfig::default()
        };
        pipeline.lora_layers =
            InstructPipeline::build_lora_layers(&pipeline.model, &model_config, &all);

        let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
            panic!("a hand-assigned all-linear adapter set must be refused, not trained");
        };
        assert!(err.to_string().contains("lora_layers"), "wrong refusal, got: {err}");
    }

    #[test]
    fn train_step_refuses_empty_set_when_rank_positive() {
        // Rank 4 with no adapters trains nothing and still returns a loss: a silent no-op.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let mut pipeline = pipeline_with_rank4(&model_config);
        pipeline.lora_layers.clear();

        let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
            panic!("an empty lora_layers set at rank 4 must be refused, not trained as a no-op");
        };
        assert!(err.to_string().contains("lora_layers"), "wrong refusal, got: {err}");
    }

    #[test]
    fn train_step_accepts_empty_set_at_rank_zero() {
        // Rank 0 is the no-adapter path: an empty set is the correct state, not a refusal.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let config = InstructConfig { lora_rank: 0, max_seq_len: 64, ..InstructConfig::default() };
        let mut pipeline = InstructPipeline::new(&model_config, config).expect("rank 0 must build");
        assert!(pipeline.lora_layers.is_empty(), "rank 0 builds no adapters");

        pipeline
            .train_step(&[0, 1, 2], &[3, 4, 5])
            .expect("an empty set at rank 0 is the rank-0 path, not a refusal");
    }

    /// An adapter tagged with `module`, of the given (d_out, d_in) shape, rank 4.
    /// Tagged, so the test reaches the shape check instead of the role check.
    fn adapter_of_shape(module: LoraModule, dims: (usize, usize)) -> crate::lora::LoRALayer {
        let (d_out, d_in) = dims;
        crate::lora::LoRALayer::new(crate::Tensor::zeros(d_out * d_in, false), d_out, d_in, 4, 4.0)
            .with_target(module)
    }

    #[test]
    fn train_step_refuses_transposed_v_adapter() {
        // GQA: v is (kv_dim, hidden). Transposed it has the same element count, so a
        // base-length check passes and train_step panics in the matmul.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let mut pipeline = pipeline_with_rank4(&model_config);
        let (v_out, v_in) = LoraModule::VProj.dims(&model_config);
        for layer in 0..model_config.num_hidden_layers {
            pipeline.lora_layers[2 * layer + 1] =
                adapter_of_shape(LoraModule::VProj, (v_in, v_out));
        }

        let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
            panic!("a transposed v adapter must be refused, not trained");
        };
        assert!(err.to_string().contains("lora_layers"), "wrong refusal, got: {err}");
    }

    #[test]
    fn train_step_refuses_swapped_q_v_pair_under_mha() {
        // MHA: q, k and v are all (hidden, hidden), so a swapped q/v pair has the right
        // count and the right shapes. Only the adapter's role can refuse it.
        let base = TransformerConfig::tiny();
        let model_config = TransformerConfig { num_kv_heads: base.num_attention_heads, ..base };
        let mut pipeline = pipeline_with_rank4(&model_config);
        for pair in pipeline.lora_layers.chunks_mut(2) {
            pair.swap(0, 1);
        }

        let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
            panic!("a swapped q/v pair under MHA must be refused, not trained into v");
        };
        assert!(err.to_string().contains("lora_layers"), "wrong refusal, got: {err}");
    }

    #[test]
    fn train_step_refuses_q_slot_with_v_shape() {
        // GQA: a v-shaped adapter in the q_proj slot. Guards the q-shape check on its own.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let mut pipeline = pipeline_with_rank4(&model_config);
        let (v_out, v_in) = LoraModule::VProj.dims(&model_config);
        for layer in 0..model_config.num_hidden_layers {
            pipeline.lora_layers[2 * layer] = adapter_of_shape(LoraModule::QProj, (v_out, v_in));
        }

        let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
            panic!("a q_proj slot holding a v-shaped adapter must be refused");
        };
        assert!(err.to_string().contains("lora_layers"), "wrong refusal, got: {err}");
    }

    #[test]
    fn train_step_refuses_resized_lora_factors() {
        // `lora_a_mut`/`lora_b_mut` are public: a resized factor keeps the role and the
        // shape, and panics in the matmul.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        for resize_a in [true, false] {
            let mut pipeline = pipeline_with_rank4(&model_config);
            let layer = &mut pipeline.lora_layers[0];
            let factor = if resize_a { layer.lora_a_mut() } else { layer.lora_b_mut() };
            *factor = crate::Tensor::zeros(1, true);

            let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
                panic!("a resized factor (lora_a: {resize_a}) must be refused");
            };
            assert!(err.to_string().contains("lora_layers"), "wrong refusal, got: {err}");
        }
    }

    #[test]
    fn train_step_refuses_frozen_lora_factors() {
        // A factor without gradients keeps every shape and silently never updates.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        for freeze_a in [true, false] {
            let mut pipeline = pipeline_with_rank4(&model_config);
            let layer = &mut pipeline.lora_layers[0];
            let factor = if freeze_a { layer.lora_a_mut() } else { layer.lora_b_mut() };
            *factor = crate::Tensor::zeros(factor.len(), false);

            let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
                panic!("a frozen factor (lora_a: {freeze_a}) must be refused");
            };
            assert!(err.to_string().contains("gradient"), "wrong refusal, got: {err}");
        }
    }

    #[test]
    fn train_step_refuses_merged_adapter() {
        // A merged adapter's forward skips A and B, so it would train nothing.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let mut pipeline = pipeline_with_rank4(&model_config);
        pipeline.lora_layers[0].merge();

        let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
            panic!("a merged adapter must be refused, not trained as a no-op");
        };
        assert!(err.to_string().contains("merged"), "wrong refusal, got: {err}");
    }

    #[test]
    fn train_step_refuses_right_count_with_v_before_q() {
        // GQA (2 query heads, 1 kv head): q and v differ in shape, so a swapped pair is caught.
        let model_config = TransformerConfig { num_kv_heads: 1, ..TransformerConfig::tiny() };
        let mut pipeline = pipeline_with_rank4(&model_config);
        for pair in pipeline.lora_layers.chunks_mut(2) {
            pair.swap(0, 1);
        }

        let Err(err) = pipeline.train_step(&[0, 1, 2], &[3, 4, 5]) else {
            panic!("adapters in v-then-q order must be refused, not trained");
        };
        assert!(err.to_string().contains("lora_layers"), "wrong refusal, got: {err}");
    }
}
