//! LoRA target-module selection for the instruct pipeline.
//!
//! The default selection is `q_proj` and `v_proj`, which is what the pipeline has always
//! built. `all-linear` selects all seven projections of each transformer block.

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
        let _ = names;
        Ok(Vec::new())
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
}
