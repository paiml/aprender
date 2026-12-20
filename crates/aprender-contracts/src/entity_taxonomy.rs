//! PV-ENT-01: Unified 6-domain Provable Entity Taxonomy & 3-tier TCB Classification.
//! Unifies [`EntityStyle`] and [`ContractKind`] into [`EntityDomain`] -> [`EntityKind`] + [`VerifierTier`].

use crate::entity_style::EntityStyle;
use crate::schema::ContractKind;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Level 1: The 6 canonical provable entity domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[rustfmt::skip]
pub enum EntityDomain { ComputeKernel, BuildInfra, MediaInteractive, MlLifecycle, InterfaceSurface, GovernanceEvidence }

#[rustfmt::skip]
impl EntityDomain {
    pub const ALL: [Self; 6] = [Self::ComputeKernel, Self::BuildInfra, Self::MediaInteractive, Self::MlLifecycle, Self::InterfaceSurface, Self::GovernanceEvidence];
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ComputeKernel => "compute-kernel", Self::BuildInfra => "build-infra",
            Self::MediaInteractive => "media-interactive", Self::MlLifecycle => "ml-lifecycle",
            Self::InterfaceSurface => "interface-surface", Self::GovernanceEvidence => "governance-evidence",
        }
    }
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> { Self::ALL.into_iter().find(|d| d.as_str() == s.trim()) }
}

impl fmt::Display for EntityDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// 3-tier TCB boundary (modeled on Rattle `trusted.bzl` + `foreign.bzl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[rustfmt::skip]
pub enum VerifierTier { Tier0Core, Tier1Static, Tier2Foreign }

#[rustfmt::skip]
impl VerifierTier {
    pub const ALL: [Self; 3] = [Self::Tier0Core, Self::Tier1Static, Self::Tier2Foreign];
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::Tier0Core => "tier0-core", Self::Tier1Static => "tier1-static", Self::Tier2Foreign => "tier2-foreign" }
    }
}

#[rustfmt::skip]
impl fmt::Display for VerifierTier { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.as_str()) } }

/// Honest maximum verdict strength achievable by a given [`EntityKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[rustfmt::skip]
pub enum VerdictCeiling { Proven, VerifiedStatic, VerifiedForeign }

/// Level 2: Unified entity kind unifying `EntityStyle` + `ContractKind` + new artifact kinds.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "kebab-case")]
#[rustfmt::skip]
pub enum EntityKind {
    #[default]
    #[serde(alias = "cuda-ptx", alias = "rocm-hip", alias = "metal-msl", alias = "webgpu-wgsl", alias = "cpu-simd", alias = "wasm-simd128", alias = "scalar-ref")]
    Kernel,
    Dockerfile, Makefile, #[serde(alias = "workflow")] CiWorkflow, ForjarManifest,
    Shader, Mp4Media, #[serde(alias = "simulation")] WebgpuSim,
    FinetuneRecipe, Dataset, Tokenizer, ModelFamily, ModelFamilyVariant, ModelCard,
    TrainingLoop, PretrainingCorpus, TrainingPreconditionGate, CorpusAssembly, PublishManifest,
    Cli, Api, FfiForeign,
    Registry, Schema, Pattern, Kaizen, BeatBenchmark, Readme,
}

#[rustfmt::skip]
impl EntityKind {
    pub const ALL: [Self; 28] = [
        Self::Kernel, Self::Dockerfile, Self::Makefile, Self::CiWorkflow, Self::ForjarManifest,
        Self::Shader, Self::Mp4Media, Self::WebgpuSim, Self::FinetuneRecipe, Self::Dataset,
        Self::Tokenizer, Self::ModelFamily, Self::ModelFamilyVariant, Self::ModelCard,
        Self::TrainingLoop, Self::PretrainingCorpus, Self::TrainingPreconditionGate,
        Self::CorpusAssembly, Self::PublishManifest, Self::Cli, Self::Api, Self::FfiForeign,
        Self::Registry, Self::Schema, Self::Pattern, Self::Kaizen, Self::BeatBenchmark, Self::Readme,
    ];
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kernel => "kernel", Self::Dockerfile => "dockerfile", Self::Makefile => "makefile",
            Self::CiWorkflow => "ci-workflow", Self::ForjarManifest => "forjar-manifest",
            Self::Shader => "shader", Self::Mp4Media => "mp4-media", Self::WebgpuSim => "webgpu-sim",
            Self::FinetuneRecipe => "finetune-recipe", Self::Dataset => "dataset",
            Self::Tokenizer => "tokenizer", Self::ModelFamily => "model-family",
            Self::ModelFamilyVariant => "model-family-variant", Self::ModelCard => "model-card",
            Self::TrainingLoop => "training-loop", Self::PretrainingCorpus => "pretraining-corpus",
            Self::TrainingPreconditionGate => "training-precondition-gate",
            Self::CorpusAssembly => "corpus-assembly", Self::PublishManifest => "publish-manifest",
            Self::Cli => "cli", Self::Api => "api", Self::FfiForeign => "ffi-foreign",
            Self::Registry => "registry", Self::Schema => "schema", Self::Pattern => "pattern",
            Self::Kaizen => "kaizen", Self::BeatBenchmark => "beat-benchmark", Self::Readme => "readme",
        }
    }
    /// Parse canonical kebab-case name or any backward-compatible alias.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if let Some(k) = Self::ALL.into_iter().find(|k| k.as_str() == t) { return Some(k); }
        match t {
            "cuda-ptx" | "rocm-hip" | "metal-msl" | "webgpu-wgsl" | "cpu-simd" | "wasm-simd128" | "scalar-ref" => Some(Self::Kernel),
            "workflow" => Some(Self::CiWorkflow),
            "simulation" => Some(Self::WebgpuSim),
            _ => None,
        }
    }
    #[must_use]
    pub const fn domain(self) -> EntityDomain {
        match self {
            Self::Kernel => EntityDomain::ComputeKernel,
            Self::Dockerfile | Self::Makefile | Self::CiWorkflow | Self::ForjarManifest => EntityDomain::BuildInfra,
            Self::Shader | Self::Mp4Media | Self::WebgpuSim => EntityDomain::MediaInteractive,
            Self::FinetuneRecipe | Self::Dataset | Self::Tokenizer | Self::ModelFamily
            | Self::ModelFamilyVariant | Self::ModelCard | Self::TrainingLoop
            | Self::PretrainingCorpus | Self::TrainingPreconditionGate
            | Self::CorpusAssembly | Self::PublishManifest => EntityDomain::MlLifecycle,
            Self::Cli | Self::Api | Self::FfiForeign => EntityDomain::InterfaceSurface,
            Self::Registry | Self::Schema | Self::Pattern | Self::Kaizen | Self::BeatBenchmark | Self::Readme => EntityDomain::GovernanceEvidence,
        }
    }
    #[must_use]
    pub const fn tier(self) -> VerifierTier {
        match self {
            Self::Registry | Self::Schema | Self::Pattern | Self::Kaizen | Self::BeatBenchmark => VerifierTier::Tier0Core,
            Self::Mp4Media | Self::WebgpuSim | Self::FfiForeign => VerifierTier::Tier2Foreign,
            _ => VerifierTier::Tier1Static,
        }
    }
    #[must_use]
    pub const fn verdict_ceiling(self) -> VerdictCeiling {
        match self {
            Self::Kernel => VerdictCeiling::Proven,
            Self::Mp4Media | Self::WebgpuSim | Self::FfiForeign => VerdictCeiling::VerifiedForeign,
            _ => VerdictCeiling::VerifiedStatic,
        }
    }
    /// True when this kind must bind and SHA-256-hash >= 1 real on-disk artifact.
    #[must_use]
    pub const fn requires_artifact_binding(self) -> bool {
        matches!(self, Self::Dockerfile | Self::Makefile | Self::CiWorkflow | Self::ForjarManifest
            | Self::Shader | Self::Mp4Media | Self::WebgpuSim | Self::FinetuneRecipe
            | Self::Dataset | Self::ModelCard | Self::PublishManifest | Self::Readme)
    }
}

#[rustfmt::skip]
impl fmt::Display for EntityKind { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.as_str()) } }

#[rustfmt::skip]
impl From<EntityStyle> for EntityKind {
    fn from(s: EntityStyle) -> Self {
        match s {
            EntityStyle::Kernel => Self::Kernel, EntityStyle::Dockerfile => Self::Dockerfile, EntityStyle::Cli => Self::Cli,
            EntityStyle::Api => Self::Api, EntityStyle::Workflow => Self::CiWorkflow, EntityStyle::Dataset => Self::Dataset, EntityStyle::ModelCard => Self::ModelCard, EntityStyle::Readme => Self::Readme, EntityStyle::Makefile => Self::Makefile, EntityStyle::Shader => Self::Shader, EntityStyle::FinetuneRecipe => Self::FinetuneRecipe, EntityStyle::Mp4Media => Self::Mp4Media, EntityStyle::WebgpuSim => Self::WebgpuSim,
        }
    }
}

#[rustfmt::skip]
impl From<ContractKind> for EntityKind {
    fn from(k: ContractKind) -> Self {
        match k {
            ContractKind::Kernel => Self::Kernel, ContractKind::Registry => Self::Registry, ContractKind::ModelFamily => Self::ModelFamily,
            ContractKind::ModelFamilyVariant => Self::ModelFamilyVariant, ContractKind::Tokenizer => Self::Tokenizer, ContractKind::TrainingLoop => Self::TrainingLoop,
            ContractKind::PretrainingCorpus => Self::PretrainingCorpus, ContractKind::TrainingPreconditionGate => Self::TrainingPreconditionGate,
            ContractKind::CorpusAssembly => Self::CorpusAssembly, ContractKind::Pattern => Self::Pattern, ContractKind::Schema => Self::Schema,
            ContractKind::Kaizen => Self::Kaizen, ContractKind::BeatBenchmark => Self::BeatBenchmark, ContractKind::Simulation => Self::WebgpuSim,
        }
    }
}

#[cfg(test)]
#[path = "entity_taxonomy_tests.rs"]
mod tests;
