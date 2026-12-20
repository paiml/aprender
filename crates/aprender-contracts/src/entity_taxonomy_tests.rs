use super::*;
use std::collections::BTreeSet;

#[test]
fn all_six_domains_round_trip_and_display() {
    let expected_domains = [
        (EntityDomain::ComputeKernel, "compute-kernel"),
        (EntityDomain::BuildInfra, "build-infra"),
        (EntityDomain::MediaInteractive, "media-interactive"),
        (EntityDomain::MlLifecycle, "ml-lifecycle"),
        (EntityDomain::InterfaceSurface, "interface-surface"),
        (EntityDomain::GovernanceEvidence, "governance-evidence"),
    ];
    assert_eq!(EntityDomain::ALL.len(), expected_domains.len());
    for (d, lit) in expected_domains {
        assert_eq!(d.as_str(), lit);
        assert_eq!(EntityDomain::parse(lit), Some(d));
        assert_eq!(serde_yaml::to_string(&d).unwrap().trim(), lit);
        assert_eq!(serde_yaml::from_str::<EntityDomain>(lit).unwrap(), d);
    }
    let mut seen = BTreeSet::new();
    for d in EntityDomain::ALL {
        let s = d.as_str();
        assert!(seen.insert(s), "duplicate domain string: {s}");
        assert_eq!(d.to_string(), s);
        assert_eq!(EntityDomain::parse(s), Some(d));
        assert_eq!(EntityDomain::parse(&format!("  {s}  ")), Some(d));
        let yaml = serde_yaml::to_string(&d).expect("serialize domain");
        let back: EntityDomain = serde_yaml::from_str(&yaml).expect("deserialize domain");
        assert_eq!(back, d);
    }
    assert_eq!(EntityDomain::parse("unknown-domain"), None);
    assert_eq!(EntityDomain::parse(""), None);
    assert!(serde_yaml::from_str::<EntityDomain>("not-a-domain").is_err());
}

#[test]
fn verifier_tiers_and_ceilings_round_trip() {
    assert_eq!(VerifierTier::ALL.len(), 3);
    assert_eq!(VerifierTier::Tier0Core.as_str(), "tier0-core");
    assert_eq!(VerifierTier::Tier1Static.as_str(), "tier1-static");
    assert_eq!(VerifierTier::Tier2Foreign.as_str(), "tier2-foreign");
    for (t, lit) in [
        (VerifierTier::Tier0Core, "tier0-core"),
        (VerifierTier::Tier1Static, "tier1-static"),
        (VerifierTier::Tier2Foreign, "tier2-foreign"),
    ] {
        assert_eq!(t.to_string(), lit);
        let y = serde_yaml::to_string(&t).expect("serialize tier");
        assert_eq!(y.trim(), lit);
        let back: VerifierTier = serde_yaml::from_str(lit).expect("deserialize tier");
        assert_eq!(back, t);
    }
    for (c, lit) in [
        (VerdictCeiling::Proven, "proven"),
        (VerdictCeiling::VerifiedStatic, "verified-static"),
        (VerdictCeiling::VerifiedForeign, "verified-foreign"),
    ] {
        let y = serde_yaml::to_string(&c).expect("serialize ceiling");
        assert_eq!(y.trim(), lit);
        let back: VerdictCeiling = serde_yaml::from_str(lit).expect("deserialize ceiling");
        assert_eq!(back, c);
    }
}

#[test]
fn all_entity_kinds_unique_round_trip_and_cover_every_domain() {
    let expected_kinds = [
        (EntityKind::Kernel, "kernel"),
        (EntityKind::Dockerfile, "dockerfile"),
        (EntityKind::Makefile, "makefile"),
        (EntityKind::CiWorkflow, "ci-workflow"),
        (EntityKind::ForjarManifest, "forjar-manifest"),
        (EntityKind::Shader, "shader"),
        (EntityKind::Mp4Media, "mp4-media"),
        (EntityKind::WebgpuSim, "webgpu-sim"),
        (EntityKind::FinetuneRecipe, "finetune-recipe"),
        (EntityKind::Dataset, "dataset"),
        (EntityKind::Tokenizer, "tokenizer"),
        (EntityKind::ModelFamily, "model-family"),
        (EntityKind::ModelFamilyVariant, "model-family-variant"),
        (EntityKind::ModelCard, "model-card"),
        (EntityKind::TrainingLoop, "training-loop"),
        (EntityKind::PretrainingCorpus, "pretraining-corpus"),
        (
            EntityKind::TrainingPreconditionGate,
            "training-precondition-gate",
        ),
        (EntityKind::CorpusAssembly, "corpus-assembly"),
        (EntityKind::PublishManifest, "publish-manifest"),
        (EntityKind::Cli, "cli"),
        (EntityKind::Api, "api"),
        (EntityKind::FfiForeign, "ffi-foreign"),
        (EntityKind::Registry, "registry"),
        (EntityKind::Schema, "schema"),
        (EntityKind::Pattern, "pattern"),
        (EntityKind::Kaizen, "kaizen"),
        (EntityKind::BeatBenchmark, "beat-benchmark"),
        (EntityKind::Readme, "readme"),
    ];
    assert_eq!(EntityKind::ALL.len(), expected_kinds.len());
    for (k, lit) in expected_kinds {
        assert_eq!(k.as_str(), lit);
        assert_eq!(EntityKind::parse(lit), Some(k));
        assert_eq!(serde_yaml::to_string(&k).unwrap().trim(), lit);
        assert_eq!(serde_yaml::from_str::<EntityKind>(lit).unwrap(), k);
    }
    assert_eq!(EntityKind::default(), EntityKind::Kernel);
    let mut seen_names = BTreeSet::new();
    let mut seen_domains = BTreeSet::new();
    for k in EntityKind::ALL {
        let s = k.as_str();
        assert!(seen_names.insert(s), "duplicate kind string: {s}");
        assert_eq!(k.to_string(), s);
        assert_eq!(EntityKind::parse(s), Some(k));
        assert_eq!(EntityKind::parse(&format!(" {s}\n")), Some(k));
        let y = serde_yaml::to_string(&k).expect("serialize kind");
        let back: EntityKind = serde_yaml::from_str(&y).expect("deserialize kind");
        assert_eq!(back, k);
        seen_domains.insert(k.domain());
    }
    assert_eq!(
        seen_domains.len(),
        6,
        "every EntityDomain must be populated"
    );
    assert_eq!(EntityKind::parse("unknown-kind"), None);
    assert!(serde_yaml::from_str::<EntityKind>("bogus-entity").is_err());
}

#[test]
fn backward_compatible_serde_and_parse_aliases() {
    for alias in [
        "cuda-ptx",
        "rocm-hip",
        "metal-msl",
        "webgpu-wgsl",
        "cpu-simd",
        "wasm-simd128",
        "scalar-ref",
    ] {
        assert_eq!(EntityKind::parse(alias), Some(EntityKind::Kernel));
        let k: EntityKind = serde_yaml::from_str(alias).expect("kernel alias");
        assert_eq!(k, EntityKind::Kernel);
    }
    assert_eq!(EntityKind::parse("workflow"), Some(EntityKind::CiWorkflow));
    assert_eq!(
        serde_yaml::from_str::<EntityKind>("workflow").unwrap(),
        EntityKind::CiWorkflow
    );
    assert_eq!(EntityKind::parse("simulation"), Some(EntityKind::WebgpuSim));
    assert_eq!(
        serde_yaml::from_str::<EntityKind>("simulation").unwrap(),
        EntityKind::WebgpuSim
    );
}

#[test]
fn domain_tier_ceiling_and_artifact_binding_pin_every_kind() {
    // Domain 1: compute-kernel
    assert_eq!(EntityKind::Kernel.domain(), EntityDomain::ComputeKernel);
    assert_eq!(EntityKind::Kernel.tier(), VerifierTier::Tier1Static);
    assert_eq!(EntityKind::Kernel.verdict_ceiling(), VerdictCeiling::Proven);
    assert!(!EntityKind::Kernel.requires_artifact_binding());

    // Domain 2: build-infra
    for k in [
        EntityKind::Dockerfile,
        EntityKind::Makefile,
        EntityKind::CiWorkflow,
        EntityKind::ForjarManifest,
    ] {
        assert_eq!(k.domain(), EntityDomain::BuildInfra);
        assert_eq!(k.tier(), VerifierTier::Tier1Static);
        assert_eq!(k.verdict_ceiling(), VerdictCeiling::VerifiedStatic);
        assert!(k.requires_artifact_binding());
    }

    // Domain 3: media-interactive
    assert_eq!(EntityKind::Shader.domain(), EntityDomain::MediaInteractive);
    assert_eq!(EntityKind::Shader.tier(), VerifierTier::Tier1Static);
    assert_eq!(
        EntityKind::Shader.verdict_ceiling(),
        VerdictCeiling::VerifiedStatic
    );
    assert!(EntityKind::Shader.requires_artifact_binding());
    for k in [EntityKind::Mp4Media, EntityKind::WebgpuSim] {
        assert_eq!(k.domain(), EntityDomain::MediaInteractive);
        assert_eq!(k.tier(), VerifierTier::Tier2Foreign);
        assert_eq!(k.verdict_ceiling(), VerdictCeiling::VerifiedForeign);
        assert!(k.requires_artifact_binding());
    }

    // Domain 4: ml-lifecycle
    for k in [
        EntityKind::FinetuneRecipe,
        EntityKind::Dataset,
        EntityKind::ModelCard,
        EntityKind::PublishManifest,
    ] {
        assert_eq!(k.domain(), EntityDomain::MlLifecycle);
        assert_eq!(k.tier(), VerifierTier::Tier1Static);
        assert_eq!(k.verdict_ceiling(), VerdictCeiling::VerifiedStatic);
        assert!(k.requires_artifact_binding());
    }
    for k in [
        EntityKind::Tokenizer,
        EntityKind::ModelFamily,
        EntityKind::ModelFamilyVariant,
        EntityKind::TrainingLoop,
        EntityKind::PretrainingCorpus,
        EntityKind::TrainingPreconditionGate,
        EntityKind::CorpusAssembly,
    ] {
        assert_eq!(k.domain(), EntityDomain::MlLifecycle);
        assert_eq!(k.tier(), VerifierTier::Tier1Static);
        assert_eq!(k.verdict_ceiling(), VerdictCeiling::VerifiedStatic);
        assert!(!k.requires_artifact_binding());
    }

    // Domain 5: interface-surface
    for k in [EntityKind::Cli, EntityKind::Api] {
        assert_eq!(k.domain(), EntityDomain::InterfaceSurface);
        assert_eq!(k.tier(), VerifierTier::Tier1Static);
        assert_eq!(k.verdict_ceiling(), VerdictCeiling::VerifiedStatic);
        assert!(!k.requires_artifact_binding());
    }
    assert_eq!(
        EntityKind::FfiForeign.domain(),
        EntityDomain::InterfaceSurface
    );
    assert_eq!(EntityKind::FfiForeign.tier(), VerifierTier::Tier2Foreign);
    assert_eq!(
        EntityKind::FfiForeign.verdict_ceiling(),
        VerdictCeiling::VerifiedForeign
    );
    assert!(!EntityKind::FfiForeign.requires_artifact_binding());

    // Domain 6: governance-evidence
    for k in [
        EntityKind::Registry,
        EntityKind::Schema,
        EntityKind::Pattern,
        EntityKind::Kaizen,
        EntityKind::BeatBenchmark,
    ] {
        assert_eq!(k.domain(), EntityDomain::GovernanceEvidence);
        assert_eq!(k.tier(), VerifierTier::Tier0Core);
        assert_eq!(k.verdict_ceiling(), VerdictCeiling::VerifiedStatic);
        assert!(!k.requires_artifact_binding());
    }
    assert_eq!(
        EntityKind::Readme.domain(),
        EntityDomain::GovernanceEvidence
    );
    assert_eq!(EntityKind::Readme.tier(), VerifierTier::Tier1Static);
    assert_eq!(
        EntityKind::Readme.verdict_ceiling(),
        VerdictCeiling::VerifiedStatic
    );
    assert!(EntityKind::Readme.requires_artifact_binding());
}

#[test]
fn converts_every_entity_style_and_contract_kind_losslessly() {
    assert_eq!(EntityKind::from(EntityStyle::Kernel), EntityKind::Kernel);
    assert_eq!(
        EntityKind::from(EntityStyle::Dockerfile),
        EntityKind::Dockerfile
    );
    assert_eq!(EntityStyle::Dockerfile.domain(), EntityDomain::BuildInfra);
    assert_eq!(EntityStyle::Dockerfile.tier(), VerifierTier::Tier1Static);
    let scaffold = EntityStyle::Dockerfile.scaffold_yaml("prod-caller");
    assert!(scaffold.contains("domain: build-infra"));
    assert!(scaffold.contains("tier: tier1-static"));
    assert_eq!(EntityKind::from(EntityStyle::Cli), EntityKind::Cli);
    assert_eq!(EntityKind::from(EntityStyle::Api), EntityKind::Api);
    assert_eq!(
        EntityKind::from(EntityStyle::Workflow),
        EntityKind::CiWorkflow
    );
    assert_eq!(EntityKind::from(EntityStyle::Dataset), EntityKind::Dataset);
    assert_eq!(
        EntityKind::from(EntityStyle::ModelCard),
        EntityKind::ModelCard
    );
    assert_eq!(EntityKind::from(EntityStyle::Readme), EntityKind::Readme);
    assert_eq!(
        EntityStyle::Readme.domain(),
        EntityDomain::GovernanceEvidence
    );
    assert_eq!(EntityStyle::Readme.tier(), VerifierTier::Tier1Static);
    assert_eq!(
        EntityKind::from(EntityStyle::Makefile),
        EntityKind::Makefile
    );
    assert_eq!(EntityStyle::Makefile.domain(), EntityDomain::BuildInfra);
    assert_eq!(EntityStyle::Makefile.tier(), VerifierTier::Tier1Static);
    assert_eq!(EntityKind::from(EntityStyle::Shader), EntityKind::Shader);
    assert_eq!(EntityStyle::Shader.domain(), EntityDomain::MediaInteractive);
    assert_eq!(EntityStyle::Shader.tier(), VerifierTier::Tier1Static);
    assert_eq!(
        EntityKind::parse(EntityStyle::Shader.as_str()),
        Some(EntityKind::Shader)
    );
    assert_eq!(
        EntityKind::from(EntityStyle::FinetuneRecipe),
        EntityKind::FinetuneRecipe
    );
    assert_eq!(
        EntityStyle::FinetuneRecipe.domain(),
        EntityDomain::MlLifecycle
    );
    assert_eq!(
        EntityStyle::FinetuneRecipe.tier(),
        VerifierTier::Tier1Static
    );
    assert_eq!(
        EntityKind::parse(EntityStyle::FinetuneRecipe.as_str()),
        Some(EntityKind::FinetuneRecipe)
    );
    assert_eq!(
        EntityKind::from(EntityStyle::Mp4Media),
        EntityKind::Mp4Media
    );
    assert_eq!(
        EntityStyle::Mp4Media.domain(),
        EntityDomain::MediaInteractive
    );
    assert_eq!(EntityStyle::Mp4Media.tier(), VerifierTier::Tier2Foreign);
    assert_eq!(
        EntityKind::parse(EntityStyle::Mp4Media.as_str()),
        Some(EntityKind::Mp4Media)
    );
    assert_eq!(
        EntityKind::from(EntityStyle::WebgpuSim),
        EntityKind::WebgpuSim
    );
    assert_eq!(
        EntityStyle::WebgpuSim.domain(),
        EntityDomain::MediaInteractive
    );
    assert_eq!(EntityStyle::WebgpuSim.tier(), VerifierTier::Tier2Foreign);
    assert_eq!(
        EntityKind::parse(EntityStyle::WebgpuSim.as_str()),
        Some(EntityKind::WebgpuSim)
    );

    let contract_pairs = [
        (ContractKind::Kernel, EntityKind::Kernel),
        (ContractKind::Registry, EntityKind::Registry),
        (ContractKind::ModelFamily, EntityKind::ModelFamily),
        (
            ContractKind::ModelFamilyVariant,
            EntityKind::ModelFamilyVariant,
        ),
        (ContractKind::Tokenizer, EntityKind::Tokenizer),
        (ContractKind::TrainingLoop, EntityKind::TrainingLoop),
        (
            ContractKind::PretrainingCorpus,
            EntityKind::PretrainingCorpus,
        ),
        (
            ContractKind::TrainingPreconditionGate,
            EntityKind::TrainingPreconditionGate,
        ),
        (ContractKind::CorpusAssembly, EntityKind::CorpusAssembly),
        (ContractKind::Pattern, EntityKind::Pattern),
        (ContractKind::Schema, EntityKind::Schema),
        (ContractKind::Kaizen, EntityKind::Kaizen),
        (ContractKind::BeatBenchmark, EntityKind::BeatBenchmark),
        (ContractKind::Simulation, EntityKind::WebgpuSim),
    ];
    for (ck, ek) in contract_pairs {
        assert_eq!(EntityKind::from(ck), ek);
        assert_eq!(EntityKind::parse(&ck.to_string()), Some(ek));
    }
}

#[test]
fn every_workspace_contract_metadata_kind_parses_into_entity_kind() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let contracts_dir = manifest_dir.join("../../contracts");
    if !contracts_dir.is_dir() {
        // Only skip inside packaged crates.io tarballs (no repo-root Cargo.toml).
        assert!(
            !manifest_dir.join("../../Cargo.toml").is_file(),
            "anti-vacuity: workspace contracts/ dir missing at {}",
            contracts_dir.display()
        );
        return;
    }
    let mut checked = 0usize;
    for entry in std::fs::read_dir(&contracts_dir)
        .expect("read contracts/")
        .flatten()
    {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("yaml") {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(doc) = serde_yaml::from_str::<serde_yaml::Value>(&raw) else {
            continue;
        };
        if let Some(kind_str) = doc
            .get("metadata")
            .and_then(|m| m.get("kind"))
            .and_then(serde_yaml::Value::as_str)
        {
            assert!(
                EntityKind::parse(kind_str).is_some(),
                "workspace contract {} has unrecognized metadata.kind `{kind_str}`",
                path.display()
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 50,
        "anti-vacuity: expected >= 50 contracts with metadata.kind, checked {checked}"
    );
}
