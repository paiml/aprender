use super::*;
use crate::surface;
use clap::Parser;

#[test]
fn classify_invocation_covers_key_verbs() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let cli = crate::Cli::try_parse_from(["apr", "list"]).expect("parse list");
            assert_eq!(classify_invocation(&cli.command), InvocationClass::NoModel);

            let cli = crate::Cli::try_parse_from(["apr", "surface"]).expect("parse surface");
            assert_eq!(classify_invocation(&cli.command), InvocationClass::NoModel);

            let cli = crate::Cli::try_parse_from(["apr", "mcp"]).expect("parse mcp");
            assert_eq!(
                classify_invocation(&cli.command),
                InvocationClass::ModelExecute(VerbCapability::Supported)
            );

            let cli = crate::Cli::try_parse_from(["apr", "inspect", "model.gguf"])
                .expect("parse inspect");
            assert_eq!(
                classify_invocation(&cli.command),
                InvocationClass::ModelInspect
            );

            let cli =
                crate::Cli::try_parse_from(["apr", "embed", "model.gguf"]).expect("parse embed");
            assert_eq!(
                classify_invocation(&cli.command),
                InvocationClass::ModelExecute(VerbCapability::RefusedByKind)
            );

            let cli =
                crate::Cli::try_parse_from(["apr", "tune", "model.gguf"]).expect("parse tune");
            assert_eq!(
                classify_invocation(&cli.command),
                InvocationClass::ModelExecute(VerbCapability::PlannerOnly)
            );
        })
        .expect("spawn thread")
        .join()
        .expect("join thread");
}

#[test]
fn surface_v12_emits_classification_and_forbids_nomodel_for_model_role_args() {
    let s = surface::emit();
    assert_eq!(s.schema, "apr-cli-surface/v1.2");

    for cmd in &s.commands {
        let has_model = cmd.args.iter().any(|a| a.role == "model");
        if has_model && !cmd.foreign {
            assert_ne!(
                cmd.invocation_class, "NoModel",
                "command '{}' accepts a model arg but was classified as NoModel",
                cmd.key
            );
        }
    }

    let chat = s.command(&["chat"]).expect("chat present");
    assert_eq!(chat.invocation_class, "ModelExecute");
    assert_eq!(chat.capability, "SUPPORTED");
    assert!(chat.supports_resident_endpoint);

    let embed = s.command(&["embed"]).expect("embed present");
    assert_eq!(embed.invocation_class, "ModelExecute");
    assert_eq!(embed.capability, "REFUSED_BY_KIND");
    assert!(!embed.supports_resident_endpoint);

    let tune = s.command(&["tune"]).expect("tune present");
    assert_eq!(tune.invocation_class, "ModelExecute");
    assert_eq!(tune.capability, "PLANNER_ONLY");

    let list = s.command(&["list"]).expect("list present");
    assert_eq!(list.invocation_class, "NoModel");
    assert_eq!(list.capability, "NON_MODEL");
    assert!(!list.supports_resident_endpoint);
}
