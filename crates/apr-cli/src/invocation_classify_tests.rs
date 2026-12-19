use super::*;
use crate::surface;
use clap::Parser;

#[test]
fn classify_invocation_and_surface_agree_across_all_classes() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let s = surface::emit();
            let cases: &[(&[&str], &str, InvocationClass)] = &[
                (&["apr", "list"], "list", InvocationClass::NoModel),
                (&["apr", "surface"], "surface", InvocationClass::NoModel),
                (
                    &["apr", "mcp"],
                    "mcp",
                    InvocationClass::ModelExecute(VerbCapability::Supported),
                ),
                (
                    &["apr", "inspect", "model.gguf"],
                    "inspect",
                    InvocationClass::ModelInspect,
                ),
                (
                    &["apr", "rm", "model.gguf"],
                    "rm",
                    InvocationClass::ModelInspect,
                ),
                (
                    &[
                        "apr",
                        "quant-preservation-lint",
                        "--reference",
                        "ref.gguf",
                        "--requant",
                        "req.gguf",
                    ],
                    "quant-preservation-lint",
                    InvocationClass::ModelInspect,
                ),
                (
                    &["apr", "embed", "model.gguf"],
                    "embed",
                    InvocationClass::ModelExecute(VerbCapability::RefusedByKind),
                ),
                (
                    &["apr", "tune", "model.gguf"],
                    "tune",
                    InvocationClass::ModelExecute(VerbCapability::PlannerOnly),
                ),
            ];
            for (argv, key, expected) in cases {
                let cli = crate::Cli::try_parse_from(*argv).expect(key);
                let got = classify_invocation(&cli.command);
                assert_eq!(got, *expected, "classify_invocation mismatch for {key}");
                let entry = s.command(&[key]).expect(key);
                assert_eq!(
                    entry.invocation_class,
                    got.as_str(),
                    "surface invocation_class diverged from classify_invocation for {key}"
                );
                assert_eq!(
                    entry.capability,
                    got.capability().as_str(),
                    "surface capability diverged from classify_invocation for {key}"
                );
            }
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
